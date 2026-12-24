use super::{
    LibraryError, LibraryResult, RemoteFile, RemoteRepository, check_cancel, provider::download_url,
};
use fs2::FileExt;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::AtomicBool,
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};
const MAX_DOWNLOAD: u64 = 4 * 1024 * 1024 * 1024;
const REQUEST_MAX_TIMEOUT: Duration = Duration::from_secs(600);
const STALL_TIMEOUT: Duration = Duration::from_secs(30);
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(200);
const MAX_CONSECUTIVE_FAILURES: usize = 3;
const MAX_TOTAL_ATTEMPTS: usize = 64;

pub(crate) fn download(
    client: &reqwest::blocking::Client,
    repository: &RemoteRepository,
    entry: &RemoteFile,
    cache: &Path,
    cancel: &AtomicBool,
    progress: &mut impl FnMut(u64, Option<u64>),
) -> LibraryResult<PathBuf> {
    let mut resolved = repository.clone();
    if let Some(revision) = &entry.revision {
        resolved.revision = Some(revision.clone());
    }
    let immutable = resolved
        .revision
        .as_ref()
        .is_some_and(|s| s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit()));
    if !immutable && entry.sha256.is_none() {
        return Err(LibraryError::new(
            "revision",
            "Repository did not supply an immutable file revision or SHA-256; safe cache/resume is unavailable",
        ));
    }
    download_at(
        client,
        &resolved,
        entry,
        cache,
        cancel,
        progress,
        download_url(&resolved, &entry.path)?,
    )
}

fn download_at(
    client: &reqwest::blocking::Client,
    repository: &RemoteRepository,
    entry: &RemoteFile,
    cache: &Path,
    cancel: &AtomicBool,
    progress: &mut impl FnMut(u64, Option<u64>),
    url: reqwest::Url,
) -> LibraryResult<PathBuf> {
    if entry.size_bytes.is_some_and(|s| s == 0 || s > MAX_DOWNLOAD) {
        return Err(LibraryError::new(
            "size",
            "Model file must be between 1 byte and 4 GiB",
        ));
    }
    fs::create_dir_all(cache)?;
    let identity = serde_json::to_vec(&(repository, &entry.path, entry.size_bytes, &entry.sha256))
        .map_err(|e| LibraryError::new("repository", e.to_string()))?;
    let key = format!("{:x}", Sha256::digest(identity));
    let ext = entry.path.rsplit('.').next().unwrap_or("bin");
    let output = cache.join(format!("{key}.{ext}"));
    let part = cache.join(format!("{key}.part"));
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(cache.join(format!("{key}.lock")))?;
    lock.try_lock_exclusive().map_err(|_| {
        LibraryError::new(
            "busy",
            "This file is being downloaded by another application instance",
        )
    })?;
    if output.exists() {
        if verify(&output, entry, entry.size_bytes, cancel, None).is_ok() {
            progress(fs::metadata(&output)?.len(), entry.size_bytes);
            return Ok(output);
        }
        check_cancel(cancel)?;
        remove_if_exists(&output)?;
    }
    let mut last_error = None;
    let mut reset_416 = false;
    let mut declared_total = entry.size_bytes;
    let mut consecutive_failures = 0usize;
    let mut total_attempts = 0usize;
    while consecutive_failures < MAX_CONSECUTIVE_FAILURES && total_attempts < MAX_TOTAL_ATTEMPTS {
        total_attempts += 1;
        check_cancel(cancel)?;
        let offset = fs::metadata(&part).map_or(0, |m| m.len());
        if declared_total == Some(offset) && offset != 0 {
            break;
        }
        if offset > MAX_DOWNLOAD || declared_total.is_some_and(|expected| offset > expected) {
            remove_if_exists(&part)?;
            continue;
        }
        let free = fs2::available_space(cache)?;
        if free
            < declared_total
                .unwrap_or(256 * 1024 * 1024)
                .saturating_sub(offset)
                + 64 * 1024 * 1024
        {
            return Err(LibraryError::new(
                "disk",
                "Not enough free disk space for this download",
            ));
        }

        let (rx, reader_handle) = spawn_stream_reader(client.clone(), url.clone(), offset);
        let header = match recv_with_cancel(&rx, cancel, STALL_TIMEOUT) {
            Ok(StreamEvent::Header(header)) => header,
            Ok(StreamEvent::Error(error)) => {
                let _ = reader_handle.join();
                last_error = Some(error);
                consecutive_failures += 1;
                continue;
            }
            Ok(_) => {
                let _ = reader_handle.join();
                last_error = Some(LibraryError::new(
                    "network",
                    "Download stream ended before sending response headers",
                ));
                consecutive_failures += 1;
                continue;
            }
            Err(error) if error.code == "cancelled" => {
                drop(rx);
                return Err(error);
            }
            Err(error) => {
                drop(rx);
                last_error = Some(error);
                consecutive_failures += 1;
                continue;
            }
        };

        let status = header.status;
        if status.as_u16() == 416 && offset > 0 && !reset_416 {
            drop(rx);
            let _ = reader_handle.join();
            reset_416 = true;
            remove_if_exists(&part)?;
            continue;
        }
        if !matches!(status.as_u16(), 200 | 206) {
            drop(rx);
            let _ = reader_handle.join();
            return Err(LibraryError::new(
                if matches!(status.as_u16(), 401 | 403) {
                    "accessDenied"
                } else {
                    "http"
                },
                format!("Download returned HTTP {status}"),
            ));
        }
        let resumed = status.as_u16() == 206;
        let expected_response_len = if resumed {
            let range = header.content_range.as_deref().unwrap_or_default();
            let Some(parsed) = parse_content_range(range, offset, declared_total) else {
                drop(rx);
                return Err(LibraryError::new(
                    "download",
                    "Server returned an inconsistent resume range",
                ));
            };
            if let Some(total_len) = parsed.total {
                declared_total = Some(total_len);
            } else if entry.size_bytes.is_none() && entry.sha256.is_none() {
                drop(rx);
                return Err(LibraryError::new(
                    "download",
                    "Partial response has no verifiable total length or checksum",
                ));
            }
            Some(parsed.end - parsed.start + 1)
        } else {
            if declared_total.is_none() {
                declared_total = header.content_length;
            }
            header.content_length
        };
        let start = if resumed { offset } else { 0 };
        let total = declared_total;
        if total.is_some_and(|n| n == 0 || n > MAX_DOWNLOAD) {
            drop(rx);
            return Err(LibraryError::new("size", "Remote file exceeds 4 GiB"));
        }
        let mut output_file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(resumed)
            .truncate(!resumed)
            .open(&part)?;
        let mut downloaded = start;
        let mut bytes_this_attempt = 0_u64;
        // Hash on the fly for fresh (non-resumed) transfers so we skip re-reading
        // ~378 MB back from disk during SHA-256 verification.
        let mut stream_hasher = (!resumed).then(Sha256::new);
        let mut last_progress = Instant::now();
        let mut failed = false;
        let mut timed_out = false;
        progress(downloaded, total);
        loop {
            match recv_with_cancel(&rx, cancel, STALL_TIMEOUT) {
                Ok(StreamEvent::Chunk(bytes)) => {
                    let n = bytes.len() as u64;
                    bytes_this_attempt += n;
                    downloaded += n;
                    if downloaded > MAX_DOWNLOAD || total.is_some_and(|t| downloaded > t) {
                        drop(output_file);
                        drop(rx);
                        let _ = remove_if_exists(&part);
                        return Err(LibraryError::new(
                            "size",
                            "Download exceeded its declared size",
                        ));
                    }
                    if let Some(hasher) = &mut stream_hasher {
                        hasher.update(&bytes);
                    }
                    output_file.write_all(&bytes)?;
                    if last_progress.elapsed().as_millis() >= 200 {
                        progress(downloaded, total);
                        last_progress = Instant::now();
                    }
                }
                Ok(StreamEvent::Eof) => break,
                Ok(StreamEvent::Error(error)) => {
                    last_error = Some(error);
                    failed = true;
                    break;
                }
                Ok(StreamEvent::Header(_)) => {
                    last_error = Some(LibraryError::new("network", "Unexpected duplicate header"));
                    failed = true;
                    break;
                }
                Err(error) if error.code == "cancelled" => {
                    output_file.sync_all()?;
                    drop(output_file);
                    drop(rx);
                    return Err(error);
                }
                Err(error) => {
                    last_error = Some(error);
                    failed = true;
                    timed_out = true;
                    break;
                }
            }
        }
        output_file.sync_all()?;
        drop(output_file);
        drop(rx);
        if !timed_out {
            let _ = reader_handle.join();
        }
        progress(downloaded, total);
        if !failed && expected_response_len.is_some_and(|expected| bytes_this_attempt != expected) {
            last_error = Some(LibraryError::new(
                "network",
                "Download ended before delivering the declared response range",
            ));
            failed = true;
        }
        if !failed && total.is_some_and(|t| downloaded < t) {
            // The server returned a valid partial sub-range (e.g. bytes 3-5/10);
            // continue resuming until all declared bytes arrive.
            if bytes_this_attempt > 0 {
                consecutive_failures = 0;
                continue;
            }
            last_error = Some(LibraryError::new(
                "network",
                "Server returned an empty partial range before completing the file",
            ));
            consecutive_failures += 1;
            continue;
        }
        if !failed {
            let precomputed = stream_hasher.map(|h| format!("{:x}", h.finalize()));
            if let Err(error) = verify(&part, entry, total, cancel, precomputed.as_deref()) {
                if error.code != "cancelled" {
                    let _ = remove_if_exists(&part);
                }
                return Err(error);
            }
            fs::rename(&part, &output)?;
            return Ok(output);
        }
        if bytes_this_attempt > 0 {
            consecutive_failures = 0;
        } else {
            consecutive_failures += 1;
        }
    }
    let current_len = fs::metadata(&part).map_or(0, |m| m.len());
    if declared_total.is_some_and(|t| current_len != t) {
        return Err(last_error.unwrap_or_else(|| {
            LibraryError::new(
                "network",
                "Download did not complete before reaching retry limits",
            )
        }));
    }
    if let Some(error) = last_error {
        return Err(error);
    }
    if let Err(error) = verify(&part, entry, declared_total, cancel, None) {
        if error.code != "cancelled" {
            let _ = remove_if_exists(&part);
        }
        return Err(error);
    }
    fs::rename(&part, &output)?;
    Ok(output)
}

struct ResponseHeader {
    status: reqwest::StatusCode,
    content_range: Option<String>,
    content_length: Option<u64>,
}

enum StreamEvent {
    Header(ResponseHeader),
    Chunk(Vec<u8>),
    Eof,
    Error(LibraryError),
}

fn spawn_stream_reader(
    client: reqwest::blocking::Client,
    url: reqwest::Url,
    offset: u64,
) -> (mpsc::Receiver<StreamEvent>, thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::sync_channel::<StreamEvent>(4);
    let handle = thread::spawn(move || {
        let mut request = client.get(url).timeout(REQUEST_MAX_TIMEOUT);
        if offset > 0 {
            request = request.header(reqwest::header::RANGE, format!("bytes={offset}-"));
        }
        let mut response = match request.send() {
            Ok(response) => response,
            Err(error) => {
                let _ = tx.send(StreamEvent::Error(LibraryError::from(error)));
                return;
            }
        };
        let header = ResponseHeader {
            status: response.status(),
            content_range: response
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .map(ToOwned::to_owned),
            content_length: response.content_length(),
        };
        if tx.send(StreamEvent::Header(header)).is_err()
            || !matches!(response.status().as_u16(), 200 | 206)
        {
            return;
        }
        let mut buf = vec![0_u8; 128 * 1024];
        loop {
            match response.read(&mut buf) {
                Ok(0) => {
                    let _ = tx.send(StreamEvent::Eof);
                    break;
                }
                Ok(n) => {
                    if tx.send(StreamEvent::Chunk(buf[..n].to_vec())).is_err() {
                        break;
                    }
                }
                Err(error) => {
                    let _ = tx.send(StreamEvent::Error(LibraryError::new(
                        "network",
                        error.to_string(),
                    )));
                    break;
                }
            }
        }
    });
    (rx, handle)
}

fn recv_with_cancel(
    rx: &mpsc::Receiver<StreamEvent>,
    cancel: &AtomicBool,
    stall_timeout: Duration,
) -> LibraryResult<StreamEvent> {
    let started = Instant::now();
    loop {
        check_cancel(cancel)?;
        let remaining = stall_timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            return Err(LibraryError::new(
                "network",
                "Download stalled waiting for data from the server",
            ));
        }
        let wait = remaining.min(CANCEL_POLL_INTERVAL);
        match rx.recv_timeout(wait) {
            Ok(event) => return Ok(event),
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return Ok(StreamEvent::Eof),
        }
    }
}

fn remove_if_exists(path: &Path) -> LibraryResult<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

struct ParsedContentRange {
    start: u64,
    end: u64,
    total: Option<u64>,
}

fn parse_content_range(
    header: &str,
    expected_start: u64,
    expected_total: Option<u64>,
) -> Option<ParsedContentRange> {
    let rest = header.trim().strip_prefix("bytes ")?;
    let (range, total) = rest.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    let (start, end) = (start.parse::<u64>().ok()?, end.parse::<u64>().ok()?);
    if start != expected_start || end < start || end >= MAX_DOWNLOAD {
        return None;
    }
    if total == "*" {
        return Some(ParsedContentRange {
            start,
            end,
            total: None,
        });
    }
    let total_len = total.parse::<u64>().ok()?;
    if total_len == 0 || total_len > MAX_DOWNLOAD || end >= total_len {
        return None;
    }
    if expected_total.is_some_and(|expected| expected != total_len) {
        return None;
    }
    Some(ParsedContentRange {
        start,
        end,
        total: Some(total_len),
    })
}

fn verify(
    path: &Path,
    entry: &RemoteFile,
    expected_size: Option<u64>,
    cancel: &AtomicBool,
    precomputed_sha256: Option<&str>,
) -> LibraryResult<()> {
    let size = fs::metadata(path)?.len();
    if size == 0
        || size > MAX_DOWNLOAD
        || entry.size_bytes.is_some_and(|n| n != size)
        || expected_size.is_some_and(|n| n != size)
    {
        return Err(LibraryError::new(
            "size",
            "Downloaded size does not match repository metadata",
        ));
    }
    let actual = if let Some(hash) = precomputed_sha256 {
        hash.to_owned()
    } else {
        let mut input = File::open(path)?;
        let mut hash = Sha256::new();
        let mut bytes = vec![0_u8; 128 * 1024];
        loop {
            check_cancel(cancel)?;
            let n = input.read(&mut bytes)?;
            if n == 0 {
                break;
            }
            hash.update(&bytes[..n]);
        }
        format!("{:x}", hash.finalize())
    };
    if entry
        .sha256
        .as_ref()
        .is_some_and(|expected| expected != &actual)
    {
        return Err(LibraryError::new(
            "checksum",
            "Downloaded SHA-256 does not match the repository",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader},
        net::TcpListener,
        sync::{Arc, Mutex},
    };
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "vocal-download-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn server(
        responses: Vec<&'static str>,
    ) -> (
        reqwest::Url,
        Arc<Mutex<Vec<String>>>,
        std::thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = reqwest::Url::parse(&format!(
            "http://{}/weights",
            listener.local_addr().unwrap()
        ))
        .unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let observed = requests.clone();
        let thread = std::thread::spawn(move || {
            for response in responses {
                let (mut socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(socket.try_clone().unwrap());
                let mut headers = String::new();
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    headers.push_str(&line);
                }
                observed.lock().unwrap().push(headers);
                socket.write_all(response.as_bytes()).unwrap();
            }
        });
        (url, requests, thread)
    }
    fn entry() -> RemoteFile {
        RemoteFile {
            path: "voice.pth".into(),
            size_bytes: Some(6),
            sha256: Some(format!("{:x}", Sha256::digest(b"abcdef"))),
            kind: "checkpoint".into(),
            revision: None,
        }
    }
    fn repo() -> RemoteRepository {
        RemoteRepository {
            provider: super::super::ModelProvider::HuggingFace,
            repository: "owner/model".into(),
            revision: Some("immutable".into()),
        }
    }
    fn test_client() -> reqwest::blocking::Client {
        reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap()
    }
    #[test]
    fn interrupted_transfer_resumes_valid_range_and_reuses_verified_cache() {
        let f = Fixture::new();
        let (url, requests, t) = server(vec![
            "HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nabc",
            "HTTP/1.1 206 Partial Content\r\nContent-Length: 3\r\nContent-Range: bytes 3-5/6\r\nConnection: close\r\n\r\ndef",
        ]);
        let cancel = AtomicBool::new(false);
        let path = download_at(
            &test_client(),
            &repo(),
            &entry(),
            &f.0,
            &cancel,
            &mut |_, _| {},
            url.clone(),
        )
        .unwrap();
        t.join().unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"abcdef");
        assert!(
            requests.lock().unwrap()[1]
                .to_lowercase()
                .contains("range: bytes=3-")
        );
        assert_eq!(
            download_at(
                &test_client(),
                &repo(),
                &entry(),
                &f.0,
                &cancel,
                &mut |_, _| {},
                url
            )
            .unwrap(),
            path
        );
    }
    #[test]
    fn checksum_failure_removes_partial_and_cancellation_never_publishes() {
        let f = Fixture::new();
        let (url, _, t) = server(vec![
            "HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nxxxxxx",
        ]);
        let cancel = AtomicBool::new(false);
        assert_eq!(
            download_at(
                &test_client(),
                &repo(),
                &entry(),
                &f.0,
                &cancel,
                &mut |_, _| {},
                url
            )
            .unwrap_err()
            .code,
            "checksum"
        );
        t.join().unwrap();
        assert!(
            !fs::read_dir(&f.0).unwrap().any(|e| e
                .unwrap()
                .path()
                .extension()
                .is_some_and(|e| e == "part"))
        );
        cancel.store(true, std::sync::atomic::Ordering::Release);
        assert_eq!(
            download_at(
                &test_client(),
                &repo(),
                &entry(),
                &f.0,
                &cancel,
                &mut |_, _| {},
                reqwest::Url::parse("http://127.0.0.1:1/").unwrap()
            )
            .unwrap_err()
            .code,
            "cancelled"
        );
    }
    #[test]
    fn unsafe_resume_response_does_not_join_different_content() {
        let f = Fixture::new();
        let identity =
            serde_json::to_vec(&(repo(), &entry().path, entry().size_bytes, &entry().sha256))
                .unwrap();
        let key = format!("{:x}", Sha256::digest(identity));
        let part = f.0.join(format!("{key}.part"));
        fs::write(&part, b"abc").unwrap();
        let (url, _, t) = server(vec![
            "HTTP/1.1 206 Partial Content\r\nContent-Length: 3\r\nContent-Range: bytes 0-2/6\r\nConnection: close\r\n\r\nxyz",
        ]);
        assert_eq!(
            download_at(
                &test_client(),
                &repo(),
                &entry(),
                &f.0,
                &AtomicBool::new(false),
                &mut |_, _| {},
                url
            )
            .unwrap_err()
            .code,
            "download"
        );
        t.join().unwrap();
        assert_eq!(fs::read(part).unwrap(), b"abc");
    }

    #[test]
    fn corrupted_final_cache_recovers_and_redownloads() {
        let f = Fixture::new();
        let identity =
            serde_json::to_vec(&(repo(), &entry().path, entry().size_bytes, &entry().sha256))
                .unwrap();
        let key = format!("{:x}", Sha256::digest(identity));
        let output = f.0.join(format!("{key}.pth"));
        fs::write(&output, b"xxxxxx").unwrap();
        let (url, _, t) = server(vec![
            "HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nabcdef",
        ]);
        let path = download_at(
            &test_client(),
            &repo(),
            &entry(),
            &f.0,
            &AtomicBool::new(false),
            &mut |_, _| {},
            url,
        )
        .unwrap();
        t.join().unwrap();
        assert_eq!(path, output);
        assert_eq!(fs::read(&path).unwrap(), b"abcdef");
    }

    #[test]
    fn oversized_part_and_416_reset_and_recover() {
        let f = Fixture::new();
        let identity =
            serde_json::to_vec(&(repo(), &entry().path, entry().size_bytes, &entry().sha256))
                .unwrap();
        let key = format!("{:x}", Sha256::digest(identity));
        let part = f.0.join(format!("{key}.part"));
        fs::write(&part, b"oversized-payload").unwrap();
        let (url, _, t) = server(vec![
            "HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nabcdef",
        ]);
        let path = download_at(
            &test_client(),
            &repo(),
            &entry(),
            &f.0,
            &AtomicBool::new(false),
            &mut |_, _| {},
            url,
        )
        .unwrap();
        t.join().unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"abcdef");

        fs::remove_file(&path).unwrap();
        fs::write(&part, b"ab").unwrap();
        let (url2, _, t2) = server(vec![
            "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nabcdef",
        ]);
        let path2 = download_at(
            &test_client(),
            &repo(),
            &entry(),
            &f.0,
            &AtomicBool::new(false),
            &mut |_, _| {},
            url2,
        )
        .unwrap();
        t2.join().unwrap();
        assert_eq!(fs::read(&path2).unwrap(), b"abcdef");
    }

    #[test]
    fn partial_content_range_subrange_continues_and_never_publishes_incomplete_file() {
        let f = Fixture::new();
        let entry = RemoteFile {
            path: "subrange.pth".into(),
            size_bytes: None,
            sha256: None,
            revision: Some("0123456789abcdef0123456789abcdef01234567".into()),
            kind: "checkpoint".into(),
        };
        let identity =
            serde_json::to_vec(&(repo(), &entry.path, entry.size_bytes, &entry.sha256)).unwrap();
        let key = format!("{:x}", Sha256::digest(identity));
        let part = f.0.join(format!("{key}.part"));
        fs::write(&part, b"012").unwrap();

        let (url, _, t) = server(vec![
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 3-5/10\r\nContent-Length: 3\r\nConnection: close\r\n\r\n345",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 6-9/10\r\nContent-Length: 4\r\nConnection: close\r\n\r\n6789",
        ]);
        let path = download_at(
            &test_client(),
            &repo(),
            &entry,
            &f.0,
            &AtomicBool::new(false),
            &mut |_, _| {},
            url,
        )
        .unwrap();
        t.join().unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"0123456789");
    }

    #[test]
    fn unknown_range_total_without_hash_cannot_publish() {
        let f = Fixture::new();
        let entry = RemoteFile {
            size_bytes: None,
            sha256: None,
            ..entry()
        };
        let identity =
            serde_json::to_vec(&(repo(), &entry.path, entry.size_bytes, &entry.sha256)).unwrap();
        let key = format!("{:x}", Sha256::digest(identity));
        fs::write(f.0.join(format!("{key}.part")), b"abc").unwrap();
        let (url, _, t) = server(vec![
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 3-5/*\r\nContent-Length: 3\r\nConnection: close\r\n\r\ndef",
        ]);
        let error = download_at(
            &test_client(),
            &repo(),
            &entry,
            &f.0,
            &AtomicBool::new(false),
            &mut |_, _| {},
            url,
        )
        .unwrap_err();
        t.join().unwrap();
        assert_eq!(error.code, "download");
        assert!(!f.0.join(format!("{key}.pth")).exists());
    }
    #[test]
    fn forbidden_response_does_not_wait_for_stalled_body() {
        let f = Fixture::new();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (release, wait) = mpsc::channel();
        let server = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                    break;
                }
            }
            socket
                .write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 100\r\n\r\n")
                .unwrap();
            wait.recv_timeout(Duration::from_secs(4)).is_ok()
        });
        let url = reqwest::Url::parse(&format!("http://{addr}/weights")).unwrap();
        let error = download_at(
            &test_client(),
            &repo(),
            &entry(),
            &f.0,
            &AtomicBool::new(false),
            &mut |_, _| {},
            url,
        )
        .unwrap_err();
        let _ = release.send(());
        assert!(server.join().unwrap(), "reader blocked on the error body");
        assert_eq!(error.code, "accessDenied");
    }
    #[test]
    fn stalled_server_observes_cancellation_promptly() {
        let f = Fixture::new();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let release = Arc::new(AtomicBool::new(false));
        let server_release = Arc::clone(&release);
        let server_thread = std::thread::spawn(move || {
            if let Ok((_stream, _)) = listener.accept() {
                while !server_release.load(std::sync::atomic::Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(25));
                }
            }
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let trigger = Arc::clone(&cancel);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            trigger.store(true, std::sync::atomic::Ordering::Release);
        });
        let started = Instant::now();
        let err = download_at(
            &test_client(),
            &repo(),
            &entry(),
            &f.0,
            &cancel,
            &mut |_, _| {},
            reqwest::Url::parse(&format!("http://{addr}/model.pth")).unwrap(),
        )
        .unwrap_err();
        release.store(true, std::sync::atomic::Ordering::Release);
        let _ = server_thread.join();
        assert_eq!(err.code, "cancelled");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "cancellation took too long on stalled connection: {:?}",
            started.elapsed()
        );
    }
}
