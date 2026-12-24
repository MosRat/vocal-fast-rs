//! Shared TensorRT pipeline preparation with cross-process locking and safe
//! directory publication.
//!
//! Both the desktop application and the OBS plugin call into this module so
//! they compute identical SHA-256 cache keys (based on the actually loaded
//! TensorRT runtime DLL rather than `current_exe()`), serialize concurrent
//! builds via `fs2` file locks, and publish compiled plans without removing a
//! directory another process may still be reading.

use std::path::PathBuf;
#[cfg(any(test, feature = "tensorrt-rtx"))]
use std::{
    fs,
    io::Write,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

#[cfg(any(test, feature = "tensorrt-rtx"))]
use fs2::FileExt;
#[cfg(any(test, feature = "tensorrt-rtx"))]
use sha2::{Digest, Sha256};

#[cfg(feature = "tensorrt-rtx")]
use crate::DataPaths;
#[cfg(feature = "tensorrt-rtx")]
use crate::error::RuntimeError;
#[cfg(any(test, feature = "tensorrt-rtx"))]
use crate::error::io_at;
use crate::{RuntimeConfig, TensorRtPipelineConfig, error::RuntimeResult};

#[cfg(any(test, feature = "tensorrt-rtx"))]
static NEXT_STAGING_ID: AtomicU64 = AtomicU64::new(1);

/// Inputs for preparing (or reusing cached) TensorRT plans for a voice model.
#[derive(Clone, Debug, Default)]
pub struct PrepareTensorRtOptions {
    pub model_path: Option<PathBuf>,
    pub hubert_source: Option<PathBuf>,
    pub rmvpe_source: Option<PathBuf>,
    pub cache_directory: Option<PathBuf>,
}

/// Result of a successful TensorRT pipeline preparation.
#[derive(Clone, Debug)]
pub struct PreparedTensorRt {
    pub artifacts_path: PathBuf,
    pub model_path: PathBuf,
    pub config: TensorRtPipelineConfig,
    pub cache_hit: bool,
}

/// Coarse stage reported during TensorRT pipeline preparation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PipelinePrepStage {
    Inspecting,
    Extracting,
    CheckingCache,
    LoadingWeights,
    Building,
    Publishing,
}

/// Progress notification delivered to frontends while preparing plans.
#[derive(Clone, Debug)]
pub struct PipelinePrepEvent {
    pub stage: PipelinePrepStage,
    pub message: String,
    pub completed_steps: u32,
    pub total_steps: Option<u32>,
    pub cache_hit: bool,
}

impl PipelinePrepEvent {
    pub fn stage(stage: PipelinePrepStage, message: impl Into<String>) -> Self {
        Self {
            stage,
            message: message.into(),
            completed_steps: 0,
            total_steps: None,
            cache_hit: false,
        }
    }
}

/// Build a `TensorRtConfig` from explicit `RuntimeConfig` policy, avoiding
/// accidental process-environment interference (e.g. inside `obs64.exe`).
/// Setting `VOCAL_TRT_DEBUG_ENV=1` opts into env-var overrides for local
/// diagnostics while still applying explicit `RuntimeConfig` runtime fields.
#[cfg(feature = "tensorrt-rtx")]
pub(crate) fn base_tensorrt_config() -> RuntimeResult<vocal_tensorrt::TensorRtConfig> {
    if std::env::var_os("VOCAL_TRT_DEBUG_ENV")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        vocal_tensorrt::TensorRtConfig::from_env()
            .map_err(|error| RuntimeError::Config(error.to_string()))
    } else {
        Ok(vocal_tensorrt::TensorRtConfig::default())
    }
}

pub fn prepare_tensorrt_pipeline(
    config: &RuntimeConfig,
    options: PrepareTensorRtOptions,
    on_progress: impl FnMut(PipelinePrepEvent),
) -> RuntimeResult<PreparedTensorRt> {
    prepare_tensorrt_pipeline_cancellable(config, options, &|| false, on_progress)
}

fn check_cancelled(cancelled: &dyn Fn() -> bool) -> RuntimeResult<()> {
    if cancelled() {
        return Err(crate::RuntimeError::State {
            state: "cancelled".into(),
            action: "prepare_tensorrt_pipeline".into(),
        });
    }
    Ok(())
}

/// Poll while waiting for another process and at each preparation boundary.
/// Cancellation never interrupts a native builder or a cache rename in flight.
pub fn prepare_tensorrt_pipeline_cancellable(
    config: &RuntimeConfig,
    options: PrepareTensorRtOptions,
    cancelled: &dyn Fn() -> bool,
    on_progress: impl FnMut(PipelinePrepEvent),
) -> RuntimeResult<PreparedTensorRt> {
    check_cancelled(cancelled)?;
    let result = prepare_inner(config, options, cancelled, on_progress);
    check_cancelled(cancelled)?;
    result
}

#[cfg(not(feature = "tensorrt-rtx"))]
fn prepare_inner<F>(
    _config: &RuntimeConfig,
    _options: PrepareTensorRtOptions,
    _cancelled: &dyn Fn() -> bool,
    _on_progress: F,
) -> RuntimeResult<PreparedTensorRt>
where
    F: FnMut(PipelinePrepEvent),
{
    Err(vocal_engine::EngineError::BackendUnavailable(
        "TensorRT pipeline preparation requires the vocal-runtime/tensorrt-rtx feature".into(),
    )
    .into())
}

#[cfg(feature = "tensorrt-rtx")]
fn prepare_inner<F>(
    config: &RuntimeConfig,
    options: PrepareTensorRtOptions,
    cancelled: &dyn Fn() -> bool,
    mut on_progress: F,
) -> RuntimeResult<PreparedTensorRt>
where
    F: FnMut(PipelinePrepEvent),
{
    use vocal_model::{
        ModelLoader, SynthSource, inspect_model_artifact, materialize_acoustic_sources,
        resolve_model_path,
    };
    use vocal_tensorrt::{GraphReplayMode, PrecisionMode, RvcTrtPipelineArtifacts, RvcTrtProfile};

    let mut trt_gui = config.tensorrt.clone();
    if let Some(value) = options.hubert_source {
        trt_gui.hubert_source = Some(value.display().to_string());
    }
    if let Some(value) = options.rmvpe_source {
        trt_gui.rmvpe_source = Some(value.display().to_string());
    }
    if let Some(value) = options.cache_directory {
        trt_gui.cache_directory = Some(value.display().to_string());
    }
    let model_path_raw = options
        .model_path
        .map(|p| p.display().to_string())
        .or_else(|| config.model_path.clone())
        .ok_or_else(|| RuntimeError::Config("a VFRM model path is required".into()))?;
    let cache_root = trt_gui
        .cache_directory
        .clone()
        .filter(|value| !value.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| DataPaths::resolve().tensorrt_pipelines_dir());
    trt_gui.cache_directory = Some(cache_root.display().to_string());

    on_progress(PipelinePrepEvent::stage(
        PipelinePrepStage::Inspecting,
        "Inspecting the model bundle and acoustic components",
    ));
    check_cancelled(cancelled)?;
    let model_path = resolve_model_path(Path::new(&model_path_raw))?;
    let inspection = inspect_model_artifact(&model_path)?;
    if inspection.components.automatic_tensor_rt {
        on_progress(PipelinePrepEvent::stage(
            PipelinePrepStage::Extracting,
            "Checking cached acoustic sources and extracting HuBERT / RMVPE when needed",
        ));
        check_cancelled(cancelled)?;
        let [hubert, rmvpe] = materialize_acoustic_sources(&model_path, &cache_root)?;
        trt_gui.hubert_source = Some(hubert.display().to_string());
        trt_gui.rmvpe_source = Some(rmvpe.display().to_string());
    }
    let hubert_source = resolve_existing_file(
        trt_gui.hubert_source.as_deref().ok_or_else(|| {
            RuntimeError::Config(
                "this voice model has no embedded HuBERT weights; select a HuBERT source or a complete bundle"
                    .into(),
            )
        })?,
        "HuBERT source",
    )?;
    let rmvpe_source = resolve_existing_file(
        trt_gui.rmvpe_source.as_deref().ok_or_else(|| {
            RuntimeError::Config(
                "this voice model has no embedded RMVPE weights; select an RMVPE source or a complete bundle"
                    .into(),
            )
        })?,
        "RMVPE source",
    )?;
    trt_gui.hubert_source = Some(hubert_source.display().to_string());
    trt_gui.rmvpe_source = Some(rmvpe_source.display().to_string());

    let canonical_profile = RvcTrtProfile::canonical_name(&trt_gui.profile).ok_or_else(|| {
        RuntimeError::Config(format!("invalid TensorRT profile {:?}", trt_gui.profile))
    })?;
    trt_gui.profile = canonical_profile.to_owned();
    let profile = RvcTrtProfile::from_name(&trt_gui.profile)
        .map_err(|error| RuntimeError::Config(error.to_string()))?;
    let precision = parse_precision(&trt_gui.precision)?;
    let hubert_precision = parse_precision(&trt_gui.hubert_precision)?;
    let rmvpe_precision = parse_precision(&trt_gui.rmvpe_precision)?;
    let synth_precision = parse_precision(&trt_gui.synth_precision)?;
    let graph_mode = GraphReplayMode::parse(&trt_gui.graph_mode).ok_or_else(|| {
        RuntimeError::Config(format!(
            "invalid TensorRT graph mode: {}",
            trt_gui.graph_mode
        ))
    })?;

    let mut trt = base_tensorrt_config()?;
    let version = inspection.manifest.rvc_version()?;
    trt.build.rvc_version = version;
    trt.profile = profile.clone();
    trt.build.precision = precision;
    trt.build.fp16 = precision != PrecisionMode::Fp32;
    trt.build.hubert_precision = hubert_precision;
    trt.build.hubert_feature_precision = hubert_precision;
    trt.build.rmvpe_precision = rmvpe_precision;
    trt.build.rmvpe_encoder_precision = rmvpe_precision;
    trt.build.rmvpe_decoder_precision = rmvpe_precision;
    trt.build.synth_precision = synth_precision;
    trt.build.synth_full_fp16 = trt_gui.synth_full_fp16;
    trt.build.min_samples = profile.min_samples;
    trt.build.opt_samples = profile.opt_samples;
    trt.build.max_samples = profile.max_samples;
    trt.build.min_frames = profile.min_rvc_frames;
    trt.build.opt_frames = profile.opt_rvc_frames;
    trt.build.max_frames = profile.max_rvc_frames;
    trt.build.rmvpe_fft_radix2 = trt_gui.rmvpe_fft.eq_ignore_ascii_case("radix2");
    trt.build.rmvpe_fft_cufft = trt_gui.rmvpe_fft.eq_ignore_ascii_case("cufft")
        || trt_gui.rmvpe_fft.eq_ignore_ascii_case("cuda");
    if !matches!(
        trt_gui.rmvpe_fft.to_ascii_lowercase().as_str(),
        "none" | "radix2" | "cufft" | "cuda"
    ) {
        return Err(RuntimeError::Config(format!(
            "invalid RMVPE FFT mode: {}",
            trt_gui.rmvpe_fft
        )));
    }
    trt.runtime.graph_mode = graph_mode;
    trt.runtime.cuda_graph = trt_gui.cuda_graph;
    trt.runtime.native_cuda_graph = trt_gui.native_cuda_graph;
    trt.runtime.graph_cache_size = trt_gui.graph_cache_size;
    trt.runtime.parallel_acoustic = trt_gui.parallel_acoustic;
    trt.runtime.async_audio_d2h = trt_gui.async_audio_d2h;
    trt.validate()
        .map_err(|error| RuntimeError::Config(error.to_string()))?;

    check_cancelled(cancelled)?;
    let backend = crate::detect_tensor_rt_backend();
    if !backend.available {
        return Err(vocal_engine::EngineError::BackendUnavailable(
            backend
                .reason
                .unwrap_or_else(|| "TensorRT RTX is unavailable".into()),
        )
        .into());
    }

    let build_json = serde_json::to_vec(&trt.build)?;
    let profile_json = serde_json::to_vec(&trt.profile)?;
    let runtime_dll_meta = loaded_module_metadata(vocal_tensorrt::RUNTIME_DLL);
    let source_meta = [
        file_fingerprint_meta(&model_path)?,
        file_fingerprint_meta(&hubert_source)?,
        file_fingerprint_meta(&rmvpe_source)?,
    ];
    let fingerprint = compute_pipeline_fingerprint(PipelineFingerprintInputs {
        builder_fingerprint: vocal_tensorrt::BUILDER_FINGERPRINT,
        build_json: &build_json,
        profile_json: &profile_json,
        device: backend.device.as_deref(),
        runtime_dll_meta,
        model_id: &inspection.manifest.id,
        gui: &trt_gui,
        sources: &source_meta,
    });

    let model_id = safe_component(&inspection.manifest.id);
    let dir_name = format!("{}-{fingerprint}", safe_component(&trt_gui.profile));
    let parent = cache_root.join(model_id);
    fs::create_dir_all(&cache_root).map_err(|error| io_at(&cache_root, error))?;
    fs::create_dir_all(&parent).map_err(|error| io_at(&parent, error))?;
    let canonical_root =
        fs::canonicalize(&cache_root).map_err(|error| io_at(&cache_root, error))?;
    let canonical_parent = fs::canonicalize(&parent).map_err(|error| io_at(&parent, error))?;
    if !canonical_parent.starts_with(&canonical_root) || canonical_parent == canonical_root {
        return Err(RuntimeError::Config(
            "model cache directory escaped the configured TensorRT cache root".into(),
        ));
    }
    let output_dir = canonical_parent.join(&dir_name);
    let manifest_path = output_dir.join("pipeline.json");

    on_progress(PipelinePrepEvent::stage(
        PipelinePrepStage::CheckingCache,
        "Checking the pipeline fingerprint and cached plan files",
    ));
    check_cancelled(cancelled)?;
    if load_valid_artifacts(&manifest_path).is_some_and(|a| a.rvc_version == version) {
        on_progress(PipelinePrepEvent {
            stage: PipelinePrepStage::CheckingCache,
            message: "Cache hit · reusing all compiled plans".into(),
            completed_steps: 0,
            total_steps: None,
            cache_hit: true,
        });
        let mut ready = trt_gui;
        ready.artifacts_path = Some(manifest_path.display().to_string());
        return Ok(PreparedTensorRt {
            artifacts_path: manifest_path,
            model_path,
            config: ready,
            cache_hit: true,
        });
    }

    let lock_path = canonical_parent.join(format!(".build-{dir_name}.lock"));
    let plan_cache = cache_root.join("plans");
    let reused_all = build_or_reuse_locked(
        &canonical_parent,
        &lock_path,
        &output_dir,
        cancelled,
        || load_valid_artifacts(&manifest_path).is_some_and(|a| a.rvc_version == version),
        |temp_dir| {
            on_progress(PipelinePrepEvent::stage(
                PipelinePrepStage::LoadingWeights,
                "Reading Synth weights for the plans that need rebuilding",
            ));
            check_cancelled(cancelled)?;
            let mut loader = ModelLoader::new(Default::default())?;
            let package = if model_path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| {
                    extension.eq_ignore_ascii_case("vfr") || extension.eq_ignore_ascii_case("vfrm")
                }) {
                SynthSource::open(&model_path)?.weights()?
            } else {
                let manifest = loader.load_manifest(&model_path)?;
                let root = model_path.parent().unwrap_or_else(|| Path::new("."));
                std::sync::Arc::new(loader.load_rvc_directory(root, manifest)?)
            };
            package
                .validate_rvc_synth()
                .map_err(|error| RuntimeError::Config(error.to_string()))?;

            check_cancelled(cancelled)?;
            let mut all_cached = true;
            let artifacts = RvcTrtPipelineArtifacts::try_compile_with_config_and_plan_cache(
                &trt,
                &package,
                &hubert_source,
                &rmvpe_source,
                temp_dir,
                Some(&plan_cache),
                |stage| {
                    let check = || {
                        check_cancelled(cancelled).map_err(|error| {
                            vocal_tensorrt::NativeBuildError::Api(error.to_string())
                        })
                    };
                    check()?;
                    if stage.finished {
                        all_cached &= stage.cache_hit;
                    }
                    on_progress(PipelinePrepEvent {
                        stage: PipelinePrepStage::Building,
                        message: format!(
                            "{} · {}",
                            if stage.cache_hit {
                                "Reused from cache"
                            } else if stage.finished {
                                "Compiled"
                            } else {
                                "Compiling"
                            },
                            stage.name
                        ),
                        completed_steps: stage.completed,
                        total_steps: Some(stage.total),
                        cache_hit: false,
                    });
                    check()
                },
            )
            .map_err(|error| vocal_engine::EngineError::BackendUnavailable(error.to_string()))?;
            on_progress(PipelinePrepEvent::stage(
                PipelinePrepStage::Publishing,
                "Validating and publishing the compiled pipeline to the cache",
            ));
            let artifacts = relocate_artifacts(artifacts, temp_dir, &output_dir);
            atomic_json_write(&temp_dir.join("pipeline.json"), &artifacts)?;
            Ok(all_cached)
        },
    )?;

    if reused_all {
        on_progress(PipelinePrepEvent {
            stage: PipelinePrepStage::CheckingCache,
            message: "Cache hit · reusing all compiled plans".into(),
            completed_steps: 0,
            total_steps: None,
            cache_hit: true,
        });
    }

    let mut ready = trt_gui;
    ready.artifacts_path = Some(manifest_path.display().to_string());
    Ok(PreparedTensorRt {
        artifacts_path: manifest_path,
        model_path,
        config: ready,
        cache_hit: reused_all,
    })
}

/// Metadata tuple `(file_name, byte_len, modified_unix_nanos)` used to key
/// cache entries independently of path casing or verbatim prefixes.
#[cfg(any(test, feature = "tensorrt-rtx"))]
#[derive(Clone, Debug, Eq, PartialEq)]
struct FileFingerprintMeta {
    file_name: String,
    len: u64,
    modified_nanos: Option<u128>,
}

#[cfg(any(test, feature = "tensorrt-rtx"))]
fn file_fingerprint_meta(path: &Path) -> RuntimeResult<FileFingerprintMeta> {
    let metadata = fs::metadata(path).map_err(|error| io_at(path, error))?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let modified_nanos = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos());
    Ok(FileFingerprintMeta {
        file_name,
        len: metadata.len(),
        modified_nanos,
    })
}

/// Resolve metadata of an already-loaded runtime DLL
/// so the desktop app and the OBS plugin hash the exact same binary even when
/// `current_exe()` differs (`vocal-fast.exe` vs `obs64.exe`).
#[cfg(any(test, feature = "tensorrt-rtx"))]
fn loaded_module_metadata(dll_name: &str) -> Option<(u64, Option<u128>)> {
    #[cfg(windows)]
    if let Some(path) = loaded_windows_module_path(dll_name)
        && let Ok(meta) = fs::metadata(&path)
    {
        let nanos = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos());
        return Some((meta.len(), nanos));
    }
    let exe = std::env::current_exe().ok()?;
    let sibling = exe.parent()?.join(dll_name);
    let meta = fs::metadata(sibling).ok()?;
    let nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos());
    Some((meta.len(), nanos))
}

#[cfg(all(windows, any(test, feature = "tensorrt-rtx")))]
fn loaded_windows_module_path(dll_name: &str) -> Option<PathBuf> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};

    let wide_name: Vec<u16> = std::ffi::OsStr::new(dll_name)
        .encode_wide()
        .chain(Some(0))
        .collect();
    let handle = unsafe { GetModuleHandleW(wide_name.as_ptr()) };
    if handle.is_null() {
        return None;
    }
    let mut buf = vec![0u16; 1024];
    let len = unsafe { GetModuleFileNameW(handle, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])))
}

#[cfg(any(test, feature = "tensorrt-rtx"))]
struct PipelineFingerprintInputs<'a> {
    builder_fingerprint: &'a str,
    build_json: &'a [u8],
    profile_json: &'a [u8],
    device: Option<&'a str>,
    runtime_dll_meta: Option<(u64, Option<u128>)>,
    model_id: &'a str,
    gui: &'a TensorRtPipelineConfig,
    sources: &'a [FileFingerprintMeta],
}

/// Deterministic SHA-256 fingerprint (first 16 hex chars = 64 bits) shared
/// across processes and Rust toolchain versions.
#[cfg(any(test, feature = "tensorrt-rtx"))]
fn compute_pipeline_fingerprint(inputs: PipelineFingerprintInputs<'_>) -> String {
    fn feed_bytes(h: &mut Sha256, bytes: &[u8]) {
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    }

    let mut hasher = Sha256::new();
    feed_bytes(&mut hasher, b"vocal-trt-pipeline-cache-v4");
    if let Some(tf32) = std::env::var_os("NVIDIA_TF32_OVERRIDE") {
        hasher.update([1u8]);
        feed_bytes(&mut hasher, tf32.to_string_lossy().as_bytes());
    } else {
        hasher.update([0u8]);
    }
    feed_bytes(&mut hasher, inputs.builder_fingerprint.as_bytes());
    feed_bytes(&mut hasher, inputs.build_json);
    feed_bytes(&mut hasher, inputs.profile_json);
    match inputs.device {
        Some(dev) => {
            hasher.update([1u8]);
            feed_bytes(&mut hasher, dev.as_bytes());
        }
        None => hasher.update([0u8]),
    }
    match inputs.runtime_dll_meta {
        Some((len, nanos)) => {
            hasher.update([1u8]);
            hasher.update(len.to_le_bytes());
            hasher.update(nanos.unwrap_or(0).to_le_bytes());
        }
        None => hasher.update([0u8]),
    }
    feed_bytes(&mut hasher, inputs.model_id.as_bytes());
    feed_bytes(&mut hasher, inputs.gui.profile.as_bytes());
    feed_bytes(&mut hasher, inputs.gui.precision.as_bytes());
    feed_bytes(&mut hasher, inputs.gui.hubert_precision.as_bytes());
    feed_bytes(&mut hasher, inputs.gui.rmvpe_precision.as_bytes());
    feed_bytes(&mut hasher, inputs.gui.synth_precision.as_bytes());
    feed_bytes(&mut hasher, inputs.gui.rmvpe_fft.as_bytes());
    hasher.update([u8::from(inputs.gui.synth_full_fp16)]);
    for source in inputs.sources {
        feed_bytes(&mut hasher, source.file_name.as_bytes());
        hasher.update(source.len.to_le_bytes());
        hasher.update(source.modified_nanos.unwrap_or(0).to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Serialize concurrent builds targeting `output_dir` using an exclusive `fs2`
/// file lock, re-check cache validity once the lock is held, build into a
/// unique staging directory, and publish by renaming any existing directory
/// aside until its replacement has been published.
///
/// Returns `Ok(true)` when a cache hit occurred (either via another process
/// finishing first or all stages hitting cache) and `Ok(false)` when at least
/// one stage compiled.
#[cfg(any(test, feature = "tensorrt-rtx"))]
pub(crate) fn build_or_reuse_locked<Check, Build>(
    parent: &Path,
    lock_path: &Path,
    output_dir: &Path,
    cancelled: &dyn Fn() -> bool,
    mut is_cached: Check,
    build_into: Build,
) -> RuntimeResult<bool>
where
    Check: FnMut() -> bool,
    Build: FnOnce(&Path) -> RuntimeResult<bool>,
{
    fs::create_dir_all(parent).map_err(|error| io_at(parent, error))?;
    let lock_file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
        .map_err(|error| io_at(lock_path, error))?;
    loop {
        check_cancelled(cancelled)?;
        match FileExt::try_lock_exclusive(&lock_file) {
            Ok(()) => break,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.raw_os_error().is_some_and(|code| {
                        Some(code) == fs2::lock_contended_error().raw_os_error()
                    }) =>
            {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => return Err(io_at(lock_path, e)),
        }
    }

    let result = (|| -> RuntimeResult<bool> {
        check_cancelled(cancelled)?;
        // A crash between the two publication renames leaves a recoverable
        // backup. Only this fingerprint's lock holder may touch it.
        let backup = rollback_path(parent, output_dir);
        if backup.exists() {
            if output_dir.exists() {
                retire_backup(parent, &backup)?;
            } else {
                fs::rename(&backup, output_dir).map_err(|e| io_at(&backup, e))?;
            }
        }
        // Double-checked cache hit: another process or thread may have just
        // published `output_dir` while we waited on the lock.
        if is_cached() {
            sweep_stale_dirs(parent);
            return Ok(true);
        }

        let unique = NEXT_STAGING_ID.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let temp_dir = parent.join(format!(".build-{}-{unique}-{nanos}", std::process::id()));
        fs::create_dir_all(&temp_dir).map_err(|error| io_at(&temp_dir, error))?;

        let build_result = (|| -> RuntimeResult<bool> {
            check_cancelled(cancelled)?;
            let all_cached = build_into(&temp_dir)?;
            check_cancelled(cancelled)?;
            publish_staged_dir(parent, &temp_dir, output_dir)?;
            Ok(all_cached)
        })();

        if build_result.is_err() {
            let _ = fs::remove_dir_all(&temp_dir);
        }
        sweep_stale_dirs(parent);
        build_result
    })();

    let _ = lock_file.unlock();
    result
}

#[cfg(any(test, feature = "tensorrt-rtx"))]
fn rollback_path(parent: &Path, output: &Path) -> PathBuf {
    let mut name = std::ffi::OsString::from(".rollback-");
    name.push(
        output
            .file_name()
            .expect("cache output is a child directory"),
    );
    parent.join(name)
}

#[cfg(any(test, feature = "tensorrt-rtx"))]
fn retire_backup(parent: &Path, backup: &Path) -> RuntimeResult<()> {
    let unique = NEXT_STAGING_ID.fetch_add(1, Ordering::Relaxed);
    let stale = parent.join(format!(".stale-{}-{unique}", std::process::id()));
    fs::rename(backup, stale).map_err(|e| io_at(backup, e))
}

/// Keep the previous version out of the model-wide garbage collection
/// namespace until its replacement is committed.
#[cfg(any(test, feature = "tensorrt-rtx"))]
fn publish_staged_dir(parent: &Path, temp_dir: &Path, output_dir: &Path) -> RuntimeResult<()> {
    let backup = rollback_path(parent, output_dir);
    let replacing = output_dir.exists();
    if replacing {
        fs::rename(output_dir, &backup).map_err(|e| io_at(output_dir, e))?;
    }
    if let Err(error) = fs::rename(temp_dir, output_dir) {
        if replacing && let Err(restore) = fs::rename(&backup, output_dir) {
            return Err(io_at(
                &backup,
                std::io::Error::new(
                    restore.kind(),
                    format!("publication failed ({error}), rollback failed ({restore})"),
                ),
            ));
        }
        return Err(io_at(output_dir, error));
    }
    if replacing {
        // Readers can hold old files open. The next owner can retry retirement.
        let _ = retire_backup(parent, &backup);
    }
    Ok(())
}

#[cfg(any(test, feature = "tensorrt-rtx"))]
fn is_managed_stale_dir_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix(".stale-") else {
        return false;
    };
    let Some((pid, seq)) = rest.split_once('-') else {
        return false;
    };
    !pid.is_empty()
        && !seq.is_empty()
        && pid.bytes().all(|b| b.is_ascii_digit())
        && seq.bytes().all(|b| b.is_ascii_digit())
}

#[cfg(any(test, feature = "tensorrt-rtx"))]
fn sweep_stale_dirs(parent: &Path) {
    let Ok(entries) = fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name.to_str().is_some_and(is_managed_stale_dir_name) && entry.path().is_dir() {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

#[cfg(feature = "tensorrt-rtx")]
fn resolve_existing_file(value: &str, label: &str) -> RuntimeResult<PathBuf> {
    let path = PathBuf::from(value);
    if !path.is_file() {
        return Err(RuntimeError::Config(format!(
            "{label} does not exist: {}",
            path.display()
        )));
    }
    fs::canonicalize(&path).map_err(|error| io_at(&path, error))
}

#[cfg(feature = "tensorrt-rtx")]
fn parse_precision(value: &str) -> RuntimeResult<vocal_tensorrt::PrecisionMode> {
    match value.trim().to_ascii_lowercase().as_str() {
        "fp32" | "float32" | "float" => Ok(vocal_tensorrt::PrecisionMode::Fp32),
        "fp16" | "float16" | "half" => Ok(vocal_tensorrt::PrecisionMode::Fp16),
        "bf16" | "bfloat16" => Ok(vocal_tensorrt::PrecisionMode::Bf16),
        _ => Err(RuntimeError::Config(format!(
            "invalid TensorRT precision: {value}"
        ))),
    }
}

#[cfg(any(test, feature = "tensorrt-rtx"))]
fn safe_component(value: &str) -> String {
    let sanitized: String = value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
                character
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = sanitized.trim_end_matches(['.', ' ']);
    let upper_stem = trimmed
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    let reserved = matches!(
        upper_stem.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    );
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.bytes().all(|b| b == b'.')
        || reserved
    {
        let digest = Sha256::digest(value.as_bytes());
        let mut hex = String::with_capacity(22);
        hex.push_str("model-");
        for byte in &digest[..8] {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    } else {
        trimmed.to_owned()
    }
}

#[cfg(feature = "tensorrt-rtx")]
fn load_valid_artifacts(manifest_path: &Path) -> Option<vocal_tensorrt::RvcTrtPipelineArtifacts> {
    let artifacts: vocal_tensorrt::RvcTrtPipelineArtifacts =
        serde_json::from_slice(&fs::read(manifest_path).ok()?).ok()?;
    let mut plans = vec![
        &artifacts.hubert_plan,
        &artifacts.rmvpe_plan,
        &artifacts.frontend_plan,
        &artifacts.synth_plan,
    ];
    if let Some(path) = artifacts.rmvpe_realtime_plan.as_ref() {
        plans.push(path);
    }
    if let Some(path) = artifacts.rmvpe_full_plan.as_ref() {
        plans.push(path);
    }
    if plans
        .iter()
        .all(|path| fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0))
    {
        Some(artifacts)
    } else {
        None
    }
}

#[cfg(feature = "tensorrt-rtx")]
fn relocate_artifacts(
    mut artifacts: vocal_tensorrt::RvcTrtPipelineArtifacts,
    from: &Path,
    to: &Path,
) -> vocal_tensorrt::RvcTrtPipelineArtifacts {
    fn move_path(path: &mut PathBuf, from: &Path, to: &Path) {
        if let Ok(relative) = path.strip_prefix(from) {
            *path = to.join(relative);
        }
    }
    move_path(&mut artifacts.hubert_plan, from, to);
    move_path(&mut artifacts.rmvpe_plan, from, to);
    if let Some(path) = artifacts.rmvpe_realtime_plan.as_mut() {
        move_path(path, from, to);
    }
    if let Some(path) = artifacts.rmvpe_full_plan.as_mut() {
        move_path(path, from, to);
    }
    move_path(&mut artifacts.frontend_plan, from, to);
    move_path(&mut artifacts.synth_plan, from, to);
    artifacts
}

#[cfg(any(test, feature = "tensorrt-rtx"))]
fn atomic_json_write<T: serde::Serialize>(path: &Path, value: &T) -> RuntimeResult<()> {
    static NEXT_JSON_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let bytes = serde_json::to_vec_pretty(value)?;
    let temp = path.with_extension(format!(
        "json.tmp-{}-{}",
        std::process::id(),
        NEXT_JSON_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let result = (|| -> RuntimeResult<()> {
        let mut file = fs::File::create(&temp).map_err(|error| io_at(&temp, error))?;
        file.write_all(&bytes)
            .map_err(|error| io_at(&temp, error))?;
        file.sync_all().map_err(|error| io_at(&temp, error))?;
        drop(file);
        fs::rename(&temp, path).map_err(|error| io_at(path, error))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc, Barrier,
        atomic::{AtomicUsize, Ordering},
    };

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            let unique = NEXT_STAGING_ID.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "vocal-pipeline-prep-{label}-{}-{unique}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn cancelled_waiter_does_not_need_the_build_lock() {
        let dir = TestDir::new("cancel-wait");
        let lock = dir.path().join("held.lock");
        let held = fs::File::create(&lock).unwrap();
        FileExt::lock_exclusive(&held).unwrap();
        let polls = std::cell::Cell::new(0);
        let result = build_or_reuse_locked(
            dir.path(),
            &lock,
            &dir.path().join("voice"),
            &|| {
                polls.set(polls.get() + 1);
                polls.get() > 1
            },
            || panic!("must not check cache"),
            |_| panic!("must not build"),
        );
        assert!(matches!(result,Err(crate::RuntimeError::State{state,..}) if state=="cancelled"));
        assert_eq!(polls.get(), 2);
    }

    #[test]
    fn cancellation_after_build_discards_staging_and_keeps_the_old_cache() {
        let dir = TestDir::new("cancel-publish");
        let parent = dir.path();
        let output = parent.join("voice");
        fs::create_dir(&output).unwrap();
        fs::write(output.join("prior"), b"old").unwrap();
        let cancelled = std::cell::Cell::new(false);
        let mut stage = None;
        let result = build_or_reuse_locked(
            parent,
            &parent.join("build.lock"),
            &output,
            &|| cancelled.get(),
            || false,
            |temp| {
                stage = Some(temp.to_owned());
                cancelled.set(true);
                Ok(false)
            },
        );
        assert!(matches!(result,Err(crate::RuntimeError::State{state,..}) if state=="cancelled"));
        assert!(!stage.unwrap().exists());
        assert!(output.join("prior").is_file());
    }

    #[test]
    fn concurrent_builders_compile_once_and_reuse_published_output() {
        let dir = TestDir::new("concurrent");
        let parent = dir.path().join("model-a");
        let lock_path = parent.join(".build-ref-deadbeef.lock");
        let output_dir = parent.join("ref-deadbeef");
        let manifest = output_dir.join("pipeline.json");

        let build_count = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(2));

        let handles: Vec<_> = (0..2)
            .map(|_| {
                let parent = parent.clone();
                let lock_path = lock_path.clone();
                let output_dir = output_dir.clone();
                let manifest = manifest.clone();
                let build_count = Arc::clone(&build_count);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    build_or_reuse_locked(
                        &parent,
                        &lock_path,
                        &output_dir,
                        &|| false,
                        || manifest.is_file(),
                        |temp_dir| {
                            build_count.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(40));
                            atomic_json_write(
                                &temp_dir.join("pipeline.json"),
                                &serde_json::json!({"ok": true}),
                            )?;
                            Ok(false)
                        },
                    )
                    .unwrap()
                })
            })
            .collect();

        let results: Vec<bool> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(build_count.load(Ordering::SeqCst), 1);
        assert!(results.contains(&false));
        assert!(results.contains(&true));
        assert!(manifest.is_file());
    }

    #[test]
    fn publish_replaces_existing_directory_via_stale_rename_and_sweeps() {
        let dir = TestDir::new("publish");
        let parent = dir.path().join("model-b");
        let lock_path = parent.join(".build-ref-1234.lock");
        let output_dir = parent.join("ref-1234");
        fs::create_dir_all(&output_dir).unwrap();
        fs::write(output_dir.join("old.txt"), b"v1").unwrap();

        let cached = build_or_reuse_locked(
            &parent,
            &lock_path,
            &output_dir,
            &|| false,
            || false,
            |temp_dir| {
                fs::write(temp_dir.join("new.txt"), b"v2").unwrap();
                Ok(false)
            },
        )
        .unwrap();
        assert!(!cached);
        assert!(output_dir.join("new.txt").is_file());
        assert!(!output_dir.join("old.txt").exists());
        let stale_left = fs::read_dir(&parent)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".stale-"))
            .count();
        assert_eq!(stale_left, 0);
    }

    #[test]
    fn another_profile_cannot_sweep_a_live_rollback() {
        let dir = TestDir::new("rollback");
        let parent = dir.path();
        let a = parent.join("a");
        let b = parent.join("b");
        fs::create_dir(&a).unwrap();
        fs::write(a.join("old"), b"previous").unwrap();
        let backup = rollback_path(parent, &a);
        fs::rename(&a, &backup).unwrap();
        build_or_reuse_locked(
            parent,
            &parent.join("b.lock"),
            &b,
            &|| false,
            || false,
            |_| Ok(false),
        )
        .unwrap();
        assert!(backup.join("old").is_file());
        // Simulate restarting A after a crash between the two renames.
        assert!(
            build_or_reuse_locked(
                parent,
                &parent.join("a.lock"),
                &a,
                &|| false,
                || a.join("old").exists(),
                |_| panic!("should recover the existing cache")
            )
            .unwrap()
        );
        assert!(publish_staged_dir(parent, &parent.join("missing"), &a).is_err());
        assert_eq!(fs::read(a.join("old")).unwrap(), b"previous");
    }

    #[test]
    fn pipeline_fingerprint_is_stable_and_path_representation_independent() {
        let dir = TestDir::new("fingerprint");
        let a = dir.path().join("model.vfrm");
        fs::write(&a, b"weights").unwrap();
        let meta1 = file_fingerprint_meta(&a).unwrap();
        let meta2 = file_fingerprint_meta(&a).unwrap();
        let gui = TensorRtPipelineConfig::default();

        let fp1 = compute_pipeline_fingerprint(PipelineFingerprintInputs {
            builder_fingerprint: "builder-1",
            build_json: b"{}",
            profile_json: b"{}",
            device: Some("RTX 3060"),
            runtime_dll_meta: Some((1234, Some(5678))),
            model_id: "voice",
            gui: &gui,
            sources: &[meta1],
        });
        let fp2 = compute_pipeline_fingerprint(PipelineFingerprintInputs {
            builder_fingerprint: "builder-1",
            build_json: b"{}",
            profile_json: b"{}",
            device: Some("RTX 3060"),
            runtime_dll_meta: Some((1234, Some(5678))),
            model_id: "voice",
            gui: &gui,
            sources: &[meta2],
        });
        assert_eq!(fp1.len(), 16);
        assert_eq!(fp1, fp2);
        assert_eq!(safe_component("a/b:c"), "a_b_c");
        assert_eq!(safe_component("default-v2"), "default-v2");
        for unsafe_id in ["", ".", "..", "...", "CON", "nul.txt", "voice. ", "COM1"] {
            let safe = safe_component(unsafe_id);
            assert!(
                safe.starts_with("model-") || (!safe.ends_with('.') && safe != "." && safe != ".."),
                "unsafe component {unsafe_id:?} produced {safe:?}"
            );
            assert!(!matches!(safe.as_str(), "." | ".." | ""));
        }
        assert!(is_managed_stale_dir_name(".stale-123-45"));
        assert!(!is_managed_stale_dir_name(".stale-user-dir"));
        assert!(!is_managed_stale_dir_name(".stale-123"));
        #[cfg(windows)]
        assert!(loaded_module_metadata("kernel32.dll").is_some());
        #[cfg(not(windows))]
        let _ = loaded_module_metadata("nonexistent_module.so");
    }

    #[test]
    fn sweep_stale_dirs_only_removes_managed_stale_directories() {
        let dir = TestDir::new("stale-sweep");
        let managed = dir.path().join(".stale-1234-7");
        let unrelated = dir.path().join(".stale-keep");
        fs::create_dir_all(&managed).unwrap();
        fs::create_dir_all(&unrelated).unwrap();
        sweep_stale_dirs(dir.path());
        assert!(!managed.exists());
        assert!(unrelated.exists());
    }
}
