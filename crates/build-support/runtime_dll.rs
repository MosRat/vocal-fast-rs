//! Stream DLL comparisons and publish a complete replacement in one rename.
//! Shared by the CPU, DirectML and TensorRT Windows build scripts.
use std::{
    fs,
    io::{self, Read},
    path::Path,
};

pub fn deploy(source: &Path, directory: &Path) -> io::Result<()> {
    let target = directory.join(source.file_name().expect("runtime DLL file name"));
    let mut input = fs::File::open(source)?;
    if let Ok(mut existing) = fs::File::open(&target)
        && input.metadata()?.len() == existing.metadata()?.len()
    {
        // An SDK update can replace a DLL with a different binary of the same size.
        let mut left = vec![0u8; 256 * 1024];
        let mut right = vec![0u8; left.len()];
        loop {
            let read = input.read(&mut left)?;
            if read == 0 {
                return Ok(());
            }
            existing.read_exact(&mut right[..read])?;
            if left[..read] != right[..read] {
                break;
            }
        }
    }
    drop(input);
    // A same-directory rename publishes the entire file at once even if a
    // parallel Cargo build reads it or a previous deployment was interrupted.
    let temp = target.with_extension(format!("{}.tmp", std::process::id()));
    let result = fs::copy(source, &temp).and_then(|_| fs::rename(&temp, &target));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}
