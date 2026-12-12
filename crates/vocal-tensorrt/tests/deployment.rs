//! Run build helper regressions even on hosts with no NVIDIA SDK installed.
#[allow(dead_code)]
#[path = "../build_support.rs"]
mod build_support;
#[path = "../../build-support/runtime_dll.rs"]
mod runtime_dll;

use std::fs;
use std::time::{Duration, SystemTime};

#[test]
fn sdk_headers_choose_the_linked_abi() {
    let abi = |version| {
        build_support::sdk_abi(&format!(
            "#define TRT_MAJOR_RTX 1\r\n  #define TRT_MINOR_RTX  {version} // minor\r\n"
        ))
    };
    assert_eq!(abi(7), Some("1_7"));
    assert_eq!(abi(6), Some("1_6"));
    assert_eq!(abi(8), None);
    assert_eq!(build_support::sdk_abi("#define TRT_MAJOR_RTX 1"), None);
    assert_eq!(build_support::sdk_abi("#define NV_TENSORRT_MAJOR 10"), None);
}

#[test]
fn deployment_replaces_equal_size_changes_and_preserves_unchanged_files() {
    let root = std::env::temp_dir().join(format!(
        "vocal-deploy-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let bin = root.join("bin");
    fs::create_dir_all(&bin).unwrap();
    let source = root.join("runtime.dll");
    let target = bin.join("runtime.dll");
    let mut bytes = vec![1; 256 * 1024 + 13];
    fs::write(&source, &bytes).unwrap();
    runtime_dll::deploy(&source, &bin).unwrap();
    assert_eq!(fs::read(&target).unwrap(), bytes);

    *bytes.last_mut().unwrap() = 2;
    fs::write(&source, &bytes).unwrap();
    runtime_dll::deploy(&source, &bin).unwrap();
    assert_eq!(fs::read(&target).unwrap(), bytes);

    let marker = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    fs::File::options()
        .write(true)
        .open(&target)
        .unwrap()
        .set_modified(marker)
        .unwrap();
    runtime_dll::deploy(&source, &bin).unwrap();
    assert_eq!(fs::metadata(&target).unwrap().modified().unwrap(), marker);

    fs::remove_file(&source).unwrap();
    assert!(runtime_dll::deploy(&source, &bin).is_err());
    assert_eq!(fs::read(&target).unwrap(), bytes);
    fs::remove_dir_all(root).unwrap();
}
