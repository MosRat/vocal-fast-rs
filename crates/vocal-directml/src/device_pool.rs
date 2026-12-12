//! Control-plane reuse only. Weak entries never keep an unloaded GPU alive.
use super::{DeviceHandle, DirectMlDevice};
use crate::{DirectMlConfig, DirectMlError};
use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock, Weak},
};

type Key = (String, bool);
static DEVICES: OnceLock<Mutex<HashMap<Key, Weak<DeviceHandle>>>> = OnceLock::new();

pub(super) fn acquire(config: &DirectMlConfig) -> Result<DirectMlDevice, DirectMlError> {
    // Resolving an index here avoids reusing the wrong device if DXGI's order
    // changes. Persisted IDs are preferred throughout the GUI/runtime path.
    let id = if let Some(id) = &config.adapter_id {
        id.clone()
    } else {
        crate::enumerate_adapters()?
            .into_iter()
            .find(|a| a.adapter_index == config.adapter_index)
            .ok_or_else(|| DirectMlError::Config("DirectML adapter index is unavailable".into()))?
            .id
    };
    let key = (id.to_ascii_lowercase(), config.debug_layer);
    let mut cache = DEVICES
        .get_or_init(Default::default)
        .lock()
        .map_err(|_| DirectMlError::Runtime("DirectML device cache lock poisoned".into()))?;
    cache.retain(|_, device| device.strong_count() != 0);
    #[cfg(directml_native)]
    if let Some(device) = cache.get(&key).and_then(Weak::upgrade) {
        let mut error = std::ptr::null_mut();
        let status = super::check(
            unsafe { crate::ffi::vdml_device_status(device.raw, &mut error) },
            error,
        );
        if status.is_ok() {
            drop(cache);
            let (mut raw, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
            // The Arc keeps the immutable adapter interfaces alive. A new queue
            // lets compilation proceed without taking the live runner's lock.
            super::check(
                unsafe { crate::ffi::vdml_device_fork(device.raw, &mut raw, &mut error) },
                error,
            )?;
            return Ok(DirectMlDevice(
                std::sync::Arc::new(DeviceHandle {
                    raw,
                    lock: Mutex::new(()),
                    name: device.name.clone(),
                }),
                config.execution.clone(),
            ));
        }
        tracing::warn!(?status, "replacing removed DirectML device");
    }
    let device = DirectMlDevice::with_adapter(config.adapter_index, Some(&id), config.debug_layer)?;
    cache.insert(key, std::sync::Arc::downgrade(&device.0));
    Ok(device)
}

#[cfg(all(test, directml_native))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a DirectML hardware adapter"]
    fn reused_adapters_have_independent_command_resources_and_weak_ownership() {
        let config = DirectMlConfig::default();
        let first = acquire(&config).unwrap();
        let second = acquire(&config).unwrap();
        assert_eq!(first.adapter_name(), second.adapter_name());
        let _busy = first.0.lock.lock().unwrap();
        assert!(second.0.lock.try_lock().is_ok());
        drop(_busy);
        let weak = std::sync::Arc::downgrade(&first.0);
        let debug = acquire(&DirectMlConfig {
            debug_layer: true,
            ..config
        })
        .unwrap();
        assert!(!std::sync::Arc::ptr_eq(&first.0, &debug.0));
        drop((first, second));
        assert!(weak.upgrade().is_none());
    }
}
