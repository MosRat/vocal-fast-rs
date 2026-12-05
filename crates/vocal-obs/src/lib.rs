//! Thin OBS Studio audio filter plugin (`vocal-fast-obs.dll`).
//!
//! - Uses Rust `raw-dylib` against OBS 30.0.0 ABI (compatible with OBS 30–33+;
//!   no OBS SDK or `obs.lib` required at build time).
//! - Dynamically loads external `vocal_fast_core.dll` from the Vocal Fast
//!   installation via `runtime-pointer.json` + `LoadLibraryExW`.
//! - Never registers a global allocator or global tracing subscriber.
//! - Catches panics at every `extern "C"` boundary (`release-plugin` profile
//!   uses `panic = "unwind"`).

#[cfg(windows)]
mod core_loader;
#[cfg(windows)]
mod filter;
#[cfg(windows)]
mod obs_ffi;
#[cfg(windows)]
mod vf_abi;

#[cfg(windows)]
mod exports {
    use std::ffi::{c_char, c_void};

    use crate::core_loader::{init_core, shutdown_core};
    use crate::filter::register_voice_filter;
    use crate::obs_ffi::{
        LIBOBS_API_VER_30_0_0, LOG_INFO, free_locale, get_module_ptr, lookup_locale_string,
        obs_get_version, obs_log, set_locale, set_module_ptr,
    };

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_module_set_pointer(module: *mut c_void) {
        let _ = std::panic::catch_unwind(|| set_module_ptr(module));
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_current_module() -> *mut c_void {
        std::panic::catch_unwind(get_module_ptr).unwrap_or(std::ptr::null_mut())
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_module_ver() -> u32 {
        LIBOBS_API_VER_30_0_0
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_module_set_locale(locale: *const c_char) {
        let _ = std::panic::catch_unwind(|| set_locale(locale));
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_module_free_locale() {
        let _ = std::panic::catch_unwind(free_locale);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_module_get_string(
        lookup_string: *const c_char,
        translated_string: *mut *const c_char,
    ) -> bool {
        std::panic::catch_unwind(|| lookup_locale_string(lookup_string, translated_string))
            .unwrap_or(false)
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_module_load() -> bool {
        std::panic::catch_unwind(|| {
            let host_ver = unsafe { obs_get_version() };
            obs_log(
                LOG_INFO,
                &format!(
                    "loading Vocal Fast OBS plugin (plugin_abi=30.0.0 host_obs={}.{}.{})",
                    (host_ver >> 24) & 0xFF,
                    (host_ver >> 16) & 0xFF,
                    host_ver & 0xFFFF
                ),
            );
            init_core();
            register_voice_filter();
            true
        })
        .unwrap_or(false)
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_module_unload() {
        let _ = std::panic::catch_unwind(|| {
            shutdown_core();
            free_locale();
        });
    }
}
