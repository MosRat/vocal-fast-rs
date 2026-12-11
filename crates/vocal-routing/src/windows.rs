use crate::{
    A1Driver, A1Output, BANANA_DOWNLOAD_URL, BANANA_MANUAL_URL, RemoteControl, RoutingError,
    RoutingHelp, RoutingResult,
};
use libloading::os::windows::{
    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, Library,
};
use std::{
    ffi::{CString, c_char},
    os::windows::ffi::OsStrExt,
    path::{Path, PathBuf},
    ptr,
    sync::atomic::{AtomicBool, Ordering},
};
use winreg::{
    RegKey,
    enums::{HKEY_LOCAL_MACHINE, KEY_READ, KEY_WOW64_32KEY, KEY_WOW64_64KEY},
};

type Simple = unsafe extern "system" fn() -> i32;
type GetInt = unsafe extern "system" fn(*mut i32) -> i32;
type Run = unsafe extern "system" fn(i32) -> i32;
type GetFloat = unsafe extern "system" fn(*mut c_char, *mut f32) -> i32;
type GetString = unsafe extern "system" fn(*mut c_char, *mut u16) -> i32;
type SetParameters = unsafe extern "system" fn(*mut c_char) -> i32;
type SetParametersW = unsafe extern "system" fn(*mut u16) -> i32;
type SetParameterStringW = unsafe extern "system" fn(*mut c_char, *mut u16) -> i32;
type OutputGetDeviceNumber = unsafe extern "system" fn() -> i32;
type OutputGetDeviceDescW = unsafe extern "system" fn(i32, *mut i32, *mut u16, *mut u16) -> i32;
type GetLevel = unsafe extern "system" fn(i32, i32, *mut f32) -> i32;
static LOGGED_IN: AtomicBool = AtomicBool::new(false);

pub(crate) fn installation_directory() -> Option<PathBuf> {
    const KEY: &str =
        r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\VB:Voicemeeter {17359A74-1236-5467}";
    for view in [KEY_WOW64_32KEY, KEY_WOW64_64KEY] {
        if let Ok(key) =
            RegKey::predef(HKEY_LOCAL_MACHINE).open_subkey_with_flags(KEY, KEY_READ | view)
            && let Ok(path) = key.get_value::<String, _>("UninstallString")
        {
            // The official installer stores an executable path. Do not run
            // registry command strings or resolve a DLL through PATH/CWD.
            let path = PathBuf::from(path.trim().trim_matches('"'));
            if let Some(dir) = path.parent().filter(|dir| remote_dll(dir).is_file()) {
                return dir.canonicalize().ok();
            }
        }
    }
    for variable in ["ProgramFiles(x86)", "ProgramFiles"] {
        if let Some(base) = std::env::var_os(variable) {
            let dir = PathBuf::from(base).join("VB").join("Voicemeeter");
            if remote_dll(&dir).is_file() {
                return dir.canonicalize().ok();
            }
        }
    }
    None
}

fn remote_dll(directory: &Path) -> PathBuf {
    directory.join(if cfg!(target_pointer_width = "64") {
        "VoicemeeterRemote64.dll"
    } else {
        "VoicemeeterRemote.dll"
    })
}

/// Function pointers remain valid until after Logout; Windows LONG is i32
/// even on x64, and the SDK uses __stdcall (Rust's `system` ABI).
pub(crate) struct VoicemeeterRemote {
    _library: Library,
    logout: Simple,
    dirty: Simple,
    kind: GetInt,
    version: GetInt,
    run: Run,
    get: GetFloat,
    get_string: GetString,
    set: SetParameters,
    set_w: SetParametersW,
    set_string_w: SetParameterStringW,
    output_device_number: OutputGetDeviceNumber,
    output_device_desc: OutputGetDeviceDescW,
    level: GetLevel,
    logged_in: bool,
}

impl VoicemeeterRemote {
    pub(crate) fn load(directory: &Path) -> RoutingResult<Self> {
        // SAFETY: absolute installed DLL, dependency search restricted to its
        // own folder and System32; all signatures match the Remote C API.
        unsafe {
            let library = Library::load_with_flags(
                remote_dll(directory),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
            .map_err(|e| RoutingError::Library(e.to_string()))?;
            macro_rules! symbol {
                ($name:literal, $ty:ty) => {
                    *library
                        .get::<$ty>(concat!($name, "\0").as_bytes())
                        .map_err(|e| RoutingError::Library(e.to_string()))?
                };
            }
            let login = symbol!("VBVMR_Login", Simple);
            let remote = Self {
                logout: symbol!("VBVMR_Logout", Simple),
                dirty: symbol!("VBVMR_IsParametersDirty", Simple),
                kind: symbol!("VBVMR_GetVoicemeeterType", GetInt),
                version: symbol!("VBVMR_GetVoicemeeterVersion", GetInt),
                run: symbol!("VBVMR_RunVoicemeeter", Run),
                get: symbol!("VBVMR_GetParameterFloat", GetFloat),
                get_string: symbol!("VBVMR_GetParameterStringW", GetString),
                set: symbol!("VBVMR_SetParameters", SetParameters),
                set_w: symbol!("VBVMR_SetParametersW", SetParametersW),
                set_string_w: symbol!("VBVMR_SetParameterStringW", SetParameterStringW),
                output_device_number: symbol!(
                    "VBVMR_Output_GetDeviceNumber",
                    OutputGetDeviceNumber
                ),
                output_device_desc: symbol!("VBVMR_Output_GetDeviceDescW", OutputGetDeviceDescW),
                level: symbol!("VBVMR_GetLevel", GetLevel),
                _library: library,
                logged_in: false,
            };
            if LOGGED_IN
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return Err(RoutingError::Library(
                    "another routing manager owns the process-wide Remote API session".into(),
                ));
            }
            let code = login();
            if code < 0 {
                LOGGED_IN.store(false, Ordering::Release);
                return Err(RoutingError::Api {
                    operation: "Login".into(),
                    code,
                });
            }
            let mut remote = remote;
            remote.logged_in = true;
            Ok(remote)
        }
    }

    fn read_string(&self, parameter: &str) -> RoutingResult<Option<String>> {
        let name = CString::new(parameter).map_err(|e| RoutingError::Library(e.to_string()))?;
        let mut value = [0u16; 512];
        check(parameter, unsafe {
            (self.get_string)(name.as_ptr().cast_mut(), value.as_mut_ptr())
        })?;
        let value = utf16(&value);
        Ok((!value.is_empty()).then_some(value))
    }
}

impl Drop for VoicemeeterRemote {
    fn drop(&mut self) {
        if self.logged_in {
            unsafe {
                (self.logout)();
            }
            LOGGED_IN.store(false, Ordering::Release);
        }
    }
}

fn check(operation: &str, code: i32) -> RoutingResult<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(RoutingError::Api {
            operation: operation.into(),
            code,
        })
    }
}

impl RemoteControl for VoicemeeterRemote {
    fn edition(&mut self) -> RoutingResult<i32> {
        let mut kind = 0;
        let code = unsafe { (self.kind)(&mut kind) };
        if code == -2 || (code == 0 && kind == 0) {
            return Err(RoutingError::NotRunning);
        }
        check("GetVoicemeeterType", code)?;
        Ok(kind)
    }
    fn version(&mut self) -> RoutingResult<String> {
        let mut value = 0;
        check("GetVoicemeeterVersion", unsafe {
            (self.version)(&mut value)
        })?;
        let bytes = (value as u32).to_be_bytes();
        Ok(format!(
            "{}.{}.{}.{}",
            bytes[0], bytes[1], bytes[2], bytes[3]
        ))
    }
    fn start_banana(&mut self) -> RoutingResult<()> {
        // SDK RunVoicemeeter IDs differ from GetVoicemeeterType IDs:
        // 5 launches Banana x64, which still reports edition 2. Older DLLs
        // may reject the x64 launch ID; their Banana launch ID is 2.
        let code = unsafe {
            (self.run)(if cfg!(target_pointer_width = "64") {
                5
            } else {
                2
            })
        };
        check(
            "RunVoicemeeter",
            if code == -2 {
                unsafe { (self.run)(2) }
            } else {
                code
            },
        )
    }
    fn show_banana(&mut self) -> RoutingResult<()> {
        check("Command.Show", unsafe {
            (self.set)(c"Command.Show=1;".as_ptr().cast_mut())
        })
    }
    fn refresh(&mut self) -> RoutingResult<()> {
        let code = unsafe { (self.dirty)() };
        if code == -2 {
            Err(RoutingError::NotRunning)
        } else if code < 0 {
            check("IsParametersDirty", code)
        } else {
            Ok(())
        }
    }
    fn get_float(&mut self, parameter: &str) -> RoutingResult<f32> {
        let name = CString::new(parameter).map_err(|e| RoutingError::Library(e.to_string()))?;
        let mut value = 0.0;
        check(parameter, unsafe {
            (self.get)(name.as_ptr().cast_mut(), &mut value)
        })?;
        Ok(value)
    }
    fn set_floats(&mut self, parameters: &[(String, f32)]) -> RoutingResult<()> {
        let script = parameters
            .iter()
            .map(|(p, v)| format!("{p}={v};"))
            .collect::<String>();
        let script = CString::new(script).map_err(|e| RoutingError::Library(e.to_string()))?;
        check("SetParameters", unsafe {
            (self.set)(script.as_ptr().cast_mut())
        })
    }
    fn a1_device(&mut self) -> RoutingResult<Option<A1Output>> {
        let outputs = self.output_devices()?;
        self.a1_device_with_outputs(&outputs)
    }

    fn a1_device_with_outputs(&mut self, outputs: &[A1Output]) -> RoutingResult<Option<A1Output>> {
        let Some(name) = self.read_string("Bus[0].device.name")? else {
            return Ok(None);
        };
        // Query each of the 4 driver-specific parameters at most once rather
        // than issuing O(N) FFI string reads per output device.
        let selected_mme = self.read_string("Bus[0].device.mme").ok().flatten();
        let selected_wdm = self.read_string("Bus[0].device.wdm").ok().flatten();
        let selected_ks = self.read_string("Bus[0].device.ks").ok().flatten();
        let selected_asio = self.read_string("Bus[0].device.asio").ok().flatten();
        // Pass 1: exact driver-specific parameter match so a multi-driver
        // endpoint never resolves to the wrong driver that appears earlier.
        for output in outputs {
            let selected = match output.driver {
                A1Driver::Mme => selected_mme.as_deref(),
                A1Driver::Wdm => selected_wdm.as_deref(),
                A1Driver::Ks => selected_ks.as_deref(),
                A1Driver::Asio => selected_asio.as_deref(),
            };
            if selected.is_some_and(|selected| selected.trim().eq_ignore_ascii_case(&output.name)) {
                return Ok(Some(output.clone()));
            }
        }
        // Pass 2: fallback to generic Bus[0].device.name only when no
        // driver-specific match succeeded.
        for output in outputs {
            if output.name.eq_ignore_ascii_case(&name) {
                return Ok(Some(output.clone()));
            }
        }
        // Keep a selection visible even when a driver reports a descriptor
        // spelling that is not present in the current enumeration.
        Ok(Some(A1Output {
            id: format!("unknown:{name}"),
            name,
            hardware_id: String::new(),
            driver: A1Driver::Wdm,
        }))
    }

    fn output_devices(&mut self) -> RoutingResult<Vec<A1Output>> {
        let count = unsafe { (self.output_device_number)() };
        if count < 0 {
            return Err(RoutingError::Api {
                operation: "Output_GetDeviceNumber".into(),
                code: count,
            });
        }
        let mut devices = Vec::with_capacity(count as usize);
        for index in 0..count {
            let mut kind = 0;
            let mut name = [0u16; 512];
            let mut hardware_id = [0u16; 512];
            check("Output_GetDeviceDescW", unsafe {
                (self.output_device_desc)(
                    index,
                    &mut kind,
                    name.as_mut_ptr(),
                    hardware_id.as_mut_ptr(),
                )
            })?;
            let name = utf16(&name);
            if name.is_empty() {
                continue;
            }
            let hardware_id = utf16(&hardware_id);
            let driver = match kind {
                1 => A1Driver::Mme,
                3 => A1Driver::Wdm,
                4 => A1Driver::Ks,
                5 => A1Driver::Asio,
                other => {
                    tracing::debug!(kind = other, name = %name, "ignoring unsupported Voicemeeter output type");
                    continue;
                }
            };
            let key = if hardware_id.is_empty() {
                name.clone()
            } else {
                hardware_id.clone()
            };
            devices.push(A1Output {
                id: format!("{}:{key}", driver.parameter_suffix()),
                name,
                hardware_id,
                driver,
            });
        }
        Ok(devices)
    }

    fn set_a1_device(&mut self, device: Option<&A1Output>) -> RoutingResult<()> {
        match device {
            Some(device) => {
                if !device.is_valid() {
                    return Err(RoutingError::Verification(
                        "The selected A1 output descriptor is invalid".into(),
                    ));
                }
                let parameter = CString::new(format!(
                    "Bus[0].device.{}",
                    device.driver.parameter_suffix()
                ))
                .map_err(|e| RoutingError::Library(e.to_string()))?;
                let mut value = device
                    .name
                    .encode_utf16()
                    .chain(std::iter::once(0))
                    .collect::<Vec<_>>();
                check("SetParameterStringW", unsafe {
                    (self.set_string_w)(parameter.as_ptr().cast_mut(), value.as_mut_ptr())
                })
            }
            None => {
                let mut script = "Bus[0].device=\"\"".encode_utf16().collect::<Vec<_>>();
                script.push(0);
                check("SetParametersW", unsafe {
                    (self.set_w)(script.as_mut_ptr())
                })
            }
        }
    }
    fn levels(&mut self) -> (Option<f32>, Option<f32>) {
        let peak = |kind, start| {
            let mut maximum = 0.0f32;
            for channel in start..start + 2 {
                let mut value = 0.0;
                if unsafe { (self.level)(kind, channel, &mut value) } != 0 || !value.is_finite() {
                    return None;
                }
                maximum = maximum.max(value);
            }
            Some(maximum)
        };
        // Banana: physical strips occupy 6 channels, VAIO 8, AUX starts at 14;
        // each bus occupies 8 channels, B2 starts at 32.
        (peak(0, 14), peak(3, 32))
    }
}

fn utf16(value: &[u16]) -> String {
    let end = value.iter().position(|c| *c == 0).unwrap_or(value.len());
    String::from_utf16_lossy(&value[..end]).trim().to_owned()
}

pub(crate) fn open_help(help: RoutingHelp) -> RoutingResult<()> {
    use windows_sys::Win32::UI::{Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL};
    let (target, args) = match help {
        RoutingHelp::Download => (BANANA_DOWNLOAD_URL, None),
        RoutingHelp::Manual => (BANANA_MANUAL_URL, None),
        RoutingHelp::WindowsSound => ("control.exe", Some("mmsys.cpl")),
    };
    let wide = |s: &str| {
        std::ffi::OsStr::new(s)
            .encode_wide()
            .chain(Some(0))
            .collect::<Vec<_>>()
    };
    let target = wide(target);
    let verb = wide("open");
    let args = args.map(wide);
    let result = unsafe {
        ShellExecuteW(
            ptr::null_mut(),
            verb.as_ptr(),
            target.as_ptr(),
            args.as_ref().map_or(ptr::null(), |a| a.as_ptr()),
            ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    if result as isize <= 32 {
        Err(RoutingError::Library(format!(
            "Windows could not open routing help (code {})",
            result as isize
        )))
    } else {
        Ok(())
    }
}
