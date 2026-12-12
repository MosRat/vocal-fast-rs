//! Safe ownership wrappers for TensorRT runtime/context and CUDA resources.

use std::{
    collections::HashMap,
    ffi::CStr,
    fs,
    os::raw::c_void,
    path::{Path, PathBuf},
    ptr,
    sync::{Arc, Mutex, OnceLock, Weak},
    time::Instant,
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{error::NativeBuildError, ffi};
use sha2::{Digest, Sha256};

/// Deserialized TensorRT engine. A context borrows this value and therefore
/// cannot outlive the engine that owns it.
pub struct Runtime {
    raw: *mut ffi::Runtime,
    cache_key: RuntimeCacheKey,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct RuntimeCacheKey {
    canonical_path: PathBuf,
    file_size: u64,
    modified: SystemTime,
}

impl RuntimeCacheKey {
    fn jit_filename(&self, native_graphs: bool) -> String {
        #[cfg(windows)]
        let path = {
            use std::os::windows::ffi::OsStrExt;
            self.canonical_path
                .as_os_str()
                .encode_wide()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
        };
        #[cfg(unix)]
        let path = {
            use std::os::unix::ffi::OsStrExt;
            self.canonical_path.as_os_str().as_bytes()
        };
        let modified = match self.modified.duration_since(UNIX_EPOCH) {
            Ok(elapsed) => elapsed.as_nanos() as i128,
            Err(before_epoch) => -(before_epoch.duration().as_nanos() as i128),
        };
        let mut hash = Sha256::new();
        hash.update(b"vocal-trt-runtime-cache-v2");
        hash.update((path.len() as u64).to_le_bytes());
        hash.update(path);
        hash.update(self.file_size.to_le_bytes());
        hash.update(modified.to_le_bytes());
        hash.update([u8::from(native_graphs)]);
        format!("{:x}.jit", hash.finalize())
    }

    fn from_path(path: impl AsRef<Path>) -> Result<Self, NativeBuildError> {
        let canonical_path = fs::canonicalize(path)?;
        let metadata = fs::metadata(&canonical_path)?;
        Ok(Self {
            canonical_path,
            file_size: metadata.len(),
            modified: metadata.modified().unwrap_or(UNIX_EPOCH),
        })
    }
}

type RuntimeEntry = Arc<Mutex<Weak<Runtime>>>;
static SHARED_RUNTIME_CACHE: OnceLock<Mutex<HashMap<RuntimeCacheKey, RuntimeEntry>>> =
    OnceLock::new();

fn live_entry(entry: &RuntimeEntry) -> bool {
    Arc::strong_count(entry) > 1
        || entry
            .try_lock()
            .map_or(true, |runtime| runtime.strong_count() > 0)
}

unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

impl Runtime {
    pub(crate) fn workspace_size(&self) -> Result<usize, NativeBuildError> {
        usize::try_from(unsafe { ffi::vocal_trt_workspace_size(self.raw) })
            .map_err(|_| NativeBuildError::Api("invalid TensorRT workspace size".into()))
    }

    pub fn shared(path: impl AsRef<Path>) -> Result<Arc<Self>, NativeBuildError> {
        let key = RuntimeCacheKey::from_path(path)?;
        let cache = SHARED_RUNTIME_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let entry = {
            let mut entries = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            entries.retain(|_, entry| live_entry(entry));
            Arc::clone(entries.entry(key.clone()).or_default())
        };

        // Deduplicate only this plan's deserialization, outside the global
        // mutex. Failed loads release the gate and can be retried.
        let mut current = entry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(runtime) = current.upgrade() {
            return Ok(runtime);
        }
        let runtime = Arc::new(Self::load(&key.canonical_path)?);
        *current = Arc::downgrade(&runtime);
        Ok(runtime)
    }

    /// Remove dead and live entries from the process-wide plan cache. Existing
    /// `Arc<Runtime>` values remain valid; subsequent calls deserialize fresh
    /// engines when they are needed.
    pub fn clear_shared_cache() {
        if let Some(cache) = SHARED_RUNTIME_CACHE.get() {
            cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clear();
        }
    }

    pub fn shared_cache_len() -> usize {
        let Some(cache) = SHARED_RUNTIME_CACHE.get() else {
            return 0;
        };
        let mut entries = cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        entries.retain(|_, entry| live_entry(entry));
        entries.len()
    }
    pub fn load(path: impl AsRef<Path>) -> Result<Self, NativeBuildError> {
        let started = Instant::now();
        ffi::install_log_bridge();
        let cache_key = RuntimeCacheKey::from_path(path)?;
        let bytes = crate::cache_io::map(&cache_key.canonical_path)?;
        let (mut raw, mut error) = (ptr::null_mut(), ptr::null_mut());
        let code = unsafe {
            ffi::vocal_trt_runtime_load(bytes.as_ptr(), bytes.len(), &mut raw, &mut error)
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "runtime load failed",
            )))
        } else if raw.is_null() {
            Err(NativeBuildError::Api(
                "runtime load returned null handle".into(),
            ))
        } else {
            tracing::info!(path = %cache_key.canonical_path.display(), bytes = bytes.len(), elapsed_ms = started.elapsed().as_secs_f64() * 1000., "loaded TensorRT plan");
            Ok(Self { raw, cache_key })
        }
    }

    pub fn context(&self) -> Result<Context<'_>, NativeBuildError> {
        let (mut raw, mut error) = (ptr::null_mut(), ptr::null_mut());
        let code = unsafe { ffi::vocal_trt_context_create(self.raw, &mut raw, &mut error) };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "context creation failed",
            )))
        } else if raw.is_null() {
            Err(NativeBuildError::Api(
                "context creation returned null handle".into(),
            ))
        } else {
            Ok(Context {
                execution: ExecutionContext { raw },
                _runtime: self,
            })
        }
    }

    /// Create a context with TensorRT-RTX's internal CUDA graph strategy.
    /// Strategy `1` is `kWHOLE_GRAPH_CAPTURE`; `false` explicitly disables
    /// the strategy so callers can use the application-level CUDA Graph path.
    pub fn context_with_cuda_graphs(&self, enabled: bool) -> Result<Context<'_>, NativeBuildError> {
        Context::create_with_cuda_graphs(self, enabled)
    }
}

/// A context that owns a reference-counted runtime. This is the form used by
/// multi-engine pipelines, where several engines must live in one struct.
pub struct OwnedContext {
    // Drop the execution context before releasing its parent engine.
    execution: ExecutionContext,
    _runtime: Arc<Runtime>,
    runtime_cache_path: Option<PathBuf>,
    saved_cache_hash: Option<[u8; 32]>,
    // TensorRT keeps tensor addresses in the execution context.  Repeating
    // the FFI call for every binding on every callback is unnecessary when a
    // fixed profile reuses the same device allocations.  The cache is
    // invalidated by set_input_shape, because a shape transition is the
    // point where callers must establish the complete binding set again.
    bound_addresses: HashMap<String, usize>,
}

unsafe impl Send for OwnedContext {}

impl OwnedContext {
    /// Profiling is deliberately opt-in: TensorRT's layer profiler adds overhead.
    pub fn enable_profiling(&mut self, enabled: bool) {
        unsafe { ffi::vocal_trt_profile_enable(self.execution.raw, enabled as i32) }
    }
    pub fn layer_timings(&mut self) -> Vec<(String, f64)> {
        unsafe extern "C" fn collect(
            user: *mut c_void,
            name: *const std::os::raw::c_char,
            ms: f64,
        ) {
            let rows = unsafe { &mut *(user as *mut Vec<(String, f64)>) };
            rows.push((
                unsafe { std::ffi::CStr::from_ptr(name) }
                    .to_string_lossy()
                    .into_owned(),
                ms,
            ));
        }
        let mut rows = Vec::<(String, f64)>::new();
        unsafe {
            ffi::vocal_trt_profile_read(
                self.execution.raw,
                &mut rows as *mut _ as *mut c_void,
                collect,
            )
        };
        rows
    }
    pub fn create(runtime: Arc<Runtime>) -> Result<Self, NativeBuildError> {
        Self::create_with_cuda_graphs(runtime, false)
    }

    /// Create a context using TensorRT-RTX's JIT CUDA graph strategy when
    /// requested. The strategy owns capture/replay inside `enqueueV3` and does
    /// not require an externally captured CUDA stream.
    pub fn create_with_cuda_graphs(
        runtime: Arc<Runtime>,
        enabled: bool,
    ) -> Result<Self, NativeBuildError> {
        // SAFETY: a null workspace requests TensorRT-owned storage.
        unsafe { Self::with_workspace(runtime, enabled, None) }
    }

    /// # Safety
    /// The caller must retain the buffer until this context is destroyed
    /// and serialize all GPU use of the same activation storage.
    pub(crate) unsafe fn with_workspace(
        runtime: Arc<Runtime>,
        enabled: bool,
        workspace: Option<&CudaBuffer>,
    ) -> Result<Self, NativeBuildError> {
        let (address, capacity) = workspace.map_or((ptr::null_mut(), 0), |buf| {
            (buf.device_ptr(), buf.bytes as i64)
        });
        let started = Instant::now();
        let cache_path = crate::cache_io::runtime_root()
            .map(|root| root.join(runtime.cache_key.jit_filename(enabled)));
        let cached = cache_path.as_deref().and_then(|path| {
            // Reject oversized/corrupt files without allocating an unbounded
            // host buffer. SDK validation handles GPU/driver/version mismatch.
            fs::metadata(path)
                .ok()
                .filter(|m| m.len() > 0 && m.len() <= 512 * 1024 * 1024)?;
            crate::cache_io::map(path).ok()
        });
        let mut accepted = 0;
        let (mut raw, mut error) = (ptr::null_mut(), ptr::null_mut());
        let code = unsafe {
            ffi::vocal_trt_context_create_cached(
                runtime.raw,
                enabled as i32,
                cached.as_ref().map_or(ptr::null(), |bytes| bytes.as_ptr()),
                cached.as_ref().map_or(0, |bytes| bytes.len()),
                &mut accepted,
                address,
                capacity,
                &mut raw,
                &mut error,
            )
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "context creation failed",
            )))
        } else if raw.is_null() {
            Err(NativeBuildError::Api(
                "context creation returned null handle".into(),
            ))
        } else {
            let saved_cache_hash = cached
                .as_ref()
                .filter(|_| accepted != 0)
                .map(|bytes| Sha256::digest(&bytes[..]).into());
            drop(cached);
            let mut context = Self {
                execution: ExecutionContext { raw },
                _runtime: runtime,
                runtime_cache_path: cache_path,
                saved_cache_hash,
                bound_addresses: HashMap::new(),
            };
            tracing::info!(
                cache_accepted = accepted != 0,
                elapsed_ms = started.elapsed().as_secs_f64() * 1000.,
                "created TensorRT context"
            );
            context.persist_runtime_cache();
            if accepted == 0 && context.saved_cache_hash.is_some() {
                // First JIT contexts retain compiler state. After the cache
                // has been published, replace just this unused context with
                // one restored from kernels, before installing any bindings.
                // The engine/weights remain shared; failure keeps this context.
                context.release_jit_compiler_state(enabled, address, capacity);
            }
            Ok(context)
        }
    }

    fn release_jit_compiler_state(&mut self, enabled: bool, address: *mut c_void, capacity: i64) {
        let Some(path) = self.runtime_cache_path.as_deref() else {
            return;
        };
        let Ok(cached) = crate::cache_io::map(path) else {
            return;
        };
        let started = Instant::now();
        let (mut raw, mut error, mut accepted) = (ptr::null_mut(), ptr::null_mut(), 0);
        let code = unsafe {
            ffi::vocal_trt_context_create_cached(
                self._runtime.raw,
                enabled as i32,
                cached.as_ptr(),
                cached.len(),
                &mut accepted,
                address,
                capacity,
                &mut raw,
                &mut error,
            )
        };
        if code != 0 {
            let error = ffi::native_message(error, "restore compiled context failed");
            tracing::warn!(%error, "retaining original TensorRT context");
        } else if !raw.is_null() {
            if accepted != 0 {
                self.execution = ExecutionContext { raw };
                tracing::info!(
                    elapsed_ms = started.elapsed().as_secs_f64() * 1000.,
                    "released initial TensorRT JIT context"
                );
            } else {
                unsafe {
                    ffi::vocal_trt_context_free(raw);
                }
            }
        }
    }

    /// Save JIT kernels only at idle construction/worker-return boundaries.
    /// A disk/cache failure is an optimization miss, never an engine failure.
    pub fn persist_runtime_cache(&mut self) {
        let Some(path) = &self.runtime_cache_path else {
            return;
        };
        let result = (|| -> Result<(), NativeBuildError> {
            let (mut build, mut error) = (ptr::null_mut(), ptr::null_mut());
            if unsafe { ffi::vocal_trt_context_cache(self.execution.raw, &mut build, &mut error) }
                != 0
            {
                return Err(NativeBuildError::Api(ffi::native_message(
                    error,
                    "serialize runtime cache failed",
                )));
            }
            if build.is_null() {
                return Ok(());
            }
            struct Blob(*mut ffi::Build);
            impl Drop for Blob {
                fn drop(&mut self) {
                    unsafe {
                        ffi::vocal_trt_build_free(self.0);
                    }
                }
            }
            let build = Blob(build);
            let (mut data, mut len) = (ptr::null(), 0);
            if unsafe { ffi::vocal_trt_build_view(build.0, &mut data, &mut len) } != 0
                || data.is_null()
            {
                return Err(NativeBuildError::Api(
                    "runtime cache view unavailable".into(),
                ));
            }
            if len == 0 || len > 512 * 1024 * 1024 {
                return Err(NativeBuildError::Argument(
                    "runtime cache exceeds the disk size limit".into(),
                ));
            }
            let bytes = unsafe { std::slice::from_raw_parts(data, len) };
            let hash = Sha256::digest(bytes).into();
            if self.saved_cache_hash != Some(hash) {
                crate::cache_io::publish(path, bytes)?;
                self.saved_cache_hash = Some(hash);
                tracing::info!(path = %path.display(), bytes = len, "persisted TensorRT JIT cache");
            }
            Ok(())
        })();
        if let Err(error) = result {
            tracing::warn!(%error, "TensorRT runtime cache could not be saved");
        }
    }

    /// Query whether the next enqueue can be wrapped by an application-level
    /// CUDA stream capture. TensorRT-RTX internal graph mode generally makes
    /// this unnecessary; the query is used only for the explicit fallback.
    pub fn is_stream_capturable(&mut self, stream: &CudaStream) -> Result<bool, NativeBuildError> {
        let (mut capturable, mut error) = (0_i32, ptr::null_mut());
        let code = unsafe {
            ffi::vocal_trt_context_is_stream_capturable(
                self.execution.raw,
                stream.device_ptr(),
                &mut capturable,
                &mut error,
            )
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "query stream capturability failed",
            )))
        } else {
            Ok(capturable != 0)
        }
    }

    pub fn set_input_shape(&mut self, name: &str, dims: &[i64]) -> Result<(), NativeBuildError> {
        self.execution.set_input_shape(name, dims)?;
        self.bound_addresses.clear();
        Ok(())
    }

    /// # Safety
    /// The address must identify correctly sized, aligned device storage for this
    /// tensor and all enqueues using this binding must complete before it is freed.
    pub unsafe fn set_tensor_address(
        &mut self,
        name: &str,
        address: *mut c_void,
    ) -> Result<(), NativeBuildError> {
        unsafe { self.execution.set_tensor_address(name, address)? };
        self.bound_addresses
            .insert(name.to_owned(), address as usize);
        Ok(())
    }

    /// Set a binding only when its device pointer changed since the last
    /// shape configuration.  TensorRT retains addresses across enqueue calls,
    /// so this removes repeated name conversion and native FFI work from the
    /// fixed-profile hot path while preserving the explicit setter for callers
    /// that need unconditional rebinding.
    /// # Safety
    /// The address must identify correctly sized, aligned device storage for this
    /// tensor and all enqueues using this binding must complete before it is freed.
    pub unsafe fn set_tensor_address_cached(
        &mut self,
        name: &str,
        address: *mut c_void,
    ) -> Result<(), NativeBuildError> {
        let key = address as usize;
        if self.bound_addresses.get(name).copied() == Some(key) {
            return Ok(());
        }
        unsafe { self.set_tensor_address(name, address) }
    }

    pub fn tensor_shape(&mut self, name: &str) -> Result<Vec<i64>, NativeBuildError> {
        self.execution.tensor_shape(name)
    }

    /// Check whether an input/output tensor exists without asking TensorRT for
    /// a shape.  This is used for optional parity outputs so probing a
    /// production plan does not emit an internal TensorRT error.
    pub fn has_tensor(&mut self, name: &str) -> Result<bool, NativeBuildError> {
        let name = crate::cstring(name)?;
        let mut found = 0_i32;
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_trt_context_has_tensor(
                self.execution.raw,
                name.as_ptr(),
                &mut found,
                &mut error,
            )
        };
        if code != 0 {
            return Err(NativeBuildError::Api(ffi::native_message(
                error,
                "check tensor existence failed",
            )));
        }
        Ok(found != 0)
    }

    pub fn enqueue(&mut self, stream: &CudaStream) -> Result<(), NativeBuildError> {
        self.enqueue_named(stream, None)
    }

    /// Enqueue while emitting an NVTX host range for Nsight Systems. The range
    /// surrounds only the TensorRT enqueue call; CUDA events remain the source
    /// of GPU elapsed time.
    pub fn enqueue_named(
        &mut self,
        stream: &CudaStream,
        range_name: Option<&CStr>,
    ) -> Result<(), NativeBuildError> {
        self.execution.enqueue_named(stream, range_name)
    }
}

impl Drop for ExecutionContext {
    fn drop(&mut self) {
        unsafe { ffi::vocal_trt_context_free(self.raw) }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe { ffi::vocal_trt_runtime_free(self.raw) }
    }
}

pub struct Context<'runtime> {
    // Drop the execution context before releasing its parent engine.
    execution: ExecutionContext,
    _runtime: &'runtime Runtime,
}

impl Context<'_> {
    pub fn set_input_shape(&mut self, name: &str, dims: &[i64]) -> Result<(), NativeBuildError> {
        self.execution.set_input_shape(name, dims)
    }

    /// # Safety
    /// The address must identify correctly sized, aligned device storage for this
    /// tensor and all enqueues using this binding must complete before it is freed.
    pub unsafe fn set_tensor_address(
        &mut self,
        name: &str,
        address: *mut c_void,
    ) -> Result<(), NativeBuildError> {
        unsafe { self.execution.set_tensor_address(name, address) }
    }

    pub fn tensor_shape(&mut self, name: &str) -> Result<Vec<i64>, NativeBuildError> {
        self.execution.tensor_shape(name)
    }

    pub fn enqueue(&mut self, stream: &CudaStream) -> Result<(), NativeBuildError> {
        self.enqueue_named(stream, None)
    }

    pub fn enqueue_named(
        &mut self,
        stream: &CudaStream,
        range_name: Option<&CStr>,
    ) -> Result<(), NativeBuildError> {
        self.execution.enqueue_named(stream, range_name)
    }
}

struct ExecutionContext {
    raw: *mut ffi::Context,
}

impl ExecutionContext {
    fn set_input_shape(&mut self, name: &str, dims: &[i64]) -> Result<(), NativeBuildError> {
        let name = crate::cstring(name)?;
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_trt_set_input_shape(
                self.raw,
                name.as_ptr(),
                dims.as_ptr(),
                i32::try_from(dims.len())
                    .map_err(|_| NativeBuildError::Argument("rank exceeds i32".into()))?,
                &mut error,
            )
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "set input shape failed",
            )))
        } else {
            Ok(())
        }
    }

    unsafe fn set_tensor_address(
        &mut self,
        name: &str,
        address: *mut c_void,
    ) -> Result<(), NativeBuildError> {
        let name = crate::cstring(name)?;
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_trt_set_tensor_address(self.raw, name.as_ptr(), address, &mut error)
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "set tensor address failed",
            )))
        } else {
            Ok(())
        }
    }

    fn tensor_shape(&mut self, name: &str) -> Result<Vec<i64>, NativeBuildError> {
        let name = crate::cstring(name)?;
        let mut dimensions = [0_i64; 8];
        let (mut rank, mut error) = (0_i32, ptr::null_mut());
        let code = unsafe {
            ffi::vocal_trt_get_tensor_shape(
                self.raw,
                name.as_ptr(),
                dimensions.as_mut_ptr(),
                dimensions.len() as i32,
                &mut rank,
                &mut error,
            )
        };
        if code != 0 {
            return Err(NativeBuildError::Api(ffi::native_message(
                error,
                "get tensor shape failed",
            )));
        }
        Ok(dimensions[..usize::try_from(rank)
            .map_err(|_| NativeBuildError::Api("negative tensor rank".into()))?]
            .to_vec())
    }

    fn enqueue_named(
        &mut self,
        stream: &CudaStream,
        range_name: Option<&CStr>,
    ) -> Result<(), NativeBuildError> {
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_trt_enqueue_named(
                self.raw,
                stream.device_ptr(),
                range_name.map_or(ptr::null(), CStr::as_ptr),
                &mut error,
            )
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "enqueue failed",
            )))
        } else {
            Ok(())
        }
    }
}

impl<'runtime> Context<'runtime> {
    fn create_with_cuda_graphs(
        runtime: &'runtime Runtime,
        enabled: bool,
    ) -> Result<Self, NativeBuildError> {
        let (mut raw, mut error) = (ptr::null_mut(), ptr::null_mut());
        let code = unsafe {
            ffi::vocal_trt_context_create_with_options(
                runtime.raw,
                enabled as i32,
                &mut raw,
                &mut error,
            )
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "context creation failed",
            )))
        } else if raw.is_null() {
            Err(NativeBuildError::Api(
                "context creation returned null handle".into(),
            ))
        } else {
            Ok(Self {
                execution: ExecutionContext { raw },
                _runtime: runtime,
            })
        }
    }
}

pub struct CudaStream {
    handle: Arc<StreamHandle>,
    // A capture must finish on its initiating thread.
    _single_thread: std::marker::PhantomData<std::cell::Cell<()>>,
}

struct StreamHandle(*mut ffi::Stream);

// The handle is immutable. CUDA stream destruction happens once, when the
// last owner releases it. Shared owners stay private to the pipeline.
unsafe impl Send for StreamHandle {}
unsafe impl Sync for StreamHandle {}

impl CudaStream {
    pub fn new() -> Result<Self, NativeBuildError> {
        let (mut raw, mut error) = (ptr::null_mut(), ptr::null_mut());
        let code = unsafe { ffi::vocal_cuda_stream_create(&mut raw, &mut error) };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "cuda stream creation failed",
            )))
        } else if raw.is_null() {
            Err(NativeBuildError::Api(
                "cuda stream creation returned null handle".into(),
            ))
        } else {
            Ok(Self {
                handle: Arc::new(StreamHandle(raw)),
                _single_thread: std::marker::PhantomData,
            })
        }
    }

    pub(crate) fn share_for_capture(&self) -> Self {
        Self {
            handle: Arc::clone(&self.handle),
            _single_thread: std::marker::PhantomData,
        }
    }

    pub fn synchronize(&self) -> Result<(), NativeBuildError> {
        let mut error = ptr::null_mut();
        let code = unsafe { ffi::vocal_cuda_stream_sync(self.handle.0, &mut error) };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "cuda stream synchronize failed",
            )))
        } else {
            Ok(())
        }
    }

    pub(crate) fn wait_event(
        &self,
        event: &crate::timing::CudaEvent,
    ) -> Result<(), NativeBuildError> {
        let mut error = ptr::null_mut();
        let code =
            unsafe { ffi::vocal_cuda_stream_wait_event(self.handle.0, event.raw(), &mut error) };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "cuda stream wait_event failed",
            )))
        } else {
            Ok(())
        }
    }

    /// Begin a CUDA stream capture.  All TensorRT enqueues and device copies
    /// issued until [`CudaGraphCapture::finish`] become graph nodes.
    ///
    /// ```compile_fail,E0505
    /// use vocal_tensorrt::CudaStream;
    /// let stream = CudaStream::new().unwrap();
    /// let capture = stream.begin_capture().unwrap();
    /// drop(stream);
    /// capture.finish().unwrap();
    /// ```
    pub fn begin_capture(&self) -> Result<CudaGraphCapture<'_>, NativeBuildError> {
        let mut error = ptr::null_mut();
        let code = unsafe { ffi::vocal_cuda_graph_begin(self.handle.0, &mut error) };
        if code != 0 {
            return Err(NativeBuildError::Api(ffi::native_message(
                error,
                "CUDA graph capture begin failed",
            )));
        }
        Ok(CudaGraphCapture {
            stream: self,
            active: true,
        })
    }

    pub(crate) fn device_ptr(&self) -> *mut c_void {
        unsafe { ffi::vocal_cuda_stream_ptr(self.handle.0) }
    }

    pub(crate) fn native_handle(&self) -> *mut ffi::Stream {
        self.handle.0
    }
}

/// RAII guard for an active CUDA stream capture.  Dropping an unfinished
/// capture aborts it so a TensorRT enqueue error cannot poison the stream for
/// the next realtime block.
pub struct CudaGraphCapture<'stream> {
    stream: &'stream CudaStream,
    active: bool,
}

impl CudaGraphCapture<'_> {
    pub fn finish(mut self) -> Result<CudaGraphExec, NativeBuildError> {
        let mut raw = ptr::null_mut();
        let mut error = ptr::null_mut();
        let code = unsafe { ffi::vocal_cuda_graph_end(self.stream.handle.0, &mut raw, &mut error) };
        self.active = false;
        if code != 0 {
            return Err(NativeBuildError::Api(ffi::native_message(
                error,
                "CUDA graph capture end failed",
            )));
        }
        if raw.is_null() {
            return Err(NativeBuildError::Api(
                "CUDA graph capture returned null executable".into(),
            ));
        }
        Ok(CudaGraphExec { raw })
    }
}

impl Drop for CudaGraphCapture<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut error = ptr::null_mut();
        unsafe {
            let _ = ffi::vocal_cuda_graph_abort(self.stream.handle.0, &mut error);
            if !error.is_null() {
                ffi::vocal_trt_free_error(error);
            }
        }
    }
}

/// Instantiated CUDA graph executable.  It is shape- and pointer-specific;
/// callers must recapture after changing TensorRT dynamic shapes or bindings.
pub struct CudaGraphExec {
    raw: *mut ffi::CudaGraphExec,
}

unsafe impl Send for CudaGraphExec {}

impl CudaGraphExec {
    pub fn launch(&self, stream: &CudaStream) -> Result<(), NativeBuildError> {
        let mut error = ptr::null_mut();
        let code = unsafe { ffi::vocal_cuda_graph_launch(self.raw, stream.handle.0, &mut error) };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "CUDA graph launch failed",
            )))
        } else {
            Ok(())
        }
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        unsafe { ffi::vocal_cuda_graph_exec_destroy(self.raw) }
    }
}

impl Drop for StreamHandle {
    fn drop(&mut self) {
        unsafe { ffi::vocal_cuda_stream_destroy(self.0) }
    }
}

pub struct CudaBuffer {
    raw: *mut ffi::Memory,
    pub bytes: usize,
}

// Device allocations are owned by one pipeline worker.  Moving the owner is
// safe; callers must still provide their own synchronization for concurrent
// access, which this crate intentionally does not expose.
unsafe impl Send for CudaBuffer {}

/// Page-locked host allocation suitable for `cudaMemcpyAsync`. The allocation
/// is owned by Rust and remains live until the stream has consumed its bytes.
pub struct PinnedHostBuffer {
    raw: *mut ffi::HostMemory,
    pub bytes: usize,
}

unsafe impl Send for PinnedHostBuffer {}

impl PinnedHostBuffer {
    pub fn new(bytes: usize) -> Result<Self, NativeBuildError> {
        if bytes == 0 {
            return Err(NativeBuildError::Argument(
                "pinned host allocation size is zero".into(),
            ));
        }
        let (mut raw, mut error) = (ptr::null_mut(), ptr::null_mut());
        let code = unsafe { ffi::vocal_cuda_host_alloc(bytes, &mut raw, &mut error) };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "pinned host allocation failed",
            )))
        } else if raw.is_null() {
            Err(NativeBuildError::Api(
                "pinned host allocation returned null handle".into(),
            ))
        } else {
            // Zero-initialize once at allocation time so forming `&mut [f32]`
            // over pinned memory in `upload_f32_with` is always sound.
            unsafe {
                let ptr = ffi::vocal_cuda_host_ptr(raw) as *mut u8;
                if !ptr.is_null() {
                    std::ptr::write_bytes(ptr, 0, bytes);
                }
            }
            Ok(Self { raw, bytes })
        }
    }

    pub fn copy_from_f32(&mut self, data: &[f32]) -> Result<(), NativeBuildError> {
        let bytes = std::mem::size_of_val(data);
        if !cfg!(target_endian = "little") {
            return Err(NativeBuildError::Argument(
                "pinned host f32 staging requires a little-endian host".into(),
            ));
        }
        self.copy_from_bytes(unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes)
        })
    }

    pub fn copy_from_bytes(&mut self, data: &[u8]) -> Result<(), NativeBuildError> {
        if data.len() > self.bytes {
            return Err(NativeBuildError::Argument(
                "pinned host copy exceeds allocation".into(),
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                ffi::vocal_cuda_host_ptr(self.raw) as *mut u8,
                data.len(),
            );
        }
        Ok(())
    }

    fn raw(&self) -> *mut ffi::HostMemory {
        self.raw
    }

    fn copy_to_bytes(&self, destination: &mut [u8]) -> Result<(), NativeBuildError> {
        if destination.len() > self.bytes {
            return Err(NativeBuildError::Argument(
                "pinned host copy exceeds allocation".into(),
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                ffi::vocal_cuda_host_ptr(self.raw) as *const u8,
                destination.as_mut_ptr(),
                destination.len(),
            );
        }
        Ok(())
    }

    fn copy_to_f32(&self, destination: &mut [f32]) -> Result<(), NativeBuildError> {
        if !cfg!(target_endian = "little") {
            return Err(NativeBuildError::Argument(
                "pinned host f32 download requires a little-endian host".into(),
            ));
        }
        let bytes = std::mem::size_of_val(destination);
        if bytes > self.bytes {
            return Err(NativeBuildError::Argument(
                "pinned host copy exceeds allocation".into(),
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                ffi::vocal_cuda_host_ptr(self.raw) as *const u8,
                destination.as_mut_ptr() as *mut u8,
                bytes,
            );
        }
        Ok(())
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        unsafe { ffi::vocal_cuda_host_free(self.raw) }
    }
}

/// Small rotating staging pool. A stream synchronization at the end of each
/// pipeline call makes a three-slot ring sufficient for producer/consumer
/// overlap while also avoiding a heap allocation per callback.
pub struct PinnedHostRing {
    slots: Vec<PinnedHostBuffer>,
    next: usize,
}

impl PinnedHostRing {
    pub fn new(slot_count: usize, bytes: usize) -> Result<Self, NativeBuildError> {
        if slot_count == 0 {
            return Err(NativeBuildError::Argument(
                "pinned host ring must contain at least one slot".into(),
            ));
        }
        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            slots.push(PinnedHostBuffer::new(bytes)?);
        }
        Ok(Self { slots, next: 0 })
    }

    pub fn upload_f32(
        &mut self,
        destination: &CudaBuffer,
        data: &[f32],
        stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        let index = self.next;
        self.next = (self.next + 1) % self.slots.len();
        let slot = &mut self.slots[index];
        slot.copy_from_f32(data)?;
        destination.upload_async_pinned(slot, std::mem::size_of_val(data), stream)
    }

    /// Fill the next pinned slot directly in place and enqueue an async H2D
    /// transfer on `stream`, avoiding intermediate pageable host staging.
    pub fn upload_f32_with(
        &mut self,
        destination: &CudaBuffer,
        count: usize,
        stream: &CudaStream,
        fill: impl FnOnce(&mut [f32]),
    ) -> Result<usize, NativeBuildError> {
        self.upload_f32_rows(destination, count, 0, 1, stream, fill)
    }

    pub(crate) fn upload_f32_rows(
        &mut self,
        destination: &CudaBuffer,
        width: usize,
        skip: usize,
        rows: usize,
        stream: &CudaStream,
        fill: impl FnOnce(&mut [f32]),
    ) -> Result<usize, NativeBuildError> {
        let count = width
            .checked_mul(rows)
            .filter(|_| skip <= width && rows > 0)
            .ok_or_else(|| NativeBuildError::Argument("invalid pinned upload shape".into()))?;
        if !cfg!(target_endian = "little") {
            return Err(NativeBuildError::Argument(
                "pinned host f32 staging requires a little-endian host".into(),
            ));
        }
        let bytes = count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                NativeBuildError::Argument("pinned host upload size overflows".into())
            })?;
        let index = self.next;
        self.next = (self.next + 1) % self.slots.len();
        let slot = &mut self.slots[index];
        if bytes > slot.bytes {
            return Err(NativeBuildError::Argument(
                "pinned host upload exceeds allocation".into(),
            ));
        }
        if count > 0 {
            // SAFETY: `cudaHostAlloc` returns page-aligned host memory with at
            // least `slot.bytes >= bytes` writable bytes, and `&mut self`
            // guarantees exclusive host access to this slot before enqueueing.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(
                    ffi::vocal_cuda_host_ptr(slot.raw) as *mut f32,
                    count,
                )
            };
            fill(slice);
        }
        if skip == 0 {
            destination.upload_async_pinned(slot, bytes, stream)?;
        } else if skip < width {
            let mut error = ptr::null_mut();
            let code = unsafe {
                ffi::vocal_cuda_upload_rows(
                    destination.raw,
                    slot.raw(),
                    width * 4,
                    skip * 4,
                    rows,
                    stream.handle.0,
                    &mut error,
                )
            };
            if code != 0 {
                return Err(NativeBuildError::Api(ffi::native_message(
                    error,
                    "CUDA tail upload failed",
                )));
            }
        }
        Ok(index)
    }

    /// Copy a small control payload into pinned memory and enqueue it on the
    /// same stream as the inference graph. This avoids the implicit default
    /// stream synchronization of synchronous scalar uploads.
    pub fn upload_bytes(
        &mut self,
        destination: &CudaBuffer,
        data: &[u8],
        stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        let index = self.next;
        self.next = (self.next + 1) % self.slots.len();
        let slot = &mut self.slots[index];
        slot.copy_from_bytes(data)?;
        destination.upload_async_pinned(slot, data.len(), stream)
    }

    /// Queue a device-to-host copy into the next pinned slot. The caller must
    /// wait for `stream` before copying the slot into pageable output memory;
    /// the pipeline does that once for the complete graph and the final D2H.
    pub fn download_bytes_async(
        &mut self,
        source: &CudaBuffer,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<usize, NativeBuildError> {
        let index = self.next;
        self.next = (self.next + 1) % self.slots.len();
        let slot = &self.slots[index];
        if bytes > slot.bytes {
            return Err(NativeBuildError::Argument(
                "pinned host download exceeds allocation".into(),
            ));
        }
        source.download_async_pinned(slot, bytes, stream)?;
        Ok(index)
    }

    /// Copy a completed pinned slot into the caller's owned output buffer.
    pub fn copy_bytes(&self, index: usize, destination: &mut [u8]) -> Result<(), NativeBuildError> {
        let slot = self.slots.get(index).ok_or_else(|| {
            NativeBuildError::Argument("pinned host ring slot index out of range".into())
        })?;
        slot.copy_to_bytes(destination)
    }

    pub fn copy_f32(&self, index: usize, destination: &mut [f32]) -> Result<(), NativeBuildError> {
        let slot = self.slots.get(index).ok_or_else(|| {
            NativeBuildError::Argument("pinned host ring slot index out of range".into())
        })?;
        slot.copy_to_f32(destination)
    }
}

impl CudaBuffer {
    pub fn new(bytes: usize) -> Result<Self, NativeBuildError> {
        if bytes == 0 {
            return Err(NativeBuildError::Argument(
                "CUDA allocation size is zero".into(),
            ));
        }
        let (mut raw, mut error) = (ptr::null_mut(), ptr::null_mut());
        let code = unsafe { ffi::vocal_cuda_malloc(bytes, &mut raw, &mut error) };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "cuda allocation failed",
            )))
        } else if raw.is_null() {
            Err(NativeBuildError::Api(
                "cuda allocation returned null handle".into(),
            ))
        } else {
            Ok(Self { raw, bytes })
        }
    }

    pub fn device_ptr(&self) -> *mut c_void {
        unsafe { ffi::vocal_cuda_ptr(self.raw) }
    }

    pub(crate) fn native_handle(&self) -> *mut ffi::Memory {
        self.raw
    }

    pub(crate) fn device_ptr_offset(&self, offset_bytes: usize) -> *mut c_void {
        assert!(
            offset_bytes <= self.bytes,
            "CUDA buffer pointer offset exceeds allocation"
        );
        unsafe { (self.device_ptr() as *mut u8).add(offset_bytes) as *mut c_void }
    }

    pub fn zero(&self) -> Result<(), NativeBuildError> {
        let mut error = ptr::null_mut();
        let code = unsafe { ffi::vocal_cuda_memset(self.raw, 0, self.bytes, &mut error) };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "cuda memset failed",
            )))
        } else {
            Ok(())
        }
    }

    pub fn zero_async(&self, stream: &CudaStream) -> Result<(), NativeBuildError> {
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_cuda_memset_async(self.raw, 0, self.bytes, stream.handle.0, &mut error)
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "cuda memset async failed",
            )))
        } else {
            Ok(())
        }
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<(), NativeBuildError> {
        if data.len() > self.bytes {
            return Err(NativeBuildError::Argument(
                "host upload exceeds CUDA buffer".into(),
            ));
        }
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_cuda_upload(
                self.raw,
                data.as_ptr() as *const c_void,
                data.len(),
                &mut error,
            )
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "cuda upload failed",
            )))
        } else {
            Ok(())
        }
    }

    /// Upload a native-endian f32 slice without first allocating a temporary
    /// byte vector. All TensorRT pipeline public float bindings are FP32, and
    /// the CUDA shim copies the exact byte representation to the device.
    pub fn upload_f32(&self, data: &[f32]) -> Result<(), NativeBuildError> {
        if !cfg!(target_endian = "little") {
            let bytes = data
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>();
            return self.upload_bytes(&bytes);
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.upload_bytes(bytes)
    }

    /// Upload one i32 shape/control value without heap allocation.
    pub fn upload_i32(&self, value: i32) -> Result<(), NativeBuildError> {
        let bytes = value.to_le_bytes();
        self.upload_bytes(&bytes)
    }

    pub(crate) fn upload_async_pinned(
        &self,
        source: &PinnedHostBuffer,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        if bytes > self.bytes || bytes > source.bytes {
            return Err(NativeBuildError::Argument(
                "async pinned upload exceeds allocation".into(),
            ));
        }
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_cuda_upload_async(
                self.raw,
                0,
                source.raw(),
                0,
                bytes,
                stream.handle.0,
                &mut error,
            )
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "async pinned CUDA upload failed",
            )))
        } else {
            Ok(())
        }
    }

    pub(crate) fn download_async_pinned(
        &self,
        destination: &PinnedHostBuffer,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        if bytes > self.bytes || bytes > destination.bytes {
            return Err(NativeBuildError::Argument(
                "async pinned download exceeds allocation".into(),
            ));
        }
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_cuda_download_async(
                self.raw,
                0,
                destination.raw,
                0,
                bytes,
                stream.handle.0,
                &mut error,
            )
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "async pinned CUDA download failed",
            )))
        } else {
            Ok(())
        }
    }

    pub fn download_bytes(&self, data: &mut [u8]) -> Result<(), NativeBuildError> {
        if data.len() > self.bytes {
            return Err(NativeBuildError::Argument(
                "host download exceeds CUDA buffer".into(),
            ));
        }
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_cuda_download(
                self.raw,
                data.as_mut_ptr() as *mut c_void,
                data.len(),
                &mut error,
            )
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "cuda download failed",
            )))
        } else {
            Ok(())
        }
    }

    pub fn download_f32(&self, data: &mut [f32]) -> Result<(), NativeBuildError> {
        let bytes = std::mem::size_of_val(data);
        if bytes > self.bytes {
            return Err(NativeBuildError::Argument(
                "host download exceeds CUDA buffer".into(),
            ));
        }
        if !cfg!(target_endian = "little") {
            let mut raw = vec![0_u8; bytes];
            self.download_bytes(&mut raw)?;
            for (value, chunk) in data.iter_mut().zip(raw.as_chunks::<4>().0) {
                *value = f32::from_le_bytes(*chunk);
            }
            return Ok(());
        }
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_cuda_download(
                self.raw,
                data.as_mut_ptr() as *mut c_void,
                bytes,
                &mut error,
            )
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "cuda f32 download failed",
            )))
        } else {
            Ok(())
        }
    }

    pub(crate) fn device_copy_from(
        &self,
        source: &Self,
        destination_offset: usize,
        source_offset: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_cuda_device_copy(
                self.raw,
                destination_offset,
                source.raw,
                source_offset,
                bytes,
                stream.handle.0,
                &mut error,
            )
        };
        if code != 0 {
            Err(NativeBuildError::Api(ffi::native_message(
                error,
                "CUDA device copy failed",
            )))
        } else {
            Ok(())
        }
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        unsafe { ffi::vocal_cuda_free(self.raw) }
    }
}

#[cfg(test)]
mod cache_key_tests {
    use super::*;

    #[test]
    fn jit_cache_name_is_stable_and_selects_graph_mode() {
        let key = RuntimeCacheKey {
            canonical_path: PathBuf::from("plan"),
            file_size: 123,
            modified: UNIX_EPOCH,
        };
        #[cfg(windows)]
        let expected = "c67f38e9956e26a0ab8c3729511b8b527dad2b60b667912aaab901f9aeabc648.jit";
        #[cfg(unix)]
        let expected = "978b4e4e6431069bb213c67bf1b133d8084a2e8bb4bb43681268e0a366aa948b.jit";
        assert_eq!(key.jit_filename(false), expected);
        assert_ne!(key.jit_filename(true), expected);
    }
}
