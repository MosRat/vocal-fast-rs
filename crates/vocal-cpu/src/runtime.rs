use crate::{
    CpuConfig, CpuError, CpuQuantization, CpuQuantizedOperator, ffi, planner, quantization,
};
use std::{
    collections::BTreeMap,
    ffi::{CStr, c_void},
    ptr::NonNull,
};
use vocal_graph::graph::{GraphBuilder, Tensor};

pub struct CpuGraph {
    native: NonNull<c_void>,
    // Native constant views borrow these allocations. Drop destroys the graph
    // before Rust drops any fields. Moving a Vec never moves its backing bytes.
    _constants: Vec<Vec<u8>>,
    inputs: BTreeMap<String, (usize, Tensor)>,
    outputs: BTreeMap<String, Tensor>,
    nodes: Vec<(String, String)>,
    profile: bool,
    quantized: Vec<(u32, String, usize, usize)>,
    calibration_only: bool,
    binding_scratch: Vec<ffi::Binding>,
    seen_scratch: Vec<bool>,
}
// The graph is exclusively owned and all execution methods require &mut self.
unsafe impl Send for CpuGraph {}
impl Drop for CpuGraph {
    fn drop(&mut self) {
        unsafe {
            ffi::vocal_cpu_destroy(self.native.as_ptr());
        }
    }
}
#[derive(Default)]
pub struct CpuOutput {
    pub tensors: BTreeMap<String, Vec<u8>>,
    dtypes: BTreeMap<String, vocal_graph::graph::DType>,
}
impl CpuOutput {
    pub fn f32(&self, name: &str) -> Result<Vec<f32>, CpuError> {
        if self.dtypes.get(name) != Some(&vocal_graph::graph::DType::F32) {
            return Err(CpuError::Runtime(format!("output {name} is not FP32")));
        }
        let data = self
            .tensors
            .get(name)
            .ok_or_else(|| CpuError::Runtime(format!("missing output {name}")))?;
        Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect())
    }
}
#[derive(Clone, Debug, serde::Serialize)]
pub struct CpuNodeTiming {
    /// Empty for standalone graphs; set when graph timings join a pipeline.
    pub stage: String,
    pub id: usize,
    pub operator: String,
    pub name: String,
    pub implementation: String,
    pub ms: f64,
}
impl CpuGraph {
    /// Owned tensor/workspace/parameter bytes. Excludes primitive JIT metadata,
    /// allocator overhead, FFT plans, thread stacks, and model file mappings.
    pub fn memory_usage(&self) -> ffi::CpuMemory {
        let mut memory = ffi::CpuMemory::default();
        // SAFETY: Graph is alive and the ABI writes a complete owned structure.
        unsafe { ffi::vocal_cpu_memory(self.native.as_ptr(), &mut memory) };
        memory
    }
    /// Run disjoint jobs synchronously on the existing oneDNN pool.
    pub(crate) fn parallel<T: Send>(
        &mut self,
        jobs: &mut [T],
        run: fn(&mut T),
    ) -> Result<(), CpuError> {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Work<T> {
            jobs: *mut T,
            run: fn(&mut T),
            failed: AtomicBool,
        }
        unsafe extern "C" fn invoke<T>(ptr: *mut c_void, i: i32) {
            // SAFETY: parallel_for calls each job index exactly once, then joins
            // all participants before the stack descriptor or slice expires.
            let work = unsafe { &*ptr.cast::<Work<T>>() };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                (work.run)(unsafe { &mut *work.jobs.add(i as usize) });
            }))
            .is_err()
            {
                work.failed.store(true, Ordering::Relaxed);
            }
        }
        let mut work = Work {
            jobs: jobs.as_mut_ptr(),
            run,
            failed: AtomicBool::new(false),
        };
        let count = i32::try_from(jobs.len())
            .map_err(|_| CpuError::Config("too many retrieval jobs".into()))?;
        let rc = unsafe {
            ffi::vocal_cpu_parallel(
                self.native.as_ptr(),
                count,
                std::ptr::from_mut(&mut work).cast(),
                invoke::<T>,
            )
        };
        if rc != 0 || work.failed.load(Ordering::Relaxed) {
            return Err(CpuError::Runtime("CPU parallel job failed".into()));
        }
        Ok(())
    }

    pub fn compile(builder: GraphBuilder, config: &CpuConfig) -> Result<Self, CpuError> {
        Self::compile_impl(builder, config, None, false, None)
    }
    pub fn compile_calibration(
        builder: GraphBuilder,
        config: &CpuConfig,
        recipe: &CpuQuantization,
    ) -> Result<Self, CpuError> {
        Self::compile_impl(builder, config, Some(recipe), true, None)
    }
    pub fn compile_quantized(
        builder: GraphBuilder,
        config: &CpuConfig,
        recipe: &CpuQuantization,
    ) -> Result<Self, CpuError> {
        Self::compile_impl(builder, config, Some(recipe), false, None)
    }
    pub(crate) fn compile_impl(
        builder: GraphBuilder,
        config: &CpuConfig,
        recipe: Option<&CpuQuantization>,
        calibration_only: bool,
        pool_owner: Option<&Self>,
    ) -> Result<Self, CpuError> {
        config.validate()?;
        if let Some(recipe) = recipe {
            recipe.validate()?;
        }
        if !builder.feedback.borrow().is_empty() {
            return Err(CpuError::Config(
                "CPU state feedback must be managed by the pipeline".into(),
            ));
        }
        let marks = builder.outputs.into_inner();
        if marks.is_empty() {
            return Err(CpuError::Config("graph has no outputs".into()));
        }
        let original_ids = marks.iter().map(|(_, t)| t.id).collect::<Vec<_>>();
        let mut nodes = builder.nodes.into_inner();
        crate::validation::validate(&nodes, &original_ids)?;
        if let Some(recipe) = recipe.filter(|r| r.fold_deconvolution_batchnorm) {
            quantization::fold_deconv_batchnorm(&mut nodes, &original_ids, recipe);
        }
        let (nodes, ids) = planner::lower(
            nodes,
            &original_ids,
            config.fuse,
            config.fuse_channel_norm,
            config.convolution.fuse_residual,
        );
        let mut quantized = Vec::new();
        let mut quantization = Vec::new();
        if let Some(recipe) = recipe {
            for (id, n) in nodes.iter().enumerate() {
                let Some(name) = quantization::operator_name(&nodes, n) else {
                    continue;
                };
                let Some(rule) = recipe.rule(&name) else {
                    continue;
                };
                let x = &nodes[n.inputs[0] as usize].tensor;
                let channels = if matches!(
                    n.op,
                    vocal_graph::graph::Op::Conv | vocal_graph::graph::Op::Deconv
                ) {
                    x.shape[1]
                } else {
                    *x.shape.last().unwrap()
                };
                let values = if calibration_only {
                    &[][..]
                } else {
                    recipe
                        .calibration
                        .get(&name)
                        .filter(|v| v.len() == channels)
                        .ok_or_else(|| {
                            CpuError::Config(format!(
                                "missing or incompatible calibration for {name}"
                            ))
                        })?
                        .as_slice()
                };
                quantization.push(ffi::Quantization {
                    id: id as u32,
                    mode: if calibration_only { 1 } else { 2 },
                    smooth_alpha: rule.smooth_alpha.unwrap_or(-1.),
                    input_max: values.as_ptr(),
                    channels,
                });
                quantized.push((
                    id as u32,
                    name,
                    channels,
                    nodes[n.inputs[1] as usize].tensor.elements(),
                ));
            }
        }
        let raw = nodes
            .iter()
            .map(ffi::Node::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(target_arch = "x86_64")]
        let avx2 = config.avx2
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        let attention = ffi::Attention {
            mode: match config.attention.mode {
                crate::CpuAttentionMode::Dense => 0,
                crate::CpuAttentionMode::Online => 1,
            },
            query_tile: config.attention.query_tile as u32,
            key_tile: config.attention.key_tile as u32,
            token_major_output: config.attention.token_major_output,
        };
        let mut retained = vec![0u8; nodes.len()];
        let native = NonNull::new(unsafe {
            ffi::vocal_cpu_create(
                raw.as_ptr(),
                raw.len(),
                ids.as_ptr(),
                ids.len(),
                config.threads,
                config.spin_wait_us,
                config.pin_to_performance_cores,
                avx2,
                config.profile,
                config.channels_last,
                config.fuse,
                config.fuse_linear_gelu,
                config.fast_tensor_io,
                match config.linear_mode {
                    crate::CpuLinearMode::Matmul => 0,
                    crate::CpuLinearMode::InnerProduct => 1,
                    crate::CpuLinearMode::Pointwise1d => 2,
                    crate::CpuLinearMode::Hybrid => 3,
                },
                &ffi::Convolution {
                    mode: match config.convolution.mode {
                        crate::CpuConvolutionMode::Direct => 0,
                        crate::CpuConvolutionMode::Matmul1d => 1,
                        crate::CpuConvolutionMode::Pointwise1d => 2,
                    },
                    fuse_gelu: config.convolution.fuse_gelu,
                    fuse_residual: config.convolution.fuse_residual,
                },
                &attention,
                quantization.as_ptr(),
                quantization.len(),
                retained.as_mut_ptr(),
                // Native construction copies the shared_ptr while this graph is borrowed.
                pool_owner.map_or(std::ptr::null(), |owner| owner.native.as_ptr()),
            )
        })
        .ok_or_else(ffi::error)?;
        let inputs: BTreeMap<String, (usize, Tensor)> = nodes
            .iter()
            .filter(|n| matches!(n.op, vocal_graph::graph::Op::Input))
            .enumerate()
            .map(|(idx, n)| (n.name.clone(), (idx, n.tensor.clone())))
            .collect();
        let input_count = inputs.len();
        let outputs = marks
            .into_iter()
            .zip(ids)
            .map(|((name, mut t), id)| {
                t.id = id;
                (name, t)
            })
            .collect();
        Ok(Self {
            native,
            inputs,
            outputs,
            nodes: nodes
                .iter()
                .map(|n| {
                    (
                        format!("{:?}", n.op),
                        quantization::operator_name(&nodes, n).unwrap_or_else(|| n.name.clone()),
                    )
                })
                .collect(),
            _constants: nodes
                .into_iter()
                .zip(retained)
                .filter_map(|(node, keep)| (keep != 0).then_some(node.data))
                .collect(),
            profile: config.profile,
            quantized,
            calibration_only,
            binding_scratch: Vec::with_capacity(input_count),
            seen_scratch: vec![false; input_count],
        })
    }
    /// Read per-channel absmax collected before FP32 operators execute. This
    /// diagnostic path is excluded from quantized replay and latency benchmarks.
    pub fn calibration(&self) -> Result<BTreeMap<String, Vec<f32>>, CpuError> {
        if !self.calibration_only {
            return Err(CpuError::Config(
                "graph is not collecting calibration".into(),
            ));
        }
        self.quantized
            .iter()
            .map(|(id, name, channels, _)| {
                let mut values = vec![0.; *channels];
                if unsafe {
                    ffi::vocal_cpu_calibration(
                        self.native.as_ptr(),
                        *id,
                        values.as_mut_ptr(),
                        *channels,
                    )
                } != 0
                {
                    return Err(ffi::error());
                }
                Ok((name.clone(), values))
            })
            .collect()
    }
    pub fn quantized_operators(&self) -> Vec<CpuQuantizedOperator> {
        if self.calibration_only {
            return Vec::new();
        }
        self.quantized
            .iter()
            .map(|(id, name, _, weight_elements)| CpuQuantizedOperator {
                name: name.clone(),
                weight_elements: *weight_elements,
                // SAFETY: Owned native kernel string lives until graph destruction.
                implementation: unsafe {
                    CStr::from_ptr(ffi::vocal_cpu_implementation(self.native.as_ptr(), *id))
                }
                .to_string_lossy()
                .into_owned(),
            })
            .collect()
    }
    pub fn input_names(&self) -> impl Iterator<Item = &str> {
        self.inputs.keys().map(String::as_str)
    }
    fn execute(&mut self, bindings: &[(&str, &[u8])]) -> Result<(), CpuError> {
        self.binding_scratch.clear();
        self.seen_scratch.fill(false);
        let mut seen_count = 0usize;
        for &(name, data) in bindings {
            let (slot, t) = self
                .inputs
                .get(name)
                .ok_or_else(|| CpuError::Config(format!("unknown input {name}")))?;
            if data.len() != t.elements() * t.dtype.bytes() || self.seen_scratch[*slot] {
                return Err(CpuError::Config(format!("invalid input binding {name}")));
            }
            self.seen_scratch[*slot] = true;
            seen_count += 1;
            self.binding_scratch.push(ffi::Binding {
                id: t.id,
                data: data.as_ptr(),
                bytes: data.len(),
            });
        }
        if seen_count != self.inputs.len() {
            return Err(CpuError::Config("missing CPU input binding".into()));
        }
        if unsafe {
            ffi::vocal_cpu_run(
                self.native.as_ptr(),
                self.binding_scratch.as_ptr(),
                self.binding_scratch.len(),
            )
        } != 0
        {
            return Err(ffi::error());
        }
        Ok(())
    }
    /// Copy a marked FP32 output directly into caller-owned reusable storage.
    /// No temporary byte tensor or byte-to-float conversion is allocated.
    pub fn run_f32_into(
        &mut self,
        bindings: &[(&str, &[u8])],
        name: &str,
        destination: &mut Vec<f32>,
    ) -> Result<(), CpuError> {
        let tensor = self
            .outputs
            .get(name)
            .ok_or_else(|| CpuError::Config(format!("unknown CPU output {name}")))?;
        if tensor.dtype != vocal_graph::graph::DType::F32 {
            return Err(CpuError::Config(format!("CPU output {name} is not FP32")));
        }
        let (id, elements) = (tensor.id, tensor.elements());
        self.execute(bindings)?;
        destination.resize(elements, 0.);
        // SAFETY: The native copy writes exactly `elements * sizeof(f32)`
        // bytes to this initialized, exclusively borrowed FP32 allocation.
        if unsafe {
            ffi::vocal_cpu_output(
                self.native.as_ptr(),
                id,
                destination.as_mut_ptr().cast(),
                std::mem::size_of_val(destination.as_slice()),
            )
        } != 0
        {
            return Err(ffi::error());
        }
        Ok(())
    }
    pub fn run(&mut self, bindings: &[(&str, &[u8])]) -> Result<CpuOutput, CpuError> {
        self.execute(bindings)?;
        let mut result = CpuOutput::default();
        for (name, t) in &self.outputs {
            let mut data = vec![0; t.elements() * t.dtype.bytes()];
            if unsafe {
                ffi::vocal_cpu_output(self.native.as_ptr(), t.id, data.as_mut_ptr(), data.len())
            } != 0
            {
                return Err(ffi::error());
            }
            result.tensors.insert(name.clone(), data);
            result.dtypes.insert(name.clone(), t.dtype);
        }
        Ok(result)
    }
    pub fn timings(&self) -> Vec<CpuNodeTiming> {
        if !self.profile {
            return vec![];
        }
        self.nodes
            .iter()
            .enumerate()
            .map(|(id, (operator, name))| CpuNodeTiming {
                stage: String::new(),
                id,
                operator: operator.clone(),
                name: name.clone(),
                // Diagnostic only; the returned string belongs to this graph.
                implementation: unsafe {
                    CStr::from_ptr(ffi::vocal_cpu_implementation(
                        self.native.as_ptr(),
                        id as u32,
                    ))
                }
                .to_string_lossy()
                .into_owned(),
                ms: unsafe { ffi::vocal_cpu_node_ms(self.native.as_ptr(), id as u32) },
            })
            .filter(|n| n.ms > 0.)
            .collect()
    }
}
pub(crate) fn bytes(values: &[f32]) -> &[u8] {
    // Byte slice is borrowed only during a synchronous native run.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

#[test]
fn equal_thread_settings_do_not_serialize_independent_pipelines() {
    use std::{sync::mpsc, time::Duration};
    let compile = || {
        let graph = GraphBuilder::default();
        let input = graph.input("x", &[1, 2], vocal_graph::graph::DType::F32);
        graph.mark("y", &graph.leaky(&input, 0.1));
        CpuGraph::compile(
            graph,
            &CpuConfig {
                threads: 2,
                ..CpuConfig::default()
            },
        )
        .unwrap()
    };
    let mut first = compile();
    let mut second = compile();
    let (started, active) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    let (finished, observed) = mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            first
                .parallel(&mut [Some((started, wait)), None], |job| {
                    if let Some((started, wait)) = job {
                        started.send(()).unwrap();
                        let _ = wait.recv_timeout(Duration::from_secs(10));
                    }
                })
                .unwrap();
        });
        active.recv_timeout(Duration::from_secs(5)).unwrap();
        scope.spawn(move || {
            second.parallel(&mut [0, 0], |x| *x += 1).unwrap();
            let _ = finished.send(());
        });
        let result = observed.recv_timeout(Duration::from_secs(5));
        let _ = release.send(());
        result.expect("second pool waited for the first pool's job slot");
    });
}
