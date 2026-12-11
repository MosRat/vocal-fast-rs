//! Fixed-shape, source-independent operator graph. Shape errors are rejected
//! before DirectML receives descriptors; constants have their execution dtype.
use crate::{GraphError, Precision};
use std::cell::RefCell;
use std::collections::HashMap;
use vocal_model::{ModelPackage, TensorDType};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DType {
    F32 = 1,
    F16 = 2,
    I32 = 3,
    U32 = 4,
    U8 = 5,
}
impl From<Precision> for DType {
    fn from(p: Precision) -> Self {
        match p {
            Precision::Fp32 => Self::F32,
            Precision::Fp16 => Self::F16,
        }
    }
}
impl DType {
    pub fn bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::U8 => 1,
            _ => 4,
        }
    }
}
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub enum Op {
    Input = 0,
    Constant,
    Reshape,
    Transpose,
    Cast,
    Add,
    Sub,
    Mul,
    Div,
    Max = 10,
    Min,
    Relu,
    Leaky,
    Tanh,
    Sigmoid,
    Gelu,
    Exp,
    Log,
    Sqrt,
    Floor = 21,
    Sin,
    Matmul,
    Conv,
    Deconv,
    Softmax,
    Sum,
    Mean,
    ReduceMax,
    Gather,
    GatherElements,
    Slice,
    Concat,
    Cumsum = 35,
    Greater,
    Less,
    Select,
    Gru = 40,
    Pool,
    TopK,
    Round,
    Equals = 45,
    StftMel = 50,
    Norm = 51,
    AddLeaky = 52,
    LinearBias = 53,
    Attention = 54,
}
#[derive(Clone, Debug)]
pub struct Tensor {
    pub id: u32,
    pub shape: Vec<usize>,
    pub dtype: DType,
}
impl Tensor {
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}
pub struct Node {
    pub op: Op,
    pub tensor: Tensor,
    pub inputs: Vec<u32>,
    pub attrs: Vec<i32>,
    pub values: [f32; 4],
    pub data: Vec<u8>,
    pub name: String,
}
/// Descriptor shared by the CPU and DirectML native bridges.
/// The source node owns all pointed-to buffers through the compile call.
#[repr(C)]
pub struct NativeNode {
    pub op: u32,
    pub dtype: u32,
    pub rank: u32,
    pub shape: [u32; 8],
    pub inputs: *const u32,
    pub input_count: usize,
    pub attrs: *const i32,
    pub attr_count: usize,
    pub values: [f32; 4],
    pub data: *const u8,
    pub data_bytes: usize,
}
impl TryFrom<&Node> for NativeNode {
    type Error = crate::GraphError;

    fn try_from(node: &Node) -> Result<Self, Self::Error> {
        let dims = &node.tensor.shape;
        let mut shape = [1; 8];
        if dims.len() > shape.len() {
            return Err(crate::GraphError::Graph(
                "tensor rank exceeds native descriptor capacity".into(),
            ));
        }
        for (dst, &src) in shape.iter_mut().zip(dims) {
            *dst = u32::try_from(src)
                .map_err(|_| crate::GraphError::Graph("tensor dimension exceeds u32".into()))?;
        }
        Ok(Self {
            op: node.op as u32,
            dtype: node.tensor.dtype as u32,
            rank: dims.len() as u32,
            shape,
            inputs: node.inputs.as_ptr(),
            input_count: node.inputs.len(),
            attrs: node.attrs.as_ptr(),
            attr_count: node.attrs.len(),
            values: node.values,
            data: node.data.as_ptr(),
            data_bytes: node.data.len(),
        })
    }
}

#[derive(Default)]
pub struct GraphBuilder {
    pub nodes: RefCell<Vec<Node>>,
    pub outputs: RefCell<Vec<(String, Tensor)>>,
    pub feedback: RefCell<Vec<(Tensor, usize)>>,
    parameters: RefCell<HashMap<(String, u32), Tensor>>,
}
#[derive(Default)]
pub struct NodeAttributes {
    pub attrs: Vec<i32>,
    pub values: [f32; 4],
    pub data: Vec<u8>,
    pub name: String,
}

pub struct ConvGeometry {
    pub strides: [usize; 2],
    pub dilations: [usize; 2],
    pub padding: [usize; 2],
    pub groups: usize,
    pub deconv: bool,
    pub output_padding: [usize; 2],
}

impl GraphBuilder {
    /// An internal graph output is copied back to this input after dispatch.
    /// It is neither uploaded nor read back during inference.
    pub fn feedback(&self, input: &Tensor, next: &Tensor) {
        assert_eq!(input.shape, next.shape);
        assert_eq!(input.dtype, next.dtype);
        let output = self.outputs.borrow().len();
        self.outputs
            .borrow_mut()
            .push((format!("__state_{output}"), next.clone()));
        self.feedback.borrow_mut().push((input.clone(), output));
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "preserve the positional public API"
    )]
    pub fn node(
        &self,
        op: Op,
        inputs: &[&Tensor],
        shape: Vec<usize>,
        dtype: DType,
        attrs: Vec<i32>,
        values: [f32; 4],
        data: Vec<u8>,
        name: String,
    ) -> Tensor {
        self.add_node(
            op,
            inputs,
            shape,
            dtype,
            NodeAttributes {
                attrs,
                values,
                data,
                name,
            },
        )
    }
    pub fn add_node(
        &self,
        op: Op,
        inputs: &[&Tensor],
        shape: Vec<usize>,
        dtype: DType,
        NodeAttributes {
            attrs,
            values,
            data,
            name,
        }: NodeAttributes,
    ) -> Tensor {
        assert!(!shape.is_empty() && shape.len() <= 8 && shape.iter().all(|n| *n > 0));
        assert!(
            shape
                .iter()
                .try_fold(1usize, |a, b| a.checked_mul(*b))
                .is_some()
        );
        let mut nodes = self.nodes.borrow_mut();
        let t = Tensor {
            id: nodes.len() as u32,
            shape,
            dtype,
        };
        nodes.push(Node {
            op,
            tensor: t.clone(),
            inputs: inputs.iter().map(|t| t.id).collect(),
            attrs,
            values,
            data,
            name,
        });
        t
    }
    pub fn input(&self, name: &str, shape: &[usize], dtype: DType) -> Tensor {
        self.add_node(
            Op::Input,
            &[],
            shape.to_vec(),
            dtype,
            NodeAttributes {
                name: name.into(),
                ..Default::default()
            },
        )
    }
    pub fn constant(&self, data: &[f32], shape: &[usize], p: Precision) -> Tensor {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        let bytes = match p {
            Precision::Fp32 => {
                if cfg!(target_endian = "little") {
                    let mut out = vec![0_u8; std::mem::size_of_val(data)];
                    // SAFETY: `f32` has no invalid bit patterns and `out` has
                    // exact byte length `data.len() * 4`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            data.as_ptr().cast::<u8>(),
                            out.as_mut_ptr(),
                            out.len(),
                        );
                    }
                    out
                } else {
                    let mut out = Vec::with_capacity(data.len() * 4);
                    for &v in data {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    out
                }
            }
            Precision::Fp16 => {
                let mut out = Vec::with_capacity(data.len() * 2);
                for &v in data {
                    out.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
                }
                out
            }
        };
        self.add_node(
            Op::Constant,
            &[],
            shape.to_vec(),
            p.into(),
            NodeAttributes {
                data: bytes,
                ..Default::default()
            },
        )
    }
    pub fn integers(&self, data: &[i32], shape: &[usize]) -> Tensor {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        let bytes = if cfg!(target_endian = "little") {
            let mut out = vec![0_u8; std::mem::size_of_val(data)];
            // SAFETY: `i32` has no invalid bit patterns and `out` has exact
            // byte length `data.len() * 4`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    out.as_mut_ptr(),
                    out.len(),
                );
            }
            out
        } else {
            let mut out = Vec::with_capacity(data.len() * 4);
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        self.add_node(
            Op::Constant,
            &[],
            shape.to_vec(),
            DType::I32,
            NodeAttributes {
                data: bytes,
                ..Default::default()
            },
        )
    }
    pub fn scalar(&self, value: f32, p: Precision) -> Tensor {
        self.constant(&[value], &[1], p)
    }
    pub fn parameter(
        &self,
        package: &ModelPackage,
        name: &str,
        p: Precision,
    ) -> Result<Tensor, GraphError> {
        let key = (name.to_string(), DType::from(p) as u32);
        if let Some(t) = self.parameters.borrow().get(&key) {
            return Ok(t.clone());
        }
        let weight = resolve_weight(package, name)?;
        let shape = weight.shape.iter().map(|n| *n as usize).collect::<Vec<_>>();
        let t = if (weight.dtype == TensorDType::F16 && p == Precision::Fp16)
            || (weight.dtype == TensorDType::F32 && p == Precision::Fp32)
        {
            self.add_node(
                Op::Constant,
                &[],
                shape,
                p.into(),
                NodeAttributes {
                    data: weight.data.clone(),
                    name: name.into(),
                    ..Default::default()
                },
            )
        } else {
            let tensor = self.constant(&weight_f32(package, name)?, &shape, p);
            // Keep canonical names across dtype conversion so backend recipes
            // and diagnostics can identify the same parameter in every cache.
            self.nodes.borrow_mut()[tensor.id as usize].name = name.into();
            tensor
        };
        self.parameters.borrow_mut().insert(key, t.clone());
        Ok(t)
    }
    pub fn reshape(&self, x: &Tensor, shape: &[usize]) -> Tensor {
        assert_eq!(x.elements(), shape.iter().product::<usize>());
        self.add_node(
            Op::Reshape,
            &[x],
            shape.to_vec(),
            x.dtype,
            NodeAttributes::default(),
        )
    }
    pub fn transpose(&self, x: &Tensor, order: &[usize]) -> Tensor {
        assert_eq!(x.shape.len(), order.len());
        self.add_node(
            Op::Transpose,
            &[x],
            order.iter().map(|i| x.shape[*i]).collect(),
            x.dtype,
            NodeAttributes {
                attrs: order.iter().map(|i| *i as i32).collect(),
                ..Default::default()
            },
        )
    }
    pub fn cast(&self, x: &Tensor, dtype: DType) -> Tensor {
        if x.dtype == dtype {
            return x.clone();
        }
        self.add_node(
            Op::Cast,
            &[x],
            x.shape.clone(),
            dtype,
            NodeAttributes::default(),
        )
    }
    pub fn unary(&self, op: Op, x: &Tensor) -> Tensor {
        self.add_node(
            op,
            &[x],
            x.shape.clone(),
            x.dtype,
            NodeAttributes {
                values: [0.1, 0., 0., 0.],
                ..Default::default()
            },
        )
    }
    pub fn leaky(&self, x: &Tensor, alpha: f32) -> Tensor {
        self.add_node(
            Op::Leaky,
            &[x],
            x.shape.clone(),
            x.dtype,
            NodeAttributes {
                values: [alpha, 0., 0., 0.],
                ..Default::default()
            },
        )
    }
    pub fn binary(&self, op: Op, a: &Tensor, b: &Tensor) -> Tensor {
        assert_eq!(a.dtype, b.dtype, "binary {op:?} dtype mismatch");
        let shape = broadcast_shape(&a.shape, &b.shape);
        let dtype = if matches!(op, Op::Greater | Op::Less | Op::Equals) {
            DType::U8
        } else {
            a.dtype
        };
        self.add_node(op, &[a, b], shape, dtype, NodeAttributes::default())
    }
    pub fn add(&self, a: &Tensor, b: &Tensor) -> Tensor {
        self.binary(Op::Add, a, b)
    }
    pub fn sub(&self, a: &Tensor, b: &Tensor) -> Tensor {
        self.binary(Op::Sub, a, b)
    }
    pub fn mul(&self, a: &Tensor, b: &Tensor) -> Tensor {
        self.binary(Op::Mul, a, b)
    }
    pub fn div(&self, a: &Tensor, b: &Tensor) -> Tensor {
        self.binary(Op::Div, a, b)
    }
    pub fn scale(&self, x: &Tensor, s: f32) -> Tensor {
        let p = if x.dtype == DType::F16 {
            Precision::Fp16
        } else {
            Precision::Fp32
        };
        self.mul(x, &self.scalar(s, p))
    }
    pub fn reduce(&self, op: Op, x: &Tensor, axes: &[usize]) -> Tensor {
        let mut shape = x.shape.clone();
        for a in axes {
            shape[*a] = 1;
        }
        self.add_node(
            op,
            &[x],
            shape,
            x.dtype,
            NodeAttributes {
                attrs: axes.iter().map(|i| *i as i32).collect(),
                ..Default::default()
            },
        )
    }
    pub fn softmax(&self, x: &Tensor, axis: usize) -> Tensor {
        self.add_node(
            Op::Softmax,
            &[x],
            x.shape.clone(),
            x.dtype,
            NodeAttributes {
                attrs: vec![axis as i32],
                ..Default::default()
            },
        )
    }
    pub fn matmul(&self, a: &Tensor, b: &Tensor, transpose_b: bool) -> Tensor {
        assert_eq!(a.dtype, b.dtype);
        let ar = a.shape.len();
        let br = b.shape.len();
        let k = b.shape[br - if transpose_b { 1 } else { 2 }];
        assert_eq!(a.shape[ar - 1], k);
        let mut shape = broadcast_shape(&a.shape[..ar - 2], &b.shape[..br - 2]);
        shape.extend([
            a.shape[ar - 2],
            b.shape[br - if transpose_b { 2 } else { 1 }],
        ]);
        self.add_node(
            Op::Matmul,
            &[a, b],
            shape,
            a.dtype,
            NodeAttributes {
                attrs: vec![i32::from(transpose_b)],
                ..Default::default()
            },
        )
    }
    pub fn slice(
        &self,
        x: &Tensor,
        axis: usize,
        start: usize,
        count: usize,
        stride: i32,
    ) -> Tensor {
        assert!(count > 0 && start < x.shape[axis]);
        let end = start as i64 + (count as i64 - 1) * stride as i64;
        assert!(end >= 0 && end < x.shape[axis] as i64);
        let mut shape = x.shape.clone();
        shape[axis] = count;
        self.add_node(
            Op::Slice,
            &[x],
            shape,
            x.dtype,
            NodeAttributes {
                attrs: vec![axis as i32, start as i32, stride],
                ..Default::default()
            },
        )
    }
    pub fn concat(&self, xs: &[Tensor], axis: usize) -> Tensor {
        let mut shape = xs[0].shape.clone();
        shape[axis] = 0;
        for x in xs {
            for a in 0..shape.len() {
                if a != axis {
                    assert_eq!(shape[a], x.shape[a]);
                }
            }
            assert_eq!(x.dtype, xs[0].dtype);
            shape[axis] += x.shape[axis];
        }
        self.add_node(
            Op::Concat,
            &xs.iter().collect::<Vec<_>>(),
            shape,
            xs[0].dtype,
            NodeAttributes {
                attrs: vec![axis as i32],
                ..Default::default()
            },
        )
    }
    pub fn gather(&self, x: &Tensor, indices: &Tensor, axis: usize) -> Tensor {
        let mut shape = x.shape[..axis].to_vec();
        shape.extend(&indices.shape);
        shape.extend(&x.shape[axis + 1..]);
        self.add_node(
            Op::Gather,
            &[x, indices],
            shape,
            x.dtype,
            NodeAttributes {
                attrs: vec![axis as i32, indices.shape.len() as i32],
                ..Default::default()
            },
        )
    }
    pub fn gather_elements(&self, x: &Tensor, indices: &Tensor, axis: usize) -> Tensor {
        assert_eq!(x.shape.len(), indices.shape.len());
        self.add_node(
            Op::GatherElements,
            &[x, indices],
            indices.shape.clone(),
            x.dtype,
            NodeAttributes {
                attrs: vec![axis as i32],
                ..Default::default()
            },
        )
    }
    pub fn select(&self, c: &Tensor, a: &Tensor, b: &Tensor) -> Tensor {
        assert_eq!(a.dtype, b.dtype);
        let shape = broadcast_shape(&c.shape, &broadcast_shape(&a.shape, &b.shape));
        self.add_node(
            Op::Select,
            &[c, a, b],
            shape,
            a.dtype,
            NodeAttributes::default(),
        )
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "preserve the positional public API"
    )]
    pub fn conv(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: Option<&Tensor>,
        strides: [usize; 2],
        dilations: [usize; 2],
        padding: [usize; 2],
        groups: usize,
        deconv: bool,
        output_padding: [usize; 2],
    ) -> Tensor {
        self.convolution(
            x,
            w,
            b,
            ConvGeometry {
                strides,
                dilations,
                padding,
                groups,
                deconv,
                output_padding,
            },
        )
    }
    pub fn convolution(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: Option<&Tensor>,
        ConvGeometry {
            strides,
            dilations,
            padding,
            groups,
            deconv,
            output_padding,
        }: ConvGeometry,
    ) -> Tensor {
        assert_eq!(x.shape.len(), 4);
        assert_eq!(w.shape.len(), 4);
        assert_eq!(x.dtype, w.dtype);
        let mut shape = vec![
            x.shape[0],
            if deconv {
                w.shape[1] * groups
            } else {
                w.shape[0]
            },
        ];
        for i in 0..2 {
            let kernel = (w.shape[i + 2] - 1) * dilations[i] + 1;
            shape.push(if deconv {
                (x.shape[i + 2] - 1) * strides[i] + kernel + output_padding[i] - padding[i] * 2
            } else {
                (x.shape[i + 2] + padding[i] * 2 - kernel) / strides[i] + 1
            });
        }
        let mut inputs = vec![x, w];
        if let Some(b) = b {
            inputs.push(b);
        }
        let attrs = strides
            .into_iter()
            .chain(dilations)
            .chain(padding)
            .chain(output_padding)
            .chain([groups])
            .map(|n| n as i32)
            .collect();
        self.add_node(
            if deconv { Op::Deconv } else { Op::Conv },
            &inputs,
            shape,
            x.dtype,
            NodeAttributes {
                attrs,
                ..Default::default()
            },
        )
    }
    pub fn topk(&self, x: &Tensor, k: usize, largest: bool, indices: bool) -> Tensor {
        let mut shape = x.shape.clone();
        *shape.last_mut().unwrap() = k;
        self.add_node(
            Op::TopK,
            &[x],
            shape,
            if indices { DType::U32 } else { x.dtype },
            NodeAttributes {
                attrs: vec![k as i32, i32::from(largest), i32::from(indices)],
                ..Default::default()
            },
        )
    }
    pub fn mark(&self, name: &str, x: &Tensor) {
        self.outputs.borrow_mut().push((name.into(), x.clone()));
    }
}

pub fn weight_f32(package: &ModelPackage, name: &str) -> Result<Vec<f32>, GraphError> {
    let t = resolve_weight(package, name)?;
    match t.dtype {
        TensorDType::F32 => Ok(t
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()),
        TensorDType::F16 => Ok(t
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_bits(u16::from_le_bytes(*b)).to_f32())
            .collect()),
        TensorDType::BF16 => Ok(t
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::bf16::from_bits(u16::from_le_bytes(*b)).to_f32())
            .collect()),
        _ => Err(GraphError::Graph(format!("non-floating weight {name}"))),
    }
}
pub(crate) fn resolve_weight<'a>(
    package: &'a ModelPackage,
    name: &str,
) -> Result<&'a vocal_model::Tensor, GraphError> {
    if let Some(tensor) = package.tensor(name) {
        return Ok(tensor);
    }
    if name == "rmvpe.mel_basis" {
        return package
            .tensor("rmvpe.mel_extractor.mel_basis")
            .ok_or_else(|| GraphError::Graph("missing RMVPE mel basis".into()));
    }
    if let Some((id, suffix)) = name
        .strip_prefix("rmvpe.node.")
        .and_then(|s| s.split_once('.'))
    {
        let id = id
            .parse::<u64>()
            .map_err(|_| GraphError::Graph(format!("invalid weight {name}")))?;
        let node = package
            .metadata
            .get("nodes")
            .and_then(serde_json::Value::as_array)
            .and_then(|nodes| nodes.iter().find(|n| n["id"].as_u64() == Some(id)))
            .ok_or_else(|| GraphError::Graph(format!("missing RMVPE mapping for {name}")))?;
        let slot = match suffix {
            "weight" | "W" => 1,
            "bias" if id == 361 => 0,
            "bias" | "R" => 2,
            "mean" | "B" => 3,
            "var" => 4,
            _ => {
                return Err(GraphError::Graph(format!("invalid RMVPE parameter {name}")));
            }
        };
        if let Some(tensor) = node["inputs"]
            .get(slot)
            .and_then(serde_json::Value::as_str)
            .and_then(|source| package.tensor(source))
        {
            return Ok(tensor);
        }
    }
    Err(GraphError::Graph(format!("missing weight {name}")))
}
fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let rank = a.len().max(b.len());
    let mut s = vec![1; rank];
    for dims in [a, b] {
        for (i, n) in dims.iter().rev().enumerate() {
            let dst = &mut s[rank - 1 - i];
            assert!(
                *dst == 1 || *n == 1 || *n == *dst,
                "invalid broadcast {a:?} {b:?}"
            );
            *dst = (*dst).max(*n);
        }
    }
    s
}
