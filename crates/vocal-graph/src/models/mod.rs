//! Handwritten inference architectures shared by native execution backends.
mod hubert;
mod retrieval;
mod rmvpe;
mod synth;
pub use hubert::{hubert, hubert_for_rvc};
pub use retrieval::retrieval;
pub use rmvpe::{rmvpe, rmvpe_from_mel};
pub use synth::{SynthInputs, synth, synthesize};

use crate::{
    GraphError, Precision,
    graph::{DType, GraphBuilder, Op, Tensor},
};
use vocal_model::ModelPackage;
pub struct Layers<'a> {
    pub g: &'a GraphBuilder,
    pub package: &'a ModelPackage,
}
pub struct Conv1dOptions {
    pub stride: usize,
    pub dilation: usize,
    pub padding: Option<usize>,
    pub deconv: bool,
    pub bias: bool,
    pub weight_scale: f32,
}

impl Default for Conv1dOptions {
    fn default() -> Self {
        Self {
            stride: 1,
            dilation: 1,
            padding: None,
            deconv: false,
            bias: true,
            weight_scale: 1.,
        }
    }
}

pub struct Conv2dOptions {
    pub stride: usize,
    pub padding: usize,
    pub deconv: bool,
    pub output_pad: usize,
    pub bias: bool,
}

impl Default for Conv2dOptions {
    fn default() -> Self {
        Self {
            stride: 1,
            padding: 0,
            deconv: false,
            output_pad: 0,
            bias: true,
        }
    }
}

pub struct NormWeights<'a> {
    pub gamma: &'a str,
    pub beta: &'a str,
}

impl Layers<'_> {
    pub fn parameter(&self, name: &str, p: Precision) -> Result<Tensor, GraphError> {
        self.g.parameter(self.package, name, p)
    }
    pub fn linear(&self, x: &Tensor, prefix: &str, p: Precision) -> Result<Tensor, GraphError> {
        let w = self.parameter(&format!("{prefix}.weight"), p)?;
        let b = self.parameter(&format!("{prefix}.bias"), p)?;
        Ok(self
            .g
            .add(&self.g.matmul(&self.g.cast(x, p.into()), &w, false), &b))
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "preserve the positional public API"
    )]
    pub fn conv1(
        &self,
        x: &Tensor,
        prefix: &str,
        p: Precision,
        stride: usize,
        dilation: usize,
        padding: Option<usize>,
        deconv: bool,
        bias: bool,
        weight_scale: f32,
    ) -> Result<Tensor, GraphError> {
        self.conv1d(
            x,
            prefix,
            p,
            Conv1dOptions {
                stride,
                dilation,
                padding,
                deconv,
                bias,
                weight_scale,
            },
        )
    }
    pub fn conv1d(
        &self,
        x: &Tensor,
        prefix: &str,
        p: Precision,
        Conv1dOptions {
            stride,
            dilation,
            padding,
            deconv,
            bias,
            weight_scale,
        }: Conv1dOptions,
    ) -> Result<Tensor, GraphError> {
        let weight_name = format!("{prefix}.weight");
        let w = if weight_scale == 1. {
            self.parameter(&weight_name, p)?
        } else {
            let weight_meta = crate::graph::resolve_weight(self.package, &weight_name)?;
            let shape = weight_meta
                .shape
                .iter()
                .map(|n| *n as usize)
                .collect::<Vec<_>>();
            let mut scaled = crate::graph::weight_f32(self.package, &weight_name)?;
            for v in &mut scaled {
                *v *= weight_scale;
            }
            self.g.constant(&scaled, &shape, p)
        };
        let rank = w.shape.len();
        let k = w.shape[rank - 1];
        let pad = padding.unwrap_or((k * dilation - dilation) / 2);
        let w4 = self.g.reshape(&w, &[w.shape[0], w.shape[1], 1, k]);
        let x = self.g.cast(x, p.into());
        let x4 = self.g.reshape(&x, &[1, x.shape[1], 1, x.shape[2]]);
        let b = if bias {
            let b = self.parameter(&format!("{prefix}.bias"), p)?;
            Some(self.g.reshape(&b, &[1, b.elements(), 1, 1]))
        } else {
            None
        };
        let y = self.g.convolution(
            &x4,
            &w4,
            b.as_ref(),
            crate::graph::ConvGeometry {
                strides: [1, stride],
                dilations: [1, dilation],
                padding: [0, pad],
                groups: 1,
                deconv,
                output_padding: [0, 0],
            },
        );
        self.g.nodes.borrow_mut()[y.id as usize].name = prefix.into();
        Ok(self.g.reshape(&y, &[1, y.shape[1], y.shape[3]]))
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "preserve the positional public API"
    )]
    pub fn conv2(
        &self,
        x: &Tensor,
        prefix: &str,
        p: Precision,
        stride: usize,
        padding: usize,
        deconv: bool,
        output_pad: usize,
        bias: bool,
    ) -> Result<Tensor, GraphError> {
        self.conv2d(
            x,
            prefix,
            p,
            Conv2dOptions {
                stride,
                padding,
                deconv,
                output_pad,
                bias,
            },
        )
    }
    pub fn conv2d(
        &self,
        x: &Tensor,
        prefix: &str,
        p: Precision,
        Conv2dOptions {
            stride,
            padding,
            deconv,
            output_pad,
            bias,
        }: Conv2dOptions,
    ) -> Result<Tensor, GraphError> {
        let w = self.parameter(&format!("{prefix}.weight"), p)?;
        let b = if bias {
            let b = self.parameter(&format!("{prefix}.bias"), p)?;
            Some(self.g.reshape(&b, &[1, b.elements(), 1, 1]))
        } else {
            None
        };
        let y = self.g.convolution(
            &self.g.cast(x, p.into()),
            &w,
            b.as_ref(),
            crate::graph::ConvGeometry {
                strides: [stride; 2],
                dilations: [1; 2],
                padding: [padding; 2],
                groups: 1,
                deconv,
                output_padding: [output_pad; 2],
            },
        );
        self.g.nodes.borrow_mut()[y.id as usize].name = prefix.into();
        Ok(y)
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "preserve the positional public API"
    )]
    pub fn norm(
        &self,
        x: &Tensor,
        prefix: &str,
        axis: usize,
        epsilon: f32,
        p: Precision,
        gamma: &str,
        beta: &str,
    ) -> Result<Tensor, GraphError> {
        self.normalize(x, prefix, axis, epsilon, p, NormWeights { gamma, beta })
    }
    pub fn normalize(
        &self,
        x: &Tensor,
        prefix: &str,
        axis: usize,
        epsilon: f32,
        p: Precision,
        NormWeights { gamma, beta }: NormWeights<'_>,
    ) -> Result<Tensor, GraphError> {
        let fp = self.g.cast(x, DType::F32);
        let center = self.g.sub(&fp, &self.g.reduce(Op::Mean, &fp, &[axis]));
        let variance = self
            .g
            .reduce(Op::Mean, &self.g.mul(&center, &center), &[axis]);
        let y = self.g.div(
            &center,
            &self.g.unary(
                Op::Sqrt,
                &self
                    .g
                    .add(&variance, &self.g.scalar(epsilon, Precision::Fp32)),
            ),
        );
        let mut shape = vec![1; x.shape.len()];
        shape[axis] = x.shape[axis];
        let w = self.g.reshape(
            &self.parameter(&format!("{prefix}.{gamma}"), Precision::Fp32)?,
            &shape,
        );
        let b = self.g.reshape(
            &self.parameter(&format!("{prefix}.{beta}"), Precision::Fp32)?,
            &shape,
        );
        Ok(self.g.cast(&self.g.add(&self.g.mul(&y, &w), &b), p.into()))
    }
}
