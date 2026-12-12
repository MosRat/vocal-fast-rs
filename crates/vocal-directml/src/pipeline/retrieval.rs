//! Indexed voices keep one encoder, one optional search dispatch, and one
//! pitch/Synth graph. The search tile contains complete independent queries,
//! so every frame sees all candidates in the original TopK order.
use super::{
    DType, DirectMlDevice, DirectMlError, DirectMlGraph, GraphBuilder, RetrievalIndex, bytes,
    models,
};
use crate::{GpuTimings, RetrievalSearch};

pub(super) struct PreparedRetrieval {
    encoder: GraphBuilder,
    search: GraphBuilder,
    elements: usize,
    tile: usize,
}

pub(super) struct Retrieval {
    pub(super) encoder: DirectMlGraph,
    pub(super) search: DirectMlGraph,
    raw: Vec<f32>,
    blended: Vec<f32>,
    tile: usize,
}

// Bound each dense score matrix and the wider sparse candidate tensor
// independently of window length. One full query is the minimum tile.
fn tile_rows(frames: usize, row_elements: usize, budget: usize) -> usize {
    let limit = (budget / size_of::<f32>() / row_elements.max(1)).max(1);
    // Balance the tiles to minimize repeated rows in the last dispatch.
    frames.div_ceil(frames.div_ceil(limit))
}
pub(crate) fn search_plan(
    index: &RetrievalIndex,
    frames: usize,
    mode: RetrievalSearch,
) -> (usize, RetrievalSearch) {
    let longest = index
        .offsets()
        .windows(2)
        .map(|w| (w[1] - w[0]) as usize)
        .max()
        .unwrap_or_default();
    let candidates = longest.saturating_mul(index.nprobe());
    let row = candidates.saturating_mul(index.dimensions());
    // The padded IVF lookup table has two 32-bit entries per slot.
    let table = longest.saturating_mul(index.nlist()).saturating_mul(8);
    let sparse = mode == RetrievalSearch::Sparse
        || (mode == RetrievalSearch::Auto
            && index.nlist() > 1
            && candidates < index.len()
            && row <= 16 * 1024 * 1024
            && table <= 64 * 1024 * 1024);
    if sparse {
        (
            tile_rows(frames, row, 16 * 1024 * 1024),
            RetrievalSearch::Sparse,
        )
    } else {
        (
            tile_rows(frames, index.len(), 8 * 1024 * 1024),
            RetrievalSearch::Dense,
        )
    }
}

impl PreparedRetrieval {
    pub(super) fn new(
        encoder: GraphBuilder,
        shape: &[usize],
        index: &RetrievalIndex,
        mode: RetrievalSearch,
    ) -> Result<Self, DirectMlError> {
        let (rows, mode) = search_plan(index, shape[1], mode);
        let search = GraphBuilder::default();
        let features = search.input("features", &[1, rows, shape[2]], DType::F32);
        let rate = search.input("index_ratio", &[1], DType::F32);
        let result = models::retrieval(&search, &features, index, &rate, mode)?;
        search.mark("features", &result);
        Ok(Self {
            encoder,
            search,
            elements: shape[1] * shape[2],
            tile: rows * shape[2],
        })
    }
    pub(super) fn compile(self, device: &DirectMlDevice) -> Result<Retrieval, DirectMlError> {
        let encoder = device.compile(&self.encoder)?;
        drop(self.encoder);
        let search = device.compile(&self.search)?;
        Ok(Retrieval {
            encoder,
            search,
            raw: vec![0.; self.elements],
            blended: vec![0.; self.elements],
            tile: self.tile,
        })
    }
}
impl Retrieval {
    pub(super) fn run(
        &mut self,
        waveform: &[f32],
        ratio: f32,
        timings: &mut GpuTimings,
        stage_ms: &mut f64,
    ) -> Result<(&[f32], &[f32]), DirectMlError> {
        let output = self.encoder.run_f32_into(
            "features",
            &[("waveform", bytes(waveform))],
            &mut self.raw,
        )?;
        *timings += output.gpu_timings;
        *stage_ms += output.total_ms;
        if ratio == 0. {
            return Ok((&self.raw, &self.raw));
        }
        let ratio = ratio.to_le_bytes();
        let mut end = 0;
        while end < self.raw.len() {
            end = (end + self.tile).min(self.raw.len());
            // Overlap the last tile instead of allocating or padding a final query.
            let start = end - self.tile;
            let output = self.search.run_f32_into(
                "features",
                &[
                    ("features", bytes(&self.raw[start..end])),
                    ("index_ratio", &ratio),
                ],
                &mut self.blended[start..end],
            )?;
            *timings += output.gpu_timings;
            *stage_ms += output.total_ms;
        }
        Ok((&self.raw, &self.blended))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn search_tiles_bound_large_indices_and_prime_windows() {
        assert_eq!(tile_rows(140, 1_000_000, 8 * 1024 * 1024), 2);
        assert_eq!(tile_rows(140, 256, 8 * 1024 * 1024), 140);
        assert_eq!(tile_rows(17, usize::MAX, 8 * 1024 * 1024), 1);
        for rows in [1, 7, 139, 140, 1021] {
            let tile = tile_rows(rows, 354 * 768, 16 * 1024 * 1024);
            assert!((1..=rows).contains(&tile));
            assert!(tile * 354 * 768 * 4 <= 16 * 1024 * 1024);
        }
    }

    #[cfg(directml_native)]
    #[test]
    #[ignore = "requires a DirectML hardware adapter"]
    fn toggling_search_preserves_raw_features_and_tail_rows() {
        let device = DirectMlDevice::with_debug_layer(0, true).unwrap();
        let index = RetrievalIndex::from_faiss(include_bytes!(
            "../../tests/fixtures/ivf-small-probe2.index"
        ))
        .unwrap();
        let features = [0., 1., 10., 1.2, 21., 0., 30., 1.5, 10., 1.2];
        let g = GraphBuilder::default();
        let x = g.input("waveform", &[1, 5, 2], DType::F32);
        g.mark("features", &g.scale(&x, 1.));
        let mut stages = Retrieval {
            encoder: device.compile(&g).unwrap(),
            search: device
                .compile_retrieval_with_search(&index, 2, RetrievalSearch::Sparse)
                .unwrap(),
            raw: vec![0.; 10],
            blended: vec![f32::NAN; 10],
            tile: 4,
        };
        let mut dense = device
            .compile_retrieval_with_search(&index, 5, RetrievalSearch::Dense)
            .unwrap();
        for ratio in [0_f32, 0.5, 0., 1.] {
            let (raw, result) = stages
                .run(&features, ratio, &mut GpuTimings::default(), &mut 0.)
                .unwrap();
            assert_eq!(raw, features);
            if ratio == 0. {
                assert!(std::ptr::eq(raw, result));
            } else {
                let (reference, _) = dense
                    .run_f32(
                        "features",
                        &[
                            ("features", bytes(&features)),
                            ("index_ratio", &ratio.to_le_bytes()),
                        ],
                    )
                    .unwrap();
                assert!(
                    reference
                        .iter()
                        .zip(result)
                        .all(|(a, b)| (a - b).abs() < 2e-4)
                );
            }
        }
    }
}
