//! IVF-Flat k=8 search without materializing a frame-by-index distance matrix.
use crate::CpuError;
use vocal_model::RetrievalIndex;

fn scalar_l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum()
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_l2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut i = 0;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 32 <= a.len() {
        let d0 = _mm256_sub_ps(unsafe { _mm256_loadu_ps(ap.add(i)) }, unsafe {
            _mm256_loadu_ps(bp.add(i))
        });
        let d1 = _mm256_sub_ps(unsafe { _mm256_loadu_ps(ap.add(i + 8)) }, unsafe {
            _mm256_loadu_ps(bp.add(i + 8))
        });
        let d2 = _mm256_sub_ps(unsafe { _mm256_loadu_ps(ap.add(i + 16)) }, unsafe {
            _mm256_loadu_ps(bp.add(i + 16))
        });
        let d3 = _mm256_sub_ps(unsafe { _mm256_loadu_ps(ap.add(i + 24)) }, unsafe {
            _mm256_loadu_ps(bp.add(i + 24))
        });
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2);
        s3 = _mm256_fmadd_ps(d3, d3, s3);
        i += 32;
    }
    let mut sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    while i + 8 <= a.len() {
        let delta = _mm256_sub_ps(unsafe { _mm256_loadu_ps(ap.add(i)) }, unsafe {
            _mm256_loadu_ps(bp.add(i))
        });
        sum = _mm256_fmadd_ps(delta, delta, sum);
        i += 8;
    }
    let mut lanes = [0.; 8];
    unsafe {
        _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
    }
    lanes.iter().sum::<f32>() + scalar_l2(&a[i..], &b[i..])
}
#[derive(Default)]
struct Scratch {
    lists: Vec<(f32, usize)>,
    accum: Vec<f64>,
}

pub(crate) struct Search {
    coarse: Option<crate::CpuGraph>,
    norms: Vec<f32>,
    scores: Vec<f32>,
    workers: Vec<Scratch>,
    simd: bool,
}

impl Search {
    pub(crate) fn memory_usage(&self, index: &RetrievalIndex) -> crate::CpuMemory {
        use std::mem::{size_of, size_of_val};
        let mut memory = self
            .coarse
            .as_ref()
            .map_or_else(crate::CpuMemory::default, |g| g.memory_usage());
        memory.auxiliary_bytes += size_of_val(index.vectors())
            + size_of_val(index.centroids())
            + size_of_val(index.ids())
            + size_of_val(index.offsets())
            + self.norms.capacity() * size_of::<f32>();
        memory.workspace_bytes += self.scores.capacity() * size_of::<f32>()
            + self.workers.capacity() * size_of::<Scratch>()
            + self
                .workers
                .iter()
                .map(|w| {
                    w.lists.capacity() * size_of::<(f32, usize)>()
                        + w.accum.capacity() * size_of::<f64>()
                })
                .sum::<usize>();
        memory
    }

    pub(crate) fn new(
        index: &RetrievalIndex,
        frames: usize,
        cfg: &crate::CpuConfig,
        pool: &crate::CpuGraph,
    ) -> Result<Self, CpuError> {
        use vocal_graph::{
            Precision,
            graph::{DType, GraphBuilder},
        };
        let dims = index.dimensions();
        let lists = index.nlist();
        let mut norms = Vec::new();
        // Keep scratch bounded for unusual IVF directories. Flat and multi-
        // probe indexes still use parallel exact L2 on the original vectors.
        let coarse = if index.nprobe() == 1
            && lists > 1
            && frames.saturating_mul(lists) <= 4 * 1024 * 1024
        {
            let g = GraphBuilder::default();
            let queries = g.input("q", &[frames, dims], DType::F32);
            let centroids = g.constant(index.centroids(), &[lists, dims], Precision::Fp32);
            g.mark("dots", &g.matmul(&queries, &centroids, true));
            norms = index
                .centroids()
                .chunks_exact(dims)
                .map(|c| c.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() as f32)
                .collect();
            Some(crate::CpuGraph::compile_impl(
                g,
                cfg,
                None,
                false,
                Some(pool),
            )?)
        } else {
            None
        };
        #[cfg(target_arch = "x86_64")]
        let simd = cfg.avx2
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let simd = false;
        Ok(Self {
            coarse,
            norms,
            scores: Vec::new(),
            workers: (0..cfg.threads.min(frames))
                .map(|_| Scratch::default())
                .collect(),
            simd,
        })
    }

    pub(crate) fn blend(
        &mut self,
        pool: &mut crate::CpuGraph,
        index: &RetrievalIndex,
        rows: &mut [f32],
        ratio: f32,
    ) -> Result<(), CpuError> {
        if let Some(graph) = &mut self.coarse {
            graph.run_f32_into(
                &[("q", crate::runtime::bytes(rows))],
                "dots",
                &mut self.scores,
            )?;
        }
        let width = index.dimensions();
        let block = (rows.len() / width).div_ceil(self.workers.len());
        let mut parts = rows
            .chunks_mut(block * width)
            .zip(&mut self.workers)
            .enumerate();
        // CpuConfig limits threads to 256. Keep job descriptors on the stack.
        assert!(parts.len() <= 256);
        let mut jobs: [Option<Job<'_>>; 256] = std::array::from_fn(|_| {
            parts.next().map(|(i, (rows, scratch))| {
                let start = i * block * self.norms.len();
                let dots = &self.scores[start..start + rows.len() / width * self.norms.len()];
                Job {
                    index,
                    rows,
                    ratio,
                    dots,
                    norms: &self.norms,
                    scratch,
                    simd: self.simd,
                }
            })
        });
        let count = jobs.iter().take_while(|job| job.is_some()).count();
        pool.parallel(&mut jobs[..count], |job| job.as_mut().unwrap().run())
    }
}

struct Job<'a> {
    index: &'a RetrievalIndex,
    rows: &'a mut [f32],
    ratio: f32,
    dots: &'a [f32],
    norms: &'a [f32],
    scratch: &'a mut Scratch,
    simd: bool,
}
impl Job<'_> {
    fn run(&mut self) {
        let dims = self.index.dimensions();
        for (i, row) in self.rows.chunks_exact_mut(dims).enumerate() {
            let n = self.norms.len();
            let list = nearest_list(&self.dots[i * n..(i + 1) * n], self.norms);
            #[cfg(target_arch = "x86_64")]
            if self.simd {
                // SAFETY: features detected once when constructing Search.
                blend_row(
                    self.index,
                    row,
                    self.ratio,
                    self.scratch,
                    list,
                    |a, b| unsafe { avx2_l2(a, b) },
                );
                continue;
            }
            blend_row(self.index, row, self.ratio, self.scratch, list, scalar_l2);
        }
    }
}

// The query norm is common to all lists. Recheck close scores with direct
// squared differences to avoid cancellation changing ties near a boundary.
fn nearest_list(dots: &[f32], norms: &[f32]) -> Option<usize> {
    let (mut best, mut second, mut id, mut scale) = (f32::INFINITY, f32::INFINITY, 0, 0f32);
    for (i, (&dot, &norm)) in dots.iter().zip(norms).enumerate() {
        let score = norm - 2. * dot;
        if !score.is_finite() {
            return None;
        }
        scale = scale.max(norm + 2. * dot.abs());
        if score < best {
            second = best;
            best = score;
            id = i;
        } else {
            second = second.min(score);
        }
    }
    (second - best > 0.0001 * scale).then_some(id)
}

fn blend_row(
    index: &RetrievalIndex,
    row: &mut [f32],
    ratio: f32,
    scratch: &mut Scratch,
    list: Option<usize>,
    distance: impl Fn(&[f32], &[f32]) -> f32,
) {
    let Scratch { lists, accum } = scratch;
    let dims = index.dimensions();
    let nprobe = index.nprobe().min(index.nlist());
    let mut best = [(f32::INFINITY, usize::MAX); 8];
    let offsets = index.offsets();
    let vectors = index.vectors();
    let mut scan_list = |list: usize| {
        for id in offsets[list] as usize..offsets[list + 1] as usize {
            let score = distance(row, &vectors[id * dims..(id + 1) * dims]);
            if score >= best[7].0 {
                continue;
            }
            let position = best.partition_point(|v| v.0 <= score);
            best.copy_within(position..7, position + 1);
            best[position] = (score, id);
        }
    };

    if let Some(list) = list {
        scan_list(list);
    } else if nprobe == 1 {
        let mut best_list = (f32::INFINITY, 0usize);
        for (id, centroid) in index.centroids().chunks_exact(dims).enumerate() {
            let d = distance(row, centroid);
            if d < best_list.0 {
                best_list = (d, id);
            }
        }
        scan_list(best_list.1);
    } else {
        lists.clear();
        lists.extend(
            index
                .centroids()
                .chunks_exact(dims)
                .enumerate()
                .map(|(id, c)| (distance(row, c), id)),
        );
        let cmp = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if nprobe < lists.len() {
            lists.select_nth_unstable_by(nprobe - 1, cmp);
            lists[..nprobe].sort_unstable_by(cmp);
        } else {
            lists.sort_unstable_by(cmp);
        }
        for &(_, list) in &lists[..nprobe] {
            scan_list(list);
        }
    }

    let count = best.iter().take_while(|v| v.1 != usize::MAX).count();
    if count == 0 {
        // Empty IVF lists leave the query unblended, matching TRT and DirectML.
        return;
    }
    let mut weights = [0f64; 8];
    for (w, (score, _)) in weights.iter_mut().zip(&best[..count]) {
        *w = 1. / f64::from(score.max(1e-12)).powi(2);
    }
    let inv_sum = 1.0 / weights[..count].iter().sum::<f64>();
    accum.clear();
    accum.resize(dims, 0.0);
    // Iterate candidate-outer, dim-inner so reads from `vectors` are 100%
    // contiguous and cache-friendly instead of striding across distant rows.
    for (&(_, id), &w) in best[..count].iter().zip(&weights[..count]) {
        let weight = w * inv_sum;
        let vec_row = &vectors[id * dims..(id + 1) * dims];
        for (dst, &src) in accum.iter_mut().zip(vec_row) {
            *dst += f64::from(src) * weight;
        }
    }
    let keep = 1. - ratio;
    for (value, &retrieved) in row.iter_mut().zip(accum.iter()) {
        *value = *value * keep + (retrieved as f32) * ratio;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vector_distance_handles_unaligned_tail() {
        let a = (0..771).map(|x| x as f32 / 100.).collect::<Vec<_>>();
        let b = (0..771).map(|x| (x % 13) as f32).collect::<Vec<_>>();
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            let actual = unsafe { avx2_l2(&a[1..], &b[1..]) };
            let expected = scalar_l2(&a[1..], &b[1..]);
            assert!((actual - expected).abs() < expected * 1e-5);
        }
    }

    fn compare_search(n: usize, d: usize, frames: usize, rounds: usize, probes: u64) {
        fn header(b: &mut Vec<u8>, kind: &[u8], dims: usize, count: usize) {
            b.extend(kind);
            b.extend((dims as i32).to_le_bytes());
            b.extend((count as u64).to_le_bytes());
            b.extend([0; 16]);
            b.push(1);
            b.extend(1i32.to_le_bytes());
        }
        let mut b = Vec::new();
        header(&mut b, b"IwFl", d, n);
        b.extend((n as u64).to_le_bytes());
        b.extend(probes.to_le_bytes());
        header(&mut b, b"IxF2", d, n);
        b.extend(((n * d) as u64).to_le_bytes());
        let mut seed = 5u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as f32 / u32::MAX as f32 - 0.5
        };
        for _ in 0..n * d {
            b.extend(next().to_le_bytes());
        }
        b.push(0);
        b.extend(0u64.to_le_bytes());
        b.extend(b"ilar");
        b.extend((n as u64).to_le_bytes());
        b.extend(((d * 4) as u64).to_le_bytes());
        b.extend(b"full");
        b.extend((n as u64).to_le_bytes());
        for _ in 0..n {
            b.extend(1u64.to_le_bytes());
        }
        for i in 0..n {
            for _ in 0..d {
                b.extend(next().to_le_bytes());
            }
            b.extend((i as u64).to_le_bytes());
        }
        let ix = RetrievalIndex::from_faiss(&b).unwrap();
        let queries: Vec<_> = (0..frames * d).map(|_| next()).collect();
        let mut rows = queries.clone();
        let cfg = crate::CpuConfig {
            threads: 6,
            ..Default::default()
        };
        use vocal_graph::graph::{DType, GraphBuilder};
        let g = GraphBuilder::default();
        let input = g.input("x", &[1, 2], DType::F32);
        g.mark("y", &g.leaky(&input, 0.1));
        let mut pool = crate::CpuGraph::compile(g, &cfg).unwrap();
        let mut search = Search::new(&ix, frames, &cfg, &pool).unwrap();
        search.blend(&mut pool, &ix, &mut rows, 0.5).unwrap();
        let memory = search.memory_usage(&ix);
        assert!(memory.auxiliary_bytes >= std::mem::size_of_val(ix.vectors()));
        assert!(memory.workspace_bytes > 0);
        let mut scratch = Scratch::default();
        let mut expected = queries.clone();
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            expected.copy_from_slice(&queries);
            for row in expected.chunks_mut(d) {
                #[cfg(target_arch = "x86_64")]
                if search.simd {
                    blend_row(&ix, row, 0.5, &mut scratch, None, |a, b| unsafe {
                        avx2_l2(a, b)
                    });
                    continue;
                }
                blend_row(&ix, row, 0.5, &mut scratch, None, scalar_l2);
            }
        }
        let serial = start.elapsed() / rounds as u32;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            rows.copy_from_slice(&queries);
            search.blend(&mut pool, &ix, &mut rows, 0.5).unwrap();
            let memory = search.memory_usage(&ix);
            assert!(memory.auxiliary_bytes >= std::mem::size_of_val(ix.vectors()));
            assert!(memory.workspace_bytes > 0);
        }
        eprintln!(
            "CPU retrieval {frames} x {d}, {n} lists: serial {serial:?}, batched {:?}",
            start.elapsed() / rounds as u32
        );
        assert_eq!(rows, expected);
    }
    #[test]
    fn batched_search_matches_direct_l2() {
        assert_eq!(nearest_list(&[1., 1.], &[1., 1.]), None);
        for probes in [1, 2] {
            compare_search(31, 32, 17, 2, probes);
        }
    }
    #[test]
    #[ignore = "synthetic retrieval timing"]
    fn benchmark_ivf() {
        compare_search(2048, 768, 140, 15, 1);
    }
}
