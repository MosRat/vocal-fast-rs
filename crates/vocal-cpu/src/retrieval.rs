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
pub(crate) fn blend_with_scratch(
    index: &RetrievalIndex,
    row: &mut [f32],
    ratio: f32,
    simd: bool,
    lists: &mut Vec<(f32, usize)>,
    accum: &mut Vec<f64>,
) -> Result<(), CpuError> {
    let dims = index.dimensions();
    if row.len() != dims || index.is_empty() {
        return Err(CpuError::Config(
            "invalid retrieval dimensions or empty index".into(),
        ));
    }
    let mut distance: fn(&[f32], &[f32]) -> f32 = scalar_l2;
    #[cfg(target_arch = "x86_64")]
    if simd
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        distance = |a, b| unsafe { avx2_l2(a, b) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = simd;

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

    if nprobe == 1 {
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
        return Ok(());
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
    Ok(())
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
}
