//! Deterministic Box–Muller excitation for the real-time RVC decoder.
//! Pair boundaries belong to the original flat tensor, even for odd row widths.

#[derive(Clone, Copy, Debug)]
pub enum Generator {
    Xorshift,
    Lcg,
}
impl Generator {
    #[inline]
    fn uniform(self, state: &mut u64) -> f32 {
        match self {
            Self::Xorshift => {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                ((*state >> 40) as f32 + 0.5) / 16777216.
            }
            Self::Lcg => {
                *state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                ((*state >> 32) as f32 + 1.0) / 4_294_967_297.0
            }
        }
    }

    /// Leave discarded prefixes untouched. Advance the stream exactly as a
    /// complete fill would, including the unused half of the last pair.
    pub fn fill(self, dst: &mut [f32], seed: &mut u64, width: usize, skip: usize) {
        assert!(skip < width && dst.len().is_multiple_of(width));
        let mut cursor = 0;
        for end in (width..=dst.len()).step_by(width) {
            let start = end - width + skip;
            let first = start & !1;
            for _ in cursor..first {
                self.uniform(seed);
            }
            cursor = cursor.max(first);
            while cursor < end {
                let r = (-2.0 * self.uniform(seed).ln()).sqrt();
                let a = std::f32::consts::TAU * self.uniform(seed);
                if cursor >= start {
                    dst[cursor] = r * a.cos();
                }
                if cursor + 1 < dst.len() && (cursor + 1 < end || skip == 0) {
                    dst[cursor + 1] = r * a.sin();
                }
                cursor += 2;
            }
        }
    }
}

/// Pack a planar tensor for a compact graph binding. Full-window and
/// diagnostic runs borrow the original tensor without copying it.
pub fn packed_tail<'a>(
    input: &'a [f32],
    width: usize,
    skip: usize,
    scratch: &'a mut Vec<f32>,
) -> &'a [f32] {
    if skip == 0 {
        return input;
    }
    scratch.clear();
    for row in input.chunks_exact(width) {
        scratch.extend_from_slice(&row[skip..]);
    }
    scratch
}

#[cfg(test)]
mod tests {
    use super::*;
    fn compare(width: usize, skip: usize, rows: usize, rounds: usize) {
        for rng in [Generator::Xorshift, Generator::Lcg] {
            let mut full = vec![0.; width * rows];
            let mut tail = vec![0.; width * rows];
            let (mut a, mut b) = (5321, 5321);
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                rng.fill(&mut full, &mut a, width * rows, 0);
            }
            let elapsed = start.elapsed() / rounds as u32;
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                rng.fill(&mut tail, &mut b, width, skip);
            }
            eprintln!(
                "{rng:?} {rows} x {width}, skip {skip}, full {elapsed:?}, tail {:?}",
                start.elapsed() / rounds as u32
            );
            assert_eq!(a, b);
            for i in 0..full.len() {
                assert_eq!(tail[i], if i % width < skip { 0. } else { full[i] });
            }
        }
    }
    #[test]
    fn tails_keep_stream_and_pair_alignment() {
        for width in [1, 2, 7, 8, 281] {
            for skip in 0..width.min(8) {
                compare(width, skip, 5, 3);
            }
        }
        compare(281, 226, 192, 2);
    }
    #[test]
    #[ignore = "excitation timing"]
    fn benchmark_excitation() {
        compare(281, 226, 192, 50);
        compare(281 * 400, 250 * 400, 1, 50);
    }
}
