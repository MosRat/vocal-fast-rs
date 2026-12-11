#include "attention_simd.h"
#include <immintrin.h>

static float sum(__m256 x) {
  __m128 a = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
  a = _mm_hadd_ps(a, a);
  return _mm_cvtss_f32(_mm_hadd_ps(a, a));
}

// Four keys reuse each query vector. Feature dimensions and sequence tails may
// be unaligned; the caller guarantees only the final feature stride is one.
extern "C" void vocal_cpu_attention_dot_avx2(
    const float *q, const float *k, float *scores, size_t queries, size_t keys,
    size_t width, size_t qs, size_t ks, size_t ss, float scale) {
  for (size_t i = 0; i < queries; ++i) {
    const float *row = q + i * qs;
    size_t j = 0;
    for (; j + 4 <= keys; j += 4) {
      __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
      size_t f = 0;
      for (; f + 8 <= width; f += 8) {
        auto x = _mm256_loadu_ps(row + f);
        a = _mm256_fmadd_ps(x, _mm256_loadu_ps(k + j * ks + f), a);
        b = _mm256_fmadd_ps(x, _mm256_loadu_ps(k + (j + 1) * ks + f), b);
        c = _mm256_fmadd_ps(x, _mm256_loadu_ps(k + (j + 2) * ks + f), c);
        d = _mm256_fmadd_ps(x, _mm256_loadu_ps(k + (j + 3) * ks + f), d);
      }
      float values[4] = {sum(a), sum(b), sum(c), sum(d)};
      for (; f < width; ++f)
        for (size_t t = 0; t < 4; ++t)
          values[t] += row[f] * k[(j + t) * ks + f];
      for (size_t t = 0; t < 4; ++t)
        scores[i * ss + j + t] = values[t] * scale;
    }
    for (; j < keys; ++j) {
      auto a = _mm256_setzero_ps();
      size_t f = 0;
      for (; f + 8 <= width; f += 8)
        a = _mm256_fmadd_ps(_mm256_loadu_ps(row + f),
                           _mm256_loadu_ps(k + j * ks + f), a);
      float value = sum(a);
      for (; f < width; ++f)
        value += row[f] * k[j * ks + f];
      scores[i * ss + j] = value * scale;
    }
  }
}

extern "C" void vocal_cpu_attention_update_avx2(
    const float *p, const float *v, float *numerator, size_t keys, size_t width,
    size_t vs, float decay) {
  // Fast path for HuBERT/RVC head widths == 64: keep all 8 YMM accumulators in
  // registers and traverse `j` once so each V row is streamed sequentially once.
  if (width == 64) {
    const auto old_scale = _mm256_set1_ps(decay);
    __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(numerator + 0), old_scale);
    __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(numerator + 8), old_scale);
    __m256 a2 = _mm256_mul_ps(_mm256_loadu_ps(numerator + 16), old_scale);
    __m256 a3 = _mm256_mul_ps(_mm256_loadu_ps(numerator + 24), old_scale);
    __m256 a4 = _mm256_mul_ps(_mm256_loadu_ps(numerator + 32), old_scale);
    __m256 a5 = _mm256_mul_ps(_mm256_loadu_ps(numerator + 40), old_scale);
    __m256 a6 = _mm256_mul_ps(_mm256_loadu_ps(numerator + 48), old_scale);
    __m256 a7 = _mm256_mul_ps(_mm256_loadu_ps(numerator + 56), old_scale);
    for (size_t j = 0; j < keys; ++j) {
      const auto pj = _mm256_set1_ps(p[j]);
      const float *row = v + j * vs;
      a0 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + 0), a0);
      a1 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + 8), a1);
      a2 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + 16), a2);
      a3 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + 24), a3);
      a4 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + 32), a4);
      a5 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + 40), a5);
      a6 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + 48), a6);
      a7 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + 56), a7);
    }
    _mm256_storeu_ps(numerator + 0, a0);
    _mm256_storeu_ps(numerator + 8, a1);
    _mm256_storeu_ps(numerator + 16, a2);
    _mm256_storeu_ps(numerator + 24, a3);
    _mm256_storeu_ps(numerator + 32, a4);
    _mm256_storeu_ps(numerator + 40, a5);
    _mm256_storeu_ps(numerator + 48, a6);
    _mm256_storeu_ps(numerator + 56, a7);
    return;
  }
  const auto old_scale = _mm256_set1_ps(decay);
  size_t f = 0;
  for (; f + 8 <= width; f += 8)
    _mm256_storeu_ps(numerator + f,
                     _mm256_mul_ps(_mm256_loadu_ps(numerator + f), old_scale));
  for (; f < width; ++f)
    numerator[f] *= decay;
  for (size_t j = 0; j < keys; ++j) {
    const float pf = p[j];
    const auto pj = _mm256_set1_ps(pf);
    const float *row = v + j * vs;
    size_t c = 0;
    for (; c + 32 <= width; c += 32) {
      _mm256_storeu_ps(numerator + c + 0,
                       _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + c + 0),
                                       _mm256_loadu_ps(numerator + c + 0)));
      _mm256_storeu_ps(numerator + c + 8,
                       _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + c + 8),
                                       _mm256_loadu_ps(numerator + c + 8)));
      _mm256_storeu_ps(numerator + c + 16,
                       _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + c + 16),
                                       _mm256_loadu_ps(numerator + c + 16)));
      _mm256_storeu_ps(numerator + c + 24,
                       _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + c + 24),
                                       _mm256_loadu_ps(numerator + c + 24)));
    }
    for (; c + 8 <= width; c += 8) {
      _mm256_storeu_ps(numerator + c,
                       _mm256_fmadd_ps(pj, _mm256_loadu_ps(row + c),
                                       _mm256_loadu_ps(numerator + c)));
    }
    for (; c < width; ++c)
      numerator[c] += pf * row[c];
  }
}
