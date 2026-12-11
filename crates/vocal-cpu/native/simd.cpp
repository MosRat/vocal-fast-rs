#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
// Baseline dispatcher checks AVX2 and OS vector state before calling this TU.
// One pass: residual add + leaky activation, with an unaligned scalar tail.
extern "C" void vocal_cpu_add_leaky_avx2(const float *a, const float *b,
                                         float *y, size_t n, float alpha) {
  const __m256 zero = _mm256_setzero_ps(), slope = _mm256_set1_ps(alpha);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 x =
        _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    _mm256_storeu_ps(y + i,
                     _mm256_blendv_ps(x, _mm256_mul_ps(x, slope),
                                      _mm256_cmp_ps(x, zero, _CMP_LT_OQ)));
  }
  for (; i < n; ++i) {
    float x = a[i] + b[i];
    y[i] = x < 0 ? x * alpha : x;
  }
}

namespace {

template <bool AContig, bool BContig, typename VecOp, typename ScalarOp>
inline void run_binary_avx2(const float *a, const float *b, float *y, size_t n,
                            VecOp vec_op, ScalarOp scalar_op) {
  const __m256 a_scalar = AContig ? _mm256_setzero_ps() : _mm256_set1_ps(*a);
  const __m256 b_scalar = BContig ? _mm256_setzero_ps() : _mm256_set1_ps(*b);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 x = AContig ? _mm256_loadu_ps(a + i) : a_scalar;
    const __m256 z = BContig ? _mm256_loadu_ps(b + i) : b_scalar;
    _mm256_storeu_ps(y + i, vec_op(x, z));
  }
  for (; i < n; ++i) {
    const float x = AContig ? a[i] : *a;
    const float z = BContig ? b[i] : *b;
    y[i] = scalar_op(x, z);
  }
}

template <typename VecOp, typename ScalarOp>
inline void dispatch_binary_avx2(const float *a, size_t as, const float *b,
                                 size_t bs, float *y, size_t n, VecOp vec_op,
                                 ScalarOp scalar_op) {
  if (as && bs)
    run_binary_avx2<true, true>(a, b, y, n, vec_op, scalar_op);
  else if (as)
    run_binary_avx2<true, false>(a, b, y, n, vec_op, scalar_op);
  else if (bs)
    run_binary_avx2<false, true>(a, b, y, n, vec_op, scalar_op);
  else
    run_binary_avx2<false, false>(a, b, y, n, vec_op, scalar_op);
}

} // namespace

extern "C" void vocal_cpu_element_avx2(uint32_t op, const float *a, size_t as,
                                       const float *b, size_t bs, float *y,
                                       size_t n, float alpha) {
  const __m256 zero = _mm256_setzero_ps(), slope = _mm256_set1_ps(alpha);
  switch (op) {
  case 5:
    dispatch_binary_avx2(
        a, as, b, bs, y, n,
        [](__m256 x, __m256 z) { return _mm256_add_ps(x, z); },
        [](float x, float z) { return x + z; });
    return;
  case 6:
    dispatch_binary_avx2(
        a, as, b, bs, y, n,
        [](__m256 x, __m256 z) { return _mm256_sub_ps(x, z); },
        [](float x, float z) { return x - z; });
    return;
  case 7:
    dispatch_binary_avx2(
        a, as, b, bs, y, n,
        [](__m256 x, __m256 z) { return _mm256_mul_ps(x, z); },
        [](float x, float z) { return x * z; });
    return;
  case 8:
    dispatch_binary_avx2(
        a, as, b, bs, y, n,
        [](__m256 x, __m256 z) { return _mm256_div_ps(x, z); },
        [](float x, float z) { return x / z; });
    return;
  case 10:
    dispatch_binary_avx2(
        a, as, b, bs, y, n,
        [](__m256 x, __m256 z) { return _mm256_max_ps(x, z); },
        [](float x, float z) { return std::max(x, z); });
    return;
  case 11:
    dispatch_binary_avx2(
        a, as, b, bs, y, n,
        [](__m256 x, __m256 z) { return _mm256_min_ps(x, z); },
        [](float x, float z) { return std::min(x, z); });
    return;
  case 12: {
    const __m256 a_scalar = as ? zero : _mm256_max_ps(_mm256_set1_ps(*a), zero);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      const __m256 r = as ? _mm256_max_ps(_mm256_loadu_ps(a + i), zero) : a_scalar;
      _mm256_storeu_ps(y + i, r);
    }
    for (; i < n; ++i)
      y[i] = std::max(a[i * as], 0.f);
    return;
  }
  case 13: {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      const __m256 x = as ? _mm256_loadu_ps(a + i) : _mm256_set1_ps(*a);
      _mm256_storeu_ps(y + i,
                       _mm256_blendv_ps(x, _mm256_mul_ps(x, slope),
                                        _mm256_cmp_ps(x, zero, _CMP_LT_OQ)));
    }
    for (; i < n; ++i) {
      const float x = a[i * as];
      y[i] = x < 0 ? x * alpha : x;
    }
    return;
  }
  case 52:
    dispatch_binary_avx2(
        a, as, b, bs, y, n,
        [zero, slope](__m256 x, __m256 z) {
          const __m256 s = _mm256_add_ps(x, z);
          return _mm256_blendv_ps(s, _mm256_mul_ps(s, slope),
                                  _mm256_cmp_ps(s, zero, _CMP_LT_OQ));
        },
        [alpha](float x, float z) {
          const float s = x + z;
          return s < 0 ? s * alpha : s;
        });
    return;
  default:
    return;
  }
}
