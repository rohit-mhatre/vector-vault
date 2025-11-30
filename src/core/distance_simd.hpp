#pragma once
#include <cmath>
#include <span>

// Platform-specific SIMD headers
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define VECTOR_VAULT_NEON
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) ||           \
    defined(_M_IX86)
#include <immintrin.h>
#define VECTOR_VAULT_AVX2
#endif

namespace vvault::distance::simd {

#ifdef VECTOR_VAULT_NEON
/**
 * @brief ARM NEON-optimized squared Euclidean distance
 *
 * Processes 4 floats at a time using 128-bit NEON registers.
 * ARM NEON is the ARM equivalent of Intel's SSE/AVX.
 */
inline float l2_squared_neon(std::span<const float> a,
                             std::span<const float> b) {
  const size_t dim = a.size();
  const float *pa = a.data();
  const float *pb = b.data();

  float32x4_t sum = vdupq_n_f32(0.0f);

  size_t i = 0;
  // Process 4 floats at a time
  for (; i + 4 <= dim; i += 4) {
    float32x4_t va = vld1q_f32(pa + i);
    float32x4_t vb = vld1q_f32(pb + i);
    float32x4_t diff = vsubq_f32(va, vb);
    sum = vfmaq_f32(sum, diff, diff); // sum += diff * diff (FMA)
  }

  // Horizontal sum: reduce 4 floats to 1
  float result = vaddvq_f32(sum); // ARM NEON has convenient horizontal add

  // Handle remaining elements
  for (; i < dim; ++i) {
    float diff = pa[i] - pb[i];
    result += diff * diff;
  }

  return result;
}

inline float cosine_distance_neon(std::span<const float> a,
                                  std::span<const float> b) {
  const size_t dim = a.size();
  const float *pa = a.data();
  const float *pb = b.data();

  float32x4_t dot_vec = vdupq_n_f32(0.0f);
  float32x4_t norm_a_vec = vdupq_n_f32(0.0f);
  float32x4_t norm_b_vec = vdupq_n_f32(0.0f);

  size_t i = 0;
  for (; i + 4 <= dim; i += 4) {
    float32x4_t va = vld1q_f32(pa + i);
    float32x4_t vb = vld1q_f32(pb + i);

    dot_vec = vfmaq_f32(dot_vec, va, vb);
    norm_a_vec = vfmaq_f32(norm_a_vec, va, va);
    norm_b_vec = vfmaq_f32(norm_b_vec, vb, vb);
  }

  float dot = vaddvq_f32(dot_vec);
  float norm_a = vaddvq_f32(norm_a_vec);
  float norm_b = vaddvq_f32(norm_b_vec);

  // Process remainder
  for (; i < dim; ++i) {
    dot += pa[i] * pb[i];
    norm_a += pa[i] * pa[i];
    norm_b += pb[i] * pb[i];
  }

  if (norm_a == 0.0f || norm_b == 0.0f) {
    return 1.0f;
  }

  float cosine_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
  return 1.0f - cosine_sim;
}

inline float dot_product_distance_neon(std::span<const float> a,
                                       std::span<const float> b) {
  const size_t dim = a.size();
  const float *pa = a.data();
  const float *pb = b.data();

  float32x4_t sum_vec = vdupq_n_f32(0.0f);

  size_t i = 0;
  for (; i + 4 <= dim; i += 4) {
    float32x4_t va = vld1q_f32(pa + i);
    float32x4_t vb = vld1q_f32(pb + i);
    sum_vec = vfmaq_f32(sum_vec, va, vb);
  }

  float result = vaddvq_f32(sum_vec);

  // Handle remainder
  for (; i < dim; ++i) {
    result += pa[i] * pb[i];
  }

  return -result;
}

// Aliases for platform-independent code
inline float l2_squared_simd(std::span<const float> a,
                             std::span<const float> b) {
  return l2_squared_neon(a, b);
}

inline float cosine_distance_simd(std::span<const float> a,
                                  std::span<const float> b) {
  return cosine_distance_neon(a, b);
}

inline float dot_product_distance_simd(std::span<const float> a,
                                       std::span<const float> b) {
  return dot_product_distance_neon(a, b);
}

#elif defined(VECTOR_VAULT_AVX2)
/**
 * @brief AVX2-optimized squared Euclidean distance (x86-64 only)
 */
inline float l2_squared_avx2(std::span<const float> a,
                             std::span<const float> b) {
  const size_t dim = a.size();
  const float *pa = a.data();
  const float *pb = b.data();

  __m256 sum = _mm256_setzero_ps();

  size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    __m256 va = _mm256_loadu_ps(pa + i);
    __m256 vb = _mm256_loadu_ps(pb + i);
    __m256 diff = _mm256_sub_ps(va, vb);
    sum = _mm256_fmadd_ps(diff, diff, sum);
  }

  // Horizontal sum
  __m128 hi = _mm256_extractf128_ps(sum, 1);
  __m128 lo = _mm256_castps256_ps128(sum);
  __m128 sum128 = _mm_add_ps(hi, lo);
  sum128 = _mm_hadd_ps(sum128, sum128);
  sum128 = _mm_hadd_ps(sum128, sum128);

  float result = _mm_cvtss_f32(sum128);

  for (; i < dim; ++i) {
    float diff = pa[i] - pb[i];
    result += diff * diff;
  }

  return result;
}

inline float cosine_distance_avx2(std::span<const float> a,
                                  std::span<const float> b) {
  const size_t dim = a.size();
  const float *pa = a.data();
  const float *pb = b.data();

  __m256 dot_vec = _mm256_setzero_ps();
  __m256 norm_a_vec = _mm256_setzero_ps();
  __m256 norm_b_vec = _mm256_setzero_ps();

  size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    __m256 va = _mm256_loadu_ps(pa + i);
    __m256 vb = _mm256_loadu_ps(pb + i);

    dot_vec = _mm256_fmadd_ps(va, vb, dot_vec);
    norm_a_vec = _mm256_fmadd_ps(va, va, norm_a_vec);
    norm_b_vec = _mm256_fmadd_ps(vb, vb, norm_b_vec);
  }

  auto horizontal_sum = [](const __m256 &vec) -> float {
    __m128 hi = _mm256_extractf128_ps(vec, 1);
    __m128 lo = _mm256_castps256_ps128(vec);
    __m128 sum = _mm_add_ps(hi, lo);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
  };

  float dot = horizontal_sum(dot_vec);
  float norm_a = horizontal_sum(norm_a_vec);
  float norm_b = horizontal_sum(norm_b_vec);

  for (; i < dim; ++i) {
    dot += pa[i] * pb[i];
    norm_a += pa[i] * pa[i];
    norm_b += pb[i] * pb[i];
  }

  if (norm_a == 0.0f || norm_b == 0.0f) {
    return 1.0f;
  }

  float cosine_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
  return 1.0f - cosine_sim;
}

inline float dot_product_distance_avx2(std::span<const float> a,
                                       std::span<const float> b) {
  const size_t dim = a.size();
  const float *pa = a.data();
  const float *pb = b.data();

  __m256 sum_vec = _mm256_setzero_ps();

  size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    __m256 va = _mm256_loadu_ps(pa + i);
    __m256 vb = _mm256_loadu_ps(pb + i);
    sum_vec = _mm256_fmadd_ps(va, vb, sum_vec);
  }

  __m128 hi = _mm256_extractf128_ps(sum_vec, 1);
  __m128 lo = _mm256_castps256_ps128(sum_vec);
  __m128 sum128 = _mm_add_ps(hi, lo);
  sum128 = _mm_hadd_ps(sum128, sum128);
  sum128 = _mm_hadd_ps(sum128, sum128);

  float result = _mm_cvtss_f32(sum128);

  for (; i < dim; ++i) {
    result += pa[i] * pb[i];
  }

  return -result;
}

// Aliases
inline float l2_squared_simd(std::span<const float> a,
                             std::span<const float> b) {
  return l2_squared_avx2(a, b);
}

inline float cosine_distance_simd(std::span<const float> a,
                                  std::span<const float> b) {
  return cosine_distance_avx2(a, b);
}

inline float dot_product_distance_simd(std::span<const float> a,
                                       std::span<const float> b) {
  return dot_product_distance_avx2(a, b);
}

#else
// Fallback to naive implementations if no SIMD available
#include "distance.hpp"

inline float l2_squared_simd(std::span<const float> a,
                             std::span<const float> b) {
  return distance::l2_squared(a, b);
}

inline float cosine_distance_simd(std::span<const float> a,
                                  std::span<const float> b) {
  return distance::cosine_distance(a, b);
}

inline float dot_product_distance_simd(std::span<const float> a,
                                       std::span<const float> b) {
  return distance::dot_product_distance(a, b);
}
#endif

} // namespace vvault::distance::simd
