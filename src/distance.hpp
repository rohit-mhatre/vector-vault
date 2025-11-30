#pragma once

#include <cstddef>
#include <cmath>
#include <immintrin.h> // AVX2 intrinsics

namespace VectorVault {
namespace Distance {

/**
 * @brief Naive implementation of squared Euclidean distance (L2_SQ)
 * 
 * Computes sum((a[i] - b[i])^2) for all i
 * 
 * @param a First vector
 * @param b Second vector
 * @param size Dimension of vectors
 * @return Squared Euclidean distance
 */
inline float euclidean_sq_naive(const float* a, const float* b, size_t size) {
    float sum = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

/**
 * @brief AVX2-optimized implementation of squared Euclidean distance (L2_SQ)
 * 
 * Processes 8 floats at a time using AVX2 SIMD instructions.
 * Falls back to scalar processing for remaining elements.
 * 
 * @param a First vector (must be aligned to at least 4-byte boundary)
 * @param b Second vector (must be aligned to at least 4-byte boundary)
 * @param size Dimension of vectors
 * @return Squared Euclidean distance
 */
inline float euclidean_sq_avx2(const float* a, const float* b, size_t size) {
    // Initialize accumulator to zero
    __m256 sum_vec = _mm256_setzero_ps();
    
    // Process 8 floats at a time
    size_t i = 0;
    const size_t simd_size = 8; // AVX2 processes 8 floats (256 bits / 32 bits per float)
    const size_t simd_end = size - (size % simd_size);
    
    for (; i < simd_end; i += simd_size) {
        // Load 8 floats from each array
        // Using unaligned loads (_mm256_loadu_ps) for flexibility
        // For aligned data, use _mm256_load_ps instead
        __m256 a_vec = _mm256_loadu_ps(&a[i]);
        __m256 b_vec = _mm256_loadu_ps(&b[i]);
        
        // Compute difference: (a - b)
        __m256 diff = _mm256_sub_ps(a_vec, b_vec);
        
        // Compute squared difference: (a - b)^2
        // Using FMA (Fused Multiply-Add) for better performance and accuracy
        // diff * diff + sum_vec
        sum_vec = _mm256_fmadd_ps(diff, diff, sum_vec);
    }
    
    // Horizontal sum: add all 8 floats in sum_vec
    // Extract high and low 128-bit lanes
    __m128 low = _mm256_castps256_ps128(sum_vec);
    __m128 high = _mm256_extractf128_ps(sum_vec, 1);
    
    // Add the two 128-bit lanes
    __m128 sum128 = _mm_add_ps(low, high);
    
    // Horizontal add within 128-bit register
    // sum128 = [a, b, c, d]
    // After hadd: [a+b, c+d, a+b, c+d]
    sum128 = _mm_hadd_ps(sum128, sum128);
    // After second hadd: [a+b+c+d, a+b+c+d, a+b+c+d, a+b+c+d]
    sum128 = _mm_hadd_ps(sum128, sum128);
    
    // Extract the final sum
    float sum = _mm_cvtss_f32(sum128);
    
    // Process remaining elements (scalar fallback)
    for (; i < size; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    
    return sum;
}

/**
 * @brief Naive implementation of cosine similarity
 * 
 * Computes (a · b) / (||a|| * ||b||)
 * Returns value in range [-1, 1] where 1 means identical direction
 * 
 * @param a First vector
 * @param b Second vector
 * @param size Dimension of vectors
 * @return Cosine similarity
 */
inline float cosine_similarity_naive(const float* a, const float* b, size_t size) {
    float dot_product = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    
    for (size_t i = 0; i < size; ++i) {
        dot_product += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    
    // Avoid division by zero
    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 0.0f;
    }
    
    return dot_product / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

/**
 * @brief AVX2-optimized implementation of cosine similarity
 * 
 * Computes dot product and norms simultaneously using SIMD
 * 
 * @param a First vector
 * @param b Second vector
 * @param size Dimension of vectors
 * @return Cosine similarity
 */
inline float cosine_similarity_avx2(const float* a, const float* b, size_t size) {
    __m256 dot_vec = _mm256_setzero_ps();
    __m256 norm_a_vec = _mm256_setzero_ps();
    __m256 norm_b_vec = _mm256_setzero_ps();
    
    size_t i = 0;
    const size_t simd_size = 8;
    const size_t simd_end = size - (size % simd_size);
    
    for (; i < simd_end; i += simd_size) {
        __m256 a_vec = _mm256_loadu_ps(&a[i]);
        __m256 b_vec = _mm256_loadu_ps(&b[i]);
        
        // Accumulate dot product: a * b
        dot_vec = _mm256_fmadd_ps(a_vec, b_vec, dot_vec);
        
        // Accumulate norm of a: a * a
        norm_a_vec = _mm256_fmadd_ps(a_vec, a_vec, norm_a_vec);
        
        // Accumulate norm of b: b * b
        norm_b_vec = _mm256_fmadd_ps(b_vec, b_vec, norm_b_vec);
    }
    
    // Horizontal sum for all three accumulators
    auto horizontal_sum = [](const __m256& vec) -> float {
        __m128 low = _mm256_castps256_ps128(vec);
        __m128 high = _mm256_extractf128_ps(vec, 1);
        __m128 sum128 = _mm_add_ps(low, high);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        return _mm_cvtss_f32(sum128);
    };
    
    float dot_product = horizontal_sum(dot_vec);
    float norm_a = horizontal_sum(norm_a_vec);
    float norm_b = horizontal_sum(norm_b_vec);
    
    // Process remaining elements
    for (; i < size; ++i) {
        dot_product += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    
    // Avoid division by zero
    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 0.0f;
    }
    
    return dot_product / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

/**
 * @brief Naive implementation of dot product
 * 
 * @param a First vector
 * @param b Second vector
 * @param size Dimension of vectors
 * @return Dot product
 */
inline float dot_product_naive(const float* a, const float* b, size_t size) {
    float sum = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

/**
 * @brief AVX2-optimized implementation of dot product
 * 
 * @param a First vector
 * @param b Second vector
 * @param size Dimension of vectors
 * @return Dot product
 */
inline float dot_product_avx2(const float* a, const float* b, size_t size) {
    __m256 sum_vec = _mm256_setzero_ps();
    
    size_t i = 0;
    const size_t simd_size = 8;
    const size_t simd_end = size - (size % simd_size);
    
    for (; i < simd_end; i += simd_size) {
        __m256 a_vec = _mm256_loadu_ps(&a[i]);
        __m256 b_vec = _mm256_loadu_ps(&b[i]);
        
        // Accumulate: a * b
        sum_vec = _mm256_fmadd_ps(a_vec, b_vec, sum_vec);
    }
    
    // Horizontal sum
    __m128 low = _mm256_castps256_ps128(sum_vec);
    __m128 high = _mm256_extractf128_ps(sum_vec, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    
    float sum = _mm_cvtss_f32(sum128);
    
    // Process remaining elements
    for (; i < size; ++i) {
        sum += a[i] * b[i];
    }
    
    return sum;
}

} // namespace Distance
} // namespace VectorVault
