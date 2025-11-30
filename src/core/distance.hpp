#pragma once
#include <cmath>
#include <span>

namespace vvault::distance {

/**
 * @brief Naive implementation of squared Euclidean distance (L2)
 *
 * Computes sum((a[i] - b[i])^2) for all i
 * Time complexity: O(n)
 *
 * @param a First vector
 * @param b Second vector
 * @return Squared Euclidean distance
 */
inline float l2_squared(std::span<const float> a, std::span<const float> b) {
  float sum = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    float diff = a[i] - b[i];
    sum += diff * diff;
  }
  return sum;
}

/**
 * @brief Cosine distance (1 - cosine similarity)
 *
 * Computes 1 - (a · b) / (||a|| * ||b||)
 * Returns value in range [0, 2] where 0 means identical direction
 *
 * @param a First vector
 * @param b Second vector
 * @return Cosine distance
 */
inline float cosine_distance(std::span<const float> a,
                             std::span<const float> b) {
  float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;

  for (size_t i = 0; i < a.size(); ++i) {
    dot += a[i] * b[i];
    norm_a += a[i] * a[i];
    norm_b += b[i] * b[i];
  }

  // Avoid division by zero
  if (norm_a == 0.0f || norm_b == 0.0f) {
    return 1.0f; // Maximum distance for zero vectors
  }

  float cosine_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
  return 1.0f - cosine_sim;
}

/**
 * @brief Negative dot product (for use as distance metric)
 *
 * Returns -sum(a[i] * b[i])
 * Negative because larger dot products mean more similar vectors,
 * but we want smaller values for closer vectors.
 *
 * @param a First vector
 * @param b Second vector
 * @return Negative dot product
 */
inline float dot_product_distance(std::span<const float> a,
                                  std::span<const float> b) {
  float sum = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    sum += a[i] * b[i];
  }
  return -sum; // Negate so that higher similarity = lower distance
}

} // namespace vvault::distance
