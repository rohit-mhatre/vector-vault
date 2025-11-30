#pragma once
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace vvault {

/**
 * @brief Wrapper class for vector data
 *
 * Provides a clean interface for managing float vectors
 * with bounds checking and convenient accessors.
 */
class Vector {
public:
  /**
   * @brief Construct from existing data (copies)
   */
  explicit Vector(std::span<const float> data)
      : data_(data.begin(), data.end()) {}

  /**
   * @brief Construct zero-initialized vector
   */
  explicit Vector(size_t dim) : data_(dim, 0.0f) {}

  /**
   * @brief Construct from initializer list
   */
  Vector(std::initializer_list<float> init) : data_(init) {}

  // Accessors
  float *data() { return data_.data(); }
  const float *data() const { return data_.data(); }

  size_t size() const { return data_.size(); }
  size_t dim() const { return data_.size(); }

  // Element access
  float &operator[](size_t idx) { return data_[idx]; }
  const float &operator[](size_t idx) const { return data_[idx]; }

  float &at(size_t idx) {
    if (idx >= data_.size()) {
      throw std::out_of_range("Vector index out of range");
    }
    return data_[idx];
  }

  const float &at(size_t idx) const {
    if (idx >= data_.size()) {
      throw std::out_of_range("Vector index out of range");
    }
    return data_[idx];
  }

  // Span conversion for easy passing to algorithms
  std::span<const float> span() const {
    return std::span<const float>(data_.data(), data_.size());
  }

  std::span<float> span() {
    return std::span<float>(data_.data(), data_.size());
  }

private:
  std::vector<float> data_;
};

} // namespace vvault
