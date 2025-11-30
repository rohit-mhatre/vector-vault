#pragma once
#include <chrono>
#include <iostream>
#include <string>

namespace vvault::utils {

/**
 * @brief Simple RAII timer for benchmarking code sections
 */
class Timer {
public:
  explicit Timer(const std::string &name)
      : name_(name), start_(std::chrono::high_resolution_clock::now()) {}

  ~Timer() {
    auto end = std::chrono::high_resolution_clock::now();
    auto duration =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start_);
    std::cout << "[Timer] " << name_ << ": " << duration.count() << " μs"
              << std::endl;
  }

  // Get elapsed time without destroying the timer
  long long elapsed_us() const {
    auto now = std::chrono::high_resolution_clock::now();
    return std::chrono::duration_cast<std::chrono::microseconds>(now - start_)
        .count();
  }

private:
  std::string name_;
  std::chrono::time_point<std::chrono::high_resolution_clock> start_;
};

} // namespace vvault::utils
