#include "core/distance.hpp"
#include "core/distance_simd.hpp"
#include <benchmark/benchmark.h>
#include <random>
#include <vector>

using namespace vvault::distance;

// Random vector generator
std::vector<float> random_vec(size_t dim) {
  static std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> vec(dim);
  for (auto &v : vec)
    v = dist(rng);
  return vec;
}

// ============================================================================
// L2 Squared Benchmarks
// ============================================================================

static void BM_L2_Naive_128(benchmark::State &state) {
  auto a = random_vec(128);
  auto b = random_vec(128);
  for (auto _ : state) {
    benchmark::DoNotOptimize(l2_squared(a, b));
  }
}
BENCHMARK(BM_L2_Naive_128);

static void BM_L2_AVX2_128(benchmark::State &state) {
  auto a = random_vec(128);
  auto b = random_vec(128);
  for (auto _ : state) {
    benchmark::DoNotOptimize(simd::l2_squared_avx2(a, b));
  }
}
BENCHMARK(BM_L2_AVX2_128);

static void BM_L2_Naive_512(benchmark::State &state) {
  auto a = random_vec(512);
  auto b = random_vec(512);
  for (auto _ : state) {
    benchmark::DoNotOptimize(l2_squared(a, b));
  }
}
BENCHMARK(BM_L2_Naive_512);

static void BM_L2_AVX2_512(benchmark::State &state) {
  auto a = random_vec(512);
  auto b = random_vec(512);
  for (auto _ : state) {
    benchmark::DoNotOptimize(simd::l2_squared_avx2(a, b));
  }
}
BENCHMARK(BM_L2_AVX2_512);

static void BM_L2_Naive_1536(benchmark::State &state) {
  auto a = random_vec(1536);
  auto b = random_vec(1536);
  for (auto _ : state) {
    benchmark::DoNotOptimize(l2_squared(a, b));
  }
}
BENCHMARK(BM_L2_Naive_1536);

static void BM_L2_AVX2_1536(benchmark::State &state) {
  auto a = random_vec(1536);
  auto b = random_vec(1536);
  for (auto _ : state) {
    benchmark::DoNotOptimize(simd::l2_squared_avx2(a, b));
  }
}
BENCHMARK(BM_L2_AVX2_1536);

// ============================================================================
// Cosine Distance Benchmarks
// ============================================================================

static void BM_Cosine_Naive_512(benchmark::State &state) {
  auto a = random_vec(512);
  auto b = random_vec(512);
  for (auto _ : state) {
    benchmark::DoNotOptimize(cosine_distance(a, b));
  }
}
BENCHMARK(BM_Cosine_Naive_512);

static void BM_Cosine_AVX2_512(benchmark::State &state) {
  auto a = random_vec(512);
  auto b = random_vec(512);
  for (auto _ : state) {
    benchmark::DoNotOptimize(simd::cosine_distance_avx2(a, b));
  }
}
BENCHMARK(BM_Cosine_AVX2_512);

BENCHMARK_MAIN();
