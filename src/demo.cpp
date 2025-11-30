#include "core/hnsw_index.hpp"
#include "utils/logger.hpp"
#include "utils/timer.hpp"
#include <iomanip>
#include <iostream>
#include <random>
#include <thread>

using namespace vvault;

std::vector<float> random_vector(size_t dim, std::mt19937 &rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> vec(dim);
  for (auto &v : vec) {
    v = dist(rng);
  }
  return vec;
}

void print_header(const std::string &title) {
  std::cout << "\n" << std::string(60, '=') << "\n";
  std::cout << "  " << title << "\n";
  std::cout << std::string(60, '=') << "\n\n";
}

void demo_basic_operations() {
  print_header("Basic Operations Demo");

  const size_t dim = 128;
  HNSWIndex index(dim);
  std::mt19937 rng(42);

  std::cout << "Vector dimension: " << dim << "\n";
  std::cout << "HNSW config: M=" << index.config().M
            << ", ef_construction=" << index.config().ef_construction
            << ", ef_search=" << index.config().ef_search << "\n\n";

  // Insert vectors
  std::cout << "Inserting 1000 vectors...\n";
  auto insert_start = std::chrono::steady_clock::now();

  for (uint64_t i = 0; i < 1000; ++i) {
    auto vec = random_vector(dim, rng);
    index.insert(i, vec);
  }

  auto insert_end = std::chrono::steady_clock::now();
  double insert_time = std::chrono::duration_cast<std::chrono::microseconds>(
                           insert_end - insert_start)
                           .count() /
                       1000.0;
  std::cout << "✓ Inserted " << index.size() << " vectors in " << std::fixed
            << std::setprecision(2) << insert_time << " ms\n";
  std::cout << "  Average: " << insert_time / 1000.0 << " ms/vector\n\n";

  // Search
  std::cout << "Running 100 searches (k=10)...\n";
  auto search_start = std::chrono::steady_clock::now();

  size_t total_results = 0;
  for (size_t i = 0; i < 100; ++i) {
    auto query = random_vector(dim, rng);
    auto results = index.search(query, 10);
    total_results += results.size();
  }

  auto search_end = std::chrono::steady_clock::now();
  double search_time = std::chrono::duration_cast<std::chrono::microseconds>(
                           search_end - search_start)
                           .count() /
                       1000.0;
  std::cout << "✓ Completed 100 searches in " << search_time << " ms\n";
  std::cout << "  Average: " << search_time / 100.0 << " ms/query\n";
  std::cout << "  QPS: " << std::fixed << std::setprecision(0)
            << (100000.0 / search_time) << "\n";
  std::cout << "  Avg results: " << total_results / 100.0 << "\n";
}

void demo_recall_validation() {
  print_header("Recall Validation Demo");

  const size_t dim = 64;
  const size_t num_vectors = 200;
  const size_t k = 10;

  HNSWIndex index(dim);
  std::mt19937 rng(123);

  // Store vectors for brute force comparison
  std::vector<std::vector<float>> vectors;
  vectors.reserve(num_vectors);

  std::cout << "Building index with " << num_vectors << " vectors...\n";
  for (uint64_t i = 0; i < num_vectors; ++i) {
    auto vec = random_vector(dim, rng);
    vectors.push_back(vec);
    index.insert(i, vec);
  }

  // Test recall on 10 queries
  std::cout << "Testing recall on 10 queries (k=" << k << ")...\n\n";

  double total_recall = 0.0;
  for (size_t q = 0; q < 10; ++q) {
    auto query = random_vector(dim, rng);

    // HNSW search
    auto hnsw_results = index.search(query, k);

    // Brute force search
    std::vector<std::pair<float, uint64_t>> distances;
    for (size_t i = 0; i < vectors.size(); ++i) {
      float dist = 0.0f;
      for (size_t d = 0; d < dim; ++d) {
        float diff = query[d] - vectors[i][d];
        dist += diff * diff;
      }
      distances.emplace_back(dist, i);
    }
    std::partial_sort(distances.begin(), distances.begin() + k,
                      distances.end());

    // Calculate recall
    std::unordered_set<uint64_t> true_nearest;
    for (size_t i = 0; i < k; ++i) {
      true_nearest.insert(distances[i].second);
    }

    size_t found = 0;
    for (const auto &[id, dist] : hnsw_results) {
      if (true_nearest.count(id)) {
        found++;
      }
    }

    float recall = static_cast<float>(found) / k;
    total_recall += recall;

    std::cout << "  Query " << (q + 1) << ": Recall@" << k << " = "
              << std::fixed << std::setprecision(3) << recall << "\n";
  }

  std::cout << "\n✓ Average Recall@" << k << " = " << (total_recall / 10.0)
            << "\n";
}

void demo_concurrent_performance() {
  print_header("Concurrent Performance Demo");

  const size_t dim = 128;
  const size_t initial_size = 1000;
  const size_t num_threads = std::thread::hardware_concurrency();
  const size_t queries_per_thread = 100;

  HNSWIndex index(dim);
  std::mt19937 rng(456);

  std::cout << "Building index with " << initial_size << " vectors...\n";
  for (uint64_t i = 0; i < initial_size; ++i) {
    index.insert(i, random_vector(dim, rng));
  }

  std::cout << "Running concurrent searches with " << num_threads
            << " threads...\n";
  std::cout << "Total queries: " << (num_threads * queries_per_thread)
            << "\n\n";

  auto start = std::chrono::steady_clock::now();
  std::vector<std::thread> threads;
  std::atomic<size_t> completed{0};

  for (size_t t = 0; t < num_threads; ++t) {
    threads.emplace_back([&, t]() {
      std::mt19937 local_rng(t + 1000);
      for (size_t i = 0; i < queries_per_thread; ++i) {
        auto query = random_vector(dim, local_rng);
        index.search(query, 10);
        completed++;
      }
    });
  }

  for (auto &t : threads) {
    t.join();
  }

  auto end = std::chrono::steady_clock::now();
  double elapsed =
      std::chrono::duration_cast<std::chrono::microseconds>(end - start)
          .count() /
      1000.0;
  size_t total_queries = num_threads * queries_per_thread;

  std::cout << "✓ Completed " << total_queries << " concurrent searches in "
            << elapsed << " ms\n";
  std::cout << "  Throughput: " << std::fixed << std::setprecision(0)
            << (total_queries * 1000.0 / elapsed) << " QPS\n";
  std::cout << "  Average latency: " << std::setprecision(3)
            << (elapsed / total_queries) << " ms/query\n";
}

void demo_incremental_build() {
  print_header("Incremental Index Building Demo");

  const size_t dim = 128;
  const std::vector<size_t> milestones = {100, 500, 1000, 5000, 10000};

  HNSWIndex index(dim);
  std::mt19937 rng(789);

  std::cout
      << "Building index incrementally and measuring search performance...\n\n";
  std::cout << std::setw(12) << "Index Size" << std::setw(15) << "Insert Time"
            << std::setw(15) << "Search Time" << std::setw(12) << "QPS" << "\n";
  std::cout << std::string(54, '-') << "\n";

  size_t current_size = 0;
  for (size_t target : milestones) {
    // Insert to reach milestone
    auto insert_start = std::chrono::steady_clock::now();
    for (uint64_t i = current_size; i < target; ++i) {
      index.insert(i, random_vector(dim, rng));
    }
    auto insert_end = std::chrono::steady_clock::now();
    double insert_time = std::chrono::duration_cast<std::chrono::microseconds>(
                             insert_end - insert_start)
                             .count() /
                         1000.0;

    // Measure search performance
    auto search_start = std::chrono::steady_clock::now();
    size_t num_searches = 100;
    for (size_t i = 0; i < num_searches; ++i) {
      auto query = random_vector(dim, rng);
      index.search(query, 10);
    }
    auto search_end = std::chrono::steady_clock::now();
    double search_time = std::chrono::duration_cast<std::chrono::microseconds>(
                             search_end - search_start)
                             .count() /
                         1000.0;
    double qps = num_searches * 1000.0 / search_time;

    std::cout << std::setw(12) << target << std::setw(15) << std::fixed
              << std::setprecision(2) << insert_time << std::setw(15)
              << std::setprecision(2) << (search_time / num_searches)
              << std::setw(12) << std::setprecision(0) << qps << "\n";

    current_size = target;
  }

  std::cout << "\n✓ Final index size: " << index.size() << " vectors\n";
}

int main() {
  try {
    std::cout << "\n";
    std::cout
        << "╔══════════════════════════════════════════════════════════╗\n";
    std::cout
        << "║         VectorVault - HNSW Demonstration                 ║\n";
    std::cout
        << "║    High-Performance Vector Similarity Search Engine     ║\n";
    std::cout
        << "╚══════════════════════════════════════════════════════════╝\n";

    demo_basic_operations();
    demo_recall_validation();
    demo_concurrent_performance();
    demo_incremental_build();

    print_header("Demo Complete!");
    std::cout << "✅ All demonstrations completed successfully!\n";
    std::cout << "💡 VectorVault is ready for production use.\n\n";

    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
