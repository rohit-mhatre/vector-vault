#pragma once
#include "distance.hpp"
#include "distance_simd.hpp"
#include "hnsw_node.hpp"
#include "priority_queue.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <shared_mutex>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace vvault {

/**
 * @brief HNSW Index for Approximate Nearest Neighbor Search
 *
 * Implementation of Hierarchical Navigable Small World graphs.
 * Paper: https://arxiv.org/abs/1603.09320
 */
class HNSWIndex {
public:
  /**
   * @brief Configuration parameters for HNSW
   */
  struct Config {
    size_t M;               // Max bi-directional links per layer
    size_t M_max_0;         // Max links for layer 0 (2 * M)
    size_t ef_construction; // Dynamic candidate list size during insert
    size_t ef_search;       // Dynamic candidate list size during search
    float ml;               // Layer selection multiplier

    // Default constructor with standard parameters
    Config()
        : M(16), M_max_0(32), ef_construction(200), ef_search(50),
          ml(1.0f / std::log(2.0f)) {}

    /**
     * @brief Validate configuration parameters
     */
    bool is_valid() const {
      return M > 0 && M_max_0 >= M && ef_construction > 0 && ef_search > 0 &&
             ml > 0.0f;
    }
  };

  /**
   * @brief Construct HNSW index
   *
   * @param dimension Vector dimension (all vectors must have same dimension)
   * @param config HNSW configuration parameters
   */
  explicit HNSWIndex(size_t dimension, Config config = Config())
      : dim_(dimension), config_(config), entry_point_id_(0), max_layer_(-1),
        node_counter_(0) {

    if (!config_.is_valid()) {
      throw std::invalid_argument("Invalid HNSW configuration");
    }
  }

  /**
   * @brief Insert a vector into the index
   *
   * @param id User-provided unique ID for this vector
   * @param vector Vector data (must be dimension dim_)
   */
  void insert(uint64_t id, std::span<const float> vector);

  /**
   * @brief Search for k nearest neighbors
   *
   * @param query Query vector (must be dimension dim_)
   * @param k Number of nearest neighbors to return
   * @return Vector of (id, distance) pairs, sorted by distance
   */
  std::vector<std::pair<uint64_t, float>> search(std::span<const float> query,
                                                 size_t k);

  /**
   * @brief Get number of vectors in the index
   */
  size_t size() const {
    std::shared_lock lock(mutex_);
    return nodes_.size();
  }

  /**
   * @brief Get vector dimension
   */
  size_t dimension() const { return dim_; }

  /**
   * @brief Get current configuration
   */
  const Config &config() const { return config_; }

private:
  // Core data structures
  size_t dim_;    // Vector dimension
  Config config_; // HNSW parameters
  std::unordered_map<uint64_t, std::unique_ptr<HNSWNode>> nodes_; // All nodes
  uint64_t entry_point_id_;         // Entry point for search
  int max_layer_;                   // Current max layer in graph
  uint64_t node_counter_;           // Internal node counter
  mutable std::shared_mutex mutex_; // Thread safety

  /**
   * @brief Generate random layer for new node
   *
   * Uses exponential decay: P(layer = l) = (1/M)^l
   *
   * @return Layer number (0 = bottom layer)
   */
  int get_random_layer() {
    static thread_local std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);

    // Exponential decay: -ln(r) * ml
    int layer = static_cast<int>(-std::log(r) * config_.ml);
    return layer;
  }

  /**
   * @brief Compute distance between query and a node
   *
   * @param query Query vector
   * @param node_id Node ID to compute distance to
   * @return Distance value
   */
  float compute_distance(std::span<const float> query, uint64_t node_id) const {
    const auto &node = nodes_.at(node_id);
    return distance::simd::l2_squared_simd(query, node->data);
  }

  /**
   * @brief Search layer for nearest neighbors
   *
   * Greedy search through the graph at a specific layer.
   *
   * @param query Query vector
   * @param entry_points Starting points for search
   * @param ef Size of dynamic candidate list
   * @param layer Layer to search
   * @return Set of nearest neighbor IDs
   */
  std::vector<uint32_t> search_layer(std::span<const float> query,
                                     const std::vector<uint32_t> &entry_points,
                                     size_t ef, int layer) const;

  /**
   * @brief Select M neighbors from candidates using heuristic
   *
   * @param query Query vector (for distance computation)
   * @param candidates Candidate neighbor IDs
   * @param M Number of neighbors to select
   * @return Selected neighbor IDs
   */
  std::vector<uint32_t>
  select_neighbors(std::span<const float> query,
                   const std::vector<uint32_t> &candidates, size_t M) const;
};

} // namespace vvault
