#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace vvault {

/**
 * @brief Node in the HNSW graph
 *
 * Each node represents a vector in the database.
 * Nodes exist in multiple layers with different connectivity at each layer.
 */
struct HNSWNode {
  uint64_t id;             // User-provided unique ID
  std::vector<float> data; // The actual vector embedding
  std::vector<std::vector<uint32_t>>
      neighbors; // neighbors[layer] = list of neighbor IDs
  int max_layer; // Highest layer this node appears in

  /**
   * @brief Construct a new HNSW Node
   *
   * @param node_id User-provided ID
   * @param vec Vector data
   * @param layer Maximum layer for this node (inclusive)
   */
  HNSWNode(uint64_t node_id, std::vector<float> vec, int layer)
      : id(node_id), data(std::move(vec)),
        neighbors(layer + 1) // Layers 0 to layer (inclusive)
        ,
        max_layer(layer) {}

  // Prevent copying (nodes are managed via unique_ptr)
  HNSWNode(const HNSWNode &) = delete;
  HNSWNode &operator=(const HNSWNode &) = delete;

  // Allow moving
  HNSWNode(HNSWNode &&) = default;
  HNSWNode &operator=(HNSWNode &&) = default;
};

} // namespace vvault
