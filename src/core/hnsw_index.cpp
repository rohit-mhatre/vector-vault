#include "hnsw_index.hpp"
#include "utils/logger.hpp"
#include <algorithm>
#include <stdexcept>

namespace vvault {

void HNSWIndex::insert(uint64_t id, std::span<const float> vector) {
  if (vector.size() != dim_) {
    throw std::invalid_argument("Vector dimension mismatch");
  }

  std::unique_lock lock(mutex_);

  // Check if ID already exists
  if (nodes_.find(id) != nodes_.end()) {
    throw std::invalid_argument("Node with this ID already exists");
  }

  // Determine layer for new node
  int layer = get_random_layer();

  // Create new node
  auto new_node = std::make_unique<HNSWNode>(
      id, std::vector<float>(vector.begin(), vector.end()), layer);

  // First node becomes entry point
  if (nodes_.empty()) {
    entry_point_id_ = id;
    max_layer_ = layer;
    nodes_[id] = std::move(new_node);
    utils::Logger::info("Inserted first node as entry point, layer=" +
                        std::to_string(layer));
    return;
  }

  // Find entry points for insertion
  std::vector<uint32_t> entry_points = {static_cast<uint32_t>(entry_point_id_)};

  // Navigate down from top layer to target layer+1
  for (int lc = max_layer_; lc > layer; --lc) {
    entry_points = search_layer(vector, entry_points, 1, lc);
  }

  // Add node to map NOW (before connections, so select_neighbors can find it)
  nodes_[id] = std::move(new_node);

  // Insert into layers from layer down to 0
  for (int lc = std::min(layer, max_layer_); lc >= 0; --lc) {
    // Find candidates at this layer
    auto candidates =
        search_layer(vector, entry_points, config_.ef_construction, lc);

    // Select M neighbors
    size_t M = (lc == 0) ? config_.M_max_0 : config_.M;
    auto neighbors = select_neighbors(vector, candidates, M);

    // Add bidirectional links
    nodes_[id]->neighbors[lc] = neighbors;

    for (uint32_t neighbor_id : neighbors) {
      auto &neighbor = nodes_[neighbor_id];
      neighbor->neighbors[lc].push_back(id);

      // Prune neighbor's connections if exceeded max
      size_t max_conn = (lc == 0) ? config_.M_max_0 : config_.M;
      if (neighbor->neighbors[lc].size() > max_conn) {
        neighbor->neighbors[lc] =
            select_neighbors(neighbor->data, neighbor->neighbors[lc], max_conn);
      }
    }

    // Use best candidate as entry point for next layer
    if (!candidates.empty()) {
      entry_points = {candidates[0]};
    }
  }

  // Update entry point if new node is on a higher layer
  if (layer > max_layer_) {
    max_layer_ = layer;
    entry_point_id_ = id;
    utils::Logger::info("New entry point at layer=" + std::to_string(layer));
  }

  node_counter_++;
}

std::vector<std::pair<uint64_t, float>>
HNSWIndex::search(std::span<const float> query, size_t k) {
  if (query.size() != dim_) {
    throw std::invalid_argument("Query dimension mismatch");
  }

  std::shared_lock lock(mutex_);

  if (nodes_.empty()) {
    return {};
  }

  // Start from entry point
  std::vector<uint32_t> entry_points = {static_cast<uint32_t>(entry_point_id_)};

  // Navigate down from top layer to layer 0
  for (int lc = max_layer_; lc > 0; --lc) {
    entry_points = search_layer(query, entry_points, 1, lc);
  }

  // Search layer 0 with ef_search
  auto candidates =
      search_layer(query, entry_points, std::max(config_.ef_search, k), 0);

  // Compute distances and build result
  std::vector<std::pair<float, uint64_t>> results;
  results.reserve(candidates.size());

  for (uint32_t candidate_id : candidates) {
    float dist = compute_distance(query, candidate_id);
    results.emplace_back(dist, candidate_id);
  }

  // Sort by distance and take top k
  std::partial_sort(results.begin(),
                    results.begin() + std::min(k, results.size()),
                    results.end());

  // Convert to output format (id, distance)
  std::vector<std::pair<uint64_t, float>> output;
  output.reserve(std::min(k, results.size()));

  for (size_t i = 0; i < std::min(k, results.size()); ++i) {
    output.emplace_back(results[i].second, results[i].first);
  }

  return output;
}

std::vector<uint32_t>
HNSWIndex::search_layer(std::span<const float> query,
                        const std::vector<uint32_t> &entry_points, size_t ef,
                        int layer) const {
  std::unordered_set<uint32_t> visited;
  MinHeap candidates;
  MaxHeap nearest;

  // Initialize with entry points
  for (uint32_t ep : entry_points) {
    if (nodes_.find(ep) == nodes_.end())
      continue;

    float dist = compute_distance(query, ep);
    candidates.push(dist, ep);
    nearest.push(dist, ep);
    visited.insert(ep);
  }

  // Greedy search
  while (!candidates.empty()) {
    auto [curr_dist, curr_id] = candidates.pop();

    // Stop if current is further than furthest in result set
    if (curr_dist > nearest.top().first) {
      break;
    }

    const auto &curr_node = nodes_.at(curr_id);

    // Explore neighbors
    if (layer >= 0 && layer < static_cast<int>(curr_node->neighbors.size())) {
      for (uint32_t neighbor_id : curr_node->neighbors[layer]) {
        if (visited.count(neighbor_id))
          continue;
        visited.insert(neighbor_id);

        float dist = compute_distance(query, neighbor_id);

        if (dist < nearest.top().first || nearest.size() < ef) {
          candidates.push(dist, neighbor_id);
          nearest.push(dist, neighbor_id);

          // Prune if exceeds ef
          if (nearest.size() > ef) {
            nearest.pop();
          }
        }
      }
    }
  }

  // Extract results
  auto sorted = nearest.to_sorted_vector();
  std::vector<uint32_t> result;
  result.reserve(sorted.size());
  for (const auto &[dist, id] : sorted) {
    result.push_back(id);
  }

  return result;
}

std::vector<uint32_t>
HNSWIndex::select_neighbors(std::span<const float> query,
                            const std::vector<uint32_t> &candidates,
                            size_t M) const {
  // Simple strategy: select M nearest neighbors
  std::vector<std::pair<float, uint32_t>> distances;
  distances.reserve(candidates.size());

  for (uint32_t candidate_id : candidates) {
    float dist = compute_distance(query, candidate_id);
    distances.emplace_back(dist, candidate_id);
  }

  // Partial sort to get M nearest
  size_t select_count = std::min(M, distances.size());
  std::partial_sort(distances.begin(), distances.begin() + select_count,
                    distances.end());

  std::vector<uint32_t> result;
  result.reserve(select_count);
  for (size_t i = 0; i < select_count; ++i) {
    result.push_back(distances[i].second);
  }

  return result;
}

} // namespace vvault
