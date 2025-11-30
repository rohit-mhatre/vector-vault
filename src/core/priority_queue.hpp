#pragma once
#include <functional>
#include <queue>
#include <utility>
#include <vector>

namespace vvault {

/**
 * @brief Neighbor representation: (distance, node_id)
 */
using Neighbor = std::pair<float, uint32_t>;

/**
 * @brief Min-heap for nearest neighbor search
 *
 * Stores neighbors sorted by distance (smallest first).
 * Used as the "candidates" queue in HNSW search.
 */
class MinHeap {
public:
  void push(float distance, uint32_t node_id) { pq.emplace(distance, node_id); }

  Neighbor pop() {
    auto top = pq.top();
    pq.pop();
    return top;
  }

  const Neighbor &top() const { return pq.top(); }

  bool empty() const { return pq.empty(); }

  size_t size() const { return pq.size(); }

private:
  std::priority_queue<Neighbor, std::vector<Neighbor>, std::greater<Neighbor>>
      pq;
};

/**
 * @brief Max-heap for maintaining k nearest neighbors
 *
 * Stores neighbors sorted by distance (largest first).
 * Used to track the current best k neighbors during search.
 */
class MaxHeap {
public:
  void push(float distance, uint32_t node_id) { pq.emplace(distance, node_id); }

  void pop() { pq.pop(); }

  const Neighbor &top() const { return pq.top(); }

  bool empty() const { return pq.empty(); }

  size_t size() const { return pq.size(); }

  /**
   * @brief Extract all elements in sorted order (nearest first)
   */
  std::vector<Neighbor> to_sorted_vector() {
    std::vector<Neighbor> result;
    result.reserve(pq.size());

    while (!pq.empty()) {
      result.push_back(pq.top());
      pq.pop();
    }

    // Reverse to get nearest first
    std::reverse(result.begin(), result.end());
    return result;
  }

private:
  std::priority_queue<Neighbor> pq; // Max-heap by default
};

} // namespace vvault
