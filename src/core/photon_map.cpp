#include "photon_map.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <queue>

void PhotonMap::build(const std::vector<Photon>& photons) {
    photons_ = photons;
    size_t n = photons_.size();
    
    if (n == 0) return;

    indices_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        indices_[i] = static_cast<int>(i);
    }

    nodes_.reserve(n * 2);
    buildKDTree(0, static_cast<int>(n), 0);
}

int PhotonMap::buildKDTree(int start, int end, int depth) {
    if (start >= end) return -1;

    int axis = depth % 3;
    int mid = start + (end - start) / 2;

    std::nth_element(
        indices_.begin() + start,
        indices_.begin() + mid,
        indices_.begin() + end,
        [&](int a, int b) {
            return photons_[a].position[axis] < photons_[b].position[axis];
        }
    );

    PhotonKDNode node;
    node.photon = photons_[indices_[mid]];
    node.axis = axis;
    node.left = -1;
    node.right = -1;

    nodes_.push_back(node);
    int node_idx = static_cast<int>(nodes_.size() - 1);

    if (mid > start) {
        int left_idx = buildKDTree(start, mid, depth + 1);
        nodes_[node_idx].left = left_idx;
    }

    if (mid + 1 < end) {
        int right_idx = buildKDTree(mid + 1, end, depth + 1);
        nodes_[node_idx].right = right_idx;
    }

    return node_idx;
}

void PhotonMap::nearestNeighbors(
    const glm::vec3& pos,
    int k,
    std::vector<Photon>& result,
    float max_dist
) const {
    result.clear();
    if (nodes_.empty() || k <= 0) return;

    std::vector<std::pair<float, int>> heap;
    heap.reserve(k + 1);
    float max_dist_sq = max_dist * max_dist;

    nearestRecursive(0, pos, k, heap, max_dist_sq);

    std::sort(heap.begin(), heap.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    result.reserve(heap.size());
    for (const auto& entry : heap) {
        result.push_back(nodes_[entry.second].photon);
    }
}

void PhotonMap::nearestRecursive(
    int node_idx,
    const glm::vec3& pos,
    int k,
    std::vector<std::pair<float, int>>& heap,
    float& max_dist_sq
) const {
    if (node_idx < 0 || node_idx >= static_cast<int>(nodes_.size())) return;

    const PhotonKDNode& node = nodes_[node_idx];
    glm::vec3 diff = pos - node.photon.position;
    float dist_sq = glm::dot(diff, diff);

    if (dist_sq < max_dist_sq) {
        if (static_cast<int>(heap.size()) < k) {
            heap.push_back({dist_sq, node_idx});
            std::push_heap(heap.begin(), heap.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        } else {
            if (dist_sq < heap.front().first) {
                std::pop_heap(heap.begin(), heap.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
                heap.back() = {dist_sq, node_idx};
                std::push_heap(heap.begin(), heap.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
            }
        }
        max_dist_sq = heap.front().first;
    }

    int axis = node.axis;
    float plane_dist = pos[axis] - node.photon.position[axis];
    float plane_dist_sq = plane_dist * plane_dist;

    int first, second;
    if (plane_dist < 0) {
        first = node.left;
        second = node.right;
    } else {
        first = node.right;
        second = node.left;
    }

    nearestRecursive(first, pos, k, heap, max_dist_sq);

    if (plane_dist_sq < max_dist_sq) {
        nearestRecursive(second, pos, k, heap, max_dist_sq);
    }
}
