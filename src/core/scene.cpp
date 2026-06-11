#include "scene.h"
#include <algorithm>
#include <iostream>

void Scene::buildBVH() {
    if (triangles_.empty()) return;

    tri_indices_.resize(triangles_.size());
    for (size_t i = 0; i < triangles_.size(); ++i) {
        tri_indices_[i] = static_cast<int>(i);
    }

    bvh_nodes_.clear();
    bvh_nodes_.reserve(triangles_.size() * 2);

    buildBVHRecursive(0, static_cast<int>(triangles_.size()), tri_indices_);
}

int Scene::buildBVHRecursive(int start, int count, std::vector<int>& indices) {
    if (count <= 0) return -1;

    BVHNode node;
    node.tri_start = start;
    node.tri_count = count;
    node.left = -1;
    node.right = -1;

    computeBounds(node.bbox, start, count, indices);

    if (count <= 4) {
        bvh_nodes_.push_back(node);
        return static_cast<int>(bvh_nodes_.size() - 1);
    }

    int axis = 0;
    glm::vec3 extent = node.bbox.max - node.bbox.min;
    if (extent.y > extent.x) axis = 1;
    if (extent.z > extent[axis]) axis = 2;

    float mid_val = 0.0f;
    for (int i = start; i < start + count; ++i) {
        const auto& tri = triangles_[indices[i]];
        glm::vec3 centroid = (tri.v0 + tri.v1 + tri.v2) / 3.0f;
        mid_val += centroid[axis];
    }
    mid_val /= static_cast<float>(count);

    int mid = start;
    for (int i = start; i < start + count; ++i) {
        const auto& tri = triangles_[indices[i]];
        glm::vec3 centroid = (tri.v0 + tri.v1 + tri.v2) / 3.0f;
        if (centroid[axis] < mid_val) {
            std::swap(indices[i], indices[mid]);
            mid++;
        }
    }

    int left_count = mid - start;
    int right_count = count - left_count;

    if (left_count == 0 || right_count == 0) {
        bvh_nodes_.push_back(node);
        return static_cast<int>(bvh_nodes_.size() - 1);
    }

    int left_idx = buildBVHRecursive(start, left_count, indices);
    int right_idx = buildBVHRecursive(mid, right_count, indices);

    node.left = left_idx;
    node.right = right_idx;
    node.tri_count = 0;

    bvh_nodes_.push_back(node);
    return static_cast<int>(bvh_nodes_.size() - 1);
}

void Scene::computeBounds(BoundingBox& bbox, int start, int count, const std::vector<int>& indices) {
    if (count <= 0 || start < 0 || start + count > static_cast<int>(indices.size())) {
        bbox.min = glm::vec3(0);
        bbox.max = glm::vec3(0);
        return;
    }

    const auto& first_tri = triangles_[indices[start]];
    bbox.min = glm::min(first_tri.v0, glm::min(first_tri.v1, first_tri.v2));
    bbox.max = glm::max(first_tri.v0, glm::max(first_tri.v1, first_tri.v2));

    for (int i = start + 1; i < start + count; ++i) {
        const auto& tri = triangles_[indices[i]];
        bbox.min = glm::min(bbox.min, tri.v0);
        bbox.min = glm::min(bbox.min, tri.v1);
        bbox.min = glm::min(bbox.min, tri.v2);
        bbox.max = glm::max(bbox.max, tri.v0);
        bbox.max = glm::max(bbox.max, tri.v1);
        bbox.max = glm::max(bbox.max, tri.v2);
    }
}
