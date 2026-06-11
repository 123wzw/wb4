#pragma once
#include <vector>
#include <glm/glm.hpp>

struct Triangle {
    glm::vec3 v0, v1, v2;
    glm::vec3 n0, n1, n2;
    glm::vec2 uv0, uv1, uv2;
    int material_id;
};

struct Material {
    glm::vec3 albedo;
    glm::vec3 emissive;
    float roughness;
    float metallic;
    float ior;
    int type;
};

struct BoundingBox {
    glm::vec3 min;
    glm::vec3 max;
};

struct BVHNode {
    BoundingBox bbox;
    int left;
    int right;
    int tri_start;
    int tri_count;
};

class Scene {
public:
    Scene() = default;
    ~Scene() = default;

    bool loadFromGLTF(const std::string& path);
    
    const std::vector<Triangle>& getTriangles() const { return triangles_; }
    const std::vector<Material>& getMaterials() const { return materials_; }
    const std::vector<BVHNode>& getBVH() const { return bvh_nodes_; }
    const BoundingBox& getBounds() const { return bounds_; }
    
    size_t getTriangleCount() const { return triangles_.size(); }
    size_t getMaterialCount() const { return materials_.size(); }
    
    const std::vector<int>& getTriangleIndices() const { return tri_indices_; }

private:
    void buildBVH();
    int buildBVHRecursive(int start, int count, std::vector<int>& indices);
    void computeBounds(BoundingBox& bbox, int start, int count, const std::vector<int>& indices);

    std::vector<Triangle> triangles_;
    std::vector<Material> materials_;
    std::vector<BVHNode> bvh_nodes_;
    std::vector<int> tri_indices_;
    BoundingBox bounds_;
};
