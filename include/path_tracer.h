#pragma once
#include "scene.h"
#include "photon_map.h"
#include "spherical_harmonics.h"
#include <memory>
#include <random>
#include <glm/glm.hpp>

struct PathVertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec3 throughput;
    int material_id;
};

class PathTracer {
public:
    PathTracer() = default;
    ~PathTracer() = default;

    void setScene(std::shared_ptr<Scene> scene) { scene_ = scene; }
    void setPhotonMap(std::shared_ptr<PhotonMap> map) { photon_map_ = map; }
    void setMaxBounces(int n) { max_bounces_ = n; }
    void setSamplesPerPixel(int n) { spp_ = n; }
    int getSamplesPerPixel() const { return spp_; }

    glm::vec3 traceRay(const glm::vec3& origin, const glm::vec3& dir, int depth = 0);

    bool intersectScene(const glm::vec3& origin, const glm::vec3& dir,
                        float& t, glm::vec3& hit_pos, glm::vec3& hit_normal,
                        int& mat_id) const;

private:
    bool intersectTriangle(
        const glm::vec3& origin, const glm::vec3& dir,
        const Triangle& tri, float& t, glm::vec3& bary
    ) const;

    bool intersectBVH(
        const glm::vec3& origin, const glm::vec3& dir,
        float& t, glm::vec3& hit_pos, glm::vec3& hit_normal,
        int& mat_id
    ) const;

    bool intersectAABB(
        const glm::vec3& origin, const glm::vec3& dir_inv,
        const BoundingBox& bbox, float t_max
    ) const;

    glm::vec3 sampleBSDF(
        const glm::vec3& wi, const glm::vec3& normal,
        const Material& mat, glm::vec3& wo, float& pdf
    );

    float pdfBSDF(
        const glm::vec3& wi, const glm::vec3& wo,
        const glm::vec3& normal, const Material& mat
    );

    std::shared_ptr<Scene> scene_;
    std::shared_ptr<PhotonMap> photon_map_;
    int max_bounces_ = 6;
    int spp_ = 64;
    std::mt19937 rng_;
};
