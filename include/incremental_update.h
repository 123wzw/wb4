#pragma once
#include "light_manager.h"
#include "spherical_harmonics.h"
#include "photon_map.h"
#include "path_tracer.h"
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <glm/glm.hpp>

struct VoxelIndex {
    int x, y, z;

    bool operator==(const VoxelIndex& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelIndexHash {
    size_t operator()(const VoxelIndex& v) const {
        size_t h1 = std::hash<int>()(v.x);
        size_t h2 = std::hash<int>()(v.y);
        size_t h3 = std::hash<int>()(v.z);
        return h1 ^ (h2 << 1) ^ (h3 << 2);
    }
};

class IncrementalUpdater {
public:
    IncrementalUpdater() = default;
    ~IncrementalUpdater() = default;

    void setScene(std::shared_ptr<Scene> scene) { scene_ = scene; }
    void setPathTracer(std::shared_ptr<PathTracer> tracer) { path_tracer_ = tracer; }
    void setSHVolumeGrid(std::shared_ptr<SHVolumeGrid> grid) { sh_grid_ = grid; }
    void setSamplesScale(float scale) { samples_scale_ = scale; }
    void setEMAlpha(float alpha) { ema_alpha_ = alpha; }

    std::unordered_set<VoxelIndex, VoxelIndexHash> computeAffectedVoxels(
        const LightChange& change,
        const LightManager& light_manager
    ) const;

    void retraceAffectedVoxels(
        const std::unordered_set<VoxelIndex, VoxelIndexHash>& voxels,
        std::vector<std::vector<glm::vec3>>& updated_coeffs
    ) const;

    void mergeUpdates(
        const std::unordered_set<VoxelIndex, VoxelIndexHash>& voxels,
        const std::vector<std::vector<glm::vec3>>& updated_coeffs
    );

    void removeLightPhotons(int light_id);
    void addLightPhotons(int light_id, const glm::vec3& position, const glm::vec3& color, float intensity);

    void incrementalRebuild(const std::vector<LightChange>& changes, const LightManager& light_manager);

    const std::unordered_map<int, std::vector<Photon>>& getLightPhotonMap() const {
        return light_photon_map_;
    }

private:
    glm::vec3 voxelCenter(int x, int y, int z) const;
    bool voxelInAABB(const VoxelIndex& v, const LightAABB& aabb) const;

    std::shared_ptr<Scene> scene_;
    std::shared_ptr<PathTracer> path_tracer_;
    std::shared_ptr<SHVolumeGrid> sh_grid_;
    std::shared_ptr<PhotonMap> photon_map_;

    std::unordered_map<int, std::vector<Photon>> light_photon_map_;

    float samples_scale_ = 0.25f;
    float ema_alpha_ = 0.3f;
};
