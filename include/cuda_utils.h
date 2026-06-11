#pragma once
#include <glm/glm.hpp>
#include <vector>
#include "scene.h"
#include "photon_map.h"
#include "spherical_harmonics.h"

struct CudaSceneData {
    void* d_bvh;
    void* d_tris;
    void* d_tri_indices;
    void* d_materials;
    int num_materials;
    int num_tris;
    int num_bvh_nodes;
};

struct CudaPhotonData {
    void* d_nodes;
    int num_nodes;
};

bool initCuda();
void cleanupCuda();

bool uploadSceneToCuda(
    const std::vector<BVHNode>& bvh,
    const std::vector<Triangle>& tris,
    const std::vector<int>& tri_indices,
    const std::vector<Material>& materials,
    CudaSceneData& data
);

void freeCudaScene(CudaSceneData& data);

bool runPhotonMappingCuda(
    const CudaSceneData& scene_data,
    const std::vector<int>& emissive_tris,
    int num_photons,
    int max_bounces,
    std::vector<Photon>& output_photons
);

bool runSHProjectionCuda(
    const CudaSceneData& scene_data,
    const PhotonMap& photon_map,
    int res_x, int res_y, int res_z,
    const glm::vec3& grid_min, const glm::vec3& grid_max,
    int samples_per_voxel,
    SHVolumeGrid& output_grid
);

bool buildPhotonMapCuda(
    const std::vector<Photon>& photons,
    CudaPhotonData& photon_data
);

void freeCudaPhotonMap(CudaPhotonData& data);
