#pragma once
#include <vector>
#include <string>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <glm/glm.hpp>
#include "scene.h"
#include "photon_map.h"
#include "spherical_harmonics.h"

enum class LoadBalanceStrategy {
    ROUND_ROBIN,
    MEMORY_BASED,
    PERFORMANCE_BASED
};

struct GPUInfo {
    int device_id;
    std::string name;
    size_t memory_total;
    size_t memory_free;
    std::string compute_capability;
};

struct WorkItem {
    int view_index;
    glm::vec3 camera_pos;
    glm::vec3 camera_dir;
    glm::vec3 camera_up;
    float fov;
    int viewport_width;
    int viewport_height;
};

enum class RenderTaskStatus {
    PENDING,
    RUNNING,
    COMPLETED,
    FAILED
};

struct RenderTask {
    int gpu_id;
    std::vector<WorkItem> work_items;
    std::vector<std::vector<glm::vec3>> result_buffers;
    RenderTaskStatus status;
    float elapsed_ms;
};

struct PerGPUData {
    int device_id;
    void* d_bvh;
    void* d_tris;
    void* d_tri_indices;
    void* d_materials;
    void* d_photon_nodes;
    int num_materials;
    int num_tris;
    int num_bvh_nodes;
    int num_photon_nodes;
};

class MultiGPUManager {
public:
    MultiGPUManager();
    ~MultiGPUManager();

    int detectGPUs();
    const std::vector<GPUInfo>& getGPUInfo() const { return gpu_infos_; }
    int getGPUCount() const { return static_cast<int>(gpu_infos_.size()); }

    std::vector<RenderTask> distributeWork(const std::vector<WorkItem>& work_items);

    bool executeParallel(std::vector<RenderTask>& tasks, int max_bounces, int spp);

    bool mergeResults(
        const std::vector<RenderTask>& tasks,
        std::vector<std::vector<glm::vec3>>& merged_frames
    );

    void setLoadBalanceStrategy(LoadBalanceStrategy strategy) { strategy_ = strategy; }
    LoadBalanceStrategy getLoadBalanceStrategy() const { return strategy_; }

    bool uploadSceneToAllGPUs(
        const std::vector<BVHNode>& bvh,
        const std::vector<Triangle>& tris,
        const std::vector<int>& tri_indices,
        const std::vector<Material>& materials
    );

    void freeAllGPUSceneData();

    bool uploadPhotonMapToAllGPUs(const PhotonMap& photon_map);
    void freeAllGPUPhotonData();

    const std::vector<PerGPUData>& getPerGPUData() const { return per_gpu_data_; }

    bool executeSHProjectionParallel(
        int res_x, int res_y, int res_z,
        const glm::vec3& grid_min, const glm::vec3& grid_max,
        int samples_per_voxel,
        SHVolumeGrid& output_grid
    );

private:
    void distributeRoundRobin(const std::vector<WorkItem>& work_items, std::vector<RenderTask>& tasks);
    void distributeMemoryBased(const std::vector<WorkItem>& work_items, std::vector<RenderTask>& tasks);
    void distributePerformanceBased(const std::vector<WorkItem>& work_items, std::vector<RenderTask>& tasks);

    void renderTaskOnGPU(
        RenderTask& task,
        int max_bounces, int spp,
        std::atomic<int>& failed_count
    );

    void shProjectionOnGPU(
        int gpu_id,
        int z_start, int z_end,
        int res_x, int res_y, int res_z,
        const glm::vec3& grid_min, const glm::vec3& grid_max,
        int samples_per_voxel,
        float* host_output,
        std::atomic<int>& failed_count
    );

    std::vector<GPUInfo> gpu_infos_;
    std::vector<PerGPUData> per_gpu_data_;
    LoadBalanceStrategy strategy_ = LoadBalanceStrategy::ROUND_ROBIN;
    bool scene_uploaded_ = false;
};
