#pragma once
#include <vector>
#include <memory>
#include <string>
#include <chrono>
#include <glm/glm.hpp>
#include "scene.h"
#include "photon_map.h"
#include "spherical_harmonics.h"
#include "multi_gpu.h"

struct GPUUtilization {
    int gpu_id;
    float utilization_percent;
    float render_time_ms;
    int frames_rendered;
    size_t memory_used;
    size_t memory_total;
};

struct RenderStats {
    int num_gpus_used;
    float total_render_time_ms;
    std::vector<GPUUtilization> gpu_utils;
};

class ParallelRenderer {
public:
    ParallelRenderer(int width, int height);
    ~ParallelRenderer();

    bool init();

    void setScene(std::shared_ptr<Scene> scene);
    void setPhotonMap(std::shared_ptr<PhotonMap> photon_map);
    void setMaxBounces(int n) { max_bounces_ = n; }
    void setSamplesPerPixel(int n) { spp_ = n; }
    void setLoadBalanceStrategy(LoadBalanceStrategy strategy);

    bool renderViewpoints(const std::vector<WorkItem>& viewpoints,
                          std::vector<std::vector<glm::vec3>>& output_frames);

    bool renderSHProjectionParallel(
        int res_x, int res_y, int res_z,
        const glm::vec3& grid_min, const glm::vec3& grid_max,
        int samples_per_voxel,
        SHVolumeGrid& output_grid
    );

    bool renderAnimationFrames(
        const glm::vec3& camera_pos,
        const glm::vec3& camera_dir,
        const glm::vec3& camera_up,
        float fov,
        int num_frames,
        const std::vector<glm::mat4>& camera_transforms,
        std::vector<std::vector<glm::vec3>>& output_frames
    );

    RenderStats getLastRenderStats() const { return last_stats_; }
    int getGPUCount() const { return gpu_manager_.getGPUCount(); }
    const std::vector<GPUInfo>& getGPUInfo() const { return gpu_manager_.getGPUInfo(); }

private:
    bool ensureSceneUploaded();
    bool ensurePhotonMapUploaded();

    int width_;
    int height_;
    int max_bounces_;
    int spp_;

    std::shared_ptr<Scene> scene_;
    std::shared_ptr<PhotonMap> photon_map_;

    MultiGPUManager gpu_manager_;
    RenderStats last_stats_;

    bool scene_uploaded_;
    bool photon_map_uploaded_;
};
