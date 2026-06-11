#include "parallel_renderer.h"
#include <iostream>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>

ParallelRenderer::ParallelRenderer(int width, int height)
    : width_(width), height_(height)
    , max_bounces_(6), spp_(64)
    , scene_uploaded_(false), photon_map_uploaded_(false) {
}

ParallelRenderer::~ParallelRenderer() {
    gpu_manager_.freeAllGPUSceneData();
    gpu_manager_.freeAllGPUPhotonData();
}

bool ParallelRenderer::init() {
    int gpu_count = gpu_manager_.detectGPUs();
    if (gpu_count == 0) {
        std::cerr << "ParallelRenderer: No GPUs available" << std::endl;
        return false;
    }

    std::cout << "ParallelRenderer: Initialized with " << gpu_count << " GPU(s)" << std::endl;
    return true;
}

void ParallelRenderer::setScene(std::shared_ptr<Scene> scene) {
    scene_ = scene;
    scene_uploaded_ = false;
}

void ParallelRenderer::setPhotonMap(std::shared_ptr<PhotonMap> photon_map) {
    photon_map_ = photon_map;
    photon_map_uploaded_ = false;
}

void ParallelRenderer::setLoadBalanceStrategy(LoadBalanceStrategy strategy) {
    gpu_manager_.setLoadBalanceStrategy(strategy);
}

bool ParallelRenderer::ensureSceneUploaded() {
    if (scene_uploaded_) return true;
    if (!scene_) return false;

    bool ok = gpu_manager_.uploadSceneToAllGPUs(
        scene_->getBVH(),
        scene_->getTriangles(),
        scene_->getTriangleIndices(),
        scene_->getMaterials()
    );

    if (ok) {
        scene_uploaded_ = true;
    } else {
        std::cerr << "ParallelRenderer: Failed to upload scene to GPUs" << std::endl;
    }
    return ok;
}

bool ParallelRenderer::ensurePhotonMapUploaded() {
    if (photon_map_uploaded_) return true;
    if (!photon_map_) return false;

    bool ok = gpu_manager_.uploadPhotonMapToAllGPUs(*photon_map_);
    if (ok) {
        photon_map_uploaded_ = true;
    } else {
        std::cerr << "ParallelRenderer: Failed to upload photon map to GPUs" << std::endl;
    }
    return ok;
}

bool ParallelRenderer::renderViewpoints(
    const std::vector<WorkItem>& viewpoints,
    std::vector<std::vector<glm::vec3>>& output_frames
) {
    if (!ensureSceneUploaded()) return false;

    auto total_start = std::chrono::high_resolution_clock::now();

    std::vector<RenderTask> tasks = gpu_manager_.distributeWork(viewpoints);

    bool ok = gpu_manager_.executeParallel(tasks, max_bounces_, spp_);
    if (!ok) {
        std::cerr << "ParallelRenderer: Parallel execution failed" << std::endl;
        return false;
    }

    ok = gpu_manager_.mergeResults(tasks, output_frames);
    if (!ok) {
        std::cerr << "ParallelRenderer: Failed to merge results" << std::endl;
        return false;
    }

    auto total_end = std::chrono::high_resolution_clock::now();
    float total_ms = std::chrono::duration<float, std::milli>(total_end - total_start).count();

    last_stats_.num_gpus_used = gpu_manager_.getGPUCount();
    last_stats_.total_render_time_ms = total_ms;
    last_stats_.gpu_utils.clear();

    for (const auto& task : tasks) {
        GPUUtilization util;
        util.gpu_id = task.gpu_id;
        util.render_time_ms = task.elapsed_ms;
        util.frames_rendered = static_cast<int>(task.work_items.size());

        if (total_ms > 0.0f) {
            util.utilization_percent = (task.elapsed_ms / total_ms) * 100.0f;
        } else {
            util.utilization_percent = 0.0f;
        }

        size_t free_mem = 0, total_mem = 0;
        cudaSetDevice(task.gpu_id);
        cudaMemGetInfo(&free_mem, &total_mem);
        util.memory_used = total_mem - free_mem;
        util.memory_total = total_mem;

        last_stats_.gpu_utils.push_back(util);
    }

    std::cout << "ParallelRenderer: Rendered " << viewpoints.size()
              << " viewpoint(s) on " << last_stats_.num_gpus_used
              << " GPU(s) in " << total_ms << " ms" << std::endl;

    return true;
}

bool ParallelRenderer::renderSHProjectionParallel(
    int res_x, int res_y, int res_z,
    const glm::vec3& grid_min, const glm::vec3& grid_max,
    int samples_per_voxel,
    SHVolumeGrid& output_grid
) {
    if (!ensureSceneUploaded()) return false;
    if (!ensurePhotonMapUploaded()) return false;

    auto total_start = std::chrono::high_resolution_clock::now();

    bool ok = gpu_manager_.executeSHProjectionParallel(
        res_x, res_y, res_z,
        grid_min, grid_max,
        samples_per_voxel,
        output_grid
    );

    if (!ok) {
        std::cerr << "ParallelRenderer: SH projection failed" << std::endl;
        return false;
    }

    auto total_end = std::chrono::high_resolution_clock::now();
    float total_ms = std::chrono::duration<float, std::milli>(total_end - total_start).count();

    last_stats_.total_render_time_ms = total_ms;
    last_stats_.num_gpus_used = gpu_manager_.getGPUCount();

    std::cout << "ParallelRenderer: SH projection (" << res_x << "x" << res_y << "x" << res_z
              << ") on " << last_stats_.num_gpus_used
              << " GPU(s) in " << total_ms << " ms" << std::endl;

    return true;
}

bool ParallelRenderer::renderAnimationFrames(
    const glm::vec3& camera_pos,
    const glm::vec3& camera_dir,
    const glm::vec3& camera_up,
    float fov,
    int num_frames,
    const std::vector<glm::mat4>& camera_transforms,
    std::vector<std::vector<glm::vec3>>& output_frames
) {
    if (!ensureSceneUploaded()) return false;

    std::vector<WorkItem> work_items;
    work_items.reserve(num_frames);

    for (int f = 0; f < num_frames; ++f) {
        glm::vec4 pos4 = camera_transforms[f] * glm::vec4(camera_pos, 1.0f);
        glm::vec4 dir4 = camera_transforms[f] * glm::vec4(camera_dir, 0.0f);
        glm::vec4 up4 = camera_transforms[f] * glm::vec4(camera_up, 0.0f);

        WorkItem wi;
        wi.view_index = f;
        wi.camera_pos = glm::vec3(pos4);
        wi.camera_dir = glm::normalize(glm::vec3(dir4));
        wi.camera_up = glm::normalize(glm::vec3(up4));
        wi.fov = fov;
        wi.viewport_width = width_;
        wi.viewport_height = height_;
        work_items.push_back(wi);
    }

    return renderViewpoints(work_items, output_frames);
}
