#include "multi_gpu.h"
#include <cuda_runtime.h>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <numeric>

struct CudaBVHNode {
    float3 bbox_min;
    float3 bbox_max;
    int left;
    int right;
    int tri_start;
    int tri_count;
};

struct CudaTriangle {
    float3 v0, v1, v2;
    float3 n0, n1, n2;
    int material_id;
    int pad0;
};

struct CudaMaterial {
    float3 albedo;
    float pad1;
    float3 emissive;
    float pad2;
    float roughness;
    float metallic;
    float ior;
    int type;
};

struct CudaPhoton {
    float3 position;
    float type;
    float3 power;
    float pad1;
    float3 direction;
    float pad2;
};

struct KDTreeNode {
    float3 position;
    int axis;
    float3 power;
    int left;
    float3 direction;
    int right;
};

extern "C" bool multiGPURenderView(
    int device_id,
    void* d_bvh, void* d_tris, void* d_tri_indices,
    void* d_materials, int num_materials,
    int width, int height,
    const float* camera_pos, const float* camera_dir, const float* camera_up,
    float fov, int max_bounces, int spp,
    unsigned long long seed,
    float* host_output
);

extern "C" bool multiGPUUploadScene(
    int device_id,
    const float* bvh_data, int num_bvh_nodes, size_t bvh_size,
    const float* tri_data, int num_tris, size_t tri_size,
    const int* tri_indices_data, int num_indices,
    const float* mat_data, int num_materials, size_t mat_size,
    void** d_bvh, void** d_tris, void** d_tri_indices, void** d_materials
);

extern "C" bool multiGPUUploadPhotonMap(
    int device_id,
    const float* node_data, int num_nodes, size_t node_size,
    void** d_photon_nodes
);

extern "C" bool multiGPUProjectSHSlice(
    int device_id,
    void* d_bvh, void* d_tris, void* d_tri_indices,
    void* d_materials, void* d_photon_nodes, int num_photon_nodes,
    const float* grid_min, const float* grid_max,
    int res_x, int res_y, int res_z,
    int z_start, int z_end,
    int samples_per_voxel,
    float* host_output_coeffs
);

extern "C" void multiGPUFreeDeviceMemory(int device_id, void* ptr);

MultiGPUManager::MultiGPUManager() = default;

MultiGPUManager::~MultiGPUManager() {
    freeAllGPUSceneData();
}

int MultiGPUManager::detectGPUs() {
    gpu_infos_.clear();

    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        std::cerr << "No CUDA GPUs detected" << std::endl;
        return 0;
    }

    for (int i = 0; i < device_count; ++i) {
        cudaDeviceProp prop;
        err = cudaGetDeviceProperties(&prop, i);
        if (err != cudaSuccess) continue;

        GPUInfo info;
        info.device_id = i;
        info.name = prop.name;
        info.memory_total = prop.totalGlobalMem;
        info.compute_capability = std::to_string(prop.major) + "." + std::to_string(prop.minor);

        size_t free_mem = 0, total_mem = 0;
        cudaSetDevice(i);
        cudaMemGetInfo(&free_mem, &total_mem);
        info.memory_free = free_mem;

        gpu_infos_.push_back(info);
    }

    per_gpu_data_.resize(device_count);
    for (int i = 0; i < device_count; ++i) {
        per_gpu_data_[i].device_id = i;
        per_gpu_data_[i].d_bvh = nullptr;
        per_gpu_data_[i].d_tris = nullptr;
        per_gpu_data_[i].d_tri_indices = nullptr;
        per_gpu_data_[i].d_materials = nullptr;
        per_gpu_data_[i].d_photon_nodes = nullptr;
        per_gpu_data_[i].num_materials = 0;
        per_gpu_data_[i].num_tris = 0;
        per_gpu_data_[i].num_bvh_nodes = 0;
        per_gpu_data_[i].num_photon_nodes = 0;
    }

    std::cout << "Detected " << device_count << " GPU(s):" << std::endl;
    for (const auto& info : gpu_infos_) {
        std::cout << "  GPU " << info.device_id << ": " << info.name
                  << " (" << info.memory_free / (1024 * 1024) << " MB free / "
                  << info.memory_total / (1024 * 1024) << " MB total), SM "
                  << info.compute_capability << std::endl;
    }

    return device_count;
}

std::vector<RenderTask> MultiGPUManager::distributeWork(const std::vector<WorkItem>& work_items) {
    std::vector<RenderTask> tasks;

    if (gpu_infos_.empty() || work_items.empty()) return tasks;

    int num_gpus = static_cast<int>(gpu_infos_.size());
    tasks.resize(num_gpus);

    for (int i = 0; i < num_gpus; ++i) {
        tasks[i].gpu_id = gpu_infos_[i].device_id;
        tasks[i].status = RenderTaskStatus::PENDING;
        tasks[i].elapsed_ms = 0.0f;
    }

    switch (strategy_) {
        case LoadBalanceStrategy::ROUND_ROBIN:
            distributeRoundRobin(work_items, tasks);
            break;
        case LoadBalanceStrategy::MEMORY_BASED:
            distributeMemoryBased(work_items, tasks);
            break;
        case LoadBalanceStrategy::PERFORMANCE_BASED:
            distributePerformanceBased(work_items, tasks);
            break;
    }

    return tasks;
}

void MultiGPUManager::distributeRoundRobin(const std::vector<WorkItem>& work_items, std::vector<RenderTask>& tasks) {
    int num_gpus = static_cast<int>(tasks.size());
    for (size_t i = 0; i < work_items.size(); ++i) {
        int gpu_idx = static_cast<int>(i) % num_gpus;
        tasks[gpu_idx].work_items.push_back(work_items[i]);
    }
}

void MultiGPUManager::distributeMemoryBased(const std::vector<WorkItem>& work_items, std::vector<RenderTask>& tasks) {
    int num_gpus = static_cast<int>(tasks.size());

    size_t total_free = 0;
    for (int i = 0; i < num_gpus; ++i) {
        size_t free_mem = 0, total_mem = 0;
        cudaSetDevice(gpu_infos_[i].device_id);
        cudaMemGetInfo(&free_mem, &total_mem);
        gpu_infos_[i].memory_free = free_mem;
        total_free += free_mem;
    }

    if (total_free == 0) {
        distributeRoundRobin(work_items, tasks);
        return;
    }

    std::vector<int> allocation_counts(num_gpus, 0);
    for (size_t i = 0; i < work_items.size(); ++i) {
        int best_gpu = 0;
        double best_score = -1.0;
        for (int g = 0; g < num_gpus; ++g) {
            double ratio = static_cast<double>(gpu_infos_[g].memory_free) / static_cast<double>(total_free);
            double score = ratio / (1.0 + allocation_counts[g]);
            if (score > best_score) {
                best_score = score;
                best_gpu = g;
            }
        }
        tasks[best_gpu].work_items.push_back(work_items[i]);
        allocation_counts[best_gpu]++;
    }
}

void MultiGPUManager::distributePerformanceBased(const std::vector<WorkItem>& work_items, std::vector<RenderTask>& tasks) {
    int num_gpus = static_cast<int>(tasks.size());

    std::vector<float> weights(num_gpus);
    float total_weight = 0.0f;

    for (int i = 0; i < num_gpus; ++i) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, gpu_infos_[i].device_id);
        float sm_count = static_cast<float>(prop.multiProcessorCount);
        float clock_rate = static_cast<float>(prop.clockRate) / 1e6f;
        float bandwidth = static_cast<float>(prop.memoryBusWidth);
        weights[i] = sm_count * clock_rate * bandwidth;
        total_weight += weights[i];
    }

    if (total_weight == 0.0f) {
        distributeRoundRobin(work_items, tasks);
        return;
    }

    std::vector<int> counts(num_gpus, 0);
    for (size_t i = 0; i < work_items.size(); ++i) {
        int best_gpu = 0;
        float best_score = -1.0f;
        for (int g = 0; g < num_gpus; ++g) {
            float normalized = weights[g] / total_weight;
            float score = normalized / (1.0f + static_cast<float>(counts[g]));
            if (score > best_score) {
                best_score = score;
                best_gpu = g;
            }
        }
        tasks[best_gpu].work_items.push_back(work_items[i]);
        counts[best_gpu]++;
    }
}

bool MultiGPUManager::uploadSceneToAllGPUs(
    const std::vector<BVHNode>& bvh,
    const std::vector<Triangle>& tris,
    const std::vector<int>& tri_indices,
    const std::vector<Material>& materials
) {
    if (gpu_infos_.empty()) return false;

    int num_bvh = static_cast<int>(bvh.size());
    int num_tris = static_cast<int>(tris.size());
    int num_mats = static_cast<int>(materials.size());

    std::vector<CudaBVHNode> cuda_bvh(num_bvh);
    for (int i = 0; i < num_bvh; ++i) {
        cuda_bvh[i].bbox_min = make_float3(bvh[i].bbox.min.x, bvh[i].bbox.min.y, bvh[i].bbox.min.z);
        cuda_bvh[i].bbox_max = make_float3(bvh[i].bbox.max.x, bvh[i].bbox.max.y, bvh[i].bbox.max.z);
        cuda_bvh[i].left = bvh[i].left;
        cuda_bvh[i].right = bvh[i].right;
        cuda_bvh[i].tri_start = bvh[i].tri_start;
        cuda_bvh[i].tri_count = bvh[i].tri_count;
    }

    std::vector<CudaTriangle> cuda_tris(num_tris);
    for (int i = 0; i < num_tris; ++i) {
        cuda_tris[i].v0 = make_float3(tris[i].v0.x, tris[i].v0.y, tris[i].v0.z);
        cuda_tris[i].v1 = make_float3(tris[i].v1.x, tris[i].v1.y, tris[i].v1.z);
        cuda_tris[i].v2 = make_float3(tris[i].v2.x, tris[i].v2.y, tris[i].v2.z);
        cuda_tris[i].n0 = make_float3(tris[i].n0.x, tris[i].n0.y, tris[i].n0.z);
        cuda_tris[i].n1 = make_float3(tris[i].n1.x, tris[i].n1.y, tris[i].n1.z);
        cuda_tris[i].n2 = make_float3(tris[i].n2.x, tris[i].n2.y, tris[i].n2.z);
        cuda_tris[i].material_id = tris[i].material_id;
    }

    std::vector<CudaMaterial> cuda_mats(num_mats);
    for (int i = 0; i < num_mats; ++i) {
        cuda_mats[i].albedo = make_float3(materials[i].albedo.x, materials[i].albedo.y, materials[i].albedo.z);
        cuda_mats[i].emissive = make_float3(materials[i].emissive.x, materials[i].emissive.y, materials[i].emissive.z);
        cuda_mats[i].roughness = materials[i].roughness;
        cuda_mats[i].metallic = materials[i].metallic;
        cuda_mats[i].ior = materials[i].ior;
        cuda_mats[i].type = materials[i].type;
    }

    bool all_success = true;
    for (size_t g = 0; g < gpu_infos_.size(); ++g) {
        int dev = gpu_infos_[g].device_id;

        void* d_bvh = nullptr;
        void* d_tris = nullptr;
        void* d_tri_indices = nullptr;
        void* d_materials = nullptr;

        bool ok = multiGPUUploadScene(
            dev,
            reinterpret_cast<const float*>(cuda_bvh.data()), num_bvh, num_bvh * sizeof(CudaBVHNode),
            reinterpret_cast<const float*>(cuda_tris.data()), num_tris, num_tris * sizeof(CudaTriangle),
            tri_indices.data(), static_cast<int>(tri_indices.size()),
            reinterpret_cast<const float*>(cuda_mats.data()), num_mats, num_mats * sizeof(CudaMaterial),
            &d_bvh, &d_tris, &d_tri_indices, &d_materials
        );

        if (!ok) {
            std::cerr << "Failed to upload scene to GPU " << dev << std::endl;
            all_success = false;
            continue;
        }

        per_gpu_data_[g].device_id = dev;
        per_gpu_data_[g].d_bvh = d_bvh;
        per_gpu_data_[g].d_tris = d_tris;
        per_gpu_data_[g].d_tri_indices = d_tri_indices;
        per_gpu_data_[g].d_materials = d_materials;
        per_gpu_data_[g].num_materials = num_mats;
        per_gpu_data_[g].num_tris = num_tris;
        per_gpu_data_[g].num_bvh_nodes = num_bvh;
    }

    scene_uploaded_ = all_success;
    return all_success;
}

void MultiGPUManager::freeAllGPUSceneData() {
    for (size_t i = 0; i < per_gpu_data_.size(); ++i) {
        int dev = per_gpu_data_[i].device_id;
        if (per_gpu_data_[i].d_bvh) {
            multiGPUFreeDeviceMemory(dev, per_gpu_data_[i].d_bvh);
            per_gpu_data_[i].d_bvh = nullptr;
        }
        if (per_gpu_data_[i].d_tris) {
            multiGPUFreeDeviceMemory(dev, per_gpu_data_[i].d_tris);
            per_gpu_data_[i].d_tris = nullptr;
        }
        if (per_gpu_data_[i].d_tri_indices) {
            multiGPUFreeDeviceMemory(dev, per_gpu_data_[i].d_tri_indices);
            per_gpu_data_[i].d_tri_indices = nullptr;
        }
        if (per_gpu_data_[i].d_materials) {
            multiGPUFreeDeviceMemory(dev, per_gpu_data_[i].d_materials);
            per_gpu_data_[i].d_materials = nullptr;
        }
        if (per_gpu_data_[i].d_photon_nodes) {
            multiGPUFreeDeviceMemory(dev, per_gpu_data_[i].d_photon_nodes);
            per_gpu_data_[i].d_photon_nodes = nullptr;
        }
    }
    scene_uploaded_ = false;
}

bool MultiGPUManager::uploadPhotonMapToAllGPUs(const PhotonMap& photon_map) {
    if (gpu_infos_.empty()) return false;

    const auto& photons = photon_map.getPhotons();
    if (photons.empty()) return false;

    int num_photons = static_cast<int>(photons.size());
    std::vector<KDTreeNode> nodes(num_photons);

    for (int i = 0; i < num_photons; ++i) {
        nodes[i].position = make_float3(photons[i].position.x, photons[i].position.y, photons[i].position.z);
        nodes[i].axis = i % 3;
        nodes[i].power = make_float3(photons[i].power.x, photons[i].power.y, photons[i].power.z);
        nodes[i].left = (2 * i + 1 < num_photons) ? 2 * i + 1 : -1;
        nodes[i].direction = make_float3(photons[i].direction.x, photons[i].direction.y, photons[i].direction.z);
        nodes[i].right = (2 * i + 2 < num_photons) ? 2 * i + 2 : -1;
    }

    bool all_success = true;
    for (size_t g = 0; g < gpu_infos_.size(); ++g) {
        int dev = gpu_infos_[g].device_id;

        void* d_nodes = nullptr;
        bool ok = multiGPUUploadPhotonMap(
            dev,
            reinterpret_cast<const float*>(nodes.data()), num_photons,
            num_photons * sizeof(KDTreeNode),
            &d_nodes
        );

        if (!ok) {
            std::cerr << "Failed to upload photon map to GPU " << dev << std::endl;
            all_success = false;
            continue;
        }

        per_gpu_data_[g].d_photon_nodes = d_nodes;
        per_gpu_data_[g].num_photon_nodes = num_photons;
    }

    return all_success;
}

void MultiGPUManager::freeAllGPUPhotonData() {
    for (size_t i = 0; i < per_gpu_data_.size(); ++i) {
        if (per_gpu_data_[i].d_photon_nodes) {
            multiGPUFreeDeviceMemory(per_gpu_data_[i].device_id, per_gpu_data_[i].d_photon_nodes);
            per_gpu_data_[i].d_photon_nodes = nullptr;
            per_gpu_data_[i].num_photon_nodes = 0;
        }
    }
}

bool MultiGPUManager::executeParallel(std::vector<RenderTask>& tasks, int max_bounces, int spp) {
    if (!scene_uploaded_ || tasks.empty()) return false;

    std::atomic<int> failed_count{0};
    std::vector<std::thread> threads;

    for (auto& task : tasks) {
        if (task.work_items.empty()) {
            task.status = RenderTaskStatus::COMPLETED;
            continue;
        }

        task.result_buffers.resize(task.work_items.size());
        task.status = RenderTaskStatus::RUNNING;

        threads.emplace_back(&MultiGPUManager::renderTaskOnGPU, this, std::ref(task), max_bounces, spp, std::ref(failed_count));
    }

    for (auto& t : threads) {
        t.join();
    }

    return failed_count.load() == 0;
}

void MultiGPUManager::renderTaskOnGPU(
    RenderTask& task,
    int max_bounces, int spp,
    std::atomic<int>& failed_count
) {
    int gpu_id = task.gpu_id;
    auto start = std::chrono::high_resolution_clock::now();

    int gpu_idx = -1;
    for (size_t i = 0; i < gpu_infos_.size(); ++i) {
        if (gpu_infos_[i].device_id == gpu_id) {
            gpu_idx = static_cast<int>(i);
            break;
        }
    }
    if (gpu_idx < 0) {
        task.status = RenderTaskStatus::FAILED;
        failed_count++;
        return;
    }

    const PerGPUData& gpu_data = per_gpu_data_[gpu_idx];

    for (size_t v = 0; v < task.work_items.size(); ++v) {
        const auto& wi = task.work_items[v];
        int w = wi.viewport_width;
        int h = wi.viewport_height;

        std::vector<float> host_output(w * h * 3);

        float cam_pos[3] = {wi.camera_pos.x, wi.camera_pos.y, wi.camera_pos.z};
        float cam_dir[3] = {wi.camera_dir.x, wi.camera_dir.y, wi.camera_dir.z};
        float cam_up[3] = {wi.camera_up.x, wi.camera_up.y, wi.camera_up.z};

        bool ok = multiGPURenderView(
            gpu_id,
            gpu_data.d_bvh, gpu_data.d_tris, gpu_data.d_tri_indices,
            gpu_data.d_materials, gpu_data.num_materials,
            w, h,
            cam_pos, cam_dir, cam_up,
            wi.fov, max_bounces, spp,
            static_cast<unsigned long long>(wi.view_index) * 12345ULL,
            host_output.data()
        );

        if (!ok) {
            task.status = RenderTaskStatus::FAILED;
            failed_count++;
            return;
        }

        task.result_buffers[v].resize(w * h);
        for (int p = 0; p < w * h; ++p) {
            task.result_buffers[v][p] = glm::vec3(
                host_output[p * 3 + 0],
                host_output[p * 3 + 1],
                host_output[p * 3 + 2]
            );
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    task.elapsed_ms = std::chrono::duration<float, std::milli>(end - start).count();
    task.status = RenderTaskStatus::COMPLETED;
}

bool MultiGPUManager::mergeResults(
    const std::vector<RenderTask>& tasks,
    std::vector<std::vector<glm::vec3>>& merged_frames
) {
    merged_frames.clear();

    struct FrameEntry {
        int view_index;
        std::vector<glm::vec3> buffer;
    };
    std::vector<FrameEntry> entries;

    for (const auto& task : tasks) {
        if (task.status != RenderTaskStatus::COMPLETED) continue;

        for (size_t i = 0; i < task.work_items.size(); ++i) {
            if (i < task.result_buffers.size()) {
                entries.push_back({task.work_items[i].view_index, task.result_buffers[i]});
            }
        }
    }

    std::sort(entries.begin(), entries.end(),
        [](const FrameEntry& a, const FrameEntry& b) {
            return a.view_index < b.view_index;
        });

    merged_frames.resize(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        merged_frames[i] = std::move(entries[i].buffer);
    }

    return !merged_frames.empty();
}

bool MultiGPUManager::executeSHProjectionParallel(
    int res_x, int res_y, int res_z,
    const glm::vec3& grid_min, const glm::vec3& grid_max,
    int samples_per_voxel,
    SHVolumeGrid& output_grid
) {
    if (gpu_infos_.empty() || !scene_uploaded_) return false;

    int num_gpus = static_cast<int>(gpu_infos_.size());
    int z_per_gpu = res_z / num_gpus;
    int z_remainder = res_z % num_gpus;

    struct SliceRange {
        int z_start;
        int z_end;
    };
    std::vector<SliceRange> slices(num_gpus);

    int current_z = 0;
    for (int g = 0; g < num_gpus; ++g) {
        int count = z_per_gpu + (g < z_remainder ? 1 : 0);
        slices[g].z_start = current_z;
        slices[g].z_end = current_z + count;
        current_z += count;
    }

    int total_voxels = res_x * res_y * res_z;
    size_t output_size = total_voxels * 16 * 3 * sizeof(float);
    std::vector<float> merged_output(total_voxels * 16 * 3, 0.0f);

    std::atomic<int> failed_count{0};
    std::vector<std::thread> threads;
    std::vector<std::vector<float>> gpu_outputs(num_gpus);

    for (int g = 0; g < num_gpus; ++g) {
        if (slices[g].z_start >= slices[g].z_end) continue;

        gpu_outputs[g].resize(total_voxels * 16 * 3, 0.0f);

        threads.emplace_back(&MultiGPUManager::shProjectionOnGPU, this,
            gpu_infos_[g].device_id,
            slices[g].z_start, slices[g].z_end,
            res_x, res_y, res_z,
            grid_min, grid_max,
            samples_per_voxel,
            gpu_outputs[g].data(),
            std::ref(failed_count)
        );
    }

    for (auto& t : threads) {
        t.join();
    }

    if (failed_count.load() > 0) return false;

    for (int g = 0; g < num_gpus; ++g) {
        if (slices[g].z_start >= slices[g].z_end) continue;

        for (int z = slices[g].z_start; z < slices[g].z_end; ++z) {
            for (int y = 0; y < res_y; ++y) {
                for (int x = 0; x < res_x; ++x) {
                    int voxel_idx = z * res_x * res_y + y * res_x + x;
                    for (int c = 0; c < 16; ++c) {
                        int coeff_idx = (voxel_idx * 16 + c) * 3;
                        output_grid.getCoeffs(x, y, z)[c] = glm::vec3(
                            gpu_outputs[g][coeff_idx + 0],
                            gpu_outputs[g][coeff_idx + 1],
                            gpu_outputs[g][coeff_idx + 2]
                        );
                    }
                }
            }
        }
    }

    return true;
}

void MultiGPUManager::shProjectionOnGPU(
    int gpu_id,
    int z_start, int z_end,
    int res_x, int res_y, int res_z,
    const glm::vec3& grid_min, const glm::vec3& grid_max,
    int samples_per_voxel,
    float* host_output,
    std::atomic<int>& failed_count
) {
    int gpu_idx = -1;
    for (size_t i = 0; i < gpu_infos_.size(); ++i) {
        if (gpu_infos_[i].device_id == gpu_id) {
            gpu_idx = static_cast<int>(i);
            break;
        }
    }
    if (gpu_idx < 0) {
        failed_count++;
        return;
    }

    const PerGPUData& gpu_data = per_gpu_data_[gpu_idx];

    float gmin[3] = {grid_min.x, grid_min.y, grid_min.z};
    float gmax[3] = {grid_max.x, grid_max.y, grid_max.z};

    bool ok = multiGPUProjectSHSlice(
        gpu_id,
        gpu_data.d_bvh, gpu_data.d_tris, gpu_data.d_tri_indices,
        gpu_data.d_materials, gpu_data.d_photon_nodes, gpu_data.num_photon_nodes,
        gmin, gmax,
        res_x, res_y, res_z,
        z_start, z_end,
        samples_per_voxel,
        host_output
    );

    if (!ok) {
        std::cerr << "SH projection failed on GPU " << gpu_id << std::endl;
        failed_count++;
    }
}
