#include "cuda_utils.h"
#include <cuda_runtime.h>
#include <iostream>
#include <cstring>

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

bool initCuda() {
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        std::cerr << "CUDA init failed: " << cudaGetErrorString(err) << std::endl;
        return false;
    }
    return true;
}

void cleanupCuda() {
    cudaDeviceReset();
}

bool uploadSceneToCuda(
    const std::vector<BVHNode>& bvh,
    const std::vector<Triangle>& tris,
    const std::vector<int>& tri_indices,
    const std::vector<Material>& materials,
    CudaSceneData& data
) {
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
    
    cudaMalloc(&data.d_bvh, num_bvh * sizeof(CudaBVHNode));
    cudaMalloc(&data.d_tris, num_tris * sizeof(CudaTriangle));
    cudaMalloc(&data.d_tri_indices, tri_indices.size() * sizeof(int));
    cudaMalloc(&data.d_materials, num_mats * sizeof(CudaMaterial));
    
    cudaMemcpy(data.d_bvh, cuda_bvh.data(), num_bvh * sizeof(CudaBVHNode), cudaMemcpyHostToDevice);
    cudaMemcpy(data.d_tris, cuda_tris.data(), num_tris * sizeof(CudaTriangle), cudaMemcpyHostToDevice);
    cudaMemcpy(data.d_tri_indices, tri_indices.data(), tri_indices.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(data.d_materials, cuda_mats.data(), num_mats * sizeof(CudaMaterial), cudaMemcpyHostToDevice);
    
    data.num_materials = num_mats;
    data.num_tris = num_tris;
    data.num_bvh_nodes = num_bvh;
    
    return cudaGetLastError() == cudaSuccess;
}

void freeCudaScene(CudaSceneData& data) {
    cudaFree(data.d_bvh);
    cudaFree(data.d_tris);
    cudaFree(data.d_tri_indices);
    cudaFree(data.d_materials);
    data.d_bvh = nullptr;
    data.d_tris = nullptr;
    data.d_tri_indices = nullptr;
    data.d_materials = nullptr;
}
