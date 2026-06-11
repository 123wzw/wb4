#include "photon_map.h"
#include "spherical_harmonics.h"
#include <glm/glm.hpp>
#include <cuda_runtime.h>

struct CudaPhoton {
    float3 position;
    float3 power;
    float3 direction;
    int type;
};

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
};

struct CudaMaterial {
    float3 albedo;
    float3 emissive;
    float roughness;
    float metallic;
    float ior;
    int type;
};

__device__ __forceinline__ float3 operator+(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 operator*(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 cross(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__device__ __forceinline__ float length(float3 v) {
    return sqrtf(dot(v, v));
}

__device__ __forceinline__ float3 normalize(float3 v) {
    float len = length(v);
    if (len > 1e-6f) {
        return v * (1.0f / len);
    }
    return v;
}

__device__ bool intersectTriangleCuda(
    float3 origin, float3 dir,
    CudaTriangle tri, float& t, float& u, float& v
) {
    float3 edge1 = tri.v1 - tri.v0;
    float3 edge2 = tri.v2 - tri.v0;
    float3 h = cross(dir, edge2);
    float a = dot(edge1, h);

    if (fabsf(a) < 1e-8f) return false;

    float f = 1.0f / a;
    float3 s = origin - tri.v0;
    u = f * dot(s, h);

    if (u < 0.0f || u > 1.0f) return false;

    float3 q = cross(s, edge1);
    v = f * dot(dir, q);

    if (v < 0.0f || u + v > 1.0f) return false;

    t = f * dot(edge2, q);
    return t > 1e-4f;
}

__device__ bool intersectAABBCuda(
    float3 origin, float3 dir_inv,
    float3 bbox_min, float3 bbox_max, float t_max
) {
    float t1 = (bbox_min.x - origin.x) * dir_inv.x;
    float t2 = (bbox_max.x - origin.x) * dir_inv.x;
    float tmin = fminf(t1, t2);
    float tmax = fmaxf(t1, t2);

    t1 = (bbox_min.y - origin.y) * dir_inv.y;
    t2 = (bbox_max.y - origin.y) * dir_inv.y;
    tmin = fmaxf(tmin, fminf(t1, t2));
    tmax = fminf(tmax, fmaxf(t1, t2));

    t1 = (bbox_min.z - origin.z) * dir_inv.z;
    t2 = (bbox_max.z - origin.z) * dir_inv.z;
    tmin = fmaxf(tmin, fminf(t1, t2));
    tmax = fminf(tmax, fmaxf(t1, t2));

    return tmax >= tmin && tmin < t_max && tmax > 0.0f;
}

__device__ bool intersectSceneCuda(
    float3 origin, float3 dir,
    CudaBVHNode* bvh, CudaTriangle* tris, int* tri_indices,
    float& t, float3& hit_pos, float3& hit_normal, int& mat_id
) {
    t = 1e30f;
    bool hit = false;

    float3 dir_inv = make_float3(1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z);

    int stack[64];
    int stack_ptr = 0;
    stack[stack_ptr++] = 0;

    while (stack_ptr > 0) {
        int node_idx = stack[--stack_ptr];
        if (node_idx < 0) continue;

        CudaBVHNode node = bvh[node_idx];

        if (!intersectAABBCuda(origin, dir_inv, node.bbox_min, node.bbox_max, t)) {
            continue;
        }

        if (node.tri_count > 0) {
            for (int i = 0; i < node.tri_count; ++i) {
                int tri_idx = tri_indices[node.tri_start + i];
                CudaTriangle tri = tris[tri_idx];
                
                float t_tri, u, v;
                if (intersectTriangleCuda(origin, dir, tri, t_tri, u, v) && t_tri < t) {
                    t = t_tri;
                    hit_pos = origin + dir * t_tri;
                    
                    float w = 1.0f - u - v;
                    hit_normal = make_float3(
                        tri.n0.x * w + tri.n1.x * u + tri.n2.x * v,
                        tri.n0.y * w + tri.n1.y * u + tri.n2.y * v,
                        tri.n0.z * w + tri.n1.z * u + tri.n2.z * v
                    );
                    hit_normal = normalize(hit_normal);
                    mat_id = tri.material_id;
                    hit = true;
                }
            }
        } else {
            stack[stack_ptr++] = node.left;
            stack[stack_ptr++] = node.right;
        }
    }

    return hit;
}

__device__ float randF(uint& seed) {
    seed = seed * 1664525u + 1013904223u;
    return float(seed & 0xFFFFFFFF) / float(0xFFFFFFFF);
}

__global__ void photonMappingKernel(
    CudaBVHNode* bvh, CudaTriangle* tris, int* tri_indices,
    CudaMaterial* materials, int num_materials,
    int* emissive_tris, int num_emissive_tris,
    CudaPhoton* output_photons, int max_photons,
    int max_bounces, unsigned int seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_photons) return;

    uint rng_state = seed + idx * 7919u;
    
    int tri_idx = emissive_tris[(int)(randF(rng_state) * num_emissive_tris) % num_emissive_tris];
    CudaTriangle tri = tris[tri_idx];
    
    float u = randF(rng_state);
    float v = randF(rng_state);
    if (u + v > 1.0f) {
        u = 1.0f - u;
        v = 1.0f - v;
    }
    float w = 1.0f - u - v;
    
    float3 pos = make_float3(
        tri.v0.x * w + tri.v1.x * u + tri.v2.x * v,
        tri.v0.y * w + tri.v1.y * u + tri.v2.y * v,
        tri.v0.z * w + tri.v1.z * u + tri.v2.z * v
    );
    
    float3 normal = make_float3(
        tri.n0.x * w + tri.n1.x * u + tri.n2.x * v,
        tri.n0.y * w + tri.n1.y * u + tri.n2.y * v,
        tri.n0.z * w + tri.n1.z * u + tri.n2.z * v
    );
    normal = normalize(normal);
    
    float theta = 2.0f * 3.14159265359f * randF(rng_state);
    float phi = acosf(2.0f * randF(rng_state) - 1.0f);
    float3 dir = make_float3(
        sinf(phi) * cosf(theta),
        sinf(phi) * sinf(theta),
        cosf(phi)
    );
    
    if (dot(dir, normal) < 0) {
        dir = dir * -1.0f;
    }
    
    CudaMaterial mat = materials[tri.material_id];
    float3 throughput = mat.emissive;
    float3 current_pos = pos;
    float3 current_dir = dir;
    float3 current_normal = normal;
    
    int photon_count = 0;
    
    for (int bounce = 0; bounce < max_bounces && photon_count < 8; ++bounce) {
        float t;
        float3 hit_pos, hit_normal;
        int hit_mat_id;
        
        if (!intersectSceneCuda(
            current_pos + current_normal * 0.001f, current_dir,
            bvh, tris, tri_indices,
            t, hit_pos, hit_normal, hit_mat_id
        )) {
            break;
        }
        
        CudaPhoton photon;
        photon.position = hit_pos;
        photon.power = throughput;
        photon.direction = current_dir * -1.0f;
        photon.type = 0;
        
        int output_idx = idx * 8 + photon_count;
        if (output_idx < max_photons) {
            output_photons[output_idx] = photon;
            photon_count++;
        }
        
        CudaMaterial hit_mat = materials[hit_mat_id];
        
        float p = fmaxf(fmaxf(hit_mat.albedo.x, hit_mat.albedo.y), hit_mat.albedo.z);
        if (randF(rng_state) > p) break;
        
        throughput.x = throughput.x * hit_mat.albedo.x / p;
        throughput.y = throughput.y * hit_mat.albedo.y / p;
        throughput.z = throughput.z * hit_mat.albedo.z / p;
        
        float u1 = randF(rng_state);
        float u2 = randF(rng_state);
        float r = sqrtf(u1);
        float theta2 = 2.0f * 3.14159265359f * u2;
        
        float3 tangent, bitangent;
        if (fabsf(hit_normal.x) > fabsf(hit_normal.y)) {
            float inv_len = rsqrtf(hit_normal.x * hit_normal.x + hit_normal.z * hit_normal.z);
            tangent = make_float3(-hit_normal.z * inv_len, 0.0f, hit_normal.x * inv_len);
        } else {
            float inv_len = rsqrtf(hit_normal.y * hit_normal.y + hit_normal.z * hit_normal.z);
            tangent = make_float3(0.0f, hit_normal.z * inv_len, -hit_normal.y * inv_len);
        }
        bitangent = cross(hit_normal, tangent);
        
        float tx = r * cosf(theta2);
        float ty = r * sinf(theta2);
        float tz = sqrtf(fmaxf(0.0f, 1.0f - tx * tx - ty * ty));
        
        current_dir = normalize(
            tangent * tx + bitangent * ty + hit_normal * tz
        );
        current_pos = hit_pos;
        current_normal = hit_normal;
    }
    
    if (photon_count < 8) {
        for (int i = photon_count; i < 8; ++i) {
            int output_idx = idx * 8 + i;
            if (output_idx < max_photons) {
                output_photons[output_idx].power = make_float3(0, 0, 0);
            }
        }
    }
}

extern "C" void runPhotonMappingCuda(
    CudaBVHNode* bvh, CudaTriangle* tris, int* tri_indices,
    CudaMaterial* materials, int num_materials,
    int* emissive_tris, int num_emissive_tris,
    CudaPhoton* output_photons, int num_photons,
    int max_bounces
) {
    int block_size = 256;
    int num_blocks = (num_photons + block_size - 1) / block_size;
    
    photonMappingKernel<<<num_blocks, block_size>>>(
        bvh, tris, tri_indices,
        materials, num_materials,
        emissive_tris, num_emissive_tris,
        output_photons, num_photons,
        max_bounces, 42u
    );
    
    cudaDeviceSynchronize();
}
