#include "spherical_harmonics.h"
#include <glm/glm.hpp>
#include <cuda_runtime.h>

__device__ float factorial_cuda(int n) {
    float result = 1.0f;
    for (int i = 2; i <= n; ++i) result *= float(i);
    return result;
}

__device__ float K_factor_cuda(int l, int m) {
    float pi = 3.14159265359f;
    float temp = ((2.0f * float(l) + 1.0f) * factorial_cuda(l - abs(m))) /
                 (4.0f * pi * factorial_cuda(l + abs(m)));
    return sqrtf(temp);
}

__device__ float legendreP_cuda(int l, int m, float x) {
    if (m > l) return 0.0f;
    if (m < 0) {
        float sign = (m % 2 == 0) ? 1.0f : -1.0f;
        float fact = 1.0f;
        for (int i = l - m + 1; i <= l + m; ++i) fact *= float(i);
        return sign * legendreP_cuda(l, -m, x) / fact;
    }

    float pmm = 1.0f;
    if (m > 0) {
        float somx2 = sqrtf((1.0f - x) * (1.0f + x));
        float fact = 1.0f;
        for (int i = 1; i <= m; ++i) {
            pmm *= (-fact) * somx2;
            fact += 2.0f;
        }
    }
    if (l == m) return pmm;

    float pmmp1 = x * (2.0f * float(m) + 1.0f) * pmm;
    if (l == m + 1) return pmmp1;

    float pll = 0.0f;
    for (int ll = m + 2; ll <= l; ++ll) {
        pll = ((2.0f * float(ll) - 1.0f) * x * pmmp1 - (float(ll) + float(m) - 1.0f) * pmm) / (float(ll) - float(m));
        pmm = pmmp1;
        pmmp1 = pll;
    }
    return pll;
}

__device__ float evalSH_cuda(int l, int m, float3 dir) {
    float z = dir.z;
    float pi = 3.14159265359f;
    
    if (m == 0) {
        return K_factor_cuda(l, 0) * legendreP_cuda(l, 0, z);
    } else if (m > 0) {
        float phi = atan2f(dir.y, dir.x);
        return sqrtf(2.0f) * K_factor_cuda(l, m) * cosf(float(m) * phi) * legendreP_cuda(l, m, z);
    } else {
        float phi = atan2f(dir.y, dir.x);
        return sqrtf(2.0f) * K_factor_cuda(l, -m) * sinf(float(-m) * phi) * legendreP_cuda(l, -m, z);
    }
}

__device__ void evalSHBasis_cuda(float3 dir, float* basis) {
    int idx = 0;
    for (int l = 0; l < 4; ++l) {
        for (int m = -l; m <= l; ++m) {
            basis[idx] = evalSH_cuda(l, m, dir);
            idx++;
        }
    }
}

struct CudaPhoton {
    float3 position;
    float3 power;
    float3 direction;
    int type;
};

struct KDTreeNode {
    float3 position;
    float3 power;
    float3 direction;
    int axis;
    int left;
    int right;
};

__device__ float distSq(float3 a, float3 b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}

__device__ void nearestNeighborsCuda(
    KDTreeNode* nodes, int num_nodes,
    float3 pos, int k,
    float3* out_positions, float3* out_powers,
    float& max_dist_sq
) {
    int heap_size = 0;
    float heap_dist[100];
    int heap_idx[100];
    
    int stack[64];
    int stack_ptr = 0;
    stack[stack_ptr++] = 0;
    
    while (stack_ptr > 0) {
        int node_idx = stack[--stack_ptr];
        if (node_idx < 0 || node_idx >= num_nodes) continue;
        
        KDTreeNode node = nodes[node_idx];
        float d_sq = distSq(pos, node.position);
        
        if (d_sq < max_dist_sq) {
            if (heap_size < k) {
                heap_dist[heap_size] = d_sq;
                heap_idx[heap_size] = node_idx;
                heap_size++;
                
                int i = heap_size - 1;
                while (i > 0 && heap_dist[i] > heap_dist[(i - 1) / 2]) {
                    float td = heap_dist[i];
                    int ti = heap_idx[i];
                    heap_dist[i] = heap_dist[(i - 1) / 2];
                    heap_idx[i] = heap_idx[(i - 1) / 2];
                    heap_dist[(i - 1) / 2] = td;
                    heap_idx[(i - 1) / 2] = ti;
                    i = (i - 1) / 2;
                }
            } else if (d_sq < heap_dist[0]) {
                heap_dist[0] = d_sq;
                heap_idx[0] = node_idx;
                
                int i = 0;
                while (true) {
                    int largest = i;
                    int left = 2 * i + 1;
                    int right = 2 * i + 2;
                    
                    if (left < heap_size && heap_dist[left] > heap_dist[largest])
                        largest = left;
                    if (right < heap_size && heap_dist[right] > heap_dist[largest])
                        largest = right;
                    if (largest == i) break;
                    
                    float td = heap_dist[i];
                    int ti = heap_idx[i];
                    heap_dist[i] = heap_dist[largest];
                    heap_idx[i] = heap_idx[largest];
                    heap_dist[largest] = td;
                    heap_idx[largest] = ti;
                    
                    i = largest;
                }
            }
            max_dist_sq = heap_dist[0];
        }
        
        int axis = node.axis;
        float plane_dist = pos.x - node.position.x;
        if (axis == 1) plane_dist = pos.y - node.position.y;
        if (axis == 2) plane_dist = pos.z - node.position.z;
        float plane_dist_sq = plane_dist * plane_dist;
        
        int first, second;
        if (plane_dist < 0) {
            first = node.left;
            second = node.right;
        } else {
            first = node.right;
            second = node.left;
        }
        
        stack[stack_ptr++] = first;
        
        if (plane_dist_sq < max_dist_sq) {
            stack[stack_ptr++] = second;
        }
    }
    
    for (int i = 0; i < heap_size; ++i) {
        out_positions[i] = nodes[heap_idx[i]].position;
        out_powers[i] = nodes[heap_idx[i]].power;
    }
}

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
};

__device__ __forceinline__ float3 make_float3_op(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 sub_float3(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 mul_float3(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float dot_float3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 cross_float3(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__device__ __forceinline__ float length_float3(float3 v) {
    return sqrtf(dot_float3(v, v));
}

__device__ __forceinline__ float3 normalize_float3(float3 v) {
    float len = length_float3(v);
    if (len > 1e-6f) {
        return mul_float3(v, 1.0f / len);
    }
    return v;
}

__device__ bool intersectTriangleCudaSH(
    float3 origin, float3 dir,
    CudaTriangle tri, float& t, float& u, float& v
) {
    float3 edge1 = sub_float3(tri.v1, tri.v0);
    float3 edge2 = sub_float3(tri.v2, tri.v0);
    float3 h = cross_float3(dir, edge2);
    float a = dot_float3(edge1, h);

    if (fabsf(a) < 1e-8f) return false;

    float f = 1.0f / a;
    float3 s = sub_float3(origin, tri.v0);
    u = f * dot_float3(s, h);

    if (u < 0.0f || u > 1.0f) return false;

    float3 q = cross_float3(s, edge1);
    v = f * dot_float3(dir, q);

    if (v < 0.0f || u + v > 1.0f) return false;

    t = f * dot_float3(edge2, q);
    return t > 1e-4f;
}

__device__ bool intersectAABBCudaSH(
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

__device__ bool intersectSceneCudaSH(
    float3 origin, float3 dir,
    CudaBVHNode* bvh, CudaTriangle* tris, int* tri_indices,
    CudaMaterial* materials,
    float& t, float3& hit_pos, float3& hit_normal, CudaMaterial& hit_mat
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

        if (!intersectAABBCudaSH(origin, dir_inv, node.bbox_min, node.bbox_max, t)) {
            continue;
        }

        if (node.tri_count > 0) {
            for (int i = 0; i < node.tri_count; ++i) {
                int tri_idx = tri_indices[node.tri_start + i];
                CudaTriangle tri = tris[tri_idx];
                
                float t_tri, u, v;
                if (intersectTriangleCudaSH(origin, dir, tri, t_tri, u, v) && t_tri < t) {
                    t = t_tri;
                    hit_pos = make_float3_op(origin, mul_float3(dir, t_tri));
                    
                    float w = 1.0f - u - v;
                    hit_normal = make_float3(
                        tri.n0.x * w + tri.n1.x * u + tri.n2.x * v,
                        tri.n0.y * w + tri.n1.y * u + tri.n2.y * v,
                        tri.n0.z * w + tri.n1.z * u + tri.n2.z * v
                    );
                    hit_normal = normalize_float3(hit_normal);
                    hit_mat = materials[tri.material_id];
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

__device__ float randFSH(uint& seed) {
    seed = seed * 1664525u + 1013904223u;
    return float(seed & 0xFFFFFFFF) / float(0xFFFFFFFF);
}

__global__ void shProjectionKernel(
    CudaBVHNode* bvh, CudaTriangle* tris, int* tri_indices,
    CudaMaterial* materials, KDTreeNode* photon_nodes, int num_photon_nodes,
    float3 grid_min, float3 grid_max,
    int res_x, int res_y, int res_z,
    int samples_per_voxel, float* output_coeffs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_voxels = res_x * res_y * res_z;
    if (idx >= total_voxels) return;
    
    int x = idx % res_x;
    int y = (idx / res_x) % res_y;
    int z = idx / (res_x * res_y);
    
    float3 voxel_pos = make_float3(
        grid_min.x + (x + 0.5f) / res_x * (grid_max.x - grid_min.x),
        grid_min.y + (y + 0.5f) / res_y * (grid_max.y - grid_min.y),
        grid_min.z + (z + 0.5f) / res_z * (grid_max.z - grid_min.z)
    );
    
    float coeffs_r[16] = {0.0f};
    float coeffs_g[16] = {0.0f};
    float coeffs_b[16] = {0.0f};
    
    uint rng_state = idx * 7919u + 12345u;
    
    for (int s = 0; s < samples_per_voxel; ++s) {
        float u1 = randFSH(rng_state);
        float u2 = randFSH(rng_state);
        
        float phi = 2.0f * 3.14159265359f * u1;
        float cos_theta = 2.0f * u2 - 1.0f;
        float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
        
        float3 dir = make_float3(
            sin_theta * cosf(phi),
            sin_theta * sinf(phi),
            cos_theta
        );
        
        float t;
        float3 hit_pos, hit_normal;
        CudaMaterial hit_mat;
        
        float3 radiance = make_float3(0.0f, 0.0f, 0.0f);
        
        if (intersectSceneCudaSH(
            voxel_pos, dir,
            bvh, tris, tri_indices, materials,
            t, hit_pos, hit_normal, hit_mat
        )) {
            radiance = hit_mat.emissive;
            
            float3 nn_pos[100];
            float3 nn_pow[100];
            float max_dist_sq = 0.5f * 0.5f;
            int k = 50;
            
            nearestNeighborsCuda(
                photon_nodes, num_photon_nodes,
                hit_pos, k, nn_pos, nn_pow, max_dist_sq
            );
            
            float3 E = make_float3(0.0f, 0.0f, 0.0f);
            for (int i = 0; i < k; ++i) {
                float cos_theta_i = fmaxf(0.0f, dot_float3(hit_normal, dir));
                E.x += nn_pow[i].x * cos_theta_i;
                E.y += nn_pow[i].y * cos_theta_i;
                E.z += nn_pow[i].z * cos_theta_i;
            }
            float area = 3.14159265359f * max_dist_sq;
            
            radiance.x += E.x * hit_mat.albedo.x / area;
            radiance.y += E.y * hit_mat.albedo.y / area;
            radiance.z += E.z * hit_mat.albedo.z / area;
        }
        
        float basis[16];
        evalSHBasis_cuda(dir, basis);
        
        for (int i = 0; i < 16; ++i) {
            coeffs_r[i] += radiance.x * basis[i];
            coeffs_g[i] += radiance.y * basis[i];
            coeffs_b[i] += radiance.z * basis[i];
        }
    }
    
    float weight = 4.0f * 3.14159265359f / float(samples_per_voxel);
    for (int i = 0; i < 16; ++i) {
        output_coeffs[(idx * 16 + i) * 3 + 0] = coeffs_r[i] * weight;
        output_coeffs[(idx * 16 + i) * 3 + 1] = coeffs_g[i] * weight;
        output_coeffs[(idx * 16 + i) * 3 + 2] = coeffs_b[i] * weight;
    }
}

extern "C" void runSHProjectionCuda(
    CudaBVHNode* bvh, CudaTriangle* tris, int* tri_indices,
    CudaMaterial* materials,
    KDTreeNode* photon_nodes, int num_photon_nodes,
    float3 grid_min, float3 grid_max,
    int res_x, int res_y, int res_z,
    int samples_per_voxel, float* output_coeffs
) {
    int block_size = 64;
    int total_voxels = res_x * res_y * res_z;
    int num_blocks = (total_voxels + block_size - 1) / block_size;
    
    shProjectionKernel<<<num_blocks, block_size>>>(
        bvh, tris, tri_indices,
        materials, photon_nodes, num_photon_nodes,
        grid_min, grid_max,
        res_x, res_y, res_z,
        samples_per_voxel, output_coeffs
    );
    
    cudaDeviceSynchronize();
}
