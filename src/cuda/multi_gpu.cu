#include "multi_gpu.h"
#include <cuda_runtime.h>
#include <curand_kernel.h>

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

struct KDTreeNode {
    float3 position;
    int axis;
    float3 power;
    int left;
    float3 direction;
    int right;
};

__device__ __forceinline__ float3 add_float3(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 sub_float3(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 mul_float3(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float3 mul_float3_vec(float3 a, float3 b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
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

__device__ __forceinline__ float3 reflect_float3(float3 v, float3 n) {
    return sub_float3(v, mul_float3(n, 2.0f * dot_float3(v, n)));
}

__device__ __forceinline__ bool refract_float3(float3 v, float3 n, float eta, float3& refracted) {
    float3 uv = normalize_float3(v);
    float dt = dot_float3(uv, n);
    float discriminant = 1.0f - eta * eta * (1 - dt * dt);
    if (discriminant > 0) {
        refracted = sub_float3(
            mul_float3(sub_float3(uv, mul_float3(n, dt)), eta),
            mul_float3(n, sqrtf(discriminant))
        );
        return true;
    }
    return false;
}

__device__ bool intersectTriangleCUDA(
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

__device__ bool intersectAABBCUDA(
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

__device__ bool intersectSceneCUDA(
    float3 origin, float3 dir,
    CudaBVHNode* bvh, CudaTriangle* tris, int* tri_indices,
    CudaMaterial* materials,
    float& t, float3& hit_pos, float3& hit_normal, int& hit_mat_id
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

        if (!intersectAABBCUDA(origin, dir_inv, node.bbox_min, node.bbox_max, t)) {
            continue;
        }

        if (node.tri_count > 0) {
            for (int i = 0; i < node.tri_count; ++i) {
                int tri_idx = tri_indices[node.tri_start + i];
                CudaTriangle tri = tris[tri_idx];

                float t_tri, u_tri, v_tri;
                if (intersectTriangleCUDA(origin, dir, tri, t_tri, u_tri, v_tri) && t_tri < t) {
                    t = t_tri;
                    hit_pos = add_float3(origin, mul_float3(dir, t_tri));

                    float w = 1.0f - u_tri - v_tri;
                    hit_normal = make_float3(
                        tri.n0.x * w + tri.n1.x * u_tri + tri.n2.x * v_tri,
                        tri.n0.y * w + tri.n1.y * u_tri + tri.n2.y * v_tri,
                        tri.n0.z * w + tri.n1.z * u_tri + tri.n2.z * v_tri
                    );
                    hit_normal = normalize_float3(hit_normal);
                    hit_mat_id = tri.material_id;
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

__device__ float randCUDA(curandState* state) {
    return curand_uniform(state);
}

__device__ float3 sampleBSDFCUDA(
    float3 wi, float3 normal, CudaMaterial mat,
    float3& wo, float& pdf,
    curandState* state
) {
    if (mat.type == 0) {
        float u1 = randCUDA(state);
        float u2 = randCUDA(state);

        float r = sqrtf(u1);
        float theta = 2.0f * 3.14159265359f * u2;

        float3 tangent, bitangent;
        if (fabsf(normal.x) > fabsf(normal.y)) {
            float inv_len = rsqrtf(normal.x * normal.x + normal.z * normal.z);
            tangent = make_float3(-normal.z * inv_len, 0.0f, normal.x * inv_len);
        } else {
            float inv_len = rsqrtf(normal.y * normal.y + normal.z * normal.z);
            tangent = make_float3(0.0f, normal.z * inv_len, -normal.y * inv_len);
        }
        bitangent = cross_float3(normal, tangent);

        float x = r * cosf(theta);
        float y = r * sinf(theta);
        float z = sqrtf(fmaxf(0.0f, 1.0f - x * x - y * y));

        wo = normalize_float3(
            add_float3(
                add_float3(mul_float3(tangent, x), mul_float3(bitangent, y)),
                mul_float3(normal, z)
            )
        );
        pdf = z / 3.14159265359f;

        return mul_float3(mat.albedo, 1.0f / 3.14159265359f);
    } else if (mat.type == 1) {
        wo = reflect_float3(wi, normal);
        wo = mul_float3(wo, -1.0f);
        pdf = 1.0f;
        return mat.albedo;
    } else {
        float eta = mat.ior;
        float cos_theta_i = dot_float3(normal, wi);
        bool entering = cos_theta_i > 0;

        float3 n = normal;
        if (!entering) {
            eta = 1.0f / eta;
            n = mul_float3(normal, -1.0f);
            cos_theta_i = -cos_theta_i;
        }

        float3 refracted;
        if (refract_float3(mul_float3(wi, -1.0f), n, 1.0f / eta, refracted)) {
            wo = refracted;
            pdf = 1.0f;
            return mul_float3(mat.albedo, eta * eta);
        } else {
            wo = reflect_float3(wi, normal);
            wo = mul_float3(wo, -1.0f);
            pdf = 1.0f;
            return mat.albedo;
        }
    }
}

__global__ void pathTraceKernel(
    CudaBVHNode* bvh, CudaTriangle* tris, int* tri_indices,
    CudaMaterial* materials, int num_materials,
    int width, int height,
    float3 camera_pos, float3 camera_dir, float3 camera_up,
    float fov, int max_bounces, int spp,
    unsigned long long seed,
    float3* output_image
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int pixel_idx = y * width + x;

    curandState state;
    curand_init(seed + pixel_idx * 12345ULL, 0, 0, &state);

    float aspect = float(width) / float(height);
    float tan_half_fov = tanf(fov * 0.5f);

    float3 camera_right = normalize_float3(cross_float3(camera_dir, camera_up));
    float3 camera_up_real = cross_float3(camera_right, camera_dir);

    float3 color = make_float3(0.0f, 0.0f, 0.0f);

    for (int s = 0; s < spp; ++s) {
        float u = (float(x) + curand_uniform(&state)) / float(width) * 2.0f - 1.0f;
        float v = (float(y) + curand_uniform(&state)) / float(height) * 2.0f - 1.0f;

        float3 ray_dir = normalize_float3(
            add_float3(
                add_float3(
                    camera_dir,
                    mul_float3(camera_right, u * tan_half_fov * aspect)
                ),
                mul_float3(camera_up_real, v * tan_half_fov)
            )
        );

        float3 throughput = make_float3(1.0f, 1.0f, 1.0f);
        float3 ray_origin = camera_pos;
        float3 ray_direction = ray_dir;

        for (int bounce = 0; bounce < max_bounces; ++bounce) {
            float t;
            float3 hit_pos, hit_normal;
            int mat_id;

            if (!intersectSceneCUDA(
                ray_origin, ray_direction,
                bvh, tris, tri_indices, materials,
                t, hit_pos, hit_normal, mat_id
            )) {
                break;
            }

            CudaMaterial mat = materials[mat_id];

            color = add_float3(color, mul_float3_vec(throughput, mat.emissive));

            float3 wo;
            float pdf;
            float3 f = sampleBSDFCUDA(
                ray_direction, hit_normal, mat, wo, pdf, &state
            );

            if (pdf <= 0.0f) break;

            float cos_theta = fabsf(dot_float3(hit_normal, wo));
            throughput = mul_float3_vec(throughput, mul_float3(f, cos_theta / pdf));

            ray_origin = add_float3(hit_pos, mul_float3(hit_normal, 0.001f));
            ray_direction = wo;

            float p = fmaxf(fmaxf(throughput.x, throughput.y), throughput.z);
            if (bounce > 3) {
                if (curand_uniform(&state) > p) {
                    break;
                }
                throughput = mul_float3(throughput, 1.0f / p);
            }
        }
    }

    output_image[pixel_idx] = mul_float3(color, 1.0f / float(spp));
}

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
                    heap_idx[i] = heap_dist[largest];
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

        if (!intersectAABBCUDA(origin, dir_inv, node.bbox_min, node.bbox_max, t)) {
            continue;
        }

        if (node.tri_count > 0) {
            for (int i = 0; i < node.tri_count; ++i) {
                int tri_idx = tri_indices[node.tri_start + i];
                CudaTriangle tri = tris[tri_idx];

                float t_tri, u, v;
                if (intersectTriangleCUDA(origin, dir, tri, t_tri, u, v) && t_tri < t) {
                    t = t_tri;
                    hit_pos = add_float3(origin, mul_float3(dir, t_tri));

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

__global__ void shProjectionSliceKernel(
    CudaBVHNode* bvh, CudaTriangle* tris, int* tri_indices,
    CudaMaterial* materials, KDTreeNode* photon_nodes, int num_photon_nodes,
    float3 grid_min, float3 grid_max,
    int res_x, int res_y, int res_z,
    int z_start, int z_end,
    int samples_per_voxel, float* output_coeffs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_voxels_in_slice = res_x * res_y * (z_end - z_start);
    if (idx >= total_voxels_in_slice) return;

    int x = idx % res_x;
    int y = (idx / res_x) % res_y;
    int local_z = idx / (res_x * res_y);
    int z = z_start + local_z;

    if (z >= z_end) return;

    float3 voxel_pos = make_float3(
        grid_min.x + (x + 0.5f) / res_x * (grid_max.x - grid_min.x),
        grid_min.y + (y + 0.5f) / res_y * (grid_max.y - grid_min.y),
        grid_min.z + (z + 0.5f) / res_z * (grid_max.z - grid_min.z)
    );

    float coeffs_r[16] = {0.0f};
    float coeffs_g[16] = {0.0f};
    float coeffs_b[16] = {0.0f};

    uint rng_state = (z * res_x * res_y + y * res_x + x) * 7919u + 12345u;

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
    int global_voxel_idx = z * res_x * res_y + y * res_x + x;
    for (int i = 0; i < 16; ++i) {
        output_coeffs[(global_voxel_idx * 16 + i) * 3 + 0] = coeffs_r[i] * weight;
        output_coeffs[(global_voxel_idx * 16 + i) * 3 + 1] = coeffs_g[i] * weight;
        output_coeffs[(global_voxel_idx * 16 + i) * 3 + 2] = coeffs_b[i] * weight;
    }
}

extern "C" bool multiGPURenderView(
    int device_id,
    void* d_bvh, void* d_tris, void* d_tri_indices,
    void* d_materials, int num_materials,
    int width, int height,
    const float* camera_pos, const float* camera_dir, const float* camera_up,
    float fov, int max_bounces, int spp,
    unsigned long long seed,
    float* host_output
) {
    cudaSetDevice(device_id);

    float3* d_output;
    cudaError_t err = cudaMalloc(&d_output, width * height * sizeof(float3));
    if (err != cudaSuccess) return false;

    dim3 block_size(8, 8);
    dim3 num_blocks(
        (width + block_size.x - 1) / block_size.x,
        (height + block_size.y - 1) / block_size.y
    );

    float3 cp = make_float3(camera_pos[0], camera_pos[1], camera_pos[2]);
    float3 cd = make_float3(camera_dir[0], camera_dir[1], camera_dir[2]);
    float3 cu = make_float3(camera_up[0], camera_up[1], camera_up[2]);

    pathTraceKernel<<<num_blocks, block_size>>>(
        (CudaBVHNode*)d_bvh, (CudaTriangle*)d_tris, (int*)d_tri_indices,
        (CudaMaterial*)d_materials, num_materials,
        width, height,
        cp, cd, cu,
        fov, max_bounces, spp,
        seed,
        d_output
    );

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_output);
        return false;
    }

    err = cudaMemcpy(host_output, d_output, width * height * sizeof(float3), cudaMemcpyDeviceToHost);
    cudaFree(d_output);

    return err == cudaSuccess;
}

extern "C" bool multiGPUUploadScene(
    int device_id,
    const float* bvh_data, int num_bvh_nodes, size_t bvh_size,
    const float* tri_data, int num_tris, size_t tri_size,
    const int* tri_indices_data, int num_indices,
    const float* mat_data, int num_materials, size_t mat_size,
    void** d_bvh, void** d_tris, void** d_tri_indices, void** d_materials
) {
    cudaSetDevice(device_id);

    cudaError_t err;
    err = cudaMalloc(d_bvh, bvh_size);
    if (err != cudaSuccess) return false;
    err = cudaMalloc(d_tris, tri_size);
    if (err != cudaSuccess) return false;
    err = cudaMalloc(d_tri_indices, num_indices * sizeof(int));
    if (err != cudaSuccess) return false;
    err = cudaMalloc(d_materials, mat_size);
    if (err != cudaSuccess) return false;

    cudaMemcpy(*d_bvh, bvh_data, bvh_size, cudaMemcpyHostToDevice);
    cudaMemcpy(*d_tris, tri_data, tri_size, cudaMemcpyHostToDevice);
    cudaMemcpy(*d_tri_indices, tri_indices_data, num_indices * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(*d_materials, mat_data, mat_size, cudaMemcpyHostToDevice);

    return cudaGetLastError() == cudaSuccess;
}

extern "C" bool multiGPUUploadPhotonMap(
    int device_id,
    const float* node_data, int num_nodes, size_t node_size,
    void** d_photon_nodes
) {
    cudaSetDevice(device_id);

    cudaError_t err = cudaMalloc(d_photon_nodes, node_size);
    if (err != cudaSuccess) return false;

    cudaMemcpy(*d_photon_nodes, node_data, node_size, cudaMemcpyHostToDevice);

    return cudaGetLastError() == cudaSuccess;
}

extern "C" bool multiGPUProjectSHSlice(
    int device_id,
    void* d_bvh, void* d_tris, void* d_tri_indices,
    void* d_materials, void* d_photon_nodes, int num_photon_nodes,
    const float* grid_min, const float* grid_max,
    int res_x, int res_y, int res_z,
    int z_start, int z_end,
    int samples_per_voxel,
    float* host_output_coeffs
) {
    cudaSetDevice(device_id);

    int total_voxels = res_x * res_y * res_z;
    size_t output_size = total_voxels * 16 * 3 * sizeof(float);

    float* d_output;
    cudaError_t err = cudaMalloc(&d_output, output_size);
    if (err != cudaSuccess) return false;

    err = cudaMemset(d_output, 0, output_size);
    if (err != cudaSuccess) {
        cudaFree(d_output);
        return false;
    }

    float3 gmin = make_float3(grid_min[0], grid_min[1], grid_min[2]);
    float3 gmax = make_float3(grid_max[0], grid_max[1], grid_max[2]);

    int total_voxels_in_slice = res_x * res_y * (z_end - z_start);
    int block_size = 64;
    int num_blocks = (total_voxels_in_slice + block_size - 1) / block_size;

    shProjectionSliceKernel<<<num_blocks, block_size>>>(
        (CudaBVHNode*)d_bvh, (CudaTriangle*)d_tris, (int*)d_tri_indices,
        (CudaMaterial*)d_materials, (KDTreeNode*)d_photon_nodes, num_photon_nodes,
        gmin, gmax,
        res_x, res_y, res_z,
        z_start, z_end,
        samples_per_voxel, d_output
    );

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_output);
        return false;
    }

    err = cudaMemcpy(host_output_coeffs, d_output, output_size, cudaMemcpyDeviceToHost);
    cudaFree(d_output);

    return err == cudaSuccess;
}

extern "C" void multiGPUFreeDeviceMemory(int device_id, void* ptr) {
    cudaSetDevice(device_id);
    cudaFree(ptr);
}
