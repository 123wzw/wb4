#include "path_tracer.h"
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
};

struct CudaMaterial {
    float3 albedo;
    float3 emissive;
    float roughness;
    float metallic;
    float ior;
    int type;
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

extern "C" void runPathTracerCuda(
    void* d_bvh, void* d_tris, void* d_tri_indices,
    void* d_materials, int num_materials,
    int width, int height,
    const glm::vec3& camera_pos, const glm::vec3& camera_dir, const glm::vec3& camera_up,
    float fov, int max_bounces, int spp,
    std::vector<glm::vec3>& output_image
) {
    output_image.resize(width * height);
    
    float3* d_output;
    cudaMalloc(&d_output, width * height * sizeof(float3));
    
    dim3 block_size(8, 8);
    dim3 num_blocks(
        (width + block_size.x - 1) / block_size.x,
        (height + block_size.y - 1) / block_size.y
    );
    
    float3 cp = make_float3(camera_pos.x, camera_pos.y, camera_pos.z);
    float3 cd = make_float3(camera_dir.x, camera_dir.y, camera_dir.z);
    float3 cu = make_float3(camera_up.x, camera_up.y, camera_up.z);
    
    pathTraceKernel<<<num_blocks, block_size>>>(
        (CudaBVHNode*)d_bvh, (CudaTriangle*)d_tris, (int*)d_tri_indices,
        (CudaMaterial*)d_materials, num_materials,
        width, height,
        cp, cd, cu,
        fov, max_bounces, spp,
        42ULL,
        d_output
    );
    
    cudaDeviceSynchronize();
    
    cudaMemcpy(output_image.data(), d_output, width * height * sizeof(float3), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
}
