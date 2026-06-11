#include "path_tracer.h"
#include <glm/gtc/constants.hpp>
#include <random>
#include <cmath>
#include <iostream>

glm::vec3 PathTracer::traceRay(const glm::vec3& origin, const glm::vec3& dir, int depth) {
    if (depth >= max_bounces_) return glm::vec3(0.0f);

    float t;
    glm::vec3 hit_pos, hit_normal;
    int mat_id;

    if (!intersectScene(origin, dir, t, hit_pos, hit_normal, mat_id)) {
        return glm::vec3(0.0f);
    }

    const Material& mat = scene_->getMaterials()[mat_id];
    
    if (glm::length(mat.emissive) > 0.001f) {
        return mat.emissive;
    }

    glm::vec3 L(0.0f);

    if (photon_map_ && depth > 0) {
        std::vector<Photon> nearby_photons;
        float radius = 0.5f;
        photon_map_->nearestNeighbors(hit_pos, 50, nearby_photons, radius);

        if (!nearby_photons.empty()) {
            glm::vec3 E(0.0f);
            for (const auto& photon : nearby_photons) {
                float cos_theta = glm::dot(hit_normal, -photon.direction);
                if (cos_theta > 0.0f) {
                    E += photon.power * cos_theta;
                }
            }
            float area = glm::pi<float>() * radius * radius;
            L += E * mat.albedo / area;
        }
    }

    glm::vec3 wi = -dir;
    glm::vec3 wo;
    float pdf;
    glm::vec3 f = sampleBSDF(wi, hit_normal, mat, wo, pdf);

    if (pdf > 0.0f && glm::length(f) > 0.0001f) {
        glm::vec3 Li = traceRay(hit_pos + hit_normal * 0.001f, wo, depth + 1);
        float cos_theta = glm::abs(glm::dot(hit_normal, wo));
        L += f * Li * cos_theta / pdf;
    }

    float p = std::max({mat.albedo.r, mat.albedo.g, mat.albedo.b});
    if (depth > 2) {
        if (std::uniform_real_distribution<float>()(rng_) < p) {
            L /= p;
        } else {
            return mat.emissive;
        }
    }

    return L;
}

bool PathTracer::intersectScene(
    const glm::vec3& origin, const glm::vec3& dir,
    float& t, glm::vec3& hit_pos, glm::vec3& hit_normal,
    int& mat_id
) const {
    return intersectBVH(origin, dir, t, hit_pos, hit_normal, mat_id);
}

bool PathTracer::intersectTriangle(
    const glm::vec3& origin, const glm::vec3& dir,
    const Triangle& tri, float& t, glm::vec3& bary
) const {
    glm::vec3 edge1 = tri.v1 - tri.v0;
    glm::vec3 edge2 = tri.v2 - tri.v0;
    glm::vec3 h = glm::cross(dir, edge2);
    float a = glm::dot(edge1, h);

    if (std::abs(a) < 1e-8f) return false;

    float f = 1.0f / a;
    glm::vec3 s = origin - tri.v0;
    float u = f * glm::dot(s, h);

    if (u < 0.0f || u > 1.0f) return false;

    glm::vec3 q = glm::cross(s, edge1);
    float v = f * glm::dot(dir, q);

    if (v < 0.0f || u + v > 1.0f) return false;

    t = f * glm::dot(edge2, q);

    if (t > 1e-4f) {
        bary.x = u;
        bary.y = v;
        bary.z = 1.0f - u - v;
        return true;
    }

    return false;
}

bool PathTracer::intersectBVH(
    const glm::vec3& origin, const glm::vec3& dir,
    float& t, glm::vec3& hit_pos, glm::vec3& hit_normal,
    int& mat_id
) const {
    if (!scene_ || scene_->getBVH().empty()) return false;

    const auto& bvh = scene_->getBVH();
    const auto& tris = scene_->getTriangles();
    const auto& tri_indices = scene_->getTriangleIndices();

    t = 1e30f;
    bool hit = false;

    glm::vec3 dir_inv(1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z);

    std::vector<int> stack;
    stack.reserve(64);
    stack.push_back(0);

    while (!stack.empty()) {
        int node_idx = stack.back();
        stack.pop_back();

        if (node_idx < 0) continue;

        const BVHNode& node = bvh[node_idx];

        if (!intersectAABB(origin, dir_inv, node.bbox, t)) {
            continue;
        }

        if (node.tri_count > 0) {
            for (int i = 0; i < node.tri_count; ++i) {
                int tri_idx = tri_indices[node.tri_start + i];
                const Triangle& tri = tris[tri_idx];
                
                float t_tri;
                glm::vec3 bary;
                if (intersectTriangle(origin, dir, tri, t_tri, bary) && t_tri < t) {
                    t = t_tri;
                    hit_pos = origin + dir * t_tri;
                    hit_normal = tri.n0 * bary.z + tri.n1 * bary.x + tri.n2 * bary.y;
                    hit_normal = glm::normalize(hit_normal);
                    mat_id = tri.material_id;
                    hit = true;
                }
            }
        } else {
            stack.push_back(node.left);
            stack.push_back(node.right);
        }
    }

    return hit;
}

bool PathTracer::intersectAABB(
    const glm::vec3& origin, const glm::vec3& dir_inv,
    const BoundingBox& bbox, float t_max
) const {
    float t1 = (bbox.min.x - origin.x) * dir_inv.x;
    float t2 = (bbox.max.x - origin.x) * dir_inv.x;
    float tmin = std::min(t1, t2);
    float tmax = std::max(t1, t2);

    t1 = (bbox.min.y - origin.y) * dir_inv.y;
    t2 = (bbox.max.y - origin.y) * dir_inv.y;
    tmin = std::max(tmin, std::min(t1, t2));
    tmax = std::min(tmax, std::max(t1, t2));

    t1 = (bbox.min.z - origin.z) * dir_inv.z;
    t2 = (bbox.max.z - origin.z) * dir_inv.z;
    tmin = std::max(tmin, std::min(t1, t2));
    tmax = std::min(tmax, std::max(t1, t2));

    return tmax >= tmin && tmin < t_max && tmax > 0.0f;
}

glm::vec3 PathTracer::sampleBSDF(
    const glm::vec3& wi, const glm::vec3& normal,
    const Material& mat, glm::vec3& wo, float& pdf
) {
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    if (mat.type == 0) {
        float u1 = dist(rng);
        float u2 = dist(rng);

        float r = std::sqrt(u1);
        float theta = 2.0f * glm::pi<float>() * u2;

        glm::vec3 tangent, bitangent;
        if (std::abs(normal.x) > std::abs(normal.y)) {
            float inv_len = 1.0f / std::sqrt(normal.x * normal.x + normal.z * normal.z);
            tangent = glm::vec3(-normal.z * inv_len, 0.0f, normal.x * inv_len);
        } else {
            float inv_len = 1.0f / std::sqrt(normal.y * normal.y + normal.z * normal.z);
            tangent = glm::vec3(0.0f, normal.z * inv_len, -normal.y * inv_len);
        }
        bitangent = glm::cross(normal, tangent);

        float x = r * std::cos(theta);
        float y = r * std::sin(theta);
        float z = std::sqrt(std::max(0.0f, 1.0f - x * x - y * y));

        wo = glm::normalize(x * tangent + y * bitangent + z * normal);
        pdf = z / glm::pi<float>();
        
        return mat.albedo / glm::pi<float>();
    } else if (mat.type == 1) {
        wo = glm::reflect(-wi, normal);
        pdf = 1.0f;
        return mat.albedo;
    } else {
        float eta = mat.ior;
        float cos_theta_i = glm::dot(normal, wi);
        bool entering = cos_theta_i > 0;
        if (!entering) {
            eta = 1.0f / eta;
            cos_theta_i = -cos_theta_i;
        }

        float sin_theta_i = std::sqrt(std::max(0.0f, 1.0f - cos_theta_i * cos_theta_i));
        float sin_theta_t = sin_theta_i / eta;

        if (sin_theta_t >= 1.0f) {
            wo = glm::reflect(-wi, normal);
            pdf = 1.0f;
            return mat.albedo;
        }

        float cos_theta_t = std::sqrt(std::max(0.0f, 1.0f - sin_theta_t * sin_theta_t));
        wo = glm::normalize(-wi / eta + (cos_theta_i / eta - cos_theta_t) * normal);
        pdf = 1.0f;
        return mat.albedo;
    }
}

float PathTracer::pdfBSDF(
    const glm::vec3& wi, const glm::vec3& wo,
    const glm::vec3& normal, const Material& mat
) {
    if (mat.type == 0) {
        float cos_theta = glm::max(0.0f, glm::dot(normal, wo));
        return cos_theta / glm::pi<float>();
    } else {
        return 0.0f;
    }
}
