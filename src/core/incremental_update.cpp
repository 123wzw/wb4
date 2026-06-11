#include "incremental_update.h"
#include <cmath>
#include <random>
#include <iostream>
#include <glm/gtc/constants.hpp>

glm::vec3 IncrementalUpdater::voxelCenter(int x, int y, int z) const {
    if (!sh_grid_) return glm::vec3(0.0f);
    return glm::vec3(
        sh_grid_->min.x + (x + 0.5f) / sh_grid_->resolution_x * (sh_grid_->max.x - sh_grid_->min.x),
        sh_grid_->min.y + (y + 0.5f) / sh_grid_->resolution_y * (sh_grid_->max.y - sh_grid_->min.y),
        sh_grid_->min.z + (z + 0.5f) / sh_grid_->resolution_z * (sh_grid_->max.z - sh_grid_->min.z)
    );
}

bool IncrementalUpdater::voxelInAABB(const VoxelIndex& v, const LightAABB& aabb) const {
    glm::vec3 center = voxelCenter(v.x, v.y, v.z);
    return center.x >= aabb.min.x && center.x <= aabb.max.x &&
           center.y >= aabb.min.y && center.y <= aabb.max.y &&
           center.z >= aabb.min.z && center.z <= aabb.max.z;
}

std::unordered_set<VoxelIndex, VoxelIndexHash> IncrementalUpdater::computeAffectedVoxels(
    const LightChange& change,
    const LightManager& light_manager
) const {
    std::unordered_set<VoxelIndex, VoxelIndexHash> affected;

    if (!sh_grid_) return affected;

    LightAABB aabb;
    if (change.change_type == LightChangeType::MOVED) {
        const PointLight* light = light_manager.getLight(change.light_id);
        float intensity = light ? light->intensity : 1.0f;
        aabb = light_manager.computeMoveAffectedAABB(change.old_position, change.new_position, intensity);
    } else if (change.change_type == LightChangeType::ADDED) {
        aabb = light_manager.computeAffectedAABB(change.new_position, 1.0f);
        const PointLight* light = light_manager.getLight(change.light_id);
        if (light) {
            aabb = light_manager.computeAffectedAABB(change.new_position, light->intensity);
        }
    } else if (change.change_type == LightChangeType::REMOVED) {
        aabb = light_manager.computeAffectedAABB(change.old_position, 1.0f);
    } else if (change.change_type == LightChangeType::INTENSITY_CHANGED) {
        const PointLight* light = light_manager.getLight(change.light_id);
        if (light) {
            aabb = light_manager.computeAffectedAABB(light->position, light->intensity);
            LightAABB old_aabb = light_manager.computeAffectedAABB(light->position, light->intensity * 2.0f);
            aabb.min = glm::min(aabb.min, old_aabb.min);
            aabb.max = glm::max(aabb.max, old_aabb.max);
        }
    } else {
        const PointLight* light = light_manager.getLight(change.light_id);
        if (light) {
            aabb = light_manager.computeAffectedAABB(light->position, light->intensity);
        } else {
            return affected;
        }
    }

    glm::vec3 grid_min = sh_grid_->min;
    glm::vec3 grid_max = sh_grid_->max;
    glm::vec3 grid_size = grid_max - grid_min;

    int x_start = std::max(0, static_cast<int>((aabb.min.x - grid_min.x) / grid_size.x * sh_grid_->resolution_x));
    int x_end = std::min(sh_grid_->resolution_x - 1, static_cast<int>((aabb.max.x - grid_min.x) / grid_size.x * sh_grid_->resolution_x));
    int y_start = std::max(0, static_cast<int>((aabb.min.y - grid_min.y) / grid_size.y * sh_grid_->resolution_y));
    int y_end = std::min(sh_grid_->resolution_y - 1, static_cast<int>((aabb.max.y - grid_min.y) / grid_size.y * sh_grid_->resolution_y));
    int z_start = std::max(0, static_cast<int>((aabb.min.z - grid_min.z) / grid_size.z * sh_grid_->resolution_z));
    int z_end = std::min(sh_grid_->resolution_z - 1, static_cast<int>((aabb.max.z - grid_min.z) / grid_size.z * sh_grid_->resolution_z));

    for (int z = z_start; z <= z_end; ++z) {
        for (int y = y_start; y <= y_end; ++y) {
            for (int x = x_start; x <= x_end; ++x) {
                VoxelIndex vi{x, y, z};
                if (voxelInAABB(vi, aabb)) {
                    affected.insert(vi);
                }
            }
        }
    }

    return affected;
}

void IncrementalUpdater::retraceAffectedVoxels(
    const std::unordered_set<VoxelIndex, VoxelIndexHash>& voxels,
    std::vector<std::vector<glm::vec3>>& updated_coeffs
) const {
    if (!sh_grid_ || !path_tracer_) return;

    int base_spp = path_tracer_->getSamplesPerPixel();
    int reduced_spp = std::max(1, static_cast<int>(base_spp * samples_scale_));

    std::mt19937 rng(456);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    updated_coeffs.resize(voxels.size());

    size_t idx = 0;
    for (const auto& vi : voxels) {
        glm::vec3 voxel_pos = voxelCenter(vi.x, vi.y, vi.z);

        std::vector<std::pair<glm::vec3, glm::vec3>> samples;
        samples.reserve(reduced_spp);

        for (int s = 0; s < reduced_spp; ++s) {
            float u1 = dist(rng);
            float u2 = dist(rng);

            float phi = 2.0f * glm::pi<float>() * u1;
            float cos_theta = 2.0f * u2 - 1.0f;
            float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));

            glm::vec3 dir(
                sin_theta * std::cos(phi),
                sin_theta * std::sin(phi),
                cos_theta
            );

            glm::vec3 radiance = path_tracer_->traceRay(voxel_pos, dir, 0);
            samples.push_back({dir, radiance});
        }

        auto& coeffs = updated_coeffs[idx];
        coeffs.resize(SH_COEFF_COUNT, glm::vec3(0.0f));
        SphericalHarmonics::projectHemisphere(samples, coeffs);
        SphericalHarmonics::applyLanczosWindow(coeffs, 0.85f);

        idx++;
    }
}

void IncrementalUpdater::mergeUpdates(
    const std::unordered_set<VoxelIndex, VoxelIndexHash>& voxels,
    const std::vector<std::vector<glm::vec3>>& updated_coeffs
) {
    if (!sh_grid_) return;

    float alpha = ema_alpha_;
    float one_minus_alpha = 1.0f - alpha;

    size_t idx = 0;
    for (const auto& vi : voxels) {
        if (idx >= updated_coeffs.size()) break;

        auto& existing = sh_grid_->getCoeffs(vi.x, vi.y, vi.z);
        const auto& updated = updated_coeffs[idx];

        for (int c = 0; c < SH_COEFF_COUNT; ++c) {
            existing[c] = one_minus_alpha * existing[c] + alpha * updated[c];
        }

        idx++;
    }
}

void IncrementalUpdater::removeLightPhotons(int light_id) {
    light_photon_map_.erase(light_id);
}

void IncrementalUpdater::addLightPhotons(int light_id, const glm::vec3& position, const glm::vec3& color, float intensity) {
    std::mt19937 rng(light_id * 7919 + 31);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    int photon_count = std::max(64, static_cast<int>(intensity * 128));
    std::vector<Photon> photons;
    photons.reserve(photon_count);

    for (int i = 0; i < photon_count; ++i) {
        float u1 = dist(rng);
        float u2 = dist(rng);

        float phi = 2.0f * glm::pi<float>() * u1;
        float cos_theta = 2.0f * u2 - 1.0f;
        float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));

        glm::vec3 dir(
            sin_theta * std::cos(phi),
            sin_theta * std::sin(phi),
            cos_theta
        );

        Photon photon;
        photon.position = position;
        photon.power = color * intensity;
        photon.direction = dir;
        photon.type = PHOTON_DIFFUSE;
        photon.bounces = 0;
        photon.eta = 1.0f;
        photons.push_back(photon);
    }

    light_photon_map_[light_id] = std::move(photons);
}

void IncrementalUpdater::incrementalRebuild(const std::vector<LightChange>& changes, const LightManager& light_manager) {
    if (changes.empty() || !sh_grid_) return;

    std::unordered_set<VoxelIndex, VoxelIndexHash> all_affected;

    for (const auto& change : changes) {
        auto affected = computeAffectedVoxels(change, light_manager);
        all_affected.insert(affected.begin(), affected.end());

        if (change.change_type == LightChangeType::MOVED) {
            removeLightPhotons(change.light_id);
            const PointLight* light = light_manager.getLight(change.light_id);
            if (light && light->enabled) {
                addLightPhotons(change.light_id, light->position, light->color, light->intensity);
            }
        } else if (change.change_type == LightChangeType::ADDED) {
            const PointLight* light = light_manager.getLight(change.light_id);
            if (light && light->enabled) {
                addLightPhotons(change.light_id, light->position, light->color, light->intensity);
            }
        } else if (change.change_type == LightChangeType::REMOVED) {
            removeLightPhotons(change.light_id);
        } else if (change.change_type == LightChangeType::INTENSITY_CHANGED) {
            removeLightPhotons(change.light_id);
            const PointLight* light = light_manager.getLight(change.light_id);
            if (light && light->enabled) {
                addLightPhotons(change.light_id, light->position, light->color, light->intensity);
            }
        } else if (change.change_type == LightChangeType::COLOR_CHANGED) {
            removeLightPhotons(change.light_id);
            const PointLight* light = light_manager.getLight(change.light_id);
            if (light && light->enabled) {
                addLightPhotons(change.light_id, light->position, light->color, light->intensity);
            }
        }
    }

    if (all_affected.empty()) return;

    std::cout << "Incremental rebuild: " << all_affected.size() << " voxels affected" << std::endl;

    std::vector<std::vector<glm::vec3>> updated_coeffs;
    retraceAffectedVoxels(all_affected, updated_coeffs);
    mergeUpdates(all_affected, updated_coeffs);
}
