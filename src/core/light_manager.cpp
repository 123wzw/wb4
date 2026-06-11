#include "light_manager.h"
#include <cmath>
#include <algorithm>

int LightManager::addLight(const glm::vec3& position, const glm::vec3& color, float intensity) {
    PointLight light;
    light.id = next_light_id_++;
    light.position = position;
    light.color = color;
    light.intensity = intensity;
    light.enabled = true;

    light_index_map_[light.id] = lights_.size();
    lights_.push_back(light);

    LightChange change;
    change.light_id = light.id;
    change.old_position = glm::vec3(0.0f);
    change.new_position = position;
    change.change_type = LightChangeType::ADDED;
    changes_.push_back(change);

    serial_number_++;
    return light.id;
}

bool LightManager::removeLight(int id) {
    auto it = light_index_map_.find(id);
    if (it == light_index_map_.end()) return false;

    size_t idx = it->second;
    glm::vec3 old_pos = lights_[idx].position;

    LightChange change;
    change.light_id = id;
    change.old_position = old_pos;
    change.new_position = old_pos;
    change.change_type = LightChangeType::REMOVED;
    changes_.push_back(change);

    if (idx < lights_.size() - 1) {
        lights_[idx] = lights_.back();
        light_index_map_[lights_[idx].id] = idx;
    }
    lights_.pop_back();
    light_index_map_.erase(id);

    serial_number_++;
    return true;
}

bool LightManager::moveLight(int id, const glm::vec3& new_position) {
    auto it = light_index_map_.find(id);
    if (it == light_index_map_.end()) return false;

    size_t idx = it->second;
    glm::vec3 old_pos = lights_[idx].position;
    lights_[idx].position = new_position;

    LightChange change;
    change.light_id = id;
    change.old_position = old_pos;
    change.new_position = new_position;
    change.change_type = LightChangeType::MOVED;
    changes_.push_back(change);

    serial_number_++;
    return true;
}

bool LightManager::setLightIntensity(int id, float intensity) {
    auto it = light_index_map_.find(id);
    if (it == light_index_map_.end()) return false;

    lights_[it->second].intensity = intensity;

    LightChange change;
    change.light_id = id;
    change.old_position = lights_[it->second].position;
    change.new_position = lights_[it->second].position;
    change.change_type = LightChangeType::INTENSITY_CHANGED;
    changes_.push_back(change);

    serial_number_++;
    return true;
}

bool LightManager::setLightColor(int id, const glm::vec3& color) {
    auto it = light_index_map_.find(id);
    if (it == light_index_map_.end()) return false;

    lights_[it->second].color = color;

    LightChange change;
    change.light_id = id;
    change.old_position = lights_[it->second].position;
    change.new_position = lights_[it->second].position;
    change.change_type = LightChangeType::COLOR_CHANGED;
    changes_.push_back(change);

    serial_number_++;
    return true;
}

bool LightManager::setLightEnabled(int id, bool enabled) {
    auto it = light_index_map_.find(id);
    if (it == light_index_map_.end()) return false;

    lights_[it->second].enabled = enabled;
    return true;
}

const PointLight* LightManager::getLight(int id) const {
    auto it = light_index_map_.find(id);
    if (it == light_index_map_.end()) return nullptr;
    return &lights_[it->second];
}

std::vector<LightChange> LightManager::getChangesSince(uint64_t serial) const {
    std::vector<LightChange> result;
    for (const auto& change : changes_) {
        if (serial_number_ - changes_.size() + (&change - changes_.data()) >= serial) {
            result.push_back(change);
        }
    }
    return result;
}

float LightManager::computeInfluenceRadius(float intensity) const {
    return std::sqrt(std::max(0.0f, intensity)) * attenuation_factor_;
}

LightAABB LightManager::computeAffectedAABB(const glm::vec3& position, float intensity) const {
    float r = computeInfluenceRadius(intensity);
    LightAABB aabb;
    aabb.min = position - glm::vec3(r);
    aabb.max = position + glm::vec3(r);
    return aabb;
}

LightAABB LightManager::computeMoveAffectedAABB(const glm::vec3& old_pos, const glm::vec3& new_pos, float intensity) const {
    LightAABB old_aabb = computeAffectedAABB(old_pos, intensity);
    LightAABB new_aabb = computeAffectedAABB(new_pos, intensity);

    LightAABB merged;
    merged.min = glm::min(old_aabb.min, new_aabb.min);
    merged.max = glm::max(old_aabb.max, new_aabb.max);
    return merged;
}
