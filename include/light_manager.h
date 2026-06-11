#pragma once
#include <vector>
#include <unordered_map>
#include <glm/glm.hpp>

enum class LightChangeType {
    ADDED,
    REMOVED,
    MOVED,
    INTENSITY_CHANGED,
    COLOR_CHANGED
};

struct PointLight {
    int id;
    glm::vec3 position;
    glm::vec3 color;
    float intensity;
    bool enabled;
};

struct LightChange {
    int light_id;
    glm::vec3 old_position;
    glm::vec3 new_position;
    LightChangeType change_type;
};

struct LightAABB {
    glm::vec3 min;
    glm::vec3 max;
};

class LightManager {
public:
    LightManager() = default;
    ~LightManager() = default;

    int addLight(const glm::vec3& position, const glm::vec3& color, float intensity);
    bool removeLight(int id);
    bool moveLight(int id, const glm::vec3& new_position);
    bool setLightIntensity(int id, float intensity);
    bool setLightColor(int id, const glm::vec3& color);
    bool setLightEnabled(int id, bool enabled);

    const PointLight* getLight(int id) const;
    const std::vector<PointLight>& getAllLights() const { return lights_; }

    uint64_t getSerialNumber() const { return serial_number_; }
    bool hasChangesSince(uint64_t serial) const { return serial_number_ > serial; }
    std::vector<LightChange> getChangesSince(uint64_t serial) const;

    LightAABB computeAffectedAABB(const glm::vec3& position, float intensity) const;
    LightAABB computeMoveAffectedAABB(const glm::vec3& old_pos, const glm::vec3& new_pos, float intensity) const;

    float getAttenuationFactor() const { return attenuation_factor_; }
    void setAttenuationFactor(float factor) { attenuation_factor_ = factor; }

    void clearChanges() { changes_.clear(); }

private:
    float computeInfluenceRadius(float intensity) const;

    std::vector<PointLight> lights_;
    std::unordered_map<int, size_t> light_index_map_;
    std::vector<LightChange> changes_;
    uint64_t serial_number_ = 0;
    int next_light_id_ = 1;
    float attenuation_factor_ = 2.0f;
};
