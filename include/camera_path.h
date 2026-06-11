#pragma once
#include <vector>
#include <string>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

struct CameraWaypoint {
    glm::vec3 position = glm::vec3(0.0f);
    glm::vec3 target = glm::vec3(0.0f, 0.0f, -1.0f);
    glm::vec3 up = glm::vec3(0.0f, 1.0f, 0.0f);
    float timestamp = 0.0f;
    float fov = 60.0f;
};

struct InterpolatedCamera {
    glm::vec3 position;
    glm::vec3 target;
    glm::vec3 up;
    float fov;
};

class CameraPath {
public:
    CameraPath() = default;
    ~CameraPath() = default;

    void addWaypoint(const CameraWaypoint& wp);
    void removeWaypoint(int index);
    void insertWaypoint(int index, const CameraWaypoint& wp);

    const CameraWaypoint& getWaypoint(int index) const;
    int getWaypointCount() const { return static_cast<int>(waypoints_.size()); }

    InterpolatedCamera getCameraAtTime(float t) const;
    float getDuration() const;

    void setLoop(bool loop) { loop_ = loop; }
    bool isLoop() const { return loop_; }

    void setUniformSpeed(bool uniform) { uniform_speed_ = uniform; }
    bool isUniformSpeed() const { return uniform_speed_; }

    bool loadFromJSON(const std::string& filepath);
    bool exportToJSON(const std::string& filepath) const;

    void clear();

private:
    glm::vec3 catmullRomInterpolate(
        const glm::vec3& p0, const glm::vec3& p1,
        const glm::vec3& p2, const glm::vec3& p3,
        float t) const;

    glm::quat quaternionFromLookAt(
        const glm::vec3& forward, const glm::vec3& up) const;

    glm::quat slerpOrientation(int segment, float local_t) const;

    void ensureSorted();

    void buildArcLengthTable();
    float arcLengthToTime(float s) const;

    std::vector<CameraWaypoint> waypoints_;
    bool loop_ = false;
    bool uniform_speed_ = true;
    bool needs_sort_ = false;

    struct ArcLengthEntry {
        float time;
        float arc_length;
    };
    mutable std::vector<ArcLengthEntry> arc_length_table_;
    mutable bool arc_length_dirty_ = true;
    mutable float total_arc_length_ = 0.0f;

    static constexpr int ARC_LENGTH_SAMPLES = 200;
};
