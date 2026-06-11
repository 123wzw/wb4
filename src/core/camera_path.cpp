#include "camera_path.h"
#include <algorithm>
#include <fstream>
#include <cmath>
#include <numeric>
#include <iostream>
#include <glm/gtc/matrix_transform.hpp>

void CameraPath::addWaypoint(const CameraWaypoint& wp) {
    waypoints_.push_back(wp);
    needs_sort_ = true;
    arc_length_dirty_ = true;
}

void CameraPath::removeWaypoint(int index) {
    if (index < 0 || index >= static_cast<int>(waypoints_.size())) return;
    waypoints_.erase(waypoints_.begin() + index);
    arc_length_dirty_ = true;
}

void CameraPath::insertWaypoint(int index, const CameraWaypoint& wp) {
    if (index < 0) index = 0;
    if (index > static_cast<int>(waypoints_.size())) index = static_cast<int>(waypoints_.size());
    waypoints_.insert(waypoints_.begin() + index, wp);
    needs_sort_ = true;
    arc_length_dirty_ = true;
}

const CameraWaypoint& CameraPath::getWaypoint(int index) const {
    return waypoints_.at(index);
}

void CameraPath::ensureSorted() {
    if (!needs_sort_) return;
    std::sort(waypoints_.begin(), waypoints_.end(),
        [](const CameraWaypoint& a, const CameraWaypoint& b) {
            return a.timestamp < b.timestamp;
        });
    needs_sort_ = false;
}

float CameraPath::getDuration() const {
    if (waypoints_.size() < 2) return 0.0f;
    const_cast<CameraPath*>(this)->ensureSorted();
    return waypoints_.back().timestamp - waypoints_.front().timestamp;
}

glm::vec3 CameraPath::catmullRomInterpolate(
    const glm::vec3& p0, const glm::vec3& p1,
    const glm::vec3& p2, const glm::vec3& p3,
    float t) const
{
    float t2 = t * t;
    float t3 = t2 * t;

    glm::vec3 m0 = (p2 - p0) * 0.5f;
    glm::vec3 m1 = (p3 - p1) * 0.5f;

    glm::vec3 a = 2.0f * p1 - 2.0f * p2 + m0 + m1;
    glm::vec3 b = -3.0f * p1 + 3.0f * p2 - 2.0f * m0 - m1;
    glm::vec3 c = m0;
    glm::vec3 d = p1;

    return a * t3 + b * t2 + c * t + d;
}

glm::quat CameraPath::quaternionFromLookAt(
    const glm::vec3& forward, const glm::vec3& up) const
{
    glm::vec3 f = glm::normalize(forward);
    glm::vec3 u = glm::normalize(up);
    glm::vec3 r = glm::normalize(glm::cross(f, u));
    u = glm::cross(r, f);

    glm::mat3 rot(r, u, -f);
    return glm::quat_cast(rot);
}

glm::quat CameraPath::slerpOrientation(int segment, float local_t) const {
    int n = static_cast<int>(waypoints_.size());

    auto getWaypointWrap = [&](int idx) -> const CameraWaypoint& {
        if (loop_) {
            return waypoints_[(idx % n + n) % n];
        }
        return waypoints_[std::clamp(idx, 0, n - 1)];
    };

    const auto& wp0 = getWaypointWrap(segment);
    const auto& wp1 = getWaypointWrap(segment + 1);

    glm::vec3 fwd0 = glm::normalize(wp1.position - wp0.position);
    glm::vec3 fwd1 = fwd0;

    if (segment + 2 < n || loop_) {
        const auto& wp2 = getWaypointWrap(segment + 2);
        fwd0 = glm::normalize(wp1.position - wp0.position);
        fwd1 = glm::normalize(wp2.position - wp1.position);
    }

    glm::vec3 up0 = wp0.up;
    glm::vec3 up1 = wp1.up;

    glm::quat q0 = quaternionFromLookAt(fwd0, up0);
    glm::quat q1 = quaternionFromLookAt(fwd1, up1);

    if (glm::dot(q0, q1) < 0.0f) {
        q1 = -q1;
    }

    return glm::slerp(q0, q1, local_t);
}

void CameraPath::buildArcLengthTable() {
    if (waypoints_.size() < 2) {
        arc_length_table_.clear();
        total_arc_length_ = 0.0f;
        arc_length_dirty_ = false;
        return;
    }

    arc_length_table_.clear();
    arc_length_table_.reserve(ARC_LENGTH_SAMPLES * (waypoints_.size() - 1) + 1);

    float duration = getDuration();
    if (duration <= 0.0f) {
        arc_length_dirty_ = false;
        return;
    }

    float dt = duration / (ARC_LENGTH_SAMPLES * (waypoints_.size() - 1));

    float arc_len = 0.0f;
    glm::vec3 prev_pos = getCameraAtTime(0.0f).position;

    arc_length_table_.push_back({0.0f, 0.0f});

    int steps = ARC_LENGTH_SAMPLES * static_cast<int>(waypoints_.size() - 1);
    for (int i = 1; i <= steps; ++i) {
        float t = static_cast<float>(i) * dt;
        if (t > duration) t = duration;

        glm::vec3 pos = getCameraAtTime(t).position;
        arc_len += glm::length(pos - prev_pos);
        arc_length_table_.push_back({t, arc_len});
        prev_pos = pos;
    }

    total_arc_length_ = arc_len;
    arc_length_dirty_ = false;
}

float CameraPath::arcLengthToTime(float s) const {
    if (arc_length_table_.empty() || total_arc_length_ <= 0.0f) return 0.0f;

    s = std::clamp(s, 0.0f, total_arc_length_);

    auto it = std::lower_bound(arc_length_table_.begin(), arc_length_table_.end(), s,
        [](const ArcLengthEntry& entry, float val) {
            return entry.arc_length < val;
        });

    if (it == arc_length_table_.end()) {
        return arc_length_table_.back().time;
    }
    if (it == arc_length_table_.begin()) {
        return 0.0f;
    }

    auto prev = it - 1;
    float seg_len = it->arc_length - prev->arc_length;
    float frac = (seg_len > 1e-6f) ? (s - prev->arc_length) / seg_len : 0.0f;

    return prev->time + frac * (it->time - prev->time);
}

InterpolatedCamera CameraPath::getCameraAtTime(float t) const {
    InterpolatedCamera result = {};

    if (waypoints_.empty()) {
        result.position = glm::vec3(0.0f, 0.0f, 5.0f);
        result.target = glm::vec3(0.0f);
        result.up = glm::vec3(0.0f, 1.0f, 0.0f);
        result.fov = 60.0f;
        return result;
    }

    if (waypoints_.size() == 1) {
        result.position = waypoints_[0].position;
        result.target = waypoints_[0].target;
        result.up = waypoints_[0].up;
        result.fov = waypoints_[0].fov;
        return result;
    }

    const_cast<CameraPath*>(this)->ensureSorted();

    float duration = getDuration();
    if (loop_ && duration > 0.0f) {
        t = t - std::floor(t / duration) * duration;
    } else {
        t = std::clamp(t, waypoints_.front().timestamp, waypoints_.back().timestamp);
    }

    if (uniform_speed_ && duration > 0.0f) {
        if (arc_length_dirty_) {
            const_cast<CameraPath*>(this)->buildArcLengthTable();
        }
        float normalized = t / duration;
        float s = normalized * total_arc_length_;
        t = arcLengthToTime(s);
    }

    int n = static_cast<int>(waypoints_.size());

    int segment = 0;
    for (int i = 0; i < n - 1; ++i) {
        if (t >= waypoints_[i].timestamp && t <= waypoints_[i + 1].timestamp) {
            segment = i;
            break;
        }
        if (i == n - 2) segment = i;
    }

    float seg_start = waypoints_[segment].timestamp;
    float seg_end = waypoints_[segment + 1].timestamp;
    float seg_duration = seg_end - seg_start;

    float local_t = (seg_duration > 1e-6f) ? (t - seg_start) / seg_duration : 0.0f;
    local_t = std::clamp(local_t, 0.0f, 1.0f);

    auto getWP = [&](int idx) -> glm::vec3 {
        if (loop_) {
            int wrapped = (idx % n + n) % n;
            return waypoints_[wrapped].position;
        }
        int clamped = std::clamp(idx, 0, n - 1);
        return waypoints_[clamped].position;
    };

    glm::vec3 p0 = getWP(segment - 1);
    glm::vec3 p1 = getWP(segment);
    glm::vec3 p2 = getWP(segment + 1);
    glm::vec3 p3 = getWP(segment + 2);

    result.position = catmullRomInterpolate(p0, p1, p2, p3, local_t);

    glm::quat q = slerpOrientation(segment, local_t);
    glm::vec3 forward = q * glm::vec3(0.0f, 0.0f, -1.0f);
    result.up = q * glm::vec3(0.0f, 1.0f, 0.0f);
    result.target = result.position + forward;

    float fov0 = waypoints_[std::clamp(segment, 0, n - 1)].fov;
    float fov1 = waypoints_[std::clamp(segment + 1, 0, n - 1)].fov;
    result.fov = fov0 + (fov1 - fov0) * local_t;

    return result;
}

bool CameraPath::loadFromJSON(const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "Failed to open camera path file: " << filepath << std::endl;
        return false;
    }

    std::string content((std::istreambuf_iterator<char>(file)),
                         std::istreambuf_iterator<char>());
    file.close();

    waypoints_.clear();

    size_t pos = 0;

    auto skipWhitespace = [&]() {
        while (pos < content.size() && (content[pos] == ' ' || content[pos] == '\n' ||
               content[pos] == '\r' || content[pos] == '\t')) pos++;
    };

    auto expectChar = [&](char c) -> bool {
        skipWhitespace();
        if (pos < content.size() && content[pos] == c) { pos++; return true; }
        return false;
    };

    auto parseNumber = [&]() -> float {
        skipWhitespace();
        size_t start = pos;
        if (pos < content.size() && (content[pos] == '-' || content[pos] == '+')) pos++;
        while (pos < content.size() && (std::isdigit(content[pos]) || content[pos] == '.' ||
               content[pos] == 'e' || content[pos] == 'E' || content[pos] == '+' || content[pos] == '-')) pos++;
        return std::stof(content.substr(start, pos - start));
    };

    auto parseString = [&]() -> std::string {
        skipWhitespace();
        if (content[pos] != '"') return "";
        pos++;
        size_t start = pos;
        while (pos < content.size() && content[pos] != '"') pos++;
        std::string result = content.substr(start, pos - start);
        pos++;
        return result;
    };

    auto parseVec3 = [&]() -> glm::vec3 {
        glm::vec3 v;
        expectChar('[');
        v.x = parseNumber(); expectChar(',');
        v.y = parseNumber(); expectChar(',');
        v.z = parseNumber(); expectChar(']');
        return v;
    };

    skipWhitespace();
    expectChar('{');
    skipWhitespace();

    auto parseKey = [&]() -> std::string {
        skipWhitespace();
        std::string key = parseString();
        skipWhitespace();
        expectChar(':');
        return key;
    };

    while (pos < content.size()) {
        skipWhitespace();
        if (content[pos] == '}') break;

        std::string key = parseKey();

        if (key == "loop") {
            skipWhitespace();
            if (content.substr(pos, 4) == "true") { loop_ = true; pos += 4; }
            else if (content.substr(pos, 5) == "false") { loop_ = false; pos += 5; }
        } else if (key == "waypoints") {
            skipWhitespace();
            expectChar('[');
            while (pos < content.size()) {
                skipWhitespace();
                if (content[pos] == ']') { pos++; break; }
                if (content[pos] == ',') { pos++; continue; }

                CameraWaypoint wp;
                expectChar('{');
                while (pos < content.size()) {
                    skipWhitespace();
                    if (content[pos] == '}') { pos++; break; }
                    if (content[pos] == ',') { pos++; continue; }

                    std::string wp_key = parseKey();
                    if (wp_key == "position") wp.position = parseVec3();
                    else if (wp_key == "target") wp.target = parseVec3();
                    else if (wp_key == "up") wp.up = parseVec3();
                    else if (wp_key == "timestamp") wp.timestamp = parseNumber();
                    else if (wp_key == "fov") wp.fov = parseNumber();
                    else {
                        skipWhitespace();
                        if (content[pos] == '[') {
                            int depth = 1; pos++;
                            while (pos < content.size() && depth > 0) {
                                if (content[pos] == '[') depth++;
                                else if (content[pos] == ']') depth--;
                                pos++;
                            }
                        } else if (content[pos] == '"') {
                            parseString();
                        } else if (content[pos] == '{') {
                            int depth = 1; pos++;
                            while (pos < content.size() && depth > 0) {
                                if (content[pos] == '{') depth++;
                                else if (content[pos] == '}') depth--;
                                pos++;
                            }
                        } else {
                            while (pos < content.size() && content[pos] != ',' &&
                                   content[pos] != '}') pos++;
                        }
                    }
                }
                waypoints_.push_back(wp);
            }
        }

        skipWhitespace();
        if (pos < content.size() && content[pos] == ',') pos++;
    }

    arc_length_dirty_ = true;
    return !waypoints_.empty();
}

bool CameraPath::exportToJSON(const std::string& filepath) const {
    std::ofstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "Failed to create camera path file: " << filepath << std::endl;
        return false;
    }

    file << "{\n";
    file << "  \"loop\": " << (loop_ ? "true" : "false") << ",\n";
    file << "  \"waypoints\": [\n";

    for (size_t i = 0; i < waypoints_.size(); ++i) {
        const auto& wp = waypoints_[i];
        file << "    {\n";
        file << "      \"position\": [" << wp.position.x << ", " << wp.position.y << ", " << wp.position.z << "],\n";
        file << "      \"target\": [" << wp.target.x << ", " << wp.target.y << ", " << wp.target.z << "],\n";
        file << "      \"up\": [" << wp.up.x << ", " << wp.up.y << ", " << wp.up.z << "],\n";
        file << "      \"timestamp\": " << wp.timestamp << ",\n";
        file << "      \"fov\": " << wp.fov << "\n";
        file << "    }";
        if (i + 1 < waypoints_.size()) file << ",";
        file << "\n";
    }

    file << "  ]\n";
    file << "}\n";

    file.close();
    return true;
}

void CameraPath::clear() {
    waypoints_.clear();
    arc_length_dirty_ = true;
    arc_length_table_.clear();
    total_arc_length_ = 0.0f;
}
