#pragma once
#include <vector>
#include <glm/glm.hpp>

enum PhotonType {
    PHOTON_DIFFUSE = 0,
    PHOTON_SPECULAR = 1,
    PHOTON_TRANSMISSION = 2,
    PHOTON_VOLUME = 3,
    PHOTON_CAUSTIC = 4
};

struct Photon {
    glm::vec3 position;
    glm::vec3 power;
    glm::vec3 direction;
    int type;
    int bounces;
    float eta;
};

struct PhotonKDNode {
    Photon photon;
    int axis;
    int left;
    int right;
};

class PhotonMap {
public:
    PhotonMap() = default;
    ~PhotonMap() = default;

    void build(const std::vector<Photon>& photons);
    
    void nearestNeighbors(
        const glm::vec3& pos,
        int k,
        std::vector<Photon>& result,
        float max_dist = 1.0f
    ) const;

    size_t size() const { return photons_.size(); }
    const std::vector<Photon>& getPhotons() const { return photons_; }

private:
    int buildKDTree(int start, int end, int depth);
    void nearestRecursive(
        int node_idx,
        const glm::vec3& pos,
        int k,
        std::vector<std::pair<float, int>>& heap,
        float& max_dist_sq
    ) const;

    std::vector<PhotonKDNode> nodes_;
    std::vector<Photon> photons_;
    std::vector<int> indices_;
};
