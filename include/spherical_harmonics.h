#pragma once
#include <vector>
#include <glm/glm.hpp>

#define SH_ORDER 4
#define SH_COEFF_COUNT (SH_ORDER * SH_ORDER)

class SphericalHarmonics {
public:
    static float evalSH(int l, int m, const glm::vec3& dir);
    static void evalSHBasis(const glm::vec3& dir, std::vector<float>& basis);
    
    static void projectDirectionalLight(
        const glm::vec3& direction,
        const glm::vec3& color,
        std::vector<glm::vec3>& coeffs
    );

    static void projectHemisphere(
        const std::vector<std::pair<glm::vec3, glm::vec3>>& samples,
        std::vector<glm::vec3>& coeffs
    );

    static glm::vec3 reconstruct(const std::vector<glm::vec3>& coeffs, const glm::vec3& dir);

    static void convolveCosine(const std::vector<glm::vec3>& input, std::vector<glm::vec3>& output);
    
    static void applyHannWindow(std::vector<glm::vec3>& coeffs);
    static void applyLanczosWindow(std::vector<glm::vec3>& coeffs, float smoothing = 1.0f);
    
    static int coeffCount() { return SH_COEFF_COUNT; }

private:
    static float factorial(int n);
    static float doubleFactorial(int n);
    static float K(int l, int m);
};

struct SHVolumeGrid {
    int resolution_x;
    int resolution_y;
    int resolution_z;
    glm::vec3 min;
    glm::vec3 max;
    std::vector<std::vector<glm::vec3>> coeffs;

    SHVolumeGrid(int rx, int ry, int rz, const glm::vec3& mn, const glm::vec3& mx)
        : resolution_x(rx), resolution_y(ry), resolution_z(rz), min(mn), max(mx) {
        coeffs.resize(rx * ry * rz, std::vector<glm::vec3>(SH_COEFF_COUNT, glm::vec3(0.0f)));
    }

    int getIndex(int x, int y, int z) const {
        return z * resolution_x * resolution_y + y * resolution_x + x;
    }

    const std::vector<glm::vec3>& getCoeffs(int x, int y, int z) const {
        return coeffs[getIndex(x, y, z)];
    }

    std::vector<glm::vec3>& getCoeffs(int x, int y, int z) {
        return coeffs[getIndex(x, y, z)];
    }

    size_t totalSize() const { return coeffs.size() * SH_COEFF_COUNT * 3 * sizeof(float); }
};
