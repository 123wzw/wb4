#include "spherical_harmonics.h"
#include <cmath>
#include <glm/gtc/constants.hpp>

namespace {
    float phi(const glm::vec3& dir) {
        float p = std::atan2(dir.y, dir.x);
        return p < 0 ? p + 2.0f * glm::pi<float>() : p;
    }

    float legendreP(int l, int m, float x) {
        if (m > l) return 0.0f;
        if (m < 0) {
            float sign = (m % 2 == 0) ? 1.0f : -1.0f;
            float fact = 1.0f;
            for (int i = l - m + 1; i <= l + m; ++i) fact *= static_cast<float>(i);
            return sign * legendreP(l, -m, x) / fact;
        }

        float pmm = 1.0f;
        if (m > 0) {
            float somx2 = std::sqrt((1.0f - x) * (1.0f + x));
            float fact = 1.0f;
            for (int i = 1; i <= m; ++i) {
                pmm *= (-fact) * somx2;
                fact += 2.0f;
            }
        }
        if (l == m) return pmm;

        float pmmp1 = x * (2.0f * m + 1.0f) * pmm;
        if (l == m + 1) return pmmp1;

        float pll = 0.0f;
        for (int ll = m + 2; ll <= l; ++ll) {
            pll = ((2.0f * ll - 1.0f) * x * pmmp1 - (ll + m - 1.0f) * pmm) / (ll - m);
            pmm = pmmp1;
            pmmp1 = pll;
        }
        return pll;
    }
}

float SphericalHarmonics::factorial(int n) {
    if (n <= 1) return 1.0f;
    float result = 1.0f;
    for (int i = 2; i <= n; ++i) {
        result *= static_cast<float>(i);
    }
    return result;
}

float SphericalHarmonics::doubleFactorial(int n) {
    if (n <= 1) return 1.0f;
    float result = 1.0f;
    for (int i = n; i > 1; i -= 2) {
        result *= static_cast<float>(i);
    }
    return result;
}

float SphericalHarmonics::K(int l, int m) {
    float temp = ((2.0f * l + 1.0f) * factorial(l - std::abs(m))) /
                 (4.0f * glm::pi<float>() * factorial(l + std::abs(m)));
    return std::sqrt(temp);
}

float SphericalHarmonics::evalSH(int l, int m, const glm::vec3& dir) {
    float x = dir.x;
    float y = dir.y;
    float z = dir.z;

    if (m == 0) {
        return K(l, 0) * legendreP(l, 0, z);
    } else if (m > 0) {
        return std::sqrt(2.0f) * K(l, m) * cosf(static_cast<float>(m) * phi(dir)) * legendreP(l, m, z);
    } else {
        return std::sqrt(2.0f) * K(l, -m) * sinf(static_cast<float>(-m) * phi(dir)) * legendreP(l, -m, z);
    }
}

void SphericalHarmonics::evalSHBasis(const glm::vec3& dir, std::vector<float>& basis) {
    basis.resize(SH_COEFF_COUNT);
    int idx = 0;
    for (int l = 0; l < SH_ORDER; ++l) {
        for (int m = -l; m <= l; ++m) {
            basis[idx] = evalSH(l, m, dir);
            idx++;
        }
    }
}

void SphericalHarmonics::projectDirectionalLight(
    const glm::vec3& direction,
    const glm::vec3& color,
    std::vector<glm::vec3>& coeffs
) {
    coeffs.resize(SH_COEFF_COUNT);
    std::vector<float> basis;
    evalSHBasis(direction, basis);
    
    for (int i = 0; i < SH_COEFF_COUNT; ++i) {
        coeffs[i] = color * basis[i];
    }
}

void SphericalHarmonics::projectHemisphere(
    const std::vector<std::pair<glm::vec3, glm::vec3>>& samples,
    std::vector<glm::vec3>& coeffs
) {
    coeffs.assign(SH_COEFF_COUNT, glm::vec3(0.0f));
    
    if (samples.empty()) return;

    std::vector<float> basis(SH_COEFF_COUNT);
    
    for (const auto& sample : samples) {
        const glm::vec3& dir = sample.first;
        const glm::vec3& color = sample.second;
        
        evalSHBasis(dir, basis);
        
        for (int i = 0; i < SH_COEFF_COUNT; ++i) {
            coeffs[i] += color * basis[i];
        }
    }
    
    float weight = 4.0f * glm::pi<float>() / static_cast<float>(samples.size());
    for (int i = 0; i < SH_COEFF_COUNT; ++i) {
        coeffs[i] *= weight;
    }
}

glm::vec3 SphericalHarmonics::reconstruct(const std::vector<glm::vec3>& coeffs, const glm::vec3& dir) {
    std::vector<float> basis;
    evalSHBasis(dir, basis);
    
    glm::vec3 result(0.0f);
    for (int i = 0; i < SH_COEFF_COUNT; ++i) {
        result += coeffs[i] * basis[i];
    }
    return result;
}

void SphericalHarmonics::convolveCosine(const std::vector<glm::vec3>& input, std::vector<glm::vec3>& output) {
    output.resize(SH_COEFF_COUNT);
    
    static const float A[SH_ORDER] = {
        glm::pi<float>(),
        2.0f * glm::pi<float>() / 3.0f,
        glm::pi<float>() / 4.0f,
        0.0f
    };
    
    int idx = 0;
    for (int l = 0; l < SH_ORDER; ++l) {
        for (int m = -l; m <= l; ++m) {
            output[idx] = input[idx] * A[l];
            idx++;
        }
    }
}

void SphericalHarmonics::applyHannWindow(std::vector<glm::vec3>& coeffs) {
    int idx = 0;
    for (int l = 0; l < SH_ORDER; ++l) {
        float window = 0.5f * (1.0f + std::cos(glm::pi<float>() * static_cast<float>(l) / static_cast<float>(SH_ORDER - 1)));
        for (int m = -l; m <= l; ++m) {
            coeffs[idx] *= window;
            idx++;
        }
    }
}

void SphericalHarmonics::applyLanczosWindow(std::vector<glm::vec3>& coeffs, float smoothing) {
    int idx = 0;
    for (int l = 0; l < SH_ORDER; ++l) {
        float x = static_cast<float>(l) * smoothing / static_cast<float>(SH_ORDER);
        float window = 1.0f;
        if (l > 0) {
            float pix = glm::pi<float>() * x;
            window = std::sin(pix) / pix;
        }
        for (int m = -l; m <= l; ++m) {
            coeffs[idx] *= window;
            idx++;
        }
    }
}
