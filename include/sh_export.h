#pragma once
#include "spherical_harmonics.h"
#include <string>
#include <vector>
#include <glm/glm.hpp>

class SHExport {
public:
    static bool saveSHVolume(
        const SHVolumeGrid& grid,
        const std::string& filepath
    );

    static bool saveSHVolumeStreamed(
        const SHVolumeGrid& grid,
        const std::string& filepath,
        std::function<void(const uint8_t*, size_t)> chunk_callback
    );

    static bool loadSHVolume(
        const std::string& filepath,
        SHVolumeGrid*& grid
    );

    struct SHHeader {
        uint32_t magic;
        uint32_t version;
        uint32_t order;
        uint32_t res_x;
        uint32_t res_y;
        uint32_t res_z;
        float min_x, min_y, min_z;
        float max_x, max_y, max_z;
        uint64_t total_coeffs;
    };

    static constexpr uint32_t MAGIC = 0x53484C46;
    static constexpr uint32_t VERSION = 1;
};
