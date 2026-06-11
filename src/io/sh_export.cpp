#include "sh_export.h"
#include <fstream>
#include <cstring>
#include <iostream>

bool SHExport::saveSHVolume(const SHVolumeGrid& grid, const std::string& filepath) {
    std::ofstream file(filepath, std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        std::cerr << "Failed to open file for writing: " << filepath << std::endl;
        return false;
    }

    SHHeader header;
    header.magic = MAGIC;
    header.version = VERSION;
    header.order = SH_ORDER;
    header.res_x = static_cast<uint32_t>(grid.resolution_x);
    header.res_y = static_cast<uint32_t>(grid.resolution_y);
    header.res_z = static_cast<uint32_t>(grid.resolution_z);
    header.min_x = grid.min.x;
    header.min_y = grid.min.y;
    header.min_z = grid.min.z;
    header.max_x = grid.max.x;
    header.max_y = grid.max.y;
    header.max_z = grid.max.z;
    header.total_coeffs = static_cast<uint64_t>(grid.coeffs.size()) * SH_COEFF_COUNT;

    file.write(reinterpret_cast<const char*>(&header), sizeof(SHHeader));
    if (!file.good()) {
        std::cerr << "Failed to write SH header" << std::endl;
        return false;
    }

    size_t voxel_count = grid.resolution_x * grid.resolution_y * grid.resolution_z;
    for (size_t i = 0; i < voxel_count; ++i) {
        for (int c = 0; c < SH_COEFF_COUNT; ++c) {
            float rgb[3] = {
                grid.coeffs[i][c].r,
                grid.coeffs[i][c].g,
                grid.coeffs[i][c].b
            };
            file.write(reinterpret_cast<const char*>(rgb), sizeof(float) * 3);
        }
    }

    file.close();
    return file.good();
}

bool SHExport::saveSHVolumeStreamed(
    const SHVolumeGrid& grid,
    const std::string& filepath,
    std::function<void(const uint8_t*, size_t)> chunk_callback
) {
    SHHeader header;
    header.magic = MAGIC;
    header.version = VERSION;
    header.order = SH_ORDER;
    header.res_x = static_cast<uint32_t>(grid.resolution_x);
    header.res_y = static_cast<uint32_t>(grid.resolution_y);
    header.res_z = static_cast<uint32_t>(grid.resolution_z);
    header.min_x = grid.min.x;
    header.min_y = grid.min.y;
    header.min_z = grid.min.z;
    header.max_x = grid.max.x;
    header.max_y = grid.max.y;
    header.max_z = grid.max.z;
    header.total_coeffs = static_cast<uint64_t>(grid.coeffs.size()) * SH_COEFF_COUNT;

    chunk_callback(reinterpret_cast<const uint8_t*>(&header), sizeof(SHHeader));

    const size_t CHUNK_SIZE = 64 * 1024;
    std::vector<uint8_t> buffer(CHUNK_SIZE);
    size_t buffer_pos = 0;

    auto flushBuffer = [&]() {
        if (buffer_pos > 0) {
            chunk_callback(buffer.data(), buffer_pos);
            buffer_pos = 0;
        }
    };

    size_t voxel_count = grid.resolution_x * grid.resolution_y * grid.resolution_z;
    for (size_t i = 0; i < voxel_count; ++i) {
        for (int c = 0; c < SH_COEFF_COUNT; ++c) {
            float rgb[3] = {
                grid.coeffs[i][c].r,
                grid.coeffs[i][c].g,
                grid.coeffs[i][c].b
            };
            size_t data_size = sizeof(float) * 3;

            if (buffer_pos + data_size > CHUNK_SIZE) {
                flushBuffer();
            }

            std::memcpy(buffer.data() + buffer_pos, rgb, data_size);
            buffer_pos += data_size;
        }
    }

    flushBuffer();
    return true;
}

bool SHExport::loadSHVolume(const std::string& filepath, SHVolumeGrid*& grid) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open file for reading: " << filepath << std::endl;
        return false;
    }

    SHHeader header;
    file.read(reinterpret_cast<char*>(&header), sizeof(SHHeader));
    if (!file.good()) {
        std::cerr << "Failed to read SH header" << std::endl;
        return false;
    }

    if (header.magic != MAGIC) {
        std::cerr << "Invalid SH file magic number" << std::endl;
        return false;
    }

    if (header.version != VERSION) {
        std::cerr << "Unsupported SH file version: " << header.version << std::endl;
        return false;
    }

    glm::vec3 min(header.min_x, header.min_y, header.min_z);
    glm::vec3 max(header.max_x, header.max_y, header.max_z);
    grid = new SHVolumeGrid(
        static_cast<int>(header.res_x),
        static_cast<int>(header.res_y),
        static_cast<int>(header.res_z),
        min, max
    );

    size_t voxel_count = header.res_x * header.res_y * header.res_z;
    for (size_t i = 0; i < voxel_count; ++i) {
        for (int c = 0; c < SH_COEFF_COUNT; ++c) {
            float rgb[3];
            file.read(reinterpret_cast<char*>(rgb), sizeof(float) * 3);
            if (!file.good()) {
                std::cerr << "Failed to read SH coefficient data" << std::endl;
                delete grid;
                grid = nullptr;
                return false;
            }
            grid->coeffs[i][c] = glm::vec3(rgb[0], rgb[1], rgb[2]);
        }
    }

    file.close();
    return true;
}
