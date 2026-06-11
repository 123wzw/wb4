#pragma once
#include <string>
#include <memory>
#include <vector>
#include <glm/glm.hpp>

class IrradianceRenderer {
public:
    IrradianceRenderer(int width, int height);
    ~IrradianceRenderer();

    bool init();
    void render(const glm::mat4& view, const glm::mat4& proj);
    
    void loadSHCoefficients(const std::vector<std::vector<glm::vec3>>& coeffs,
                            int res_x, int res_y, int res_z,
                            const glm::vec3& min, const glm::vec3& max);
    
    void setSHVolumeTexture(unsigned int texture_id);

    void resize(int width, int height);
    void setCameraPosition(const glm::vec3& pos) { camera_pos_ = pos; }

    unsigned int getProgram() const { return program_; }

private:
    bool createShaders();
    bool createGeometry();
    bool createSHTexture();
    
    void uploadSHCoefficients();

    int width_;
    int height_;
    
    unsigned int program_;
    unsigned int vao_;
    unsigned int vbo_;
    
    unsigned int sh_texture_;
    int sh_res_x_;
    int sh_res_y_;
    int sh_res_z_;
    glm::vec3 sh_min_;
    glm::vec3 sh_max_;
    std::vector<std::vector<glm::vec3>> sh_coeffs_;
    
    glm::vec3 camera_pos_;

    static const char* vertex_shader_;
    static const char* fragment_shader_;
};
