#include "irradiance_renderer.h"
#include <iostream>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <GL/glew.h>
#include <GLFW/glfw3.h>

const char* IrradianceRenderer::vertex_shader_ = R"(
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vTexCoord;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = mat3(transpose(inverse(uModel))) * aNormal;
    vTexCoord = aTexCoord;
    gl_Position = uProj * uView * worldPos;
}
)";

const char* IrradianceRenderer::fragment_shader_ = R"(
#version 330 core
out vec4 FragColor;

in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vTexCoord;

uniform sampler3D uSHTexture;
uniform vec3 uSHMin;
uniform vec3 uSHMax;
uniform int uSHResX;
uniform int uSHResY;
uniform int uSHResZ;
uniform vec3 uCameraPos;

const int SH_ORDER = 4;
const int SH_COEFFS = 16;

float evalLegendre(int l, int m, float x) {
    if (m > l) return 0.0;
    if (m < 0) {
        float sign = (m % 2 == 0) ? 1.0 : -1.0;
        float fact = 1.0;
        for (int i = l - m + 1; i <= l + m; ++i) fact *= float(i);
        return sign * evalLegendre(l, -m, x) / fact;
    }

    float pmm = 1.0;
    if (m > 0) {
        float somx2 = sqrt((1.0 - x) * (1.0 + x));
        float fact = 1.0;
        for (int i = 1; i <= m; ++i) {
            pmm *= (-fact) * somx2;
            fact += 2.0;
        }
    }
    if (l == m) return pmm;

    float pmmp1 = x * (2.0 * float(m) + 1.0) * pmm;
    if (l == m + 1) return pmmp1;

    float pll = 0.0;
    for (int ll = m + 2; ll <= l; ++ll) {
        pll = ((2.0 * float(ll) - 1.0) * x * pmmp1 - (float(ll) + float(m) - 1.0) * pmm) / (float(ll) - float(m));
        pmm = pmmp1;
        pmmp1 = pll;
    }
    return pll;
}

float factorial(int n) {
    float result = 1.0;
    for (int i = 2; i <= n; ++i) result *= float(i);
    return result;
}

float K_factor(int l, int m) {
    float temp = ((2.0 * float(l) + 1.0) * factorial(l - abs(m))) /
                 (4.0 * 3.14159265359 * factorial(l + abs(m)));
    return sqrt(temp);
}

float evalSH(int l, int m, vec3 dir) {
    float z = dir.z;
    if (m == 0) {
        return K_factor(l, 0) * evalLegendre(l, 0, z);
    } else if (m > 0) {
        float phi_val = atan(dir.y, dir.x);
        return sqrt(2.0) * K_factor(l, m) * cos(float(m) * phi_val) * evalLegendre(l, m, z);
    } else {
        float phi_val = atan(dir.y, dir.x);
        return sqrt(2.0) * K_factor(l, -m) * sin(float(-m) * phi_val) * evalLegendre(l, -m, z);
    }
}

vec3 sampleSHCoeffs(vec3 worldPos, int coeffIdx) {
    vec3 uvw = (worldPos - uSHMin) / (uSHMax - uSHMin);
    uvw = clamp(uvw, vec3(0.0), vec3(1.0));
    
    float zSlice = float(coeffIdx) / float(SH_COEFFS);
    vec3 texCoord = vec3(uvw.xy, zSlice * 0.5 + 0.5 / float(SH_COEFFS));
    
    return texture(uSHTexture, texCoord).rgb;
}

vec3 irradianceFromSH(vec3 worldPos, vec3 normal) {
    vec3 result = vec3(0.0);
    int idx = 0;
    for (int l = 0; l < SH_ORDER; ++l) {
        for (int m = -l; m <= l; ++m) {
            float ylm = evalSH(l, m, normalize(normal));
            result += sampleSHCoeffs(worldPos, idx) * ylm;
            idx++;
        }
    }
    return max(result, vec3(0.0));
}

void main() {
    vec3 normal = normalize(vNormal);
    vec3 irradiance = irradianceFromSH(vWorldPos, normal);
    
    vec3 albedo = vec3(0.8, 0.8, 0.8);
    vec3 diffuse = albedo * irradiance / 3.14159265359;
    
    vec3 color = diffuse;
    
    color = color / (color + vec3(1.0));
    color = pow(color, vec3(1.0/2.2));
    
    FragColor = vec4(color, 1.0);
}
)";

IrradianceRenderer::IrradianceRenderer(int width, int height)
    : width_(width), height_(height)
    , program_(0), vao_(0), vbo_(0), sh_texture_(0)
    , sh_res_x_(0), sh_res_y_(0), sh_res_z_(0)
    , camera_pos_(0.0f, 0.0f, 5.0f) {
}

IrradianceRenderer::~IrradianceRenderer() {
    if (vao_) glDeleteVertexArrays(1, &vao_);
    if (vbo_) glDeleteBuffers(1, &vbo_);
    if (program_) glDeleteProgram(program_);
    if (sh_texture_) glDeleteTextures(1, &sh_texture_);
}

bool IrradianceRenderer::init() {
    if (!createShaders()) return false;
    if (!createGeometry()) return false;
    if (!createSHTexture()) return false;
    return true;
}

bool IrradianceRenderer::createShaders() {
    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vs, 1, &vertex_shader_, nullptr);
    glCompileShader(vs);
    
    GLint success;
    glGetShaderiv(vs, GL_COMPILE_STATUS, &success);
    if (!success) {
        char log[512];
        glGetShaderInfoLog(vs, 512, nullptr, log);
        std::cerr << "Vertex shader error: " << log << std::endl;
        return false;
    }

    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fs, 1, &fragment_shader_, nullptr);
    glCompileShader(fs);
    
    glGetShaderiv(fs, GL_COMPILE_STATUS, &success);
    if (!success) {
        char log[512];
        glGetShaderInfoLog(fs, 512, nullptr, log);
        std::cerr << "Fragment shader error: " << log << std::endl;
        return false;
    }

    program_ = glCreateProgram();
    glAttachShader(program_, vs);
    glAttachShader(program_, fs);
    glLinkProgram(program_);
    
    glGetProgramiv(program_, GL_LINK_STATUS, &success);
    if (!success) {
        char log[512];
        glGetProgramInfoLog(program_, 512, nullptr, log);
        std::cerr << "Program link error: " << log << std::endl;
        return false;
    }

    glDeleteShader(vs);
    glDeleteShader(fs);
    
    return true;
}

bool IrradianceRenderer::createGeometry() {
    float vertices[] = {
        -1.0f, -1.0f, 0.0f,  0.0f, 0.0f, 1.0f,  0.0f, 0.0f,
         1.0f, -1.0f, 0.0f,  0.0f, 0.0f, 1.0f,  1.0f, 0.0f,
         1.0f,  1.0f, 0.0f,  0.0f, 0.0f, 1.0f,  1.0f, 1.0f,
        -1.0f,  1.0f, 0.0f,  0.0f, 0.0f, 1.0f,  0.0f, 1.0f,
    };

    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(6 * sizeof(float)));
    glEnableVertexAttribArray(2);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);

    return true;
}

bool IrradianceRenderer::createSHTexture() {
    glGenTextures(1, &sh_texture_);
    glBindTexture(GL_TEXTURE_3D, sh_texture_);
    
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    
    glBindTexture(GL_TEXTURE_3D, 0);
    
    return true;
}

void IrradianceRenderer::loadSHCoefficients(
    const std::vector<std::vector<glm::vec3>>& coeffs,
    int res_x, int res_y, int res_z,
    const glm::vec3& min, const glm::vec3& max
) {
    sh_coeffs_ = coeffs;
    sh_res_x_ = res_x;
    sh_res_y_ = res_y;
    sh_res_z_ = res_z;
    sh_min_ = min;
    sh_max_ = max;
    
    uploadSHCoefficients();
}

void IrradianceRenderer::uploadSHCoefficients() {
    if (sh_coeffs_.empty()) return;

    glBindTexture(GL_TEXTURE_3D, sh_texture_);
    
    int tex_width = sh_res_x_;
    int tex_height = sh_res_y_;
    int tex_depth = sh_res_z_ * SH_COEFF_COUNT;
    
    std::vector<float> tex_data(tex_width * tex_height * tex_depth * 3, 0.0f);
    
    for (int z = 0; z < sh_res_z_; ++z) {
        for (int y = 0; y < sh_res_y_; ++y) {
            for (int x = 0; x < sh_res_x_; ++x) {
                int voxel_idx = z * sh_res_x_ * sh_res_y_ + y * sh_res_x_ + x;
                const auto& voxel_coeffs = sh_coeffs_[voxel_idx];
                
                for (int c = 0; c < SH_COEFF_COUNT; ++c) {
                    int tex_z = z * SH_COEFF_COUNT + c;
                    int tex_idx = (tex_z * tex_height + y) * tex_width + x;
                    tex_data[tex_idx * 3 + 0] = voxel_coeffs[c].r;
                    tex_data[tex_idx * 3 + 1] = voxel_coeffs[c].g;
                    tex_data[tex_idx * 3 + 2] = voxel_coeffs[c].b;
                }
            }
        }
    }
    
    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGB32F, tex_width, tex_height, tex_depth,
                 0, GL_RGB, GL_FLOAT, tex_data.data());
    
    glBindTexture(GL_TEXTURE_3D, 0);
}

void IrradianceRenderer::render(const glm::mat4& view, const glm::mat4& proj) {
    glUseProgram(program_);
    
    glm::mat4 model = glm::mat4(1.0f);
    
    glUniformMatrix4fv(glGetUniformLocation(program_, "uModel"), 1, GL_FALSE, glm::value_ptr(model));
    glUniformMatrix4fv(glGetUniformLocation(program_, "uView"), 1, GL_FALSE, glm::value_ptr(view));
    glUniformMatrix4fv(glGetUniformLocation(program_, "uProj"), 1, GL_FALSE, glm::value_ptr(proj));
    
    glUniform3f(glGetUniformLocation(program_, "uSHMin"), sh_min_.x, sh_min_.y, sh_min_.z);
    glUniform3f(glGetUniformLocation(program_, "uSHMax"), sh_max_.x, sh_max_.y, sh_max_.z);
    glUniform1i(glGetUniformLocation(program_, "uSHResX"), sh_res_x_);
    glUniform1i(glGetUniformLocation(program_, "uSHResY"), sh_res_y_);
    glUniform1i(glGetUniformLocation(program_, "uSHResZ"), sh_res_z_);
    glUniform3f(glGetUniformLocation(program_, "uCameraPos"), camera_pos_.x, camera_pos_.y, camera_pos_.z);
    
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_3D, sh_texture_);
    glUniform1i(glGetUniformLocation(program_, "uSHTexture"), 0);
    
    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    glBindVertexArray(0);
}

void IrradianceRenderer::resize(int width, int height) {
    width_ = width;
    height_ = height;
    glViewport(0, 0, width, height);
}

void IrradianceRenderer::setSHVolumeTexture(unsigned int texture_id) {
    sh_texture_ = texture_id;
}
