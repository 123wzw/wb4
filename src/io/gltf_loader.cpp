#include "scene.h"
#include <tiny_gltf.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <iostream>
#include <unordered_map>

bool Scene::loadFromGLTF(const std::string& path) {
    tinygltf::Model model;
    tinygltf::TinyGLTF loader;
    std::string err, warn;

    bool ret = false;
    std::string ext = path.substr(path.find_last_of('.') + 1);
    if (ext == "glb" || ext == "GLB") {
        ret = loader.LoadBinaryFromFile(&model, &err, &warn, path);
    } else {
        ret = loader.LoadASCIIFromFile(&model, &err, &warn, path);
    }

    if (!warn.empty()) {
        std::cerr << "glTF warning: " << warn << std::endl;
    }
    if (!err.empty()) {
        std::cerr << "glTF error: " << err << std::endl;
        return false;
    }
    if (!ret) {
        std::cerr << "Failed to load glTF: " << path << std::endl;
        return false;
    }

    materials_.reserve(model.materials.size());
    for (const auto& mat : model.materials) {
        Material m;
        m.albedo = glm::vec3(
            mat.pbrMetallicRoughness.baseColorFactor[0],
            mat.pbrMetallicRoughness.baseColorFactor[1],
            mat.pbrMetallicRoughness.baseColorFactor[2]
        );
        m.emissive = glm::vec3(
            mat.emissiveFactor[0],
            mat.emissiveFactor[1],
            mat.emissiveFactor[2]
        );
        m.roughness = static_cast<float>(mat.pbrMetallicRoughness.roughnessFactor);
        m.metallic = static_cast<float>(mat.pbrMetallicRoughness.metallicFactor);
        m.ior = 1.5f;
        m.type = 0;
        materials_.push_back(m);
    }

    if (materials_.empty()) {
        Material default_mat;
        default_mat.albedo = glm::vec3(0.8f);
        default_mat.emissive = glm::vec3(0.0f);
        default_mat.roughness = 0.5f;
        default_mat.metallic = 0.0f;
        default_mat.ior = 1.5f;
        default_mat.type = 0;
        materials_.push_back(default_mat);
    }

    size_t total_tris = 0;
    for (const auto& mesh : model.meshes) {
        for (const auto& prim : mesh.primitives) {
            if (prim.indices >= 0) {
                const auto& acc = model.accessors[prim.indices];
                total_tris += acc.count / 3;
            }
        }
    }
    triangles_.reserve(total_tris);

    std::function<void(const tinygltf::Node&, const glm::mat4&)> traverseNode;
    traverseNode = [&](const tinygltf::Node& node, const glm::mat4& parent_mat) {
        glm::mat4 local_mat(1.0f);

        if (!node.translation.empty()) {
            local_mat = glm::translate(local_mat, glm::vec3(
                static_cast<float>(node.translation[0]),
                static_cast<float>(node.translation[1]),
                static_cast<float>(node.translation[2])
            ));
        }
        if (!node.rotation.empty()) {
            glm::quat q(
                static_cast<float>(node.rotation[3]),
                static_cast<float>(node.rotation[0]),
                static_cast<float>(node.rotation[1]),
                static_cast<float>(node.rotation[2])
            );
            local_mat = local_mat * glm::mat4_cast(q);
        }
        if (!node.scale.empty()) {
            local_mat = glm::scale(local_mat, glm::vec3(
                static_cast<float>(node.scale[0]),
                static_cast<float>(node.scale[1]),
                static_cast<float>(node.scale[2])
            ));
        }
        if (node.matrix.size() == 16) {
            glm::mat4 m;
            for (int i = 0; i < 16; ++i) {
                m[i % 4][i / 4] = static_cast<float>(node.matrix[i]);
            }
            local_mat = m;
        }

        glm::mat4 world_mat = parent_mat * local_mat;
        glm::mat3 normal_mat = glm::transpose(glm::inverse(glm::mat3(world_mat)));

        if (node.mesh >= 0) {
            const auto& mesh = model.meshes[node.mesh];
            for (const auto& prim : mesh.primitives) {
                if (prim.mode != TINYGLTF_MODE_TRIANGLES) {
                    continue;
                }

                int mat_id = prim.material >= 0 ? prim.material : 0;

                const auto& pos_acc = model.accessors.at(prim.attributes.at("POSITION"));
                const auto& pos_bufview = model.bufferViews[pos_acc.bufferView];
                const auto& pos_buf = model.buffers[pos_bufview.buffer];
                const float* positions = reinterpret_cast<const float*>(
                    pos_buf.data.data() + pos_bufview.byteOffset + pos_acc.byteOffset
                );

                const float* normals = nullptr;
                if (prim.attributes.count("NORMAL") > 0) {
                    const auto& norm_acc = model.accessors.at(prim.attributes.at("NORMAL"));
                    const auto& norm_bufview = model.bufferViews[norm_acc.bufferView];
                    const auto& norm_buf = model.buffers[norm_bufview.buffer];
                    normals = reinterpret_cast<const float*>(
                        norm_buf.data.data() + norm_bufview.byteOffset + norm_acc.byteOffset
                    );
                }

                const float* uvs = nullptr;
                if (prim.attributes.count("TEXCOORD_0") > 0) {
                    const auto& uv_acc = model.accessors.at(prim.attributes.at("TEXCOORD_0"));
                    const auto& uv_bufview = model.bufferViews[uv_acc.bufferView];
                    const auto& uv_buf = model.buffers[uv_bufview.buffer];
                    uvs = reinterpret_cast<const float*>(
                        uv_buf.data.data() + uv_bufview.byteOffset + uv_acc.byteOffset
                    );
                }

                const auto& idx_acc = model.accessors[prim.indices];
                const auto& idx_bufview = model.bufferViews[idx_acc.bufferView];
                const auto& idx_buf = model.buffers[idx_bufview.buffer];
                const uint8_t* idx_data = idx_buf.data.data() + idx_bufview.byteOffset + idx_acc.byteOffset;

                size_t num_tris = idx_acc.count / 3;
                size_t pos_stride = pos_acc.ByteStride(pos_bufview) ? pos_acc.ByteStride(pos_bufview) : sizeof(float) * 3;
                size_t norm_stride = 0;
                if (normals) {
                    const auto& norm_acc = model.accessors.at(prim.attributes.at("NORMAL"));
                    norm_stride = norm_acc.ByteStride(model.bufferViews[norm_acc.bufferView])
                        ? norm_acc.ByteStride(model.bufferViews[norm_acc.bufferView])
                        : sizeof(float) * 3;
                }
                size_t uv_stride = 0;
                if (uvs) {
                    const auto& uv_acc = model.accessors.at(prim.attributes.at("TEXCOORD_0"));
                    uv_stride = uv_acc.ByteStride(model.bufferViews[uv_acc.bufferView])
                        ? uv_acc.ByteStride(model.bufferViews[uv_acc.bufferView])
                        : sizeof(float) * 2;
                }

                auto getIndex = [&](size_t i) -> uint32_t {
                    switch (idx_acc.componentType) {
                        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
                            return idx_data[i];
                        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
                            return reinterpret_cast<const uint16_t*>(idx_data)[i];
                        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT:
                            return reinterpret_cast<const uint32_t*>(idx_data)[i];
                        default:
                            return 0;
                    }
                };

                auto getPos = [&](size_t idx) -> glm::vec3 {
                    const float* p = reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(positions) + idx * pos_stride
                    );
                    return glm::vec3(p[0], p[1], p[2]);
                };

                auto getNorm = [&](size_t idx) -> glm::vec3 {
                    if (!normals) return glm::vec3(0, 1, 0);
                    const float* n = reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(normals) + idx * norm_stride
                    );
                    return glm::vec3(n[0], n[1], n[2]);
                };

                auto getUV = [&](size_t idx) -> glm::vec2 {
                    if (!uvs) return glm::vec2(0, 0);
                    const float* u = reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(uvs) + idx * uv_stride
                    );
                    return glm::vec2(u[0], u[1]);
                };

                for (size_t t = 0; t < num_tris; ++t) {
                    uint32_t i0 = getIndex(t * 3 + 0);
                    uint32_t i1 = getIndex(t * 3 + 1);
                    uint32_t i2 = getIndex(t * 3 + 2);

                    Triangle tri;
                    tri.v0 = glm::vec3(world_mat * glm::vec4(getPos(i0), 1.0f));
                    tri.v1 = glm::vec3(world_mat * glm::vec4(getPos(i1), 1.0f));
                    tri.v2 = glm::vec3(world_mat * glm::vec4(getPos(i2), 1.0f));
                    tri.n0 = glm::normalize(normal_mat * getNorm(i0));
                    tri.n1 = glm::normalize(normal_mat * getNorm(i1));
                    tri.n2 = glm::normalize(normal_mat * getNorm(i2));
                    tri.uv0 = getUV(i0);
                    tri.uv1 = getUV(i1);
                    tri.uv2 = getUV(i2);
                    tri.material_id = mat_id;

                    triangles_.push_back(tri);
                }
            }
        }

        for (int child_idx : node.children) {
            traverseNode(model.nodes[child_idx], world_mat);
        }
    };

    if (!model.scenes.empty()) {
        const auto& scene = model.scenes[model.defaultScene >= 0 ? model.defaultScene : 0];
        for (int node_idx : scene.nodes) {
            traverseNode(model.nodes[node_idx], glm::mat4(1.0f));
        }
    } else if (!model.nodes.empty()) {
        traverseNode(model.nodes[0], glm::mat4(1.0f));
    }

    if (triangles_.empty()) {
        std::cerr << "No triangles loaded from glTF" << std::endl;
        return false;
    }

    bounds_.min = triangles_[0].v0;
    bounds_.max = triangles_[0].v0;
    for (const auto& tri : triangles_) {
        bounds_.min = glm::min(bounds_.min, tri.v0);
        bounds_.min = glm::min(bounds_.min, tri.v1);
        bounds_.min = glm::min(bounds_.min, tri.v2);
        bounds_.max = glm::max(bounds_.max, tri.v0);
        bounds_.max = glm::max(bounds_.max, tri.v1);
        bounds_.max = glm::max(bounds_.max, tri.v2);
    }

    buildBVH();

    return true;
}
