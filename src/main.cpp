#include "scene.h"
#include "photon_map.h"
#include "spherical_harmonics.h"
#include "path_tracer.h"
#include "sh_export.h"
#include "http2_server.h"
#include "irradiance_renderer.h"
#include "light_manager.h"
#include "incremental_update.h"
#include "ws_server.h"
#include "camera_path.h"
#include "video_exporter.h"
#include "animation_renderer.h"
#include "multi_gpu.h"
#include "parallel_renderer.h"
#include <iostream>
#include <memory>
#include <string>
#include <chrono>
#include <thread>
#include <algorithm>
#include <random>
#include <signal.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/constants.hpp>
#include <GL/glew.h>
#include <GLFW/glfw3.h>

struct Options {
    std::string gltf_path;
    std::string output_path;
    int sh_resolution = 16;
    int photon_count = 100000;
    int bounces = 6;
    int spp = 16;
    bool server_mode = false;
    int port = 8443;
    int ws_port = 8444;
    bool use_cuda = true;
    int preview_width = 1280;
    int preview_height = 720;
    bool animation_mode = false;
    std::string camera_path_file;
    std::string video_output = "output.mp4";
    int video_fps = 30;
    int video_width = 1920;
    int video_height = 1080;
    std::string video_codec = "libx264";
    int video_crf = 18;
    bool multi_gpu = false;
    std::string load_balance = "round_robin";
};

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "Options:\n"
              << "  --input <path>       Input glTF file\n"
              << "  --output <path>      Output SH volume file\n"
              << "  --res <int>          SH volume resolution (default: 16)\n"
              << "  --photons <int>      Photon count (default: 100000)\n"
              << "  --bounces <int>      Max light bounces (default: 6)\n"
              << "  --spp <int>          Samples per pixel (default: 16)\n"
              << "  --server             Run HTTP/2 + WebSocket server mode\n"
              << "  --port <int>         HTTP/2 port (default: 8443)\n"
              << "  --ws-port <int>      WebSocket port (default: 8444)\n"
              << "  --no-cuda            Disable CUDA acceleration\n"
              << "  --multi-gpu          Enable multi-GPU parallel rendering\n"
              << "  --load-balance <str> Load balance: round_robin|memory|perf\n"
              << "\n  Animation Mode:\n"
              << "  --animate            Run animation rendering mode\n"
              << "  --camera-path <path> Camera path JSON file\n"
              << "  --video-out <path>   Output video file (default: output.mp4)\n"
              << "  --video-fps <int>    Video frame rate (default: 30)\n"
              << "  --video-res <WxH>    Video resolution (default: 1920x1080)\n"
              << "  --video-codec <str>  Video codec (default: libx264)\n"
              << "  --video-crf <int>    Video CRF quality (default: 18)\n"
              << "  -h, --help           Show this help\n";
}

Options parseOptions(int argc, char* argv[]) {
    Options opts;
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) {
            opts.gltf_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            opts.output_path = argv[++i];
        } else if (arg == "--res" && i + 1 < argc) {
            opts.sh_resolution = std::atoi(argv[++i]);
        } else if (arg == "--photons" && i + 1 < argc) {
            opts.photon_count = std::atoi(argv[++i]);
        } else if (arg == "--bounces" && i + 1 < argc) {
            opts.bounces = std::atoi(argv[++i]);
        } else if (arg == "--spp" && i + 1 < argc) {
            opts.spp = std::atoi(argv[++i]);
        } else if (arg == "--server") {
            opts.server_mode = true;
        } else if (arg == "--port" && i + 1 < argc) {
            opts.port = std::atoi(argv[++i]);
        } else if (arg == "--ws-port" && i + 1 < argc) {
            opts.ws_port = std::atoi(argv[++i]);
        } else if (arg == "--no-cuda") {
            opts.use_cuda = false;
        } else if (arg == "--multi-gpu") {
            opts.multi_gpu = true;
        } else if (arg == "--load-balance" && i + 1 < argc) {
            opts.load_balance = argv[++i];
        } else if (arg == "--animate") {
            opts.animation_mode = true;
        } else if (arg == "--camera-path" && i + 1 < argc) {
            opts.camera_path_file = argv[++i];
        } else if (arg == "--video-out" && i + 1 < argc) {
            opts.video_output = argv[++i];
        } else if (arg == "--video-fps" && i + 1 < argc) {
            opts.video_fps = std::atoi(argv[++i]);
        } else if (arg == "--video-res" && i + 1 < argc) {
            std::string res = argv[++i];
            auto x_pos = res.find('x');
            if (x_pos != std::string::npos) {
                opts.video_width = std::stoi(res.substr(0, x_pos));
                opts.video_height = std::stoi(res.substr(x_pos + 1));
            }
        } else if (arg == "--video-codec" && i + 1 < argc) {
            opts.video_codec = argv[++i];
        } else if (arg == "--video-crf" && i + 1 < argc) {
            opts.video_crf = std::atoi(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            exit(0);
        }
    }
    
    return opts;
}

std::shared_ptr<PhotonMap> generatePhotons(
    std::shared_ptr<Scene> scene,
    int photon_count,
    int max_bounces
) {
    std::cout << "Generating " << photon_count << " photons..." << std::endl;
    
    auto photon_map = std::make_shared<PhotonMap>();
    std::vector<Photon> photons;
    photons.reserve(photon_count * 4);
    
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    const auto& materials = scene->getMaterials();
    std::vector<int> emissive_materials;
    
    for (size_t i = 0; i < materials.size(); ++i) {
        if (glm::length(materials[i].emissive) > 0.001f) {
            emissive_materials.push_back(static_cast<int>(i));
        }
    }
    
    if (emissive_materials.empty()) {
        std::cerr << "No emissive materials found!" << std::endl;
        return photon_map;
    }
    
    const auto& tris = scene->getTriangles();
    std::vector<int> emissive_tris;
    
    for (size_t i = 0; i < tris.size(); ++i) {
        for (int mat_id : emissive_materials) {
            if (tris[i].material_id == mat_id) {
                emissive_tris.push_back(static_cast<int>(i));
                break;
            }
        }
    }
    
    if (emissive_tris.empty()) {
        std::cerr << "No emissive triangles found!" << std::endl;
        return photon_map;
    }
    
    PathTracer tracer;
    tracer.setScene(scene);
    tracer.setMaxBounces(max_bounces);
    
    int progress_interval = photon_count / 10;
    
    auto sampleDiffuse = [&](const glm::vec3& normal, std::mt19937& local_rng) -> glm::vec3 {
        float u1 = dist(local_rng);
        float u2 = dist(local_rng);
        float r = std::sqrt(u1);
        float theta = 2.0f * glm::pi<float>() * u2;
        
        glm::vec3 tangent, bitangent;
        if (std::abs(normal.x) > std::abs(normal.y)) {
            float inv_len = 1.0f / std::sqrt(normal.x * normal.x + normal.z * normal.z);
            tangent = glm::vec3(-normal.z * inv_len, 0.0f, normal.x * inv_len);
        } else {
            float inv_len = 1.0f / std::sqrt(normal.y * normal.y + normal.z * normal.z);
            tangent = glm::vec3(0.0f, normal.z * inv_len, -normal.y * inv_len);
        }
        bitangent = glm::cross(normal, tangent);
        
        float x = r * std::cos(theta);
        float y = r * std::sin(theta);
        float z = std::sqrt(std::max(0.0f, 1.0f - x * x - y * y));
        
        return glm::normalize(x * tangent + y * bitangent + z * normal);
    };
    
    auto refract = [](const glm::vec3& wi, const glm::vec3& n, float eta, glm::vec3& wt) -> bool {
        float cos_theta_i = glm::dot(n, wi);
        glm::vec3 normal = n;
        float eta_ratio = eta;
        
        if (cos_theta_i < 0.0f) {
            cos_theta_i = -cos_theta_i;
            normal = -n;
            eta_ratio = 1.0f / eta;
        }
        
        float sin_theta_i_sq = 1.0f - cos_theta_i * cos_theta_i;
        float sin_theta_t_sq = eta_ratio * eta_ratio * sin_theta_i_sq;
        
        if (sin_theta_t_sq >= 1.0f) {
            return false;
        }
        
        float cos_theta_t = std::sqrt(1.0f - sin_theta_t_sq);
        wt = eta_ratio * (-wi) + (eta_ratio * cos_theta_i - cos_theta_t) * normal;
        wt = glm::normalize(wt);
        return true;
    };
    
    auto fresnel = [](float cos_theta_i, float eta) -> float {
        float eta_ratio = eta;
        if (cos_theta_i < 0.0f) {
            cos_theta_i = -cos_theta_i;
            eta_ratio = 1.0f / eta;
        }
        
        float sin_theta_i_sq = 1.0f - cos_theta_i * cos_theta_i;
        float sin_theta_t_sq = eta_ratio * eta_ratio * sin_theta_i_sq;
        
        if (sin_theta_t_sq >= 1.0f) {
            return 1.0f;
        }
        
        float cos_theta_t = std::sqrt(1.0f - sin_theta_t_sq);
        
        float r_parallel = (eta_ratio * cos_theta_i - cos_theta_t) / (eta_ratio * cos_theta_i + cos_theta_t);
        float r_perp = (cos_theta_i - eta_ratio * cos_theta_t) / (cos_theta_i + eta_ratio * cos_theta_t);
        
        return 0.5f * (r_parallel * r_parallel + r_perp * r_perp);
    };
    
    for (int i = 0; i < photon_count; ++i) {
        if (i % progress_interval == 0) {
            std::cout << "  Photon progress: " << (i * 100 / photon_count) << "%" << std::endl;
        }
        
        int tri_idx = emissive_tris[(int)(dist(rng) * emissive_tris.size()) % emissive_tris.size()];
        const auto& tri = tris[tri_idx];
        
        float u = dist(rng);
        float v = dist(rng);
        if (u + v > 1.0f) {
            u = 1.0f - u;
            v = 1.0f - v;
        }
        
        glm::vec3 pos = tri.v0 * (1 - u - v) + tri.v1 * u + tri.v2 * v;
        glm::vec3 normal = glm::normalize(tri.n0 * (1 - u - v) + tri.n1 * u + tri.n2 * v);
        
        float theta = 2.0f * glm::pi<float>() * dist(rng);
        float phi = std::acos(2.0f * dist(rng) - 1.0f);
        glm::vec3 dir(
            std::sin(phi) * std::cos(theta),
            std::sin(phi) * std::sin(theta),
            std::cos(phi)
        );
        
        if (glm::dot(dir, normal) < 0) {
            dir = -dir;
        }
        
        const auto& mat = materials[tri.material_id];
        glm::vec3 throughput = mat.emissive;
        glm::vec3 current_pos = pos;
        glm::vec3 current_dir = dir;
        glm::vec3 current_normal = normal;
        
        bool last_was_specular = false;
        
        for (int bounce = 0; bounce < max_bounces; ++bounce) {
            float t;
            glm::vec3 hit_pos, hit_normal;
            int hit_mat_id;
            
            glm::vec3 ray_origin = current_pos + current_normal * 0.001f;
            if (!tracer.intersectScene(ray_origin, current_dir, t, hit_pos, hit_normal, hit_mat_id)) {
                break;
            }
            
            const auto& hit_mat = materials[hit_mat_id];
            
            Photon photon;
            photon.position = hit_pos;
            photon.power = throughput;
            photon.direction = -current_dir;
            photon.bounces = bounce;
            photon.eta = hit_mat.ior;
            
            if (hit_mat.type == 2) {
                photon.type = last_was_specular ? PHOTON_CAUSTIC : PHOTON_TRANSMISSION;
            } else if (hit_mat.type == 1) {
                photon.type = PHOTON_SPECULAR;
                last_was_specular = true;
            } else {
                photon.type = last_was_specular ? PHOTON_CAUSTIC : PHOTON_DIFFUSE;
                last_was_specular = false;
            }
            
            photons.push_back(photon);
            
            float p_survive = std::max({throughput.r, throughput.g, throughput.b});
            p_survive = std::min(1.0f, p_survive);
            if (bounce > 2 && dist(rng) > p_survive) {
                break;
            }
            if (p_survive > 0.001f) {
                throughput /= p_survive;
            }
            
            if (hit_mat.type == 0) {
                current_dir = sampleDiffuse(hit_normal, rng);
                float cos_theta = glm::dot(current_dir, hit_normal);
                throughput *= hit_mat.albedo * cos_theta / glm::pi<float>();
                last_was_specular = false;
            } else if (hit_mat.type == 1) {
                current_dir = glm::reflect(-current_dir, hit_normal);
                throughput *= hit_mat.albedo;
                last_was_specular = true;
            } else if (hit_mat.type == 2) {
                float cos_theta_i = glm::dot(current_dir, hit_normal);
                float F = fresnel(cos_theta_i, hit_mat.ior);
                
                if (dist(rng) < F) {
                    current_dir = glm::reflect(-current_dir, hit_normal);
                    throughput *= hit_mat.albedo;
                } else {
                    glm::vec3 refracted_dir;
                    if (refract(current_dir, hit_normal, hit_mat.ior, refracted_dir)) {
                        current_dir = refracted_dir;
                        float eta_ratio = (cos_theta_i > 0.0f) ? (1.0f / hit_mat.ior) : hit_mat.ior;
                        throughput *= hit_mat.albedo * eta_ratio * eta_ratio;
                    } else {
                        current_dir = glm::reflect(-current_dir, hit_normal);
                        throughput *= hit_mat.albedo;
                    }
                }
                last_was_specular = true;
            }
            
            current_pos = hit_pos;
            current_normal = hit_normal;
        }
    }
    
    std::cout << "Total photons traced: " << photons.size() << std::endl;
    std::cout << "  Diffuse: " << std::count_if(photons.begin(), photons.end(), 
        [](const Photon& p){ return p.type == PHOTON_DIFFUSE; }) << std::endl;
    std::cout << "  Caustic: " << std::count_if(photons.begin(), photons.end(), 
        [](const Photon& p){ return p.type == PHOTON_CAUSTIC; }) << std::endl;
    std::cout << "  Transmission: " << std::count_if(photons.begin(), photons.end(), 
        [](const Photon& p){ return p.type == PHOTON_TRANSMISSION; }) << std::endl;
    std::cout << "Building photon map..." << std::endl;
    photon_map->build(photons);
    std::cout << "Photon map built." << std::endl;
    
    return photon_map;
}

std::shared_ptr<SHVolumeGrid> computeSHVolume(
    std::shared_ptr<Scene> scene,
    std::shared_ptr<PhotonMap> photon_map,
    int resolution,
    int samples_per_voxel
) {
    std::cout << "Computing SH volume grid (" 
              << resolution << "x" << resolution << "x" << resolution << ")..." << std::endl;
    
    const auto& bounds = scene->getBounds();
    auto grid = std::make_shared<SHVolumeGrid>(
        resolution, resolution, resolution,
        bounds.min, bounds.max
    );
    
    PathTracer tracer;
    tracer.setScene(scene);
    tracer.setPhotonMap(photon_map);
    tracer.setSamplesPerPixel(samples_per_voxel);
    
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    int total_voxels = resolution * resolution * resolution;
    int progress_interval = total_voxels / 20;
    
    glm::vec3 scene_center = (bounds.min + bounds.max) * 0.5f;
    float scene_radius = glm::length(bounds.max - bounds.min) * 0.5f;
    
    for (int z = 0; z < resolution; ++z) {
        for (int y = 0; y < resolution; ++y) {
            for (int x = 0; x < resolution; ++x) {
                int voxel_idx = grid->getIndex(x, y, z);
                
                if (voxel_idx % progress_interval == 0) {
                    std::cout << "  SH progress: " << (voxel_idx * 100 / total_voxels) << "%" << std::endl;
                }
                
                glm::vec3 voxel_pos(
                    bounds.min.x + (x + 0.5f) / resolution * (bounds.max.x - bounds.min.x),
                    bounds.min.y + (y + 0.5f) / resolution * (bounds.max.y - bounds.min.y),
                    bounds.min.z + (z + 0.5f) / resolution * (bounds.max.z - bounds.min.z)
                );
                
                float t_probe;
                glm::vec3 dummy_pos, dummy_normal;
                int dummy_mat;
                bool inside_geometry = tracer.intersectScene(
                    voxel_pos, glm::vec3(0.0f, 1.0f, 0.0f),
                    t_probe, dummy_pos, dummy_normal, dummy_mat
                );
                
                std::vector<std::pair<glm::vec3, glm::vec3>> samples;
                samples.reserve(samples_per_voxel * 2);
                
                for (int s = 0; s < samples_per_voxel; ++s) {
                    float u1 = dist(rng);
                    float u2 = dist(rng);
                    
                    float phi = 2.0f * glm::pi<float>() * u1;
                    float cos_theta = 2.0f * u2 - 1.0f;
                    float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
                    
                    glm::vec3 dir(
                        sin_theta * std::cos(phi),
                        sin_theta * std::sin(phi),
                        cos_theta
                    );
                    
                    float vis_t;
                    glm::vec3 vis_pos, vis_normal;
                    int vis_mat;
                    bool has_occluder = tracer.intersectScene(
                        voxel_pos + dir * 0.01f, dir,
                        vis_t, vis_pos, vis_normal, vis_mat
                    );
                    
                    float visibility = 1.0f;
                    if (inside_geometry) {
                        visibility = (has_occluder && vis_t < scene_radius * 2.0f) ? 1.0f : 0.0f;
                    }
                    
                    glm::vec3 radiance = tracer.traceRay(voxel_pos, dir, 0);
                    radiance *= visibility;
                    
                    if (cos_theta > 0.1f) {
                        samples.push_back({dir, radiance});
                    } else if (cos_theta < -0.1f) {
                        glm::vec3 clamped_rad = radiance * 0.5f;
                        samples.push_back({dir, clamped_rad});
                    } else {
                        float weight = (cos_theta + 0.1f) / 0.2f;
                        samples.push_back({dir, radiance * weight});
                    }
                }
                
                auto& coeffs = grid->getCoeffs(x, y, z);
                SphericalHarmonics::projectHemisphere(samples, coeffs);
                SphericalHarmonics::applyLanczosWindow(coeffs, 0.85f);
            }
        }
    }
    
    std::cout << "Applying spatial smoothing..." << std::endl;
    std::vector<std::vector<glm::vec3>> smoothed_coeffs = grid->coeffs;
    
    for (int z = 1; z < resolution - 1; ++z) {
        for (int y = 1; y < resolution - 1; ++y) {
            for (int x = 1; x < resolution - 1; ++x) {
                int idx = grid->getIndex(x, y, z);
                
                for (int c = 0; c < SH_COEFF_COUNT; ++c) {
                    glm::vec3 sum = grid->coeffs[idx][c] * 0.5f;
                    float weight_sum = 0.5f;
                    
                    int dx[3] = {-1, 1, 0};
                    int dy[3] = {0, 0, -1};
                    int dz[3] = {0, 0, 1};
                    
                    for (int n = 0; n < 3; ++n) {
                        int nx = x + dx[n];
                        int ny = y + dy[n];
                        int nz = z + dz[n];
                        if (nx >= 0 && nx < resolution && ny >= 0 && ny < resolution && nz >= 0 && nz < resolution) {
                            sum += grid->coeffs[grid->getIndex(nx, ny, nz)][c] * 0.166f;
                            weight_sum += 0.166f;
                        }
                    }
                    
                    smoothed_coeffs[idx][c] = sum / weight_sum;
                }
            }
        }
    }
    
    grid->coeffs = smoothed_coeffs;
    
    std::cout << "SH volume computation complete." << std::endl;
    return grid;
}

int runServerMode(const Options& opts, std::shared_ptr<Scene> scene,
                   std::shared_ptr<PhotonMap> photon_map,
                   std::shared_ptr<SHVolumeGrid> grid) {
    std::cout << "Starting HTTP/2 server on port " << opts.port << "..." << std::endl;
    
    HTTP2Server http_server(opts.port);
    http_server.setSHVolume(grid);
    http_server.start();
    
    LightManager light_manager;
    IncrementalUpdater incremental_updater;
    incremental_updater.setScene(scene);
    incremental_updater.setSHVolumeGrid(sh_grid);
    incremental_updater.setSamplesScale(0.25f);
    
    std::cout << "Starting WebSocket server on port " << opts.ws_port << "..." << std::endl;
    
    WSServer ws_server(opts.ws_port);
    
    ws_server.setLightAddCallback([&](float x, float y, float z, float r, float g, float b, float intensity) {
        int id = light_manager.addLight(glm::vec3(x, y, z), glm::vec3(r, g, b), intensity);
        std::cout << "Light added: id=" << id << " pos=(" << x << "," << y << "," << z << ")" << std::endl;
        
        incremental_updater.addLightPhotons(id, glm::vec3(x, y, z), glm::vec3(r, g, b), intensity);
        
        auto changes = light_manager.getChangesSince(0);
        incremental_updater.incrementalRebuild(changes, light_manager);
        
        std::string msg = "{\"type\":\"sh_update\",\"light_id\":" + std::to_string(id) + "}";
        ws_server.broadcastText(msg);
    });
    
    ws_server.setLightMoveCallback([&](int id, float x, float y, float z) {
        glm::vec3 old_pos = light_manager.getLight(id) ? light_manager.getLight(id)->position : glm::vec3(0);
        light_manager.moveLight(id, glm::vec3(x, y, z));
        std::cout << "Light moved: id=" << id << " pos=(" << x << "," << y << "," << z << ")" << std::endl;
        
        auto changes = light_manager.getChangesSince(light_manager.getSerialNumber() - 1);
        incremental_updater.removeLightPhotons(id);
        incremental_updater.addLightPhotons(id, glm::vec3(x, y, z), 
            light_manager.getLight(id) ? light_manager.getLight(id)->color : glm::vec3(1),
            light_manager.getLight(id) ? light_manager.getLight(id)->intensity : 1.0f);
        incremental_updater.incrementalRebuild(changes, light_manager);
        
        std::string msg = "{\"type\":\"sh_update\",\"light_id\":" + std::to_string(id) + "}";
        ws_server.broadcastText(msg);
    });
    
    ws_server.setLightRemoveCallback([&](int id) {
        light_manager.removeLight(id);
        incremental_updater.removeLightPhotons(id);
        std::cout << "Light removed: id=" << id << std::endl;
        
        std::string msg = "{\"type\":\"sh_update\",\"light_id\":" + std::to_string(id) + ",\"removed\":true}";
        ws_server.broadcastText(msg);
    });
    
    ws_server.setAnimationFrameCallback([&](float t) {
        std::string msg = "{\"type\":\"animation_frame\",\"t\":" + std::to_string(t) + "}";
        ws_server.broadcastText(msg);
    });
    
    ws_server.start();
    
    std::cout << "Server running (HTTP/2 + WebSocket + Dynamic Lights)." << std::endl;
    std::cout << "Press Enter to stop..." << std::endl;
    std::cin.get();
    
    ws_server.stop();
    http_server.stop();
    return 0;
}

int runAnimationMode(const Options& opts, std::shared_ptr<Scene> scene,
                      std::shared_ptr<PhotonMap> photon_map,
                      std::shared_ptr<SHVolumeGrid> grid) {
    std::cout << "Animation rendering mode" << std::endl;
    std::cout << "========================" << std::endl;
    
    if (opts.camera_path_file.empty()) {
        std::cerr << "Error: Camera path file required for animation mode (--camera-path)" << std::endl;
        return 1;
    }
    
    auto camera_path = std::make_shared<CameraPath>();
    if (!camera_path->loadFromJSON(opts.camera_path_file)) {
        std::cerr << "Failed to load camera path: " << opts.camera_path_file << std::endl;
        return 1;
    }
    
    std::cout << "Camera path loaded: " << camera_path->getWaypointCount() << " waypoints, "
              << camera_path->getDuration() << " seconds" << std::endl;
    std::cout << "Video: " << opts.video_width << "x" << opts.video_height
              << " @ " << opts.video_fps << "fps, codec=" << opts.video_codec
              << ", CRF=" << opts.video_crf << std::endl;
    
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW" << std::endl;
        return -1;
    }
    
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow* window = glfwCreateWindow(
        opts.video_width, opts.video_height,
        "Light Field SH Animation", nullptr, nullptr
    );
    
    if (!window) {
        std::cerr << "Failed to create offscreen window" << std::endl;
        glfwTerminate();
        return -1;
    }
    
    glfwMakeContextCurrent(window);
    
    if (glewInit() != GLEW_OK) {
        std::cerr << "Failed to initialize GLEW" << std::endl;
        return -1;
    }
    
    auto renderer = std::make_shared<IrradianceRenderer>(opts.video_width, opts.video_height);
    if (!renderer->init()) {
        std::cerr << "Failed to initialize renderer" << std::endl;
        return -1;
    }
    
    renderer->loadSHCoefficients(
        grid->coeffs,
        grid->resolution_x, grid->resolution_y, grid->resolution_z,
        grid->min, grid->max
    );
    
    auto video_exporter = std::make_shared<VideoExporter>();
    VideoExportParams video_params;
    video_params.width = opts.video_width;
    video_params.height = opts.video_height;
    video_params.fps = opts.video_fps;
    video_params.codec = opts.video_codec;
    video_params.crf = opts.video_crf;
    video_params.output_path = opts.video_output;
    video_exporter->setParams(video_params);
    
    AnimationRenderer anim_renderer;
    anim_renderer.setCameraPath(camera_path);
    anim_renderer.setRenderer(renderer);
    anim_renderer.setVideoExporter(video_exporter);
    anim_renderer.setOutputResolution(opts.video_width, opts.video_height);
    anim_renderer.setFPS(opts.video_fps);
    
    anim_renderer.setFrameCallback([](int frame_idx, float progress, const std::vector<uint8_t>& frame_data) {
        if (frame_idx % 30 == 0) {
            std::cout << "  Frame " << frame_idx << " (" << (int)(progress * 100) << "%)" << std::endl;
        }
    });
    
    std::cout << "Starting animation rendering..." << std::endl;
    bool success = anim_renderer.renderAnimation();
    
    if (success) {
        std::cout << "Animation rendered successfully: " << opts.video_output << std::endl;
    } else {
        std::cerr << "Animation rendering failed!" << std::endl;
    }
    
    glfwTerminate();
    return success ? 0 : 1;
}

int runPreviewMode(const Options& opts, std::shared_ptr<SHVolumeGrid> grid) {
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW" << std::endl;
        return -1;
    }
    
    GLFWwindow* window = glfwCreateWindow(
        opts.preview_width, opts.preview_height,
        "Light Field SH Preview", nullptr, nullptr
    );
    
    if (!window) {
        std::cerr << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }
    
    glfwMakeContextCurrent(window);
    
    if (glewInit() != GLEW_OK) {
        std::cerr << "Failed to initialize GLEW" << std::endl;
        return -1;
    }
    
    IrradianceRenderer renderer(opts.preview_width, opts.preview_height);
    if (!renderer.init()) {
        std::cerr << "Failed to initialize renderer" << std::endl;
        return -1;
    }
    
    renderer.loadSHCoefficients(
        grid->coeffs,
        grid->resolution_x, grid->resolution_y, grid->resolution_z,
        grid->min, grid->max
    );
    
    glm::vec3 camera_pos(0.0f, 0.0f, 5.0f);
    float camera_angle = 0.0f;
    
    while (!glfwWindowShouldClose(window)) {
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        renderer.resize(width, height);
        
        camera_angle += 0.005f;
        camera_pos.x = std::sin(camera_angle) * 5.0f;
        camera_pos.z = std::cos(camera_angle) * 5.0f;
        renderer.setCameraPosition(camera_pos);
        
        glm::mat4 view = glm::lookAt(
            camera_pos,
            glm::vec3(0.0f, 0.0f, 0.0f),
            glm::vec3(0.0f, 1.0f, 0.0f)
        );
        
        glm::mat4 proj = glm::perspective(
            glm::radians(60.0f),
            float(width) / height,
            0.1f, 100.0f
        );
        
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        renderer.render(view, proj);
        
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    
    glfwTerminate();
    return 0;
}

int main(int argc, char* argv[]) {
    auto start_time = std::chrono::high_resolution_clock::now();
    
    Options opts = parseOptions(argc, argv);
    
    if (opts.gltf_path.empty()) {
        std::cerr << "Error: Input glTF file required.\n" << std::endl;
        printUsage(argv[0]);
        return 1;
    }
    
    std::cout << "Light Field SH Precomputation Tool" << std::endl;
    std::cout << "==================================" << std::endl;
    std::cout << "Input: " << opts.gltf_path << std::endl;
    std::cout << "SH Resolution: " << opts.sh_resolution << "^3" << std::endl;
    std::cout << "Photon count: " << opts.photon_count << std::endl;
    std::cout << "Max bounces: " << opts.bounces << std::endl;
    std::cout << "CUDA: " << (opts.use_cuda ? "enabled" : "disabled") << std::endl;
    std::cout << "Multi-GPU: " << (opts.multi_gpu ? "enabled" : "disabled") << std::endl;
    std::cout << std::endl;
    
    if (opts.multi_gpu) {
        MultiGPUManager gpu_mgr;
        int gpu_count = gpu_mgr.detectGPUs();
        std::cout << "Detected " << gpu_count << " GPU(s):" << std::endl;
        for (const auto& info : gpu_mgr.getGPUInfo()) {
            std::cout << "  GPU " << info.device_id << ": " << info.name
                      << " (" << (info.memory_total / (1024*1024)) << " MB)" << std::endl;
        }
        if (gpu_count < 2) {
            std::cout << "Warning: Less than 2 GPUs detected. Multi-GPU disabled." << std::endl;
            opts.multi_gpu = false;
        }
    }
    
    std::cout << "Loading scene..." << std::endl;
    auto scene = std::make_shared<Scene>();
    if (!scene->loadFromGLTF(opts.gltf_path)) {
        std::cerr << "Failed to load scene: " << opts.gltf_path << std::endl;
        return 1;
    }
    
    std::cout << "Scene loaded: " << scene->getTriangleCount() << " triangles, "
              << scene->getMaterialCount() << " materials" << std::endl;
    
    std::shared_ptr<PhotonMap> photon_map;
    std::shared_ptr<SHVolumeGrid> sh_grid;
    
    if (opts.multi_gpu) {
        ParallelRenderer parallel_renderer(opts.video_width, opts.video_height);
        parallel_renderer.setScene(scene);
        
        if (opts.load_balance == "memory") {
            parallel_renderer.setLoadBalanceStrategy(LoadBalanceStrategy::MEMORY_BASED);
        } else if (opts.load_balance == "perf") {
            parallel_renderer.setLoadBalanceStrategy(LoadBalanceStrategy::PERFORMANCE_BASED);
        } else {
            parallel_renderer.setLoadBalanceStrategy(LoadBalanceStrategy::ROUND_ROBIN);
        }
        
        if (!parallel_renderer.init()) {
            std::cerr << "Failed to initialize parallel renderer, falling back to single GPU" << std::endl;
            opts.multi_gpu = false;
        } else {
            std::cout << "Using multi-GPU parallel rendering..." << std::endl;
            photon_map = generatePhotons(scene, opts.photon_count, opts.bounces);
            
            sh_grid = std::make_shared<SHVolumeGrid>(
                opts.sh_resolution, opts.sh_resolution, opts.sh_resolution,
                scene->getBounds().min, scene->getBounds().max
            );
            
            if (!parallel_renderer.renderSHProjectionParallel(
                opts.sh_resolution, opts.sh_resolution, opts.sh_resolution,
                scene->getBounds().min, scene->getBounds().max,
                opts.spp, *sh_grid)) {
                std::cerr << "Multi-GPU SH projection failed, falling back..." << std::endl;
                sh_grid = computeSHVolume(scene, photon_map, opts.sh_resolution, opts.spp);
            }
        }
    }
    
    if (!opts.multi_gpu) {
        photon_map = generatePhotons(scene, opts.photon_count, opts.bounces);
        sh_grid = computeSHVolume(scene, photon_map, opts.sh_resolution, opts.spp);
    }
    
    if (!opts.output_path.empty()) {
        std::cout << "Saving SH volume to " << opts.output_path << "..." << std::endl;
        if (SHExport::saveSHVolume(*sh_grid, opts.output_path)) {
            std::cout << "SH volume saved successfully." << std::endl;
            std::cout << "Total size: " << (sh_grid->totalSize() / (1024 * 1024)) << " MB" << std::endl;
        } else {
            std::cerr << "Failed to save SH volume!" << std::endl;
        }
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::seconds>(end_time - start_time);
    std::cout << "Precomputation time: " << duration.count() << " seconds" << std::endl;
    
    if (opts.animation_mode) {
        return runAnimationMode(opts, scene, photon_map, sh_grid);
    }
    
    if (opts.server_mode) {
        return runServerMode(opts, scene, photon_map, sh_grid);
    }
    
    return 0;
}
