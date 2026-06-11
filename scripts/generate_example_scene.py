#!/usr/bin/env python3
import json
import struct
import os
import numpy as np

def create_cornell_box():
    nodes = []
    meshes = []
    materials = []
    
    materials.append({
        "name": "red",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.8, 0.2, 0.2, 1.0],
            "roughnessFactor": 0.8,
            "metallicFactor": 0.0
        },
        "emissiveFactor": [0.0, 0.0, 0.0]
    })
    
    materials.append({
        "name": "green",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.2, 0.8, 0.2, 1.0],
            "roughnessFactor": 0.8,
            "metallicFactor": 0.0
        },
        "emissiveFactor": [0.0, 0.0, 0.0]
    })
    
    materials.append({
        "name": "white",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.8, 0.8, 0.8, 1.0],
            "roughnessFactor": 0.8,
            "metallicFactor": 0.0
        },
        "emissiveFactor": [0.0, 0.0, 0.0]
    })
    
    materials.append({
        "name": "light",
        "pbrMetallicRoughness": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "roughnessFactor": 0.5,
            "metallicFactor": 0.0
        },
        "emissiveFactor": [15.0, 14.0, 10.0]
    })
    
    materials.append({
        "name": "mirror",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.95, 0.95, 0.95, 1.0],
            "roughnessFactor": 0.01,
            "metallicFactor": 1.0
        },
        "emissiveFactor": [0.0, 0.0, 0.0]
    })
    
    materials.append({
        "name": "glass",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.9, 0.95, 1.0, 1.0],
            "roughnessFactor": 0.0,
            "metallicFactor": 0.0
        },
        "emissiveFactor": [0.0, 0.0, 0.0]
    })
    
    def make_quad(v0, v1, v2, v3, mat_idx):
        positions = []
        normals = []
        indices = []
        
        e1 = [v1[i] - v0[i] for i in range(3)]
        e2 = [v3[i] - v0[i] for i in range(3)]
        n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0]
        ]
        l = (n[0]**2 + n[1]**2 + n[2]**2) ** 0.5
        n = [x / l for x in n]
        
        for v in [v0, v1, v2, v3]:
            positions.extend(v)
            normals.extend(n)
        
        indices = [0, 1, 2, 0, 2, 3]
        
        return positions, normals, indices
    
    all_positions = []
    all_normals = []
    all_indices = []
    index_offset = 0
    primitives = []
    
    box_size = 2.0
    half = box_size / 2
    
    left_wall_pos, left_wall_n, left_wall_idx = make_quad(
        [-half, -half, -half],
        [-half, -half, half],
        [-half, half, half],
        [-half, half, -half],
        0
    )
    all_positions.extend(left_wall_pos)
    all_normals.extend(left_wall_n)
    all_indices.extend([i + index_offset for i in left_wall_idx])
    primitives.append({
        "material": 0,
        "firstIndex": index_offset,
        "indexCount": len(left_wall_idx)
    })
    index_offset += len(left_wall_pos) // 3
    
    right_wall_pos, right_wall_n, right_wall_idx = make_quad(
        [half, -half, half],
        [half, -half, -half],
        [half, half, -half],
        [half, half, half],
        1
    )
    all_positions.extend(right_wall_pos)
    all_normals.extend(right_wall_n)
    all_indices.extend([i + index_offset for i in right_wall_idx])
    primitives.append({
        "material": 1,
        "firstIndex": index_offset,
        "indexCount": len(right_wall_idx)
    })
    index_offset += len(right_wall_pos) // 3
    
    floor_pos, floor_n, floor_idx = make_quad(
        [-half, -half, -half],
        [half, -half, -half],
        [half, -half, half],
        [-half, -half, half],
        2
    )
    all_positions.extend(floor_pos)
    all_normals.extend(floor_n)
    all_indices.extend([i + index_offset for i in floor_idx])
    primitives.append({
        "material": 2,
        "firstIndex": index_offset,
        "indexCount": len(floor_idx)
    })
    index_offset += len(floor_pos) // 3
    
    ceiling_pos, ceiling_n, ceiling_idx = make_quad(
        [-half, half, half],
        [half, half, half],
        [half, half, -half],
        [-half, half, -half],
        2
    )
    all_positions.extend(ceiling_pos)
    all_normals.extend(ceiling_n)
    all_indices.extend([i + index_offset for i in ceiling_idx])
    primitives.append({
        "material": 2,
        "firstIndex": index_offset,
        "indexCount": len(ceiling_idx)
    })
    index_offset += len(ceiling_pos) // 3
    
    back_wall_pos, back_wall_n, back_wall_idx = make_quad(
        [-half, -half, half],
        [half, -half, half],
        [half, half, half],
        [-half, half, half],
        2
    )
    all_positions.extend(back_wall_pos)
    all_normals.extend(back_wall_n)
    all_indices.extend([i + index_offset for i in back_wall_idx])
    primitives.append({
        "material": 2,
        "firstIndex": index_offset,
        "indexCount": len(back_wall_idx)
    })
    index_offset += len(back_wall_pos) // 3
    
    light_size = 0.4
    light_y = half - 0.01
    light_positions, light_normals, light_indices = make_quad(
        [-light_size/2, light_y, -light_size/2],
        [light_size/2, light_y, -light_size/2],
        [light_size/2, light_y, light_size/2],
        [-light_size/2, light_y, light_size/2],
        3
    )
    all_positions.extend(light_positions)
    all_normals.extend(light_normals)
    all_indices.extend([i + index_offset for i in light_indices])
    primitives.append({
        "material": 3,
        "firstIndex": index_offset,
        "indexCount": len(light_idx)
    })
    index_offset += len(light_positions) // 3
    
    box_w = 0.5
    box_h = 0.8
    box_d = 0.5
    box_x = -0.4
    box_y = -half + box_h / 2
    box_z = 0.2
    
    cube_positions = []
    cube_normals = []
    cube_indices = []
    cube_offset = 0
    
    faces = [
        ([-box_w/2, -box_h/2, -box_d/2], [box_w/2, -box_h/2, -box_d/2], [box_w/2, box_h/2, -box_d/2], [-box_w/2, box_h/2, -box_d/2], [0, 0, -1]),
        ([-box_w/2, box_h/2, box_d/2], [box_w/2, box_h/2, box_d/2], [box_w/2, -box_h/2, box_d/2], [-box_w/2, -box_h/2, box_d/2], [0, 0, 1]),
        ([-box_w/2, -box_h/2, box_d/2], [-box_w/2, -box_h/2, -box_d/2], [-box_w/2, box_h/2, -box_d/2], [-box_w/2, box_h/2, box_d/2], [-1, 0, 0]),
        ([box_w/2, -box_h/2, -box_d/2], [box_w/2, -box_h/2, box_d/2], [box_w/2, box_h/2, box_d/2], [box_w/2, box_h/2, -box_d/2], [1, 0, 0]),
        ([-box_w/2, -box_h/2, box_d/2], [box_w/2, -box_h/2, box_d/2], [box_w/2, -box_h/2, -box_d/2], [-box_w/2, -box_h/2, -box_d/2], [0, -1, 0]),
        ([-box_w/2, box_h/2, -box_d/2], [box_w/2, box_h/2, -box_d/2], [box_w/2, box_h/2, box_d/2], [-box_w/2, box_h/2, box_d/2], [0, 1, 0]),
    ]
    
    for v0, v1, v2, v3, n in faces:
        pos = [v0, v1, v2, v3]
        for v in pos:
            cube_positions.extend([v[0] + box_x, v[1] + box_y, v[2] + box_z])
            cube_normals.extend(n)
        cube_indices.extend([cube_offset, cube_offset+1, cube_offset+2, cube_offset, cube_offset+2, cube_offset+3])
        cube_offset += 4
    
    all_positions.extend(cube_positions)
    all_normals.extend(cube_normals)
    all_indices.extend([i + index_offset for i in cube_indices])
    primitives.append({
        "material": 4,
        "firstIndex": index_offset,
        "indexCount": len(cube_indices)
    })
    index_offset += len(cube_positions) // 3
    
    sphere_radius = 0.3
    sphere_x = 0.4
    sphere_y = -half + sphere_radius
    sphere_z = -0.3
    sphere_segments = 16
    
    sphere_positions = []
    sphere_normals = []
    sphere_indices = []
    sphere_offset = 0
    
    for i in range(sphere_segments + 1):
        theta = i * np.pi / sphere_segments
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        
        for j in range(sphere_segments):
            phi = j * 2 * np.pi / sphere_segments
            sin_phi = np.sin(phi)
            cos_phi = np.cos(phi)
            
            x = sphere_radius * sin_theta * cos_phi
            y = sphere_radius * cos_theta
            z = sphere_radius * sin_theta * sin_phi
            
            sphere_positions.extend([x + sphere_x, y + sphere_y, z + sphere_z])
            sphere_normals.extend([x / sphere_radius, y / sphere_radius, z / sphere_radius])
            
            if i < sphere_segments:
                first = i * sphere_segments + j
                second = first + sphere_segments
                next_j = (j + 1) % sphere_segments
                sphere_indices.extend([first, second, first + next_j - j])
                sphere_indices.extend([second, second + next_j - j, first + next_j - j])
    
    all_positions.extend(sphere_positions)
    all_normals.extend(sphere_normals)
    all_indices.extend([i + index_offset for i in sphere_indices])
    primitives.append({
        "material": 5,
        "firstIndex": index_offset,
        "indexCount": len(sphere_indices)
    })
    index_offset += len(sphere_positions) // 3
    
    pos_buffer = bytearray()
    for p in all_positions:
        pos_buffer += struct.pack('<f', p)
    
    norm_buffer = bytearray()
    for n in all_normals:
        norm_buffer += struct.pack('<f', n)
    
    idx_buffer = bytearray()
    for i in all_indices:
        idx_buffer += struct.pack('<I', i)
    
    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "LightFieldSH Example Generator"
        },
        "scene": 0,
        "scenes": [
            {"nodes": [0]}
        ],
        "nodes": [
            {
                "name": "CornellBox",
                "mesh": 0,
                "translation": [0, 0, 0]
            }
        ],
        "meshes": [
            {
                "name": "Scene",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1
                        },
                        "indices": 2,
                        "material": p["material"]
                    }
                    for p in primitives
                ]
            }
        ],
        "materials": materials,
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(all_positions) // 3,
                "type": "VEC3",
                "min": [-half, -half, -half],
                "max": [half, half, half]
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": len(all_normals) // 3,
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "componentType": 5125,
                "count": len(all_indices),
                "type": "SCALAR"
            }
        ],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": 0,
                "byteLength": len(pos_buffer),
                "target": 34962
            },
            {
                "buffer": 0,
                "byteOffset": len(pos_buffer),
                "byteLength": len(norm_buffer),
                "target": 34962
            },
            {
                "buffer": 0,
                "byteOffset": len(pos_buffer) + len(norm_buffer),
                "byteLength": len(idx_buffer),
                "target": 34963
            }
        ],
        "buffers": [
            {
                "uri": "cornell_box.bin",
                "byteLength": len(pos_buffer) + len(norm_buffer) + len(idx_buffer)
            }
        ]
    }
    
    os.makedirs("scenes", exist_ok=True)
    
    with open("scenes/cornell_box.gltf", "w") as f:
        json.dump(gltf, f, indent=2)
    
    with open("scenes/cornell_box.bin", "wb") as f:
        f.write(pos_buffer)
        f.write(norm_buffer)
        f.write(idx_buffer)
    
    print(f"Created Cornell Box scene: {len(all_indices) // 3} triangles")
    print(f"  - Materials: {len(materials)}")
    print(f"  - Saved to: scenes/cornell_box.gltf")

def create_sponza_like():
    pass

if __name__ == "__main__":
    create_cornell_box()
    print("\nDone! Use the scene with:")
    print("  ./lightfield_sh --input scenes/cornell_box.gltf --output output.shlf --res 16")
