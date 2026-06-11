# Light Field SH - 光场球谐渲染系统

一个结合路径追踪和光子映射的预计算光场渲染系统，使用 4 阶球谐函数（Spherical Harmonics）压缩光照数据，在浏览器中实现实时交互渲染。

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    前端 (WebGL 2.0)                      │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────┐   │
│  │ 相机控制  │  │ 渲染器   │  │ SH 流式加载器       │   │
│  └──────────┘  └──────────┘  └────────────────────┘   │
│           ↑              ↑                            │
│           │              │ 3D 纹理                   │
└───────────┼──────────────┼────────────────────────────┘
            │              │
     HTTP/2 流式传输       │
            │              │
┌───────────▼──────────────▼────────────────────────────┐
│                   后端 (C++/CUDA)                       │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────┐   │
│  │ glTF 加载 │  │光子映射  │  │ 球谐投影            │   │
│  └──────────┘  └──────────┘  └────────────────────┘   │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────┐   │
│  │ 路径追踪  │  │ BVH 加速 │  │ HTTP/2 服务器       │   │
│  └──────────┘  └──────────┘  └────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

## 主要特性

### 后端
- **光子映射**：支持全局光照、焦散、体积光
- **路径追踪**：蒙特卡洛光线追踪，支持漫反射、镜面、折射
- **CUDA 加速**：GPU 加速光子发射和球谐投影
- **球谐压缩**：4 阶球谐函数（16 个系数）压缩光场数据
- **BVH 加速**：SAH 构建的 BVH 加速结构，支持 10 万+ 三角面
- **glTF 支持**：完整的 glTF 2.0 加载器（.gltf/.glb）
- **HTTP/2 流式传输**：分块推送 SH 系数数据

### 前端
- **WebGL 2.0 实时渲染**：GPU 上实时重建辐照度
- **4 阶球谐函数**：片元着色器中计算 SH 基函数
- **3D 纹理存储**：RGB32F 浮点纹理存储 SH 系数体素
- **双相机模式**：轨道式 + 第一人称，可切换
- **流式加载**：支持 HTTP 流式接收 SH 数据
- **调试视图**：SH 切片可视化，系数索引查看
- **后处理**：ACES 色调映射、Gamma 校正

## 目录结构

```
wb4/
├── include/                    # 头文件
│   ├── scene.h
│   ├── photon_map.h
│   ├── spherical_harmonics.h
│   ├── path_tracer.h
│   ├── sh_export.h
│   ├── http2_server.h
│   ├── irradiance_renderer.h
│   ├── cuda_utils.h
│   └── net_utils.h
├── src/                        # 源文件
│   ├── main.cpp
│   ├── core/
│   │   ├── scene.cpp
│   │   ├── photon_map.cpp
│   │   ├── spherical_harmonics.cpp
│   │   └── path_tracer.cpp
│   ├── io/
│   │   ├── gltf_loader.cpp
│   │   └── sh_export.cpp
│   ├── server/
│   │   └── http2_server.cpp
│   ├── renderer/
│   │   └── irradiance_renderer.cpp
│   ├── cuda/
│   │   ├── cuda_utils.cpp
│   │   ├── photon_map_cuda.cu
│   │   ├── sh_project_cuda.cu
│   │   └── path_tracer_cuda.cu
│   └── net_utils.cpp
├── frontend/                   # 前端代码
│   ├── index.html
│   ├── css/
│   │   └── style.css
│   └── js/
│       ├── renderer.js
│       ├── shaders.js
│       ├── camera.js
│       └── streaming.js
├── scripts/                    # 脚本
│   └── generate_example_scene.py
├── scenes/                     # 示例场景
└── CMakeLists.txt
```

## 快速开始

### 编译后端

```bash
mkdir build
cd build
cmake ..
make -j8
```

### 生成示例场景

```bash
python scripts/generate_example_scene.py
```

### 预计算光场

```bash
./lightfield_sh \
    --input scenes/cornell_box.gltf \
    --output cornell.shlf \
    --res 32 \
    --photons 500000 \
    --bounces 6 \
    --spp 32
```

### 启动服务器

```bash
./lightfield_sh \
    --input scenes/cornell_box.gltf \
    --server \
    --port 8443 \
    --res 32 \
    --photons 500000
```

### 打开前端

直接在浏览器中打开 `frontend/index.html`，或通过 HTTP 服务器访问：

```bash
cd frontend
python -m http.server 8080
# 访问 http://localhost:8080
```

## 技术细节

### 球谐函数表示

使用 4 阶实球谐函数（Real Spherical Harmonics），共 16 个系数：

```
l=0: Y₀⁰                          (1 个系数)
l=1: Y₁⁻¹, Y₁⁰, Y₁¹               (3 个系数)
l=2: Y₂⁻², Y₂⁻¹, Y₂⁰, Y₂¹, Y₂²    (5 个系数)
l=3: Y₃⁻³, ..., Y₃³               (7 个系数)
```

漫反射辐照度通过余弦卷积获得：
```
E_l = A_l * L_l
其中 A_0 = π, A_1 = 2π/3, A_2 = π/4, A_3 = 0
```

### 光子映射流程

1. 从光源发射光子（支持面光源、点光源）
2. 光子在场景中反弹，存储在相交点
3. 构建 KD 树加速最近邻搜索
4. 渲染时使用最近邻光子估计辐照度

### 体素化光场

将场景空间均匀离散化为 3D 网格，每个体素存储入射光场的 SH 系数：

- **分辨率**：可调，通常 16³ ~ 64³
- **数据格式**：每个体素 16 × RGB = 48 个 float
- **存储方式**：3D 纹理（GPU）/ 二进制文件（磁盘）

### HTTP/2 流式传输

- 协议：HTTP/2 over TLS
- 数据格式：二进制 SH 体素数据
- 传输方式：分块推送，支持 SERVER PUSH
- 块大小：64KB 或一个 Z 切片

## 性能参考

| 场景 | 三角面数 | SH 分辨率 | 光子数 | 预计算时间 | 数据大小 |
|------|----------|-----------|--------|-----------|----------|
| Cornell Box | 30 | 16³ | 100K | ~30s | ~3MB |
| Sponza | 100K | 32³ | 1M | ~30min | ~24MB |
| 复杂场景 | 500K | 64³ | 5M | ~2h | ~192MB |

*注：时间基于中端 GPU（RTX 3070），CPU 会慢 10-20 倍*

## 文件格式说明

### SH 体积文件格式 (.shlf)

```
┌────────────────────────────────────┐
│  Header (64 bytes)                  │
│  ┌─────────────────────────────────┤
│  │ Magic: 'SHLF' (0x53484C46)     │ 4 bytes
│  ├─────────────────────────────────┤
│  │ Version: 1                      │ 4 bytes
│  ├─────────────────────────────────┤
│  │ SH Order: 4                     │ 4 bytes
│  ├─────────────────────────────────┤
│  │ Resolution X/Y/Z                │ 12 bytes
│  ├─────────────────────────────────┤
│  │ Bounding Box min/max            │ 24 bytes
│  ├─────────────────────────────────┤
│  │ Total coefficients              │ 8 bytes
│  └─────────────────────────────────┘
│  Data (逐体素存储)                  │
│  每个体素: [c0_r, c0_g, c0_b, ...] │
│  顺序: z * res_x*res_y + y*res_x + x│
└────────────────────────────────────┘
```

## 依赖项

### 后端
- C++17 编译器
- CUDA Toolkit 11+
- CMake 3.18+
- OpenGL / GLEW / GLFW
- nghttp2 (HTTP/2)
- OpenSSL (TLS)
- tinygltf (glTF 加载)
- GLM (数学库)

### 前端
- 支持 WebGL 2.0 的浏览器
- 无外部依赖（纯原生 WebGL）

## 许可证

MIT License
