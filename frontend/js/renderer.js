class Renderer {
    constructor(canvas) {
        this.canvas = canvas;
        this.gl = null;
        
        this.program = null;
        this.debugProgram = null;
        
        this.meshes = [];
        this.currentMesh = null;
        
        this.shTexture = null;
        this.shGridRes = { x: 0, y: 0, z: 0 };
        this.shGridMin = [0, 0, 0];
        this.shGridMax = [1, 1, 1];
        this.shOrder = 4;
        
        this.envMap = null;
        this.useEnvMap = false;
        
        this.exposure = 1.0;
        this.gamma = 2.2;
        
        this.showVolumeLight = false;
        this.volumeLightDensity = 1.0;
        this.volumeLightColor = [1.0, 0.8, 0.6];
        
        this.showDebugSlice = false;
        this.debugSliceIndex = 0.5;
        this.debugSliceMode = 1;
        this.debugCoeffIndex = 0;
        
        this.initialized = false;
        
        this.init();
    }
    
    init() {
        this.gl = this.canvas.getContext('webgl2', {
            antialias: true,
            alpha: false,
            preserveDrawingBuffer: false
        });
        
        if (!this.gl) {
            throw new Error('WebGL 2.0 is not supported');
        }
        
        const gl = this.gl;
        
        gl.getExtension('EXT_color_buffer_float');
        gl.getExtension('OES_texture_float_linear');
        
        this.createPrograms();
        this.createFullscreenQuad();
        this.setupDefaultState();
        
        this.initialized = true;
        
        console.log('WebGL 2.0 renderer initialized');
    }
    
    createPrograms() {
        const gl = this.gl;
        
        const vs = this.compileShader(gl.VERTEX_SHADER, Shaders.vertexShaderSource);
        const fs = this.compileShader(gl.FRAGMENT_SHADER, Shaders.fragmentShaderSource);
        
        this.program = this.linkProgram(vs, fs);
        
        this.getUniformLocations();
        this.getAttributeLocations();
        
        const fsVs = this.compileShader(gl.VERTEX_SHADER, Shaders.fullscreenVertexSource);
        const fsFs = this.compileShader(gl.FRAGMENT_SHADER, Shaders.debugFragmentSource);
        
        this.debugProgram = this.linkProgram(fsVs, fsFs);
    }
    
    compileShader(type, source) {
        const gl = this.gl;
        const shader = gl.createShader(type);
        
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            const info = gl.getShaderInfoLog(shader);
            const typeName = type === gl.VERTEX_SHADER ? 'Vertex' : 'Fragment';
            throw new Error(`${typeName} shader compilation error:\n${info}`);
        }
        
        return shader;
    }
    
    linkProgram(vertexShader, fragmentShader) {
        const gl = this.gl;
        const program = gl.createProgram();
        
        gl.attachShader(program, vertexShader);
        gl.attachShader(program, fragmentShader);
        gl.linkProgram(program);
        
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            const info = gl.getProgramInfoLog(program);
            throw new Error(`Program linking error:\n${info}`);
        }
        
        return program;
    }
    
    getUniformLocations() {
        const gl = this.gl;
        const p = this.program;
        
        this.uniforms = {
            uModelMatrix: gl.getUniformLocation(p, 'uModelMatrix'),
            uViewMatrix: gl.getUniformLocation(p, 'uViewMatrix'),
            uProjectionMatrix: gl.getUniformLocation(p, 'uProjectionMatrix'),
            uNormalMatrix: gl.getUniformLocation(p, 'uNormalMatrix'),
            
            uSHCoeffTexture: gl.getUniformLocation(p, 'uSHCoeffTexture'),
            uGridMin: gl.getUniformLocation(p, 'uGridMin'),
            uGridMax: gl.getUniformLocation(p, 'uGridMax'),
            uCameraPos: gl.getUniformLocation(p, 'uCameraPos'),
            uSHOrder: gl.getUniformLocation(p, 'uSHOrder'),
            
            uExposure: gl.getUniformLocation(p, 'uExposure'),
            uGamma: gl.getUniformLocation(p, 'uGamma'),
            
            uShowVolumeLight: gl.getUniformLocation(p, 'uShowVolumeLight'),
            uVolumeLightDensity: gl.getUniformLocation(p, 'uVolumeLightDensity'),
            uVolumeLightColor: gl.getUniformLocation(p, 'uVolumeLightColor'),
            
            uUseEnvMap: gl.getUniformLocation(p, 'uUseEnvMap'),
            uEnvMap: gl.getUniformLocation(p, 'uEnvMap')
        };
    }
    
    getAttributeLocations() {
        const gl = this.gl;
        const p = this.program;
        
        this.attributes = {
            aPosition: gl.getAttribLocation(p, 'aPosition'),
            aNormal: gl.getAttribLocation(p, 'aNormal'),
            aTexCoord: gl.getAttribLocation(p, 'aTexCoord')
        };
    }
    
    createFullscreenQuad() {
        const gl = this.gl;
        
        const positions = new Float32Array([
            -1, -1,
             1, -1,
            -1,  1,
             1,  1
        ]);
        
        this.quadVAO = gl.createVertexArray();
        gl.bindVertexArray(this.quadVAO);
        
        this.quadBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
        
        const posLoc = gl.getAttribLocation(this.debugProgram, 'aPosition');
        gl.enableVertexAttribArray(posLoc);
        gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);
        
        gl.bindVertexArray(null);
    }
    
    setupDefaultState() {
        const gl = this.gl;
        
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LEQUAL);
        
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);
        
        gl.clearColor(0.05, 0.07, 0.11, 1.0);
    }
    
    initSHVolume(resX, resY, resZ, min, max) {
        const gl = this.gl;
        
        this.shGridRes = { x: resX, y: resY, z: resZ };
        this.shGridMin = min;
        this.shGridMax = max;
        
        const bands = this.shOrder * this.shOrder;
        
        if (this.shTexture) {
            gl.deleteTexture(this.shTexture);
        }
        
        this.shTexture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_3D, this.shTexture);
        
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        
        const data = new Float32Array(resX * resY * bands * 3);
        data.fill(0);
        
        gl.texImage3D(
            gl.TEXTURE_3D,
            0,
            gl.RGB32F,
            resX,
            resY,
            bands,
            0,
            gl.RGB,
            gl.FLOAT,
            data
        );
        
        gl.bindTexture(gl.TEXTURE_3D, null);
        
        console.log(`SH 3D texture created: ${resX}x${resY}x${bands} (${bands} bands)`);
    }
    
    setSHVolumeData(data) {
        const gl = this.gl;
        
        if (!this.shTexture) return;
        
        const bands = this.shOrder * this.shOrder;
        const totalVoxels = this.shGridRes.x * this.shGridRes.y * this.shGridRes.z;
        
        const textureData = new Float32Array(this.shGridRes.x * this.shGridRes.y * bands * 3);
        
        for (let z = 0; z < this.shGridRes.z; z++) {
            for (let y = 0; y < this.shGridRes.y; y++) {
                for (let x = 0; x < this.shGridRes.x; x++) {
                    const voxelIdx = z * this.shGridRes.x * this.shGridRes.y + y * this.shGridRes.x + x;
                    
                    for (let band = 0; band < bands; band++) {
                        const srcIdx = (voxelIdx * bands + band) * 3;
                        const dstIdx = (band * this.shGridRes.y + y) * this.shGridRes.x + x;
                        
                        textureData[dstIdx * 3] = data[srcIdx];
                        textureData[dstIdx * 3 + 1] = data[srcIdx + 1];
                        textureData[dstIdx * 3 + 2] = data[srcIdx + 2];
                    }
                }
            }
        }
        
        gl.bindTexture(gl.TEXTURE_3D, this.shTexture);
        gl.texSubImage3D(
            gl.TEXTURE_3D,
            0,
            0, 0, 0,
            this.shGridRes.x,
            this.shGridRes.y,
            bands,
            gl.RGB,
            gl.FLOAT,
            textureData
        );
        gl.bindTexture(gl.TEXTURE_3D, null);
    }
    
    updateSHVoxel(x, y, z, coeffs) {
        const gl = this.gl;
        
        if (!this.shTexture) return;
        
        const bands = this.shOrder * this.shOrder;
        
        const data = new Float32Array(bands * 3);
        
        for (let band = 0; band < bands; band++) {
            data[band * 3] = coeffs[band * 3];
            data[band * 3 + 1] = coeffs[band * 3 + 1];
            data[band * 3 + 2] = coeffs[band * 3 + 2];
        }
        
        gl.bindTexture(gl.TEXTURE_3D, this.shTexture);
        
        for (let band = 0; band < bands; band++) {
            const bandData = new Float32Array(3);
            bandData[0] = coeffs[band * 3];
            bandData[1] = coeffs[band * 3 + 1];
            bandData[2] = coeffs[band * 3 + 2];
            
            gl.texSubImage3D(
                gl.TEXTURE_3D,
                0,
                x, y, band,
                1, 1, 1,
                gl.RGB,
                gl.FLOAT,
                bandData
            );
        }
        
        gl.bindTexture(gl.TEXTURE_3D, null);
    }
    
    createMesh(geometry) {
        const gl = this.gl;
        
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        
        const positionBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(geometry.positions), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(this.attributes.aPosition);
        gl.vertexAttribPointer(this.attributes.aPosition, 3, gl.FLOAT, false, 0, 0);
        
        const normalBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(geometry.normals), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(this.attributes.aNormal);
        gl.vertexAttribPointer(this.attributes.aNormal, 3, gl.FLOAT, false, 0, 0);
        
        const texCoordBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, texCoordBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(geometry.texCoords || []), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(this.attributes.aTexCoord);
        gl.vertexAttribPointer(this.attributes.aTexCoord, 2, gl.FLOAT, false, 0, 0);
        
        const indexBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(geometry.indices), gl.STATIC_DRAW);
        
        gl.bindVertexArray(null);
        
        const mesh = {
            vao,
            positionBuffer,
            normalBuffer,
            texCoordBuffer,
            indexBuffer,
            indexCount: geometry.indices.length,
            vertexCount: geometry.positions.length / 3,
            boundingBox: this.computeBoundingBox(geometry.positions)
        };
        
        this.meshes.push(mesh);
        
        return mesh;
    }
    
    computeBoundingBox(positions) {
        let min = [Infinity, Infinity, Infinity];
        let max = [-Infinity, -Infinity, -Infinity];
        
        for (let i = 0; i < positions.length; i += 3) {
            min[0] = Math.min(min[0], positions[i]);
            min[1] = Math.min(min[1], positions[i + 1]);
            min[2] = Math.min(min[2], positions[i + 2]);
            
            max[0] = Math.max(max[0], positions[i]);
            max[1] = Math.max(max[1], positions[i + 1]);
            max[2] = Math.max(max[2], positions[i + 2]);
        }
        
        return { min, max };
    }
    
    createCube() {
        const size = 1;
        const positions = [
            -size, -size,  size,  size, -size,  size,  size,  size,  size, -size,  size,  size,
             size, -size, -size, -size, -size, -size, -size,  size, -size,  size,  size, -size,
            -size,  size,  size,  size,  size,  size,  size,  size, -size, -size,  size, -size,
            -size, -size, -size,  size, -size, -size,  size, -size,  size, -size, -size,  size,
             size, -size,  size,  size, -size, -size,  size,  size, -size,  size,  size,  size,
            -size, -size, -size, -size, -size,  size, -size,  size,  size, -size,  size, -size
        ];
        
        const normals = [
             0,  0,  1,  0,  0,  1,  0,  0,  1,  0,  0,  1,
             0,  0, -1,  0,  0, -1,  0,  0, -1,  0,  0, -1,
             0,  1,  0,  0,  1,  0,  0,  1,  0,  0,  1,  0,
             0, -1,  0,  0, -1,  0,  0, -1,  0,  0, -1,  0,
             1,  0,  0,  1,  0,  0,  1,  0,  0,  1,  0,  0,
            -1,  0,  0, -1,  0,  0, -1,  0,  0, -1,  0,  0
        ];
        
        const texCoords = [];
        for (let i = 0; i < 24; i++) {
            texCoords.push(0, 0);
        }
        
        const indices = [
             0,  1,  2,  0,  2,  3,
             4,  5,  6,  4,  6,  7,
             8,  9, 10,  8, 10, 11,
            12, 13, 14, 12, 14, 15,
            16, 17, 18, 16, 18, 19,
            20, 21, 22, 20, 22, 23
        ];
        
        return this.createMesh({ positions, normals, texCoords, indices });
    }
    
    createPlane(size = 10) {
        const positions = [
            -size, 0, -size,
             size, 0, -size,
             size, 0,  size,
            -size, 0,  size
        ];
        
        const normals = [
            0, 1, 0,
            0, 1, 0,
            0, 1, 0,
            0, 1, 0
        ];
        
        const texCoords = [
            0, 0,
            1, 0,
            1, 1,
            0, 1
        ];
        
        const indices = [0, 1, 2, 0, 2, 3];
        
        return this.createMesh({ positions, normals, texCoords, indices });
    }
    
    createSphere(radius = 1, segments = 32, rings = 16) {
        const positions = [];
        const normals = [];
        const texCoords = [];
        const indices = [];
        
        for (let y = 0; y <= rings; y++) {
            const phi = y * Math.PI / rings;
            const sinPhi = Math.sin(phi);
            const cosPhi = Math.cos(phi);
            
            for (let x = 0; x <= segments; x++) {
                const theta = x * 2 * Math.PI / segments;
                const sinTheta = Math.sin(theta);
                const cosTheta = Math.cos(theta);
                
                const px = cosTheta * sinPhi;
                const py = cosPhi;
                const pz = sinTheta * sinPhi;
                
                positions.push(px * radius, py * radius, pz * radius);
                normals.push(px, py, pz);
                texCoords.push(x / segments, y / rings);
            }
        }
        
        for (let y = 0; y < rings; y++) {
            for (let x = 0; x < segments; x++) {
                const i = y * (segments + 1) + x;
                const i1 = i + segments + 1;
                
                indices.push(i, i1, i + 1);
                indices.push(i1, i1 + 1, i + 1);
            }
        }
        
        return this.createMesh({ positions, normals, texCoords, indices });
    }
    
    render(camera) {
        const gl = this.gl;
        
        this.resize();
        
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        
        if (this.showDebugSlice) {
            this.renderDebugSlice();
        } else {
            this.renderScene(camera);
        }
    }
    
    renderScene(camera) {
        const gl = this.gl;
        
        gl.useProgram(this.program);
        
        const viewMatrix = camera.getViewMatrix();
        const projMatrix = camera.getProjectionMatrix();
        const modelMatrix = mat4.create();
        const normalMatrix = mat3.create();
        
        mat3.fromMat4(normalMatrix, modelMatrix);
        mat3.invert(normalMatrix, normalMatrix);
        mat3.transpose(normalMatrix, normalMatrix);
        
        gl.uniformMatrix4fv(this.uniforms.uViewMatrix, false, viewMatrix);
        gl.uniformMatrix4fv(this.uniforms.uProjectionMatrix, false, projMatrix);
        gl.uniformMatrix4fv(this.uniforms.uModelMatrix, false, modelMatrix);
        gl.uniformMatrix3fv(this.uniforms.uNormalMatrix, false, normalMatrix);
        
        const camPos = camera.getPosition();
        gl.uniform3fv(this.uniforms.uCameraPos, camPos);
        
        gl.uniform3fv(this.uniforms.uGridMin, this.shGridMin);
        gl.uniform3fv(this.uniforms.uGridMax, this.shGridMax);
        gl.uniform1i(this.uniforms.uSHOrder, this.shOrder);
        
        gl.uniform1f(this.uniforms.uExposure, this.exposure);
        gl.uniform1f(this.uniforms.uGamma, this.gamma);
        
        gl.uniform1i(this.uniforms.uShowVolumeLight, this.showVolumeLight);
        gl.uniform1f(this.uniforms.uVolumeLightDensity, this.volumeLightDensity);
        gl.uniform3fv(this.uniforms.uVolumeLightColor, this.volumeLightColor);
        
        gl.uniform1i(this.uniforms.uUseEnvMap, this.useEnvMap && this.envMap !== null);
        
        if (this.shTexture) {
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_3D, this.shTexture);
            gl.uniform1i(this.uniforms.uSHCoeffTexture, 0);
        }
        
        if (this.envMap && this.useEnvMap) {
            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_CUBE_MAP, this.envMap);
            gl.uniform1i(this.uniforms.uEnvMap, 1);
        }
        
        for (const mesh of this.meshes) {
            gl.bindVertexArray(mesh.vao);
            gl.drawElements(gl.TRIANGLES, mesh.indexCount, gl.UNSIGNED_INT, 0);
        }
        
        gl.bindVertexArray(null);
    }
    
    renderDebugSlice() {
        const gl = this.gl;
        
        if (!this.shTexture) return;
        
        gl.useProgram(this.debugProgram);
        
        const uSHCoeffTexture = gl.getUniformLocation(this.debugProgram, 'uSHCoeffTexture');
        const uSliceIndex = gl.getUniformLocation(this.debugProgram, 'uSliceIndex');
        const uSliceMode = gl.getUniformLocation(this.debugProgram, 'uSliceMode');
        const uCoeffIndex = gl.getUniformLocation(this.debugProgram, 'uCoeffIndex');
        const uSHOrder = gl.getUniformLocation(this.debugProgram, 'uSHOrder');
        
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_3D, this.shTexture);
        gl.uniform1i(uSHCoeffTexture, 0);
        
        gl.uniform1f(uSliceIndex, this.debugSliceIndex);
        gl.uniform1i(uSliceMode, this.debugSliceMode);
        gl.uniform1i(uCoeffIndex, this.debugCoeffIndex);
        gl.uniform1i(uSHOrder, this.shOrder);
        
        gl.bindVertexArray(this.quadVAO);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.bindVertexArray(null);
    }
    
    resize() {
        const gl = this.gl;
        const canvas = this.canvas;
        
        const dpr = window.devicePixelRatio || 1;
        const width = canvas.clientWidth * dpr;
        const height = canvas.clientHeight * dpr;
        
        if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
            gl.viewport(0, 0, width, height);
        }
    }
    
    setExposure(value) {
        this.exposure = value;
    }
    
    setGamma(value) {
        this.gamma = value;
    }
    
    setShowVolumeLight(show) {
        this.showVolumeLight = show;
    }
    
    setVolumeLightDensity(density) {
        this.volumeLightDensity = density;
    }
    
    setVolumeLightColor(color) {
        this.volumeLightColor = color;
    }
    
    setUseEnvMap(use) {
        this.useEnvMap = use;
    }
    
    setShowDebugSlice(show) {
        this.showDebugSlice = show;
    }
    
    setDebugSliceIndex(index) {
        this.debugSliceIndex = index;
    }
    
    setDebugSliceMode(mode) {
        this.debugSliceMode = mode;
    }
    
    setDebugCoeffIndex(index) {
        this.debugCoeffIndex = index;
    }
    
    setCurrentMesh(mesh) {
        this.currentMesh = mesh;
    }
    
    clearMeshes() {
        const gl = this.gl;
        
        for (const mesh of this.meshes) {
            gl.deleteVertexArray(mesh.vao);
            gl.deleteBuffer(mesh.positionBuffer);
            gl.deleteBuffer(mesh.normalBuffer);
            gl.deleteBuffer(mesh.texCoordBuffer);
            gl.deleteBuffer(mesh.indexBuffer);
        }
        
        this.meshes = [];
        this.currentMesh = null;
    }
    
    getStats() {
        let totalVertices = 0;
        let totalTriangles = 0;
        
        for (const mesh of this.meshes) {
            totalVertices += mesh.vertexCount;
            totalTriangles += mesh.indexCount / 3;
        }
        
        return {
            meshCount: this.meshes.length,
            totalVertices,
            totalTriangles,
            shResolution: this.shGridRes,
            shBands: this.shOrder * this.shOrder
        };
    }
    
    destroy() {
        const gl = this.gl;
        
        this.clearMeshes();
        
        if (this.shTexture) {
            gl.deleteTexture(this.shTexture);
            this.shTexture = null;
        }
        
        if (this.envMap) {
            gl.deleteTexture(this.envMap);
            this.envMap = null;
        }
        
        if (this.program) {
            gl.deleteProgram(this.program);
            this.program = null;
        }
        
        if (this.debugProgram) {
            gl.deleteProgram(this.debugProgram);
            this.debugProgram = null;
        }
    }
}
