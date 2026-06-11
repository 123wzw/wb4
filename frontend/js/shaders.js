const Shaders = {
    vertexShaderSource: `#version 300 es
precision highp float;

in vec3 aPosition;
in vec3 aNormal;
in vec2 aTexCoord;

uniform mat4 uModelMatrix;
uniform mat4 uViewMatrix;
uniform mat4 uProjectionMatrix;
uniform mat3 uNormalMatrix;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vTexCoord;
out vec3 vViewPos;

void main() {
    vec4 worldPos = uModelMatrix * vec4(aPosition, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = uNormalMatrix * aNormal;
    vTexCoord = aTexCoord;
    
    vec4 viewPos = uViewMatrix * worldPos;
    vViewPos = viewPos.xyz;
    
    gl_Position = uProjectionMatrix * viewPos;
}
`,

    fragmentShaderSource: `#version 300 es
precision highp float;
precision highp sampler3D;

in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vTexCoord;
in vec3 vViewPos;

uniform sampler3D uSHCoeffTexture;
uniform vec3 uGridMin;
uniform vec3 uGridMax;
uniform vec3 uCameraPos;
uniform float uExposure;
uniform float uGamma;
uniform int uSHOrder;
uniform bool uShowVolumeLight;
uniform float uVolumeLightDensity;
uniform vec3 uVolumeLightColor;

uniform bool uUseEnvMap;
uniform samplerCube uEnvMap;

out vec4 fragColor;

#define SH_ORDER 4
#define SH_COEFF_COUNT 16

float SH0(vec3 d) { return 0.2820947918; }
float SH1(vec3 d) { return -0.4886025119 * d.y; }
float SH2(vec3 d) { return 0.4886025119 * d.z; }
float SH3(vec3 d) { return -0.4886025119 * d.x; }
float SH4(vec3 d) { return 1.0925484306 * d.x * d.y; }
float SH5(vec3 d) { return -1.0925484306 * d.y * d.z; }
float SH6(vec3 d) { return 0.3153915653 * (3.0 * d.z * d.z - 1.0); }
float SH7(vec3 d) { return -1.0925484306 * d.x * d.z; }
float SH8(vec3 d) { return 0.5462742153 * (d.x * d.x - d.y * d.y); }
float SH9(vec3 d) { return -0.5900435865 * d.y * (3.0 * d.x * d.x - d.y * d.y); }
float SH10(vec3 d) { return 2.8906114426 * d.x * d.y * d.z; }
float SH11(vec3 d) { return -0.4570457995 * d.y * (4.0 * d.z * d.z - d.x * d.x - d.y * d.y); }
float SH12(vec3 d) { return 0.3731763324 * d.z * (5.0 * d.z * d.z - 3.0); }
float SH13(vec3 d) { return -0.4570457995 * d.x * (4.0 * d.z * d.z - d.x * d.x - d.y * d.y); }
float SH14(vec3 d) { return 1.4453057213 * d.z * (d.x * d.x - d.y * d.y); }
float SH15(vec3 d) { return -0.5900435865 * d.x * (d.x * d.x - 3.0 * d.y * d.y); }

void evalSHBasis(vec3 dir, out float basis[16]) {
    basis[0] = SH0(dir);
    basis[1] = SH1(dir);
    basis[2] = SH2(dir);
    basis[3] = SH3(dir);
    basis[4] = SH4(dir);
    basis[5] = SH5(dir);
    basis[6] = SH6(dir);
    basis[7] = SH7(dir);
    basis[8] = SH8(dir);
    basis[9] = SH9(dir);
    basis[10] = SH10(dir);
    basis[11] = SH11(dir);
    basis[12] = SH12(dir);
    basis[13] = SH13(dir);
    basis[14] = SH14(dir);
    basis[15] = SH15(dir);
}

vec3 reconstructSH(sampler3D tex, vec3 uvw) {
    float basis[16];
    vec3 normal = normalize(vNormal);
    evalSHBasis(normal, basis);
    
    vec3 result = vec3(0.0);
    
    for (int i = 0; i < 16; i++) {
        float coeffR = float(i) / 16.0 + 0.5 / 16.0;
        vec4 shData = texture(tex, vec3(uvw.xy, uvw.z * 16.0 + float(i)));
        result += shData.rgb * basis[i];
    }
    
    return result;
}

vec3 sampleSHCoeffs(sampler3D tex, vec3 uvw, int band) {
    float depth = (float(band) + 0.5) / 16.0;
    return texture(tex, vec3(uvw.xy, uvw.z * 0.5 + depth * 0.5)).rgb;
}

vec3 reconstructIrradiance(vec3 uvw, vec3 normal) {
    float basis[16];
    evalSHBasis(normal, basis);
    
    float windowCoeffs[16];
    for (int l = 0; l < 4; l++) {
        float x = float(l) * 0.85 / 4.0;
        float window = 1.0;
        if (l > 0) {
            float pix = 3.14159265359 * x;
            window = sin(pix) / pix;
        }
        int startIdx = l * l;
        int endIdx = (l + 1) * (l + 1);
        for (int i = startIdx; i < endIdx && i < 16; i++) {
            windowCoeffs[i] = window;
        }
    }
    
    vec3 irradiance = vec3(0.0);
    
    ivec3 gridSize = textureSize(uSHCoeffTexture, 0);
    int bands = gridSize.z;
    
    vec3 texCoord = uvw;
    texCoord.z = uvw.z * float(bands) / 16.0;
    
    float edgeDist = min(min(min(uvw.x, 1.0 - uvw.x), min(uvw.y, 1.0 - uvw.y)), min(uvw.z, 1.0 - uvw.z));
    float edgeBlend = smoothstep(0.0, 0.05, edgeDist);
    
    for (int i = 0; i < 16; i++) {
        float depth = (float(i) + 0.5) / float(bands);
        vec3 coeff = texture(uSHCoeffTexture, vec3(texCoord.xy, depth)).rgb;
        
        float window = windowCoeffs[i];
        
        float l = float(floor(sqrt(float(i))));
        float damping = exp(-l * l * 0.08);
        
        irradiance += coeff * basis[i] * window * damping;
    }
    
    irradiance = mix(irradiance * 0.7, irradiance, edgeBlend);
    
    return max(irradiance, 0.0);
}

vec3 getGridUVW(vec3 worldPos) {
    return clamp((worldPos - uGridMin) / (uGridMax - uGridMin), 0.0, 1.0);
}

float volumeLight(vec3 worldPos, vec3 viewDir) {
    vec3 uvw = getGridUVW(worldPos);
    float density = 0.0;
    
    ivec3 gridSize = textureSize(uSHCoeffTexture, 0);
    int bands = gridSize.z;
    
    float totalIntensity = 0.0;
    for (int i = 0; i < 16; i++) {
        float depth = (float(i) + 0.5) / float(bands);
        vec3 coeff = texture(uSHCoeffTexture, vec3(uvw.xy, depth)).rgb;
        totalIntensity += length(coeff);
    }
    
    density = totalIntensity / 16.0 * uVolumeLightDensity;
    
    return density;
}

vec3 tonemapACES(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 normal = normalize(vNormal);
    vec3 uvw = getGridUVW(vWorldPos);
    
    vec3 irradiance = reconstructIrradiance(uvw, normal);
    
    vec3 viewDir = normalize(uCameraPos - vWorldPos);
    
    vec3 color = irradiance / 3.14159265359;
    
    if (uUseEnvMap) {
        vec3 reflectDir = reflect(-viewDir, normal);
        vec3 envColor = texture(uEnvMap, reflectDir).rgb;
        color += envColor * 0.1;
    }
    
    if (uShowVolumeLight) {
        float volLight = volumeLight(vWorldPos, viewDir);
        color += uVolumeLightColor * volLight;
    }
    
    color *= uExposure;
    
    color = tonemapACES(color);
    
    color = pow(color, vec3(1.0 / uGamma));
    
    fragColor = vec4(color, 1.0);
}
`,

    fullscreenVertexSource: `#version 300 es
precision highp float;

in vec2 aPosition;
out vec2 vUV;

void main() {
    vUV = aPosition * 0.5 + 0.5;
    gl_Position = vec4(aPosition, 0.0, 1.0);
}
`,

    debugFragmentSource: `#version 300 es
precision highp float;
precision highp sampler3D;

in vec2 vUV;

uniform sampler3D uSHCoeffTexture;
uniform float uSliceIndex;
uniform int uSliceMode;
uniform int uCoeffIndex;
uniform int uSHOrder;

out vec4 fragColor;

void main() {
    ivec3 gridSize = textureSize(uSHCoeffTexture, 0);
    int bands = gridSize.z;
    
    float depth;
    
    if (uSliceMode == 0) {
        depth = (float(uCoeffIndex) + 0.5) / float(bands);
    } else {
        depth = uSliceIndex;
    }
    
    vec3 uvw = vec3(vUV, depth);
    vec3 coeff = texture(uSHCoeffTexture, uvw).rgb;
    
    if (uSliceMode == 0) {
        float intensity = dot(coeff, vec3(0.299, 0.587, 0.114));
        fragColor = vec4(coeff, 1.0);
    } else {
        float totalIntensity = 0.0;
        for (int i = 0; i < 16; i++) {
            float d = (float(i) + 0.5) / float(bands);
            vec3 c = texture(uSHCoeffTexture, vec3(vUV, d)).rgb;
            totalIntensity += length(c);
        }
        totalIntensity /= 16.0;
        fragColor = vec4(vec3(totalIntensity), 1.0);
    }
}
`
};
