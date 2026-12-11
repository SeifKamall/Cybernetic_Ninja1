"""Ghostrunner: Dharma Protocol — AAA ModernGL 3.3+ Deferred-Style PBR & HDR Renderer.

Upgrades over the prototype renderer:
- Real-time 2048x2048 Directional Shadow Mapping with 3x3 PCF soft shadows
- Cook-Torrance PBR shading (GGX specular, Schlick Fresnel, wet rain-ripple reflections)
- Up to 16 dynamic real-time neon point lights (bolts, shurikens, lasers, anchors, katana flash)
- Full HDR Float16 (RGBA16F) multi-pass Post-Processing Pipeline:
    * Depth-based Screen-Space Ambient Occlusion (SSAO)
    * Half-res HDR Bright-Pass + 6-pass Ping-Pong Gaussian Bloom
    * ACES Filmic Tone Mapping + FXAA Anti-Aliasing
    * Dynamic Speed Radial Blur, Chromatic Aberration, Hit-Flash & Sensory Boost Grading
- GPU Instancing for 180 neon rain streaks, 48 flying megacity traffic trails, and all sparks
- Optional PyGLM C++-accelerated matrix math & glTF 2.0 (.glb) model loading (with fallbacks)
- Dirty-tracked HUD compositing over the post-processed HDR framebuffer
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import moderngl
import pygame

try:
    import glm
    HAS_GLM = True
except ImportError:
    HAS_GLM = False

from asset_loader import load_glb_vertex_array

MAX_PT_LIGHTS = 16
SHADOW_RES = 2048


# ----------------------------------------------------------------------------
# Matrix helpers (PyGLM-accelerated when available, NumPy fallback)
# ----------------------------------------------------------------------------

def perspective(fovy_deg, aspect, near, far):
    if HAS_GLM:
        return np.array(glm.perspective(glm.radians(fovy_deg), aspect, near, far), dtype=np.float32).T
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def ortho(left, right, bottom, top, near, far):
    m = np.identity(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


def look_at(eye, target, up):
    f = target - eye
    n = float(np.linalg.norm(f))
    f = f / max(n, 1e-6)
    u = up
    if abs(float(np.dot(f, u))) > 0.995:
        u = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    s = np.cross(f, u)
    s = s / max(float(np.linalg.norm(s)), 1e-6)
    u = np.cross(s, f)
    m = np.identity(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[0, 3], m[1, 3], m[2, 3] = -np.dot(s, eye), -np.dot(u, eye), np.dot(f, eye)
    return m


def translate(x, y, z):
    m = np.identity(4, dtype=np.float32)
    m[:3, 3] = (x, y, z)
    return m


def scale(x, y, z):
    return np.diag([x, y, z, 1.0]).astype(np.float32)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float32)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=np.float32)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)


def _m(mat):
    return np.ascontiguousarray(mat.T, dtype=np.float32).tobytes()


# ----------------------------------------------------------------------------
# Shaders (OpenGL 3.3 Core)
# ----------------------------------------------------------------------------

SHADOW_VS = """
#version 330
in vec3 in_pos;
uniform mat4 u_light_vp;
uniform mat4 u_model;
void main() {
    gl_Position = u_light_vp * u_model * vec4(in_pos, 1.0);
}
"""

SHADOW_FS = """
#version 330
void main() {
    // Depth written automatically to 2048x2048 shadow texture
}
"""

SKY_VS = """
#version 330
in vec2 in_pos;
out vec2 v_ndc;
void main() {
    v_ndc = in_pos;
    gl_Position = vec4(in_pos, 0.9999, 1.0);
}
"""

SKY_FS = """
#version 330
in vec2 v_ndc;
uniform vec3 u_fwd;
uniform vec3 u_right;
uniform vec3 u_up;
uniform float u_tan_half_fov;
uniform float u_aspect;
uniform vec3 u_sky_top;
uniform vec3 u_sky_horizon;
uniform vec3 u_sun_col;
uniform vec3 u_light;
uniform float u_slowmo;
uniform float u_time;
out vec4 f_color;
void main() {
    vec3 dir = normalize(
        u_fwd
        + u_right * (v_ndc.x * u_aspect * u_tan_half_fov)
        + u_up * (v_ndc.y * u_tan_half_fov)
    );
    float h = clamp(dir.y, 0.0, 1.0);
    vec3 col = mix(u_sky_horizon, u_sky_top, pow(h, 0.52));
    if (dir.y < 0.0) {
        vec3 abyss = u_sky_horizon * 0.42 + u_sun_col * 0.11 + vec3(0.02, 0.03, 0.07);
        col = mix(u_sky_horizon, abyss, clamp(-dir.y * 2.2, 0.0, 1.0));
    }
    // Volumetric megacity horizon glow + subtle drifting cyberpunk smog clouds
    float cloud = sin(dir.x * 9.0 + u_time * 0.08) * cos(dir.z * 7.5 - u_time * 0.05);
    float band = exp(-abs(dir.y - 0.03) * 8.5) * (0.28 + 0.06 * cloud);
    col += u_sun_col * band;

    // HDR Cyber sun/moon halo (drives HDR bloom)
    float s = max(dot(dir, normalize(u_light)), 0.0);
    col += u_sun_col * (pow(s, 10.0) * 0.48 + pow(s, 160.0) * 2.20);

    vec3 slow_col = mix(col, vec3(col.r * 0.42, col.g * 0.96 + 0.08, col.b * 1.20 + 0.14), 0.55);
    col = mix(col, slow_col, u_slowmo);
    f_color = vec4(col, 1.0);
}
"""

WORLD_VS = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in vec3 in_col;
in vec3 in_acc;
in vec4 in_face;
in float in_emit;
in float in_kind;
uniform mat4 u_proj;
uniform mat4 u_view;
uniform mat4 u_model;
uniform mat4 u_light_vp;
out vec3 v_wpos;
out vec3 v_norm;
out vec3 v_col;
out vec3 v_acc;
out vec4 v_face;
out float v_emit;
out float v_kind;
out float v_dist;
out vec4 v_light_pos;
void main() {
    vec4 w = u_model * vec4(in_pos, 1.0);
    vec4 vp = u_view * w;
    v_wpos = w.xyz;
    v_norm = mat3(transpose(inverse(u_model))) * in_norm;
    v_col = in_col;
    v_acc = in_acc;
    v_face = in_face;
    v_emit = in_emit;
    v_kind = in_kind;
    v_dist = length(vp.xyz);
    v_light_pos = u_light_vp * w;
    gl_Position = u_proj * vp;
}
"""

WORLD_FS = f"""
#version 330
in vec3 v_wpos;
in vec3 v_norm;
in vec3 v_col;
in vec3 v_acc;
in vec4 v_face;
in float v_emit;
in float v_kind;
in float v_dist;
in vec4 v_light_pos;

uniform vec3 u_light;
uniform vec3 u_cam_pos;
uniform vec3 u_sky_top;
uniform vec3 u_sky_horizon;
uniform vec3 u_fog_col;
uniform vec3 u_tint;
uniform float u_time;
uniform float u_edges;
uniform float u_fog;
uniform float u_emit_add;
uniform float u_spec;
uniform float u_slowmo;
uniform float u_use_shadow;
uniform sampler2D u_shadow_map;

uniform int u_num_pts;
uniform vec3 u_pt_pos[{MAX_PT_LIGHTS}];
uniform vec3 u_pt_col[{MAX_PT_LIGHTS}];
uniform float u_pt_rad[{MAX_PT_LIGHTS}];

out vec4 f_color;

const float PI = 3.14159265;

float hash21(vec2 p) {{
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}}

// Cook-Torrance GGX PBR helpers
float DistributionGGX(vec3 N, vec3 H, float roughness) {{
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 0.0001);
}}

float GeometrySmith(float NdotV, float NdotL, float roughness) {{
    float k = ((roughness + 1.0) * (roughness + 1.0)) / 8.0;
    float g1 = NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
    float g2 = NdotL / max(NdotL * (1.0 - k) + k, 0.0001);
    return g1 * g2;
}}

vec3 FresnelSchlick(float cosTheta, vec3 F0) {{
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}}

float sampleShadowPCF(vec4 lp, vec3 N, vec3 L) {{
    if (u_use_shadow < 0.5) return 1.0;
    vec3 proj = lp.xyz / max(lp.w, 0.0001);
    proj = proj * 0.5 + 0.5;
    if (proj.x <= 0.01 || proj.x >= 0.99 || proj.y <= 0.01 || proj.y >= 0.99 || proj.z > 0.999) {{
        return 1.0;
    }}
    float bias = max(0.0024 * (1.0 - max(dot(N, L), 0.0)), 0.0007);
    vec2 texel = 1.0 / vec2({SHADOW_RES}.0);
    float vis = 0.0;
    for (int x = -1; x <= 1; ++x) {{
        for (int y = -1; y <= 1; ++y) {{
            float d = texture(u_shadow_map, proj.xy + vec2(float(x), float(y)) * texel).r;
            vis += (proj.z - bias <= d) ? 1.0 : 0.0;
        }}
    }}
    return vis / 9.0;
}}

// Procedural raindrop ripples on wet cyberpunk rooftops
vec3 rainPerturbNormal(vec3 N, vec2 wp, float t) {{
    vec2 cell = floor(wp * 0.95);
    vec2 loc = fract(wp * 0.95) - 0.5;
    float seed = hash21(cell);
    float phase = fract(t * (0.85 + seed * 0.55) + seed * 6.28);
    float r = length(loc);
    float ring = sin((r - phase * 0.48) * 34.0) * exp(-r * 6.5) * (1.0 - phase);
    vec2 grad = normalize(loc + vec2(1e-4)) * ring * 0.09;
    return normalize(vec3(N.x + grad.x, N.y, N.z + grad.y));
}}

void main() {{
    vec3 n = normalize(v_norm);
    vec3 L = normalize(u_light);
    vec3 V = normalize(u_cam_pos - v_wpos);

    bool is_wet_deck = (n.y > 0.72 && u_edges > 0.5 && v_kind < 2.5);
    float puddle = 0.0;
    if (is_wet_deck) {{
        float n1 = sin(v_wpos.x * 0.35) * cos(v_wpos.z * 0.35);
        float n2 = sin((v_wpos.x + v_wpos.z) * 0.72);
        puddle = smoothstep(-0.15, 0.45, n1 * 0.6 + n2 * 0.4);
        n = rainPerturbNormal(n, v_wpos.xz, u_time);
    }}

    vec3 base = v_col * u_tint;
    vec3 acc = v_acc;
    float emit = v_emit + u_emit_add;
    float edge = 0.0;
    float roughness = clamp(0.62 - u_spec * 0.48 - puddle * 0.42, 0.08, 0.92);
    float metallic = clamp(u_spec * 0.65, 0.05, 0.92);

    if (u_edges > 0.5) {{
        vec2 g2 = abs(fract(v_face.xy * 0.5 - 0.5) - 0.5) / max(fwidth(v_face.xy * 0.5), vec2(1e-4));
        float panel = 1.0 - min(min(g2.x, g2.y), 1.0);
        vec2 g1 = abs(fract(v_face.xy - 0.5) - 0.5) / max(fwidth(v_face.xy), vec2(1e-4));
        float subgrid = 1.0 - min(min(g1.x, g1.y), 1.0);
        base *= 1.0 - (0.14 * panel + 0.05 * subgrid);
        roughness = clamp(roughness + panel * 0.22, 0.08, 0.95);

        float ed = min(min(v_face.x, v_face.z - v_face.x), min(v_face.y, v_face.w - v_face.y));
        float border_w = (v_kind > 0.5 && v_kind < 2.5) ? 0.13 : 0.09;
        edge = 1.0 - smoothstep(border_w * 0.52, border_w, ed);
        float inner = smoothstep(border_w, border_w + 0.18, ed);
        base *= mix(0.84, 1.0, inner);

        // Kind 1: Ledge — glowing crimson top rim
        if (v_kind > 0.5 && v_kind < 1.5) {{
            if (abs(n.y) < 0.5) {{
                float top_band = 1.0 - smoothstep(0.15, 0.25, v_face.w - v_face.y);
                edge = max(edge, top_band);
            }}
        }}
        // Kind 2: Holographic Wallrun billboard — scrolling neon chevrons
        else if (v_kind > 1.5 && v_kind < 2.5) {{
            if (abs(n.y) < 0.5) {{
                float cy = abs(v_face.y - v_face.w * 0.5);
                float chevron = fract((v_face.x * 0.45 + cy * 0.55) + u_time * 1.1);
                float stripe = smoothstep(0.74, 0.85, chevron) * (1.0 - smoothstep(0.92, 0.99, chevron));
                float mid_band = 1.0 - smoothstep(1.3, 3.0, cy);
                base = mix(base, acc, stripe * mid_band * 0.68);
                emit += stripe * mid_band * 0.85;
            }}
        }}
        // Kind 3: Plasma/Lava abyss — glowing molten veins
        else if (v_kind > 2.5 && v_kind < 3.5) {{
            float w1 = sin(v_wpos.x * 0.75 + u_time * 1.6) * cos(v_wpos.z * 0.85 - u_time * 1.1);
            float w2 = sin((v_wpos.x + v_wpos.z) * 1.35 - u_time * 2.0);
            float veins = smoothstep(0.15, 0.85, 0.5 + 0.32 * w1 + 0.25 * w2);
            vec3 crust = vec3(0.22, 0.03, 0.04);
            vec3 magma = mix(base, acc, veins);
            base = mix(crust, magma, 0.35 + 0.65 * veins);
            emit = 0.75 + 1.25 * veins;
        }}
        // Kind 4: Goal — pulsing cyber-uplink rings
        else if (v_kind > 3.5 && v_kind < 4.5) {{
            vec2 c_uv = (v_face.xy - v_face.zw * 0.5) / max(min(v_face.z, v_face.w) * 0.5, 0.1);
            float r = length(c_uv);
            float ring = smoothstep(0.60, 0.84, sin(r * 11.0 - u_time * 5.0));
            base = mix(base, acc, ring * 0.55);
            emit += ring * 0.95;
        }}
        // Kind 5: Guide — animated holographic runway chevrons
        else if (v_kind > 4.5 && v_kind < 5.5) {{
            float cx = abs(v_face.x - v_face.z * 0.5) / max(v_face.z * 0.5, 0.05);
            float chev = fract(v_face.y * 0.48 - cx * 0.48 + u_time * 1.35);
            float arrow = smoothstep(0.60, 0.72, chev) * (1.0 - smoothstep(0.84, 0.94, chev));
            base = mix(base * 0.38, acc, arrow);
            emit = 0.40 + arrow * 1.20;
        }}
        // Kind 6: Boost jump pad — fast concentric cyan updraft rings
        else if (v_kind > 5.5 && v_kind < 6.5) {{
            vec2 c_uv = (v_face.xy - v_face.zw * 0.5) / max(min(v_face.z, v_face.w) * 0.5, 0.1);
            float r = length(c_uv);
            float ring = smoothstep(0.50, 0.82, sin(r * 13.0 - u_time * 7.5));
            base = mix(base, acc, ring * 0.65);
            emit = 0.65 + ring * 1.15;
        }}
        // Kind 7: Surrounding Cyberpunk Skyscrapers — glowing procedural window bays
        else if (v_kind > 6.5) {{
            edge *= 0.42;
            if (abs(n.y) < 0.5) {{
                vec2 bay_size = vec2(2.4, 3.2);
                vec2 cell = floor(v_face.xy / bay_size);
                vec2 loc = fract(v_face.xy / bay_size);
                float in_win = step(0.16, loc.x) * step(loc.x, 0.84)
                             * step(0.24, loc.y) * step(loc.y, 0.78);
                float margin = step(1.2, v_face.y) * step(1.2, v_face.w - v_face.y)
                             * step(0.6, v_face.x) * step(0.6, v_face.z - v_face.x);
                float bseed = floor((v_wpos.x * 0.07 + v_wpos.z * 0.09) * 3.0);
                float rnd = hash21(cell + vec2(bseed, bseed * 1.7));
                float lit_win = step(0.54, rnd) * in_win * margin;
                float floor_band = smoothstep(0.0, 0.14, loc.y);
                base *= mix(0.72, 1.0, floor_band);
                vec3 warm = vec3(1.00, 0.82, 0.46);
                vec3 cool = vec3(0.32, 0.90, 1.00);
                vec3 wcol = (rnd > 0.84) ? acc : ((rnd > 0.68) ? warm : cool);
                float bright = 0.55 + 0.45 * fract(rnd * 17.3);
                base = mix(base, wcol * bright, lit_win * 0.92);
                emit += lit_win * (0.75 + 0.85 * bright);
                float dark_glass = (1.0 - lit_win) * in_win * margin;
                base = mix(base, base * 0.52 + u_sky_horizon * 0.16, dark_glass * 0.7);
            }}
        }}
    }}

    // PBR Directional Sun/Moon Light with 3x3 PCF Real-Time Shadow Map
    vec3 F0 = mix(vec3(0.04), base, metallic);
    float NdotV = max(dot(n, V), 0.001);
    float NdotL = max(dot(n, L), 0.0);
    vec3 H = normalize(L + V);
    float D = DistributionGGX(n, H, roughness);
    float G = GeometrySmith(NdotV, NdotL, roughness);
    vec3 F = FresnelSchlick(max(dot(H, V), 0.0), F0);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    vec3 specDir = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);

    float shadow = sampleShadowPCF(v_light_pos, n, L);
    vec3 sunRadiance = mix(vec3(0.82, 0.90, 1.0), vec3(1.0), 0.5) * 1.18;
    vec3 Lo = (kD * base / PI + specDir) * sunRadiance * NdotL * shadow;

    // Dynamic Cyberpunk Point Lights (bolts, lasers, shurikens, anchors, katana flash)
    for (int i = 0; i < u_num_pts; ++i) {{
        vec3 toP = u_pt_pos[i] - v_wpos;
        float dist = length(toP);
        float rad = u_pt_rad[i];
        if (dist >= rad) continue;
        vec3 Lp = toP / max(dist, 0.0001);
        float atten = clamp(1.0 - dist / rad, 0.0, 1.0);
        atten = atten * atten;
        float NdotLp = max(dot(n, Lp), 0.0);
        vec3 Hp = normalize(Lp + V);
        float Dp = DistributionGGX(n, Hp, roughness);
        float Gp = GeometrySmith(NdotV, NdotLp, roughness);
        vec3 Fp = FresnelSchlick(max(dot(Hp, V), 0.0), F0);
        vec3 kDp = (vec3(1.0) - Fp) * (1.0 - metallic);
        vec3 specP = (Dp * Gp * Fp) / max(4.0 * NdotV * NdotLp, 0.001);
        Lo += (kDp * base / PI + specP) * (u_pt_col[i] * 3.2 * atten) * NdotLp;
    }}

    // Hemisphere IBL Ambient + Wet Puddle Sky/Neon Reflections
    vec3 hemi = mix(u_sky_horizon * 0.36 + vec3(0.06), u_sky_top * 0.42 + vec3(0.30), n.y * 0.5 + 0.5);
    vec3 R = reflect(-V, n);
    vec3 envRefl = mix(u_sky_horizon * 0.9, u_sky_top * 1.15, clamp(R.y * 0.5 + 0.5, 0.0, 1.0));
    vec3 F_env = FresnelSchlick(NdotV, F0);
    float reflStrength = (1.0 - roughness) * (0.28 + puddle * 0.72);
    vec3 ambient = base * hemi * 0.95 + envRefl * F_env * reflStrength;

    // Rim backlight for sharp cyberpunk silhouette readability
    float rim = pow(1.0 - NdotV, 3.2) * 0.22;
    vec3 lit = ambient + Lo + u_sky_horizon * rim;

    // HDR Emissive neon edges & glowing materials (> 1.0 feeds Bloom!)
    vec3 trim_col = acc * (1.35 + emit * 0.85);
    vec3 c = mix(lit + base * emit * 1.25, trim_col, edge);

    if (u_slowmo > 0.01 && u_fog > 0.0001) {{
        vec3 sc = vec3(c.r * 0.65, c.g * 1.04 + 0.03, c.b * 1.22 + 0.06);
        c = mix(c, sc, u_slowmo * 0.55);
    }}

    float fog = 1.0 - exp(-v_dist * u_fog);
    f_color = vec4(mix(c, u_fog_col, clamp(fog * fog, 0.0, 1.0)), 1.0);
}}
"""

# GPU-Instanced Shader for 180+ Rain Streaks, 48+ Flying Traffic, and All Sparks
INST_VS = """
#version 330
in vec3 in_pos;
in vec4 in_m0;
in vec4 in_m1;
in vec4 in_m2;
in vec4 in_m3;
in vec3 in_col;
in float in_emit;

uniform mat4 u_proj;
uniform mat4 u_view;

out vec3 v_col;
out float v_emit;
out float v_dist;

void main() {
    mat4 model = mat4(in_m0, in_m1, in_m2, in_m3);
    vec4 wp = model * vec4(in_pos, 1.0);
    vec4 vp = u_view * wp;
    v_col = in_col;
    v_emit = in_emit;
    v_dist = length(vp.xyz);
    gl_Position = u_proj * vp;
}
"""

INST_FS = """
#version 330
in vec3 v_col;
in float v_emit;
in float v_dist;
uniform vec3 u_fog_col;
uniform float u_fog;
out vec4 f_color;
void main() {
    vec3 c = v_col * (1.0 + v_emit * 1.45);
    float fog = 1.0 - exp(-v_dist * u_fog * 0.65);
    f_color = vec4(mix(c, u_fog_col, clamp(fog * fog, 0.0, 0.92)), 1.0);
}
"""

# Fullscreen Post-Processing Shaders (Bloom Bright-Pass, Gaussian Blur, Final ACES + SSAO + FXAA)
QUAD_VS = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BRIGHT_FS = """
#version 330
in vec2 v_uv;
uniform sampler2D u_hdr;
out vec4 f_color;
void main() {
    vec3 c = texture(u_hdr, v_uv).rgb;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float soft = smoothstep(0.85, 1.65, lum);
    f_color = vec4(c * soft, 1.0);
}
"""

BLUR_FS = """
#version 330
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_dir;
out vec4 f_color;
void main() {
    vec2 texel = u_dir / vec2(textureSize(u_tex, 0));
    vec3 res = texture(u_tex, v_uv).rgb * 0.227027;
    res += texture(u_tex, v_uv + texel * 1.384615).rgb * 0.316216;
    res += texture(u_tex, v_uv - texel * 1.384615).rgb * 0.316216;
    res += texture(u_tex, v_uv + texel * 3.230769).rgb * 0.070270;
    res += texture(u_tex, v_uv - texel * 3.230769).rgb * 0.070270;
    f_color = vec4(res, 1.0);
}
"""

POST_FS = """
#version 330
in vec2 v_uv;
uniform sampler2D u_hdr;
uniform sampler2D u_bloom;
uniform sampler2D u_depth;
uniform vec2 u_res;
uniform float u_speed;
uniform float u_dash;
uniform float u_slowmo;
uniform float u_hit_flash;
uniform float u_time;
out vec4 f_color;

float linearDepth(float d) {
    float n = 0.05;
    float f = 680.0;
    float z = d * 2.0 - 1.0;
    return (2.0 * n * f) / max(f + n - z * (f - n), 0.0001);
}

// Fast depth-based Screen-Space Ambient Occlusion (SSAO)
float computeSSAO(vec2 uv) {
    float d0 = linearDepth(texture(u_depth, uv).r);
    if (d0 > 85.0) return 1.0;
    vec2 texel = (1.0 / u_res) * clamp(14.0 / max(d0, 1.0), 1.5, 5.5);
    float occ = 0.0;
    const vec2 offs[8] = vec2[8](
        vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
        vec2( 0.7,  0.7), vec2(-0.7,  0.7), vec2( 0.7, -0.7), vec2(-0.7, -0.7)
    );
    for (int i = 0; i < 8; ++i) {
        float ds = linearDepth(texture(u_depth, uv + offs[i] * texel).r);
        float diff = d0 - ds;
        if (diff > 0.04 && diff < 1.35) {
            occ += 1.0 - smoothstep(0.35, 1.35, diff);
        }
    }
    return clamp(1.0 - (occ / 8.0) * 0.42, 0.58, 1.0);
}

vec3 acesToneMap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 sampleHDR(vec2 uv) {
    vec2 dir = uv - vec2(0.5);
    float dist = length(dir);
    float ca = (0.0008 + u_dash * 0.0042 + u_speed * 0.0018 + u_slowmo * 0.0022) * dist;
    vec3 col;
    col.r = texture(u_hdr, uv + dir * ca).r;
    col.g = texture(u_hdr, uv).g;
    col.b = texture(u_hdr, uv - dir * ca).b;

    // Subtle radial speed blur during high-speed runs & dashes
    float blur_amt = (u_dash * 0.012 + max(0.0, u_speed - 0.55) * 0.008) * dist;
    if (blur_amt > 0.0008) {
        vec3 acc = col * 0.5;
        acc += texture(u_hdr, uv - dir * blur_amt * 0.5).rgb * 0.3;
        acc += texture(u_hdr, uv - dir * blur_amt).rgb * 0.2;
        col = acc;
    }
    return col;
}

void main() {
    float ao = computeSSAO(v_uv);
    vec3 hdr = sampleHDR(v_uv) * ao;
    vec3 bloom = texture(u_bloom, v_uv).rgb;

    // Combine HDR + lush cyberpunk Bloom
    vec3 col = hdr + bloom * (0.42 + u_slowmo * 0.16);

    // Lightweight FXAA luminance edge smoothing on HDR->LDR
    vec2 tx = 1.0 / u_res;
    vec3 cN = texture(u_hdr, v_uv + vec2(0.0, tx.y)).rgb + texture(u_bloom, v_uv + vec2(0.0, tx.y)).rgb * 0.42;
    vec3 cS = texture(u_hdr, v_uv - vec2(0.0, tx.y)).rgb + texture(u_bloom, v_uv - vec2(0.0, tx.y)).rgb * 0.42;
    vec3 cE = texture(u_hdr, v_uv + vec2(tx.x, 0.0)).rgb + texture(u_bloom, v_uv + vec2(tx.x, 0.0)).rgb * 0.42;
    vec3 cW = texture(u_hdr, v_uv - vec2(tx.x, 0.0)).rgb + texture(u_bloom, v_uv - vec2(tx.x, 0.0)).rgb * 0.42;
    float lM = dot(col, vec3(0.299, 0.587, 0.114));
    float lMin = min(lM, min(min(dot(cN, vec3(0.299, 0.587, 0.114)), dot(cS, vec3(0.299, 0.587, 0.114))),
                             min(dot(cE, vec3(0.299, 0.587, 0.114)), dot(cW, vec3(0.299, 0.587, 0.114)))));
    float lMax = max(lM, max(max(dot(cN, vec3(0.299, 0.587, 0.114)), dot(cS, vec3(0.299, 0.587, 0.114))),
                             max(dot(cE, vec3(0.299, 0.587, 0.114)), dot(cW, vec3(0.299, 0.587, 0.114)))));
    if (lMax - lMin > 0.16) {
        col = mix(col, (cN + cS + cE + cW) * 0.25, 0.28);
    }

    // ACES Filmic Tone Mapping & Gamma
    col = acesToneMap(col * 1.08);
    col = pow(col, vec3(1.0 / 2.15));

    // Kill/deflect impact flash + cinematic vignette
    vec2 q = v_uv - vec2(0.5);
    float vig = 1.0 - dot(q, q) * (0.48 + u_slowmo * 0.22 + u_dash * 0.18);
    col *= clamp(vig, 0.52, 1.0);
    col += vec3(0.18, 0.85, 1.0) * (u_hit_flash * 0.16);

    // Subtle film grain
    float grain = (fract(sin(dot(v_uv * u_res + u_time * 13.0, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.014;
    f_color = vec4(clamp(col + grain, 0.0, 1.0), 1.0);
}
"""

HUD_VS = QUAD_VS

HUD_FS = """
#version 330
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 f_color;
void main() { f_color = texture(u_tex, v_uv); }
"""


# ----------------------------------------------------------------------------
# Geometry primitives
# ----------------------------------------------------------------------------
DEFAULT_PALETTE = {
    "solid":    ((0.20, 0.24, 0.32), (0.08, 0.88, 1.00), 0.04),
    "ledge":    ((0.26, 0.22, 0.30), (1.00, 0.20, 0.30), 0.12),
    "wall":     ((0.04, 0.62, 0.96), (0.76, 0.98, 1.00), 0.36),
    "lava":     ((1.00, 0.26, 0.06), (1.00, 0.88, 0.24), 1.15),
    "goal":     ((0.10, 1.00, 0.56), (0.90, 1.00, 0.96), 0.85),
    "deco":     ((0.11, 0.14, 0.22), (0.12, 0.68, 0.92), 0.04),
    "accent":   ((0.14, 0.16, 0.26), (1.00, 0.42, 0.18), 0.26),
    "building": ((0.08, 0.10, 0.16), (0.14, 0.80, 1.00), 0.04),
    "guide":    ((0.08, 0.94, 1.00), (0.88, 1.00, 1.00), 0.88),
    "boost":    ((0.06, 0.95, 0.86), (0.90, 1.00, 1.00), 0.95),
}

KIND_ID = {
    "solid": 0.0,
    "deco": 0.0,
    "accent": 0.0,
    "ledge": 1.0,
    "wall": 2.0,
    "lava": 3.0,
    "goal": 4.0,
    "guide": 5.0,
    "boost": 6.0,
    "building": 7.0,
}

_FACE_AXES = {0: (2, 1), 1: (0, 2), 2: (0, 1)}


def box_vertices(mn, mx, col, acc, emit, kind_id=0.0):
    verts = []
    for axis in range(3):
        ua, va = _FACE_AXES[axis]
        w, h = mx[ua] - mn[ua], mx[va] - mn[va]
        for sign in (-1, 1):
            normal = [0.0, 0.0, 0.0]
            normal[axis] = float(sign)
            corners = []
            for (cu, cv) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis] = mx[axis] if sign > 0 else mn[axis]
                p[ua] = mn[ua] + cu * w
                p[va] = mn[va] + cv * h
                corners.append(p + normal + list(col) + list(acc) + [cu * w, cv * h, w, h, emit, kind_id])
            for i in (0, 1, 2, 0, 2, 3):
                verts.append(corners[i])
    return verts


def _quad_verts(p0, p1, p2, p3, normal, w, h, col, acc, emit, kind_id):
    pts = [p0, p1, p2, p3]
    uvs = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    corners = [list(pts[i]) + list(normal) + list(col) + list(acc) + [uvs[i][0], uvs[i][1], w, h, emit, kind_id]
               for i in range(4)]
    return [corners[i] for i in (0, 1, 2, 0, 2, 3)]


def ramp_vertices(ramp, solid_pal, guide_pal, accent_pal):
    verts = []
    col, acc, emit = solid_pal
    gcol, gacc, gemit = guide_pal
    acol, aacc, aemit = accent_pal
    thick = 1.4

    if ramp.axis == "z":
        xa, xb = min(ramp.x0, ramp.x1), max(ramp.x0, ramp.x1)
        za, zb = ramp.z0, ramp.z1
        ya, yb = ramp.y0, ramp.y1
        w = xb - xa
        dz = zb - za
        dy = yb - ya
        slope_len = math.hypot(dz, dy)
        n = np.cross(np.array([1.0, 0.0, 0.0]), np.array([0.0, dy, dz]))
        if n[1] < 0:
            n = -n
        n = tuple((n / max(1e-6, float(np.linalg.norm(n)))).tolist())

        p0, p1, p2, p3 = (xa, ya, za), (xb, ya, za), (xb, yb, zb), (xa, yb, zb)
        verts.extend(_quad_verts(p0, p1, p2, p3, n, w, slope_len, col, acc, emit, 0.0))
        b0, b1, b2, b3 = (xa, ya - thick, za), (xb, ya - thick, za), (xb, yb - thick, zb), (xa, yb - thick, zb)
        verts.extend(_quad_verts(b0, b3, b2, b1, (0.0, -1.0, 0.0), w, slope_len, col, acc, emit, 0.0))
        verts.extend(_quad_verts(b0, p0, p3, b3, (-1.0, 0.0, 0.0), thick, slope_len, col, acc, emit, 0.0))
        verts.extend(_quad_verts(b1, b2, p2, p1, (1.0, 0.0, 0.0), thick, slope_len, col, acc, emit, 0.0))
        cx = (xa + xb) * 0.5
        verts.extend(_quad_verts((cx - 0.55, ya + 0.03, za), (cx + 0.55, ya + 0.03, za),
                                 (cx + 0.55, yb + 0.03, zb), (cx - 0.55, yb + 0.03, zb),
                                 n, 1.1, slope_len, gcol, gacc, gemit, 5.0))
        for rx in (xa - 0.28, xb):
            verts.extend(_quad_verts((rx, ya, za), (rx + 0.28, ya, za),
                                     (rx + 0.28, yb, zb), (rx, yb, zb),
                                     n, 0.28, slope_len, acol, aacc, aemit, 0.0))
            verts.extend(_quad_verts((rx, ya, za), (rx, ya + 0.72, za),
                                     (rx, yb + 0.72, zb), (rx, yb, zb),
                                     (-1.0, 0.0, 0.0), 0.72, slope_len, acol, aacc, aemit, 0.0))
            verts.extend(_quad_verts((rx + 0.28, ya, za), (rx + 0.28, yb, zb),
                                     (rx + 0.28, yb + 0.72, zb), (rx + 0.28, ya + 0.72, za),
                                     (1.0, 0.0, 0.0), 0.72, slope_len, acol, aacc, aemit, 0.0))
    else:
        za, zb = min(ramp.z0, ramp.z1), max(ramp.z0, ramp.z1)
        xa, xb = ramp.x0, ramp.x1
        ya, yb = ramp.y0, ramp.y1
        w = zb - za
        dx = xb - xa
        dy = yb - ya
        slope_len = math.hypot(dx, dy)
        n = np.cross(np.array([dx, dy, 0.0]), np.array([0.0, 0.0, 1.0]))
        if n[1] < 0:
            n = -n
        n = tuple((n / max(1e-6, float(np.linalg.norm(n)))).tolist())

        p0, p1, p2, p3 = (xa, ya, za), (xa, ya, zb), (xb, yb, zb), (xb, yb, za)
        verts.extend(_quad_verts(p0, p1, p2, p3, n, w, slope_len, col, acc, emit, 0.0))
        b0, b1, b2, b3 = (xa, ya - thick, za), (xa, ya - thick, zb), (xb, yb - thick, zb), (xb, yb - thick, za)
        verts.extend(_quad_verts(b0, b3, b2, b1, (0.0, -1.0, 0.0), w, slope_len, col, acc, emit, 0.0))
        verts.extend(_quad_verts(b0, p0, p3, b3, (0.0, 0.0, -1.0), thick, slope_len, col, acc, emit, 0.0))
        verts.extend(_quad_verts(b1, b2, p2, p1, (0.0, 0.0, 1.0), thick, slope_len, col, acc, emit, 0.0))
        cz = (za + zb) * 0.5
        verts.extend(_quad_verts((xa, ya + 0.03, cz - 0.55), (xa, ya + 0.03, cz + 0.55),
                                 (xb, yb + 0.03, cz + 0.55), (xb, yb + 0.03, cz - 0.55),
                                 n, 1.1, slope_len, gcol, gacc, gemit, 5.0))
        for rz in (za - 0.28, zb):
            verts.extend(_quad_verts((xa, ya, rz), (xa, ya + 0.72, rz),
                                     (xb, yb + 0.72, rz), (xb, yb, rz),
                                     (0.0, 0.0, -1.0), 0.72, slope_len, acol, aacc, aemit, 0.0))
            verts.extend(_quad_verts((xa, ya, rz + 0.28), (xb, yb, rz + 0.28),
                                     (xb, yb + 0.72, rz + 0.28), (xa, ya + 0.72, rz + 0.28),
                                     (0.0, 0.0, 1.0), 0.72, slope_len, acol, aacc, aemit, 0.0))
    return verts


def cylinder_vertices(segments=12):
    verts = []
    col, acc = [1.0, 1.0, 1.0], [0.85, 0.85, 0.85]
    uv = [0.5, 0.5, 1.0, 1.0, 0.0, 0.0]
    for i in range(segments):
        a0 = 2.0 * math.pi * i / segments
        a1 = 2.0 * math.pi * (i + 1) / segments
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        p00 = [c0 * 0.5, s0 * 0.5, -0.5]
        p01 = [c0 * 0.5, s0 * 0.5,  0.5]
        p10 = [c1 * 0.5, s1 * 0.5, -0.5]
        p11 = [c1 * 0.5, s1 * 0.5,  0.5]
        n0 = [c0, s0, 0.0]
        n1 = [c1, s1, 0.0]
        verts.append(p00 + n0 + col + acc + uv)
        verts.append(p10 + n1 + col + acc + uv)
        verts.append(p11 + n1 + col + acc + uv)
        verts.append(p00 + n0 + col + acc + uv)
        verts.append(p11 + n1 + col + acc + uv)
        verts.append(p01 + n0 + col + acc + uv)
        verts.append([0.0, 0.0, 0.5] + [0.0, 0.0, 1.0] + col + acc + uv)
        verts.append(p01 + [0.0, 0.0, 1.0] + col + acc + uv)
        verts.append(p11 + [0.0, 0.0, 1.0] + col + acc + uv)
        verts.append([0.0, 0.0, -0.5] + [0.0, 0.0, -1.0] + col + acc + uv)
        verts.append(p10 + [0.0, 0.0, -1.0] + col + acc + uv)
        verts.append(p00 + [0.0, 0.0, -1.0] + col + acc + uv)
    return verts


def _unit_cube_pos_only():
    v = np.array(box_vertices((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5),
                              (1, 1, 1), (1, 1, 1), 0.0, 0.0), dtype=np.float32)
    return np.ascontiguousarray(v[:, :3], dtype=np.float32)


# ----------------------------------------------------------------------------
# Ghostrunner ViewModel: Cyber-Katana (Right) + Gap Jammer Grapple (Left)
# ----------------------------------------------------------------------------
class ViewModel:
    def __init__(self):
        self.phase = 0.0
        self.idle_t = 0.0
        self.spool_angle = 0.0
        self.rot_sway = np.zeros(2)
        self.pos_sway = np.zeros(2)
        self.pose = np.zeros(4)
        self.aim_angles = np.zeros(2)
        self.recoil = 0.0

    def update(self, dt, player, look_dx, look_dy):
        self.idle_t += dt
        grounded_move = player.on_ground or player.state == "wallrun"
        speed = player.speed_h if grounded_move else 0.0
        is_dashing = player.dash_timer > 0.0

        dash_mult = 2.4 if is_dashing else 1.0
        run_rate = (speed * 1.2 + (9.0 if is_dashing else 0.0)) * dash_mult
        self.phase = (self.phase + dt * run_rate) % (2.0 * math.pi)

        if player.state == "grapple":
            self.spool_angle = (self.spool_angle + dt * 20.0) % (2.0 * math.pi)
        elif self.recoil > 0.01:
            self.spool_angle = (self.spool_angle + dt * 9.0) % (2.0 * math.pi)

        inv_dt = 1.0 / max(dt, 1e-3)
        yaw_rate = np.clip(look_dx * inv_dt, -12.0, 12.0)
        pitch_rate = np.clip(look_dy * inv_dt, -12.0, 12.0)
        target_rot = np.array([-yaw_rate * 0.022, -pitch_rate * 0.020])
        target_pos = np.array([-yaw_rate * 0.008, -pitch_rate * 0.008])
        smooth = min(1.0, dt * 11.0)
        self.rot_sway += (np.clip(target_rot, -0.18, 0.18) - self.rot_sway) * smooth
        self.pos_sway += (np.clip(target_pos, -0.055, 0.055) - self.pos_sway) * smooth

        target_recoil = (player.grapple_fire_timer / 0.25) if player.grapple_fire_timer > 0 else 0.0
        self.recoil += (target_recoil - self.recoil) * min(1.0, dt * 22.0)

        raise_, reach, spread, dash_b = 0.0, 0.0, 0.0, 1.0 if is_dashing else 0.0
        if player.state == "climb":
            raise_, reach = 0.14, 0.08
        elif player.state == "slide":
            raise_, spread = -0.06, 0.06
        elif player.state == "grapple":
            raise_, reach = 0.04, 0.10
        elif not player.on_ground:
            raise_ = float(np.clip(-player.vel[1] * 0.004, -0.04, 0.06))
        self.pose += (np.array([raise_, reach, spread, dash_b]) - self.pose) * min(1.0, dt * 11.0)

        target_aim = np.zeros(2)
        if player.grapple_anchor is not None:
            from physics import look_vectors
            fwd, _, right = look_vectors(player.yaw, player.pitch)
            up = np.cross(right, fwd)
            to = player.grapple_anchor - player.eye
            dist = float(np.linalg.norm(to))
            if dist > 0.5:
                d = to / dist
                cx = float(np.dot(d, right))
                cy = float(np.dot(d, up))
                cz = max(0.2, float(np.dot(d, fwd)))
                target_aim[0] = float(np.clip(math.atan2(-cx, cz), -0.45, 0.45))
                target_aim[1] = float(np.clip(math.atan2(cy, cz), -0.35, 0.45))
        self.aim_angles += (target_aim - self.aim_angles) * min(1.0, dt * 14.0)

    def build_parts(self, player, has_grapple_target=False):
        grounded_move = player.on_ground or player.state == "wallrun"
        dash_b = self.pose[3]
        amp = min(1.35, (player.speed_h / 9.8) if grounded_move else 0.12)
        amp = max(amp, dash_b * 1.48)
        if player.state == "slide":
            amp *= 0.25

        wall_side = 0
        if player.state == "wallrun" and player.wall_normal is not None:
            from physics import look_vectors
            _, _, right = look_vectors(player.yaw, 0)
            wall_side = -1 if np.dot(player.wall_normal, right) > 0 else 1

        breath = math.sin(self.idle_t * 2.2) * 0.005 * (1.0 - min(1.0, amp))
        roll_couple = -player.cam_roll * 0.35

        parts = []
        sleeve_col = (0.10, 0.12, 0.16)
        vein_col = (0.08, 0.94, 1.00) if player.focus >= 100.0 else (0.98, 0.22, 0.28)
        cuff_col = (0.22, 0.25, 0.32)
        glove_col = (0.14, 0.16, 0.20)
        knuckle_col = (0.86, 0.18, 0.22)

        # ---- LEFT ARM + GAP JAMMER GRAPPLE LAUNCHER ----
        grappling_left = player.state == "grapple"
        tempest_p = (player.tempest_timer / 0.38) if player.tempest_timer > 0 else 0.0
        shur_p = (getattr(player, "shuriken_throw_timer", 0.0) / 0.24)
        tempest_p = max(tempest_p, shur_p * 0.75)
        l_amp = amp * (0.10 if (grappling_left or tempest_p > 0) else 1.0)
        l_ph = self.phase + math.pi
        l_swing, l_lift = math.sin(l_ph), math.cos(l_ph)

        lx = -0.25 - self.pose[2] + l_swing * 0.018 * l_amp + self.pos_sway[0] + tempest_p * 0.12
        ly = (-0.31 + self.pose[0] + (0.14 if wall_side == -1 else 0.0)
              + (max(0.0, l_lift) * 0.030 - abs(l_swing) * 0.012) * l_amp
              + breath + self.pos_sway[1] - player.land_dip * 0.18 + tempest_p * 0.14)
        lz = (-0.45 - (self.pose[1] if (grappling_left or player.state == "climb") else 0.0)
              + l_swing * 0.075 * l_amp + self.recoil * 0.065 - tempest_p * 0.18)

        l_yaw = math.radians(-11.0) + self.rot_sway[0] + self.aim_angles[0]
        l_pitch = (math.radians(8.0 + l_swing * 11.0 * l_amp + dash_b * 6.5)
                   + self.pose[0] * 0.65 + self.rot_sway[1] + self.aim_angles[1] + self.recoil * 0.14)
        l_roll = math.radians(14.0) + roll_couple - self.rot_sway[0] * 0.55

        l_base = translate(lx, ly, lz) @ rot_y(l_yaw) @ rot_x(l_pitch) @ rot_z(l_roll)
        parts.append(("cyl", l_base @ translate(0.0, -0.01, 0.06) @ scale(0.064, 0.060, 0.36),
                      sleeve_col, 0.0, 0.35))
        parts.append(("cube", l_base @ translate(-0.030, 0.0, 0.05) @ scale(0.010, 0.012, 0.28),
                      vein_col, 0.70, 0.50))
        parts.append(("cyl", l_base @ translate(0.0, -0.005, -0.12) @ scale(0.068, 0.064, 0.055),
                      cuff_col, 0.04, 0.60))
        l_hand = l_base @ translate(0.0, 0.0, -0.195) @ rot_x(math.radians(-6.0))
        parts.append(("cube", l_hand @ scale(0.060, 0.038, 0.092), glove_col, 0.02, 0.40))
        parts.append(("cube", l_hand @ translate(0.0, 0.018, -0.024) @ scale(0.062, 0.012, 0.034),
                      knuckle_col, 0.15, 0.55))
        parts.append(("cyl", l_hand @ translate(0.0, -0.008, -0.056) @ rot_y(math.pi / 2)
                      @ scale(0.032, 0.034, 0.058), glove_col, 0.02, 0.35))
        parts.append(("cyl", l_hand @ translate(0.035, 0.004, -0.012)
                      @ rot_y(math.radians(-32)) @ scale(0.021, 0.021, 0.052), glove_col, 0.02, 0.35))

        self._add_launcher_parts(parts, l_hand, player, has_grapple_target)

        if tempest_p > 0.01:
            t_prog = 1.0 - tempest_p
            ring_r = 0.08 + t_prog * 0.42
            blast = l_hand @ translate(0.0, 0.02, -0.16 - t_prog * 0.35)
            for k in range(6):
                a = k * math.pi / 3.0 + t_prog * 2.5
                seg = blast @ rot_z(a) @ translate(0.0, ring_r, 0.0)
                parts.append(("cube", seg @ scale(ring_r * 0.72, 0.014, 0.016),
                              (0.10, 0.96, 1.00), 1.65 * tempest_p, 0.2))

        # ---- RIGHT ARM + CYBER-KATANA ----
        slash_p = (player.slash_timer / 0.24) if player.slash_timer > 0 else 0.0
        r_amp = amp * (0.15 if slash_p > 0 else 1.0)
        r_ph = self.phase
        r_swing, r_lift = math.sin(r_ph), math.cos(r_ph)

        s_x = s_y = s_z = s_yaw = s_pitch = s_roll = 0.0
        if slash_p > 0.0:
            t = 1.0 - slash_p
            sw = math.sin(min(1.0, t * 1.45) * math.pi)
            dir_s = float(player.slash_side)
            arc = (t * 2.0 - 1.0) * dir_s
            s_x = -arc * 0.38 - 0.14 * sw
            s_y = (0.16 - t * 0.28) * sw
            s_z = -0.16 * sw
            s_yaw = arc * 1.15
            s_pitch = -0.55 * sw
            s_roll = dir_s * (0.85 + t * 0.45) * sw

        rx = 0.26 + self.pose[2] - r_swing * 0.018 * r_amp + self.pos_sway[0] + s_x
        ry = (-0.30 + self.pose[0] + (0.12 if wall_side == 1 else 0.0)
              + (max(0.0, r_lift) * 0.028 - abs(r_swing) * 0.012) * r_amp
              + breath + self.pos_sway[1] - player.land_dip * 0.18 + s_y)
        rz = -0.44 + r_swing * 0.068 * r_amp + s_z

        r_yaw = math.radians(14.0 + dash_b * 10.0) + self.rot_sway[0] + s_yaw
        r_pitch = math.radians(10.0 + r_swing * 9.0 * r_amp - dash_b * 8.0) + self.rot_sway[1] + s_pitch
        r_roll = math.radians(-16.0 - dash_b * 14.0) + roll_couple - self.rot_sway[0] * 0.55 + s_roll

        r_base = translate(rx, ry, rz) @ rot_y(r_yaw) @ rot_x(r_pitch) @ rot_z(r_roll)
        parts.append(("cyl", r_base @ translate(0.0, -0.01, 0.06) @ scale(0.064, 0.060, 0.36),
                      sleeve_col, 0.0, 0.35))
        parts.append(("cube", r_base @ translate(0.030, 0.0, 0.05) @ scale(0.010, 0.012, 0.28),
                      vein_col, 0.70, 0.50))
        parts.append(("cyl", r_base @ translate(0.0, -0.005, -0.12) @ scale(0.068, 0.064, 0.055),
                      cuff_col, 0.04, 0.60))
        r_hand = r_base @ translate(0.0, 0.0, -0.195) @ rot_x(math.radians(-8.0))
        parts.append(("cube", r_hand @ scale(0.060, 0.040, 0.092), glove_col, 0.02, 0.40))
        parts.append(("cube", r_hand @ translate(0.0, 0.018, -0.024) @ scale(0.062, 0.012, 0.034),
                      knuckle_col, 0.15, 0.55))

        self._add_katana_parts(parts, r_hand, player, slash_p)
        return parts

    def _add_katana_parts(self, parts, hand, player, slash_p):
        kat = hand @ translate(-0.01, 0.015, -0.04) @ rot_x(math.radians(52.0)) @ rot_z(math.radians(-10.0))

        parts.append(("cyl", kat @ translate(0.0, -0.06, 0.0) @ rot_x(math.pi / 2)
                      @ scale(0.026, 0.032, 0.19), (0.09, 0.10, 0.13), 0.0, 0.35))
        parts.append(("cyl", kat @ translate(0.0, -0.16, 0.0) @ rot_x(math.pi / 2)
                      @ scale(0.030, 0.034, 0.025), (0.52, 0.56, 0.64), 0.05, 0.90))
        parts.append(("cube", kat @ translate(0.0, 0.042, 0.0) @ scale(0.068, 0.014, 0.095),
                      (0.18, 0.20, 0.26), 0.04, 0.85))
        parts.append(("cube", kat @ translate(0.0, 0.042, -0.048) @ scale(0.072, 0.010, 0.012),
                      (0.10, 0.94, 1.00), 1.15, 0.60))

        blade_glow = 0.95 + (0.95 if slash_p > 0 else 0.0) + (0.45 if player.focus >= 100.0 else 0.0)
        edge_col = (0.95, 1.00, 1.00) if player.slash_hit_flash > 0 else (0.10, 0.96, 1.00)

        parts.append(("cube", kat @ translate(0.0, 0.34, 0.008) @ scale(0.009, 0.58, 0.026),
                      (0.26, 0.30, 0.36), 0.06, 0.95))
        parts.append(("cube", kat @ translate(0.0, 0.34, -0.010) @ scale(0.006, 0.59, 0.012),
                      edge_col, blade_glow, 0.95))
        tip = kat @ translate(0.0, 0.68, 0.002) @ rot_x(math.radians(10.0))
        parts.append(("cube", tip @ scale(0.007, 0.14, 0.020), (0.38, 0.44, 0.52), 0.12, 0.95))
        parts.append(("cube", tip @ translate(0.0, 0.01, -0.010) @ scale(0.005, 0.14, 0.010),
                      edge_col, blade_glow * 1.25, 0.95))

        if slash_p > 0.15:
            trail_a = math.sin(min(1.0, (1.0 - slash_p) * 1.6) * math.pi)
            trail = kat @ translate(0.0, 0.38, -0.045)
            parts.append(("cube", trail @ scale(0.004, 0.64, 0.095 * trail_a),
                          edge_col, 1.85 * trail_a, 0.2))

    def _add_launcher_parts(self, parts, hand, player, has_target):
        gun_dark = (0.12, 0.14, 0.19)
        gun_mid = (0.26, 0.30, 0.36)
        gun_metal = (0.58, 0.64, 0.72)

        if player.state == "grapple":
            led_col, led_emit = (0.10, 0.98, 1.00), 1.45
        elif has_target:
            pulse = 0.75 + 0.25 * math.sin(self.idle_t * 9.5)
            led_col, led_emit = (1.00, 0.84, 0.12), 1.30 * pulse
        else:
            led_col, led_emit = (0.16, 0.58, 0.76), 0.40

        gun = hand @ translate(0.0, 0.042, -0.02)
        parts.append(("cube", gun @ translate(0.0, 0.0, 0.02) @ scale(0.052, 0.044, 0.185),
                      gun_dark, 0.0, 0.65))
        parts.append(("cube", gun @ translate(0.0, -0.030, 0.04) @ scale(0.030, 0.034, 0.052),
                      gun_mid, 0.0, 0.50))
        parts.append(("cyl", gun @ translate(0.0, 0.006, -0.102) @ scale(0.030, 0.030, 0.135),
                      gun_mid, 0.0, 0.75))
        parts.append(("cyl", gun @ translate(0.0, 0.006, -0.168) @ scale(0.042, 0.042, 0.024),
                      gun_metal, 0.05, 0.90))
        parts.append(("cube", gun @ translate(0.0, 0.025, -0.01) @ scale(0.015, 0.010, 0.155),
                      led_col, led_emit, 0.30))

        spool = gun @ translate(-0.036, -0.002, 0.01) @ rot_y(math.pi / 2) @ rot_z(self.spool_angle)
        parts.append(("cyl", spool @ scale(0.050, 0.050, 0.024), gun_metal, 0.0, 0.80))
        parts.append(("cyl", spool @ scale(0.036, 0.036, 0.030), (0.07, 0.08, 0.10), 0.0, 0.40))
        parts.append(("cube", spool @ translate(0.0, 0.0, -0.014) @ scale(0.040, 0.008, 0.006),
                      led_col, led_emit * 0.6, 0.50))

        if player.grapple_anchor is None:
            muzzle = gun @ translate(0.0, 0.006, -0.186)
            parts.append(("cyl", muzzle @ scale(0.021, 0.021, 0.038), gun_metal, 0.05, 0.90))
            for k in range(3):
                ang = k * (2.0 * math.pi / 3.0) + math.pi / 6.0
                prong = muzzle @ rot_z(ang) @ translate(0.0, 0.015, -0.017) @ rot_x(math.radians(32))
                parts.append(("cube", prong @ scale(0.008, 0.009, 0.050), gun_metal, 0.08, 0.95))
                tip = prong @ translate(0.0, 0.0, -0.025) @ rot_x(math.radians(-48))
                parts.append(("cube", tip @ scale(0.007, 0.007, 0.022), led_col, led_emit * 0.55, 0.95))


# ----------------------------------------------------------------------------
# Main AAA Renderer
# ----------------------------------------------------------------------------
class Renderer:
    def __init__(self, size):
        self.ctx = moderngl.create_context()
        self.size = size
        self.ctx.enable(moderngl.DEPTH_TEST)

        # Compile shader programs
        self.shadow_prog = self.ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.sky_prog = self.ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        self.prog = self.ctx.program(vertex_shader=WORLD_VS, fragment_shader=WORLD_FS)
        self.inst_prog = self.ctx.program(vertex_shader=INST_VS, fragment_shader=INST_FS)
        self.bright_prog = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=BRIGHT_FS)
        self.blur_prog = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=BLUR_FS)
        self.post_prog = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=POST_FS)
        self.hud_prog = self.ctx.program(vertex_shader=HUD_VS, fragment_shader=HUD_FS)

        # Real-time 2048x2048 directional shadow map FBO
        self.shadow_depth = self.ctx.depth_texture((SHADOW_RES, SHADOW_RES))
        self.shadow_depth.compare_func = ""
        self.shadow_depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.shadow_depth.repeat_x = False
        self.shadow_depth.repeat_y = False
        self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_depth)

        # HDR Floating-Point Scene FBO (RGBA16F + readable Depth24 for SSAO)
        self.hdr_color = self.ctx.texture(size, 4, dtype="f2")
        self.hdr_color.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hdr_color.repeat_x = False
        self.hdr_color.repeat_y = False
        self.hdr_depth = self.ctx.depth_texture(size)
        self.hdr_depth.compare_func = ""
        self.hdr_depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.hdr_fbo = self.ctx.framebuffer(color_attachments=[self.hdr_color], depth_attachment=self.hdr_depth)

        # Half-resolution HDR Ping-Pong Bloom FBOs
        bw, bh = max(1, size[0] // 2), max(1, size[1] // 2)
        self.bloom_size = (bw, bh)
        self.bloom_tex_a = self.ctx.texture(self.bloom_size, 4, dtype="f2")
        self.bloom_tex_b = self.ctx.texture(self.bloom_size, 4, dtype="f2")
        for bt in (self.bloom_tex_a, self.bloom_tex_b):
            bt.filter = (moderngl.LINEAR, moderngl.LINEAR)
            bt.repeat_x = False
            bt.repeat_y = False
        self.bloom_fbo_a = self.ctx.framebuffer(color_attachments=[self.bloom_tex_a])
        self.bloom_fbo_b = self.ctx.framebuffer(color_attachments=[self.bloom_tex_b])

        self.level_vao = None
        self.level_shadow_vao = None
        self.level_vbo = None

        cube = np.array(box_vertices((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5),
                                     (1, 1, 1), (0.85, 0.85, 0.85), 0.0, 0.0), dtype="f4")
        self.cube_vbo = self.ctx.buffer(cube.tobytes())
        self.cube_vao = self._vao(self.cube_vbo)

        cyl = np.array(cylinder_vertices(12), dtype="f4")
        self.cyl_vbo = self.ctx.buffer(cyl.tobytes())
        self.cyl_vao = self._vao(self.cyl_vbo)

        # GPU-instanced cube VAO (rain streaks, megacity traffic, sparks)
        self.inst_geo_vbo = self.ctx.buffer(_unit_cube_pos_only().tobytes())
        self.inst_max = 1024
        self.inst_buf = self.ctx.buffer(reserve=self.inst_max * 20 * 4)
        self.inst_vao = self.ctx.vertex_array(
            self.inst_prog,
            [
                (self.inst_geo_vbo, "3f", "in_pos"),
                (self.inst_buf, "4f 4f 4f 4f 3f 1f/i", "in_m0", "in_m1", "in_m2", "in_m3", "in_col", "in_emit"),
            ],
        )

        # Fullscreen quads
        sky_quad = np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], dtype="f4")
        self.sky_vbo = self.ctx.buffer(sky_quad.tobytes())
        self.sky_vao = self.ctx.vertex_array(self.sky_prog, [(self.sky_vbo, "2f", "in_pos")])

        quad = np.array([-1, -1, 0, 0, 1, -1, 1, 0, 1, 1, 1, 1,
                         -1, -1, 0, 0, 1, 1, 1, 1, -1, 1, 0, 1], dtype="f4")
        self.quad_vbo = self.ctx.buffer(quad.tobytes())
        self.bright_vao = self.ctx.vertex_array(self.bright_prog, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self.blur_vao = self.ctx.vertex_array(self.blur_prog, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self.post_vao = self.ctx.vertex_array(self.post_prog, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self.hud_vao = self.ctx.vertex_array(self.hud_prog, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])

        self.hud_tex = self.ctx.texture(size, 4)
        self.hud_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._last_hud_sig = None

        # Optional Blender glTF 2.0 (.glb) overrides from assets/
        self.custom_meshes = {}
        assets_dir = Path(__file__).parent / "assets"
        for key in ("enemy_gangster", "enemy_goon", "katana"):
            arr = load_glb_vertex_array(assets_dir / f"{key}.glb")
            if arr is not None:
                vbo = self.ctx.buffer(arr.tobytes())
                self.custom_meshes[key] = (vbo, self._vao(vbo))

        self.viewmodel = ViewModel()
        self.proj = np.identity(4, dtype=np.float32)
        self.view = np.identity(4, dtype=np.float32)
        self.light_vp = np.identity(4, dtype=np.float32)
        self.theme = None
        self.sky = (0.10, 0.14, 0.24)
        self.goal_center = None
        self.slowmo_blend = 0.0
        self.post_speed = 0.0
        self.post_dash = 0.0
        self.post_hit_flash = 0.0
        self._last_time = 0.0
        self._hdr_pending = False

    def _vao(self, vbo):
        return self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 3f 3f 4f 1f 1f",
                                                  "in_pos", "in_norm", "in_col", "in_acc",
                                                  "in_face", "in_emit", "in_kind")])

    def set_post_effects(self, speed_norm: float = 0.0, dash_blend: float = 0.0, hit_flash: float = 0.0):
        self.post_speed = max(0.0, min(1.0, float(speed_norm)))
        self.post_dash = max(0.0, min(1.0, float(dash_blend)))
        self.post_hit_flash = max(0.0, min(1.0, float(hit_flash)))

    def load_level(self, level):
        self.theme = level.theme
        palette = level.theme.palette if level.theme is not None else DEFAULT_PALETTE
        verts = []
        self.goal_center = None
        for b in level.boxes:
            if b.kind not in palette:
                continue
            col, acc, emit = palette[b.kind]
            kid = KIND_ID.get(b.kind, 0.0)
            verts.extend(box_vertices(b.min, b.max, col, acc, emit, kid))
            if b.kind == "goal":
                self.goal_center = (
                    (b.min[0] + b.max[0]) * 0.5,
                    b.max[1],
                    (b.min[2] + b.max[2]) * 0.5,
                )
        for rmp in getattr(level, "ramps", ()):
            verts.extend(ramp_vertices(
                rmp,
                palette.get("solid", DEFAULT_PALETTE["solid"]),
                palette.get("guide", DEFAULT_PALETTE["guide"]),
                palette.get("accent", DEFAULT_PALETTE["accent"]),
            ))
        data = np.array(verts, dtype="f4")
        if self.level_vao is not None:
            self.level_vao.release()
            self.level_shadow_vao.release()
            self.level_vbo.release()
        self.level_vbo = self.ctx.buffer(data.tobytes())
        self.level_vao = self._vao(self.level_vbo)
        # Shadow pass reads only the first 3 floats (in_pos) out of the 18-float stride (72 bytes)
        self.level_shadow_vao = self.ctx.vertex_array(
            self.shadow_prog, [(self.level_vbo, "3f 60x", "in_pos")]
        )
        self.sky = level.sky

    def _set(self, name, value):
        if name in self.prog:
            self.prog[name].value = value

    def project(self, point):
        p = self.proj @ self.view @ np.array([*point, 1.0], dtype=np.float32)
        if p[3] <= 0.01:
            return None
        ndc = p[:3] / p[3]
        return ((ndc[0] * 0.5 + 0.5) * self.size[0], (1 - (ndc[1] * 0.5 + 0.5)) * self.size[1])

    def _draw_mesh(self, vao, model, color, emit=0.0, edges=0.0, spec=0.25):
        self.prog["u_model"].write(_m(model))
        self.prog["u_tint"].value = tuple(color)
        self._set("u_emit_add", emit)
        self._set("u_edges", edges)
        self._set("u_spec", spec)
        vao.render(moderngl.TRIANGLES)

    def _draw_cube(self, model, color, emit=0.0, edges=0.0, spec=0.25):
        self._draw_mesh(self.cube_vao, model, color, emit, edges, spec)

    def _draw_cyl(self, model, color, emit=0.0, spec=0.45):
        self._draw_mesh(self.cyl_vao, model, color, emit, 0.0, spec)

    def _render_shadow_map(self, focus_pos, light_dir):
        if self.level_shadow_vao is None:
            return
        # Snap shadow frustum center to 0.5m increments to prevent shadow edge shimmer
        cx = round(float(focus_pos[0]) * 2.0) * 0.5
        cy = round(float(focus_pos[1]) * 2.0) * 0.5
        cz = round(float(focus_pos[2]) * 2.0) * 0.5
        center = np.array([cx, cy, cz], dtype=np.float32)
        eye = center + light_dir * 68.0
        l_view = look_at(eye, center, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        l_proj = ortho(-48.0, 48.0, -48.0, 48.0, 2.0, 165.0)
        self.light_vp = l_proj @ l_view

        self.shadow_fbo.use()
        self.ctx.viewport = (0, 0, SHADOW_RES, SHADOW_RES)
        self.ctx.clear(depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.shadow_prog["u_light_vp"].write(_m(self.light_vp))
        self.shadow_prog["u_model"].write(_m(np.identity(4, dtype=np.float32)))
        self.level_shadow_vao.render(moderngl.TRIANGLES)

    def _upload_point_lights(self, pts):
        pts = pts[:MAX_PT_LIGHTS]
        n = len(pts)
        pos_arr = np.zeros((MAX_PT_LIGHTS, 3), dtype=np.float32)
        col_arr = np.zeros((MAX_PT_LIGHTS, 3), dtype=np.float32)
        rad_arr = np.ones((MAX_PT_LIGHTS,), dtype=np.float32)
        for i, (p, c, r) in enumerate(pts):
            pos_arr[i] = p
            col_arr[i] = c
            rad_arr[i] = r
        self._set("u_num_pts", n)
        if "u_pt_pos" in self.prog:
            self.prog["u_pt_pos"].write(pos_arr.tobytes())
            self.prog["u_pt_col"].write(col_arr.tobytes())
            self.prog["u_pt_rad"].write(rad_arr.tobytes())

    def _draw_instanced_cubes(self, instances, fog_col, fog_density):
        if not instances:
            return
        count = min(len(instances), self.inst_max)
        arr = np.empty((count, 20), dtype=np.float32)
        for i in range(count):
            mat, col, emit = instances[i]
            arr[i, :16] = mat.T.ravel()
            arr[i, 16:19] = col
            arr[i, 19] = emit
        self.inst_buf.write(arr.tobytes())
        self.inst_prog["u_proj"].write(_m(self.proj))
        self.inst_prog["u_view"].write(_m(self.view))
        self.inst_prog["u_fog_col"].value = tuple(fog_col)
        self.inst_prog["u_fog"].value = float(fog_density)
        self.inst_vao.render(moderngl.TRIANGLES, instances=count)

    def _draw_sky(self, fwd, right, up_rolled, fov, aspect, light_dir, t):
        th = self.theme
        sky_top = th.sky_top if th else (0.06, 0.10, 0.22)
        sky_hor = th.sky_horizon if th else self.sky
        sun_col = th.sun_color if th else (0.55, 0.94, 1.00)

        self.ctx.disable(moderngl.DEPTH_TEST)
        self.sky_prog["u_fwd"].value = tuple(fwd.astype(np.float32))
        self.sky_prog["u_right"].value = tuple(right.astype(np.float32))
        self.sky_prog["u_up"].value = tuple(up_rolled.astype(np.float32))
        self.sky_prog["u_tan_half_fov"].value = math.tan(math.radians(fov) * 0.5)
        self.sky_prog["u_aspect"].value = aspect
        self.sky_prog["u_sky_top"].value = sky_top
        self.sky_prog["u_sky_horizon"].value = sky_hor
        self.sky_prog["u_sun_col"].value = sun_col
        self.sky_prog["u_light"].value = tuple(light_dir)
        self.sky_prog["u_slowmo"].value = self.slowmo_blend
        self.sky_prog["u_time"].value = float(t)
        self.sky_vao.render(moderngl.TRIANGLES)
        self.ctx.enable(moderngl.DEPTH_TEST)

    def _finish_postprocess(self):
        """Run HDR Bright-Pass -> 6-pass Gaussian Bloom -> SSAO + ACES + FXAA composite to screen."""
        if not self._hdr_pending:
            return
        self._hdr_pending = False
        ctx = self.ctx
        ctx.disable(moderngl.DEPTH_TEST)

        # 1. Extract HDR emissive highlights into half-res bloom_fbo_a
        self.bloom_fbo_a.use()
        ctx.viewport = (0, 0, *self.bloom_size)
        self.hdr_color.use(0)
        self.bright_prog["u_hdr"].value = 0
        self.bright_vao.render(moderngl.TRIANGLES)

        # 2. 6-pass separable ping-pong Gaussian blur
        for _ in range(3):
            self.bloom_fbo_b.use()
            self.bloom_tex_a.use(0)
            self.blur_prog["u_tex"].value = 0
            self.blur_prog["u_dir"].value = (1.2, 0.0)
            self.blur_vao.render(moderngl.TRIANGLES)

            self.bloom_fbo_a.use()
            self.bloom_tex_b.use(0)
            self.blur_prog["u_tex"].value = 0
            self.blur_prog["u_dir"].value = (0.0, 1.2)
            self.blur_vao.render(moderngl.TRIANGLES)

        # 3. Final composite to default screen framebuffer
        ctx.screen.use()
        ctx.viewport = (0, 0, *self.size)
        self.hdr_color.use(0)
        self.bloom_tex_a.use(1)
        self.hdr_depth.use(2)
        self.post_prog["u_hdr"].value = 0
        self.post_prog["u_bloom"].value = 1
        self.post_prog["u_depth"].value = 2
        self.post_prog["u_res"].value = (float(self.size[0]), float(self.size[1]))
        self.post_prog["u_speed"].value = self.post_speed
        self.post_prog["u_dash"].value = self.post_dash
        self.post_prog["u_slowmo"].value = self.slowmo_blend
        self.post_prog["u_hit_flash"].value = self.post_hit_flash
        self.post_prog["u_time"].value = float(self._last_time)
        self.post_vao.render(moderngl.TRIANGLES)
        ctx.enable(moderngl.DEPTH_TEST)

    def draw_menu_backdrop(self, level, t):
        self.slowmo_blend = 0.0
        self.post_speed = 0.0
        self.post_dash = 0.0
        self.post_hit_flash = 0.0
        self._last_time = t

        sx, sy, sz = level.spawn
        eye = np.array([
            sx + math.sin(t * 0.22) * 10.5,
            sy + 9.5 + math.sin(t * 0.16) * 2.2,
            sz - 6.0 - (t * 2.2) % 38.0,
        ], dtype=np.float32)
        target = np.array([
            sx + math.sin(t * 0.18 + 0.8) * 6.0,
            sy + 3.5,
            eye[2] - 32.0,
        ], dtype=np.float32)

        fwd = target - eye
        fwd = fwd / max(1e-6, float(np.linalg.norm(fwd)))
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        cam_right = np.cross(fwd, up)
        cam_right = cam_right / max(1e-6, float(np.linalg.norm(cam_right)))
        cam_up = np.cross(cam_right, fwd)

        aspect = self.size[0] / self.size[1]
        fov = 76.0
        self.proj = perspective(fov, aspect, 0.1, 680.0)
        self.view = look_at(eye, target, up)

        th = self.theme
        light_raw = np.array(th.light_dir if th else (0.45, 0.8, 0.35), dtype=np.float32)
        light_dir = light_raw / np.linalg.norm(light_raw)

        self._render_shadow_map(target, light_dir)

        self.hdr_fbo.use()
        self.ctx.viewport = (0, 0, *self.size)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self._hdr_pending = True

        self._draw_sky(fwd, cam_right, cam_up, fov, aspect, light_dir, t)

        self.prog["u_proj"].write(_m(self.proj))
        self.prog["u_view"].write(_m(self.view))
        self.prog["u_light_vp"].write(_m(self.light_vp))
        self.shadow_depth.use(3)
        self._set("u_shadow_map", 3)
        self._set("u_use_shadow", 1.0)
        self._set("u_light", tuple(light_dir))
        self._set("u_cam_pos", tuple(eye))
        self._set("u_sky_top", th.sky_top if th else (0.06, 0.10, 0.22))
        self._set("u_sky_horizon", th.sky_horizon if th else self.sky)
        self._set("u_fog_col", th.fog_color if th else self.sky)
        self._set("u_time", t)
        self._set("u_fog", (th.fog_density if th else 0.0056) * 0.78)
        self._set("u_slowmo", 0.0)
        self._upload_point_lights([])

        self.prog["u_model"].write(_m(np.identity(4, dtype=np.float32)))
        self.prog["u_tint"].value = (1.0, 1.0, 1.0)
        self._set("u_emit_add", 0.0)
        self._set("u_edges", 1.0)
        self._set("u_spec", 0.30)
        self.level_vao.render(moderngl.TRIANGLES)

    def draw_world(self, player, level, t, fov, reached_checkpoints=(), grapple_target=None, real_dt=1 / 60):
        self._last_time = t
        target_slow = 1.0 if player.slowmo_active else 0.0
        self.slowmo_blend += (target_slow - self.slowmo_blend) * min(1.0, real_dt * 12.0)

        from physics import look_vectors, ENEMY_AIM_TIME
        fwd, _, right = look_vectors(player.yaw, player.pitch)
        eye = player.eye.astype(np.float32)
        up = np.array([0, 1, 0], dtype=np.float32)
        r = player.cam_roll
        up_rolled = up * math.cos(r) + right.astype(np.float32) * math.sin(r)
        cam_right = np.cross(fwd, up_rolled)
        cam_right = cam_right / max(1e-6, float(np.linalg.norm(cam_right)))
        cam_up = np.cross(cam_right, fwd)

        aspect = self.size[0] / self.size[1]
        self.proj = perspective(fov, aspect, 0.05, 680.0)
        self.view = look_at(eye, eye + fwd.astype(np.float32), up_rolled)

        th = self.theme
        light_raw = np.array(th.light_dir if th else (0.45, 0.8, 0.35), dtype=np.float32)
        light_dir = light_raw / np.linalg.norm(light_raw)

        # Pass 1: Real-Time 2048x2048 Shadow Map centered around player
        self._render_shadow_map(player.pos, light_dir)

        # Pass 2: HDR Scene FBO
        self.hdr_fbo.use()
        self.ctx.viewport = (0, 0, *self.size)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self._hdr_pending = True

        # 1. Cyberpunk Skybox
        self._draw_sky(fwd, cam_right, cam_up, fov, aspect, light_dir, t)

        # Gather dynamic cyberpunk point lights near player
        pt_lights = []
        if player.slash_timer > 0.0:
            pt_lights.append((eye + fwd * 1.1, (0.12, 0.96, 1.00), 8.5))
        for proj in player.projectiles:
            col = (0.12, 0.96, 1.00) if proj.friendly else (1.00, 0.18, 0.24)
            pt_lights.append((proj.pos, col, 10.0))
        for las in getattr(level, "lasers", []):
            p0, p1 = las.endpoints(t)
            mid = (np.asarray(p0) + np.asarray(p1)) * 0.5
            if float(np.linalg.norm(mid - player.pos)) < 36.0:
                pt_lights.append((mid, (1.00, 0.12, 0.22), 11.0))
        for a in level.anchors:
            ap = np.asarray(a, dtype=np.float32)
            if float(np.linalg.norm(ap - player.pos)) < 34.0:
                pt_lights.append((ap, (1.00, 0.82, 0.18), 10.0))
        if self.goal_center is not None:
            pt_lights.append((np.asarray(self.goal_center) + np.array([0.0, 2.2, 0.0]), (0.14, 1.00, 0.56), 16.0))

        # 2. World Uniforms
        fog_col = th.fog_color if th else self.sky
        fog_density = th.fog_density if th else 0.0056
        self.prog["u_proj"].write(_m(self.proj))
        self.prog["u_view"].write(_m(self.view))
        self.prog["u_light_vp"].write(_m(self.light_vp))
        self.shadow_depth.use(3)
        self._set("u_shadow_map", 3)
        self._set("u_use_shadow", 1.0)
        self._set("u_light", tuple(light_dir))
        self._set("u_cam_pos", tuple(eye))
        self._set("u_sky_top", th.sky_top if th else (0.06, 0.10, 0.22))
        self._set("u_sky_horizon", th.sky_horizon if th else self.sky)
        self._set("u_fog_col", fog_col)
        self._set("u_time", t)
        self._set("u_fog", fog_density)
        self._set("u_slowmo", self.slowmo_blend)
        self._upload_point_lights(pt_lights)

        # 3. Level Geometry
        self.prog["u_model"].write(_m(np.identity(4, dtype=np.float32)))
        self.prog["u_tint"].value = (1.0, 1.0, 1.0)
        self._set("u_emit_add", 0.0)
        self._set("u_edges", 1.0)
        self._set("u_spec", 0.26)
        self.level_vao.render(moderngl.TRIANGLES)

        # 4. Checkpoint Arches
        for idx, (trig, _, _) in enumerate(level.checkpoints):
            reached = idx in reached_checkpoints
            col = (0.12, 1.00, 0.54) if reached else (0.12, 0.86, 1.00)
            emit = 1.15 if reached else 0.85
            x0, x1 = trig.min[0] + 0.15, trig.max[0] - 0.15
            y0 = trig.min[1]
            z_mid = (trig.min[2] + trig.max[2]) * 0.5
            h = 3.6
            self._draw_cube(translate(x0, y0 + h * 0.5, z_mid) @ scale(0.18, h, 0.18), (0.16, 0.18, 0.24), spec=0.6)
            self._draw_cube(translate(x1, y0 + h * 0.5, z_mid) @ scale(0.18, h, 0.18), (0.16, 0.18, 0.24), spec=0.6)
            self._draw_cube(translate(x0, y0 + h * 0.5, z_mid) @ scale(0.08, h * 0.85, 0.22), col, emit=emit)
            self._draw_cube(translate(x1, y0 + h * 0.5, z_mid) @ scale(0.08, h * 0.85, 0.22), col, emit=emit)
            self._draw_cube(translate((x0 + x1) * 0.5, y0 + h, z_mid) @ scale(x1 - x0 + 0.2, 0.16, 0.18), col, emit=emit)

        # 5. Goal Cyber-Uplink Beacon
        if self.goal_center is not None:
            gx, gy, gz = self.goal_center
            bob = math.sin(t * 2.8) * 0.25
            self._draw_cyl(translate(gx, gy + 4.8, gz) @ rot_x(math.pi / 2) @ scale(0.18, 0.18, 9.6),
                           (0.12, 1.0, 0.56), emit=1.35)
            self._draw_cube(translate(gx, gy + 2.5 + bob, gz) @ rot_y(t * 1.9)
                            @ rot_z(math.pi / 4) @ rot_x(math.pi / 4) @ scale(0.80, 0.80, 0.80),
                            (0.22, 1.0, 0.64), emit=1.55)

        # 6. Grapple Anchors
        for a in level.anchors:
            is_tgt = (grapple_target is not None and tuple(a) == tuple(grapple_target))
            is_latched = (player.grapple_anchor is not None and
                          float(np.linalg.norm(player.grapple_anchor - np.array(a))) < 0.25)
            pulse = (1.0 + 0.18 * math.sin(t * 8.5)) if (is_tgt or is_latched) else 1.0
            core_col = (0.12, 0.98, 1.00) if is_latched else (1.00, 0.84, 0.12)
            core_emit = 1.55 if (is_tgt or is_latched) else 0.95

            self._draw_cyl(translate(a[0], a[1] + 1.35, a[2]) @ rot_x(math.pi / 2) @ scale(0.11, 0.11, 2.2),
                           (0.18, 0.20, 0.25), spec=0.6)
            self._draw_cube(translate(a[0], a[1] + 0.55, a[2]) @ scale(0.72, 0.14, 0.24),
                            (0.24, 0.26, 0.32), spec=0.6)
            ring_m = translate(*a) @ rot_y(t * 0.9)
            for off in ((0.46, 0, 0), (-0.46, 0, 0)):
                self._draw_cube(ring_m @ translate(*off) @ scale(0.10, 0.92, 0.12), (0.20, 0.22, 0.28), spec=0.6)
            for off in ((0, 0.46, 0), (0, -0.46, 0)):
                self._draw_cube(ring_m @ translate(*off) @ scale(0.92, 0.10, 0.12), (0.20, 0.22, 0.28), spec=0.6)
            s = 0.58 * pulse
            core_m = translate(*a) @ rot_y(t * 2.2) @ rot_z(math.pi / 4) @ rot_x(math.pi / 4) @ scale(s, s, s)
            self._draw_cube(core_m, core_col, emit=core_emit, spec=0.8)

        # 7. Security Lasers
        for las in getattr(level, "lasers", []):
            p0, p1 = las.endpoints(t)
            self._draw_cube(translate(*p0) @ scale(0.28, 0.28, 0.28), (0.18, 0.20, 0.26), spec=0.7)
            self._draw_cube(translate(*p1) @ scale(0.28, 0.28, 0.28), (0.18, 0.20, 0.26), spec=0.7)
            pulse_w = 0.085 + 0.02 * math.sin(t * 14.0)
            self._draw_cable(p0, p1, pulse_w, (1.00, 0.08, 0.18), emit=1.65)
            self._draw_cable(p0, p1, 0.032, (1.00, 0.85, 0.85), emit=2.05)

        # 8. 3D Cybernetic Enemies
        p_center = player.pos + np.array([0.0, player.height * 0.55, 0.0])
        for e in player.enemies:
            if not e.alive:
                continue
            self._draw_enemy(e, t, p_center, ENEMY_AIM_TIME)

        # 9. Plasma Bolts & Shurikens
        for proj in player.projectiles:
            spd = float(np.linalg.norm(proj.vel))
            if spd > 1e-4:
                if getattr(proj, "kind", "bolt") == "shuriken":
                    sm = translate(*proj.pos) @ rot_y(t * 30.0)
                    self._draw_cyl(sm @ rot_x(math.pi / 2) @ scale(0.16, 0.16, 0.04), (0.68, 0.74, 0.82), emit=0.25, spec=0.95)
                    for k in range(4):
                        bm = sm @ rot_y(k * math.pi / 2.0)
                        self._draw_cube(bm @ translate(0.20, 0.0, 0.0) @ scale(0.28, 0.025, 0.09),
                                        (0.10, 0.98, 1.00), emit=1.75, spec=0.95)
                else:
                    d = proj.vel / spd
                    m = translate(*proj.pos) @ _basis_towards(d)
                    col = (0.12, 0.98, 1.00) if proj.friendly else (1.00, 0.16, 0.24)
                    core = (0.92, 1.00, 1.00) if proj.friendly else (1.00, 0.86, 0.35)
                    self._draw_cyl(m @ scale(0.14, 0.14, 0.85), col, emit=1.65)
                    self._draw_cyl(m @ scale(0.065, 0.065, 0.92), core, emit=2.10)

        # 10. GPU-INSTANCED Neon Rain (180 streaks) + Megacity Traffic (48 lanes) + All Sparks
        px, py, pz = float(player.pos[0]), float(player.pos[1]), float(player.pos[2])
        inst_list = []

        # 48 Flying hover-car light streams
        for lane in range(48):
            side = -1.0 if (lane % 2 == 0) else 1.0
            lane_x = px + side * (26.0 + (lane % 6) * 11.0)
            lane_y = -24.0 - (lane % 8) * 11.5
            spd_t = 32.0 + (lane % 5) * 10.0
            dir_z = 1.0 if (lane % 3 == 0) else -1.0
            span = 280.0
            car_z = pz - 140.0 + ((t * spd_t * dir_z + lane * 37.9) % span)
            col_t = (0.12, 0.96, 1.00) if dir_z < 0 else (1.00, 0.18, 0.28)
            inst_list.append((translate(lane_x, lane_y, car_z) @ scale(0.55, 0.32, 6.8), col_t, 1.65))

        # 180 3D Neon Rain streaks
        for r_i in range(180):
            ang = r_i * 2.3999632
            rad = 4.0 + (r_i % 15) * 2.4
            rx = px + math.cos(ang + r_i * 0.37) * rad
            rz = pz + math.sin(ang + r_i * 0.37) * rad
            ry = py + 14.0 - ((t * (24.0 + (r_i % 5) * 3.0) + r_i * 2.13) % 28.0)
            r_col = (0.28, 0.80, 1.00) if (r_i % 3 != 0) else (0.86, 0.32, 0.98)
            inst_list.append((translate(rx, ry, rz) @ scale(0.015, 0.82, 0.015), r_col, 0.95))

        # All Spark & Cyber Debris Particles in the same instanced pass!
        for pt in player.particles:
            fade = max(0.15, pt.life / pt.max_life)
            s = pt.size * fade
            m = translate(*pt.pos) @ rot_y(t * 8.0 + pt.pos[0]) @ rot_x(t * 6.0) @ scale(s, s, s)
            inst_list.append((m, pt.color, 1.55 * fade))

        self._draw_instanced_cubes(inst_list, fog_col, fog_density)

        # 11. Active Grapple Cable + Claw
        if player.grapple_anchor is not None:
            muzzle_w = eye + fwd * 0.62 - cam_right * 0.24 - cam_up * 0.19
            to_anchor = player.grapple_anchor - muzzle_w
            dist = float(np.linalg.norm(to_anchor))
            if dist > 0.2:
                d = to_anchor / dist
                hook_pos = player.grapple_anchor - d * 0.44
                self._draw_cable(muzzle_w, hook_pos, 0.020, (0.16, 0.18, 0.22), emit=0.05)
                self._draw_cable(muzzle_w, hook_pos, 0.008, (0.14, 0.96, 1.00), emit=1.25)
                self._draw_grapple_claw(hook_pos, d)

    def _draw_enemy(self, e, t, player_center, aim_max):
        jacket = getattr(e, "jacket", (0.92, 0.16, 0.26))
        pants = (0.11, 0.13, 0.18)
        boots = (0.07, 0.08, 0.11)
        chrome = (0.64, 0.70, 0.78)
        gun_dark = (0.16, 0.18, 0.23)
        skin = (0.76, 0.58, 0.48)
        visor = (1.00, 0.14, 0.24) if e.kind == "gangster" else (1.00, 0.76, 0.14)
        charge = min(1.0, e.aim_timer / max(aim_max, 0.01))
        bob = math.sin(t * 3.8 + e.pos[0] * 0.7 + e.pos[2] * 0.3) * 0.025
        m = translate(e.pos[0], e.pos[1] + bob, e.pos[2]) @ rot_y(e.facing)

        # Use custom Blender .glb mesh if provided in assets/
        custom_key = "enemy_gangster" if e.kind in ("gangster", "shield") else "enemy_goon"
        if custom_key in self.custom_meshes:
            _, vao = self.custom_meshes[custom_key]
            self._draw_mesh(vao, m, jacket, emit=0.15 + charge * 0.3, spec=0.65)
            muzzle = e.pos + np.array([math.sin(e.facing) * 0.72, 1.30 + bob, math.cos(e.facing) * 0.72])
            if charge > 0.08:
                thick = 0.012 + charge * 0.022
                col = (1.0, 0.84, 0.22) if charge > 0.82 else (1.0, 0.12, 0.22)
                self._draw_cable(muzzle, player_center, thick, col, emit=1.25 + charge * 0.85)
            return

        stride = math.sin(getattr(e, "walk_phase", 0.0)) * (0.28 if getattr(e, "moving", False) else 0.0)
        for idx_l, sx in enumerate((-0.17, 0.17)):
            ang = stride if idx_l == 0 else -stride
            leg = m @ translate(sx, 0.84, 0.0) @ rot_x(ang)
            self._draw_cyl(leg @ translate(0.0, -0.34, 0.0) @ rot_x(math.pi / 2) @ scale(0.18, 0.18, 0.72),
                           pants, spec=0.25)
            self._draw_cube(leg @ translate(0.0, -0.73, 0.04) @ scale(0.18, 0.22, 0.28), boots, spec=0.45)

        if e.kind in ("gangster", "shield"):
            self._draw_cube(m @ translate(0.0, 1.15, 0.0) @ scale(0.60, 0.74, 0.34), jacket, spec=0.55)
            self._draw_cube(m @ translate(0.0, 1.18, 0.02) @ scale(0.46, 0.56, 0.36), (0.13, 0.14, 0.19), spec=0.65)
            self._draw_cube(m @ translate(0.0, 1.24, 0.21) @ scale(0.30, 0.08, 0.03), jacket, emit=1.20 + charge * 0.5)
            self._draw_cube(m @ translate(0.0, 1.54, -0.06) @ scale(0.56, 0.18, 0.28), jacket, spec=0.60)
            self._draw_cube(m @ translate(0.0, 1.62, -0.06) @ scale(0.58, 0.04, 0.30), jacket, emit=1.05)
            self._draw_cube(m @ translate(0.0, 0.68, -0.14) @ scale(0.54, 0.46, 0.10), jacket, spec=0.45)
            self._draw_cyl(m @ translate(-0.36, 1.24, 0.08) @ rot_x(math.radians(32)) @ scale(0.13, 0.13, 0.56), chrome, spec=0.90)
            self._draw_cube(m @ translate(-0.42, 1.24, 0.08) @ scale(0.03, 0.04, 0.40), visor, emit=1.10)
            self._draw_cyl(m @ translate(0.35, 1.28, 0.22) @ rot_x(math.radians(10)) @ scale(0.14, 0.14, 0.54), jacket, spec=0.50)
            self._draw_cube(m @ translate(0.0, 1.72, 0.0) @ scale(0.30, 0.32, 0.30), skin, spec=0.25)
            self._draw_cube(m @ translate(0.0, 1.64, 0.10) @ scale(0.31, 0.14, 0.16), (0.10, 0.12, 0.16), spec=0.75)
            self._draw_cube(m @ translate(0.0, 1.76, 0.14) @ scale(0.32, 0.09, 0.08), visor, emit=1.55 + charge * 0.5)
            self._draw_cube(m @ translate(0.0, 1.88, -0.02) @ scale(0.32, 0.10, 0.32), (0.08, 0.09, 0.12), spec=0.4)
            self._draw_cube(m @ translate(0.28, 1.28, 0.44) @ scale(0.10, 0.13, 0.72), gun_dark, spec=0.85)
            self._draw_cube(m @ translate(0.28, 1.30, 0.80) @ scale(0.07, 0.07, 0.12), visor, emit=1.20 + charge * 1.1)
            if e.kind == "shield":
                sh = m @ translate(-0.04, 1.08, 0.56)
                self._draw_cube(sh @ scale(1.12, 1.54, 0.06), (0.06, 0.72, 0.96), emit=1.15 + 0.30 * math.sin(t * 7.0), spec=0.95)
                self._draw_cube(sh @ translate(0.0, 0.78, 0.01) @ scale(1.18, 0.08, 0.10), (0.18, 0.98, 1.00), emit=1.75)
                self._draw_cube(sh @ translate(0.0, -0.78, 0.01) @ scale(1.18, 0.08, 0.10), (0.18, 0.98, 1.00), emit=1.75)
                self._draw_cube(sh @ translate(-0.56, 0.0, 0.01) @ scale(0.08, 1.62, 0.10), (0.18, 0.98, 1.00), emit=1.65)
                self._draw_cube(sh @ translate(0.56, 0.0, 0.01) @ scale(0.08, 1.62, 0.10), (0.18, 0.98, 1.00), emit=1.65)
                self._draw_cube(sh @ translate(0.0, 0.18, 0.03) @ scale(0.68, 0.12, 0.04), (0.90, 1.00, 1.00), emit=1.95)
            muzzle = e.pos + np.array([math.sin(e.facing) * 0.78, 1.30 + bob, math.cos(e.facing) * 0.78])
        else:
            self._draw_cube(m @ translate(0.0, 1.16, 0.0) @ scale(0.52, 0.66, 0.30), jacket, spec=0.45)
            self._draw_cube(m @ translate(0.0, 1.16, 0.14) @ scale(0.22, 0.62, 0.05), (0.10, 0.11, 0.15), spec=0.30)
            self._draw_cube(m @ translate(0.0, 1.46, 0.0) @ scale(0.54, 0.08, 0.32), jacket, emit=0.95)
            self._draw_cyl(m @ translate(-0.33, 1.20, 0.06) @ rot_x(math.radians(38)) @ scale(0.12, 0.12, 0.50), chrome, spec=0.90)
            self._draw_cyl(m @ translate(0.32, 1.25, 0.20) @ rot_x(math.radians(8)) @ scale(0.13, 0.13, 0.48), jacket, spec=0.45)
            self._draw_cube(m @ translate(0.0, 1.68, 0.0) @ scale(0.28, 0.30, 0.28), skin, spec=0.25)
            self._draw_cube(m @ translate(0.0, 1.72, 0.13) @ scale(0.30, 0.08, 0.07), visor, emit=1.50 + charge * 0.5)
            self._draw_cube(m @ translate(0.0, 1.90, -0.01) @ scale(0.08, 0.20, 0.30), jacket, emit=1.10)
            self._draw_cube(m @ translate(0.26, 1.26, 0.40) @ scale(0.09, 0.12, 0.52), gun_dark, spec=0.80)
            self._draw_cube(m @ translate(0.26, 1.28, 0.66) @ scale(0.06, 0.06, 0.10), visor, emit=1.20 + charge * 1.0)
            muzzle = e.pos + np.array([math.sin(e.facing) * 0.64, 1.28 + bob, math.cos(e.facing) * 0.64])

        if charge > 0.08:
            thick = 0.012 + charge * 0.022
            col = (1.0, 0.84, 0.22) if charge > 0.82 else (1.0, 0.12, 0.22)
            self._draw_cable(muzzle, player_center, thick, col, emit=1.35 + charge * 0.95)

    def _draw_cable(self, a, b, thickness, color, emit=0.0):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1e-4:
            return
        m = translate(*((a + b) * 0.5)) @ _basis_towards(d / length) @ scale(thickness, thickness, length)
        self._draw_cyl(m, color, emit=emit, spec=0.75)

    def _draw_grapple_claw(self, pos, direction):
        basis = translate(*pos) @ _basis_towards(direction)
        metal = (0.66, 0.70, 0.78)
        dark = (0.18, 0.20, 0.26)
        glow = (0.12, 0.98, 1.00)

        self._draw_cyl(basis @ scale(0.11, 0.11, 0.34), dark, emit=0.05, spec=0.8)
        self._draw_cyl(basis @ translate(0.0, 0.0, 0.12) @ scale(0.18, 0.18, 0.10), metal, emit=0.08, spec=0.9)
        self._draw_cyl(basis @ translate(0.0, 0.0, -0.04) @ scale(0.14, 0.14, 0.05), glow, emit=1.35, spec=0.5)

        for k in range(3):
            ang = k * (2.0 * math.pi / 3.0)
            arm = basis @ rot_z(ang) @ translate(0.0, 0.12, 0.22) @ rot_x(math.radians(-34))
            self._draw_cube(arm @ scale(0.048, 0.055, 0.28), metal, emit=0.06, spec=0.9)
            tip = arm @ translate(0.0, -0.02, 0.16) @ rot_x(math.radians(58))
            self._draw_cube(tip @ scale(0.042, 0.044, 0.18), glow, emit=0.95, spec=0.9)

    def draw_viewmodel(self, player, dt, look_dx, look_dy, has_grapple_target=False):
        # Render viewmodel into the active HDR FBO so katana plasma edge glows with Bloom!
        self.viewmodel.update(dt, player, look_dx, look_dy)
        aspect = self.size[0] / self.size[1]
        squeeze = np.identity(4, dtype=np.float32)
        squeeze[2, 2], squeeze[2, 3] = 0.01, -0.99
        self.prog["u_proj"].write(_m(squeeze @ perspective(64, aspect, 0.01, 10.0)))
        self.prog["u_view"].write(_m(np.identity(4, dtype=np.float32)))
        self._set("u_use_shadow", 0.0)
        self._set("u_num_pts", 0)
        self._set("u_light", (0.35, 0.85, 0.42))
        self._set("u_cam_pos", (0.0, 0.0, 0.0))
        self._set("u_fog", 0.0)
        self._set("u_slowmo", 0.0)
        for shape, model, color, emit, spec in self.viewmodel.build_parts(player, has_grapple_target):
            vao = self.cyl_vao if shape == "cyl" else self.cube_vao
            self._draw_mesh(vao, model, color, emit=emit, edges=0.0, spec=spec)

    def draw_hud(self, surface):
        # Resolve HDR + Bloom + SSAO + ACES + FXAA to the screen before compositing HUD
        self._finish_postprocess()

        raw = pygame.image.tobytes(surface, "RGBA", True)
        # Fast dirty-check on strided bytes to skip redundant static-menu uploads
        sig = (len(raw), hash(raw[::257]))
        if sig != self._last_hud_sig:
            self.hud_tex.write(raw)
            self._last_hud_sig = sig

        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.hud_tex.use(0)
        self.hud_prog["u_tex"].value = 0
        self.hud_vao.render(moderngl.TRIANGLES)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)


def _basis_towards(d):
    z = np.asarray(d, dtype=np.float32)
    ref = np.array([0, 1, 0], dtype=np.float32) if abs(z[1]) < 0.95 else np.array([1, 0, 0], dtype=np.float32)
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.identity(4, dtype=np.float32)
    m[:3, 0], m[:3, 1], m[:3, 2] = x, y, z
    return m
