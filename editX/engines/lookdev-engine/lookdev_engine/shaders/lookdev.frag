#version 330 core
/*
 * editX lookdev-engine — Full Parity Single-Pass Cinema DI Shader (GLSL 330)
 * Stages:
 *   1. Rec.709 linear -> DaVinci Wide Gamut (DWG)
 *   2. ACES 1.3 Reference Gamut Compression (RGC)
 *   3. Pre-LUT linear red-orange anti-halation scatter + Black Pro-Mist
 *   4. Directional anamorphic streak flare on bright practicals
 *   5. DWG -> Rec.709 -> Kodak 2383 H&D emulsion curve + dye coupler crosstalk
 *   6. 3D LUT sampling (texture3D)
 *   7. Cosine-fourth optical vignette
 *   8. Luma-weighted 3-layer RGB dye-cloud organic film grain
 */

in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_frame;
uniform sampler3D u_lut3d;
uniform float u_lut_size;          // e.g. 33.0
uniform vec2 u_resolution;
uniform float u_frame_idx;

uniform float u_halation;          // 0.0..1.0
uniform float u_halation_thresh;   // default 0.60
uniform float u_promist;           // 0.0..1.0
uniform float u_anamorphic;        // 0.0..1.0
uniform float u_emulsion;          // 0.0..1.0 (Kodak 2383 dye crosstalk)
uniform float u_grain;             // 0.0..1.0
uniform float u_vignette;          // 0.0..1.0
uniform float u_use_lut;           // 1.0 = apply LUT, 0.0 = bypass

const vec3 REC709_LUMA = vec3(0.2126, 0.7152, 0.0722);

// Rec.709 <-> DaVinci Wide Gamut matrices (GLSL column-major)
const mat3 REC709_TO_DWG = mat3(
    0.493280, 0.068180, 0.017630,
    0.256460, 0.858890, 0.089760,
    0.250260, 0.072930, 0.892610
);
const mat3 DWG_TO_REC709 = mat3(
    2.1045, -0.1592, -0.0258,
   -0.6199,  1.2248, -0.1059,
   -0.4846, -0.0656,  1.1317
);
const mat3 KODAK_2383_DYE = mat3(
    1.072, -0.020, -0.028,
   -0.046,  1.036, -0.038,
   -0.026, -0.016,  1.066
);

float luma709(vec3 c) { return dot(c, REC709_LUMA); }

vec3 toLinear(vec3 c) {
    vec3 lo = c / 12.92;
    vec3 hi = pow(max((c + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
    return mix(hi, lo, step(c, vec3(0.04045)));
}

vec3 toRec709(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return clamp(mix(hi, lo, step(c, vec3(0.0031308))), 0.0, 1.0);
}

vec3 acesGamutCompress(vec3 x) {
    float ach = max(max(x.r, x.g), max(x.b, 1e-6));
    vec3 dist = (ach - x) / ach;
    vec3 thr = vec3(0.815, 0.803, 0.880);
    vec3 over = max(dist - thr, vec3(0.0));
    vec3 nd = thr + over / (vec3(1.0) + over * 2.2);
    return max(ach - mix(dist, nd, step(thr, dist)) * ach, vec3(0.0));
}

vec3 hdCurve2383(vec3 lin) {
    vec3 logE = log(max(lin / 0.18, vec3(1e-5))) / log(10.0);
    vec3 z = vec3(1.20, 1.18, 1.14) * 2.15 * logE;
    vec3 sig = 1.0 / (1.0 + exp(-clamp(z, -16.0, 16.0)));
    return clamp(0.020 + 0.960 * sig, 0.0, 1.0);
}

vec3 sampleLut3D(vec3 rgb) {
    float scale = (u_lut_size - 1.0) / u_lut_size;
    float offset = 0.5 / u_lut_size;
    return texture(u_lut3d, clamp(rgb, 0.0, 1.0) * scale + offset).rgb;
}

vec3 screenBlend(vec3 base, vec3 ov) {
    return clamp(1.0 - (1.0 - base) * (1.0 - ov), 0.0, 1.0);
}

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

vec3 gatherScatter(vec2 uv, float radiusPx, float thresh) {
    vec2 texel = radiusPx / max(u_resolution, vec2(1.0));
    vec3 acc = vec3(0.0);
    const vec2 dirs[8] = vec2[8](
        vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0),
        vec2(0.707, 0.707), vec2(-0.707, 0.707), vec2(0.707, -0.707), vec2(-0.707, -0.707)
    );
    for (int i = 0; i < 8; i++) {
        vec3 s = toLinear(texture(u_frame, clamp(uv + dirs[i] * texel, 0.0, 1.0)).rgb);
        float l = luma709(s);
        float m = clamp((l - thresh) / max(1.0 - thresh, 1e-4), 0.0, 1.0);
        acc += s * m;
    }
    return acc / 8.0;
}

vec3 gatherAnamorphic(vec2 uv, float thresh) {
    vec3 acc = vec3(0.0);
    float wsum = 0.0;
    for (int i = -6; i <= 6; i++) {
        float w = exp(-abs(float(i)) / 2.6);
        vec2 off = vec2(float(i) * 5.0 / max(u_resolution.x, 1.0), 0.0);
        vec3 s = toLinear(texture(u_frame, clamp(uv + off, 0.0, 1.0)).rgb);
        float l = luma709(s);
        float m = pow(clamp((l - thresh) / max(1.0 - thresh, 1e-4), 0.0, 1.0), 1.6);
        acc += s * m * w;
        wsum += w;
    }
    return acc / max(wsum, 1e-4);
}

void main() {
    vec3 lin = toLinear(texture(u_frame, v_uv).rgb);

    // 1-2. Wide-gamut DWG + ACES 1.3 Reference Gamut Compression
    vec3 dwg = acesGamutCompress(REC709_TO_DWG * lin);

    // 3. Pre-LUT linear anti-halation + Black Pro-Mist
    if (u_halation > 0.001) {
        vec3 tight = gatherScatter(v_uv, 3.5, u_halation_thresh);
        vec3 wide  = gatherScatter(v_uv, 16.0, u_halation_thresh);
        float h = 0.62 * luma709(tight) + 0.38 * luma709(wide);
        dwg = screenBlend(dwg, clamp(vec3(h) * vec3(1.0, 0.21, 0.045) * u_halation, 0.0, 1.0));
    }
    if (u_promist > 0.001) {
        dwg = screenBlend(dwg, gatherScatter(v_uv, 12.0, 0.44) * u_promist);
    }

    // 4. Optional directional anamorphic streak flare
    if (u_anamorphic > 0.001) {
        vec3 streak = gatherAnamorphic(v_uv, 0.78);
        dwg = screenBlend(dwg, streak * vec3(0.45, 0.78, 1.0) * u_anamorphic);
    }

    // 5. DWG -> Rec.709 -> Kodak 2383 H&D emulsion curve + dye coupler crosstalk
    vec3 linRec = max(DWG_TO_REC709 * dwg, vec3(0.0));
    vec3 col = toRec709(linRec);
    if (u_emulsion > 0.001) {
        vec3 emul = clamp(KODAK_2383_DYE * hdCurve2383(linRec), 0.0, 1.0);
        col = mix(col, emul, u_emulsion);
    }

    // 6. 3D LUT grading
    if (u_use_lut > 0.5) {
        col = sampleLut3D(col);
    }

    // 7. Cosine-fourth optical vignette
    if (u_vignette > 0.001) {
        vec2 centered = (v_uv - 0.5) * 2.0;
        float theta = clamp(length(centered) * 0.52, 0.0, 1.4137);
        float c = cos(theta);
        col *= 1.0 - u_vignette * (1.0 - c * c * c * c);
    }

    // 8. Luma-weighted 3-layer RGB dye-cloud organic film grain
    if (u_grain > 0.001) {
        float l = clamp(luma709(col), 0.0, 1.0);
        float weight = pow(max(sin(3.14159265 * l), 0.0), 1.3);
        vec2 sBase = v_uv * u_resolution + vec2(u_frame_idx * 17.3, u_frame_idx * 31.7);
        vec3 n = vec3(
            hash21(sBase + vec2(1.1, 0.3)) - 0.5,
            hash21(sBase + vec2(4.7, 2.9)) - 0.5,
            hash21(sBase * 0.85 + vec2(9.2, 6.1)) - 0.5
        ) * 2.0;
        col = clamp(col + n * weight * (u_grain * 0.14), 0.0, 1.0);
    }

    fragColor = vec4(col, 1.0);
}
