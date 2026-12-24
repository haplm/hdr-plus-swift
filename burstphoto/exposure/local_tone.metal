#include <metal_stdlib>
#include "../misc/constants.h"
using namespace metal;

/**
 Extracts normalized linear log-luminance from either a Bayer RGBA texture or a Linear RGB RGBA texture.
 */
kernel void extract_luma_rgba(texture2d<float, access::read> in_rgba [[texture(0)]],
                              texture2d<float, access::write> out_luma [[texture(1)]],
                              constant float& black_level [[buffer(0)]],
                              constant float& white_level [[buffer(1)]],
                              constant int& is_bayer_rgba [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
    float4 p = in_rgba.read(gid);
    float range = max(1.0f, white_level - black_level);
    float luma;
    if (is_bayer_rgba == 1) {
        luma = 0.25f * (max(0.0f, p.x - black_level) + max(0.0f, p.y - black_level) +
                        max(0.0f, p.z - black_level) + max(0.0f, p.w - black_level)) / range;
    } else {
        luma = (0.25f * max(0.0f, p.x - black_level) + 0.50f * max(0.0f, p.y - black_level) +
                0.25f * max(0.0f, p.z - black_level)) / range;
    }
    out_luma.write(clamp(luma, 0.0f, 1.0f), gid);
}

/**
 Large-scale edge-preserving à-trous bilateral smooth of luminance for local tone mapping (prevents halos around bright lamps).
 */
kernel void smooth_base_luma_atrous(texture2d<float, access::read> in_luma [[texture(0)]],
                                    texture2d<float, access::write> out_luma [[texture(1)]],
                                    constant int& step_size [[buffer(0)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_luma.get_width());
    int h = int(in_luma.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    const float kw[5] = { 0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f };
    float c = in_luma.read(gid).r;
    float log_c = log2(c + 1e-4f);
    // Edge-stopping in log-luminance (stops across ~1.5 EV brightness jumps like lamps vs walls!)
    const float inv_2sig2 = 1.0f / (2.0f * 1.35f * 1.35f);

    float acc = 0.0f;
    float wsum = 0.0f;
    for (int dy = -2; dy <= 2; dy++) {
        int ny = clamp(int(gid.y) + dy * step_size, 0, h - 1);
        for (int dx = -2; dx <= 2; dx++) {
            int nx = clamp(int(gid.x) + dx * step_size, 0, w - 1);
            float v = in_luma.read(uint2(nx, ny)).r;
            float d = log2(v + 1e-4f) - log_c;
            float wt = kw[dy + 2] * kw[dx + 2] * exp(-d * d * inv_2sig2);
            acc += wt * v;
            wsum += wt;
        }
    }
    out_luma.write(acc / max(wsum, 1e-6f), gid);
}

/**
 Applies highlight-safe, halo-free local shadow recovery directly in linear RAW space.
 Boosts deep shadows smoothly according to the edge-preserving base luminance layer while
 preserving local micro-contrast and leaving highlights untouched.
 */
kernel void apply_local_shadow_lift_rgba(texture2d<float, access::read_write> rgba_tex [[texture(0)]],
                                         texture2d<float, access::read> base_luma [[texture(1)]],
                                         constant float& black_level [[buffer(0)]],
                                         constant float& white_level [[buffer(1)]],
                                         constant float& shadow_boost [[buffer(2)]],
                                         constant int& is_bayer_rgba [[buffer(3)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    float4 p = rgba_tex.read(gid);
    float b = clamp(base_luma.read(gid).r, 0.0f, 1.0f);

    // Smooth highlight-safe gain curve: strong in deep shadows (b < 0.15), smoothly -> 1.0 in midtones/highlights
    float shadow_weight = pow(1.0f - smoothstep(0.0f, 0.55f, b), 2.2f);
    float gain = 1.0f + shadow_boost * shadow_weight;

    // Soft shoulder protection near white_level so highlights never clip even locally
    float range = max(1.0f, white_level - black_level);
    float4 lin = max(float4(0.0f), p - black_level);
    float peak = (is_bayer_rgba == 1) ? max(max(lin.x, lin.y), max(lin.z, lin.w)) : max(max(lin.x, lin.y), lin.z);
    float max_safe_gain = (peak > 1e-3f) ? min(gain, (0.98f * range) / peak) : gain;
    float final_gain = max(1.0f, max_safe_gain);

    float4 lifted = black_level + lin * final_gain;
    if (is_bayer_rgba == 0) {
        lifted.w = 1.0f;
    }
    rgba_tex.write(lifted, gid);
}
