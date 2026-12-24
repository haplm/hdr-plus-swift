#include <metal_stdlib>
#include "../misc/constants.h"
using namespace metal;

/**
 Extracts perceptual (gamma 1/2.2) luminance in [0, 1] from a Bayer RGBA or Linear RGB RGBA texture.
 */
kernel void llp_extract_perceptual_luma(texture2d<float, access::read> in_rgba [[texture(0)]],
                                        texture2d<float, access::write> out_luma [[texture(1)]],
                                        constant float& black_level [[buffer(0)]],
                                        constant float& white_level [[buffer(1)]],
                                        constant int& is_bayer_rgba [[buffer(2)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_rgba.get_width());
    int h = int(in_rgba.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float4 p = in_rgba.read(gid);
    float range = max(1.0f, white_level - black_level);
    float lin;
    if (is_bayer_rgba == 1) {
        lin = 0.25f * (max(0.0f, p.x - black_level) + max(0.0f, p.y - black_level) +
                       max(0.0f, p.z - black_level) + max(0.0f, p.w - black_level)) / range;
    } else {
        lin = (0.25f * max(0.0f, p.x - black_level) + 0.50f * max(0.0f, p.y - black_level) +
               0.25f * max(0.0f, p.z - black_level)) / range;
    }
    float perc = pow(clamp(lin, 0.0f, 1.0f), 1.0f / 2.2f);
    out_luma.write(perc, gid);
}

/**
 2x Gaussian pyramid downsample using Burt-Adelson 5-tap separable weights [1, 4, 6, 4, 1]/16.
 */
kernel void llp_downsample_2x(texture2d<float, access::read> in_tex [[texture(0)]],
                              texture2d<float, access::write> out_tex [[texture(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    int ow = int(out_tex.get_width());
    int oh = int(out_tex.get_height());
    if (int(gid.x) >= ow || int(gid.y) >= oh) return;

    int iw = int(in_tex.get_width());
    int ih = int(in_tex.get_height());
    const float kw[5] = { 0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f };

    int cx = int(gid.x) * 2;
    int cy = int(gid.y) * 2;
    float acc = 0.0f;
    for (int dy = -2; dy <= 2; dy++) {
        int sy = clamp(cy + dy, 0, ih - 1);
        for (int dx = -2; dx <= 2; dx++) {
            int sx = clamp(cx + dx, 0, iw - 1);
            acc += kw[dy + 2] * kw[dx + 2] * in_tex.read(uint2(sx, sy)).r;
        }
    }
    out_tex.write(acc, gid);
}

/**
 Evaluates the Paris et al. (2011) Local Laplacian remapping function R(I; g_ref) for one
 discretization reference intensity `g_ref`.
 - `alpha_detail < 1.0` enhances local clarity / micro-contrast
 - `beta_edge < 1.0` compresses global dynamic range (lifts deep shadows & tames bright lamps with zero halos)
 */
kernel void llp_remap_image(texture2d<float, access::read> in_luma [[texture(0)]],
                            texture2d<float, access::write> out_remap [[texture(1)]],
                            constant float& g_ref [[buffer(0)]],
                            constant float& sigma_r [[buffer(1)]],
                            constant float& alpha_detail [[buffer(2)]],
                            constant float& beta_edge [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_luma.get_width());
    int h = int(in_luma.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float v = in_luma.read(gid).r;
    float d = v - g_ref;
    float ad = abs(d);
    float s = (d >= 0.0f) ? 1.0f : -1.0f;

    float mapped;
    if (ad <= sigma_r) {
        mapped = g_ref + s * sigma_r * pow(max(1e-6f, ad / sigma_r), alpha_detail);
    } else {
        mapped = g_ref + s * (beta_edge * (ad - sigma_r) + sigma_r);
    }
    out_remap.write(clamp(mapped, 0.0f, 1.0f), gid);
}

/**
 Computes the Laplacian band L_k = G_k - upsample(G_{k+1}) and linearly blends it into
 `out_lap` weighted by how close the input Gaussian pyramid value `in_gauss` is to `g_ref`.
 */
kernel void llp_accumulate_laplacian(texture2d<float, access::read> in_gauss [[texture(0)]],
                                     texture2d<float, access::read> remapped_fine [[texture(1)]],
                                     texture2d<float, access::read> remapped_coarse [[texture(2)]],
                                     texture2d<float, access::read_write> out_lap [[texture(3)]],
                                     constant float& g_ref [[buffer(0)]],
                                     constant float& inv_step [[buffer(1)]],
                                     constant int& is_residual [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    int w = int(out_lap.get_width());
    int h = int(out_lap.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float g_val = in_gauss.read(gid).r;
    float wt = max(0.0f, 1.0f - abs(g_val - g_ref) * inv_step);
    if (wt <= 0.0f) return;

    float band;
    if (is_residual == 1) {
        band = remapped_fine.read(gid).r;
    } else {
        int cw = int(remapped_coarse.get_width());
        int ch = int(remapped_coarse.get_height());
        float cx = clamp(0.5f * float(gid.x), 0.0f, float(cw - 1));
        float cy = clamp(0.5f * float(gid.y), 0.0f, float(ch - 1));
        int x0 = int(floor(cx)), y0 = int(floor(cy));
        int x1 = min(x0 + 1, cw - 1), y1 = min(y0 + 1, ch - 1);
        float fx = cx - float(x0), fy = cy - float(y0);
        float up = mix(
            mix(remapped_coarse.read(uint2(x0, y0)).r, remapped_coarse.read(uint2(x1, y0)).r, fx),
            mix(remapped_coarse.read(uint2(x0, y1)).r, remapped_coarse.read(uint2(x1, y1)).r, fx),
            fy
        );
        band = remapped_fine.read(gid).r - up;
    }

    float prev = out_lap.read(gid).r;
    out_lap.write(prev + wt * band, gid);
}

/**
 Collapses one level of the output Laplacian pyramid: out_fine = lap_fine + upsample(coarse).
 */
kernel void llp_collapse_level(texture2d<float, access::read> lap_fine [[texture(0)]],
                               texture2d<float, access::read> coarse [[texture(1)]],
                               texture2d<float, access::write> out_fine [[texture(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
    int w = int(out_fine.get_width());
    int h = int(out_fine.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    int cw = int(coarse.get_width());
    int ch = int(coarse.get_height());
    float cx = clamp(0.5f * float(gid.x), 0.0f, float(cw - 1));
    float cy = clamp(0.5f * float(gid.y), 0.0f, float(ch - 1));
    int x0 = int(floor(cx)), y0 = int(floor(cy));
    int x1 = min(x0 + 1, cw - 1), y1 = min(y0 + 1, ch - 1);
    float fx = cx - float(x0), fy = cy - float(y0);
    float up = mix(
        mix(coarse.read(uint2(x0, y0)).r, coarse.read(uint2(x1, y0)).r, fx),
        mix(coarse.read(uint2(x0, y1)).r, coarse.read(uint2(x1, y1)).r, fx),
        fy
    );
    out_fine.write(lap_fine.read(gid).r + up, gid);
}

/**
 Applies the reconstructed Local Laplacian perceptual luminance back onto the linear RAW RGBA texture
 with optional shadow floor boost and strict highlight shoulder protection.
 */
kernel void llp_apply_tonemap_rgba(texture2d<float, access::read_write> rgba_tex [[texture(0)]],
                                   texture2d<float, access::read> orig_perc [[texture(1)]],
                                   texture2d<float, access::read> new_perc [[texture(2)]],
                                   constant float& black_level [[buffer(0)]],
                                   constant float& white_level [[buffer(1)]],
                                   constant float& shadow_lift [[buffer(2)]],
                                   constant int& is_bayer_rgba [[buffer(3)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    int w = int(rgba_tex.get_width());
    int h = int(rgba_tex.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float po = clamp(orig_perc.read(gid).r, 0.0f, 1.0f);
    float pn = clamp(new_perc.read(gid).r, 0.0f, 1.0f);

    // Gentle shadow toe lift in perceptual space (protects highlights cleanly)
    if (shadow_lift > 0.0f) {
        float toe = pow(1.0f - smoothstep(0.0f, 0.65f, pn), 2.0f);
        pn = clamp(pn + shadow_lift * toe * pn, 0.0f, 1.0f);
    }

    float lin_o = pow(max(po, 1e-4f), 2.2f);
    float lin_n = pow(max(pn, 1e-4f), 2.2f);
    float gain = clamp(lin_n / lin_o, 0.45f, 4.5f);

    float4 p = rgba_tex.read(gid);
    float range = max(1.0f, white_level - black_level);
    float4 lin = max(float4(0.0f), p - black_level);

    // Soft highlight shoulder so lamps never hard-clip
    float peak = (is_bayer_rgba == 1) ? max(max(lin.x, lin.y), max(lin.z, lin.w)) : max(max(lin.x, lin.y), lin.z);
    if (peak * gain > 0.98f * range && peak > 1e-3f) {
        gain = min(gain, (0.98f * range) / peak);
    }

    float4 out_p = black_level + lin * gain;
    if (is_bayer_rgba == 0) out_p.w = 1.0f;
    rgba_tex.write(out_p, gid);
}
