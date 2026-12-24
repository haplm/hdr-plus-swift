#include <metal_stdlib>
#include "../misc/constants.h"
using namespace metal;

/**
 Computes per-row trimmed-mean deviation per Bayer phase (even/odd columns) to detect
 horizontal read-amplifier banding (Fixed-Pattern Noise on Nikon D610 / Sony RX1 shadows).
 */
kernel void compute_row_banding_bias(texture2d<float, access::read> in_bayer [[texture(0)]],
                                     device float* row_bias [[buffer(0)]],
                                     constant float& shadow_limit [[buffer(1)]],
                                     constant float& black_level [[buffer(2)]],
                                     uint gid [[thread_position_in_grid]]) {
    int y = int(gid);
    int w = int(in_bayer.get_width());
    int h = int(in_bayer.get_height());
    if (y >= h) return;

    int y_up = max(0, y - 2);
    int y_dn = min(h - 1, y + 2);

    float diff_sum = 0.0f;
    int count = 0;

    // Stride 2 to compare identical Bayer color phase vertically
    for (int x = 0; x < w; x += 2) {
        float c = in_bayer.read(uint2(x, y)).r;
        float u = in_bayer.read(uint2(x, y_up)).r;
        float d = in_bayer.read(uint2(x, y_dn)).r;
        float ref = 0.5f * (u + d);

        // Only accumulate in shadow/midtone smooth pixels (skip bright highlights & strong edges)
        if (c < shadow_limit && ref < shadow_limit && abs(u - d) < (shadow_limit - black_level) * 0.15f) {
            float diff = c - ref;
            // Robust clamp so texture outliers don't skew row bias
            float lim = max(12.0f, (shadow_limit - black_level) * 0.08f);
            if (abs(diff) < lim) {
                diff_sum += diff;
                count += 1;
            }
        }
    }

    // Only apply bias if enough smooth pixels contributed to this row
    row_bias[y] = (count > w / 16) ? (diff_sum / float(count)) : 0.0f;
}

kernel void apply_row_banding_correction(texture2d<float, access::read_write> bayer [[texture(0)]],
                                         device const float* row_bias [[buffer(0)]],
                                         constant float& shadow_limit [[buffer(1)]],
                                         constant float& black_level [[buffer(2)]],
                                         constant float& strength [[buffer(3)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    int w = int(bayer.get_width());
    int h = int(bayer.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float v = bayer.read(gid).r;
    // Fade correction smoothly out above shadows so highlights are never shifted
    float fade = 1.0f - smoothstep(black_level, shadow_limit, v);
    float bias = row_bias[gid.y] * strength * fade;
    bayer.write(max(0.0f, v - bias), gid);
}

/**
 Guided Highlight Reconstruction on packed Bayer RGBA (or Linear RGB RGBA).
 When 1 or 2 color channels clip at white_level (e.g. Red under tungsten lamps, or Green in bright sky),
 reconstructs the missing channel intensity from unclipped channels using the local neighborhood's
 white-balanced color ratios (inspired by darktable Guided Laplacians & RawTherapee Color Propagation).
 */
kernel void reconstruct_highlights_rgba(texture2d<float, access::read> in_rgba [[texture(0)]],
                                        texture2d<float, access::write> out_rgba [[texture(1)]],
                                        constant float& white_level [[buffer(0)]],
                                        constant float4& black_levels [[buffer(1)]],
                                        constant float4& wb_gains [[buffer(2)]],
                                        constant int& is_bayer_rgba [[buffer(3)]],
                                        constant int4& cfa_2x2 [[buffer(4)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_rgba.get_width());
    int h = int(in_rgba.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float4 p = in_rgba.read(gid);
    float clip_thresh = 0.965f * white_level;

    // Fast path: if no channel is near clipping, pass through untouched
    bool any_clipped = (p.x >= clip_thresh) || (p.y >= clip_thresh) || (p.z >= clip_thresh) ||
                       (is_bayer_rgba == 1 && p.w >= clip_thresh);
    if (!any_clipped) {
        out_rgba.write(p, gid);
        return;
    }

    float wb[3] = { max(0.25f, wb_gains.x), max(0.25f, wb_gains.y), max(0.25f, wb_gains.z) };
    int keys[4] = { cfa_2x2.x, cfa_2x2.y, cfa_2x2.z, cfa_2x2.w };
    float bl[4] = { black_levels.x, black_levels.y, black_levels.z, black_levels.w };

    auto extract_wb_rgb = [&](float4 q, thread float3& rgb_wb, thread bool3& clipped) {
        if (is_bayer_rgba == 1) {
            float vals[4] = { q.x, q.y, q.z, q.w };
            float r = 0, g_sum = 0, g_cnt = 0, b = 0;
            bool cr = false, cg = false, cb = false;
            for (int k = 0; k < 4; k++) {
                float lin = max(0.0f, vals[k] - bl[k]);
                bool cl = (vals[k] >= clip_thresh);
                if (keys[k] == 0) { r = lin * wb[0]; cr = cl; }
                else if (keys[k] == 2) { b = lin * wb[2]; cb = cl; }
                else { g_sum += lin * wb[1]; g_cnt += 1.0f; cg = cg || cl; }
            }
            rgb_wb = float3(r, (g_cnt > 0.0f ? g_sum / g_cnt : 0.0f), b);
            clipped = bool3(cr, cg, cb);
        } else {
            rgb_wb = float3(
                max(0.0f, q.x - bl[0]) * wb[0],
                max(0.0f, q.y - bl[1]) * wb[1],
                max(0.0f, q.z - bl[2]) * wb[2]
            );
            clipped = bool3(q.x >= clip_thresh, q.y >= clip_thresh, q.z >= clip_thresh);
        }
    };

    float3 cur_rgb;
    bool3 cur_clip;
    extract_wb_rgb(p, cur_rgb, cur_clip);

    // If ALL 3 channels are hard-clipped, desaturate smoothly to neutral white at the maximum WB channel
    if (cur_clip.x && cur_clip.y && cur_clip.z) {
        float peak = max(cur_rgb.x, max(cur_rgb.y, cur_rgb.z));
        float3 rec = float3(peak);
        if (is_bayer_rgba == 1) {
            float out_v[4];
            for (int k = 0; k < 4; k++) {
                int ch = keys[k];
                out_v[k] = bl[k] + rec[ch] / wb[ch];
            }
            out_rgba.write(float4(out_v[0], out_v[1], out_v[2], out_v[3]), gid);
        } else {
            out_rgba.write(float4(bl[0] + rec.x / wb[0], bl[1] + rec.y / wb[1], bl[2] + rec.z / wb[2], 1.0f), gid);
        }
        return;
    }

    // Gather reliable unclipped color ratios from a 9x9 neighborhood around the highlight border
    float3 ratio_acc = float3(0.0f);
    float3 w_acc = float3(0.0f);

    for (int dy = -4; dy <= 4; dy++) {
        int ny = clamp(int(gid.y) + dy, 0, h - 1);
        for (int dx = -4; dx <= 4; dx++) {
            int nx = clamp(int(gid.x) + dx, 0, w - 1);
            float3 n_rgb;
            bool3 n_clip;
            extract_wb_rgb(in_rgba.read(uint2(nx, ny)), n_rgb, n_clip);
            if (!n_clip.x && !n_clip.y && !n_clip.z) {
                float lum = (n_rgb.x + n_rgb.y + n_rgb.z) / 3.0f;
                if (lum > 10.0f) {
                    float dist2 = float(dx * dx + dy * dy);
                    float wt = exp(-dist2 / 12.0f) * lum; // weight brighter valid neighbors near the rim more
                    ratio_acc += wt * (n_rgb / lum);
                    w_acc += float3(wt);
                }
            }
        }
    }

    // Expected local chromaticity (fallback to neutral [1,1,1] if inside a huge solid clipped lamp)
    float3 target_chroma = (w_acc.x > 1e-4f) ? (ratio_acc / w_acc) : float3(1.0f);
    // Clamp chroma softly so highlight reconstruction stays natural
    target_chroma = clamp(target_chroma, float3(0.45f), float3(2.0f));

    // Estimate true unclipped luminance from whichever channels are NOT clipped
    float lum_est = 0.0f;
    float lum_w = 0.0f;
    if (!cur_clip.x) { lum_est += cur_rgb.x / target_chroma.x; lum_w += 1.0f; }
    if (!cur_clip.y) { lum_est += cur_rgb.y / target_chroma.y; lum_w += 1.0f; }
    if (!cur_clip.z) { lum_est += cur_rgb.z / target_chroma.z; lum_w += 1.0f; }
    lum_est = (lum_w > 0.0f) ? (lum_est / lum_w) : max(cur_rgb.x, max(cur_rgb.y, cur_rgb.z));

    // Reconstruct clipped channels (never lower a channel below its measured clipped value!)
    float3 rec_rgb = cur_rgb;
    if (cur_clip.x) rec_rgb.x = max(cur_rgb.x, lum_est * target_chroma.x);
    if (cur_clip.y) rec_rgb.y = max(cur_rgb.y, lum_est * target_chroma.y);
    if (cur_clip.z) rec_rgb.z = max(cur_rgb.z, lum_est * target_chroma.z);

    if (is_bayer_rgba == 1) {
        float out_v[4] = { p.x, p.y, p.z, p.w };
        for (int k = 0; k < 4; k++) {
            int ch = keys[k];
            if ((ch == 0 && cur_clip.x) || (ch == 1 && cur_clip.y) || (ch == 2 && cur_clip.z)) {
                out_v[k] = max(out_v[k], bl[k] + rec_rgb[ch] / wb[ch]);
            }
        }
        out_rgba.write(float4(out_v[0], out_v[1], out_v[2], out_v[3]), gid);
    } else {
        out_rgba.write(float4(
            bl[0] + rec_rgb.x / wb[0],
            bl[1] + rec_rgb.y / wb[1],
            bl[2] + rec_rgb.z / wb[2],
            1.0f
        ), gid);
    }
}

/**
 Generalized Anscombe Variance-Stabilizing Transform (Makitalo & Foi 2013):
   f(z) = (2 / gain) * sqrt(max(0, gain * z + 3/8 * gain^2 + read_var))
 Maps Poisson-Gaussian sensor noise (where variance = gain * signal + read_var)
 into homoscedastic Gaussian noise with constant unit variance (sigma = 1.0) everywhere!
 */
kernel void anscombe_forward_rgba(texture2d<float, access::read> in_rgba [[texture(0)]],
                                  texture2d<float, access::write> out_rgba [[texture(1)]],
                                  constant float& gain [[buffer(0)]],
                                  constant float& read_var [[buffer(1)]],
                                  constant float4& black_levels [[buffer(2)]],
                                  constant int& is_bayer_rgba [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    float4 p = in_rgba.read(gid);
    float g = max(1e-4f, gain);
    float c = 0.375f * g * g + max(0.0f, read_var);
    float inv_g = 2.0f / g;

    float4 lin = p - black_levels;
    float4 vst = inv_g * sqrt(max(float4(0.0f), g * lin + c));
    if (is_bayer_rgba == 0) vst.w = 1.0f;
    out_rgba.write(vst, gid);
}

/**
 Exact algebraic inverse of Generalized Anscombe Transform with unbiased asymptotic correction.
 */
kernel void anscombe_inverse_rgba(texture2d<float, access::read> in_rgba [[texture(0)]],
                                  texture2d<float, access::write> out_rgba [[texture(1)]],
                                  constant float& gain [[buffer(0)]],
                                  constant float& read_var [[buffer(1)]],
                                  constant float4& black_levels [[buffer(2)]],
                                  constant int& is_bayer_rgba [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    float4 y = in_rgba.read(gid);
    float g = max(1e-4f, gain);
    // Exact inverse: z = g * (y/2)^2 - 3/8 * g - read_var / g  (+ asymptotic bias correction - 0.25*g)
    float4 half_y = 0.5f * max(float4(0.0f), y);
    float4 lin = g * (half_y * half_y) - (0.375f * g) - (max(0.0f, read_var) / g);
    float4 out_p = black_levels + max(float4(0.0f), lin);
    if (is_bayer_rgba == 0) out_p.w = 1.0f;
    out_rgba.write(out_p, gid);
}

/**
 Estimates tile-wise (mean_signal, noise_variance) pairs on a 4-channel RGBA texture
 so we can fit the exact Poisson-Gaussian noise model: var(I) = gain * I + read_var.
 */
kernel void estimate_tile_mean_var(texture2d<float, access::read> ref_rgba [[texture(0)]],
                                   texture2d<float, access::write> mean_var_out [[texture(1)]],
                                   constant int& tile_size [[buffer(0)]],
                                   constant float& black_level [[buffer(1)]],
                                   constant float& white_level [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    int x0 = int(gid.x) * tile_size;
    int y0 = int(gid.y) * tile_size;
    int w = int(ref_rgba.get_width());
    int h = int(ref_rgba.get_height());
    if (x0 + tile_size >= w || y0 + tile_size >= h) {
        mean_var_out.write(float4(0.0f), gid);
        return;
    }

    float4 sum_abs_lap = float4(0.0f);
    float4 sum_val = float4(0.0f);
    int cnt = 0;

    for (int dy = 1; dy < tile_size - 1; dy++) {
        for (int dx = 1; dx < tile_size - 1; dx++) {
            int x = x0 + dx;
            int y = y0 + dy;
            float4 tl = ref_rgba.read(uint2(x - 1, y - 1));
            float4 tc = ref_rgba.read(uint2(x,     y - 1));
            float4 tr = ref_rgba.read(uint2(x + 1, y - 1));
            float4 ml = ref_rgba.read(uint2(x - 1, y    ));
            float4 mc = ref_rgba.read(uint2(x,     y    ));
            float4 mr = ref_rgba.read(uint2(x + 1, y    ));
            float4 bl = ref_rgba.read(uint2(x - 1, y + 1));
            float4 bc = ref_rgba.read(uint2(x,     y + 1));
            float4 br = ref_rgba.read(uint2(x + 1, y + 1));
            float4 lap = (tl + tr + bl + br) - 2.0f * (tc + ml + mr + bc) + 4.0f * mc;
            sum_abs_lap += abs(lap);
            sum_val += mc;
            cnt += 1;
        }
    }

    if (cnt == 0) {
        mean_var_out.write(float4(0.0f), gid);
        return;
    }

    float4 mv = sum_val / float(cnt);
    float avg = 0.25f * (mv.x + mv.y + mv.z + mv.w);
    if (avg <= black_level + 1.0f || (white_level > 0.0f && avg > 0.85f * white_level)) {
        mean_var_out.write(float4(0.0f), gid);
        return;
    }

    float4 sig4 = 0.2088856895f * (sum_abs_lap / float(cnt));
    float sig = 0.25f * (sig4.x + sig4.y + sig4.z + sig4.w);
    mean_var_out.write(float4(max(0.0f, avg - black_level), sig * sig, 1.0f, 0.0f), gid);
}
