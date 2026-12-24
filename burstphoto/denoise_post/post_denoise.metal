#include <metal_stdlib>
#include "../misc/constants.h"
using namespace metal;

static inline void sort2(thread float& a, thread float& b) {
    float lo = min(a, b);
    float hi = max(a, b);
    a = lo;
    b = hi;
}

static inline float despeckle_channel(float c, thread float nb[8], float sigma) {
    // 8-element Bose-Nelson sorting network (exact, zero branches)
    sort2(nb[0], nb[1]); sort2(nb[2], nb[3]); sort2(nb[4], nb[5]); sort2(nb[6], nb[7]);
    sort2(nb[0], nb[2]); sort2(nb[1], nb[3]); sort2(nb[4], nb[6]); sort2(nb[5], nb[7]);
    sort2(nb[1], nb[2]); sort2(nb[5], nb[6]);
    sort2(nb[0], nb[4]); sort2(nb[1], nb[5]); sort2(nb[2], nb[6]); sort2(nb[3], nb[7]);
    sort2(nb[2], nb[4]); sort2(nb[3], nb[5]);
    sort2(nb[1], nb[2]); sort2(nb[3], nb[4]); sort2(nb[5], nb[6]);

    float min1 = nb[0];
    float min2 = nb[1];
    float med  = 0.5f * (nb[3] + nb[4]);
    float max2 = nb[6];
    float max1 = nb[7];
    float spread = max(0.0f, max2 - min2);

    // Cold / dark pinpoint pixel: strictly below all 8 same-color neighbors
    float cold_thresh1 = max(0.35f * sigma, 0.15f * spread);
    float cold_thresh2 = max(1.10f * sigma, 0.45f * spread);
    if (c < min1 - cold_thresh1 || c < min2 - cold_thresh2) {
        return med;
    }

    // Hot / bright pinpoint pixel: strictly above all 8 same-color neighbors
    float hot_thresh1 = max(0.50f * sigma, 0.22f * spread);
    float hot_thresh2 = max(1.35f * sigma, 0.55f * spread);
    if (c > max1 + hot_thresh1 || c > max2 + hot_thresh2) {
        return med;
    }

    return c;
}

/**
 Removes isolated hot, cold, dead, and high-ISO impulse outlier pixels strictly within each
 color channel BEFORE bilateral denoising (which would otherwise preserve outliers).
 Real edges, lines, and textures are left 100% untouched.
 */
kernel void despeckle_impulse_rgba(texture2d<float, access::read> in_tex [[texture(0)]],
                                   texture2d<float, access::write> out_tex [[texture(1)]],
                                   constant int& step_size [[buffer(0)]],
                                   constant float& sigma [[buffer(1)]],
                                   constant int& is_bayer_rgba [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_tex.get_width());
    int h = int(in_tex.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float4 center = in_tex.read(gid);

    int x0 = clamp(int(gid.x) - step_size, 0, w - 1);
    int x1 = int(gid.x);
    int x2 = clamp(int(gid.x) + step_size, 0, w - 1);
    int y0 = clamp(int(gid.y) - step_size, 0, h - 1);
    int y1 = int(gid.y);
    int y2 = clamp(int(gid.y) + step_size, 0, h - 1);

    float4 p0 = in_tex.read(uint2(x0, y0));
    float4 p1 = in_tex.read(uint2(x1, y0));
    float4 p2 = in_tex.read(uint2(x2, y0));
    float4 p3 = in_tex.read(uint2(x0, y1));
    float4 p4 = in_tex.read(uint2(x2, y1));
    float4 p5 = in_tex.read(uint2(x0, y2));
    float4 p6 = in_tex.read(uint2(x1, y2));
    float4 p7 = in_tex.read(uint2(x2, y2));

    float nx[8] = { p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x };
    float ny[8] = { p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y };
    float nz[8] = { p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z };

    float ox = despeckle_channel(center.x, nx, sigma);
    float oy = despeckle_channel(center.y, ny, sigma);
    float oz = despeckle_channel(center.z, nz, sigma);
    float ow = center.w;

    if (is_bayer_rgba == 1) {
        float nw[8] = { p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w };
        ow = despeckle_channel(center.w, nw, sigma);
    }

    out_tex.write(float4(ox, oy, oz, ow), gid);
}

/**
 Edge-preserving À-Trous cross-bilateral denoiser in opponent color space (Y, Co, Cg)
 operating on a 4-channel packed Bayer RGBA texture (half resolution, exact CFA preservation)
 OR a 3-channel Linear RGB RGBA texture.
 - Applies strong luminance-guided smoothing to chroma (Co, Cg) to eliminate high-ISO color blotches.
 - Applies gentle edge-preserving smoothing to luminance (Y) to reduce residual grain without plastic look.
 */
kernel void post_denoise_atrous_rgba(texture2d<float, access::read> in_tex [[texture(0)]],
                                     texture2d<float, access::write> out_tex [[texture(1)]],
                                     constant int& step_size [[buffer(0)]],
                                     constant float& sigma_luma [[buffer(1)]],
                                     constant float& sigma_chroma [[buffer(2)]],
                                     constant int& is_bayer_rgba [[buffer(3)]],
                                     constant int& cfa0 [[buffer(4)]],
                                     constant int& cfa1 [[buffer(5)]],
                                     constant int& cfa2 [[buffer(6)]],
                                     constant int& cfa3 [[buffer(7)]],
                                     constant float4& wb_gains [[buffer(8)]],
                                     constant float4& black_levels [[buffer(9)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_tex.get_width());
    int h = int(in_tex.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    // 5-tap B3-spline à-trous kernel weights: [1/16, 1/4, 3/8, 1/4, 1/16]
    const float kw[5] = { 0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f };

    float wb_r = max(0.25f, wb_gains.x);
    float wb_g = max(0.25f, wb_gains.y);
    float wb_b = max(0.25f, wb_gains.z);

    // Convert packed 4-channel pixel into WHITE-BALANCED linear YCoCg space
    // so tungsten-amplified Blue noise is properly seen and eliminated without leaving blue blotches.
    auto to_ycocg = [&](float4 p) -> float4 {
        float r = 0.0f, g1 = 0.0f, g2 = 0.0f, b = 0.0f;
        if (is_bayer_rgba == 1) {
            float vals[4] = { p.x - black_levels.x, p.y - black_levels.y, p.z - black_levels.z, p.w - black_levels.w };
            int keys[4] = { cfa0, cfa1, cfa2, cfa3 };
            bool got_g1 = false;
            for (int k = 0; k < 4; k++) {
                if (keys[k] == 0) r = vals[k] * wb_r;
                else if (keys[k] == 2) b = vals[k] * wb_b;
                else {
                    if (!got_g1) { g1 = vals[k] * wb_g; got_g1 = true; }
                    else { g2 = vals[k] * wb_g; }
                }
            }
            float g = 0.5f * (g1 + g2);
            float gd = g1 - g2;
            float co = r - b;
            float t = b + 0.5f * co;
            float cg = g - t;
            float y = t + 0.5f * cg;
            return float4(y, co, cg, gd);
        } else {
            float r_ = (p.x - black_levels.x) * wb_r;
            float g_ = (p.y - black_levels.y) * wb_g;
            float b_ = (p.z - black_levels.z) * wb_b;
            float co = r_ - b_;
            float t = b_ + 0.5f * co;
            float cg = g_ - t;
            float y = t + 0.5f * cg;
            return float4(y, co, cg, 0.0f);
        }
    };

    float4 center_raw = in_tex.read(gid);
    float4 center_ycc = to_ycocg(center_raw);

    float inv_2sig_y2 = (sigma_luma > 1e-4f) ? (1.0f / (2.0f * sigma_luma * sigma_luma)) : 0.0f;
    float inv_2sig_c2 = (sigma_chroma > 1e-4f) ? (1.0f / (2.0f * sigma_chroma * sigma_chroma)) : 0.0f;
    // Edge guide on luminance for chroma (stops cleanly at architectural/letter edges while erasing wide blotches)
    float chroma_edge_sig = max(sigma_chroma * 0.45f, 1e-3f);
    float inv_2sig_ce2 = 1.0f / (2.0f * chroma_edge_sig * chroma_edge_sig);

    float acc_y = 0.0f, w_y = 0.0f;
    float acc_co = 0.0f, acc_cg = 0.0f, w_c = 0.0f;

    for (int dy = -2; dy <= 2; dy++) {
        int ny = clamp(int(gid.y) + dy * step_size, 0, h - 1);
        float wy_sp = kw[dy + 2];
        for (int dx = -2; dx <= 2; dx++) {
            int nx = clamp(int(gid.x) + dx * step_size, 0, w - 1);
            float w_sp = wy_sp * kw[dx + 2];

            float4 q = to_ycocg(in_tex.read(uint2(nx, ny)));
            float diff_y = q.x - center_ycc.x;
            float dy2 = diff_y * diff_y;

            // Luminance bilateral weight (skipped on coarse chroma-only passes when sigma_luma == 0)
            float wy = (sigma_luma > 1e-4f) ? (w_sp * exp(-dy2 * inv_2sig_y2)) : ((dx == 0 && dy == 0) ? 1.0f : 0.0f);
            acc_y += wy * q.x;
            w_y += wy;

            // Cross-bilateral chroma weight (guided by both chroma diff and luminance edge)
            float dc2 = (q.y - center_ycc.y) * (q.y - center_ycc.y) + (q.z - center_ycc.z) * (q.z - center_ycc.z);
            float wc = (sigma_chroma > 1e-4f) ? (w_sp * exp(-dc2 * inv_2sig_c2 - dy2 * inv_2sig_ce2)) : ((dx == 0 && dy == 0) ? 1.0f : 0.0f);
            acc_co += wc * q.y;
            acc_cg += wc * q.z;
            w_c += wc;
        }
    }

    float fy = acc_y / max(w_y, 1e-6f);
    float fco = acc_co / max(w_c, 1e-6f);
    float fcg = acc_cg / max(w_c, 1e-6f);

    // Preserve Nyquist Bayer G1-G2 detail via noise-gated soft shrinkage instead of spatial blurring
    float fgd = center_ycc.w;
    if (is_bayer_rgba == 1 && step_size == 1 && sigma_luma > 1e-4f) {
        float mag = abs(fgd);
        float thresh = 0.65f * sigma_luma;
        fgd = (mag > thresh) ? copysign(mag - 0.5f * thresh, fgd) : (fgd * 0.5f);
    }

    // Inverse YCoCg -> White-Balanced RGB -> Un-white-balanced Camera RAW RGB
    float t = fy - 0.5f * fcg;
    float g = fcg + t;
    float b = t - 0.5f * fco;
    float r = b + fco;

    if (is_bayer_rgba == 1) {
        float g1 = g + 0.5f * fgd;
        float g2 = g - 0.5f * fgd;
        float out_vals[4];
        float bl_arr[4] = { black_levels.x, black_levels.y, black_levels.z, black_levels.w };
        int keys[4] = { cfa0, cfa1, cfa2, cfa3 };
        bool put_g1 = false;
        for (int k = 0; k < 4; k++) {
            if (keys[k] == 0) out_vals[k] = bl_arr[k] + r / wb_r;
            else if (keys[k] == 2) out_vals[k] = bl_arr[k] + b / wb_b;
            else {
                if (!put_g1) { out_vals[k] = bl_arr[k] + g1 / wb_g; put_g1 = true; }
                else { out_vals[k] = bl_arr[k] + g2 / wb_g; }
            }
        }
        out_tex.write(float4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]), gid);
    } else {
        out_tex.write(float4(
            max(0.0f, black_levels.x + r / wb_r),
            max(0.0f, black_levels.y + g / wb_g),
            max(0.0f, black_levels.z + b / wb_b),
            1.0f
        ), gid);
    }
}

/**
 Noise-gated, halo-free luminance detail sharpening (adaptive multi-scale deconvolution)
 operating strictly on Luminance (Y) so chroma stays 100% clean.
 Restores crisp optical micro-contrast lost during subpixel alignment/splatting without
 amplifying flat-area noise or creating bright ringing halos.
 */
kernel void sharpen_luminance_rgba(texture2d<float, access::read> in_tex [[texture(0)]],
                                   texture2d<float, access::write> out_tex [[texture(1)]],
                                   constant float& fine_amount [[buffer(0)]],
                                   constant float& med_amount [[buffer(1)]],
                                   constant float& noise_gate [[buffer(2)]],
                                   constant int& is_bayer_rgba [[buffer(3)]],
                                   constant int& cfa0 [[buffer(4)]],
                                   constant int& cfa1 [[buffer(5)]],
                                   constant int& cfa2 [[buffer(6)]],
                                   constant int& cfa3 [[buffer(7)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_tex.get_width());
    int h = int(in_tex.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    auto get_luma = [&](float4 p) -> float {
        if (is_bayer_rgba == 1) {
            return 0.25f * (p.x + p.y + p.z + p.w);
        }
        return 0.25f * p.x + 0.50f * p.y + 0.25f * p.z;
    };

    float4 center = in_tex.read(gid);
    float yc = get_luma(center);

    // 3x3 Gaussian fine blur (radius 1) + local min/max for anti-halo clamping
    const float g3[3] = { 0.25f, 0.50f, 0.25f };
    float fine_blur = 0.0f;
    float min_nb = 1e30f;
    float max_nb = -1e30f;

    for (int dy = -1; dy <= 1; dy++) {
        int ny = clamp(int(gid.y) + dy, 0, h - 1);
        for (int dx = -1; dx <= 1; dx++) {
            int nx = clamp(int(gid.x) + dx, 0, w - 1);
            float yv = get_luma(in_tex.read(uint2(nx, ny)));
            fine_blur += g3[dy + 1] * g3[dx + 1] * yv;
            min_nb = min(min_nb, yv);
            max_nb = max(max_nb, yv);
        }
    }

    // 5x5 wider blur (step 2) for medium micro-contrast recovery
    float med_blur = 0.0f;
    for (int dy = -1; dy <= 1; dy++) {
        int ny = clamp(int(gid.y) + dy * 2, 0, h - 1);
        for (int dx = -1; dx <= 1; dx++) {
            int nx = clamp(int(gid.x) + dx * 2, 0, w - 1);
            float yv = get_luma(in_tex.read(uint2(nx, ny)));
            med_blur += g3[dy + 1] * g3[dx + 1] * yv;
        }
    }

    float detail_fine = yc - fine_blur;
    float detail_med  = yc - med_blur;

    // Noise coring gate: smooth transition so flat/noisy areas below noise_gate get 0 sharpening
    float edge_mag = max(abs(detail_fine), abs(detail_med));
    float gate = smoothstep(noise_gate * 0.6f, noise_gate * 2.2f, edge_mag);

    float delta = gate * (fine_amount * detail_fine + med_amount * detail_med);

    // Anti-halo clamping: restrict overshoot to a small fraction of the local 3x3 contrast range
    float local_range = max(0.0f, max_nb - min_nb);
    float overshoot = 0.18f * local_range;
    float y_new = clamp(yc + delta, max(0.0f, min_nb - overshoot), max_nb + overshoot);

    // Apply multiplicative/additive luminance boost preserving exact hue/saturation
    float y_diff = y_new - yc;
    float4 out_p;
    if (is_bayer_rgba == 1) {
        // Also gently boost Nyquist G1-G2 micro-edge along real gated edges
        float vals[4] = { center.x, center.y, center.z, center.w };
        int keys[4] = { cfa0, cfa1, cfa2, cfa3 };
        int g_idx0 = -1, g_idx1 = -1;
        for (int k = 0; k < 4; k++) {
            if (keys[k] == 1) {
                if (g_idx0 < 0) g_idx0 = k; else g_idx1 = k;
            }
        }
        for (int k = 0; k < 4; k++) {
            vals[k] = max(0.0f, vals[k] + y_diff);
        }
        if (g_idx0 >= 0 && g_idx1 >= 0) {
            float gd = vals[g_idx0] - vals[g_idx1];
            float gd_boost = gate * fine_amount * 0.25f * gd;
            vals[g_idx0] = max(0.0f, vals[g_idx0] + gd_boost);
            vals[g_idx1] = max(0.0f, vals[g_idx1] - gd_boost);
        }
        out_p = float4(vals[0], vals[1], vals[2], vals[3]);
    } else {
        // Scale RGB proportionally when bright, additive near black to avoid color shift
        float ratio = (yc > 10.0f) ? clamp(y_new / yc, 0.5f, 1.8f) : 1.0f;
        float blend = smoothstep(5.0f, 80.0f, yc);
        float3 scaled = center.xyz * ratio;
        float3 added  = max(float3(0.0f), center.xyz + float3(y_diff));
        out_p = float4(mix(added, scaled, blend), 1.0f);
    }

    out_tex.write(out_p, gid);
}

/**
 Extracts linear luminance (above black level) from a Bayer RGBA or Linear RGB RGBA texture
 for Richardson-Lucy optical deconvolution.
 */
kernel void rl_extract_luma(texture2d<float, access::read> in_rgba [[texture(0)]],
                            texture2d<float, access::write> out_luma [[texture(1)]],
                            constant float& black_level [[buffer(0)]],
                            constant int& is_bayer_rgba [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    float4 p = in_rgba.read(gid);
    float y;
    if (is_bayer_rgba == 1) {
        y = 0.25f * (max(0.0f, p.x - black_level) + max(0.0f, p.y - black_level) +
                     max(0.0f, p.z - black_level) + max(0.0f, p.w - black_level));
    } else {
        y = 0.25f * max(0.0f, p.x - black_level) + 0.50f * max(0.0f, p.y - black_level) +
            0.25f * max(0.0f, p.z - black_level);
    }
    out_luma.write(max(1e-3f, y), gid);
}

/**
 5x5 Gaussian PSF convolution for Richardson-Lucy deconvolution.
 */
kernel void rl_gaussian_psf(texture2d<float, access::read> in_luma [[texture(0)]],
                            texture2d<float, access::write> out_luma [[texture(1)]],
                            constant float& psf_sigma [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_luma.get_width());
    int h = int(in_luma.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float inv_2s2 = 1.0f / max(0.08f, 2.0f * psf_sigma * psf_sigma);
    float acc = 0.0f;
    float wsum = 0.0f;
    for (int dy = -2; dy <= 2; dy++) {
        int ny = clamp(int(gid.y) + dy, 0, h - 1);
        for (int dx = -2; dx <= 2; dx++) {
            int nx = clamp(int(gid.x) + dx, 0, w - 1);
            float wt = exp(-float(dx * dx + dy * dy) * inv_2s2);
            acc += wt * in_luma.read(uint2(nx, ny)).r;
            wsum += wt;
        }
    }
    out_luma.write(acc / max(wsum, 1e-6f), gid);
}

/**
 Computes the RL ratio texture: ratio = clamp(y_orig / max(conv, 1e-3), 0.5, 2.0).
 */
kernel void rl_compute_ratio(texture2d<float, access::read> y_orig [[texture(0)]],
                             texture2d<float, access::read> y_conv [[texture(1)]],
                             texture2d<float, access::write> out_ratio [[texture(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    float o = y_orig.read(gid).r;
    float c = max(1e-3f, y_conv.read(gid).r);
    out_ratio.write(clamp(o / c, 0.45f, 2.2f), gid);
}

/**
 Noise-gated, regularized Richardson-Lucy update step:
   y_next = y_est * mix(1.0, correction, damping * edge_mask)
 Only sharpens genuine optical structure above the measured post-denoise noise floor
 while keeping flat shadows & skies 100% clean and ringing-free.
 */
kernel void rl_update_estimate(texture2d<float, access::read> y_orig [[texture(0)]],
                               texture2d<float, access::read> y_est [[texture(1)]],
                               texture2d<float, access::read> corr [[texture(2)]],
                               texture2d<float, access::write> y_next [[texture(3)]],
                               constant float& noise_floor [[buffer(0)]],
                               constant float& damping [[buffer(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
    int w = int(y_orig.get_width());
    int h = int(y_orig.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    // Local 3x3 gradient magnitude on y_orig for noise-gated edge confidence
    int x0 = max(0, int(gid.x) - 1);
    int x2 = min(w - 1, int(gid.x) + 1);
    int y0 = max(0, int(gid.y) - 1);
    int y2 = min(h - 1, int(gid.y) + 1);

    float l = y_orig.read(uint2(x0, gid.y)).r;
    float r = y_orig.read(uint2(x2, gid.y)).r;
    float u = y_orig.read(uint2(gid.x, y0)).r;
    float d = y_orig.read(uint2(gid.x, y2)).r;
    float grad = 0.5f * sqrt((r - l) * (r - l) + (d - u) * (d - u));

    // Smooth noise gate: flat areas (< 1.0*sigma) stay untouched; real edges get full RL deconvolution
    float edge_mask = smoothstep(noise_floor * 0.9f, noise_floor * 3.5f, grad);

    float cur = y_est.read(gid).r;
    float c_fac = corr.read(gid).r;
    float eff_fac = mix(1.0f, c_fac, damping * edge_mask);
    y_next.write(max(1e-3f, cur * eff_fac), gid);
}

/**
 Applies the deconvolved luminance gain (y_est / y_orig) back to the 4-channel Bayer RGBA
 or Linear RGB RGBA texture with gentle anti-halo overshoot clamping and exact color preservation.
 */
kernel void rl_apply_luma_gain(texture2d<float, access::read> in_rgba [[texture(0)]],
                               texture2d<float, access::read> y_orig [[texture(1)]],
                               texture2d<float, access::read> y_deconv [[texture(2)]],
                               texture2d<float, access::write> out_rgba [[texture(3)]],
                               constant float& black_level [[buffer(0)]],
                               constant float& amount [[buffer(1)]],
                               constant int& is_bayer_rgba [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
    int w = int(y_orig.get_width());
    int h = int(y_orig.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    // Anti-halo bounds from local 3x3 luminance neighborhood
    float min_nb = 1e30f;
    float max_nb = -1e30f;
    for (int dy = -1; dy <= 1; dy++) {
        int ny = clamp(int(gid.y) + dy, 0, h - 1);
        for (int dx = -1; dx <= 1; dx++) {
            int nx = clamp(int(gid.x) + dx, 0, w - 1);
            float v = y_orig.read(uint2(nx, ny)).r;
            min_nb = min(min_nb, v);
            max_nb = max(max_nb, v);
        }
    }

    float yo = max(1e-3f, y_orig.read(gid).r);
    float yd = y_deconv.read(gid).r;
    float y_blend = mix(yo, yd, amount);

    // Allow tight, crisp overshoot (38% of local contrast) without white ringing halos
    float overshoot = 0.38f * max(0.0f, max_nb - min_nb);
    float y_clamped = clamp(y_blend, max(1e-3f, min_nb - overshoot), max_nb + overshoot);

    float gain = clamp(y_clamped / yo, 0.55f, 1.85f);
    float4 p = in_rgba.read(gid);

    if (is_bayer_rgba == 1) {
        float4 lin = max(float4(0.0f), p - black_level);
        out_rgba.write(black_level + lin * gain, gid);
    } else {
        float3 lin = max(float3(0.0f), p.xyz - black_level);
        out_rgba.write(float4(black_level + lin * gain, 1.0f), gid);
    }
}
