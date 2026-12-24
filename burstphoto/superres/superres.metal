#include <metal_stdlib>
#include "../misc/constants.h"
using namespace metal;

/**
 Refines integer tile alignment vectors (on the 2x-downscaled luminance pyramid layer)
 to subpixel accuracy (~0.05 px) using separable 2D parabolic interpolation of L2 tile costs.
 Outputs continuous full-resolution displacement vectors (dx, dy) in float2.
 */
kernel void refine_subpixel_alignment(texture2d<half, access::read> ref_layer [[texture(0)]],
                                      texture2d<half, access::read> comp_layer [[texture(1)]],
                                      texture2d<int, access::read> int_alignment [[texture(2)]],
                                      texture2d<float, access::write> subpixel_flow [[texture(3)]],
                                      constant int& tile_size [[buffer(0)]],
                                      constant int& downscale_factor [[buffer(1)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    int n_tx = int(int_alignment.get_width());
    int n_ty = int(int_alignment.get_height());
    if (int(gid.x) >= n_tx || int(gid.y) >= n_ty) return;

    int w = int(ref_layer.get_width());
    int h = int(ref_layer.get_height());

    int2 base_align = int_alignment.read(gid).xy;
    int x0 = int(gid.x) * (tile_size / 2);
    int y0 = int(gid.y) * (tile_size / 2);

    // Evaluate 5-point stencil: center (0,0), left (-1,0), right (+1,0), up (0,-1), down (0,+1)
    const int ox[5] = { 0, -1, 1,  0, 0 };
    const int oy[5] = { 0,  0, 0, -1, 1 };
    float costs[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (int k = 0; k < 5; k++) {
        int dx = base_align.x + ox[k];
        int dy = base_align.y + oy[k];
        float acc = 0.0f;
        int cnt = 0;
        for (int ty = 0; ty < tile_size; ty++) {
            int ry = y0 + ty;
            int cy = ry + dy;
            if (ry < 0 || ry >= h || cy < 0 || cy >= h) continue;
            for (int tx = 0; tx < tile_size; tx++) {
                int rx = x0 + tx;
                int cx = rx + dx;
                if (rx < 0 || rx >= w || cx < 0 || cx >= w) continue;
                float d = float(ref_layer.read(uint2(rx, ry)).r) - float(comp_layer.read(uint2(cx, cy)).r);
                acc += d * d;
                cnt += 1;
            }
        }
        costs[k] = (cnt > 0) ? (acc / float(cnt)) : 1e30f;
    }

    // Separable parabolic subpixel vertex fitting
    float denom_x = costs[1] - 2.0f * costs[0] + costs[2];
    float denom_y = costs[3] - 2.0f * costs[0] + costs[4];
    float fx = (denom_x > 1e-6f) ? clamp(0.5f * (costs[1] - costs[2]) / denom_x, -0.5f, 0.5f) : 0.0f;
    float fy = (denom_y > 1e-6f) ? clamp(0.5f * (costs[3] - costs[4]) / denom_y, -0.5f, 0.5f) : 0.0f;

    float full_dx = float(downscale_factor) * (float(base_align.x) + fx);
    float full_dy = float(downscale_factor) * (float(base_align.y) + fy);
    subpixel_flow.write(float4(full_dx, full_dy, 0.0f, 0.0f), gid);
}

/**
 Computes the Wronski et al. (2019) anisotropic Gaussian inverse covariance matrix
 Omega^{-1} = [k_xx, k_xy; k_xy, k_yy] from the local structure tensor of the reference luminance.
 Stretches kernels along edges (high denoising + Bayer hole filling) and tightens across edges (sharpness).
 */
kernel void compute_structure_tensor_sr(texture2d<float, access::read> ref_luma [[texture(0)]],
                                        texture2d<half, access::write> kernel_cov [[texture(1)]],
                                        constant float& base_sigma [[buffer(0)]],
                                        constant float& noise_floor [[buffer(1)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    int w = int(ref_luma.get_width());
    int h = int(ref_luma.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    // Accumulate 3x3 structure tensor of Sobel gradients
    float jxx = 0.0f, jxy = 0.0f, jyy = 0.0f;
    for (int wy = -1; wy <= 1; wy++) {
        int cy = clamp(int(gid.y) + wy, 1, h - 2);
        for (int wx = -1; wx <= 1; wx++) {
            int cx = clamp(int(gid.x) + wx, 1, w - 2);
            float tl = ref_luma.read(uint2(cx - 1, cy - 1)).r;
            float tc = ref_luma.read(uint2(cx,     cy - 1)).r;
            float tr = ref_luma.read(uint2(cx + 1, cy - 1)).r;
            float ml = ref_luma.read(uint2(cx - 1, cy    )).r;
            float mr = ref_luma.read(uint2(cx + 1, cy    )).r;
            float bl = ref_luma.read(uint2(cx - 1, cy + 1)).r;
            float bc = ref_luma.read(uint2(cx,     cy + 1)).r;
            float br = ref_luma.read(uint2(cx + 1, cy + 1)).r;

            float gx = 0.125f * ((-tl + tr) + 2.0f * (-ml + mr) + (-bl + br));
            float gy = 0.125f * ((-tl - 2.0f * tc - tr) + (bl + 2.0f * bc + br));
            jxx += gx * gx;
            jxy += gx * gy;
            jyy += gy * gy;
        }
    }
    jxx /= 9.0f; jxy /= 9.0f; jyy /= 9.0f;

    // Eigenvalues and dominant gradient direction
    float trace = jxx + jyy;
    float diff = jxx - jyy;
    float disc = sqrt(max(0.0f, diff * diff + 4.0f * jxy * jxy));
    float lam1 = 0.5f * (trace + disc);
    float lam2 = max(0.0f, 0.5f * (trace - disc));

    // Suppress anisotropy on noisy flat patches where gradient energy is near noise floor
    float edge_conf = smoothstep(noise_floor * noise_floor * 0.5f, noise_floor * noise_floor * 4.0f, lam1);
    float aniso = ((lam1 + lam2) > 1e-6f) ? ((lam1 - lam2) / (lam1 + lam2)) : 0.0f;
    float strength = clamp(aniso * edge_conf, 0.0f, 1.0f);

    // Dominant gradient normal (nx, ny) and edge tangent (tx, ty)
    float nx = 1.0f, ny = 0.0f;
    if (disc > 1e-6f) {
        float vx = jxy;
        float vy = lam1 - jxx;
        float len = sqrt(vx * vx + vy * vy);
        if (len > 1e-6f) {
            nx = vx / len;
            ny = vy / len;
        }
    }
    float tx = -ny;
    float ty = nx;

    // Sigma perpendicular (across edge -> crisp) vs parallel (along edge -> smooth & fills CFA)
    float sig_perp = base_sigma * mix(1.0f, 0.58f, strength);
    float sig_para = base_sigma * mix(1.0f, 1.65f, strength);
    float inv_perp2 = 1.0f / (sig_perp * sig_perp);
    float inv_para2 = 1.0f / (sig_para * sig_para);

    float k_xx = inv_perp2 * nx * nx + inv_para2 * tx * tx;
    float k_xy = inv_perp2 * nx * ny + inv_para2 * tx * ty;
    float k_yy = inv_perp2 * ny * ny + inv_para2 * ty * ty;

    kernel_cov.write(half4(half(k_xx), half(k_xy), half(k_yy), half(0.0f)), gid);
}

/**
 Motion-robust gather splatting of one raw Bayer frame (either reference or comparison)
 onto the super-resolved Linear RGB accumulator grid.
 Folds both subpixel flow AND rigid wrist-roll rotation directly into the continuous sample
 coordinates so raw sensor pixels are NEVER double-interpolated.
 */
kernel void splat_superres_frame(texture2d<uint, access::read> raw_frame [[texture(0)]],
                                 texture2d<float, access::read> subpixel_flow [[texture(1)]],
                                 texture2d<half, access::read> kernel_cov [[texture(2)]],
                                 texture2d<float, access::read> ref_luma [[texture(3)]],
                                 texture2d<float, access::read> comp_luma [[texture(4)]],
                                 texture2d<float, access::read_write> sum_rgb [[texture(5)]],
                                 texture2d<float, access::read_write> weight_rgb [[texture(6)]],
                                 constant float& scale_factor [[buffer(0)]],
                                 constant int& is_reference [[buffer(1)]],
                                 constant int& pad_x [[buffer(2)]],
                                 constant int& pad_y [[buffer(3)]],
                                 constant float& pad_cx [[buffer(4)]],
                                 constant float& pad_cy [[buffer(5)]],
                                 constant float& cos_theta [[buffer(6)]],
                                 constant float& sin_theta [[buffer(7)]],
                                 constant int& tile_size_full [[buffer(8)]],
                                 constant float& exposure_scale [[buffer(9)]],
                                 constant float& motion_sigma [[buffer(10)]],
                                 constant float4& black_levels [[buffer(11)]],
                                 constant int4& cfa_2x2 [[buffer(12)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    int out_w = int(sum_rgb.get_width());
    int out_h = int(sum_rgb.get_height());
    if (int(gid.x) >= out_w || int(gid.y) >= out_h) return;

    int raw_w = int(raw_frame.get_width());
    int raw_h = int(raw_frame.get_height());

    // Continuous reference sensor coordinate
    float rx = (float(gid.x) + 0.5f) / scale_factor - 0.5f;
    float ry = (float(gid.y) + 0.5f) / scale_factor - 0.5f;

    // Sample anisotropic kernel inverse covariance from reference structure tensor (half-res)
    int lw = int(kernel_cov.get_width());
    int lh = int(kernel_cov.get_height());
    int lx = clamp(int(round(rx * 0.5f)), 0, lw - 1);
    int ly = clamp(int(round(ry * 0.5f)), 0, lh - 1);
    half4 kcov = kernel_cov.read(uint2(lx, ly));
    float k_xx = float(kcov.x);
    float k_xy = float(kcov.y);
    float k_yy = float(kcov.z);

    float sx = rx;
    float sy = ry;
    float w_motion = 1.0f;

    if (is_reference == 0) {
        // Bilinearly interpolate continuous subpixel flow from tile grid (step = tile_size_full / 2)
        float px = rx + float(pad_x);
        float py = ry + float(pad_y);
        float tile_step = 0.5f * float(tile_size_full);
        float tx_f = px / tile_step - 0.5f;
        float ty_f = py / tile_step - 0.5f;

        int n_tx = int(subpixel_flow.get_width());
        int n_ty = int(subpixel_flow.get_height());
        int ix0 = clamp(int(floor(tx_f)), 0, n_tx - 1);
        int iy0 = clamp(int(floor(ty_f)), 0, n_ty - 1);
        int ix1 = min(ix0 + 1, n_tx - 1);
        int iy1 = min(iy0 + 1, n_ty - 1);
        float fx = clamp(tx_f - float(ix0), 0.0f, 1.0f);
        float fy = clamp(ty_f - float(iy0), 0.0f, 1.0f);

        float2 f00 = subpixel_flow.read(uint2(ix0, iy0)).xy;
        float2 f10 = subpixel_flow.read(uint2(ix1, iy0)).xy;
        float2 f01 = subpixel_flow.read(uint2(ix0, iy1)).xy;
        float2 f11 = subpixel_flow.read(uint2(ix1, iy1)).xy;
        float2 flow = mix(mix(f00, f10, fx), mix(f01, f11, fx), fy);

        // Apply translation then rigid wrist-roll rotation into original raw sensor coordinates
        float ux = px + flow.x - pad_cx;
        float uy = py + flow.y - pad_cy;
        sx = (cos_theta * ux - sin_theta * uy + pad_cx) - float(pad_x);
        sy = (sin_theta * ux + cos_theta * uy + pad_cy) - float(pad_y);

        // Motion robustness check via smoothed half-res luminance difference
        int clw = int(comp_luma.get_width());
        int clh = int(comp_luma.get_height());
        int clx = clamp(int(round(sx * 0.5f)), 0, clw - 1);
        int cly = clamp(int(round(sy * 0.5f)), 0, clh - 1);
        float l_ref = ref_luma.read(uint2(lx, ly)).r;
        float l_cmp = comp_luma.read(uint2(clx, cly)).r * exposure_scale;
        float ldiff = abs(l_ref - l_cmp);
        float excess = max(0.0f, ldiff - 1.35f * motion_sigma);
        w_motion = exp(-(excess * excess) / max(1e-4f, 2.0f * (2.2f * motion_sigma) * (2.2f * motion_sigma)));

        if (w_motion < 0.02f) {
            return;
        }
    }

    int cx = int(round(sx));
    int cy = int(round(sy));

    // Gather from 5x5 raw Bayer neighborhood around (sx, sy)
    float3 acc_rgb = float3(0.0f);
    float3 acc_w = float3(0.0f);

    int cfa_arr[4] = { cfa_2x2.x, cfa_2x2.y, cfa_2x2.z, cfa_2x2.w };
    float bl_arr[4] = { black_levels.x, black_levels.y, black_levels.z, black_levels.w };

    for (int dy = -2; dy <= 2; dy++) {
        int iy = cy + dy;
        if (iy < 0 || iy >= raw_h) continue;
        float off_y = float(iy) - sy;
        int py = iy & 1;
        for (int dx = -2; dx <= 2; dx++) {
            int ix = cx + dx;
            if (ix < 0 || ix >= raw_w) continue;
            float off_x = float(ix) - sx;

            float quad = k_xx * off_x * off_x + 2.0f * k_xy * off_x * off_y + k_yy * off_y * off_y;
            if (quad > 9.0f) continue;

            float w_geom = exp(-0.5f * quad);
            float w = w_motion * w_geom;

            int sub = py * 2 + (ix & 1);
            float val = (float(raw_frame.read(uint2(ix, iy)).r) - bl_arr[sub]) * exposure_scale;
            int color = cfa_arr[sub];
            if (color == 0) {
                acc_rgb.x += w * val;
                acc_w.x += w;
            } else if (color == 1) {
                acc_rgb.y += w * val;
                acc_w.y += w;
            } else {
                acc_rgb.z += w * val;
                acc_w.z += w;
            }
        }
    }

    float4 prev_sum = sum_rgb.read(gid);
    float4 prev_w = weight_rgb.read(gid);
    sum_rgb.write(float4(prev_sum.xyz + acc_rgb, 1.0f), gid);
    weight_rgb.write(float4(prev_w.xyz + acc_w, 1.0f), gid);
}

/**
 Normalizes accumulated Linear RGB sum by accumulated per-channel weights.
 */
kernel void finalize_superres_rgb(texture2d<float, access::read> sum_rgb [[texture(0)]],
                                  texture2d<float, access::read> weight_rgb [[texture(1)]],
                                  texture2d<float, access::write> out_rgb [[texture(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    float3 s = sum_rgb.read(gid).xyz;
    float3 w = weight_rgb.read(gid).xyz;
    float3 rgb = float3(
        (w.x > 1e-6f) ? max(0.0f, s.x / w.x) : 0.0f,
        (w.y > 1e-6f) ? max(0.0f, s.y / w.y) : 0.0f,
        (w.z > 1e-6f) ? max(0.0f, s.z / w.z) : 0.0f
    );
    out_rgb.write(float4(rgb, 1.0f), gid);
}

/**
 Packs a float32 Linear RGB RGBA texture into an interleaved 3-channel uint16 buffer [R, G, B, ...]
 for direct writing via Adobe DNG SDK as a 16-bit Linear RGB DNG.
 */
kernel void pack_rgba_float_to_rgb16(texture2d<float, access::read> in_rgb [[texture(0)]],
                                     device ushort* out_buf [[buffer(0)]],
                                     constant float& scale_mult [[buffer(1)]],
                                     constant float& max_val [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    uint w = in_rgb.get_width();
    uint h = in_rgb.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float3 rgb = in_rgb.read(gid).xyz * scale_mult;
    uint idx = (gid.y * w + gid.x) * 3u;
    out_buf[idx + 0u] = ushort(clamp(rint(rgb.x), 0.0f, max_val));
    out_buf[idx + 1u] = ushort(clamp(rint(rgb.y), 0.0f, max_val));
    out_buf[idx + 2u] = ushort(clamp(rint(rgb.z), 0.0f, max_val));
}

/**
 5x5 Gaussian optical PSF blur of a Linear RGB RGBA texture for Iterative Back-Projection (IBP).
 */
kernel void ibp_blur_rgb_psf(texture2d<float, access::read> in_rgb [[texture(0)]],
                             texture2d<float, access::write> out_rgb [[texture(1)]],
                             constant float& psf_sigma [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_rgb.get_width());
    int h = int(in_rgb.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float inv_2s2 = 1.0f / max(0.08f, 2.0f * psf_sigma * psf_sigma);
    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    for (int dy = -2; dy <= 2; dy++) {
        int ny = clamp(int(gid.y) + dy, 0, h - 1);
        for (int dx = -2; dx <= 2; dx++) {
            int nx = clamp(int(gid.x) + dx, 0, w - 1);
            float wt = exp(-float(dx * dx + dy * dy) * inv_2s2);
            acc += wt * in_rgb.read(uint2(nx, ny)).xyz;
            wsum += wt;
        }
    }
    out_rgb.write(float4(acc / max(wsum, 1e-6f), 1.0f), gid);
}

/**
 Iterative Back-Projection (IBP) residual accumulation kernel:
 For each output SR pixel, compares every aligned raw Bayer sensor sample against the simulated
 PSF-blurred SR estimate at that sample's continuous coordinate, and back-projects the motion-gated
 residual into `res_sum_rgb` and `res_weight_rgb`.
 */
kernel void ibp_accumulate_residual(texture2d<uint, access::read> raw_frame [[texture(0)]],
                                    texture2d<float, access::read> subpixel_flow [[texture(1)]],
                                    texture2d<half, access::read> kernel_cov [[texture(2)]],
                                    texture2d<float, access::read> ref_luma [[texture(3)]],
                                    texture2d<float, access::read> comp_luma [[texture(4)]],
                                    texture2d<float, access::read> sr_sim [[texture(5)]],
                                    texture2d<float, access::read_write> res_sum [[texture(6)]],
                                    texture2d<float, access::read_write> res_weight [[texture(7)]],
                                    constant float& scale_factor [[buffer(0)]],
                                    constant int& is_reference [[buffer(1)]],
                                    constant int& pad_x [[buffer(2)]],
                                    constant int& pad_y [[buffer(3)]],
                                    constant float& pad_cx [[buffer(4)]],
                                    constant float& pad_cy [[buffer(5)]],
                                    constant float& cos_theta [[buffer(6)]],
                                    constant float& sin_theta [[buffer(7)]],
                                    constant int& tile_size_full [[buffer(8)]],
                                    constant float& exposure_scale [[buffer(9)]],
                                    constant float& motion_sigma [[buffer(10)]],
                                    constant float4& black_levels [[buffer(11)]],
                                    constant int4& cfa_2x2 [[buffer(12)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    int out_w = int(res_sum.get_width());
    int out_h = int(res_sum.get_height());
    if (int(gid.x) >= out_w || int(gid.y) >= out_h) return;

    int raw_w = int(raw_frame.get_width());
    int raw_h = int(raw_frame.get_height());

    float rx = (float(gid.x) + 0.5f) / scale_factor - 0.5f;
    float ry = (float(gid.y) + 0.5f) / scale_factor - 0.5f;

    int lw = int(kernel_cov.get_width());
    int lh = int(kernel_cov.get_height());
    int lx = clamp(int(round(rx * 0.5f)), 0, lw - 1);
    int ly = clamp(int(round(ry * 0.5f)), 0, lh - 1);
    half4 kcov = kernel_cov.read(uint2(lx, ly));
    float k_xx = float(kcov.x);
    float k_xy = float(kcov.y);
    float k_yy = float(kcov.z);

    float sx = rx;
    float sy = ry;
    float w_motion = 1.0f;

    if (is_reference == 0) {
        float px = rx + float(pad_x);
        float py = ry + float(pad_y);
        float tile_step = 0.5f * float(tile_size_full);
        float tx_f = px / tile_step - 0.5f;
        float ty_f = py / tile_step - 0.5f;

        int n_tx = int(subpixel_flow.get_width());
        int n_ty = int(subpixel_flow.get_height());
        int ix0 = clamp(int(floor(tx_f)), 0, n_tx - 1);
        int iy0 = clamp(int(floor(ty_f)), 0, n_ty - 1);
        int ix1 = min(ix0 + 1, n_tx - 1);
        int iy1 = min(iy0 + 1, n_ty - 1);
        float fx = clamp(tx_f - float(ix0), 0.0f, 1.0f);
        float fy = clamp(ty_f - float(iy0), 0.0f, 1.0f);

        float2 flow = mix(
            mix(subpixel_flow.read(uint2(ix0, iy0)).xy, subpixel_flow.read(uint2(ix1, iy0)).xy, fx),
            mix(subpixel_flow.read(uint2(ix0, iy1)).xy, subpixel_flow.read(uint2(ix1, iy1)).xy, fx),
            fy
        );

        float ux = px + flow.x - pad_cx;
        float uy = py + flow.y - pad_cy;
        sx = (cos_theta * ux - sin_theta * uy + pad_cx) - float(pad_x);
        sy = (sin_theta * ux + cos_theta * uy + pad_cy) - float(pad_y);

        int clx = clamp(int(round(sx * 0.5f)), 0, int(comp_luma.get_width()) - 1);
        int cly = clamp(int(round(sy * 0.5f)), 0, int(comp_luma.get_height()) - 1);
        float ldiff = abs(ref_luma.read(uint2(lx, ly)).r - comp_luma.read(uint2(clx, cly)).r * exposure_scale);
        float excess = max(0.0f, ldiff - 1.35f * motion_sigma);
        w_motion = exp(-(excess * excess) / max(1e-4f, 2.0f * (2.2f * motion_sigma) * (2.2f * motion_sigma)));
        if (w_motion < 0.05f) return;
    }

    int cx = int(round(sx));
    int cy = int(round(sy));
    int cfa_arr[4] = { cfa_2x2.x, cfa_2x2.y, cfa_2x2.z, cfa_2x2.w };
    float bl_arr[4] = { black_levels.x, black_levels.y, black_levels.z, black_levels.w };

    float3 acc_err = float3(0.0f);
    float3 acc_w = float3(0.0f);

    for (int dy = -2; dy <= 2; dy++) {
        int iy = cy + dy;
        if (iy < 0 || iy >= raw_h) continue;
        float off_y = float(iy) - sy;
        int py = iy & 1;
        for (int dx = -2; dx <= 2; dx++) {
            int ix = cx + dx;
            if (ix < 0 || ix >= raw_w) continue;
            float off_x = float(ix) - sx;

            float quad = k_xx * off_x * off_x + 2.0f * k_xy * off_x * off_y + k_yy * off_y * off_y;
            if (quad > 7.5f) continue;

            float w = w_motion * exp(-0.5f * quad);
            int sub = py * 2 + (ix & 1);
            float obs = (float(raw_frame.read(uint2(ix, iy)).r) - bl_arr[sub]) * exposure_scale;

            // Sample simulated SR estimate at this sensor pixel's corresponding SR coordinate
            float sim_ox = clamp((float(gid.x) + off_x * scale_factor), 0.0f, float(out_w - 1));
            float sim_oy = clamp((float(gid.y) + off_y * scale_factor), 0.0f, float(out_h - 1));
            int s0x = int(floor(sim_ox)), s0y = int(floor(sim_oy));
            int s1x = min(s0x + 1, out_w - 1), s1y = min(s0y + 1, out_h - 1);
            float sfx = sim_ox - float(s0x), sfy = sim_oy - float(s0y);
            float3 sim_rgb = mix(
                mix(sr_sim.read(uint2(s0x, s0y)).xyz, sr_sim.read(uint2(s1x, s0y)).xyz, sfx),
                mix(sr_sim.read(uint2(s0x, s1y)).xyz, sr_sim.read(uint2(s1x, s1y)).xyz, sfx),
                sfy
            );

            int color = cfa_arr[sub];
            float err = obs - sim_rgb[color];
            if (color == 0)      { acc_err.x += w * err; acc_w.x += w; }
            else if (color == 1) { acc_err.y += w * err; acc_w.y += w; }
            else                 { acc_err.z += w * err; acc_w.z += w; }
        }
    }

    float4 ps = res_sum.read(gid);
    float4 pw = res_weight.read(gid);
    res_sum.write(float4(ps.xyz + acc_err, 1.0f), gid);
    res_weight.write(float4(pw.xyz + acc_w, 1.0f), gid);
}

/**
 Applies one noise-gated IBP update step to the Super-Res Linear RGB image.
 */
kernel void ibp_apply_update(texture2d<float, access::read_write> sr_rgb [[texture(0)]],
                             texture2d<float, access::read> res_sum [[texture(1)]],
                             texture2d<float, access::read> res_weight [[texture(2)]],
                             constant float& step_alpha [[buffer(0)]],
                             constant float& noise_gate [[buffer(1)]],
                             uint2 gid [[thread_position_in_grid]]) {
    int w = int(sr_rgb.get_width());
    int h = int(sr_rgb.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float3 cur = sr_rgb.read(gid).xyz;
    float3 rs = res_sum.read(gid).xyz;
    float3 rw = res_weight.read(gid).xyz;
    float3 delta = float3(
        (rw.x > 1e-5f) ? (rs.x / rw.x) : 0.0f,
        (rw.y > 1e-5f) ? (rs.y / rw.y) : 0.0f,
        (rw.z > 1e-5f) ? (rs.z / rw.z) : 0.0f
    );

    // Soft noise-coring on residual so IBP sharpens real optical detail without pulling back noise
    float mag = length(delta) * 0.57735f;
    float gate = smoothstep(noise_gate * 0.6f, noise_gate * 2.2f, mag);
    float3 next = max(float3(0.0f), cur + step_alpha * gate * delta);
    sr_rgb.write(float4(next, 1.0f), gid);
}
