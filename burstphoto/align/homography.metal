#include <metal_stdlib>
#include "../misc/constants.h"
using namespace metal;

/**
 Evaluates an 8-DOF Inverse Compositional Lucas-Kanade (ICLK) homography iteration
 on a single luminance pyramid layer.
 Each thread block accumulates the 8x8 Gauss-Newton Hessian (upper triangle = 36 floats)
 and 8-element RHS gradient vector + total L1 error for its tile, written into `out_blocks`
 (45 floats per tile) for fast exact Cholesky/Gauss-Jordan solve on CPU!
 Coordinates are normalized to [-1, 1] around the image center for perfect numerical conditioning.
 */
kernel void homography_iclk_accumulate(texture2d<half, access::read> ref_luma [[texture(0)]],
                                       texture2d<half, access::read> comp_luma [[texture(1)]],
                                       device float* out_blocks [[buffer(0)]],
                                       constant float* H [[buffer(1)]],       // 9 floats (row-major 3x3)
                                       constant float& huber_delta [[buffer(2)]],
                                       constant int& block_size [[buffer(3)]],
                                       uint2 gid [[thread_position_in_grid]]) {
    int w = int(ref_luma.get_width());
    int h = int(ref_luma.get_height());
    int bx = int(gid.x);
    int by = int(gid.y);
    int n_bx = (w + block_size - 1) / block_size;
    int block_idx = by * n_bx + bx;
    int base_off = block_idx * 46;

    float H_acc[36];
    float b_acc[8];
    for (int i = 0; i < 36; i++) H_acc[i] = 0.0f;
    for (int i = 0; i < 8; i++) b_acc[i] = 0.0f;
    float l1_sum = 0.0f;
    float valid_cnt = 0.0f;

    float cx = 0.5f * float(w - 1);
    float cy = 0.5f * float(h - 1);
    float inv_scale = 2.0f / float(max(w, h));
    float scale = 1.0f / inv_scale;

    int margin_x = max(2, int(0.06f * float(w)));
    int margin_y = max(2, int(0.06f * float(h)));

    int y_start = max(margin_y, by * block_size);
    int y_end   = min(h - margin_y, (by + 1) * block_size);
    int x_start = max(margin_x, bx * block_size);
    int x_end   = min(w - margin_x, (bx + 1) * block_size);

    for (int y = y_start; y < y_end; y += 2) {
        float ny = (float(y) - cy) * inv_scale;
        for (int x = x_start; x < x_end; x += 2) {
            float nx = (float(x) - cx) * inv_scale;

            // Project normalized (nx, ny, 1) through H
            float denom = H[6] * nx + H[7] * ny + H[8];
            if (abs(denom) < 1e-4f) continue;
            float inv_d = 1.0f / denom;
            float wx = (H[0] * nx + H[1] * ny + H[2]) * inv_d;
            float wy = (H[3] * nx + H[4] * ny + H[5]) * inv_d;

            float sx = wx * scale + cx;
            float sy = wy * scale + cy;
            int ix = int(floor(sx));
            int iy = int(floor(sy));
            if (ix < 1 || iy < 1 || ix + 2 >= w || iy + 2 >= h) continue;

            float fx = sx - float(ix);
            float fy = sy - float(iy);

            float c00 = float(comp_luma.read(uint2(ix,     iy    )).r);
            float c10 = float(comp_luma.read(uint2(ix + 1, iy    )).r);
            float c01 = float(comp_luma.read(uint2(ix,     iy + 1)).r);
            float c11 = float(comp_luma.read(uint2(ix + 1, iy + 1)).r);
            float comp_val = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);

            float ref_val = float(ref_luma.read(uint2(x, y)).r);
            float err = comp_val - ref_val;
            l1_sum += abs(err);
            valid_cnt += 1.0f;

            // Reference image spatial gradient in normalized coordinates
            float gx = 0.5f * (float(ref_luma.read(uint2(x + 1, y)).r) - float(ref_luma.read(uint2(x - 1, y)).r)) * scale;
            float gy = 0.5f * (float(ref_luma.read(uint2(x, y + 1)).r) - float(ref_luma.read(uint2(x, y - 1)).r)) * scale;

            // Huber IRLS weight (robust against moving objects & high-ISO outliers!)
            float aerr = abs(err);
            float wt = (aerr > huber_delta) ? (huber_delta / aerr) : 1.0f;

            // Steepest descent Jacobian J = dI/dp at p = 0 for H_new = H * (I + dH)
            float J[8];
            J[0] = gx * nx;
            J[1] = gx * ny;
            J[2] = gx;
            J[3] = gy * nx;
            J[4] = gy * ny;
            J[5] = gy;
            J[6] = -(gx * nx + gy * ny) * nx;
            J[7] = -(gx * nx + gy * ny) * ny;

            int k = 0;
            for (int r = 0; r < 8; r++) {
                float wjr = wt * J[r];
                b_acc[r] += wjr * err;
                for (int c = r; c < 8; c++) {
                    H_acc[k++] += wjr * J[c];
                }
            }
        }
    }

    for (int i = 0; i < 36; i++) out_blocks[base_off + i] = H_acc[i];
    for (int i = 0; i < 8; i++)  out_blocks[base_off + 36 + i] = b_acc[i];
    out_blocks[base_off + 44] = l1_sum;
    out_blocks[base_off + 45] = valid_cnt;
}

/**
 Bayer-safe 8-DOF projective homography warp with clamped Catmull-Rom bicubic interpolation
 strictly within each same-color subplane (preserving exact CFA mosaic pattern).
 */
kernel void warp_bayer_homography(texture2d<float, access::read> in_texture [[texture(0)]],
                                  texture2d<float, access::write> out_texture [[texture(1)]],
                                  constant float* H [[buffer(0)]], // 9 floats in normalized [-1, 1] coords
                                  uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_texture.get_width());
    int h = int(in_texture.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    int px = int(gid.x & 1u);
    int py = int(gid.y & 1u);

    float cx = 0.5f * float(w - 1);
    float cy = 0.5f * float(h - 1);
    float inv_scale = 2.0f / float(max(w, h));
    float scale = 1.0f / inv_scale;

    float nx = (float(gid.x) - cx) * inv_scale;
    float ny = (float(gid.y) - cy) * inv_scale;

    float denom = H[6] * nx + H[7] * ny + H[8];
    float inv_d = 1.0f / ((abs(denom) > 1e-4f) ? denom : 1.0f);
    float sx = ((H[0] * nx + H[1] * ny + H[2]) * inv_d) * scale + cx;
    float sy = ((H[3] * nx + H[4] * ny + H[5]) * inv_d) * scale + cy;

    float u = (sx - float(px)) * 0.5f;
    float v = (sy - float(py)) * 0.5f;
    int iu = int(floor(u));
    int iv = int(floor(v));
    float fu = u - float(iu);
    float fv = v - float(iv);

    int max_u = (w - 1 - px) / 2;
    int max_v = (h - 1 - py) / 2;

    if (iu < 1 || iv < 1 || iu + 2 > max_u || iv + 2 > max_v) {
        int cu = clamp(int(round(u)), 0, max_u);
        int cv = clamp(int(round(v)), 0, max_v);
        out_texture.write(in_texture.read(uint2(cu * 2 + px, cv * 2 + py)).r, gid);
        return;
    }

    float wx[4] = {
        catmull_rom_weight(1.0f + fu),
        catmull_rom_weight(fu),
        catmull_rom_weight(1.0f - fu),
        catmull_rom_weight(2.0f - fu)
    };
    float wy[4] = {
        catmull_rom_weight(1.0f + fv),
        catmull_rom_weight(fv),
        catmull_rom_weight(1.0f - fv),
        catmull_rom_weight(2.0f - fv)
    };

    float acc = 0.0f;
    float min_v = 1e30f;
    float max_v_val = -1e30f;

    for (int j = -1; j <= 2; j++) {
        int sy_idx = (iv + j) * 2 + py;
        float row_acc = 0.0f;
        for (int i = -1; i <= 2; i++) {
            int sx_idx = (iu + i) * 2 + px;
            float val = in_texture.read(uint2(sx_idx, sy_idx)).r;
            row_acc += wx[i + 1] * val;
            if (i >= 0 && i <= 1 && j >= 0 && j <= 1) {
                min_v = min(min_v, val);
                max_v_val = max(max_v_val, val);
            }
        }
        acc += wy[j + 1] * row_acc;
    }

    out_texture.write(clamp(acc, min_v, max_v_val), gid);
}
