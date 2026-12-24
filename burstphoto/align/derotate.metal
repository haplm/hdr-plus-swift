#include <metal_stdlib>
#include "../misc/constants.h"
using namespace metal;

/**
 Evaluates a grid of candidate (dx, dy, angle) rigid transforms between ref_luma and comp_luma.
 Grid layout:
   gid.x -> shift_x index in [0 .. 2*search_xy]
   gid.y -> shift_y index in [0 .. 2*search_xy]
   gid.z -> angle index in [0 .. n_angles - 1]
 Outputs average L1 difference into `losses` buffer of size (2*search_xy+1)*(2*search_xy+1)*n_angles.
 */
kernel void evaluate_rigid_transforms(texture2d<half, access::read> ref_luma [[texture(0)]],
                                      texture2d<half, access::read> comp_luma [[texture(1)]],
                                      device float* losses [[buffer(0)]],
                                      constant int& search_xy [[buffer(1)]],
                                      constant int& shift_stride [[buffer(2)]],
                                      constant int& base_dx [[buffer(3)]],
                                      constant int& base_dy [[buffer(4)]],
                                      constant float& angle_start_rad [[buffer(5)]],
                                      constant float& angle_step_rad [[buffer(6)]],
                                      constant int& n_angles [[buffer(7)]],
                                      uint3 gid [[thread_position_in_grid]]) {
    int n_xy = 2 * search_xy + 1;
    if (int(gid.x) >= n_xy || int(gid.y) >= n_xy || int(gid.z) >= n_angles) {
        return;
    }

    int dx = base_dx + (int(gid.x) - search_xy) * shift_stride;
    int dy = base_dy + (int(gid.y) - search_xy) * shift_stride;
    float theta = angle_start_rad + float(gid.z) * angle_step_rad;
    float ct = cos(theta);
    float st = sin(theta);

    int w = int(ref_luma.get_width());
    int h = int(ref_luma.get_height());
    float cx = 0.5f * float(w - 1);
    float cy = 0.5f * float(h - 1);

    // Sample a dense 48x32 lattice inside the inner 76% of the frame (avoids out-of-bounds bias)
    int margin_x = max(4, int(0.12f * float(w)));
    int margin_y = max(4, int(0.12f * float(h)));
    int step_x = max(1, (w - 2 * margin_x) / 48);
    int step_y = max(1, (h - 2 * margin_y) / 32);

    float loss = 0.0f;
    int count = 0;

    for (int y = margin_y; y < h - margin_y; y += step_y) {
        float ry = float(y) - cy;
        for (int x = margin_x; x < w - margin_x; x += step_x) {
            float rx = float(x) - cx;
            float sx = ct * rx - st * ry + cx + float(dx);
            float sy = st * rx + ct * ry + cy + float(dy);

            int ix = int(floor(sx));
            int iy = int(floor(sy));
            if (ix < 0 || iy < 0 || ix + 1 >= w || iy + 1 >= h) {
                continue;
            }
            float fx = sx - float(ix);
            float fy = sy - float(iy);

            float c00 = float(comp_luma.read(uint2(ix,     iy    )).r);
            float c10 = float(comp_luma.read(uint2(ix + 1, iy    )).r);
            float c01 = float(comp_luma.read(uint2(ix,     iy + 1)).r);
            float c11 = float(comp_luma.read(uint2(ix + 1, iy + 1)).r);
            float comp_val = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);

            float ref_val = float(ref_luma.read(uint2(x, y)).r);
            loss += abs(ref_val - comp_val);
            count += 1;
        }
    }

    int out_idx = (int(gid.z) * n_xy + int(gid.y)) * n_xy + int(gid.x);
    losses[out_idx] = (count > 64) ? (loss / float(count)) : 1e30f;
}

static inline float catmull_rom_weight(float t) {
    float at = abs(t);
    if (at <= 1.0f) {
        return (1.5f * at - 2.5f) * at * at + 1.0f;
    } else if (at < 2.0f) {
        return ((-0.5f * at + 2.5f) * at - 4.0f) * at + 2.0f;
    }
    return 0.0f;
}

/**
 Bayer-safe pure rotation warp around the image center (cx, cy).
 Interpolates strictly within each same-color subplane (stride 2 in X and Y) using
 clamped Catmull-Rom bicubic interpolation to preserve exact CFA pattern and prevent ringing.
 */
kernel void derotate_bayer_texture(texture2d<float, access::read> in_texture [[texture(0)]],
                                   texture2d<float, access::write> out_texture [[texture(1)]],
                                   constant float& cos_theta [[buffer(0)]],
                                   constant float& sin_theta [[buffer(1)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_texture.get_width());
    int h = int(in_texture.get_height());
    int px = int(gid.x & 1u);
    int py = int(gid.y & 1u);

    float cx = 0.5f * float(w - 1);
    float cy = 0.5f * float(h - 1);

    float rx = float(gid.x) - cx;
    float ry = float(gid.y) - cy;

    float sx = cos_theta * rx - sin_theta * ry + cx;
    float sy = sin_theta * rx + cos_theta * ry + cy;

    // Map into same-color subgrid coordinates
    float u = (sx - float(px)) * 0.5f;
    float v = (sy - float(py)) * 0.5f;

    int iu = int(floor(u));
    int iv = int(floor(v));
    float fu = u - float(iu);
    float fv = v - float(iv);

    int max_u = (w - 1 - px) / 2;
    int max_v = (h - 1 - py) / 2;

    // Clamp out-of-bounds pixels cleanly to nearest same-color border pixel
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

    // Clamp bicubic overshoot to the 2x2 neighborhood range to avoid ringing on stars/highlights
    out_texture.write(clamp(acc, min_v, max_v_val), gid);
}
