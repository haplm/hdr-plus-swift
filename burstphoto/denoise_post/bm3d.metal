#include <metal_stdlib>
#include "../misc/constants.h"
using namespace metal;

/**
 Extracts White-Balanced linear YCoCg (plus Bayer G1-G2 Nyquist detail in .w)
 from a Bayer RGBA or Linear RGB RGBA texture so BM3D operates on pure WB Luminance Y.
 */
kernel void rgba_to_wb_ycocg(texture2d<float, access::read> in_tex [[texture(0)]],
                             texture2d<float, access::write> out_ycc [[texture(1)]],
                             constant int& is_bayer_rgba [[buffer(0)]],
                             constant int4& cfa_2x2 [[buffer(1)]],
                             constant float4& wb_gains [[buffer(2)]],
                             constant float4& black_levels [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_tex.get_width());
    int h = int(in_tex.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float4 p = in_tex.read(gid);
    float wb_r = max(0.25f, wb_gains.x);
    float wb_g = max(0.25f, wb_gains.y);
    float wb_b = max(0.25f, wb_gains.z);

    if (is_bayer_rgba == 1) {
        float vals[4] = { p.x - black_levels.x, p.y - black_levels.y, p.z - black_levels.z, p.w - black_levels.w };
        int keys[4] = { cfa_2x2.x, cfa_2x2.y, cfa_2x2.z, cfa_2x2.w };
        float r = 0, g1 = 0, g2 = 0, b = 0;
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
        out_ycc.write(float4(y, co, cg, gd), gid);
    } else {
        float r = (p.x - black_levels.x) * wb_r;
        float g = (p.y - black_levels.y) * wb_g;
        float b = (p.z - black_levels.z) * wb_b;
        float co = r - b;
        float t = b + 0.5f * co;
        float cg = g - t;
        float y = t + 0.5f * cg;
        out_ycc.write(float4(y, co, cg, 0.0f), gid);
    }
}

kernel void wb_ycocg_to_rgba(texture2d<float, access::read> in_ycc [[texture(0)]],
                             texture2d<float, access::write> out_tex [[texture(1)]],
                             constant int& is_bayer_rgba [[buffer(0)]],
                             constant int4& cfa_2x2 [[buffer(1)]],
                             constant float4& wb_gains [[buffer(2)]],
                             constant float4& black_levels [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_ycc.get_width());
    int h = int(in_ycc.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float4 ycc = in_ycc.read(gid);
    float wb_r = max(0.25f, wb_gains.x);
    float wb_g = max(0.25f, wb_gains.y);
    float wb_b = max(0.25f, wb_gains.z);

    float t = ycc.x - 0.5f * ycc.z;
    float g = ycc.z + t;
    float b = t - 0.5f * ycc.y;
    float r = b + ycc.y;

    if (is_bayer_rgba == 1) {
        float g1 = g + 0.5f * ycc.w;
        float g2 = g - 0.5f * ycc.w;
        float out_v[4];
        float bl_arr[4] = { black_levels.x, black_levels.y, black_levels.z, black_levels.w };
        int keys[4] = { cfa_2x2.x, cfa_2x2.y, cfa_2x2.z, cfa_2x2.w };
        bool put_g1 = false;
        for (int k = 0; k < 4; k++) {
            if (keys[k] == 0) out_v[k] = max(0.0f, bl_arr[k] + r / wb_r);
            else if (keys[k] == 2) out_v[k] = max(0.0f, bl_arr[k] + b / wb_b);
            else {
                if (!put_g1) { out_v[k] = max(0.0f, bl_arr[k] + g1 / wb_g); put_g1 = true; }
                else { out_v[k] = max(0.0f, bl_arr[k] + g2 / wb_g); }
            }
        }
        out_tex.write(float4(out_v[0], out_v[1], out_v[2], out_v[3]), gid);
    } else {
        out_tex.write(float4(
            max(0.0f, black_levels.x + r / wb_r),
            max(0.0f, black_levels.y + g / wb_g),
            max(0.0f, black_levels.z + b / wb_b),
            1.0f
        ), gid);
    }
}

// Orthonormal 4-point Walsh-Hadamard Transform (self-inverse!)
static inline void wht4(thread float& a, thread float& b, thread float& c, thread float& d) {
    float s0 = a + b;
    float d0 = a - b;
    float s1 = c + d;
    float d1 = c - d;
    a = 0.5f * (s0 + s1);
    b = 0.5f * (d0 + d1);
    c = 0.5f * (s0 - s1);
    d = 0.5f * (d0 - d1);
}

// Orthonormal 8-point Walsh-Hadamard Transform (self-inverse!)
static inline void wht8(thread float v[8]) {
    const float inv_sqrt8 = 0.35355339059f;
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];

    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

    v[0] = (b0 + b4) * inv_sqrt8;
    v[1] = (b1 + b5) * inv_sqrt8;
    v[2] = (b2 + b6) * inv_sqrt8;
    v[3] = (b3 + b7) * inv_sqrt8;
    v[4] = (b0 - b4) * inv_sqrt8;
    v[5] = (b1 - b5) * inv_sqrt8;
    v[6] = (b2 - b6) * inv_sqrt8;
    v[7] = (b3 - b7) * inv_sqrt8;
}

static inline void wht4x4(thread float p[16]) {
    // Rows
    for (int r = 0; r < 4; r++) {
        wht4(p[r * 4 + 0], p[r * 4 + 1], p[r * 4 + 2], p[r * 4 + 3]);
    }
    // Columns
    for (int c = 0; c < 4; c++) {
        wht4(p[0 * 4 + c], p[1 * 4 + c], p[2 * 4 + c], p[3 * 4 + c]);
    }
}

/**
 GPU BM3D Collaborative 3D Patch Wiener Filter on Luminance Y (inside YCoCg texture):
 - Matches 4x4 patches in a 13x13 neighborhood to find the K=8 most structurally similar patches
 - Applies exact orthonormal 3D Walsh-Hadamard transform (4x4 spatial + 8-patch collaborative)
 - Applies empirical Wiener shrinkage calibrated to measured sigma^2 (preserves repeating
   stone/plaster/skin micro-texture with zero "watercolor" blur!)
 - Leaves Co/Cg untouched (handled by WB-aware multi-scale chroma passes).
 */
kernel void bm3d_collaborative_luma(texture2d<float, access::read> in_ycc [[texture(0)]],
                                    texture2d<float, access::write> out_ycc [[texture(1)]],
                                    constant float& sigma [[buffer(0)]],
                                    constant float& shrink_mult [[buffer(1)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    int w = int(in_ycc.get_width());
    int h = int(in_ycc.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float4 center_ycc = in_ycc.read(gid);

    // Load reference 4x4 luminance patch centered at (gid.x - 1 .. gid.x + 2)
    float ref_p[16];
    int cx = int(gid.x);
    int cy = int(gid.y);
    for (int py = 0; py < 4; py++) {
        int ry = clamp(cy + py - 1, 0, h - 1);
        for (int px = 0; px < 4; px++) {
            int rx = clamp(cx + px - 1, 0, w - 1);
            ref_p[py * 4 + px] = in_ycc.read(uint2(rx, ry)).x;
        }
    }

    // Track top K=8 closest patches (index 0 is always self with dist = 0)
    float best_d[8] = { 0.0f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f };
    int2 best_off[8];
    best_off[0] = int2(0, 0);
    for (int k = 1; k < 8; k++) best_off[k] = int2(0, 0);

    // Search 13x13 window (stride 2 on outer ring + stride 1 on inner 3x3 -> 57 candidates)
    for (int sy = -6; sy <= 6; sy += 2) {
        for (int sx = -6; sx <= 6; sx += 2) {
            if (sx == 0 && sy == 0) continue;
            float ssd = 0.0f;
            for (int py = 0; py < 4; py++) {
                int qy = clamp(cy + sy + py - 1, 0, h - 1);
                for (int px = 0; px < 4; px++) {
                    int qx = clamp(cx + sx + px - 1, 0, w - 1);
                    float d = ref_p[py * 4 + px] - in_ycc.read(uint2(qx, qy)).x;
                    ssd += d * d;
                }
            }
            if (ssd < best_d[7]) {
                int pos = 7;
                while (pos > 1 && ssd < best_d[pos - 1]) {
                    best_d[pos] = best_d[pos - 1];
                    best_off[pos] = best_off[pos - 1];
                    pos -= 1;
                }
                best_d[pos] = ssd;
                best_off[pos] = int2(sx, sy);
            }
        }
    }
    // Also check the 8 immediate +/-1 neighbors for fine edges
    for (int sy = -1; sy <= 1; sy++) {
        for (int sx = -1; sx <= 1; sx++) {
            if (sx == 0 && sy == 0) continue;
            float ssd = 0.0f;
            for (int py = 0; py < 4; py++) {
                int qy = clamp(cy + sy + py - 1, 0, h - 1);
                for (int px = 0; px < 4; px++) {
                    int qx = clamp(cx + sx + px - 1, 0, w - 1);
                    float d = ref_p[py * 4 + px] - in_ycc.read(uint2(qx, qy)).x;
                    ssd += d * d;
                }
            }
            if (ssd < best_d[7]) {
                int pos = 7;
                while (pos > 1 && ssd < best_d[pos - 1]) {
                    best_d[pos] = best_d[pos - 1];
                    best_off[pos] = best_off[pos - 1];
                    pos -= 1;
                }
                best_d[pos] = ssd;
                best_off[pos] = int2(sx, sy);
            }
        }
    }

    // Build 3D patch cube [8][16] and apply 2D 4x4 WHT to each patch
    float cube[8][16];
    float max_match_ssd = 16.0f * (sigma * sigma) * 14.0f;
    for (int k = 0; k < 8; k++) {
        // If a candidate patch is too dissimilar (e.g. isolated corner), fall back to ref_p to prevent artifacts
        bool ok = (k == 0) || (best_d[k] < max_match_ssd);
        int2 off = ok ? best_off[k] : int2(0, 0);
        for (int py = 0; py < 4; py++) {
            int qy = clamp(cy + off.y + py - 1, 0, h - 1);
            for (int px = 0; px < 4; px++) {
                int qx = clamp(cx + off.x + px - 1, 0, w - 1);
                cube[k][py * 4 + px] = in_ycc.read(uint2(qx, qy)).x;
            }
        }
        wht4x4(cube[k]);
    }

    // Apply 1D 8-point WHT across the collaborative 3rd dimension + Empirical Wiener Shrinkage
    float thresh_var = sigma * sigma * shrink_mult;
    for (int idx = 0; idx < 16; idx++) {
        float col[8];
        for (int k = 0; k < 8; k++) col[k] = cube[k][idx];
        wht8(col);

        for (int k = 0; k < 8; k++) {
            // Never shrink the 3D DC coefficient (idx==0, k==0) -> preserves exact brightness!
            if (idx == 0 && k == 0) continue;
            float c2 = col[k] * col[k];
            // Stronger shrinkage along collaborative (k > 0) noise frequencies than spatial structure
            float tv = (k == 0) ? (thresh_var * 0.70f) : (thresh_var * 1.45f);
            float shrink = max(0.0f, c2 - tv) / max(c2, 1e-6f);
            col[k] *= shrink;
        }

        wht8(col); // Self-inverse!
        cube[0][idx] = col[0]; // Only need reconstructed patch 0!
    }

    // Inverse 2D 4x4 WHT on patch 0 and read exact center pixel (px=1, py=1 -> index 5)
    wht4x4(cube[0]);
    float denoised_y = cube[0][5];

    // Preserve Nyquist Bayer G1-G2 detail via mild soft shrinkage
    float gd = center_ycc.w;
    float mag = abs(gd);
    float gd_t = 0.55f * sigma;
    gd = (mag > gd_t) ? copysign(mag - 0.45f * gd_t, gd) : (gd * 0.55f);

    out_ycc.write(float4(denoised_y, center_ycc.y, center_ycc.z, gd), gid);
}
