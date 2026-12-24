#include <metal_stdlib>
#include "../misc/constants.h"
using namespace metal;

/**
 Fourier Burst Accumulation (Delbracio & Sapiro, CVPR 2015) with subpixel Fourier shift alignment
 and noise-floored power-p frequency magnitude weighting:
   F_out(w) = sum_i [ w_i(w) * F_i_shifted(w) ] / sum_i [ w_i(w) ]
 Recovers sharp images from handheld low-shutter bursts (1/8-1/20s) where every frame has
 slight camera-shake blur in different directions.
 */
kernel void fba_accumulate_spectrum(texture2d<float, access::read> ref_ft [[texture(0)]],
                                    texture2d<float, access::read> comp_ft [[texture(1)]],
                                    texture2d<float, access::read_write> accum_ft [[texture(2)]],
                                    texture2d<float, access::read_write> accum_w [[texture(3)]],
                                    constant int& tile_size [[buffer(0)]],
                                    constant float& p_exp [[buffer(1)]],
                                    constant float& noise_floor [[buffer(2)]],
                                    constant int& is_reference [[buffer(3)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    int m0 = int(gid.x) * tile_size;
    int n0 = int(gid.y) * tile_size;
    float angle = -2.0f * PI / float(tile_size);

    // 1. Subpixel shift alignment in Fourier domain (5x5 grid in [-0.5, +0.5] per color channel)
    float best_sx = 0.0f;
    float best_sy = 0.0f;
    if (is_reference == 0) {
        float best_diff = 1e30f;
        for (int iy = 0; iy < 5; iy++) {
            float sy = -0.5f + 0.25f * float(iy);
            for (int ix = 0; ix < 5; ix++) {
                float sx = -0.5f + 0.25f * float(ix);
                float diff = 0.0f;
                for (int dn = 0; dn < tile_size; dn++) {
                    for (int dm = 0; dm < tile_size; dm++) {
                        int m = 2 * (m0 + dm);
                        int n = n0 + dn;
                        float4 rRe = ref_ft.read(uint2(m,     n));
                        float4 rIm = ref_ft.read(uint2(m + 1, n));
                        float4 cRe = comp_ft.read(uint2(m,     n));
                        float4 cIm = comp_ft.read(uint2(m + 1, n));
                        float ph = angle * (float(dm) * sx + float(dn) * sy);
                        float co = cos(ph), si = sin(ph);
                        float4 dRe = rRe - (co * cRe - si * cIm);
                        float4 dIm = rIm - (si * cRe + co * cIm);
                        float4 d2 = dRe * dRe + dIm * dIm;
                        diff += d2.x + d2.y + d2.z + d2.w;
                    }
                }
                if (diff < best_diff) {
                    best_diff = diff;
                    best_sx = sx;
                    best_sy = sy;
                }
            }
        }
    }

    // 2. Accumulate frequency-weighted spectrum into accum_ft and accum_w
    for (int dn = 0; dn < tile_size; dn++) {
        for (int dm = 0; dm < tile_size; dm++) {
            int m = 2 * (m0 + dm);
            int n = n0 + dn;
            float4 cRe = comp_ft.read(uint2(m,     n));
            float4 cIm = comp_ft.read(uint2(m + 1, n));

            float4 sRe = cRe;
            float4 sIm = cIm;
            if (is_reference == 0) {
                float ph = angle * (float(dm) * best_sx + float(dn) * best_sy);
                float co = cos(ph), si = sin(ph);
                sRe = co * cRe - si * cIm;
                sIm = si * cRe + co * cIm;
            }

            float w;
            if (dm == 0 && dn == 0) {
                // Equal weight on DC bin preserves exact exposure/brightness
                w = 1.0f;
            } else {
                // Magnitude across all 4 color channels, soft-floored above high-ISO noise so noise doesn't win weights
                float4 mag2 = sRe * sRe + sIm * sIm;
                float mag = 0.5f * sqrt(mag2.x + mag2.y + mag2.z + mag2.w);
                float sig_mag = max(0.0f, mag - noise_floor);
                // Normalize magnitude scale before power p to avoid float32 overflow
                float norm_mag = sig_mag / max(1.0f, noise_floor * 4.0f);
                w = pow(norm_mag + 0.15f, p_exp);
            }

            float4 prevRe = accum_ft.read(uint2(m,     n));
            float4 prevIm = accum_ft.read(uint2(m + 1, n));
            float prevW = accum_w.read(uint2(m0 + dm, n)).r;

            accum_ft.write(prevRe + w * sRe, uint2(m,     n));
            accum_ft.write(prevIm + w * sIm, uint2(m + 1, n));
            accum_w.write(prevW + w,         uint2(m0 + dm, n));
        }
    }
}

/**
 Normalizes accumulated FBA spectrum by accumulated frequency weights (pre-scaled by n_textures
 so the shared `backward_fft` kernel produces exact amplitude).
 */
kernel void fba_normalize_spectrum(texture2d<float, access::read_write> accum_ft [[texture(0)]],
                                   texture2d<float, access::read> accum_w [[texture(1)]],
                                   constant int& tile_size [[buffer(0)]],
                                   constant float& n_textures [[buffer(1)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    int m0 = int(gid.x) * tile_size;
    int n0 = int(gid.y) * tile_size;
    for (int dn = 0; dn < tile_size; dn++) {
        for (int dm = 0; dm < tile_size; dm++) {
            int m = 2 * (m0 + dm);
            int n = n0 + dn;
            float w = max(1e-6f, accum_w.read(uint2(m0 + dm, n)).r);
            float scale = n_textures / w;
            accum_ft.write(accum_ft.read(uint2(m,     n)) * scale, uint2(m,     n));
            accum_ft.write(accum_ft.read(uint2(m + 1, n)) * scale, uint2(m + 1, n));
        }
    }
}
