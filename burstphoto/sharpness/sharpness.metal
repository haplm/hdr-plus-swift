#include <metal_stdlib>
#include "../misc/constants.h"
using namespace metal;

/**
 Converts a uint16 raw mosaic texture into a 2x-downscaled (or mosaic_width-downscaled)
 float32 luminance texture with black level subtracted, suitable for sharpness analysis.
 */
kernel void raw_to_luma_for_sharpness(texture2d<uint, access::read> in_texture [[texture(0)]],
                                      texture2d<float, access::write> out_texture [[texture(1)]],
                                      constant int& scale [[buffer(0)]],
                                      constant float& black_level [[buffer(1)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    float sum = 0.0f;
    uint x0 = gid.x * uint(scale);
    uint y0 = gid.y * uint(scale);
    for (int dy = 0; dy < scale; dy++) {
        for (int dx = 0; dx < scale; dx++) {
            float v = float(in_texture.read(uint2(x0 + dx, y0 + dy)).r) - black_level;
            sum += max(0.0f, v);
        }
    }
    out_texture.write(sum / float(scale * scale), gid);
}

/**
 Computes Tenengrad (Sobel gradient squared) sharpness energy over the central 80% ROI
 of a lightly smoothed luminance texture, outputting both gradient energy and luminance
 energy into separate textures for scale-invariant normalization.
 */
kernel void compute_tenengrad_energy(texture2d<float, access::read> luma [[texture(0)]],
                                     texture2d<float, access::write> grad_energy_out [[texture(1)]],
                                     texture2d<float, access::write> luma_sq_out [[texture(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    uint w = luma.get_width();
    uint h = luma.get_height();

    // Evaluate central 80% ROI (avoids corner vignetting and edge artifacts)
    uint margin_x = max(uint(2), w / 10);
    uint margin_y = max(uint(2), h / 10);

    if (gid.x < margin_x || gid.x >= (w - margin_x) ||
        gid.y < margin_y || gid.y >= (h - margin_y)) {
        grad_energy_out.write(0.0f, gid);
        luma_sq_out.write(0.0f, gid);
        return;
    }

    float tl = luma.read(uint2(gid.x - 1, gid.y - 1)).r;
    float tc = luma.read(uint2(gid.x,     gid.y - 1)).r;
    float tr = luma.read(uint2(gid.x + 1, gid.y - 1)).r;
    float ml = luma.read(uint2(gid.x - 1, gid.y    )).r;
    float mc = luma.read(uint2(gid.x,     gid.y    )).r;
    float mr = luma.read(uint2(gid.x + 1, gid.y    )).r;
    float bl = luma.read(uint2(gid.x - 1, gid.y + 1)).r;
    float bc = luma.read(uint2(gid.x,     gid.y + 1)).r;
    float br = luma.read(uint2(gid.x + 1, gid.y + 1)).r;

    float gx = (-tl + tr) + 2.0f * (-ml + mr) + (-bl + br);
    float gy = (-tl - 2.0f * tc - tr) + (bl + 2.0f * bc + br);

    float energy = gx * gx + gy * gy;
    grad_energy_out.write(energy, gid);
    luma_sq_out.write(mc * mc, gid);
}
