#include <metal_stdlib>
#include "../misc/constants.h"
using namespace metal;

/**
 Computes the exact temporal median across up to 16 aligned float32 Bayer textures
 stored as a 2D texture array (`texture2d_array<float, access::read>`).
 Ideal for Crowd / Tourist Removal (pedestrians & moving cars vanish cleanly!).
 */
kernel void temporal_median_bayer(texture2d_array<float, access::read> stack_tex [[texture(0)]],
                                  texture2d<float, access::write> out_tex [[texture(1)]],
                                  constant int& n_frames [[buffer(0)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    int w = int(out_tex.get_width());
    int h = int(out_tex.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    int count = clamp(n_frames, 1, 24);
    float vals[24];
    for (int i = 0; i < count; i++) {
        vals[i] = stack_tex.read(gid, uint(i)).r;
    }

    // Insertion sort in registers (super fast for N <= 24)
    for (int i = 1; i < count; i++) {
        float key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            j -= 1;
        }
        vals[j + 1] = key;
    }

    float med = (count % 2 == 1)
        ? vals[count / 2]
        : 0.5f * (vals[count / 2 - 1] + vals[count / 2]);
    out_tex.write(med, gid);
}

/**
 Copies a 2D float32 texture into slice `slice_idx` of a 2D texture array.
 */
kernel void copy_to_texture_array_slice(texture2d<float, access::read> in_tex [[texture(0)]],
                                        texture2d_array<float, access::write> arr_tex [[texture(1)]],
                                        constant int& slice_idx [[buffer(0)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= arr_tex.get_width() || gid.y >= arr_tex.get_height()) return;
    arr_tex.write(in_tex.read(gid).r, gid, uint(slice_idx));
}
