import Foundation
import Metal

let temporal_median_bayer_state        = create_pipeline(with_function_name: "temporal_median_bayer",        and_label: "Temporal Median (Crowd Removal)")
let copy_to_texture_array_slice_state  = create_pipeline(with_function_name: "copy_to_texture_array_slice",  and_label: "Copy to Texture Array Slice")

enum CreativeMergeMode: String, CaseIterable {
    case none = "Standard"
    case fbaDeblur = "FBA Deblur (1/15s)"
    case virtualND = "Virtual ND (Long Exp)"
    case crowdRemoval = "Remove Crowds (Median)"
}

/// Handheld Virtual ND (Long Exposure) or Crowd/Tourist Removal (Temporal Median).
/// Aligns static background using 8-DOF projective homography (so handheld shots stay razor-sharp
/// without a tripod!), then either averages moving water/clouds/lights (Virtual ND) or takes
/// the exact temporal median (Crowd Removal).
func align_merge_creative(
    mode: CreativeMergeMode,
    progress: ProcessingProgress,
    ref_idx: Int,
    mosaic_pattern_width: Int,
    exposure_bias: [Int],
    black_level: [[Int]],
    color_factors: [[Double]],
    textures: [MTLTexture],
    hotpixel_weight_texture: MTLTexture,
    final_texture: MTLTexture,
    max_rotation_deg: inout Double
) throws {
    let w = textures[ref_idx].width
    let h = textures[ref_idx].height
    print("Running Creative Mode: \(mode.rawValue) (\(textures.count) frames, 8-DOF background alignment)...")

    let ref_prepared = prepare_texture(textures[ref_idx], hotpixel_weight_texture, 0, 0, 0, 0, 0, black_level[ref_idx], mosaic_pattern_width)
    let ref_bl_mean = Double(black_level[ref_idx].reduce(0, +)) / Double(max(1, black_level[ref_idx].count))

    var downscales = [mosaic_pattern_width]
    var res = min(w, h) / mosaic_pattern_width
    while res > 160 && downscales.count < 4 {
        downscales.append(2)
        res /= 2
    }
    let ref_pyramid = build_pyramid(ref_prepared, downscales, ref_bl_mean, color_factors[ref_idx])

    if mode == .virtualND {
        // Align static background via 8-DOF homography and average all frames smoothly
        add_texture(ref_prepared, final_texture, textures.count)
        DispatchQueue.main.async { progress.int += Int(80_000_000 / Double(textures.count)) }

        for comp_idx in 0..<textures.count {
            if comp_idx == ref_idx { continue }
            var comp_tex = prepare_texture(textures[comp_idx], hotpixel_weight_texture, 0, 0, 0, 0, exposure_bias[ref_idx] - exposure_bias[comp_idx], black_level[comp_idx], mosaic_pattern_width)
            let comp_bl_mean = Double(black_level[comp_idx].reduce(0, +)) / Double(max(1, black_level[comp_idx].count))

            if mosaic_pattern_width == 2 {
                let H = estimate_homography_8dof(ref_pyramid: ref_pyramid, comp_texture: comp_tex, downscale_factor_array: downscales, black_level_mean: comp_bl_mean, color_factors3: color_factors[comp_idx])
                if !H.isNearlyIdentity {
                    comp_tex = warp_bayer_with_homography(comp_tex, homography: H)
                    max_rotation_deg = max(max_rotation_deg, abs(H.approxRotationDegrees))
                }
            }
            add_texture(comp_tex, final_texture, textures.count)
            DispatchQueue.main.async { progress.int += Int(80_000_000 / Double(textures.count)) }
        }
    } else if mode == .crowdRemoval {
        // Align up to 24 frames via 8-DOF homography into a texture array and take exact temporal median
        let n_use = min(textures.count, 24)
        let arr_desc = MTLTextureDescriptor()
        arr_desc.textureType = .type2DArray
        arr_desc.pixelFormat = .r32Float
        arr_desc.width = w
        arr_desc.height = h
        arr_desc.arrayLength = n_use
        arr_desc.usage = [.shaderRead, .shaderWrite]
        arr_desc.storageMode = .private
        let stack_arr = device.makeTexture(descriptor: arr_desc)!
        stack_arr.label = "Temporal Median Stack"

        func write_slice(_ tex: MTLTexture, slice: Int) {
            let cmd = command_queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(copy_to_texture_array_slice_state)
            let grid = MTLSize(width: w, height: h, depth: 1)
            let tpg = get_threads_per_thread_group(copy_to_texture_array_slice_state, grid)
            enc.setTexture(tex, index: 0)
            enc.setTexture(stack_arr, index: 1)
            var s = Int32(slice)
            enc.setBytes(&s, length: MemoryLayout<Int32>.stride, index: 0)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
            enc.endEncoding()
            cmd.commit()
        }

        write_slice(ref_prepared, slice: 0)
        var slice_idx = 1
        DispatchQueue.main.async { progress.int += Int(70_000_000 / Double(n_use)) }

        for comp_idx in 0..<textures.count {
            if comp_idx == ref_idx { continue }
            if slice_idx >= n_use { break }
            var comp_tex = prepare_texture(textures[comp_idx], hotpixel_weight_texture, 0, 0, 0, 0, exposure_bias[ref_idx] - exposure_bias[comp_idx], black_level[comp_idx], mosaic_pattern_width)
            let comp_bl_mean = Double(black_level[comp_idx].reduce(0, +)) / Double(max(1, black_level[comp_idx].count))

            if mosaic_pattern_width == 2 {
                let H = estimate_homography_8dof(ref_pyramid: ref_pyramid, comp_texture: comp_tex, downscale_factor_array: downscales, black_level_mean: comp_bl_mean, color_factors3: color_factors[comp_idx])
                if !H.isNearlyIdentity {
                    comp_tex = warp_bayer_with_homography(comp_tex, homography: H)
                    max_rotation_deg = max(max_rotation_deg, abs(H.approxRotationDegrees))
                }
            }
            write_slice(comp_tex, slice: slice_idx)
            slice_idx += 1
            DispatchQueue.main.async { progress.int += Int(70_000_000 / Double(n_use)) }
        }

        let cmd = command_queue.makeCommandBuffer()!
        cmd.label = "Temporal Median"
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(temporal_median_bayer_state)
        let grid = MTLSize(width: w, height: h, depth: 1)
        let tpg = get_threads_per_thread_group(temporal_median_bayer_state, grid)
        enc.setTexture(stack_arr, index: 0)
        enc.setTexture(final_texture, index: 1)
        var nf = Int32(slice_idx)
        enc.setBytes(&nf, length: MemoryLayout<Int32>.stride, index: 0)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
        DispatchQueue.main.async { progress.int += 10_000_000 }
    }
}
