import Foundation
import Metal

let fba_accumulate_spectrum_state = create_pipeline(with_function_name: "fba_accumulate_spectrum", and_label: "FBA Accumulate Spectrum")
let fba_normalize_spectrum_state  = create_pipeline(with_function_name: "fba_normalize_spectrum",  and_label: "FBA Normalize Spectrum")

/// Fourier Burst Accumulation (Delbracio & Sapiro, CVPR 2015) on GPU.
/// Ideal for handheld low-shutter-speed bursts (1/8s - 1/20s) on unstabilized cameras like Sony RX1,
/// where every frame has slight directional motion blur in a different direction.
func align_merge_fba_deblur(
    progress: ProcessingProgress,
    ref_idx: Int,
    mosaic_pattern_width: Int,
    search_distance: Int,
    tile_size: Int,
    p_exponent: Double = 4.0,
    exposure_bias: [Int],
    white_level: Int,
    black_level: [[Int]],
    color_factors: [[Double]],
    textures: [MTLTexture],
    hotpixel_weight_texture: MTLTexture,
    final_texture: MTLTexture,
    use_homography: Bool = true,
    max_rotation_deg: inout Double
) throws {
    print("Merging with Fourier Burst Accumulation (FBA Deblur, p=\(p_exponent))...")
    let tile_size_merge = 8

    let texture_width_orig = textures[ref_idx].width
    let texture_height_orig = textures[ref_idx].height

    let min_image_dim = min(texture_width_orig, texture_height_orig)
    var downscale_factor_array = [mosaic_pattern_width]
    var search_dist_array = [2]
    var tile_size_array = [tile_size]
    var res = min_image_dim / downscale_factor_array[0]
    while res > search_distance {
        downscale_factor_array.append(2)
        search_dist_array.append(2)
        tile_size_array.append(max(tile_size_array.last! / 2, 8))
        res /= 2
    }

    let tile_factor = Int(tile_size_array.last!) * downscale_factor_array.reduce(1, *)
    var pad_align_x = Int(ceil(Float(texture_width_orig + tile_size_merge) / Float(tile_factor)))
    pad_align_x = (pad_align_x * Int(tile_factor) - texture_width_orig - tile_size_merge) / 2
    var pad_align_y = Int(ceil(Float(texture_height_orig + tile_size_merge) / Float(tile_factor)))
    pad_align_y = (pad_align_y * Int(tile_factor) - texture_height_orig - tile_size_merge) / 2

    let crop_merge_x = Int(floor(Float(pad_align_x) / Float(2 * tile_size_merge))) * 2 * tile_size_merge
    let crop_merge_y = Int(floor(Float(pad_align_y) / Float(2 * tile_size_merge))) * 2 * tile_size_merge
    let pad_merge_x = pad_align_x - crop_merge_x
    let pad_merge_y = pad_align_y - crop_merge_y

    let tile_info_merge = TileInfo(
        tile_size: tile_size,
        tile_size_merge: tile_size_merge,
        search_dist: 0,
        n_tiles_x: (texture_width_orig + tile_size_merge + 2 * pad_merge_x) / (2 * tile_size_merge),
        n_tiles_y: (texture_height_orig + tile_size_merge + 2 * pad_merge_y) / (2 * tile_size_merge),
        n_pos_1d: 0,
        n_pos_2d: 0
    )

    var cached_homographies = [Homography3x3](repeating: .identity, count: textures.count)
    var homographies_computed = [Bool](repeating: false, count: textures.count)
    var noise_floor_ft: Float32 = 20.0
    var noise_measured = false

    for i in 1...4 {
        let shift_left   = (i % 2 == 0) ? tile_size_merge : 0
        let shift_right  = (i % 2 == 1) ? tile_size_merge : 0
        let shift_top    = (i < 3)      ? tile_size_merge : 0
        let shift_bottom = (i >= 3)     ? tile_size_merge : 0

        let pad_left   = pad_align_x + shift_left
        let pad_right  = pad_align_x + shift_right
        let pad_top    = pad_align_y + shift_top
        let pad_bottom = pad_align_y + shift_bottom

        let ref_texture = prepare_texture(textures[ref_idx], hotpixel_weight_texture, pad_left, pad_right, pad_top, pad_bottom, 0, black_level[ref_idx], mosaic_pattern_width)
        let ref_rgba = convert_to_rgba(ref_texture, crop_merge_x, crop_merge_y)
        let ref_bl_mean = Double(black_level[ref_idx].reduce(0, +)) / Double(max(1, black_level[ref_idx].count))
        let ref_pyramid = build_pyramid(ref_texture, downscale_factor_array, ref_bl_mean, color_factors[ref_idx])

        if !noise_measured {
            let sigma = estimate_sensor_noise_sd(ref_rgba, tile_info_merge, white_level: white_level)
            // Expected single-frame windowed DFT noise magnitude = sqrt(0.1406) * tile_size * sigma
            noise_floor_ft = Float32(max(5.0, 0.375 * Double(tile_size_merge) * sigma * 1.2))
            print(String(format: "FBA noise floor: σ=%.1f ADU (DFT floor=%.1f)", sigma, noise_floor_ft))
            noise_measured = true
        }

        let ref_ft = forward_ft(ref_rgba, tile_info_merge)

        let accum_ft = texture_like(ref_ft)
        fill_with_zeros(accum_ft)
        let w_desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: ref_rgba.width, height: ref_rgba.height, mipmapped: false)
        w_desc.usage = [.shaderRead, .shaderWrite]
        w_desc.storageMode = .private
        let accum_w = device.makeTexture(descriptor: w_desc)!
        fill_with_zeros(accum_w)

        func encode_fba(comp_ft: MTLTexture, is_ref: Bool) {
            let cmd = command_queue.makeCommandBuffer()!
            cmd.label = "FBA Accumulate"
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(fba_accumulate_spectrum_state)
            let grid = MTLSize(width: tile_info_merge.n_tiles_x, height: tile_info_merge.n_tiles_y, depth: 1)
            let tpg = get_threads_per_thread_group(fba_accumulate_spectrum_state, grid)
            enc.setTexture(ref_ft, index: 0)
            enc.setTexture(comp_ft, index: 1)
            enc.setTexture(accum_ft, index: 2)
            enc.setTexture(accum_w, index: 3)
            var ts = Int32(tile_size_merge)
            var pe = Float32(p_exponent)
            var nf = noise_floor_ft
            var ir = Int32(is_ref ? 1 : 0)
            enc.setBytes(&ts, length: MemoryLayout<Int32>.stride, index: 0)
            enc.setBytes(&pe, length: MemoryLayout<Float32>.stride, index: 1)
            enc.setBytes(&nf, length: MemoryLayout<Float32>.stride, index: 2)
            enc.setBytes(&ir, length: MemoryLayout<Int32>.stride, index: 3)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
            enc.endEncoding()
            cmd.commit()
        }

        // Accumulate reference frame
        encode_fba(comp_ft: ref_ft, is_ref: true)

        // Align and accumulate all comparison frames
        for comp_idx in 0..<textures.count {
            if comp_idx == ref_idx { continue }

            var comp_texture = prepare_texture(textures[comp_idx], hotpixel_weight_texture, pad_left, pad_right, pad_top, pad_bottom, exposure_bias[ref_idx] - exposure_bias[comp_idx], black_level[comp_idx], mosaic_pattern_width)
            let comp_bl_mean = Double(black_level[comp_idx].reduce(0, +)) / Double(max(1, black_level[comp_idx].count))

            if use_homography && mosaic_pattern_width == 2 {
                if !homographies_computed[comp_idx] {
                    let H = estimate_homography_8dof(ref_pyramid: ref_pyramid, comp_texture: comp_texture, downscale_factor_array: downscale_factor_array, black_level_mean: comp_bl_mean, color_factors3: color_factors[comp_idx])
                    cached_homographies[comp_idx] = H
                    homographies_computed[comp_idx] = true
                    max_rotation_deg = max(max_rotation_deg, abs(H.approxRotationDegrees))
                }
                if !cached_homographies[comp_idx].isNearlyIdentity {
                    comp_texture = warp_bayer_with_homography(comp_texture, homography: cached_homographies[comp_idx])
                }
            }

            let aligned_rgba = convert_to_rgba(
                align_texture(ref_pyramid, comp_texture, downscale_factor_array, tile_size_array, search_dist_array, (exposure_bias[comp_idx] == exposure_bias[ref_idx]), comp_bl_mean, color_factors[comp_idx]),
                crop_merge_x,
                crop_merge_y
            )
            let comp_ft = forward_ft(aligned_rgba, tile_info_merge)
            encode_fba(comp_ft: comp_ft, is_ref: false)

            DispatchQueue.main.async { progress.int += Int(80_000_000 / Double(4 * max(1, textures.count - 1))) }
        }

        // Normalize spectrum and inverse FFT
        do {
            let cmd = command_queue.makeCommandBuffer()!
            cmd.label = "FBA Normalize"
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(fba_normalize_spectrum_state)
            let grid = MTLSize(width: tile_info_merge.n_tiles_x, height: tile_info_merge.n_tiles_y, depth: 1)
            let tpg = get_threads_per_thread_group(fba_normalize_spectrum_state, grid)
            enc.setTexture(accum_ft, index: 0)
            enc.setTexture(accum_w, index: 1)
            var ts = Int32(tile_size_merge)
            var nt = Float32(textures.count)
            enc.setBytes(&ts, length: MemoryLayout<Int32>.stride, index: 0)
            enc.setBytes(&nt, length: MemoryLayout<Float32>.stride, index: 1)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
            enc.endEncoding()
            cmd.commit()
        }

        var output_texture = backward_ft(accum_ft, tile_info_merge, textures.count)
        reduce_artifacts_tile_border(output_texture, ref_rgba, tile_info_merge, black_level[ref_idx])
        output_texture = crop_texture(convert_to_bayer(output_texture), pad_left - crop_merge_x, pad_right - crop_merge_x, pad_top - crop_merge_y, pad_bottom - crop_merge_y)
        add_texture(output_texture, final_texture, 1)
    }
}
