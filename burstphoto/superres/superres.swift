import Foundation
import Metal

let refine_subpixel_alignment_state   = create_pipeline(with_function_name: "refine_subpixel_alignment",   and_label: "Refine Subpixel Alignment")
let compute_structure_tensor_sr_state = create_pipeline(with_function_name: "compute_structure_tensor_sr", and_label: "Compute Structure Tensor (SR)")
let splat_superres_frame_state        = create_pipeline(with_function_name: "splat_superres_frame",        and_label: "Splat Super-Res Frame")
let finalize_superres_rgb_state       = create_pipeline(with_function_name: "finalize_superres_rgb",       and_label: "Finalize Super-Res RGB")
let pack_rgba_float_to_rgb16_state    = create_pipeline(with_function_name: "pack_rgba_float_to_rgb16",    and_label: "Pack Linear RGB16")
let ibp_blur_rgb_psf_state            = create_pipeline(with_function_name: "ibp_blur_rgb_psf",            and_label: "IBP Blur RGB PSF")
let ibp_accumulate_residual_state     = create_pipeline(with_function_name: "ibp_accumulate_residual",     and_label: "IBP Accumulate Residual")
let ibp_apply_update_state            = create_pipeline(with_function_name: "ibp_apply_update",            and_label: "IBP Apply Update")

enum SuperResolutionMode: String, CaseIterable {
    case off = "Off"
    case trueColor1x = "1x True-Color"
    case scale15x = "1.5x Super-Res"
    case scale2x = "2x Super-Res"

    var scaleFactor: Double {
        switch self {
        case .off: return 1.0
        case .trueColor1x: return 1.0
        case .scale15x: return 1.5
        case .scale2x: return 2.0
        }
    }

    var filenameSuffix: String {
        switch self {
        case .off: return ""
        case .trueColor1x: return "_sr1x"
        case .scale15x: return "_sr1.5x"
        case .scale2x: return "_sr2x"
        }
    }
}

/// Computes the finest-level tile alignment (`rg16Sint`) and refines it to continuous full-res subpixel flow (`rg32Float`).
private func compute_subpixel_flow(
    ref_pyramid: [MTLTexture],
    comp_texture: MTLTexture,
    downscale_factor_array: [Int],
    tile_size_array: [Int],
    search_dist_array: [Int],
    uniform_exposure: Bool,
    black_level_mean: Double,
    color_factors3: [Double]
) -> (flow: MTLTexture, tile_size_full: Int) {
    let align_desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg16Sint, width: 1, height: 1, mipmapped: false)
    align_desc.usage = [.shaderRead, .shaderWrite]
    align_desc.storageMode = .private
    var prev_alignment = device.makeTexture(descriptor: align_desc)!
    var current_alignment = device.makeTexture(descriptor: align_desc)!
    current_alignment.label = "SR Current Alignment"
    var tile_info = TileInfo(tile_size: 0, tile_size_merge: 0, search_dist: 0, n_tiles_x: 0, n_tiles_y: 0, n_pos_1d: 0, n_pos_2d: 0)

    let comp_pyramid = build_pyramid(comp_texture, downscale_factor_array, black_level_mean, color_factors3)

    for i in (0..<downscale_factor_array.count).reversed() {
        let tile_size = tile_size_array[i]
        let search_dist = search_dist_array[i]
        let ref_layer = ref_pyramid[i]
        let comp_layer = comp_pyramid[i]

        let n_tiles_x = ref_layer.width / (tile_size / 2) - 1
        let n_tiles_y = ref_layer.height / (tile_size / 2) - 1
        let n_pos_1d = 2 * search_dist + 1
        let n_pos_2d = n_pos_1d * n_pos_1d
        tile_info = TileInfo(tile_size: tile_size, tile_size_merge: 0, search_dist: search_dist, n_tiles_x: n_tiles_x, n_tiles_y: n_tiles_y, n_pos_1d: n_pos_1d, n_pos_2d: n_pos_2d)

        let downscale_factor = (i < downscale_factor_array.count - 1) ? downscale_factor_array[i + 1] : 0
        prev_alignment = upsample(current_alignment, to_width: n_tiles_x, to_height: n_tiles_y, using: .NearestNeighbour)
        prev_alignment.label = "SR Prev Alignment \(i)"
        prev_alignment = correct_upsampling_error(ref_layer, comp_layer, prev_alignment, downscale_factor, uniform_exposure, (i != 0), tile_info)
        let tile_diff = compute_tile_diff(ref_layer, comp_layer, prev_alignment, downscale_factor, uniform_exposure, (i != 0), tile_info)
        current_alignment = texture_like(prev_alignment)
        current_alignment.label = "SR Current Alignment \(i)"
        find_best_tile_alignment(tile_diff, prev_alignment, current_alignment, downscale_factor, tile_info)
    }

    // Subpixel quadratic refinement at pyramid level 0
    let flow_desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg32Float, width: tile_info.n_tiles_x, height: tile_info.n_tiles_y, mipmapped: false)
    flow_desc.usage = [.shaderRead, .shaderWrite]
    flow_desc.storageMode = .private
    let subpixel_flow = device.makeTexture(descriptor: flow_desc)!
    subpixel_flow.label = "SR Subpixel Flow"

    let cmd = command_queue.makeCommandBuffer()!
    cmd.label = "SR Subpixel Refine"
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(refine_subpixel_alignment_state)
    let grid = MTLSize(width: tile_info.n_tiles_x, height: tile_info.n_tiles_y, depth: 1)
    let tpg = get_threads_per_thread_group(refine_subpixel_alignment_state, grid)
    enc.setTexture(ref_pyramid[0], index: 0)
    enc.setTexture(comp_pyramid[0], index: 1)
    enc.setTexture(current_alignment, index: 2)
    enc.setTexture(subpixel_flow, index: 3)
    enc.setBytes([Int32(tile_info.tile_size)], length: MemoryLayout<Int32>.stride, index: 0)
    enc.setBytes([Int32(downscale_factor_array[0])], length: MemoryLayout<Int32>.stride, index: 1)
    enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
    enc.endEncoding()
    cmd.commit()

    return (subpixel_flow, tile_info.tile_size * downscale_factor_array[0])
}

/// Helper: downscales a uint16 raw Bayer texture to smoothed half-res float32 luminance for structure tensor & motion gating.
private func build_smoothed_luma(_ raw_texture: MTLTexture, black_level: [Int]) -> MTLTexture {
    let luma_w = raw_texture.width / 2
    let luma_h = raw_texture.height / 2
    let black_mean = Float32(max(0.0, Double(black_level.reduce(0, +)) / Double(max(1, black_level.count))))

    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: luma_w, height: luma_h, mipmapped: false)
    desc.usage = [.shaderRead, .shaderWrite]
    desc.storageMode = .private
    let luma = device.makeTexture(descriptor: desc)!
    luma.label = "SR Luma"

    let cmd = command_queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(raw_to_luma_for_sharpness_state)
    let grid = MTLSize(width: luma_w, height: luma_h, depth: 1)
    let tpg = get_threads_per_thread_group(raw_to_luma_for_sharpness_state, grid)
    enc.setTexture(raw_texture, index: 0)
    enc.setTexture(luma, index: 1)
    enc.setBytes([Int32(2)], length: MemoryLayout<Int32>.stride, index: 0)
    enc.setBytes([black_mean], length: MemoryLayout<Float32>.stride, index: 1)
    enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
    enc.endEncoding()
    cmd.commit()

    return blur(luma, with_pattern_width: 1, using_kernel_size: 1)
}

/// Runs Wronski et al. (2019) Handheld Multi-Frame Super-Resolution in pure Metal,
/// returning a Linear RGB `rgba32Float` texture of size `(out_w, out_h)` and the measured single-frame noise sigma.
func align_merge_super_resolution(
    progress: ProcessingProgress,
    ref_idx: Int,
    mosaic_pattern_width: Int,
    search_distance: Int,
    tile_size: Int,
    noise_reduction: Double,
    uniform_exposure: Bool,
    exposure_bias: [Int],
    white_level: Int,
    black_level: [[Int]],
    color_factors: [[Double]],
    cfa_2x2: [Int],
    textures: [MTLTexture],
    hotpixel_weight_texture: MTLTexture,
    sr_mode: SuperResolutionMode,
    derotate_handheld: Bool,
    max_rotation_deg: inout Double
) throws -> (rgb_texture: MTLTexture, measured_sigma: Double) {
    let scale = sr_mode.scaleFactor
    let raw_w = textures[ref_idx].width
    let raw_h = textures[ref_idx].height
    let out_w = (Int(round(Double(raw_w) * scale)) / 2) * 2
    let out_h = (Int(round(Double(raw_h) * scale)) / 2) * 2
    print("Running Handheld Multi-Frame Super-Resolution (\(sr_mode.rawValue): \(raw_w)x\(raw_h) -> \(out_w)x\(out_h))...")

    // Pyramid setup (matching spatial/frequency alignment padding)
    let min_dim = min(raw_w, raw_h)
    var downscale_factor_array = [mosaic_pattern_width]
    var search_dist_array = [2]
    var tile_size_array = [tile_size]
    var res = min_dim / downscale_factor_array[0]
    while res > search_distance {
        downscale_factor_array.append(2)
        search_dist_array.append(2)
        tile_size_array.append(max(tile_size_array.last! / 2, 8))
        res /= 2
    }
    let tile_factor = Int(tile_size_array.last!) * downscale_factor_array.reduce(1, *)
    let pad_x = (Int(ceil(Float(raw_w) / Float(tile_factor))) * tile_factor - raw_w) / 2
    let pad_y = (Int(ceil(Float(raw_h) / Float(tile_factor))) * tile_factor - raw_h) / 2

    let ref_prepared = prepare_texture(textures[ref_idx], hotpixel_weight_texture, pad_x, pad_x, pad_y, pad_y, 0, black_level[ref_idx], mosaic_pattern_width)
    let ref_bl_mean = Double(black_level[ref_idx].reduce(0, +)) / Double(max(1, black_level[ref_idx].count))
    let ref_pyramid = build_pyramid(ref_prepared, downscale_factor_array, ref_bl_mean, color_factors[ref_idx])

    // Measure actual single-frame noise sigma via Immerkaer on the reference frame
    let ref_rgba_for_noise = convert_to_rgba(ref_prepared, pad_x, pad_y)
    let noise_tile_info = TileInfo(tile_size: 8, tile_size_merge: 8, search_dist: 0, n_tiles_x: ref_rgba_for_noise.width / 8, n_tiles_y: ref_rgba_for_noise.height / 8, n_pos_1d: 0, n_pos_2d: 0)
    let measured_sigma = max(2.0, estimate_sensor_noise_sd(ref_rgba_for_noise, noise_tile_info, white_level: white_level))
    print(String(format: "Super-Res: measured sensor noise σ=%.1f ADU", measured_sigma))

    // Motion tolerance modulated by noise_reduction slider (centered at 13)
    let slider_motion_scale = pow(2.0, (noise_reduction - 13.0) / 6.0)
    let motion_sigma = Float32(measured_sigma * 0.85 * slider_motion_scale)

    // Reference smoothed luminance & anisotropic structure tensor
    let ref_luma = build_smoothed_luma(textures[ref_idx], black_level: black_level[ref_idx])
    let cov_desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: ref_luma.width, height: ref_luma.height, mipmapped: false)
    cov_desc.usage = [.shaderRead, .shaderWrite]
    cov_desc.storageMode = .private
    let kernel_cov = device.makeTexture(descriptor: cov_desc)!
    kernel_cov.label = "SR Kernel Covariance"

    // Kernel base radius in sensor pixels: crisp across edges while filling Bayer gaps smoothly
    let base_sigma: Float32 = (scale >= 1.9) ? 0.54 : ((scale >= 1.4) ? 0.60 : 0.68)
    do {
        let cmd = command_queue.makeCommandBuffer()!
        cmd.label = "SR Structure Tensor"
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(compute_structure_tensor_sr_state)
        let grid = MTLSize(width: ref_luma.width, height: ref_luma.height, depth: 1)
        let tpg = get_threads_per_thread_group(compute_structure_tensor_sr_state, grid)
        enc.setTexture(ref_luma, index: 0)
        enc.setTexture(kernel_cov, index: 1)
        enc.setBytes([base_sigma], length: MemoryLayout<Float32>.stride, index: 0)
        enc.setBytes([Float32(measured_sigma * 0.5)], length: MemoryLayout<Float32>.stride, index: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }

    // Allocate Linear RGB accumulators
    let accum_desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: out_w, height: out_h, mipmapped: false)
    accum_desc.usage = [.shaderRead, .shaderWrite]
    accum_desc.storageMode = .private
    let sum_rgb = device.makeTexture(descriptor: accum_desc)!
    let weight_rgb = device.makeTexture(descriptor: accum_desc)!
    sum_rgb.label = "SR Sum RGB"
    weight_rgb.label = "SR Weight RGB"
    fill_with_zeros(sum_rgb)
    fill_with_zeros(weight_rgb)

    let dummy_flow_desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg32Float, width: 1, height: 1, mipmapped: false)
    dummy_flow_desc.usage = [.shaderRead, .shaderWrite]
    dummy_flow_desc.storageMode = .private
    let dummy_flow = device.makeTexture(descriptor: dummy_flow_desc)!

    let pad_cx = Float32(0.5 * Double(raw_w + 2 * pad_x - 1))
    let pad_cy = Float32(0.5 * Double(raw_h + 2 * pad_y - 1))
    let cfa_vec = SIMD4<Int32>(
        Int32(cfa_2x2.count == 4 ? cfa_2x2[0] : 0),
        Int32(cfa_2x2.count == 4 ? cfa_2x2[1] : 1),
        Int32(cfa_2x2.count == 4 ? cfa_2x2[2] : 1),
        Int32(cfa_2x2.count == 4 ? cfa_2x2[3] : 2)
    )

    func encode_splat(
        frame_idx: Int,
        is_ref: Bool,
        flow: MTLTexture,
        tile_size_full: Int,
        comp_luma: MTLTexture,
        angle_deg: Double
    ) {
        let bl = black_level[frame_idx]
        let bl_vec = SIMD4<Float32>(
            Float32(max(0, bl.count > 0 ? bl[0] : 0)),
            Float32(max(0, bl.count > 1 ? bl[1] : 0)),
            Float32(max(0, bl.count > 2 ? bl[2] : 0)),
            Float32(max(0, bl.count > 3 ? bl[3] : 0))
        )
        let exp_scale = Float32(pow(2.0, Double(exposure_bias[ref_idx] - exposure_bias[frame_idx]) / 100.0))
        let rad = Float32(angle_deg * .pi / 180.0)

        let cmd = command_queue.makeCommandBuffer()!
        cmd.label = "SR Splat Frame \(frame_idx)"
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(splat_superres_frame_state)
        let grid = MTLSize(width: out_w, height: out_h, depth: 1)
        let tpg = get_threads_per_thread_group(splat_superres_frame_state, grid)
        enc.setTexture(textures[frame_idx], index: 0)
        enc.setTexture(flow, index: 1)
        enc.setTexture(kernel_cov, index: 2)
        enc.setTexture(ref_luma, index: 3)
        enc.setTexture(comp_luma, index: 4)
        enc.setTexture(sum_rgb, index: 5)
        enc.setTexture(weight_rgb, index: 6)

        var s_f = Float32(scale)
        var is_r = Int32(is_ref ? 1 : 0)
        var px_i = Int32(pad_x)
        var py_i = Int32(pad_y)
        var pcx = pad_cx
        var pcy = pad_cy
        var ct = cos(rad)
        var st = sin(rad)
        var tsf = Int32(tile_size_full)
        var ex_s = exp_scale
        var m_s = motion_sigma
        var bl_v = bl_vec
        var cfa_v = cfa_vec

        enc.setBytes(&s_f,   length: MemoryLayout<Float32>.stride, index: 0)
        enc.setBytes(&is_r,  length: MemoryLayout<Int32>.stride,   index: 1)
        enc.setBytes(&px_i,  length: MemoryLayout<Int32>.stride,   index: 2)
        enc.setBytes(&py_i,  length: MemoryLayout<Int32>.stride,   index: 3)
        enc.setBytes(&pcx,   length: MemoryLayout<Float32>.stride, index: 4)
        enc.setBytes(&pcy,   length: MemoryLayout<Float32>.stride, index: 5)
        enc.setBytes(&ct,    length: MemoryLayout<Float32>.stride, index: 6)
        enc.setBytes(&st,    length: MemoryLayout<Float32>.stride, index: 7)
        enc.setBytes(&tsf,   length: MemoryLayout<Int32>.stride,   index: 8)
        enc.setBytes(&ex_s,  length: MemoryLayout<Float32>.stride, index: 9)
        enc.setBytes(&m_s,   length: MemoryLayout<Float32>.stride, index: 10)
        enc.setBytes(&bl_v,  length: MemoryLayout<SIMD4<Float32>>.stride, index: 11)
        enc.setBytes(&cfa_v, length: MemoryLayout<SIMD4<Int32>>.stride,   index: 12)

        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }

    // Store per-frame flow/angle/luma for Iterative Back-Projection (IBP) refinement!
    struct SRFrameCache {
        let frame_idx: Int
        let is_ref: Bool
        let flow: MTLTexture
        let tile_size_full: Int
        let comp_luma: MTLTexture
        let angle_deg: Double
    }
    var sr_frame_cache: [SRFrameCache] = []

    // 1. Splat reference frame first
    encode_splat(frame_idx: ref_idx, is_ref: true, flow: dummy_flow, tile_size_full: tile_size * 2, comp_luma: ref_luma, angle_deg: 0.0)
    sr_frame_cache.append(SRFrameCache(frame_idx: ref_idx, is_ref: true, flow: dummy_flow, tile_size_full: tile_size * 2, comp_luma: ref_luma, angle_deg: 0.0))
    DispatchQueue.main.async { progress.int += Int(60_000_000 / Double(textures.count)) }

    // 2. Align and splat each comparison frame directly from raw sensor pixels
    for comp_idx in 0..<textures.count {
        if comp_idx == ref_idx { continue }

        var comp_prepared = prepare_texture(textures[comp_idx], hotpixel_weight_texture, pad_x, pad_x, pad_y, pad_y, exposure_bias[ref_idx] - exposure_bias[comp_idx], black_level[comp_idx], mosaic_pattern_width)
        let comp_bl_mean = Double(black_level[comp_idx].reduce(0, +)) / Double(max(1, black_level[comp_idx].count))

        var angle_deg = 0.0
        if derotate_handheld && mosaic_pattern_width == 2 {
            angle_deg = estimate_hand_rotation_degrees(
                ref_pyramid: ref_pyramid,
                comp_texture: comp_prepared,
                downscale_factor_array: downscale_factor_array,
                black_level_mean: comp_bl_mean,
                color_factors3: color_factors[comp_idx]
            )
            if abs(angle_deg) >= 0.12 {
                print(String(format: "  SR Frame #%02d: folding hand rotation %.2f° directly into splat", comp_idx + 1, angle_deg))
                comp_prepared = derotate_bayer_texture(comp_prepared, angle_degrees: angle_deg)
                max_rotation_deg = max(max_rotation_deg, abs(angle_deg))
            } else {
                angle_deg = 0.0
            }
        }

        let (subpixel_flow, tile_size_full) = compute_subpixel_flow(
            ref_pyramid: ref_pyramid,
            comp_texture: comp_prepared,
            downscale_factor_array: downscale_factor_array,
            tile_size_array: tile_size_array,
            search_dist_array: search_dist_array,
            uniform_exposure: (exposure_bias[comp_idx] == exposure_bias[ref_idx]),
            black_level_mean: comp_bl_mean,
            color_factors3: color_factors[comp_idx]
        )

        let comp_luma = build_smoothed_luma(textures[comp_idx], black_level: black_level[comp_idx])
        encode_splat(frame_idx: comp_idx, is_ref: false, flow: subpixel_flow, tile_size_full: tile_size_full, comp_luma: comp_luma, angle_deg: angle_deg)
        sr_frame_cache.append(SRFrameCache(frame_idx: comp_idx, is_ref: false, flow: subpixel_flow, tile_size_full: tile_size_full, comp_luma: comp_luma, angle_deg: angle_deg))

        DispatchQueue.main.async { progress.int += Int(60_000_000 / Double(textures.count)) }
    }

    // 3. Finalize initial Wronski Linear RGB texture
    let out_rgb = device.makeTexture(descriptor: accum_desc)!
    out_rgb.label = "SR Final Linear RGB"
    do {
        let cmd = command_queue.makeCommandBuffer()!
        cmd.label = "SR Finalize"
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(finalize_superres_rgb_state)
        let grid = MTLSize(width: out_w, height: out_h, depth: 1)
        let tpg = get_threads_per_thread_group(finalize_superres_rgb_state, grid)
        enc.setTexture(sum_rgb, index: 0)
        enc.setTexture(weight_rgb, index: 1)
        enc.setTexture(out_rgb, index: 2)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }

    // 4. Iterative Back-Projection (IBP) Refinement (2 iterations -> recovers true optical crispness!)
    let sr_sim = device.makeTexture(descriptor: accum_desc)!
    let res_sum = device.makeTexture(descriptor: accum_desc)!
    let res_w = device.makeTexture(descriptor: accum_desc)!
    let ibp_psf_sigma = Float32(0.55 * scale)
    let ibp_noise_gate = Float32(measured_sigma / sqrt(Double(max(1, textures.count))) * 0.85)
    let ibp_grid = MTLSize(width: out_w, height: out_h, depth: 1)

    for iter in 0..<2 {
        // 4a. Blur current SR estimate by optical PSF
        do {
            let cmd = command_queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ibp_blur_rgb_psf_state)
            let tpg = get_threads_per_thread_group(ibp_blur_rgb_psf_state, ibp_grid)
            enc.setTexture(out_rgb, index: 0)
            enc.setTexture(sr_sim, index: 1)
            var ps = ibp_psf_sigma
            enc.setBytes(&ps, length: MemoryLayout<Float32>.stride, index: 0)
            enc.dispatchThreads(ibp_grid, threadsPerThreadgroup: tpg)
            enc.endEncoding()
            cmd.commit()
        }

        fill_with_zeros(res_sum)
        fill_with_zeros(res_w)

        // 4b. Accumulate residuals across all aligned raw frames
        for fc in sr_frame_cache {
            let bl = black_level[fc.frame_idx]
            var bl_vec = SIMD4<Float32>(
                Float32(max(0, bl.count > 0 ? bl[0] : 0)),
                Float32(max(0, bl.count > 1 ? bl[1] : 0)),
                Float32(max(0, bl.count > 2 ? bl[2] : 0)),
                Float32(max(0, bl.count > 3 ? bl[3] : 0))
            )
            var exp_scale = Float32(pow(2.0, Double(exposure_bias[ref_idx] - exposure_bias[fc.frame_idx]) / 100.0))
            let rad = Float32(fc.angle_deg * .pi / 180.0)
            var s_f = Float32(scale)
            var is_r = Int32(fc.is_ref ? 1 : 0)
            var px_i = Int32(pad_x), py_i = Int32(pad_y)
            var pcx = pad_cx, pcy = pad_cy
            var ct = cos(rad), st = sin(rad)
            var tsf = Int32(fc.tile_size_full)
            var m_s = motion_sigma
            var cfa_v = cfa_vec

            let cmd = command_queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ibp_accumulate_residual_state)
            let tpg = get_threads_per_thread_group(ibp_accumulate_residual_state, ibp_grid)
            enc.setTexture(textures[fc.frame_idx], index: 0)
            enc.setTexture(fc.flow, index: 1)
            enc.setTexture(kernel_cov, index: 2)
            enc.setTexture(ref_luma, index: 3)
            enc.setTexture(fc.comp_luma, index: 4)
            enc.setTexture(sr_sim, index: 5)
            enc.setTexture(res_sum, index: 6)
            enc.setTexture(res_w, index: 7)
            enc.setBytes(&s_f,       length: MemoryLayout<Float32>.stride, index: 0)
            enc.setBytes(&is_r,      length: MemoryLayout<Int32>.stride,   index: 1)
            enc.setBytes(&px_i,      length: MemoryLayout<Int32>.stride,   index: 2)
            enc.setBytes(&py_i,      length: MemoryLayout<Int32>.stride,   index: 3)
            enc.setBytes(&pcx,       length: MemoryLayout<Float32>.stride, index: 4)
            enc.setBytes(&pcy,       length: MemoryLayout<Float32>.stride, index: 5)
            enc.setBytes(&ct,        length: MemoryLayout<Float32>.stride, index: 6)
            enc.setBytes(&st,        length: MemoryLayout<Float32>.stride, index: 7)
            enc.setBytes(&tsf,       length: MemoryLayout<Int32>.stride,   index: 8)
            enc.setBytes(&exp_scale, length: MemoryLayout<Float32>.stride, index: 9)
            enc.setBytes(&m_s,       length: MemoryLayout<Float32>.stride, index: 10)
            enc.setBytes(&bl_vec,    length: MemoryLayout<SIMD4<Float32>>.stride, index: 11)
            enc.setBytes(&cfa_v,     length: MemoryLayout<SIMD4<Int32>>.stride,   index: 12)
            enc.dispatchThreads(ibp_grid, threadsPerThreadgroup: tpg)
            enc.endEncoding()
            cmd.commit()
        }

        // 4c. Apply noise-gated IBP update
        do {
            let cmd = command_queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(ibp_apply_update_state)
            let tpg = get_threads_per_thread_group(ibp_apply_update_state, ibp_grid)
            enc.setTexture(out_rgb, index: 0)
            enc.setTexture(res_sum, index: 1)
            enc.setTexture(res_w, index: 2)
            var alpha: Float32 = (iter == 0) ? 0.55 : 0.35
            var ng = ibp_noise_gate
            enc.setBytes(&alpha, length: MemoryLayout<Float32>.stride, index: 0)
            enc.setBytes(&ng, length: MemoryLayout<Float32>.stride, index: 1)
            enc.dispatchThreads(ibp_grid, threadsPerThreadgroup: tpg)
            enc.endEncoding()
            cmd.commit()
        }
        DispatchQueue.main.async { progress.int += 10_000_000 }
    }

    return (out_rgb, measured_sigma)
}

/// Converts a Linear RGB `rgba32Float` Metal texture into an interleaved 16-bit RGB DNG on disk.
func linear_rgb_texture_to_dng(
    _ rgb_texture: MTLTexture,
    ref_dng_url: URL,
    out_url: URL,
    native_white_range: Double,
    scale_to_16bit: Bool
) throws {
    let w = rgb_texture.width
    let h = rgb_texture.height
    let out_white = scale_to_16bit ? 65535.0 : min(65535.0, max(1023.0, native_white_range))
    let scale_mult = Float32(out_white / max(1.0, native_white_range))
    let max_val = Float32(out_white)

    let byte_count = w * h * 3 * MemoryLayout<UInt16>.size
    guard let out_buf = device.makeBuffer(length: byte_count, options: .storageModeShared) else {
        throw ImageIOError.metal_error
    }

    let cmd = command_queue.makeCommandBuffer()!
    cmd.label = "Pack Linear RGB16"
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pack_rgba_float_to_rgb16_state)
    let grid = MTLSize(width: w, height: h, depth: 1)
    let tpg = get_threads_per_thread_group(pack_rgba_float_to_rgb16_state, grid)
    enc.setTexture(rgb_texture, index: 0)
    enc.setBuffer(out_buf, offset: 0, index: 0)
    var sm = scale_mult
    var mv = max_val
    enc.setBytes(&sm, length: MemoryLayout<Float32>.stride, index: 1)
    enc.setBytes(&mv, length: MemoryLayout<Float32>.stride, index: 2)
    enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()

    let rc = write_linear_rgb_dng_to_disk(ref_dng_url.path, out_url.path, out_buf.contents(), Int32(w), Int32(h), Int32(round(out_white)))
    if rc != 0 {
        throw ImageIOError.save_error
    }
}
