import Foundation
import Metal

let despeckle_impulse_rgba_state    = create_pipeline(with_function_name: "despeckle_impulse_rgba",    and_label: "Despeckle Hot/Cold Impulse Pixels")
let post_denoise_atrous_rgba_state  = create_pipeline(with_function_name: "post_denoise_atrous_rgba",  and_label: "Post-Merge À-Trous Denoise")
let sharpen_luminance_rgba_state    = create_pipeline(with_function_name: "sharpen_luminance_rgba",    and_label: "Noise-Gated Luminance Sharpen")
let rl_extract_luma_state           = create_pipeline(with_function_name: "rl_extract_luma",           and_label: "RL Extract Luma")
let rl_gaussian_psf_state           = create_pipeline(with_function_name: "rl_gaussian_psf",           and_label: "RL Gaussian PSF")
let rl_compute_ratio_state          = create_pipeline(with_function_name: "rl_compute_ratio",          and_label: "RL Compute Ratio")
let rl_update_estimate_state        = create_pipeline(with_function_name: "rl_update_estimate",        and_label: "RL Update Estimate")
let rl_apply_luma_gain_state        = create_pipeline(with_function_name: "rl_apply_luma_gain",        and_label: "RL Apply Luma Gain")

enum ExtraDenoiseLevel: String, CaseIterable {
    case off = "Off"
    case low = "Low"
    case medium = "Medium"
    case strong = "Strong"
}

enum SharpenLevel: String, CaseIterable {
    case off = "Off"
    case subtle = "Subtle"
    case medium = "Medium"
    case crisp = "Crisp"
}

/// Removes isolated hot/cold/dead/impulse outlier pixels channel-by-channel without softening edges.
func apply_impulse_despeckle_rgba(
    _ in_rgba: MTLTexture,
    residual_sigma: Double,
    is_bayer_rgba: Bool,
    passes: [Int] = [1]
) -> MTLTexture {
    var src = in_rgba
    var dst = texture_like(in_rgba)
    dst.label = "Despeckle PingPong"

    let sig = Float32(max(2.0, residual_sigma))
    for step in passes {
        let cmd = command_queue.makeCommandBuffer()!
        cmd.label = "Despeckle Impulse Pass \(step)"
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(despeckle_impulse_rgba_state)
        let grid = MTLSize(width: src.width, height: src.height, depth: 1)
        let tpg = get_threads_per_thread_group(despeckle_impulse_rgba_state, grid)
        enc.setTexture(src, index: 0)
        enc.setTexture(dst, index: 1)
        enc.setBytes([Int32(step)], length: MemoryLayout<Int32>.stride, index: 0)
        enc.setBytes([sig], length: MemoryLayout<Float32>.stride, index: 1)
        enc.setBytes([Int32(is_bayer_rgba ? 1 : 0)], length: MemoryLayout<Int32>.stride, index: 2)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
        swap(&src, &dst)
    }
    return src
}

/// Applies multi-scale edge-preserving À-Trous cross-bilateral chroma + detail-preserving luminance denoising.
/// Luminance is only smoothed gently on fine scales (preserving stone/skin micro-texture), while chroma
/// runs across all scales to eliminate shadow color blotches completely.
func apply_post_denoise_rgba(
    _ in_rgba: MTLTexture,
    residual_sigma: Double,
    level: ExtraDenoiseLevel,
    is_bayer_rgba: Bool,
    cfa_2x2: [Int],
    color_factors: [Double] = [1.0, 1.0, 1.0],
    black_levels: [Int] = [0, 0, 0, 0]
) -> MTLTexture {
    guard level != .off, residual_sigma > 0.5 else {
        return in_rgba
    }

    let despeckle_passes = is_bayer_rgba ? [1] : [1, 2]
    var src = apply_impulse_despeckle_rgba(in_rgba, residual_sigma: residual_sigma, is_bayer_rgba: is_bayer_rgba, passes: despeckle_passes)

    // Compute white-balance gains normalized so Green = 1.0 (handles warm tungsten Blue amplification cleanly!)
    let cf_r = (color_factors.count >= 3 && color_factors[0] > 0.01) ? color_factors[0] : 1.0
    let cf_g = (color_factors.count >= 3 && color_factors[1] > 0.01) ? color_factors[1] : 1.0
    let cf_b = (color_factors.count >= 3 && color_factors[2] > 0.01) ? color_factors[2] : 1.0
    let wb_r = min(4.0, max(0.25, cf_g / cf_r))
    let wb_g = 1.0
    let wb_b = min(4.0, max(0.25, cf_g / cf_b))
    let wb_vec = SIMD4<Float32>(Float32(wb_r), Float32(wb_g), Float32(wb_b), 1.0)
    // Scale chroma sigma to match the white-balanced R-B noise variance
    let chroma_wb_scale = sqrt(0.5 * (wb_r * wb_r + wb_b * wb_b))

    let bl_vec: SIMD4<Float32>
    if is_bayer_rgba && black_levels.count >= 4 {
        bl_vec = SIMD4<Float32>(
            Float32(max(0, black_levels[0])),
            Float32(max(0, black_levels[1])),
            Float32(max(0, black_levels[2])),
            Float32(max(0, black_levels[3]))
        )
    } else {
        bl_vec = SIMD4<Float32>(0, 0, 0, 0)
    }

    let luma_mult: Double
    let chroma_mult: Double
    let passes: [Int]
    let max_luma_pass: Int  // Luminance smoothing stops after fine passes; coarse passes (4, 8, 16) are chroma-only!
    switch level {
    case .off:
        return src
    case .low:
        luma_mult = 0.48
        chroma_mult = 3.6 * chroma_wb_scale
        passes = [1, 2, 4, 8]
        max_luma_pass = 1
    case .medium:
        luma_mult = 0.80
        chroma_mult = 5.4 * chroma_wb_scale
        passes = [1, 2, 4, 8, 16]
        max_luma_pass = 2
    case .strong:
        luma_mult = 1.35
        chroma_mult = 7.5 * chroma_wb_scale
        passes = [1, 2, 4, 8, 16]
        max_luma_pass = 2
    }

    let c0 = Int32(cfa_2x2.count == 4 ? cfa_2x2[0] : 0)
    let c1 = Int32(cfa_2x2.count == 4 ? cfa_2x2[1] : 1)
    let c2 = Int32(cfa_2x2.count == 4 ? cfa_2x2[2] : 1)
    let c3 = Int32(cfa_2x2.count == 4 ? cfa_2x2[3] : 2)

    var dst = texture_like(src)
    dst.label = "Post Denoise PingPong"

    for (idx, step) in passes.enumerated() {
        let sig_y: Float32
        if idx < max_luma_pass {
            let decay_y = pow(0.45, Double(idx))
            sig_y = Float32(residual_sigma * luma_mult * decay_y)
        } else {
            sig_y = 0.0 // Coarse passes clean chroma blotches ONLY -> zero luminance blur!
        }
        let decay_c = pow(0.85, Double(idx))
        let sig_c = Float32(residual_sigma * chroma_mult * decay_c)

        let cmd = command_queue.makeCommandBuffer()!
        cmd.label = "Post Denoise Pass \(step)"
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(post_denoise_atrous_rgba_state)
        let grid = MTLSize(width: src.width, height: src.height, depth: 1)
        let tpg = get_threads_per_thread_group(post_denoise_atrous_rgba_state, grid)
        enc.setTexture(src, index: 0)
        enc.setTexture(dst, index: 1)
        enc.setBytes([Int32(step)], length: MemoryLayout<Int32>.stride, index: 0)
        enc.setBytes([sig_y], length: MemoryLayout<Float32>.stride, index: 1)
        enc.setBytes([sig_c], length: MemoryLayout<Float32>.stride, index: 2)
        enc.setBytes([Int32(is_bayer_rgba ? 1 : 0)], length: MemoryLayout<Int32>.stride, index: 3)
        enc.setBytes([c0], length: MemoryLayout<Int32>.stride, index: 4)
        enc.setBytes([c1], length: MemoryLayout<Int32>.stride, index: 5)
        enc.setBytes([c2], length: MemoryLayout<Int32>.stride, index: 6)
        enc.setBytes([c3], length: MemoryLayout<Int32>.stride, index: 7)
        var wb_v = wb_vec
        var bl_v = bl_vec
        enc.setBytes(&wb_v, length: MemoryLayout<SIMD4<Float32>>.stride, index: 8)
        enc.setBytes(&bl_v, length: MemoryLayout<SIMD4<Float32>>.stride, index: 9)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()

        swap(&src, &dst)
    }

    // Final cleanup pass after bilateral smoothing catches subtle residual cold/hot pinpoints
    src = apply_impulse_despeckle_rgba(src, residual_sigma: residual_sigma * 0.35, is_bayer_rgba: is_bayer_rgba, passes: despeckle_passes)

    return src
}

/// Applies noise-gated Richardson-Lucy optical deconvolution strictly on Luminance (Y)
/// to genuinely tighten edges and restore Zeiss optical acutance without halos or amplifying flat-area noise.
func apply_detail_sharpening_rgba(
    _ in_rgba: MTLTexture,
    residual_sigma: Double,
    level: SharpenLevel,
    is_bayer_rgba: Bool,
    cfa_2x2: [Int],
    black_level: Double = 0.0
) -> MTLTexture {
    guard level != .off else { return in_rgba }

    let iterations: Int
    let psf_sigma: Float32
    let damping: Float32
    let amount: Float32
    let noise_mult: Double

    // Bayer RGBA is half-res (each superpixel = 2 sensor pixels), Linear RGB Super-Res is full/2x res
    let base_psf: Float32 = is_bayer_rgba ? 0.78 : 1.05

    switch level {
    case .off: return in_rgba
    case .subtle:
        iterations = 4
        psf_sigma = base_psf * 0.95
        damping = 0.75
        amount = 0.75
        noise_mult = 1.0
    case .medium:
        iterations = 6
        psf_sigma = base_psf * 1.05
        damping = 0.85
        amount = 1.00
        noise_mult = 0.80
    case .crisp:
        iterations = 9
        psf_sigma = base_psf * 1.15
        damping = 0.92
        amount = 1.15
        noise_mult = 0.65
    }

    let w = in_rgba.width
    let h = in_rgba.height
    let luma_desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: w, height: h, mipmapped: false)
    luma_desc.usage = [.shaderRead, .shaderWrite]
    luma_desc.storageMode = .private

    let y_orig = device.makeTexture(descriptor: luma_desc)!
    var y_est  = device.makeTexture(descriptor: luma_desc)!
    var y_next = device.makeTexture(descriptor: luma_desc)!
    let y_conv = device.makeTexture(descriptor: luma_desc)!
    let ratio  = device.makeTexture(descriptor: luma_desc)!
    let corr   = device.makeTexture(descriptor: luma_desc)!

    let grid = MTLSize(width: w, height: h, depth: 1)
    let eff_bl = Float32(max(0.0, black_level))

    // 1. Extract linear luminance above black level
    do {
        let cmd = command_queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(rl_extract_luma_state)
        let tpg = get_threads_per_thread_group(rl_extract_luma_state, grid)
        enc.setTexture(in_rgba, index: 0)
        enc.setTexture(y_orig, index: 1)
        var bl = eff_bl
        var ib = Int32(is_bayer_rgba ? 1 : 0)
        enc.setBytes(&bl, length: MemoryLayout<Float32>.stride, index: 0)
        enc.setBytes(&ib, length: MemoryLayout<Int32>.stride, index: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }
    y_est = copy_texture(y_orig)

    // 2. Iterative regularized Richardson-Lucy deconvolution on GPU
    let noise_floor = Float32(max(1.5, residual_sigma * noise_mult))
    for _ in 0..<iterations {
        let cmd = command_queue.makeCommandBuffer()!
        cmd.label = "RL Deconvolution Iteration"
        let enc = cmd.makeComputeCommandEncoder()!

        // 2a. Convolve current estimate with optical PSF
        enc.setComputePipelineState(rl_gaussian_psf_state)
        let tpg_psf = get_threads_per_thread_group(rl_gaussian_psf_state, grid)
        enc.setTexture(y_est, index: 0)
        enc.setTexture(y_conv, index: 1)
        var ps = psf_sigma
        enc.setBytes(&ps, length: MemoryLayout<Float32>.stride, index: 0)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg_psf)

        // 2b. Compute ratio = y_orig / conv
        enc.setComputePipelineState(rl_compute_ratio_state)
        let tpg_r = get_threads_per_thread_group(rl_compute_ratio_state, grid)
        enc.setTexture(y_orig, index: 0)
        enc.setTexture(y_conv, index: 1)
        enc.setTexture(ratio, index: 2)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg_r)

        // 2c. Back-project ratio with symmetric PSF
        enc.setComputePipelineState(rl_gaussian_psf_state)
        enc.setTexture(ratio, index: 0)
        enc.setTexture(corr, index: 1)
        enc.setBytes(&ps, length: MemoryLayout<Float32>.stride, index: 0)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg_psf)

        // 2d. Noise-gated multiplicative update
        enc.setComputePipelineState(rl_update_estimate_state)
        let tpg_u = get_threads_per_thread_group(rl_update_estimate_state, grid)
        enc.setTexture(y_orig, index: 0)
        enc.setTexture(y_est, index: 1)
        enc.setTexture(corr, index: 2)
        enc.setTexture(y_next, index: 3)
        var nf = noise_floor
        var dp = damping
        enc.setBytes(&nf, length: MemoryLayout<Float32>.stride, index: 0)
        enc.setBytes(&dp, length: MemoryLayout<Float32>.stride, index: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg_u)

        enc.endEncoding()
        cmd.commit()
        swap(&y_est, &y_next)
    }

    // 3. Apply deconvolved luminance ratio back to RGB / Bayer RGBA
    let out_tex = texture_like(in_rgba)
    out_tex.label = "RL Deconvolved"
    do {
        let cmd = command_queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(rl_apply_luma_gain_state)
        let tpg = get_threads_per_thread_group(rl_apply_luma_gain_state, grid)
        enc.setTexture(in_rgba, index: 0)
        enc.setTexture(y_orig, index: 1)
        enc.setTexture(y_est, index: 2)
        enc.setTexture(out_tex, index: 3)
        var bl = eff_bl
        var amt = amount
        var ib = Int32(is_bayer_rgba ? 1 : 0)
        enc.setBytes(&bl, length: MemoryLayout<Float32>.stride, index: 0)
        enc.setBytes(&amt, length: MemoryLayout<Float32>.stride, index: 1)
        enc.setBytes(&ib, length: MemoryLayout<Int32>.stride, index: 2)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }

    return out_tex
}
