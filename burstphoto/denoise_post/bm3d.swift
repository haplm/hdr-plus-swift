import Foundation
import Metal

let rgba_to_wb_ycocg_state         = create_pipeline(with_function_name: "rgba_to_wb_ycocg",         and_label: "RGBA to WB YCoCg")
let wb_ycocg_to_rgba_state         = create_pipeline(with_function_name: "wb_ycocg_to_rgba",         and_label: "WB YCoCg to RGBA")
let bm3d_collaborative_luma_state  = create_pipeline(with_function_name: "bm3d_collaborative_luma",  and_label: "BM3D 3D Collaborative Luma")

/// Runs full v3 SOTA Non-AI post-merge denoising:
/// 1. Hot/cold impulse pixel despeckle
/// 2. Optional Generalized Anscombe VST (stabilizes Poisson-Gaussian noise across shadows & highlights!)
/// 3. BM3D 3D Collaborative Non-Local Patch Wiener Filter on WB Luminance Y (preserves micro-texture!)
/// 4. WB-Aware Multi-Scale Chroma-Only À-Trous (`step = 1, 2, 4, 8, 16`) (eliminates tungsten blue blotches!)
/// 5. Exact Inverse Anscombe VST + final subtle impulse cleanup
func apply_bm3d_post_denoise_rgba(
    _ in_rgba: MTLTexture,
    residual_sigma: Double,
    level: ExtraDenoiseLevel,
    is_bayer_rgba: Bool,
    cfa_2x2: [Int],
    color_factors: [Double],
    black_levels: [Int],
    white_level: Double,
    use_anscombe: Bool = true
) -> MTLTexture {
    guard level != .off, residual_sigma > 0.5 else {
        return in_rgba
    }

    let despeckle_passes = is_bayer_rgba ? [1] : [1, 2]
    var work = apply_impulse_despeckle_rgba(in_rgba, residual_sigma: residual_sigma, is_bayer_rgba: is_bayer_rgba, passes: despeckle_passes)

    let bl_mean = is_bayer_rgba ? (Double(black_levels.reduce(0, +)) / Double(max(1, black_levels.count))) : 0.0
    var active_model: SensorNoiseModel? = nil
    var eff_sigma = residual_sigma
    var eff_black_levels = is_bayer_rgba ? black_levels : [0, 0, 0, 0]

    // Optional Generalized Anscombe Variance-Stabilizing Transform
    if use_anscombe {
        let model = estimate_poisson_gaussian_model(work, black_level: max(0.0, bl_mean), white_level: white_level)
        if model.gain > 0.05 && model.readVar > 0.5 {
            work = apply_anscombe_forward(work, model: model, black_levels: eff_black_levels, is_bayer_rgba: is_bayer_rgba)
            active_model = model
            eff_sigma = 1.0 // Unit noise variance everywhere after Anscombe VST!
            eff_black_levels = [0, 0, 0, 0]
            print(String(format: "BM3D + Anscombe VST: gain=%.2f, read_sd=%.1f ADU -> unit variance σ=1.0", model.gain, sqrt(model.readVar)))
        }
    }

    let cf_r = (color_factors.count >= 3 && color_factors[0] > 0.01) ? color_factors[0] : 1.0
    let cf_g = (color_factors.count >= 3 && color_factors[1] > 0.01) ? color_factors[1] : 1.0
    let cf_b = (color_factors.count >= 3 && color_factors[2] > 0.01) ? color_factors[2] : 1.0
    let wb_r = active_model != nil ? 1.0 : min(4.0, max(0.25, cf_g / cf_r))
    let wb_g = 1.0
    let wb_b = active_model != nil ? 1.0 : min(4.0, max(0.25, cf_g / cf_b))
    var wb_vec = SIMD4<Float32>(Float32(wb_r), Float32(wb_g), Float32(wb_b), 1.0)
    var bl_vec = is_bayer_rgba && eff_black_levels.count >= 4
        ? SIMD4<Float32>(Float32(max(0, eff_black_levels[0])), Float32(max(0, eff_black_levels[1])), Float32(max(0, eff_black_levels[2])), Float32(max(0, eff_black_levels[3])))
        : SIMD4<Float32>(0, 0, 0, 0)
    var cfa_vec = SIMD4<Int32>(
        Int32(cfa_2x2.count == 4 ? cfa_2x2[0] : 0),
        Int32(cfa_2x2.count == 4 ? cfa_2x2[1] : 1),
        Int32(cfa_2x2.count == 4 ? cfa_2x2[2] : 1),
        Int32(cfa_2x2.count == 4 ? cfa_2x2[3] : 2)
    )
    var ib = Int32(is_bayer_rgba ? 1 : 0)

    let grid = MTLSize(width: work.width, height: work.height, depth: 1)
    let ycc_in = texture_like(work)
    let ycc_bm3d = texture_like(work)

    // 1. Convert RGBA -> White-Balanced YCoCg
    do {
        let cmd = command_queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(rgba_to_wb_ycocg_state)
        let tpg = get_threads_per_thread_group(rgba_to_wb_ycocg_state, grid)
        enc.setTexture(work, index: 0)
        enc.setTexture(ycc_in, index: 1)
        enc.setBytes(&ib, length: MemoryLayout<Int32>.stride, index: 0)
        enc.setBytes(&cfa_vec, length: MemoryLayout<SIMD4<Int32>>.stride, index: 1)
        enc.setBytes(&wb_vec, length: MemoryLayout<SIMD4<Float32>>.stride, index: 2)
        enc.setBytes(&bl_vec, length: MemoryLayout<SIMD4<Float32>>.stride, index: 3)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }

    // 2. BM3D 3D Collaborative Patch Wiener Filter on Luminance Y
    let shrink_mult: Float32
    switch level {
    case .off: return in_rgba
    case .low: shrink_mult = 0.85
    case .medium: shrink_mult = 1.65
    case .strong: shrink_mult = 2.85
    }
    do {
        let cmd = command_queue.makeCommandBuffer()!
        cmd.label = "BM3D 3D Collaborative Luma"
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(bm3d_collaborative_luma_state)
        let tpg = get_threads_per_thread_group(bm3d_collaborative_luma_state, grid)
        enc.setTexture(ycc_in, index: 0)
        enc.setTexture(ycc_bm3d, index: 1)
        var sig = Float32(eff_sigma)
        var sm = shrink_mult
        enc.setBytes(&sig, length: MemoryLayout<Float32>.stride, index: 0)
        enc.setBytes(&sm, length: MemoryLayout<Float32>.stride, index: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }

    // 3. Convert back YCoCg -> RGBA
    var result_rgba = texture_like(work)
    do {
        let cmd = command_queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(wb_ycocg_to_rgba_state)
        let tpg = get_threads_per_thread_group(wb_ycocg_to_rgba_state, grid)
        enc.setTexture(ycc_bm3d, index: 0)
        enc.setTexture(result_rgba, index: 1)
        enc.setBytes(&ib, length: MemoryLayout<Int32>.stride, index: 0)
        enc.setBytes(&cfa_vec, length: MemoryLayout<SIMD4<Int32>>.stride, index: 1)
        enc.setBytes(&wb_vec, length: MemoryLayout<SIMD4<Float32>>.stride, index: 2)
        enc.setBytes(&bl_vec, length: MemoryLayout<SIMD4<Float32>>.stride, index: 3)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }

    // 4. Inverse Anscombe VST back to exact linear RAW space
    if let model = active_model {
        result_rgba = apply_anscombe_inverse(result_rgba, model: model, black_levels: is_bayer_rgba ? black_levels : [0, 0, 0, 0], is_bayer_rgba: is_bayer_rgba)
    }

    // 5. WB-Aware Chroma-Only Multi-Scale Blotch Cleaner (passes 1, 2, 4, 8, 16; ZERO luminance blur!)
    result_rgba = apply_chroma_only_clean_rgba(
        result_rgba,
        residual_sigma: residual_sigma,
        level: level,
        is_bayer_rgba: is_bayer_rgba,
        cfa_2x2: cfa_2x2,
        color_factors: color_factors,
        black_levels: black_levels
    )

    // 6. Final subtle impulse cleanup
    result_rgba = apply_impulse_despeckle_rgba(result_rgba, residual_sigma: residual_sigma * 0.35, is_bayer_rgba: is_bayer_rgba, passes: despeckle_passes)
    return result_rgba
}

/// Runs WB-aware multi-scale Chroma-Only À-Trous filtering (sigma_luma = 0 on EVERY pass!)
/// so BM3D luminance micro-texture is 100% untouched while tungsten blue/yellow blotches vanish completely.
func apply_chroma_only_clean_rgba(
    _ in_rgba: MTLTexture,
    residual_sigma: Double,
    level: ExtraDenoiseLevel,
    is_bayer_rgba: Bool,
    cfa_2x2: [Int],
    color_factors: [Double],
    black_levels: [Int]
) -> MTLTexture {
    guard level != .off, residual_sigma > 0.5 else { return in_rgba }

    let cf_r = (color_factors.count >= 3 && color_factors[0] > 0.01) ? color_factors[0] : 1.0
    let cf_g = (color_factors.count >= 3 && color_factors[1] > 0.01) ? color_factors[1] : 1.0
    let cf_b = (color_factors.count >= 3 && color_factors[2] > 0.01) ? color_factors[2] : 1.0
    let wb_r = min(4.0, max(0.25, cf_g / cf_r))
    let wb_b = min(4.0, max(0.25, cf_g / cf_b))
    var wb_vec = SIMD4<Float32>(Float32(wb_r), 1.0, Float32(wb_b), 1.0)
    let chroma_wb_scale = sqrt(0.5 * (wb_r * wb_r + wb_b * wb_b))

    var bl_vec = is_bayer_rgba && black_levels.count >= 4
        ? SIMD4<Float32>(Float32(max(0, black_levels[0])), Float32(max(0, black_levels[1])), Float32(max(0, black_levels[2])), Float32(max(0, black_levels[3])))
        : SIMD4<Float32>(0, 0, 0, 0)

    let chroma_mult: Double
    let passes: [Int]
    switch level {
    case .off: return in_rgba
    case .low:    chroma_mult = 3.6 * chroma_wb_scale; passes = [1, 2, 4, 8]
    case .medium: chroma_mult = 5.4 * chroma_wb_scale; passes = [1, 2, 4, 8, 16]
    case .strong: chroma_mult = 7.5 * chroma_wb_scale; passes = [1, 2, 4, 8, 16]
    }

    let c0 = Int32(cfa_2x2.count == 4 ? cfa_2x2[0] : 0)
    let c1 = Int32(cfa_2x2.count == 4 ? cfa_2x2[1] : 1)
    let c2 = Int32(cfa_2x2.count == 4 ? cfa_2x2[2] : 1)
    let c3 = Int32(cfa_2x2.count == 4 ? cfa_2x2[3] : 2)

    var src = in_rgba
    var dst = texture_like(in_rgba)
    for (idx, step) in passes.enumerated() {
        var sig_y: Float32 = 0.0 // STRICTLY CHROMA-ONLY!
        var sig_c = Float32(residual_sigma * chroma_mult * pow(0.85, Double(idx)))
        var st = Int32(step)
        var ib = Int32(is_bayer_rgba ? 1 : 0)
        var k0 = c0, k1 = c1, k2 = c2, k3 = c3

        let cmd = command_queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(post_denoise_atrous_rgba_state)
        let grid = MTLSize(width: src.width, height: src.height, depth: 1)
        let tpg = get_threads_per_thread_group(post_denoise_atrous_rgba_state, grid)
        enc.setTexture(src, index: 0)
        enc.setTexture(dst, index: 1)
        enc.setBytes(&st,    length: MemoryLayout<Int32>.stride, index: 0)
        enc.setBytes(&sig_y, length: MemoryLayout<Float32>.stride, index: 1)
        enc.setBytes(&sig_c, length: MemoryLayout<Float32>.stride, index: 2)
        enc.setBytes(&ib,    length: MemoryLayout<Int32>.stride, index: 3)
        enc.setBytes(&k0,    length: MemoryLayout<Int32>.stride, index: 4)
        enc.setBytes(&k1,    length: MemoryLayout<Int32>.stride, index: 5)
        enc.setBytes(&k2,    length: MemoryLayout<Int32>.stride, index: 6)
        enc.setBytes(&k3,    length: MemoryLayout<Int32>.stride, index: 7)
        enc.setBytes(&wb_vec, length: MemoryLayout<SIMD4<Float32>>.stride, index: 8)
        enc.setBytes(&bl_vec, length: MemoryLayout<SIMD4<Float32>>.stride, index: 9)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
        swap(&src, &dst)
    }
    return src
}
