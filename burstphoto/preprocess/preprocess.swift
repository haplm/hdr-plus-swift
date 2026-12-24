import Foundation
import Metal

let compute_row_banding_bias_state       = create_pipeline(with_function_name: "compute_row_banding_bias",       and_label: "Compute Row Banding Bias")
let apply_row_banding_correction_state   = create_pipeline(with_function_name: "apply_row_banding_correction",   and_label: "Apply Row Banding Correction")
let reconstruct_highlights_rgba_state    = create_pipeline(with_function_name: "reconstruct_highlights_rgba",    and_label: "Guided Highlight Reconstruction")
let anscombe_forward_rgba_state          = create_pipeline(with_function_name: "anscombe_forward_rgba",          and_label: "Anscombe Forward VST")
let anscombe_inverse_rgba_state          = create_pipeline(with_function_name: "anscombe_inverse_rgba",          and_label: "Anscombe Inverse VST")
let estimate_tile_mean_var_state         = create_pipeline(with_function_name: "estimate_tile_mean_var",         and_label: "Estimate Tile Mean & Variance")

struct SensorNoiseModel {
    let gain: Double      // shot noise gain g (ADU / photon)
    let readVar: Double   // read noise variance (ADU^2)
    let baseSigma: Double // median shadow noise sigma (ADU)
}

/// Suppresses horizontal read-amplifier shadow banding (FPN) on a float32 Bayer texture.
func suppress_row_banding(_ bayer_tex: MTLTexture, black_level: Double, white_level: Double, strength: Double = 0.85) {
    let h = bayer_tex.height
    guard h > 16 else { return }
    let bias_buf = device.makeBuffer(length: h * MemoryLayout<Float32>.size, options: .storageModeShared)!
    let bl = Float32(max(0.0, black_level))
    let range = max(1023.0, white_level - max(0.0, black_level))
    let shadow_lim = Float32(max(0.0, black_level) + 0.25 * range)
    let str = Float32(strength)

    let cmd = command_queue.makeCommandBuffer()!
    cmd.label = "Row Banding Suppression"
    let enc = cmd.makeComputeCommandEncoder()!

    enc.setComputePipelineState(compute_row_banding_bias_state)
    let grid1 = MTLSize(width: h, height: 1, depth: 1)
    let tpg1 = MTLSize(width: min(h, compute_row_banding_bias_state.threadExecutionWidth), height: 1, depth: 1)
    enc.setTexture(bayer_tex, index: 0)
    enc.setBuffer(bias_buf, offset: 0, index: 0)
    var sl = shadow_lim
    var blv = bl
    enc.setBytes(&sl, length: MemoryLayout<Float32>.stride, index: 1)
    enc.setBytes(&blv, length: MemoryLayout<Float32>.stride, index: 2)
    enc.dispatchThreads(grid1, threadsPerThreadgroup: tpg1)

    enc.setComputePipelineState(apply_row_banding_correction_state)
    let grid2 = MTLSize(width: bayer_tex.width, height: bayer_tex.height, depth: 1)
    let tpg2 = get_threads_per_thread_group(apply_row_banding_correction_state, grid2)
    enc.setTexture(bayer_tex, index: 0)
    enc.setBuffer(bias_buf, offset: 0, index: 0)
    var st = str
    enc.setBytes(&sl, length: MemoryLayout<Float32>.stride, index: 1)
    enc.setBytes(&blv, length: MemoryLayout<Float32>.stride, index: 2)
    enc.setBytes(&st, length: MemoryLayout<Float32>.stride, index: 3)
    enc.dispatchThreads(grid2, threadsPerThreadgroup: tpg2)

    enc.endEncoding()
    cmd.commit()
}

/// Guided Highlight Reconstruction for clipped lamps/skies on packed Bayer RGBA or Linear RGB RGBA.
func apply_guided_highlight_reconstruction(
    _ in_rgba: MTLTexture,
    white_level: Double,
    black_levels: [Int],
    color_factors: [Double],
    is_bayer_rgba: Bool,
    cfa_2x2: [Int]
) -> MTLTexture {
    guard white_level > 100.0 else { return in_rgba }
    let out_tex = texture_like(in_rgba)
    out_tex.label = "Highlight Reconstructed"

    let cf_r = (color_factors.count >= 3 && color_factors[0] > 0.01) ? color_factors[0] : 1.0
    let cf_g = (color_factors.count >= 3 && color_factors[1] > 0.01) ? color_factors[1] : 1.0
    let cf_b = (color_factors.count >= 3 && color_factors[2] > 0.01) ? color_factors[2] : 1.0
    var wb_vec = SIMD4<Float32>(Float32(min(4.0, max(0.25, cf_g / cf_r))), 1.0, Float32(min(4.0, max(0.25, cf_g / cf_b))), 1.0)
    var bl_vec = is_bayer_rgba && black_levels.count >= 4
        ? SIMD4<Float32>(Float32(max(0, black_levels[0])), Float32(max(0, black_levels[1])), Float32(max(0, black_levels[2])), Float32(max(0, black_levels[3])))
        : SIMD4<Float32>(0, 0, 0, 0)
    var cfa_vec = SIMD4<Int32>(
        Int32(cfa_2x2.count == 4 ? cfa_2x2[0] : 0),
        Int32(cfa_2x2.count == 4 ? cfa_2x2[1] : 1),
        Int32(cfa_2x2.count == 4 ? cfa_2x2[2] : 1),
        Int32(cfa_2x2.count == 4 ? cfa_2x2[3] : 2)
    )
    var wl = Float32(white_level)
    var ib = Int32(is_bayer_rgba ? 1 : 0)

    let cmd = command_queue.makeCommandBuffer()!
    cmd.label = "Guided Highlight Reconstruction"
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(reconstruct_highlights_rgba_state)
    let grid = MTLSize(width: in_rgba.width, height: in_rgba.height, depth: 1)
    let tpg = get_threads_per_thread_group(reconstruct_highlights_rgba_state, grid)
    enc.setTexture(in_rgba, index: 0)
    enc.setTexture(out_tex, index: 1)
    enc.setBytes(&wl, length: MemoryLayout<Float32>.stride, index: 0)
    enc.setBytes(&bl_vec, length: MemoryLayout<SIMD4<Float32>>.stride, index: 1)
    enc.setBytes(&wb_vec, length: MemoryLayout<SIMD4<Float32>>.stride, index: 2)
    enc.setBytes(&ib, length: MemoryLayout<Int32>.stride, index: 3)
    enc.setBytes(&cfa_vec, length: MemoryLayout<SIMD4<Int32>>.stride, index: 4)
    enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
    enc.endEncoding()
    cmd.commit()

    return out_tex
}

/// Estimates the exact Poisson-Gaussian noise model `var(I) = gain * I + read_var` from tile (mean, var) pairs.
func estimate_poisson_gaussian_model(_ ref_rgba: MTLTexture, black_level: Double, white_level: Double) -> SensorNoiseModel {
    let tile_size = 8
    let nx = max(1, ref_rgba.width / tile_size)
    let ny = max(1, ref_rgba.height / tile_size)

    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: nx, height: ny, mipmapped: false)
    desc.usage = [.shaderRead, .shaderWrite]
    desc.storageMode = .shared
    let mv_tex = device.makeTexture(descriptor: desc)!

    let cmd = command_queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(estimate_tile_mean_var_state)
    let grid = MTLSize(width: nx, height: ny, depth: 1)
    let tpg = get_threads_per_thread_group(estimate_tile_mean_var_state, grid)
    enc.setTexture(ref_rgba, index: 0)
    enc.setTexture(mv_tex, index: 1)
    var ts = Int32(tile_size)
    var bl = Float32(max(0.0, black_level))
    var wl = Float32(white_level > 0 ? white_level : 0)
    enc.setBytes(&ts, length: MemoryLayout<Int32>.stride, index: 0)
    enc.setBytes(&bl, length: MemoryLayout<Float32>.stride, index: 1)
    enc.setBytes(&wl, length: MemoryLayout<Float32>.stride, index: 2)
    enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()

    var raw = [SIMD4<Float32>](repeating: .zero, count: nx * ny)
    mv_tex.getBytes(&raw, bytesPerRow: nx * MemoryLayout<SIMD4<Float32>>.stride, from: MTLRegionMake2D(0, 0, nx, ny), mipmapLevel: 0)

    let valid = raw.filter { $0.z > 0.5 && $0.y > 0.25 && $0.x.isFinite && $0.y.isFinite }
    guard valid.count >= 20 else {
        return SensorNoiseModel(gain: 1.0, readVar: 16.0, baseSigma: 4.0)
    }

    // Bin valid tiles by brightness into 8 quantile bins; take 20th percentile variance in each bin
    // (robustly isolates smooth pure-noise tiles at every brightness level!)
    let sorted_by_mean = valid.sorted { $0.x < $1.x }
    let n_bins = 8
    var bx: [Double] = []
    var by: [Double] = []
    for b in 0..<n_bins {
        let lo = (b * sorted_by_mean.count) / n_bins
        let hi = ((b + 1) * sorted_by_mean.count) / n_bins
        if hi - lo < 4 { continue }
        let slice = Array(sorted_by_mean[lo..<hi])
        let mean_x = Double(slice[slice.count / 2].x)
        let vars = slice.map { Double($0.y) }.sorted()
        let q20_var = vars[min(vars.count - 1, Int(Double(vars.count) * 0.20))]
        bx.append(mean_x)
        by.append(q20_var)
    }

    guard bx.count >= 2 else {
        let med_var = valid.map { Double($0.y) }.sorted()[valid.count / 5]
        return SensorNoiseModel(gain: 0.5, readVar: max(1.0, med_var), baseSigma: sqrt(max(1.0, med_var)))
    }

    // Ordinary least squares on the robust quantile bins: var = gain * mean + read_var
    let mx = bx.reduce(0, +) / Double(bx.count)
    let my = by.reduce(0, +) / Double(by.count)
    var num = 0.0, den = 0.0
    for i in 0..<bx.count {
        num += (bx[i] - mx) * (by[i] - my)
        den += (bx[i] - mx) * (bx[i] - mx)
    }
    let gain = max(0.05, min(200.0, (den > 1e-6) ? (num / den) : 0.5))
    let readVar = max(1.0, my - gain * mx)
    let baseSigma = sqrt(max(1.0, by.first ?? readVar))
    return SensorNoiseModel(gain: gain, readVar: readVar, baseSigma: baseSigma)
}

func apply_anscombe_forward(_ in_rgba: MTLTexture, model: SensorNoiseModel, black_levels: [Int], is_bayer_rgba: Bool) -> MTLTexture {
    let out_tex = texture_like(in_rgba)
    out_tex.label = "Anscombe VST"
    var g = Float32(model.gain)
    var rv = Float32(model.readVar)
    var bl = is_bayer_rgba && black_levels.count >= 4
        ? SIMD4<Float32>(Float32(max(0, black_levels[0])), Float32(max(0, black_levels[1])), Float32(max(0, black_levels[2])), Float32(max(0, black_levels[3])))
        : SIMD4<Float32>(0, 0, 0, 0)
    var ib = Int32(is_bayer_rgba ? 1 : 0)

    let cmd = command_queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(anscombe_forward_rgba_state)
    let grid = MTLSize(width: in_rgba.width, height: in_rgba.height, depth: 1)
    let tpg = get_threads_per_thread_group(anscombe_forward_rgba_state, grid)
    enc.setTexture(in_rgba, index: 0)
    enc.setTexture(out_tex, index: 1)
    enc.setBytes(&g, length: MemoryLayout<Float32>.stride, index: 0)
    enc.setBytes(&rv, length: MemoryLayout<Float32>.stride, index: 1)
    enc.setBytes(&bl, length: MemoryLayout<SIMD4<Float32>>.stride, index: 2)
    enc.setBytes(&ib, length: MemoryLayout<Int32>.stride, index: 3)
    enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
    enc.endEncoding()
    cmd.commit()
    return out_tex
}

func apply_anscombe_inverse(_ in_rgba: MTLTexture, model: SensorNoiseModel, black_levels: [Int], is_bayer_rgba: Bool) -> MTLTexture {
    let out_tex = texture_like(in_rgba)
    out_tex.label = "Anscombe Inverse"
    var g = Float32(model.gain)
    var rv = Float32(model.readVar)
    var bl = is_bayer_rgba && black_levels.count >= 4
        ? SIMD4<Float32>(Float32(max(0, black_levels[0])), Float32(max(0, black_levels[1])), Float32(max(0, black_levels[2])), Float32(max(0, black_levels[3])))
        : SIMD4<Float32>(0, 0, 0, 0)
    var ib = Int32(is_bayer_rgba ? 1 : 0)

    let cmd = command_queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(anscombe_inverse_rgba_state)
    let grid = MTLSize(width: in_rgba.width, height: in_rgba.height, depth: 1)
    let tpg = get_threads_per_thread_group(anscombe_inverse_rgba_state, grid)
    enc.setTexture(in_rgba, index: 0)
    enc.setTexture(out_tex, index: 1)
    enc.setBytes(&g, length: MemoryLayout<Float32>.stride, index: 0)
    enc.setBytes(&rv, length: MemoryLayout<Float32>.stride, index: 1)
    enc.setBytes(&bl, length: MemoryLayout<SIMD4<Float32>>.stride, index: 2)
    enc.setBytes(&ib, length: MemoryLayout<Int32>.stride, index: 3)
    enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
    enc.endEncoding()
    cmd.commit()
    return out_tex
}
