import Foundation
import Metal

let llp_extract_perceptual_luma_state = create_pipeline(with_function_name: "llp_extract_perceptual_luma", and_label: "LLP Extract Perceptual Luma")
let llp_downsample_2x_state           = create_pipeline(with_function_name: "llp_downsample_2x",           and_label: "LLP Downsample 2x")
let llp_remap_image_state             = create_pipeline(with_function_name: "llp_remap_image",             and_label: "LLP Remap Image")
let llp_accumulate_laplacian_state    = create_pipeline(with_function_name: "llp_accumulate_laplacian",    and_label: "LLP Accumulate Laplacian")
let llp_collapse_level_state          = create_pipeline(with_function_name: "llp_collapse_level",          and_label: "LLP Collapse Level")
let llp_apply_tonemap_rgba_state      = create_pipeline(with_function_name: "llp_apply_tonemap_rgba",      and_label: "LLP Apply Tonemap RGBA")

private func make_r32_tex(width: Int, height: Int, label: String) -> MTLTexture {
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: max(1, width), height: max(1, height), mipmapped: false)
    desc.usage = [.shaderRead, .shaderWrite]
    desc.storageMode = .private
    let t = device.makeTexture(descriptor: desc)!
    t.label = label
    return t
}

private func build_gauss_pyramid(_ base: MTLTexture, levels: Int) -> [MTLTexture] {
    var pyr: [MTLTexture] = [base]
    for l in 1..<levels {
        let prev = pyr[l - 1]
        let nw = max(2, (prev.width + 1) / 2)
        let nh = max(2, (prev.height + 1) / 2)
        let dst = make_r32_tex(width: nw, height: nh, label: "LLP Gauss \(l)")

        let cmd = command_queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(llp_downsample_2x_state)
        let grid = MTLSize(width: nw, height: nh, depth: 1)
        let tpg = get_threads_per_thread_group(llp_downsample_2x_state, grid)
        enc.setTexture(prev, index: 0)
        enc.setTexture(dst, index: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()

        pyr.append(dst)
    }
    return pyr
}

/// Applies Fast Local Laplacian Pyramid Tone Mapping (Paris et al. 2011 / Aubry et al. 2014 —
/// the core halo-free dynamic range & clarity algorithm behind Google HDR+ and Adobe Project Indigo).
func apply_local_laplacian_tonemap(
    _ rgba_tex: MTLTexture,
    black_level: Double,
    white_level: Double,
    mode: LocalShadowMode,
    is_bayer_rgba: Bool
) {
    guard mode != .off else { return }

    let alpha_detail: Float32  // < 1 boosts crisp local clarity
    let beta_edge: Float32     // < 1 compresses global dynamic range (lifts shadows + tames bright lamps)
    let shadow_lift: Float32
    let sigma_r: Float32 = 0.28

    switch mode {
    case .off: return
    case .subtle:
        alpha_detail = 0.90
        beta_edge = 0.82
        shadow_lift = 0.15
    case .medium:
        alpha_detail = 0.82
        beta_edge = 0.68
        shadow_lift = 0.30
    case .nightSight:
        alpha_detail = 0.76
        beta_edge = 0.56
        shadow_lift = 0.48
    }

    let w = rgba_tex.width
    let h = rgba_tex.height
    let levels = 6
    let n_ref_levels = 8 // 8 discretized intensity levels -> ultra-smooth, halo-free reconstruction

    let eff_bl = Float32(max(0.0, black_level))
    let eff_wl = Float32(white_level > 1.0 ? white_level : 16383.0)

    // 1. Extract perceptual luminance in [0, 1]
    let orig_perc = make_r32_tex(width: w, height: h, label: "LLP Orig Perc")
    do {
        let cmd = command_queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(llp_extract_perceptual_luma_state)
        let grid = MTLSize(width: w, height: h, depth: 1)
        let tpg = get_threads_per_thread_group(llp_extract_perceptual_luma_state, grid)
        enc.setTexture(rgba_tex, index: 0)
        enc.setTexture(orig_perc, index: 1)
        var bl = eff_bl, wl = eff_wl, ib = Int32(is_bayer_rgba ? 1 : 0)
        enc.setBytes(&bl, length: MemoryLayout<Float32>.stride, index: 0)
        enc.setBytes(&wl, length: MemoryLayout<Float32>.stride, index: 1)
        enc.setBytes(&ib, length: MemoryLayout<Int32>.stride, index: 2)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }

    // 2. Build input Gaussian pyramid
    let in_gauss = build_gauss_pyramid(orig_perc, levels: levels)

    // 3. Allocate zeroed output Laplacian pyramid
    var out_lap: [MTLTexture] = []
    for l in 0..<levels {
        let t = make_r32_tex(width: in_gauss[l].width, height: in_gauss[l].height, label: "LLP Out Lap \(l)")
        fill_with_zeros(t)
        out_lap.append(t)
    }

    // 4. For each discretized reference level g_k in [0, 1], remap -> Gaussian pyramid -> accumulate Laplacian bands
    let remapped_base = make_r32_tex(width: w, height: h, label: "LLP Remapped")
    let inv_step = Float32(n_ref_levels - 1)

    for k in 0..<n_ref_levels {
        let g_ref = Float32(k) / Float32(n_ref_levels - 1)

        do {
            let cmd = command_queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(llp_remap_image_state)
            let grid = MTLSize(width: w, height: h, depth: 1)
            let tpg = get_threads_per_thread_group(llp_remap_image_state, grid)
            enc.setTexture(orig_perc, index: 0)
            enc.setTexture(remapped_base, index: 1)
            var gr = g_ref, sr = sigma_r, ad = alpha_detail, be = beta_edge
            enc.setBytes(&gr, length: MemoryLayout<Float32>.stride, index: 0)
            enc.setBytes(&sr, length: MemoryLayout<Float32>.stride, index: 1)
            enc.setBytes(&ad, length: MemoryLayout<Float32>.stride, index: 2)
            enc.setBytes(&be, length: MemoryLayout<Float32>.stride, index: 3)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
            enc.endEncoding()
            cmd.commit()
        }

        let remapped_pyr = build_gauss_pyramid(remapped_base, levels: levels)

        for l in 0..<levels {
            let cmd = command_queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(llp_accumulate_laplacian_state)
            let grid = MTLSize(width: out_lap[l].width, height: out_lap[l].height, depth: 1)
            let tpg = get_threads_per_thread_group(llp_accumulate_laplacian_state, grid)
            let is_res: Int32 = (l == levels - 1) ? 1 : 0
            enc.setTexture(in_gauss[l], index: 0)
            enc.setTexture(remapped_pyr[l], index: 1)
            enc.setTexture(remapped_pyr[min(l + 1, levels - 1)], index: 2)
            enc.setTexture(out_lap[l], index: 3)
            var gr = g_ref, isv = inv_step, ir = is_res
            enc.setBytes(&gr, length: MemoryLayout<Float32>.stride, index: 0)
            enc.setBytes(&isv, length: MemoryLayout<Float32>.stride, index: 1)
            enc.setBytes(&ir, length: MemoryLayout<Int32>.stride, index: 2)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
            enc.endEncoding()
            cmd.commit()
        }
    }

    // 5. Collapse output Laplacian pyramid from coarse to fine
    var cur_coarse = out_lap[levels - 1]
    for l in stride(from: levels - 2, through: 0, by: -1) {
        let out_fine = make_r32_tex(width: out_lap[l].width, height: out_lap[l].height, label: "LLP Collapsed \(l)")
        let cmd = command_queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(llp_collapse_level_state)
        let grid = MTLSize(width: out_fine.width, height: out_fine.height, depth: 1)
        let tpg = get_threads_per_thread_group(llp_collapse_level_state, grid)
        enc.setTexture(out_lap[l], index: 0)
        enc.setTexture(cur_coarse, index: 1)
        enc.setTexture(out_fine, index: 2)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
        cur_coarse = out_fine
    }

    // 6. Apply reconstructed tone map back to linear RAW RGBA texture
    do {
        let cmd = command_queue.makeCommandBuffer()!
        cmd.label = "LLP Apply Tonemap"
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(llp_apply_tonemap_rgba_state)
        let grid = MTLSize(width: w, height: h, depth: 1)
        let tpg = get_threads_per_thread_group(llp_apply_tonemap_rgba_state, grid)
        enc.setTexture(rgba_tex, index: 0)
        enc.setTexture(orig_perc, index: 1)
        enc.setTexture(cur_coarse, index: 2)
        var bl = eff_bl, wl = eff_wl, sl = shadow_lift, ib = Int32(is_bayer_rgba ? 1 : 0)
        enc.setBytes(&bl, length: MemoryLayout<Float32>.stride, index: 0)
        enc.setBytes(&wl, length: MemoryLayout<Float32>.stride, index: 1)
        enc.setBytes(&sl, length: MemoryLayout<Float32>.stride, index: 2)
        enc.setBytes(&ib, length: MemoryLayout<Int32>.stride, index: 3)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }
}
