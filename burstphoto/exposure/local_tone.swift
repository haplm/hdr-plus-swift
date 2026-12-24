import Foundation
import Metal

let extract_luma_rgba_state             = create_pipeline(with_function_name: "extract_luma_rgba",             and_label: "Extract Luma RGBA")
let smooth_base_luma_atrous_state       = create_pipeline(with_function_name: "smooth_base_luma_atrous",       and_label: "Smooth Base Luma (À-Trous)")
let apply_local_shadow_lift_rgba_state  = create_pipeline(with_function_name: "apply_local_shadow_lift_rgba",  and_label: "Apply Local Shadow Lift")

enum LocalShadowMode: String, CaseIterable {
    case off = "Off"
    case subtle = "Subtle"
    case medium = "Medium"
    case nightSight = "Night Sight"
}

/// Applies halo-free, highlight-safe local shadow recovery in linear RAW space on a 4-channel RGBA texture.
func apply_local_shadow_recovery(
    _ rgba_tex: MTLTexture,
    black_level: Double,
    white_level: Double,
    mode: LocalShadowMode,
    is_bayer_rgba: Bool
) {
    guard mode != .off else { return }

    let boost: Float32
    switch mode {
    case .off: return
    case .subtle: boost = 0.85       // up to ~+0.9 EV in deep shadows
    case .medium: boost = 1.85       // up to ~+1.5 EV in deep shadows
    case .nightSight: boost = 3.20   // up to ~+2.1 EV in deep shadows
    }

    let eff_black = Float32(max(0.0, black_level))
    let eff_white = Float32(white_level > 1.0 ? white_level : 16383.0)

    let luma_desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: rgba_tex.width, height: rgba_tex.height, mipmapped: false)
    luma_desc.usage = [.shaderRead, .shaderWrite]
    luma_desc.storageMode = .private
    var luma_a = device.makeTexture(descriptor: luma_desc)!
    var luma_b = device.makeTexture(descriptor: luma_desc)!

    let grid = MTLSize(width: rgba_tex.width, height: rgba_tex.height, depth: 1)

    // 1. Extract normalized linear luminance
    do {
        let cmd = command_queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(extract_luma_rgba_state)
        let tpg = get_threads_per_thread_group(extract_luma_rgba_state, grid)
        enc.setTexture(rgba_tex, index: 0)
        enc.setTexture(luma_a, index: 1)
        enc.setBytes([eff_black], length: MemoryLayout<Float32>.stride, index: 0)
        enc.setBytes([eff_white], length: MemoryLayout<Float32>.stride, index: 1)
        enc.setBytes([Int32(is_bayer_rgba ? 1 : 0)], length: MemoryLayout<Int32>.stride, index: 2)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }

    // 2. Multi-scale edge-preserving bilateral smooth (receptive field ~128px, stops cleanly at lamps!)
    for step in [1, 2, 4, 8, 16, 32] {
        let cmd = command_queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(smooth_base_luma_atrous_state)
        let tpg = get_threads_per_thread_group(smooth_base_luma_atrous_state, grid)
        enc.setTexture(luma_a, index: 0)
        enc.setTexture(luma_b, index: 1)
        enc.setBytes([Int32(step)], length: MemoryLayout<Int32>.stride, index: 0)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
        swap(&luma_a, &luma_b)
    }

    // 3. Lift shadows locally while protecting highlights
    do {
        let cmd = command_queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(apply_local_shadow_lift_rgba_state)
        let tpg = get_threads_per_thread_group(apply_local_shadow_lift_rgba_state, grid)
        enc.setTexture(rgba_tex, index: 0)
        enc.setTexture(luma_a, index: 1)
        enc.setBytes([eff_black], length: MemoryLayout<Float32>.stride, index: 0)
        enc.setBytes([eff_white], length: MemoryLayout<Float32>.stride, index: 1)
        enc.setBytes([boost], length: MemoryLayout<Float32>.stride, index: 2)
        enc.setBytes([Int32(is_bayer_rgba ? 1 : 0)], length: MemoryLayout<Int32>.stride, index: 3)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
    }
}
