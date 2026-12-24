import Foundation
import Metal

let evaluate_rigid_transforms_state = create_pipeline(with_function_name: "evaluate_rigid_transforms", and_label: "Evaluate Rigid Transforms")
let derotate_bayer_texture_state    = create_pipeline(with_function_name: "derotate_bayer_texture",    and_label: "De-rotate Bayer Texture")

/// Estimates the global wrist-roll rotation angle (in degrees) between a reference pyramid
/// and a comparison float32 Bayer texture using coarse-to-fine GPU search.
/// Returns `0.0` if no significant rotation improves alignment.
func estimate_hand_rotation_degrees(
    ref_pyramid: [MTLTexture],
    comp_texture: MTLTexture,
    downscale_factor_array: [Int],
    black_level_mean: Double,
    color_factors3: [Double]
) -> Double {
    guard ref_pyramid.count >= 2 else { return 0.0 }

    // Build comparison pyramid on the same scales (up to level 2 or 3 where width ~300-800)
    let comp_pyramid = build_pyramid(comp_texture, downscale_factor_array, black_level_mean, color_factors3)

    // Pick coarse level (~250-500px on short edge) and medium level (~500-1000px on short edge)
    var coarse_idx = min(3, ref_pyramid.count - 1)
    while coarse_idx > 1 && min(ref_pyramid[coarse_idx].width, ref_pyramid[coarse_idx].height) < 160 {
        coarse_idx -= 1
    }
    let fine_idx = max(1, coarse_idx - 1)

    func run_search(
        ref_luma: MTLTexture,
        comp_luma: MTLTexture,
        search_xy: Int,
        shift_stride: Int,
        base_dx: Int,
        base_dy: Int,
        angle_start_deg: Double,
        angle_step_deg: Double,
        n_angles: Int
    ) -> (dx: Int, dy: Int, angle_deg: Double, loss: Float, zero_angle_loss: Float) {
        let n_xy = 2 * search_xy + 1
        let total = n_xy * n_xy * n_angles
        let loss_buf = device.makeBuffer(length: total * MemoryLayout<Float32>.size, options: .storageModeShared)!

        let cmd = command_queue.makeCommandBuffer()!
        cmd.label = "Rigid Rotation Search"
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(evaluate_rigid_transforms_state)
        let grid = MTLSize(width: n_xy, height: n_xy, depth: n_angles)
        let tpg = get_threads_per_thread_group(evaluate_rigid_transforms_state, grid)

        enc.setTexture(ref_luma, index: 0)
        enc.setTexture(comp_luma, index: 1)
        enc.setBuffer(loss_buf, offset: 0, index: 0)
        enc.setBytes([Int32(search_xy)], length: MemoryLayout<Int32>.stride, index: 1)
        enc.setBytes([Int32(shift_stride)], length: MemoryLayout<Int32>.stride, index: 2)
        enc.setBytes([Int32(base_dx)], length: MemoryLayout<Int32>.stride, index: 3)
        enc.setBytes([Int32(base_dy)], length: MemoryLayout<Int32>.stride, index: 4)
        enc.setBytes([Float32(angle_start_deg * .pi / 180.0)], length: MemoryLayout<Float32>.stride, index: 5)
        enc.setBytes([Float32(angle_step_deg * .pi / 180.0)], length: MemoryLayout<Float32>.stride, index: 6)
        enc.setBytes([Int32(n_angles)], length: MemoryLayout<Int32>.stride, index: 7)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let ptr = loss_buf.contents().bindMemory(to: Float32.self, capacity: total)
        var best_loss: Float = 1e30
        var best_dx = base_dx
        var best_dy = base_dy
        var best_angle = 0.0
        var zero_loss: Float = 1e30

        for a in 0..<n_angles {
            let ang = angle_start_deg + Double(a) * angle_step_deg
            let is_zero = abs(ang) < 1e-4
            for iy in 0..<n_xy {
                for ix in 0..<n_xy {
                    let idx = (a * n_xy + iy) * n_xy + ix
                    let v = ptr[idx]
                    if is_zero && v < zero_loss {
                        zero_loss = v
                    }
                    if v < best_loss {
                        best_loss = v
                        best_dx = base_dx + (ix - search_xy) * shift_stride
                        best_dy = base_dy + (iy - search_xy) * shift_stride
                        best_angle = ang
                    }
                }
            }
        }
        return (best_dx, best_dy, best_angle, best_loss, zero_loss)
    }

    // Stage 1: Coarse translation at angle = 0 (covers large handheld drift)
    let s1 = run_search(
        ref_luma: ref_pyramid[coarse_idx],
        comp_luma: comp_pyramid[coarse_idx],
        search_xy: 12,
        shift_stride: 2,
        base_dx: 0,
        base_dy: 0,
        angle_start_deg: 0.0,
        angle_step_deg: 0.0,
        n_angles: 1
    )

    // Stage 2: Joint rotation [-2.4 .. +2.4 deg] + translation refinement on coarse level
    let s2 = run_search(
        ref_luma: ref_pyramid[coarse_idx],
        comp_luma: comp_pyramid[coarse_idx],
        search_xy: 3,
        shift_stride: 1,
        base_dx: s1.dx,
        base_dy: s1.dy,
        angle_start_deg: -2.4,
        angle_step_deg: 0.2,
        n_angles: 25
    )

    // Stage 3: Fine angle refinement on higher-res layer (step 0.05 deg)
    let scale_ratio = (coarse_idx > fine_idx) ? downscale_factor_array[coarse_idx] : 1
    let s3 = run_search(
        ref_luma: ref_pyramid[fine_idx],
        comp_luma: comp_pyramid[fine_idx],
        search_xy: 2,
        shift_stride: 1,
        base_dx: s2.dx * scale_ratio,
        base_dy: s2.dy * scale_ratio,
        angle_start_deg: s2.angle_deg - 0.25,
        angle_step_deg: 0.05,
        n_angles: 11
    )

    // Also compute exact zero-angle best loss at fine level for apples-to-apples gate check
    let s3_zero = run_search(
        ref_luma: ref_pyramid[fine_idx],
        comp_luma: comp_pyramid[fine_idx],
        search_xy: 2,
        shift_stride: 1,
        base_dx: s1.dx * scale_ratio,
        base_dy: s1.dy * scale_ratio,
        angle_start_deg: 0.0,
        angle_step_deg: 0.0,
        n_angles: 1
    )

    // Only apply de-rotation if rotation is meaningful (>= 0.12 deg) and genuinely lowers L1 loss
    if abs(s3.angle_deg) >= 0.12 && s3.loss < s3_zero.loss * 0.985 {
        return s3.angle_deg
    }
    return 0.0
}

/// Applies Bayer-safe same-color-plane bicubic de-rotation around the image center.
func derotate_bayer_texture(_ in_texture: MTLTexture, angle_degrees: Double) -> MTLTexture {
    if abs(angle_degrees) < 0.05 {
        return in_texture
    }
    let out_texture = texture_like(in_texture)
    out_texture.label = "\(in_texture.label?.components(separatedBy: ":")[0] ?? "frame"): derotated"

    let rad = Float32(angle_degrees * .pi / 180.0)
    let cos_t = cos(rad)
    let sin_t = sin(rad)

    let cmd = command_queue.makeCommandBuffer()!
    cmd.label = "Derotate Bayer Texture"
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(derotate_bayer_texture_state)
    let grid = MTLSize(width: in_texture.width, height: in_texture.height, depth: 1)
    let tpg = get_threads_per_thread_group(derotate_bayer_texture_state, grid)
    enc.setTexture(in_texture, index: 0)
    enc.setTexture(out_texture, index: 1)
    enc.setBytes([cos_t], length: MemoryLayout<Float32>.stride, index: 0)
    enc.setBytes([sin_t], length: MemoryLayout<Float32>.stride, index: 1)
    enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
    enc.endEncoding()
    cmd.commit()

    return out_texture
}
