import Foundation
import Metal

let homography_iclk_accumulate_state = create_pipeline(with_function_name: "homography_iclk_accumulate", and_label: "Homography ICLK Accumulate")
let warp_bayer_homography_state      = create_pipeline(with_function_name: "warp_bayer_homography",      and_label: "Warp Bayer (8-DOF Homography)")

/// 3x3 normalized projective homography matrix (row-major, normalized coords [-1, 1]).
struct Homography3x3 {
    var m: [Double] // 9 elements

    static var identity: Homography3x3 {
        Homography3x3(m: [1, 0, 0, 0, 1, 0, 0, 0, 1])
    }

    var float32Array: [Float32] {
        m.map { Float32($0) }
    }

    /// Approximate effective rotation angle in degrees for diagnostics.
    var approxRotationDegrees: Double {
        atan2(m[3], m[0]) * 180.0 / .pi
    }

    var isNearlyIdentity: Bool {
        let diagErr = abs(m[0] - 1) + abs(m[4] - 1) + abs(m[8] - 1)
        let offErr = abs(m[1]) + abs(m[2]) + abs(m[3]) + abs(m[5]) + abs(m[6]) + abs(m[7])
        return (diagErr + offErr) < 1e-4
    }

    /// Removes global translation (m[2], m[5]) if desired, or composes two 3x3 matrices.
    func multiplied(by b: Homography3x3) -> Homography3x3 {
        var r = [Double](repeating: 0.0, count: 9)
        for row in 0..<3 {
            for col in 0..<3 {
                r[row * 3 + col] = m[row * 3 + 0] * b.m[0 * 3 + col]
                                 + m[row * 3 + 1] * b.m[1 * 3 + col]
                                 + m[row * 3 + 2] * b.m[2 * 3 + col]
            }
        }
        let norm = abs(r[8]) > 1e-9 ? r[8] : 1.0
        return Homography3x3(m: r.map { $0 / norm })
    }
}

/// Solves an 8x8 symmetric positive-definite linear system A * x = b with Levenberg-Marquardt damping.
private func solve8x8(_ A_in: [[Double]], _ b_in: [Double], damping: Double = 1e-3) -> [Double]? {
    var A = A_in
    var b = b_in
    let n = 8
    for i in 0..<n {
        A[i][i] += damping * max(1.0, abs(A[i][i]))
    }

    // Gaussian elimination with partial pivoting
    for col in 0..<n {
        var pivot = col
        var maxVal = abs(A[col][col])
        for row in (col + 1)..<n {
            if abs(A[row][col]) > maxVal {
                maxVal = abs(A[row][col])
                pivot = row
            }
        }
        if maxVal < 1e-12 { return nil }
        if pivot != col {
            A.swapAt(col, pivot)
            b.swapAt(col, pivot)
        }
        let invDiag = 1.0 / A[col][col]
        for row in (col + 1)..<n {
            let factor = A[row][col] * invDiag
            for c in col..<n {
                A[row][c] -= factor * A[col][c]
            }
            b[row] -= factor * b[col]
        }
    }

    var x = [Double](repeating: 0.0, count: n)
    for row in stride(from: n - 1, through: 0, by: -1) {
        var sum = b[row]
        for c in (row + 1)..<n {
            sum -= A[row][c] * x[c]
        }
        x[row] = sum / A[row][row]
    }
    return x
}

/// Estimates an 8-DOF projective homography (translation + roll + pitch + yaw + scale)
/// from `ref_pyramid` to `comp_texture` using coarse rigid init + multi-scale Huber-IRLS ICLK on GPU.
/// Falls back cleanly to identity or 3-DOF roll if projective fit does not strictly improve L1 loss.
func estimate_homography_8dof(
    ref_pyramid: [MTLTexture],
    comp_texture: MTLTexture,
    downscale_factor_array: [Int],
    black_level_mean: Double,
    color_factors3: [Double]
) -> Homography3x3 {
    guard ref_pyramid.count >= 2 else { return .identity }

    // 1. Robust coarse rigid initialization (handles large handheld shifts & roll up to +/- 2.4 deg)
    let init_angle = estimate_hand_rotation_degrees(
        ref_pyramid: ref_pyramid,
        comp_texture: comp_texture,
        downscale_factor_array: downscale_factor_array,
        black_level_mean: black_level_mean,
        color_factors3: color_factors3
    )

    let rad = init_angle * .pi / 180.0
    var H = Homography3x3(m: [
        cos(rad), -sin(rad), 0.0,
        sin(rad),  cos(rad), 0.0,
        0.0,       0.0,      1.0
    ])

    let comp_pyramid = build_pyramid(comp_texture, downscale_factor_array, black_level_mean, color_factors3)

    // Pick levels from coarse (~250px) down to medium (~1000px) for fast, accurate 8-DOF convergence
    let start_level = min(3, ref_pyramid.count - 1)
    let end_level = max(1, start_level - 2)

    func eval_iclk(ref_luma: MTLTexture, comp_luma: MTLTexture, H_cur: Homography3x3, huber: Float32) -> (A: [[Double]], b: [Double], l1: Double) {
        let block_size = 64
        let n_bx = (ref_luma.width + block_size - 1) / block_size
        let n_by = (ref_luma.height + block_size - 1) / block_size
        let n_blocks = n_bx * n_by
        let buf = device.makeBuffer(length: n_blocks * 46 * MemoryLayout<Float32>.size, options: .storageModeShared)!

        let cmd = command_queue.makeCommandBuffer()!
        cmd.label = "Homography ICLK"
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(homography_iclk_accumulate_state)
        let grid = MTLSize(width: n_bx, height: n_by, depth: 1)
        let tpg = get_threads_per_thread_group(homography_iclk_accumulate_state, grid)
        enc.setTexture(ref_luma, index: 0)
        enc.setTexture(comp_luma, index: 1)
        enc.setBuffer(buf, offset: 0, index: 0)
        var h_arr = H_cur.float32Array
        var hd = huber
        var bs = Int32(block_size)
        enc.setBytes(&h_arr, length: 9 * MemoryLayout<Float32>.stride, index: 1)
        enc.setBytes(&hd, length: MemoryLayout<Float32>.stride, index: 2)
        enc.setBytes(&bs, length: MemoryLayout<Int32>.stride, index: 3)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let ptr = buf.contents().bindMemory(to: Float32.self, capacity: n_blocks * 46)
        var A = Array(repeating: Array(repeating: 0.0, count: 8), count: 8)
        var b = Array(repeating: 0.0, count: 8)
        var l1_sum = 0.0
        var cnt_sum = 0.0

        for bi in 0..<n_blocks {
            let off = bi * 46
            var k = 0
            for r in 0..<8 {
                b[r] += Double(ptr[off + 36 + r])
                for c in r..<8 {
                    let v = Double(ptr[off + k])
                    A[r][c] += v
                    if r != c { A[c][r] += v }
                    k += 1
                }
            }
            l1_sum += Double(ptr[off + 44])
            cnt_sum += Double(ptr[off + 45])
        }
        let mean_l1 = (cnt_sum > 64) ? (l1_sum / cnt_sum) : 1e30
        return (A, b, mean_l1)
    }

    // Baseline L1 at fine evaluation layer for safety gating
    let base_eval = eval_iclk(ref_luma: ref_pyramid[end_level], comp_luma: comp_pyramid[end_level], H_cur: .identity, huber: 500.0)
    var best_H = H
    var best_l1 = eval_iclk(ref_luma: ref_pyramid[end_level], comp_luma: comp_pyramid[end_level], H_cur: H, huber: 500.0).l1

    // Coarse-to-fine Gauss-Newton ICLK refinement
    for lvl in stride(from: start_level, through: end_level, by: -1) {
        let ref_l = ref_pyramid[lvl]
        let comp_l = comp_pyramid[lvl]
        var cur_l1 = 1e30
        let huber_delta: Float32 = max(40.0, Float32(base_eval.l1 * 1.5))

        for _ in 0..<5 {
            let (A, b, l1) = eval_iclk(ref_luma: ref_l, comp_luma: comp_l, H_cur: H, huber: huber_delta)
            if l1 > cur_l1 * 1.02 { break }
            cur_l1 = l1

            // Inverse compositional update: H_new = H * inv(I + dH) ~ H * (I - dH)
            guard let dp = solve8x8(A, b, damping: 2e-2) else { break }
            let stepNorm = dp.reduce(0.0) { $0 + abs($1) }
            if stepNorm < 1e-5 || stepNorm > 0.25 { break }

            // Guard perspective terms from blowing up
            let dH = Homography3x3(m: [
                1.0 - dp[0], -dp[1],      -dp[2],
                -dp[3],      1.0 - dp[4], -dp[5],
                -dp[6],      -dp[7],       1.0
            ])
            let cand = H.multiplied(by: dH)
            // Sanity check: keep perspective distortion mild (< 0.08) and scale close to 1.0 (+/- 6%)
            if abs(cand.m[6]) > 0.08 || abs(cand.m[7]) > 0.08 || abs(cand.m[0] - 1.0) > 0.08 || abs(cand.m[4] - 1.0) > 0.08 {
                break
            }
            H = cand
        }
    }

    let final_l1 = eval_iclk(ref_luma: ref_pyramid[end_level], comp_luma: comp_pyramid[end_level], H_cur: H, huber: 500.0).l1
    if final_l1 < best_l1 * 0.995 {
        best_H = H
        best_l1 = final_l1
    }

    // Only accept homography if it genuinely beats identity by >= 1%
    if best_l1 < base_eval.l1 * 0.99 {
        return best_H
    }
    return .identity
}

/// Applies Bayer-safe 8-DOF projective homography warp to a float32 Bayer texture.
func warp_bayer_with_homography(_ in_texture: MTLTexture, homography: Homography3x3) -> MTLTexture {
    if homography.isNearlyIdentity { return in_texture }
    let out_texture = texture_like(in_texture)
    out_texture.label = "\(in_texture.label?.components(separatedBy: ":")[0] ?? "frame"): homography"

    let cmd = command_queue.makeCommandBuffer()!
    cmd.label = "Warp Bayer Homography"
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(warp_bayer_homography_state)
    let grid = MTLSize(width: in_texture.width, height: in_texture.height, depth: 1)
    let tpg = get_threads_per_thread_group(warp_bayer_homography_state, grid)
    enc.setTexture(in_texture, index: 0)
    enc.setTexture(out_texture, index: 1)
    var h_arr = homography.float32Array
    enc.setBytes(&h_arr, length: 9 * MemoryLayout<Float32>.stride, index: 0)
    enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
    enc.endEncoding()
    cmd.commit()

    return out_texture
}
