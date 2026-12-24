import Foundation
import Metal

let raw_to_luma_for_sharpness_state = create_pipeline(with_function_name: "raw_to_luma_for_sharpness", and_label: "Raw to Luma (Sharpness)")
let compute_tenengrad_energy_state  = create_pipeline(with_function_name: "compute_tenengrad_energy",  and_label: "Compute Tenengrad Sharpness")

enum BlurRejectionMode: String, CaseIterable {
    case off = "Off"
    case auto = "Auto"
    case keep75 = "Keep 75%"
    case keep50 = "Keep 50%"
}

struct FrameSharpnessEntry {
    let originalIndex: Int
    let filename: String
    let score: Double
    let relativePercent: Double
    let kept: Bool
    let isReference: Bool
}

struct BurstSharpnessReport {
    let entries: [FrameSharpnessEntry]
    let selectedReferenceIndex: Int        // index into kept arrays
    let originalReferenceFilename: String
    let keptIndices: [Int]                 // original indices kept for merging
    let droppedCount: Int
    let luckyImagingUsed: Bool
}

/// Computes a noise-resistant, exposure-normalized Tenengrad sharpness score for a raw mosaic texture on the GPU.
func compute_frame_sharpness(_ raw_texture: MTLTexture, black_level: [Int], mosaic_pattern_width: Int) -> Double {
    let scale = max(1, mosaic_pattern_width)
    let luma_w = max(8, raw_texture.width / scale)
    let luma_h = max(8, raw_texture.height / scale)

    let black_mean = black_level.isEmpty ? 0.0 : Double(black_level.reduce(0, +)) / Double(black_level.count)
    let effective_black = Float32(max(0.0, black_mean))

    let luma_desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: luma_w, height: luma_h, mipmapped: false)
    luma_desc.usage = [.shaderRead, .shaderWrite]
    luma_desc.storageMode = .private
    let luma_tex = device.makeTexture(descriptor: luma_desc)!
    luma_tex.label = "\(raw_texture.label ?? "frame"): sharpness luma"

    let cmd = command_queue.makeCommandBuffer()!
    cmd.label = "Sharpness Luma"
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(raw_to_luma_for_sharpness_state)
    let grid = MTLSize(width: luma_w, height: luma_h, depth: 1)
    let tpg = get_threads_per_thread_group(raw_to_luma_for_sharpness_state, grid)
    enc.setTexture(raw_texture, index: 0)
    enc.setTexture(luma_tex, index: 1)
    enc.setBytes([Int32(scale)], length: MemoryLayout<Int32>.stride, index: 0)
    enc.setBytes([effective_black], length: MemoryLayout<Float32>.stride, index: 1)
    enc.dispatchThreads(grid, threadsPerThreadgroup: tpg)
    enc.endEncoding()
    cmd.commit()

    // Light smoothing suppresses high-ISO shot noise while preserving optical edges
    let smoothed = blur(luma_tex, with_pattern_width: 1, using_kernel_size: 2)

    let grad_tex = texture_like(smoothed)
    let luma_sq_tex = texture_like(smoothed)
    grad_tex.label = "\(raw_texture.label ?? "frame"): sharpness grad"
    luma_sq_tex.label = "\(raw_texture.label ?? "frame"): sharpness luma2"

    let cmd2 = command_queue.makeCommandBuffer()!
    cmd2.label = "Sharpness Tenengrad"
    let enc2 = cmd2.makeComputeCommandEncoder()!
    enc2.setComputePipelineState(compute_tenengrad_energy_state)
    let tpg2 = get_threads_per_thread_group(compute_tenengrad_energy_state, grid)
    enc2.setTexture(smoothed, index: 0)
    enc2.setTexture(grad_tex, index: 1)
    enc2.setTexture(luma_sq_tex, index: 2)
    enc2.dispatchThreads(grid, threadsPerThreadgroup: tpg2)
    enc2.endEncoding()
    cmd2.commit()

    // Reduce both textures on GPU
    let mean_grad_buf = texture_mean(grad_tex, per_sub_pixel: false, mosaic_pattern_width: 1)
    let mean_luma_sq_buf = texture_mean(luma_sq_tex, per_sub_pixel: false, mosaic_pattern_width: 1)

    // Ensure GPU finishes before reading shared buffers
    let sync_cmd = command_queue.makeCommandBuffer()!
    sync_cmd.commit()
    sync_cmd.waitUntilCompleted()

    let mean_grad = Double(mean_grad_buf.contents().bindMemory(to: Float32.self, capacity: 1).pointee)
    let mean_luma_sq = Double(mean_luma_sq_buf.contents().bindMemory(to: Float32.self, capacity: 1).pointee)

    if mean_luma_sq <= 1e-6 {
        return mean_grad
    }
    // Scale-invariant normalized Tenengrad sharpness
    return sqrt(mean_grad / mean_luma_sq)
}

/// Evaluates sharpness for all frames, selects the sharpest reference (Lucky Imaging),
/// and optionally drops blurry frames according to `blurRejection`.
func analyze_and_select_sharp_frames(
    textures: [MTLTexture],
    urls: [URL],
    black_level: [[Int]],
    mosaic_pattern_width: Int,
    uniform_exposure: Bool,
    exposure_bias: [Int],
    default_ref_idx: Int,
    lucky_imaging: Bool,
    blur_rejection: BlurRejectionMode
) -> BurstSharpnessReport {
    let n = textures.count
    if (!lucky_imaging && blur_rejection == .off) || n <= 1 {
        let entries = (0..<n).map { i in
            FrameSharpnessEntry(
                originalIndex: i,
                filename: urls[i].lastPathComponent,
                score: 1.0,
                relativePercent: 100.0,
                kept: true,
                isReference: i == default_ref_idx
            )
        }
        return BurstSharpnessReport(
            entries: entries,
            selectedReferenceIndex: default_ref_idx,
            originalReferenceFilename: urls[default_ref_idx].lastPathComponent,
            keptIndices: Array(0..<n),
            droppedCount: 0,
            luckyImagingUsed: false
        )
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    var scores = [Double](repeating: 0.0, count: n)
    for i in 0..<n {
        scores[i] = compute_frame_sharpness(textures[i], black_level: black_level[i], mosaic_pattern_width: mosaic_pattern_width)
    }
    let max_score = max(scores.max() ?? 1.0, 1e-9)

    // Choose reference index
    var chosen_orig_ref = default_ref_idx
    if lucky_imaging {
        if uniform_exposure {
            chosen_orig_ref = scores.enumerated().max(by: { $0.element < $1.element })?.offset ?? default_ref_idx
        } else {
            // For bracketed bursts, preserve highlight protection: pick sharpest among the darkest frames
            let min_exp = exposure_bias.min() ?? 0
            let darkest = (0..<n).filter { exposure_bias[$0] == min_exp }
            chosen_orig_ref = darkest.max(by: { scores[$0] < scores[$1] }) ?? default_ref_idx
        }
    }

    // Decide which frames to keep (blur rejection only applied safely to uniform-exposure bursts)
    var kept_set = Set<Int>(0..<n)
    if uniform_exposure && n >= 3 && blur_rejection != .off {
        let ranked = (0..<n).sorted { scores[$0] > scores[$1] }
        let min_keep = max(2, Int(ceil(Double(n) * 0.5)))

        switch blur_rejection {
        case .off:
            break
        case .keep75:
            let target = max(2, Int(ceil(Double(n) * 0.75)))
            kept_set = Set(ranked.prefix(target))
        case .keep50:
            let target = max(2, Int(ceil(Double(n) * 0.50)))
            kept_set = Set(ranked.prefix(target))
        case .auto:
            // Reject frames that drop below 75% of the sharpest frame's normalized gradient score,
            // while always retaining at least 50% (and at least 2) of frames for strong noise reduction.
            let threshold = max_score * 0.75
            var passing = ranked.filter { scores[$0] >= threshold }
            if passing.count < min_keep {
                passing = Array(ranked.prefix(min_keep))
            }
            kept_set = Set(passing)
        }
        kept_set.insert(chosen_orig_ref)
    }

    let kept_indices = (0..<n).filter { kept_set.contains($0) }
    let new_ref_idx = kept_indices.firstIndex(of: chosen_orig_ref) ?? 0

    let entries = (0..<n).map { i in
        FrameSharpnessEntry(
            originalIndex: i,
            filename: urls[i].lastPathComponent,
            score: scores[i],
            relativePercent: (scores[i] / max_score) * 100.0,
            kept: kept_set.contains(i),
            isReference: i == chosen_orig_ref
        )
    }

    let dt = Float(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000_000
    print(String(format: "Lucky Imaging sharpness analysis (%.3fs):", dt))
    for e in entries {
        let tag = e.isReference ? " [REF]" : (e.kept ? "" : " [DROPPED - blurry]")
        print(String(format: "  #%02d %-24s  sharpness: %5.1f%% (%.4f)%@", e.originalIndex + 1, (e.filename as NSString).utf8String!, e.relativePercent, e.score, tag))
    }

    return BurstSharpnessReport(
        entries: entries,
        selectedReferenceIndex: new_ref_idx,
        originalReferenceFilename: urls[chosen_orig_ref].lastPathComponent,
        keptIndices: kept_indices,
        droppedCount: n - kept_indices.count,
        luckyImagingUsed: lucky_imaging
    )
}
