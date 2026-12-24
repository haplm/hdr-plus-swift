import Foundation
import SwiftUI


// possible error types during the alignment
enum AlignmentError: Error {
    case less_than_two_images
    case inconsistent_extensions
    case inconsistent_resolutions
    case conversion_failed
    case missing_dng_converter
    case non_bayer_exposure_bracketing
}

enum DenoiseEngine: String, CaseIterable {
    case bm3dAnscombe = "BM3D + Anscombe"
    case atrousFast = "À-Trous Fast"
}

// all the relevant information about image tiles in a single struct
struct TileInfo {
    var tile_size: Int
    var tile_size_merge: Int
    var search_dist: Int
    var n_tiles_x: Int
    var n_tiles_y: Int
    var n_pos_1d: Int
    var n_pos_2d: Int
}

struct BurstProcessingResult {
    let out_url: URL
    let ref_source_url: URL
    let sharpness_report: BurstSharpnessReport
    let max_rotation_deg: Double
    let total_seconds: Double
    let used_libraw: Bool
    let super_res_mode: SuperResolutionMode
    let creative_mode: CreativeMergeMode
    let out_width: Int
    let out_height: Int
}

// class to store the progress of the align+merge
class ProcessingProgress: ObservableObject {
    @Published var int = 0
    @Published var includes_conversion = false
    @Published var batch_index = 1
    @Published var batch_total = 1
    @Published var status_detail = ""
    @Published var show_nonbayer_hq_alert = false
    @Published var show_nonbayer_exposure_alert = false
    @Published var show_nonbayer_bit_depth_alert = false
    @Published var show_exposure_bit_depth_alert = false
}

// set up Metal device
let device = MTLCreateSystemDefaultDevice()!
let command_queue = device.makeCommandQueue()!
let mfl = load_metal_library(device: device)

// Must use NSString and not String since NSCache needs classes.
let textureCache = NSCache<NSString, ImageCacheWrapper>()

var last_texture: MTLTexture? = nil
var last_settings: String = ""

let tile_size_dict = [
    "Small":  16,
    "Medium": 32,
    "Large":  64,
]

let search_distance_dict = [
    "Small":  128,
    "Medium":  64,
    "Large":   32,
]


/// Main v3 computational photography pipeline.
func perform_denoising(
    image_urls: [URL],
    progress: ProcessingProgress,
    merging_algorithm: String = "Higher quality",
    tile_size: String = "Medium",
    search_distance: String = "Medium",
    noise_reduction: Double = 13.0,
    exposure_control: String = "LinearFullRange",
    output_bit_depth: String = "Native",
    lucky_imaging: Bool = true,
    blur_rejection: BlurRejectionMode = .auto,
    derotate_handheld: Bool = true,
    super_resolution: SuperResolutionMode = .off,
    creative_mode: CreativeMergeMode = .none,
    extra_denoise: ExtraDenoiseLevel = .medium,
    denoise_engine: DenoiseEngine = .bm3dAnscombe,
    sharpen: SharpenLevel = .medium,
    local_shadows: LocalShadowMode = .off,
    highlight_reconstruction: Bool = true,
    banding_suppression: Bool = true,
    prefer_libraw: Bool = true,
    out_dir: String,
    tmp_dir: String
) throws -> BurstProcessingResult {
    
    let textureCacheMaxSizeMB: Double = min(10_000.0,
                                            0.15 * Double(ProcessInfo.processInfo.physicalMemory) / 1000.0 / 1000.0)
    let maxDNGFolderSizeGB: Double = min(10.0,
                                         0.15 * systemFreeDiskSpace(),
                                         max(4.0,
                                             2 * textureCacheMaxSizeMB/1000))
    textureCache.totalCostLimit = Int(textureCacheMaxSizeMB)
    
    let t0 = DispatchTime.now().uptimeNanoseconds
    var t = t0
    
    var working_image_urls = image_urls
    let n_images = working_image_urls.count
    if n_images < 2 {throw AlignmentError.less_than_two_images}

    let image_extension = working_image_urls[0].pathExtension.lowercased()
    let all_extensions_same = working_image_urls.allSatisfy{$0.pathExtension.lowercased() == image_extension}
    if !all_extensions_same {throw AlignmentError.inconsistent_extensions}
       
    var dng_urls = working_image_urls
    let convert_to_dng = image_extension != "dng"
    DispatchQueue.main.async { progress.includes_conversion = convert_to_dng }
    let dng_converter_path = "/Applications/Adobe DNG Converter.app"
    let dng_converter_present = FileManager.default.fileExists(atPath: dng_converter_path)
    let libraw_available = (is_libraw_supported() == 1)
    var used_libraw = false
    
    if convert_to_dng {
        if libraw_available && (prefer_libraw || !dng_converter_present) {
            used_libraw = true
            print("Converting \(working_image_urls.count) RAW images with built-in LibRaw...")
            DispatchQueue.main.async { progress.status_detail = "Decoding RAWs (LibRaw)..." }
            dng_urls = try convert_raws_to_dngs_libraw(working_image_urls, tmp_dir, textureCache)
            print("Time to convert images (LibRaw): ", Float(DispatchTime.now().uptimeNanoseconds - t) / 1_000_000_000)
            DispatchQueue.main.async { progress.int += 10_000_000 }
            t = DispatchTime.now().uptimeNanoseconds
        } else if dng_converter_present {
            print("Converting images with Adobe DNG Converter...")
            DispatchQueue.main.async { progress.status_detail = "Converting RAWs (Adobe DNG)..." }
            dng_urls = try convert_raws_to_dngs(working_image_urls, dng_converter_path, tmp_dir, textureCache)
            print("Time to convert images: ", Float(DispatchTime.now().uptimeNanoseconds - t) / 1_000_000_000)
            DispatchQueue.main.async { progress.int += 10_000_000 }
            t = DispatchTime.now().uptimeNanoseconds
        } else {
            throw AlignmentError.missing_dng_converter
        }
    }
       
    t = DispatchTime.now().uptimeNanoseconds
    print("Loading images...")
    DispatchQueue.main.async { progress.status_detail = "Loading \(dng_urls.count) frames to GPU..." }
    var (textures, mosaic_pattern_width, white_level, black_level, exposure_bias, ISO_exposure_time, color_factors) = try load_images(dng_urls, textureCache: textureCache)
    print("Time to load all images: ", Float(DispatchTime.now().uptimeNanoseconds - t) / 1_000_000_000)
    t = DispatchTime.now().uptimeNanoseconds
    DispatchQueue.main.async { progress.int += (convert_to_dng ? 10_000_000 : 20_000_000) }
    
    var uniform_exposure = !exposure_bias.contains{$0 != exposure_bias[0]}
    
    var ref_idx: Int
    if !uniform_exposure {
        ref_idx = exposure_bias.firstIndex(of: exposure_bias.min()!)!
    } else {
        uniform_exposure = !ISO_exposure_time.contains{abs($0 - ISO_exposure_time[0]) > 1e-12}
        if uniform_exposure {
            ref_idx = working_image_urls.count / 2
        } else {
            ref_idx = ISO_exposure_time.firstIndex(of: ISO_exposure_time.min()!)!
            for comp_idx in 0..<working_image_urls.count {
                exposure_bias[comp_idx] = Int(round((log2(ISO_exposure_time[comp_idx]/ISO_exposure_time[ref_idx])-2.0)*100))
            }
        }
    }

    // For FBA Deblur, Virtual ND, and Crowd Removal, keep ALL frames (don't drop frames!)
    let effective_rejection: BlurRejectionMode = (creative_mode == .none) ? blur_rejection : .off

    DispatchQueue.main.async { progress.status_detail = "Analyzing frame sharpness..." }
    let sharpness_report = analyze_and_select_sharp_frames(
        textures: textures,
        urls: working_image_urls,
        black_level: black_level,
        mosaic_pattern_width: mosaic_pattern_width,
        uniform_exposure: uniform_exposure,
        exposure_bias: exposure_bias,
        default_ref_idx: ref_idx,
        lucky_imaging: lucky_imaging,
        blur_rejection: effective_rejection
    )

    let kept = sharpness_report.keptIndices
    if kept.count < textures.count {
        textures = kept.map { textures[$0] }
        dng_urls = kept.map { dng_urls[$0] }
        working_image_urls = kept.map { working_image_urls[$0] }
        white_level = kept.map { white_level[$0] }
        black_level = kept.map { black_level[$0] }
        exposure_bias = kept.map { exposure_bias[$0] }
        ISO_exposure_time = kept.map { ISO_exposure_time[$0] }
        color_factors = kept.map { color_factors[$0] }
    }
    ref_idx = sharpness_report.selectedReferenceIndex

    let ref_dng_url = dng_urls[ref_idx]
    if convert_to_dng && !FileManager.default.fileExists(atPath: ref_dng_url.path) {
        if used_libraw {
            _ = try convert_raws_to_dngs_libraw([working_image_urls[ref_idx]], tmp_dir, NSCache<NSString, ImageCacheWrapper>())
        } else {
            _ = try convert_raws_to_dngs([working_image_urls[ref_idx]], dng_converter_path, tmp_dir, NSCache<NSString, ImageCacheWrapper>())
        }
    }

    var cfa_c: [Int32] = [0, 1, 1, 2]
    _ = read_dng_cfa_pattern(ref_dng_url.path, &cfa_c)
    let cfa_2x2 = cfa_c.map { Int($0) }

    if (!uniform_exposure && mosaic_pattern_width != 2) {throw AlignmentError.non_bayer_exposure_bracketing}
    
    var exposure_control = exposure_control
    if uniform_exposure && exposure_control != "Off" && mosaic_pattern_width != 2 {
        DispatchQueue.main.async { progress.show_nonbayer_exposure_alert = true }
        exposure_control = "Off"
    }
    
    var merging_algorithm = merging_algorithm
    if merging_algorithm == "Higher quality" && mosaic_pattern_width != 2 {
        DispatchQueue.main.async { progress.show_nonbayer_hq_alert = true }
        merging_algorithm = "Fast"
    }

    var output_bit_depth = output_bit_depth
    if output_bit_depth == "16Bit" && mosaic_pattern_width != 2 {
        DispatchQueue.main.async { progress.show_nonbayer_bit_depth_alert = true }
        output_bit_depth = "Native"
    }
    if output_bit_depth == "16Bit" && exposure_control == "Off" && super_resolution == .off {
        DispatchQueue.main.async { progress.show_exposure_bit_depth_alert = true }
        output_bit_depth = "Native"
    }

    // Super-Resolution is used when creative_mode == .none and super_resolution != .off
    let active_sr: SuperResolutionMode = (mosaic_pattern_width == 2 && creative_mode == .none) ? super_resolution : .off

    let hotpixel_weight_texture_descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: textures[ref_idx].width, height: textures[ref_idx].height, mipmapped: false)
    hotpixel_weight_texture_descriptor.usage = [.shaderRead, .shaderWrite]
    hotpixel_weight_texture_descriptor.storageMode = .private
    let hotpixel_weight_texture = device.makeTexture(descriptor: hotpixel_weight_texture_descriptor)!
    hotpixel_weight_texture.label = "Hotpixel weight texture"
    fill_with_zeros(hotpixel_weight_texture)

    var max_rotation_deg: Double = 0.0
    let in_filename = ref_dng_url.deletingPathExtension().lastPathComponent
    let suffix_exposure_control_dict = [
        "Off"             : "",
        "LinearFullRange" : "_l0",
        "Linear1EV"       : "_l1",
        "Curve0EV"        : "_nl0",
        "Curve1EV"        : "_nl1",
    ]
    let suffix_exposure_control = suffix_exposure_control_dict[exposure_control] ?? ""
    let suffix_post = (extra_denoise != .off ? (denoise_engine == .bm3dAnscombe ? "_bm3d" : "_dn") : "")
                    + (local_shadows != .off ? "_llp" : "")

    // =========================================================================
    // PATH A: Handheld Multi-Frame Super-Resolution (Wronski + IBP) -> 16-bit Linear RGB DNG
    // =========================================================================
    if active_sr != .off {
        DispatchQueue.main.async { progress.status_detail = "Super-Res + IBP (\(active_sr.rawValue)) across \(textures.count) frames..." }
        find_hotpixels(textures, hotpixel_weight_texture, black_level, ISO_exposure_time, noise_reduction, mosaic_pattern_width)

        var (rgb_tex, measured_sigma) = try align_merge_super_resolution(
            progress: progress,
            ref_idx: ref_idx,
            mosaic_pattern_width: mosaic_pattern_width,
            search_distance: search_distance_dict[search_distance]!,
            tile_size: tile_size_dict[tile_size]!,
            noise_reduction: noise_reduction,
            uniform_exposure: uniform_exposure,
            exposure_bias: exposure_bias,
            white_level: white_level[ref_idx],
            black_level: black_level,
            color_factors: color_factors,
            cfa_2x2: cfa_2x2,
            textures: textures,
            hotpixel_weight_texture: hotpixel_weight_texture,
            sr_mode: active_sr,
            derotate_handheld: derotate_handheld,
            max_rotation_deg: &max_rotation_deg
        )

        let ref_bl_mean = Double(black_level[ref_idx].reduce(0, +)) / Double(max(1, black_level[ref_idx].count))
        let native_range = max(1023.0, Double(white_level[ref_idx]) - max(0.0, ref_bl_mean))

        // Guided Highlight Reconstruction (rescues clipped lamps/skies!)
        if highlight_reconstruction {
            DispatchQueue.main.async { progress.status_detail = "Reconstructing clipped highlights..." }
            rgb_tex = apply_guided_highlight_reconstruction(rgb_tex, white_level: native_range, black_levels: [0, 0, 0, 0], color_factors: color_factors[ref_idx], is_bayer_rgba: false, cfa_2x2: cfa_2x2)
        }

        // Post-Merge Denoise (BM3D + Anscombe VST or Fast À-Trous)
        let residual_sigma = measured_sigma / sqrt(Double(max(1, textures.count)))
        if extra_denoise != .off {
            DispatchQueue.main.async { progress.status_detail = "Running \(denoise_engine.rawValue) denoiser..." }
            if denoise_engine == .bm3dAnscombe {
                rgb_tex = apply_bm3d_post_denoise_rgba(rgb_tex, residual_sigma: residual_sigma, level: extra_denoise, is_bayer_rgba: false, cfa_2x2: cfa_2x2, color_factors: color_factors[ref_idx], black_levels: [0, 0, 0, 0], white_level: native_range, use_anscombe: true)
            } else {
                rgb_tex = apply_post_denoise_rgba(rgb_tex, residual_sigma: residual_sigma, level: extra_denoise, is_bayer_rgba: false, cfa_2x2: cfa_2x2, color_factors: color_factors[ref_idx], black_levels: [0, 0, 0, 0])
            }
        }

        // Noise-Gated Richardson-Lucy Optical Deconvolution
        if sharpen != .off {
            DispatchQueue.main.async { progress.status_detail = "Running RL deconvolution sharpening..." }
            let sr_tile_info = TileInfo(tile_size: 8, tile_size_merge: 8, search_dist: 0, n_tiles_x: rgb_tex.width / 8, n_tiles_y: rgb_tex.height / 8, n_pos_1d: 0, n_pos_2d: 0)
            let post_sig = max(1.5, estimate_sensor_noise_sd(rgb_tex, sr_tile_info, white_level: Int(native_range)))
            rgb_tex = apply_detail_sharpening_rgba(rgb_tex, residual_sigma: post_sig, level: sharpen, is_bayer_rgba: false, cfa_2x2: cfa_2x2, black_level: 0.0)
        }

        // Local Laplacian Pyramid Tone Mapping (Project Indigo / HDR+ style!)
        if local_shadows != .off {
            DispatchQueue.main.async { progress.status_detail = "Applying Local Laplacian tone mapping..." }
            apply_local_laplacian_tonemap(rgb_tex, black_level: 0.0, white_level: native_range, mode: local_shadows, is_bayer_rgba: false)
        }

        DispatchQueue.main.async {
            progress.int = 100_000_000
            progress.status_detail = "Writing \(rgb_tex.width)×\(rgb_tex.height) Linear RGB DNG..."
        }

        let out_filename = in_filename + active_sr.filenameSuffix + "_nr\(Int(noise_reduction + 0.5))" + suffix_post + ".dng"
        let out_url = URL(fileURLWithPath: out_dir + out_filename)
        if FileManager.default.fileExists(atPath: out_url.path) {
            try FileManager.default.removeItem(at: out_url)
        }

        let scale16 = (output_bit_depth == "16Bit") || (exposure_control == "LinearFullRange")
        try linear_rgb_texture_to_dng(rgb_tex, ref_dng_url: ref_dng_url, out_url: out_url, native_white_range: native_range, scale_to_16bit: scale16)

        let total_secs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000_000
        print(String(format: "Total Super-Res+IBP time (%dx%d, %d frames): %.2fs\n", rgb_tex.width, rgb_tex.height, textures.count, total_secs))
        try trim_disk_cache(cache_dir: tmp_dir, to_max_size: maxDNGFolderSizeGB)

        return BurstProcessingResult(
            out_url: out_url,
            ref_source_url: working_image_urls[ref_idx],
            sharpness_report: sharpness_report,
            max_rotation_deg: max_rotation_deg,
            total_seconds: total_secs,
            used_libraw: used_libraw,
            super_res_mode: active_sr,
            creative_mode: .none,
            out_width: rgb_tex.width,
            out_height: rgb_tex.height
        )
    }

    // =========================================================================
    // PATH B: Bayer RAW Merge (Frequency / Spatial / FBA Deblur / Virtual ND / Crowd Removal)
    // =========================================================================
    let orig_white_level = white_level[ref_idx]
    let orig_black_level = black_level[ref_idx]
    let orig_color_factors = color_factors[ref_idx]

    if exposure_control == "Off" && uniform_exposure {
        white_level         = Array(repeating: -1, count: white_level.count)
        black_level         = Array(repeating: Array(repeating: -1, count: mosaic_pattern_width*mosaic_pattern_width), count: black_level.count)
        color_factors       = Array(repeating: Array(repeating: -1.0, count: color_factors[0].count), count: color_factors.count)
        ISO_exposure_time   = Array(repeating: -1.0, count: ISO_exposure_time.count)
    }

    var final_texture: MTLTexture
    let current_settings = [
        String(exposure_control == "Off" && uniform_exposure),
        merging_algorithm,
        creative_mode.rawValue,
        String(noise_reduction),
        tile_size,
        search_distance,
        String(lucky_imaging),
        effective_rejection.rawValue,
        String(derotate_handheld),
        working_image_urls.map({$0.absoluteString}).joined(separator: ".")
    ].joined(separator: "|")

    if last_texture != nil && last_settings == current_settings {
        final_texture = copy_texture(last_texture!)
        DispatchQueue.main.async { progress.int += Int(80_000_000) }
    } else {
        let final_texture_descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: textures[ref_idx].width, height: textures[ref_idx].height, mipmapped: false)
        final_texture_descriptor.usage = [.shaderRead, .shaderWrite]
        final_texture_descriptor.storageMode = .private
        final_texture = device.makeTexture(descriptor: final_texture_descriptor)!
        final_texture.label = "Final Texture"
        fill_with_zeros(final_texture)
        
        find_hotpixels(textures, hotpixel_weight_texture, black_level, ISO_exposure_time, noise_reduction, mosaic_pattern_width)

        if creative_mode == .fbaDeblur && mosaic_pattern_width == 2 {
            DispatchQueue.main.async { progress.status_detail = "FBA Deblur across \(textures.count) handheld frames..." }
            try align_merge_fba_deblur(progress: progress, ref_idx: ref_idx, mosaic_pattern_width: mosaic_pattern_width, search_distance: search_distance_dict[search_distance]!, tile_size: tile_size_dict[tile_size]!, p_exponent: 4.0, exposure_bias: exposure_bias, white_level: orig_white_level, black_level: black_level, color_factors: color_factors, textures: textures, hotpixel_weight_texture: hotpixel_weight_texture, final_texture: final_texture, use_homography: derotate_handheld, max_rotation_deg: &max_rotation_deg)
        } else if creative_mode == .virtualND || creative_mode == .crowdRemoval {
            DispatchQueue.main.async { progress.status_detail = "\(creative_mode.rawValue) (\(textures.count) frames)..." }
            try align_merge_creative(mode: creative_mode, progress: progress, ref_idx: ref_idx, mosaic_pattern_width: mosaic_pattern_width, exposure_bias: exposure_bias, black_level: black_level, color_factors: color_factors, textures: textures, hotpixel_weight_texture: hotpixel_weight_texture, final_texture: final_texture, max_rotation_deg: &max_rotation_deg)
        } else if noise_reduction == 23.0 {
            try calculate_temporal_average(progress: progress, mosaic_pattern_width: mosaic_pattern_width, exposure_bias: exposure_bias, white_level: white_level[ref_idx], black_level: black_level, uniform_exposure: uniform_exposure, color_factors: color_factors, textures: textures, hotpixel_weight_texture: hotpixel_weight_texture, final_texture: final_texture)
        } else if merging_algorithm == "Higher quality" {
            DispatchQueue.main.async { progress.status_detail = "Aligning (8-DOF) & merging \(textures.count) sharp frames..." }
            try align_merge_frequency_domain(progress: progress, ref_idx: ref_idx, mosaic_pattern_width: mosaic_pattern_width, search_distance: search_distance_dict[search_distance]!, tile_size: tile_size_dict[tile_size]!, noise_reduction: noise_reduction, uniform_exposure: uniform_exposure, exposure_bias: exposure_bias, white_level: white_level[ref_idx], black_level: black_level, color_factors: color_factors, textures: textures, hotpixel_weight_texture: hotpixel_weight_texture, final_texture: final_texture, derotate_handheld: derotate_handheld, max_rotation_deg: &max_rotation_deg)
        } else {
            DispatchQueue.main.async { progress.status_detail = "Aligning & merging \(textures.count) frames..." }
            try align_merge_spatial_domain(progress: progress, ref_idx: ref_idx, mosaic_pattern_width: mosaic_pattern_width, search_distance: search_distance_dict[search_distance]!, tile_size: tile_size_dict[tile_size]!, noise_reduction: noise_reduction, uniform_exposure: uniform_exposure, exposure_bias: exposure_bias, black_level: black_level, color_factors: color_factors, textures: textures, hotpixel_weight_texture: hotpixel_weight_texture, final_texture: final_texture, derotate_handheld: derotate_handheld, max_rotation_deg: &max_rotation_deg)
        }
        last_texture = copy_texture(final_texture)
        last_settings = current_settings
    }

    let bl_mean_orig = Double(orig_black_level.reduce(0, +)) / Double(max(1, orig_black_level.count))

    // Optional Row Banding / FPN Suppression (Nikon D610 & Sony RX1 shadow banding!)
    if mosaic_pattern_width == 2 && banding_suppression {
        suppress_row_banding(final_texture, black_level: max(0.0, bl_mean_orig), white_level: Double(max(1023, orig_white_level)))
    }

    // Bayer RGBA Post-Processing Stage: Guided Highlights -> BM3D/Anscombe Denoise -> RL Deconv -> Local Laplacian
    if mosaic_pattern_width == 2 && (highlight_reconstruction || extra_denoise != .off || sharpen != .off || local_shadows != .off) {
        var bayer_rgba = convert_to_rgba(final_texture, 0, 0)
        let tile_info_dn = TileInfo(tile_size: 8, tile_size_merge: 8, search_dist: 0, n_tiles_x: bayer_rgba.width / 8, n_tiles_y: bayer_rgba.height / 8, n_pos_1d: 0, n_pos_2d: 0)

        if highlight_reconstruction {
            DispatchQueue.main.async { progress.status_detail = "Reconstructing clipped highlights..." }
            bayer_rgba = apply_guided_highlight_reconstruction(bayer_rgba, white_level: Double(max(1023, orig_white_level)), black_levels: orig_black_level, color_factors: orig_color_factors, is_bayer_rgba: true, cfa_2x2: cfa_2x2)
        }

        let residual_sigma = estimate_sensor_noise_sd(bayer_rgba, tile_info_dn, white_level: orig_white_level)
        if extra_denoise != .off {
            DispatchQueue.main.async { progress.status_detail = "Running \(denoise_engine.rawValue) denoiser..." }
            if denoise_engine == .bm3dAnscombe {
                print(String(format: "Post-merge residual noise σ=%.1f ADU -> BM3D + Anscombe (%@)", residual_sigma, extra_denoise.rawValue))
                bayer_rgba = apply_bm3d_post_denoise_rgba(bayer_rgba, residual_sigma: residual_sigma, level: extra_denoise, is_bayer_rgba: true, cfa_2x2: cfa_2x2, color_factors: orig_color_factors, black_levels: orig_black_level, white_level: Double(max(1023, orig_white_level)), use_anscombe: true)
            } else {
                print(String(format: "Post-merge residual noise σ=%.1f ADU -> À-Trous (%@)", residual_sigma, extra_denoise.rawValue))
                bayer_rgba = apply_post_denoise_rgba(bayer_rgba, residual_sigma: residual_sigma, level: extra_denoise, is_bayer_rgba: true, cfa_2x2: cfa_2x2, color_factors: orig_color_factors, black_levels: orig_black_level)
            }
        }

        if sharpen != .off {
            DispatchQueue.main.async { progress.status_detail = "Running RL deconvolution sharpening..." }
            let post_sig = max(1.5, estimate_sensor_noise_sd(bayer_rgba, tile_info_dn, white_level: orig_white_level))
            print(String(format: "RL deconvolution (Bayer): post-denoise σ=%.1f ADU, level=%@", post_sig, sharpen.rawValue))
            bayer_rgba = apply_detail_sharpening_rgba(bayer_rgba, residual_sigma: post_sig, level: sharpen, is_bayer_rgba: true, cfa_2x2: cfa_2x2, black_level: max(0.0, bl_mean_orig))
        }

        if local_shadows != .off {
            DispatchQueue.main.async { progress.status_detail = "Applying Local Laplacian tone mapping..." }
            apply_local_laplacian_tonemap(bayer_rgba, black_level: max(0.0, bl_mean_orig), white_level: Double(max(1023, orig_white_level)), mode: local_shadows, is_bayer_rgba: true)
        }
        final_texture = convert_to_bayer(bayer_rgba)
    }
    
    if (mosaic_pattern_width == 2 && exposure_control != "Off") {
        correct_exposure(final_texture, white_level[ref_idx], black_level, exposure_control, exposure_bias, uniform_exposure, color_factors, ref_idx, mosaic_pattern_width)
    }
    
    let scale_to_16bit = (output_bit_depth=="16Bit" && mosaic_pattern_width == 2 && exposure_control != "Off")
    let factor_16bit = (scale_to_16bit ? Int(pow(2.0, 16.0-ceil(log2(Double(white_level[ref_idx]))))+0.5) : 1)
    let white_level_scaled = min(65535, factor_16bit*white_level[ref_idx])

    let output_texture_uint16 = convert_float_to_uint16(final_texture, (white_level[ref_idx] == -1 ? 1000000 : white_level_scaled), black_level[ref_idx], factor_16bit, mosaic_pattern_width)
      
    print("Time to align+merge all images: ", Float(DispatchTime.now().uptimeNanoseconds - t) / 1_000_000_000)
    t = DispatchTime.now().uptimeNanoseconds
    
    DispatchQueue.main.async {
        progress.int += 10_000_000
        progress.status_detail = "Writing merged DNG..."
    }
    
    var suffix_merging: String
    switch creative_mode {
    case .fbaDeblur:    suffix_merging = "_fba"
    case .virtualND:    suffix_merging = "_vnd"
    case .crowdRemoval: suffix_merging = "_median"
    case .none:
        let tag = (merging_algorithm == "Higher quality" ? "q" : "f")
        suffix_merging = (noise_reduction == 23.0 ? "_merged_avg" : "_merged_\(tag)\(Int(noise_reduction+0.5))")
    }

    let out_filename = in_filename + suffix_merging + suffix_exposure_control + suffix_post + ".dng"
    let run_adobe_postpass = dng_converter_present && !used_libraw
    let out_path = (run_adobe_postpass ? tmp_dir : out_dir) + out_filename
    var out_url = URL(fileURLWithPath: out_path)
    
    if FileManager.default.fileExists(atPath: out_url.path) {
        try FileManager.default.removeItem(at: out_url)
    }

    try texture_to_dng(output_texture_uint16, ref_dng_url, out_url, (scale_to_16bit ? Int32(white_level_scaled) : -1))
    
    if run_adobe_postpass {
        let path_delete = out_dir + out_filename
        if FileManager.default.fileExists(atPath: path_delete) {
            try FileManager.default.removeItem(atPath: path_delete)
        }
        let final_url = try convert_raws_to_dngs([out_url], dng_converter_path, out_dir, textureCache, override_cache: true)
        if FileManager.default.fileExists(atPath: out_path) {
            try FileManager.default.removeItem(atPath: out_path)
        }
        out_url = final_url[0]
    }

    let total_secs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000_000
    print("Time to save final image: ", Float(DispatchTime.now().uptimeNanoseconds - t) / 1_000_000_000)
    print(String(format: "Total processing time for %d images: %.2fs\n", textures.count, total_secs))
    
    try trim_disk_cache(cache_dir: tmp_dir, to_max_size: maxDNGFolderSizeGB)
    
    return BurstProcessingResult(
        out_url: out_url,
        ref_source_url: working_image_urls[ref_idx],
        sharpness_report: sharpness_report,
        max_rotation_deg: max_rotation_deg,
        total_seconds: total_secs,
        used_libraw: used_libraw,
        super_res_mode: .off,
        creative_mode: creative_mode,
        out_width: final_texture.width,
        out_height: final_texture.height
    )
}


/// Convenience function for temporal averaging.
func calculate_temporal_average(progress: ProcessingProgress, mosaic_pattern_width: Int, exposure_bias: [Int], white_level: Int, black_level: [[Int]], uniform_exposure: Bool, color_factors: [[Double]], textures: [MTLTexture], hotpixel_weight_texture: MTLTexture, final_texture: MTLTexture) throws {
    print("Special mode: temporal averaging only...")
       
    var exp_idx = 0
    for comp_idx in 0..<exposure_bias.count {
        if (exposure_bias[comp_idx] < exposure_bias[exp_idx]) {
            exp_idx = comp_idx
        }
    }
    
    if (white_level != -1 && black_level[0][0] != -1 && color_factors[0][0] > 0 && mosaic_pattern_width == 2) {
        let norm_texture_descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: final_texture.width, height: final_texture.height, mipmapped: false)
        norm_texture_descriptor.usage = [.shaderRead, .shaderWrite]
        norm_texture_descriptor.storageMode = .private
        let norm_texture = device.makeTexture(descriptor: norm_texture_descriptor)!
        norm_texture.label = "Norm Texture"
        fill_with_zeros(norm_texture)

        var norm_scalar = 0
        
        for comp_idx in 0..<textures.count {
            let comp_texture = prepare_texture(textures[comp_idx], hotpixel_weight_texture, 0, 0, 0, 0, exposure_bias[exp_idx]-exposure_bias[comp_idx], black_level[comp_idx], mosaic_pattern_width)
                       
            if exposure_bias[comp_idx] == exposure_bias[exp_idx] {
                add_texture_highlights(comp_texture, final_texture, white_level, black_level[comp_idx], color_factors[comp_idx])
                norm_scalar += 1
            } else {
                add_texture_exposure(comp_texture, final_texture, norm_texture, exposure_bias[comp_idx]-exposure_bias[exp_idx], white_level, black_level[comp_idx], color_factors[comp_idx], mosaic_pattern_width)
            }
            DispatchQueue.main.async { progress.int += Int(80_000_000/Double(textures.count)) }
        }
     
        normalize_texture(final_texture, norm_texture, norm_scalar)
    } else {
        for comp_idx in 0..<textures.count {
            let comp_texture = prepare_texture(textures[comp_idx], hotpixel_weight_texture, 0, 0, 0, 0, 0, black_level[comp_idx], mosaic_pattern_width)
            add_texture(comp_texture, final_texture, textures.count)
            DispatchQueue.main.async { progress.int += Int(80_000_000/Double(textures.count)) }
        }
    }
}
