import Foundation

@main
struct BurstPhotoCLI {
    static func printUsage() {
        print("""
        Burst Photo Mod v3 CLI — Computational RAW Burst Stacker & Super-Res (Metal + LibRaw)

        Usage:
          burstphoto-cli [options] <files or folders...>

        Presets (one-click v3 workflows; can be overridden by subsequent flags):
          --preset <night|indigo|deblur|sr1x|sr1.5x|sr2x|nd|crowds>

        Options:
          -o, --out <dir>         Output directory (default: ~/Pictures/Burst Photo/)
          --mode <fast|hq|avg>    Merging algorithm: fast (spatial), hq (frequency, default), avg (no align)
          --nr <1..23>            Noise reduction strength 1..23 (default: 13, auto-calibrated to ISO)
          --superres <off|1x|1.5x|2x>  Handheld Multi-Frame Super-Res + IBP Linear RGB DNG (default: off)
          --creative <none|fba|nd|crowds>  Creative/deblur merge: fba (Fourier Deblur), nd (Virtual ND), crowds (Median)
          --denoise-engine <bm3d|atrous>   Post-merge denoiser engine (default: bm3d = BM3D + Anscombe VST)
          --extra-denoise <off|low|medium|strong>  Post-merge chroma & residual denoiser (default: medium)
          --sharpen <off|subtle|medium|crisp>      Richardson-Lucy optical deconvolution (default: medium)
          --shadows <off|subtle|medium|nightsight> Local Laplacian Pyramid halo-free tone map (default: off)
          --highlights <on|off>   Guided linear highlight reconstruction (default: on)
          --banding <on|off>      Sensor row banding / FPN suppression (default: on)
          --tile <small|medium|large>     Alignment tile size (default: medium)
          --search <small|medium|large>   Alignment search distance (default: medium)
          --exposure <off|linear|linear1|curve0|curve1>  Exposure control (default: linear)
          --16bit                 Scale output DNG to full 16-bit range
          --lucky <on|off>        Lucky Imaging: pick sharpest frame as reference (default: on)
          --reject <off|auto|75|50>       Drop blurry frames (default: auto)
          --derotate <on|off>     8-DOF projective homography & roll alignment (default: on)
          --auto-group            Automatically split folders (recursively) into bursts by EXIF timestamp
          --save-in-source        Save each merged DNG directly next to its source RAW files
          --skip-existing         Skip bursts that already have a merged DNG in the target folder
          --no-recursive          Do not descend into subfolders when scanning directories
          --gap <seconds>         Max gap between shots for --auto-group (default: 2.5)
          -h, --help              Show this help
        """)
    }

    static func main() throws {
        let args = Array(CommandLine.arguments.dropFirst())
        if args.isEmpty || args.contains("-h") || args.contains("--help") {
            printUsage()
            return
        }

        var out_dir = NSHomeDirectory() + "/Pictures/Burst Photo/"
        var merging_algorithm = "Higher quality"
        var noise_reduction = 13.0
        var super_res: SuperResolutionMode = .off
        var creative_mode: CreativeMergeMode = .none
        var extra_denoise: ExtraDenoiseLevel = .medium
        var denoise_engine: DenoiseEngine = .bm3dAnscombe
        var sharpen: SharpenLevel = .medium
        var local_shadows: LocalShadowMode = .off
        var highlight_reconstruction = true
        var banding_suppression = true
        var tile_size = "Medium"
        var search_distance = "Medium"
        var exposure_control = "LinearFullRange"
        var output_bit_depth = "Native"
        var lucky_imaging = true
        var blur_rejection: BlurRejectionMode = .auto
        var derotate_handheld = true
        var auto_group = false
        var save_in_source = false
        var skip_existing = false
        var recursive = true
        var max_gap = 2.5
        var input_paths: [String] = []

        var i = 0
        while i < args.count {
            let a = args[i]
            func nextVal() -> String {
                i += 1
                guard i < args.count else {
                    fputs("Missing value for \(a)\n", stderr)
                    exit(2)
                }
                return args[i]
            }

            switch a {
            case "-o", "--out":
                out_dir = nextVal()
                if !out_dir.hasSuffix("/") { out_dir += "/" }
            case "--preset":
                let p = nextVal().lowercased()
                switch p {
                case "night", "handheld":
                    super_res = .off; creative_mode = .none; extra_denoise = .medium
                    denoise_engine = .bm3dAnscombe; sharpen = .medium; local_shadows = .off
                    blur_rejection = .auto; highlight_reconstruction = true; banding_suppression = true
                case "indigo", "hdr":
                    super_res = .off; creative_mode = .none; extra_denoise = .medium
                    denoise_engine = .bm3dAnscombe; sharpen = .medium; local_shadows = .medium
                    blur_rejection = .auto; highlight_reconstruction = true; banding_suppression = true
                case "deblur", "fba":
                    super_res = .off; creative_mode = .fbaDeblur; extra_denoise = .medium
                    denoise_engine = .bm3dAnscombe; sharpen = .medium; local_shadows = .off
                    blur_rejection = .off; highlight_reconstruction = true; banding_suppression = true
                case "sr1x", "1x", "truecolor":
                    super_res = .trueColor1x; creative_mode = .none; extra_denoise = .medium
                    denoise_engine = .bm3dAnscombe; sharpen = .subtle; local_shadows = .off
                    blur_rejection = .auto; highlight_reconstruction = true; banding_suppression = true
                case "sr1.5x", "1.5x":
                    super_res = .scale15x; creative_mode = .none; extra_denoise = .medium
                    denoise_engine = .bm3dAnscombe; sharpen = .subtle; local_shadows = .off
                    blur_rejection = .auto; highlight_reconstruction = true; banding_suppression = true
                case "sr2x", "2x":
                    super_res = .scale2x; creative_mode = .none; extra_denoise = .medium
                    denoise_engine = .bm3dAnscombe; sharpen = .subtle; local_shadows = .off
                    blur_rejection = .auto; highlight_reconstruction = true; banding_suppression = true
                case "nd", "virtualnd", "longexp":
                    super_res = .off; creative_mode = .virtualND; extra_denoise = .low
                    denoise_engine = .bm3dAnscombe; sharpen = .subtle; local_shadows = .off
                    blur_rejection = .off; highlight_reconstruction = true; banding_suppression = true
                case "crowds", "median", "tourists":
                    super_res = .off; creative_mode = .crowdRemoval; extra_denoise = .low
                    denoise_engine = .bm3dAnscombe; sharpen = .subtle; local_shadows = .off
                    blur_rejection = .off; highlight_reconstruction = true; banding_suppression = true
                default:
                    fputs("Invalid --preset (use night|indigo|deblur|sr1x|sr1.5x|sr2x|nd|crowds)\n", stderr)
                    exit(2)
                }
            case "--creative":
                switch nextVal().lowercased() {
                case "none", "off", "standard": creative_mode = .none
                case "fba", "deblur": creative_mode = .fbaDeblur
                case "nd", "virtualnd", "longexp": creative_mode = .virtualND
                case "crowds", "median", "tourists": creative_mode = .crowdRemoval
                default: fputs("Invalid --creative (use none|fba|nd|crowds)\n", stderr); exit(2)
                }
            case "--denoise-engine", "--engine":
                switch nextVal().lowercased() {
                case "bm3d", "anscombe", "bm3d+anscombe": denoise_engine = .bm3dAnscombe
                case "atrous", "fast", "bilateral": denoise_engine = .atrousFast
                default: fputs("Invalid --denoise-engine (use bm3d|atrous)\n", stderr); exit(2)
                }
            case "--highlights":
                highlight_reconstruction = nextVal().lowercased() != "off"
            case "--banding":
                banding_suppression = nextVal().lowercased() != "off"
            case "--mode":
                let v = nextVal().lowercased()
                if v == "fast" { merging_algorithm = "Fast" }
                else if v == "hq" || v == "higher" || v == "frequency" { merging_algorithm = "Higher quality" }
                else if v == "avg" { noise_reduction = 23.0 }
                else { fputs("Invalid --mode: \(v)\n", stderr); exit(2) }
            case "--nr":
                guard let v = Double(nextVal()), v >= 1, v <= 23 else { fputs("Invalid --nr\n", stderr); exit(2) }
                noise_reduction = v
            case "--superres", "--sr":
                switch nextVal().lowercased() {
                case "off", "0": super_res = .off
                case "1x", "1", "truecolor": super_res = .trueColor1x
                case "1.5x", "1.5": super_res = .scale15x
                case "2x", "2": super_res = .scale2x
                default: fputs("Invalid --superres (use off|1x|1.5x|2x)\n", stderr); exit(2)
                }
            case "--extra-denoise", "--denoise":
                switch nextVal().lowercased() {
                case "off": extra_denoise = .off
                case "low": extra_denoise = .low
                case "medium", "med": extra_denoise = .medium
                case "strong", "high": extra_denoise = .strong
                default: fputs("Invalid --extra-denoise (use off|low|medium|strong)\n", stderr); exit(2)
                }
            case "--sharpen":
                switch nextVal().lowercased() {
                case "off": sharpen = .off
                case "subtle", "low": sharpen = .subtle
                case "medium", "med": sharpen = .medium
                case "crisp", "strong", "high": sharpen = .crisp
                default: fputs("Invalid --sharpen (use off|subtle|medium|crisp)\n", stderr); exit(2)
                }
            case "--shadows":
                switch nextVal().lowercased() {
                case "off": local_shadows = .off
                case "subtle", "low": local_shadows = .subtle
                case "medium", "med": local_shadows = .medium
                case "nightsight", "night", "strong": local_shadows = .nightSight
                default: fputs("Invalid --shadows (use off|subtle|medium|nightsight)\n", stderr); exit(2)
                }
            case "--tile":
                let v = nextVal().lowercased()
                tile_size = (v == "small") ? "Small" : (v == "large" ? "Large" : "Medium")
            case "--search":
                let v = nextVal().lowercased()
                search_distance = (v == "small") ? "Small" : (v == "large" ? "Large" : "Medium")
            case "--exposure":
                switch nextVal().lowercased() {
                case "off": exposure_control = "Off"
                case "linear", "linearfullrange": exposure_control = "LinearFullRange"
                case "linear1", "linear1ev": exposure_control = "Linear1EV"
                case "curve0", "curve0ev": exposure_control = "Curve0EV"
                case "curve1", "curve1ev": exposure_control = "Curve1EV"
                default: fputs("Invalid --exposure\n", stderr); exit(2)
                }
            case "--16bit":
                output_bit_depth = "16Bit"
            case "--lucky":
                lucky_imaging = nextVal().lowercased() != "off"
            case "--reject":
                switch nextVal().lowercased() {
                case "off": blur_rejection = .off
                case "auto": blur_rejection = .auto
                case "75", "keep75": blur_rejection = .keep75
                case "50", "keep50": blur_rejection = .keep50
                default: fputs("Invalid --reject\n", stderr); exit(2)
                }
            case "--derotate":
                derotate_handheld = nextVal().lowercased() != "off"
            case "--auto-group":
                auto_group = true
            case "--save-in-source":
                save_in_source = true
            case "--skip-existing":
                skip_existing = true
            case "--no-recursive":
                recursive = false
            case "--gap":
                guard let v = Double(nextVal()), v > 0 else { fputs("Invalid --gap\n", stderr); exit(2) }
                max_gap = v
            default:
                if a.hasPrefix("-") {
                    fputs("Unknown option: \(a)\n", stderr)
                    exit(2)
                }
                input_paths.append(a)
            }
            i += 1
        }

        guard !input_paths.isEmpty else {
            printUsage()
            exit(2)
        }

        initialize_xmp_sdk()
        defer { terminate_xmp_sdk() }

        let fm = FileManager.default
        if !fm.fileExists(atPath: out_dir) {
            try fm.createDirectory(atPath: out_dir, withIntermediateDirectories: true)
        }
        let tmp_dir = out_dir + ".dngs_cli_\(ProcessInfo.processInfo.processIdentifier)/"
        if fm.fileExists(atPath: tmp_dir) {
            try fm.removeItem(atPath: tmp_dir)
        }
        try fm.createDirectory(atPath: tmp_dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(atPath: tmp_dir) }

        let raw_input_urls = input_paths.map { URL(fileURLWithPath: $0) }
        var bursts: [[URL]] = []

        if auto_group {
            let plan = group_urls_into_bursts(raw_input_urls, maxGapSeconds: max_gap, recursive: recursive)
            print("Auto-grouped into \(plan.bursts.count) burst(s) (skipped \(plan.skippedSingletons) singleton(s), \(plan.skippedNonRaw) non-RAW, \(plan.skippedGenerated) previous outputs).")
            bursts = plan.bursts
        } else {
            let (raws, skipped, skippedGen) = collect_raw_urls(from: raw_input_urls, recursive: recursive)
            if skipped > 0 || skippedGen > 0 {
                print("Ignored \(skipped) non-RAW file(s) and \(skippedGen) previous output DNG(s).")
            }
            if !raws.isEmpty {
                bursts = [raws]
            }
        }

        guard !bursts.isEmpty else {
            fputs("Error: No valid RAW/DNG bursts with 2+ images found.\n", stderr)
            exit(1)
        }

        print("GPU: \(device.name) | Built-in LibRaw: \(is_libraw_supported() == 1 ? "ON" : "OFF")")

        for (idx, burst) in bursts.enumerated() {
            let target_out_dir = save_in_source
                ? ((burst.first?.deletingLastPathComponent().path ?? out_dir) + "/")
                : out_dir
            if skip_existing && burst_has_existing_output(burst: burst, in: URL(fileURLWithPath: target_out_dir)) {
                print("\n=== Burst \(idx + 1)/\(bursts.count) (\(burst.count) images) [SKIPPED - already processed] ===")
                continue
            }
            print("\n=== Burst \(idx + 1)/\(bursts.count) (\(burst.count) images) -> \(target_out_dir) ===")
            let progress = ProcessingProgress()
            let result = try perform_denoising(
                image_urls: burst,
                progress: progress,
                merging_algorithm: merging_algorithm,
                tile_size: tile_size,
                search_distance: search_distance,
                noise_reduction: noise_reduction,
                exposure_control: exposure_control,
                output_bit_depth: output_bit_depth,
                lucky_imaging: lucky_imaging,
                blur_rejection: blur_rejection,
                derotate_handheld: derotate_handheld,
                super_resolution: super_res,
                creative_mode: creative_mode,
                extra_denoise: extra_denoise,
                denoise_engine: denoise_engine,
                sharpen: sharpen,
                local_shadows: local_shadows,
                highlight_reconstruction: highlight_reconstruction,
                banding_suppression: banding_suppression,
                out_dir: target_out_dir,
                tmp_dir: tmp_dir
            )
            print("Saved: \(result.out_url.path) (\(result.out_width)x\(result.out_height))")
            print(String(format: "Summary: merged=%d/%d, mode=%@, ref=%@, dropped=%d blurry, 8-DOF roll=%.2f°, time=%.2fs",
                         result.sharpness_report.keptIndices.count,
                         result.sharpness_report.entries.count,
                         result.super_res_mode != .off ? "\(result.super_res_mode.rawValue)+IBP" : result.creative_mode.rawValue,
                         result.sharpness_report.originalReferenceFilename,
                         result.sharpness_report.droppedCount,
                         result.max_rotation_deg,
                         result.total_seconds))
        }
    }
}
