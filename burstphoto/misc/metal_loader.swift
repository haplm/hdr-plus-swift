import Foundation
import Metal

/// Loads the Metal shader library either from a precompiled `.metallib` (Xcode builds)
/// or by compiling the bundled `.metal` shader sources at runtime (Command Line Tools builds).
func load_metal_library(device: MTLDevice) -> MTLLibrary {
    if let defaultLib = device.makeDefaultLibrary() {
        return defaultLib
    }

    let shaderSubpaths = [
        "align/align.metal",
        "align/derotate.metal",
        "align/homography.metal",
        "denoise_post/post_denoise.metal",
        "denoise_post/bm3d.metal",
        "exposure/exposure.metal",
        "exposure/local_tone.metal",
        "exposure/local_laplacian.metal",
        "merge/frequency.metal",
        "merge/spatial.metal",
        "merge/fba.metal",
        "merge/creative.metal",
        "preprocess/preprocess.metal",
        "sharpness/sharpness.metal",
        "superres/superres.metal",
        "texture/texture.metal",
    ]
    let flatNames = [
        "align.metal",
        "derotate.metal",
        "homography.metal",
        "post_denoise.metal",
        "bm3d.metal",
        "exposure.metal",
        "local_tone.metal",
        "local_laplacian.metal",
        "frequency.metal",
        "spatial.metal",
        "fba.metal",
        "creative.metal",
        "preprocess.metal",
        "sharpness.metal",
        "superres.metal",
        "texture.metal",
    ]

    let fm = FileManager.default
    var candidateRoots: [URL] = []

    if let resURL = Bundle.main.resourceURL {
        candidateRoots.append(resURL.appendingPathComponent("Shaders"))
        candidateRoots.append(resURL)
    }
    let execDir = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
    candidateRoots.append(execDir.appendingPathComponent("Shaders"))
    candidateRoots.append(execDir.appendingPathComponent("../burstphoto").standardized)
    candidateRoots.append(URL(fileURLWithPath: fm.currentDirectoryPath).appendingPathComponent("burstphoto"))
    if let envDir = ProcessInfo.processInfo.environment["BURSTPHOTO_SHADERS_DIR"] {
        candidateRoots.append(URL(fileURLWithPath: envDir))
    }

    var combinedSource = """
    #include <metal_stdlib>
    using namespace metal;

    constant uint UINT16_MAX_VAL = 65535;
    constant float PI = 3.14159265358979323846f;
    constant half FLOAT16_ZERO_VAL = half(0);
    constant half FLOAT16_MIN_VAL = half(-65504);
    constant half FLOAT16_MAX_VAL = half(65504);
    constant half FLOAT16_05_VAL = half(0.5f);

    """

    var loadedCount = 0
    for root in candidateRoots {
        var found: [URL] = []
        for sub in shaderSubpaths {
            let u = root.appendingPathComponent(sub)
            if fm.fileExists(atPath: u.path) {
                found.append(u)
            }
        }
        if found.count == shaderSubpaths.count {
            for u in found {
                if let text = try? String(contentsOf: u, encoding: .utf8) {
                    combinedSource += "\n// === \(u.lastPathComponent) ===\n"
                    combinedSource += strip_metal_includes(text)
                    loadedCount += 1
                }
            }
            break
        }
        found.removeAll()
        for name in flatNames {
            let u = root.appendingPathComponent(name)
            if fm.fileExists(atPath: u.path) {
                found.append(u)
            }
        }
        if found.count == flatNames.count {
            for u in found {
                if let text = try? String(contentsOf: u, encoding: .utf8) {
                    combinedSource += "\n// === \(u.lastPathComponent) ===\n"
                    combinedSource += strip_metal_includes(text)
                    loadedCount += 1
                }
            }
            break
        }
    }

    guard loadedCount == shaderSubpaths.count else {
        fatalError("Failed to locate Metal shader source files (\(loadedCount)/\(shaderSubpaths.count)). Checked: \(candidateRoots.map { $0.path })")
    }

    let options = MTLCompileOptions()
    if #available(macOS 15.0, *) {
        options.mathMode = .fast
    } else {
        options.fastMathEnabled = true
    }
    do {
        return try device.makeLibrary(source: combinedSource, options: options)
    } catch {
        fatalError("Failed to compile Metal shaders at runtime: \(error)")
    }
}

private func strip_metal_includes(_ source: String) -> String {
    return source
        .split(separator: "\n", omittingEmptySubsequences: false)
        .filter { line in
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            return !trimmed.hasPrefix("#include") && !trimmed.hasPrefix("using namespace metal")
        }
        .joined(separator: "\n")
}
