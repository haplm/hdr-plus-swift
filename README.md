# Burst Photo Mod v3 (Fork of Burst Photo / hdr-plus-swift)

> **GPL-3.0 Modification Notice:** This repository is a modified fork of [martin-marek/hdr-plus-swift](https://github.com/martin-marek/hdr-plus-swift) (originally created by Martin Marek), substantially extended in 2026 with a full Apple Silicon Metal computational photography pipeline, native LibRaw decoding, handheld multi-frame super-resolution, BM3D + Anscombe denoising, and an Adobe Lightroom Classic plugin. Released under the original **GNU General Public License v3.0** (see [`LICENSE`](LICENSE)).

**Burst Photo Mod v3** brings modern mobile-class computational photography (Google HDR+, Handheld Multi-Frame Super-Resolution, Fourier Burst Accumulation, BM3D, and Local Laplacian Tone Mapping) to dedicated RAW cameras (Sony `.ARW`, Nikon `.NEF`, Canon `.CR2`, Fujifilm `.RAF`, `.DNG`, etc.) natively on macOS Metal GPUs — using pure signal-processing physics with zero AI hallucination.

---

## Key New Features in v3 (vs. Upstream)

### 1. Native RAW Engine & Sensor Pre-Processing
- **Built-in LibRaw Decoding** (`burstphoto/io_dng/dng_sdk_wrapper.cpp`): Directly decodes `.ARW`, `.NEF`, `.CR2`, `.RAF`, etc. without requiring Adobe DNG Converter.
- **Row Banding / FPN Suppression** (`burstphoto/preprocess/preprocess.metal`): Suppresses horizontal shadow banding common on older full-frame sensors.
- **Guided Highlight Reconstruction** (`burstphoto/preprocess/preprocess.metal`): Recovers clipped single-channel highlights linearly using unsaturated channels without magenta clipping.
- **Auto-ISO Noise Calibration** (`burstphoto/merge/frequency.metal`): Measures actual RAW sensor noise via Immerkaer Laplacian tile estimation so high-ISO night bursts (ISO 6400–25600+) merge reliably instead of rejecting comparison frames.

### 2. Handheld Alignment & Frame Selection
- **GPU Lucky Imaging & Blurry Frame Rejection** (`burstphoto/sharpness/`): Automatically scores every frame's sharpness on GPU (Tenengrad gradient energy), picks the sharpest frame as reference, and drops shaken frames (`Off / Auto / 75% / 50%`).
- **8-DOF Projective Homography Alignment** (`burstphoto/align/homography.metal`): Inverse Compositional Lucas-Kanade (ICLK) with Huber-IRLS and Bayer-safe Catmull-Rom warping corrects wrist roll, pitch, yaw, and perspective shifts before tile alignment.

### 3. Advanced Merging, Super-Resolution & Creative Modes
- **Handheld Multi-Frame Super-Resolution + Iterative Back-Projection (IBP)** (`burstphoto/superres/`): Implements Wronski et al. (SIGGRAPH 2019) anisotropic structure-tensor kernel splatting followed by 2 iterations of noise-gated IBP for `1× True-Color` (demosaic-free), `1.5×`, and `2×` (4× MP) 16-bit Linear RGB DNG output.
- **Fourier Burst Accumulation — FBA Deblur** (`burstphoto/merge/fba.metal`): Recovers handheld motion blur (e.g. 1/15s) by combining the sharpest spatial frequencies from every frame ($p = 4.0$).
- **Virtual ND (Handheld Long Exposure)** & **Remove Crowds (Temporal Median)** (`burstphoto/merge/creative.metal`): Aligns static backgrounds with 8-DOF homography, then temporally averages moving water/clouds or takes the exact temporal median to erase moving tourists/cars without a tripod.

### 4. Post-Merge Denoising, Optical Sharpening & Tone Mapping
- **GPU BM3D Collaborative 3D Filter + Generalized Anscombe VST** (`burstphoto/denoise_post/bm3d.metal`): Estimates per-image Poisson gain & read noise, stabilizes variance to $\sigma = 1$, groups 8 matching $4\times 4$ patches, and performs orthonormal 3D Walsh-Hadamard Wiener filtering + WB-aware chroma À-Trous + hot/cold impulse despeckling.
- **Iterative GPU Richardson-Lucy Optical Deconvolution** (`burstphoto/denoise_post/post_denoise.metal`): Noise-gated optical deblurring without ringing halos.
- **Fast Local Laplacian Pyramid Tone Mapping** (`burstphoto/exposure/local_laplacian.metal`): 6-level × 8-reference-intensity Local Laplacian pyramid for halo-free shadow lifting and highlight roll-off.

### 5. Workflow, macOS App, CLI & Lightroom Classic Plugin
- **One-Click Workflow Presets**: `Night Handheld`, `Indigo Night (HDR)`, `Deblur (1/15s)`, `True-Color 1x`, `Super-Res 2x (+IBP)`, `Virtual ND`, `Remove Crowds`.
- **Automatic Recursive Folder Batching**: Point the app (`Choose Folder or RAWs…` / `⌘O` / drag & drop) or CLI (`--auto-group --save-in-source --skip-existing`) at an entire shoot or SD card folder — it automatically splits bursts by EXIF timestamp, camera model, resolution, and orientation, skips single shots and previous outputs, and saves merged DNGs right next to the source RAWs (live-visible in Adobe Lightroom Desktop's *Local* tab).
- **Interactive Before/After Split-Screen Inspector** (`burstphoto/CompareView.swift`): 100%–600% pan/zoom comparison rendered via `CIRAWFilter` with zero macOS denoise/sharpen.
- **Standalone Adobe Lightroom Classic Plugin** (`lrplugin/` → `build/BurstPhotoMod.lrplugin`): Process selected bursts or auto-group an entire selection directly from *Library → Plug-in Extras*, with automatic catalog import and stacking.

---

## Building from Source (macOS, No Xcode Required)

Only Apple Command Line Tools and Homebrew `libraw` are required:

```bash
brew install libraw
bash scripts/build.sh
```

This builds three outputs in `build/`:
1. **`build/Burst Photo Mod.app`** — macOS GUI app
2. **`build/burstphoto-cli`** — Command-line batch processor
3. **`build/BurstPhotoMod.lrplugin`** — Standalone Lightroom Classic plugin (*File → Plug-in Manager → Add*)

### CLI Examples

```bash
# Process a single burst with Night Handheld preset (8-DOF + BM3D + RL)
./build/burstphoto-cli --preset night /path/to/burst_folder

# Recursively find & process all bursts in a trip folder, saving DNGs next to source RAWs
./build/burstphoto-cli --preset night --auto-group --save-in-source --skip-existing /path/to/trip_folder

# 2x Handheld Super-Resolution (+ IBP) Linear RGB DNG
./build/burstphoto-cli --preset sr2x /path/to/burst_folder

# Other presets: night | indigo | deblur | sr1x | sr1.5x | sr2x | nd | crowds
./build/burstphoto-cli --help
```

---

## License & Acknowledgements

- Licensed under the **GNU General Public License v3.0** (`LICENSE`).
- Forked from **[Burst Photo (`martin-marek/hdr-plus-swift`)](https://github.com/martin-marek/hdr-plus-swift)** by Martin Marek.
- This product includes DNG technology under license by Adobe, and optionally links dynamically against [LibRaw](https://www.libraw.org/).
