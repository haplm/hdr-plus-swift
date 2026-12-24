#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build"
OBJ_DIR="$BUILD_DIR/obj"
mkdir -p "$OBJ_DIR/dng_sdk" "$OBJ_DIR/libjpeg" "$OBJ_DIR/wrapper"

LIBRAW_PREFIX=""
if [[ -d "/opt/homebrew/opt/libraw" ]]; then
  LIBRAW_PREFIX="/opt/homebrew/opt/libraw"
elif [[ -d "/usr/local/opt/libraw" ]]; then
  LIBRAW_PREFIX="/usr/local/opt/libraw"
fi

COMMON_DEFINES=(
  -DqDispatchQueueManager=0
  -DqMacOS=1
  -DqWinOS=0
  -DqDNGUseStdInt=1
  -DMacintosh=1
  -DMAC_ENV=1
  -DBIB_MULTI_THREAD=1
  -DENABLE_CPP_DOM_MODEL=0
  -DXML_STATIC=1
  -DHAVE_EXPAT_CONFIG_H=1
  -DXMP_StaticBuild=1
  -DXMP_64=1
  -DqDNGDebug=0
  -DqDNGValidate=1
  -DqDNGValidateTarget=1
  -DqDNGUseLibJPEG=1
)

INCLUDES=(
  -I"$ROOT_DIR/dng_sdk/dng_sdk"
  -I"$ROOT_DIR/dng_sdk/libjpeg"
  -I"$ROOT_DIR/dng_sdk/xmp_headers"
  -I"$ROOT_DIR/burstphoto/io_dng"
)

LIBRAW_LINK_FLAGS=()
WRAPPER_EXTRA_FLAGS=()
if [[ -n "$LIBRAW_PREFIX" ]]; then
  echo "LibRaw detected at: $LIBRAW_PREFIX"
  WRAPPER_EXTRA_FLAGS+=(-DUSE_LIBRAW=1 -I"$LIBRAW_PREFIX/include")
  LIBRAW_LINK_FLAGS+=(-L"$LIBRAW_PREFIX/lib" -lraw_r -Xlinker -rpath -Xlinker "$LIBRAW_PREFIX/lib")
else
  echo "Warning: LibRaw not found; building without built-in LibRaw support."
fi

JOBS="$(sysctl -n hw.ncpu)"

echo "1/4 Building DNG SDK + wrapper..."
PIDS=()
for src in "$ROOT_DIR"/dng_sdk/libjpeg/*.c; do
  base="$(basename "$src" .c)"
  out="$OBJ_DIR/libjpeg/$base.o"
  if [[ ! -f "$out" || "$src" -nt "$out" ]]; then
    clang -O2 -w "${COMMON_DEFINES[@]}" "${INCLUDES[@]}" -c "$src" -o "$out" &
    PIDS+=($!)
    if (( ${#PIDS[@]} >= JOBS )); then wait "${PIDS[0]}"; PIDS=("${PIDS[@]:1}"); fi
  fi
done
for pid in ${PIDS[@]+"${PIDS[@]}"}; do wait "$pid"; done

PIDS=()
for src in "$ROOT_DIR"/dng_sdk/dng_sdk/*.cpp; do
  base="$(basename "$src" .cpp)"
  if [[ "$base" == "dng_validate" || "$base" == "dng_lossless_jpeg_shared" ]]; then continue; fi
  out="$OBJ_DIR/dng_sdk/$base.o"
  if [[ ! -f "$out" || "$src" -nt "$out" ]]; then
    clang++ -O2 -std=c++11 -w "${COMMON_DEFINES[@]}" "${INCLUDES[@]}" -c "$src" -o "$out" &
    PIDS+=($!)
    if (( ${#PIDS[@]} >= JOBS )); then wait "${PIDS[0]}"; PIDS=("${PIDS[@]:1}"); fi
  fi
done
for pid in ${PIDS[@]+"${PIDS[@]}"}; do wait "$pid"; done

clang++ -O2 -std=c++11 -w "${COMMON_DEFINES[@]}" "${INCLUDES[@]}" "${WRAPPER_EXTRA_FLAGS[@]}" \
  -c "$ROOT_DIR/burstphoto/io_dng/dng_sdk_wrapper.cpp" \
  -o "$OBJ_DIR/wrapper/dng_sdk_wrapper.o"

ar rcs "$BUILD_DIR/libdngsdk.a" "$OBJ_DIR"/libjpeg/*.o "$OBJ_DIR"/dng_sdk/*.o "$OBJ_DIR"/wrapper/dng_sdk_wrapper.o

COMMON_SWIFT_FILES=(
  "$ROOT_DIR/burstphoto/denoise.swift"
  "$ROOT_DIR/burstphoto/preprocess/preprocess.swift"
  "$ROOT_DIR/burstphoto/align/align.swift"
  "$ROOT_DIR/burstphoto/align/derotate.swift"
  "$ROOT_DIR/burstphoto/align/homography.swift"
  "$ROOT_DIR/burstphoto/denoise_post/post_denoise.swift"
  "$ROOT_DIR/burstphoto/denoise_post/bm3d.swift"
  "$ROOT_DIR/burstphoto/exposure/exposure.swift"
  "$ROOT_DIR/burstphoto/exposure/local_tone.swift"
  "$ROOT_DIR/burstphoto/exposure/local_laplacian.swift"
  "$ROOT_DIR/burstphoto/io_dng/io_dng_sdk.swift"
  "$ROOT_DIR/burstphoto/merge/frequency.swift"
  "$ROOT_DIR/burstphoto/merge/spatial.swift"
  "$ROOT_DIR/burstphoto/merge/fba.swift"
  "$ROOT_DIR/burstphoto/merge/creative.swift"
  "$ROOT_DIR/burstphoto/misc/burst_grouper.swift"
  "$ROOT_DIR/burstphoto/misc/helpers.swift"
  "$ROOT_DIR/burstphoto/misc/metal_loader.swift"
  "$ROOT_DIR/burstphoto/sharpness/sharpness.swift"
  "$ROOT_DIR/burstphoto/superres/superres.swift"
  "$ROOT_DIR/burstphoto/texture/texture.swift"
)

SWIFT_COMMON_FLAGS=(
  -O
  -swift-version 5
  -import-objc-header "$ROOT_DIR/burstphoto/io_dng/bridging_header.h"
  -L"$BUILD_DIR"
  -L"$ROOT_DIR/dng_sdk/xmp_lib"
  -ldngsdk
  -lXMPFilesStaticRelease
  -lXMPCoreStaticRelease
  "${LIBRAW_LINK_FLAGS[@]}"
  -lc++
  -lz
  -framework Metal
  -framework MetalKit
  -framework MetalPerformanceShaders
  -framework ImageIO
  -framework CoreServices
  -framework CoreImage
  -framework Carbon
  -framework Cocoa
  -framework SwiftUI
  -parse-as-library
)

echo "2/4 Building CLI binary (build/burstphoto-cli)..."
swiftc "${SWIFT_COMMON_FLAGS[@]}" \
  "${COMMON_SWIFT_FILES[@]}" \
  "$ROOT_DIR/burstphoto/cli.swift" \
  -o "$BUILD_DIR/burstphoto-cli"

echo "3/4 Copying Metal shaders for CLI..."
rm -rf "$BUILD_DIR/Shaders"
mkdir -p "$BUILD_DIR/Shaders"
cp "$ROOT_DIR"/burstphoto/preprocess/preprocess.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/align/align.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/align/derotate.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/align/homography.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/denoise_post/post_denoise.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/denoise_post/bm3d.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/exposure/exposure.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/exposure/local_tone.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/exposure/local_laplacian.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/merge/frequency.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/merge/spatial.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/merge/fba.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/merge/creative.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/sharpness/sharpness.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/superres/superres.metal "$BUILD_DIR/Shaders/"
cp "$ROOT_DIR"/burstphoto/texture/texture.metal "$BUILD_DIR/Shaders/"

echo "4/4 Building macOS app bundle (build/Burst Photo Mod.app)..."
APP_BUNDLE="$BUILD_DIR/Burst Photo Mod.app"
rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources/Shaders"

swiftc "${SWIFT_COMMON_FLAGS[@]}" \
  "${COMMON_SWIFT_FILES[@]}" \
  "$ROOT_DIR/burstphoto/App.swift" \
  "$ROOT_DIR/burstphoto/ContentView.swift" \
  "$ROOT_DIR/burstphoto/CompareView.swift" \
  -o "$APP_BUNDLE/Contents/MacOS/BurstPhotoMod"

cp "$BUILD_DIR/Shaders/"*.metal "$APP_BUNDLE/Contents/Resources/Shaders/"

# Build AppIcon.icns from existing PNG iconset if iconutil is available
ICONSET_DIR="$BUILD_DIR/AppIcon.iconset"
rm -rf "$ICONSET_DIR"
mkdir -p "$ICONSET_DIR"
SRC_ICONS="$ROOT_DIR/burstphoto/Assets.xcassets/AppIcon.appiconset"
if [[ -d "$SRC_ICONS" ]]; then
  cp "$SRC_ICONS/icon_16x16.png" "$ICONSET_DIR/icon_16x16.png" 2>/dev/null || true
  cp "$SRC_ICONS/icon_32x32.png" "$ICONSET_DIR/icon_16x16@2x.png" 2>/dev/null || true
  cp "$SRC_ICONS/icon_32x32.png" "$ICONSET_DIR/icon_32x32.png" 2>/dev/null || true
  cp "$SRC_ICONS/icon_128x128.png" "$ICONSET_DIR/icon_128x128.png" 2>/dev/null || true
  cp "$SRC_ICONS/icon_128x128@2x.png" "$ICONSET_DIR/icon_128x128@2x.png" 2>/dev/null || true
  cp "$SRC_ICONS/icon_256x256.png" "$ICONSET_DIR/icon_256x256.png" 2>/dev/null || true
  cp "$SRC_ICONS/icon_512x512.png" "$ICONSET_DIR/icon_256x256@2x.png" 2>/dev/null || true
  cp "$SRC_ICONS/icon_512x512.png" "$ICONSET_DIR/icon_512x512.png" 2>/dev/null || true
  iconutil -c icns "$ICONSET_DIR" -o "$APP_BUNDLE/Contents/Resources/AppIcon.icns" 2>/dev/null || true
fi

cat > "$APP_BUNDLE/Contents/Info.plist" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>Burst Photo Mod</string>
    <key>CFBundleExecutable</key>
    <string>BurstPhotoMod</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>local.burstphoto.mod</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Burst Photo Mod</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>3.0.0</string>
    <key>CFBundleVersion</key>
    <string>300</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.photography</string>
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

echo "5/5 Building standalone Lightroom Classic plugin (build/BurstPhotoMod.lrplugin)..."
LR_PLUGIN="$BUILD_DIR/BurstPhotoMod.lrplugin"
rm -rf "$LR_PLUGIN"
mkdir -p "$LR_PLUGIN/bin/Shaders"
cp "$ROOT_DIR"/lrplugin/*.lua "$LR_PLUGIN/"
cp "$BUILD_DIR/burstphoto-cli" "$LR_PLUGIN/bin/burstphoto-cli"
chmod +x "$LR_PLUGIN/bin/burstphoto-cli"
cp "$BUILD_DIR/Shaders/"*.metal "$LR_PLUGIN/bin/Shaders/"

echo "Build complete!"
echo "  CLI:       $BUILD_DIR/burstphoto-cli"
echo "  App:       $APP_BUNDLE"
echo "  LR Plugin: $LR_PLUGIN"
