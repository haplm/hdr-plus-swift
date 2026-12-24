import SwiftUI
import AppKit
import CoreImage

class CompareViewModel: ObservableObject {
    @Published var isLoading: Bool = true
    @Published var beforeImage: NSImage? = nil
    @Published var afterImage: NSImage? = nil
    @Published var splitFraction: CGFloat = 0.5
    @Published var zoomScale: CGFloat = 1.0
    @Published var panOffset: CGSize = .zero
    @Published var dragStartOffset: CGSize = .zero
    @Published var showOriginalOnly: Bool = false
    @Published var errorMessage: String? = nil

    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    func loadImages(beforeURL: URL, afterURL: URL) {
        isLoading = true
        errorMessage = nil
        beforeImage = nil
        afterImage = nil
        zoomScale = 1.0
        panOffset = .zero
        dragStartOffset = .zero
        splitFraction = 0.5

        DispatchQueue.global(qos: .userInitiated).async {
            let bImg = self.renderRAW(url: beforeURL)
            let aImg = self.renderRAW(url: afterURL)
            DispatchQueue.main.async {
                self.beforeImage = bImg
                self.afterImage = aImg
                if bImg == nil || aImg == nil {
                    self.errorMessage = "Could not render preview for one of the RAW/DNG files."
                }
                self.isLoading = false
            }
        }
    }

    private func renderRAW(url: URL) -> NSImage? {
        guard let filter = CIFilter(imageURL: url, options: [
            CIRAWFilterOption.scaleFactor: 1.0,
            CIRAWFilterOption.enableVendorLensCorrection: true,
            CIRAWFilterOption.luminanceNoiseReductionAmount: 0.0,
            CIRAWFilterOption.colorNoiseReductionAmount: 0.0,
            CIRAWFilterOption.enableSharpening: false,
        ]) else {
            return NSImage(contentsOf: url)
        }
        guard let output = filter.outputImage else { return NSImage(contentsOf: url) }
        // Cap preview dimension to 3600px on long edge so interactive 60fps pan/wipe is instant even for 96MP Super-Res
        let extent = output.extent
        let longEdge = max(extent.width, extent.height)
        var finalCI = output
        if longEdge > 3600 {
            let scale = 3600.0 / longEdge
            finalCI = output.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }
        guard let cgImg = ciContext.createCGImage(finalCI, from: finalCI.extent) else {
            return NSImage(contentsOf: url)
        }
        return NSImage(cgImage: cgImg, size: NSSize(width: cgImg.width, height: cgImg.height))
    }
}

struct CompareWindowView: View {
    @ObservedObject var vm: CompareViewModel
    let beforeTitle: String
    let afterTitle: String
    let summary: String
    let onClose: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            // Top toolbar
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Before / After Inspector")
                        .font(.system(size: 14, weight: .semibold))
                    Text(summary)
                        .font(.system(size: 11))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }

                Spacer()

                HStack(spacing: 6) {
                    zoomButton("Fit", scale: 1.0)
                    zoomButton("200%", scale: 2.0)
                    zoomButton("400%", scale: 4.0)
                    zoomButton("600%", scale: 6.0)
                }

                Button(action: {
                    vm.showOriginalOnly.toggle()
                }) {
                    Text(vm.showOriginalOnly ? "Showing: Original" : "Toggle Original")
                        .font(.system(size: 12, weight: .medium))
                }

                Button("Done") { onClose() }
                    .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .background(Color(NSColor.windowBackgroundColor))

            Divider()

            // Main split-screen image canvas
            GeometryReader { geo in
                ZStack {
                    Color.black

                    if vm.isLoading {
                        VStack(spacing: 10) {
                            ProgressView()
                            Text("Rendering 1:1 RAW preview (zero macOS denoise)...")
                                .font(.system(size: 12))
                                .foregroundColor(.secondary)
                        }
                    } else if let err = vm.errorMessage {
                        Text(err).foregroundColor(.red)
                    } else if let bImg = vm.beforeImage, let aImg = vm.afterImage {
                        let splitX = vm.showOriginalOnly ? geo.size.width : (geo.size.width * vm.splitFraction)

                        // After (full background)
                        Image(nsImage: aImg)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .frame(width: geo.size.width, height: geo.size.height)
                            .scaleEffect(vm.zoomScale)
                            .offset(vm.panOffset)

                        // Before (clipped to left of splitX)
                        Image(nsImage: bImg)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .frame(width: geo.size.width, height: geo.size.height)
                            .scaleEffect(vm.zoomScale)
                            .offset(vm.panOffset)
                            .mask(
                                HStack(spacing: 0) {
                                    Rectangle().frame(width: max(0, splitX))
                                    Spacer(minLength: 0)
                                }
                            )

                        // Split divider line & handle
                        if !vm.showOriginalOnly {
                            ZStack {
                                Rectangle()
                                    .fill(Color.white.opacity(0.9))
                                    .frame(width: 2, height: geo.size.height)
                                    .shadow(color: .black.opacity(0.7), radius: 2)

                                Circle()
                                    .fill(Color.white)
                                    .frame(width: 28, height: 28)
                                    .shadow(color: .black.opacity(0.5), radius: 3)
                                    .overlay(
                                        Image(systemName: "arrow.left.and.right")
                                            .font(.system(size: 11, weight: .bold))
                                            .foregroundColor(.black)
                                    )
                            }
                            .position(x: splitX, y: geo.size.height / 2)
                            .gesture(
                                DragGesture(minimumDistance: 0)
                                    .onChanged { val in
                                        vm.splitFraction = min(0.98, max(0.02, val.location.x / max(1, geo.size.width)))
                                    }
                            )
                        }

                        // Corner labels
                        VStack {
                            HStack {
                                Text("BEFORE (1 RAW: \(beforeTitle))")
                                    .font(.system(size: 11, weight: .semibold))
                                    .padding(.horizontal, 8).padding(.vertical, 4)
                                    .background(Color.black.opacity(0.65))
                                    .foregroundColor(.white)
                                    .cornerRadius(5)
                                Spacer()
                                Text("AFTER (\(afterTitle))")
                                    .font(.system(size: 11, weight: .semibold))
                                    .padding(.horizontal, 8).padding(.vertical, 4)
                                    .background(Color.accentColor.opacity(0.85))
                                    .foregroundColor(.white)
                                    .cornerRadius(5)
                            }
                            .padding(12)
                            Spacer()
                            Text("Drag handle to wipe • Drag image to pan when zoomed • Zero macOS denoise applied to preview")
                                .font(.system(size: 11))
                                .padding(.horizontal, 10).padding(.vertical, 4)
                                .background(Color.black.opacity(0.6))
                                .foregroundColor(.white.opacity(0.85))
                                .cornerRadius(5)
                                .padding(.bottom, 10)
                        }
                        .allowsHitTesting(false)
                    }
                }
                .clipped()
                .contentShape(Rectangle())
                .gesture(
                    DragGesture()
                        .onChanged { val in
                            if vm.zoomScale > 1.01 {
                                vm.panOffset = CGSize(
                                    width: vm.dragStartOffset.width + val.translation.width,
                                    height: vm.dragStartOffset.height + val.translation.height
                                )
                            } else {
                                vm.splitFraction = min(0.98, max(0.02, val.location.x / max(1, geo.size.width)))
                            }
                        }
                        .onEnded { _ in
                            vm.dragStartOffset = vm.panOffset
                        }
                )
            }
        }
        .frame(minWidth: 960, minHeight: 640)
    }

    private func zoomButton(_ label: String, scale: CGFloat) -> some View {
        Button(action: {
            vm.zoomScale = scale
            if scale <= 1.0 {
                vm.panOffset = .zero
                vm.dragStartOffset = .zero
            }
        }) {
            Text(label)
                .font(.system(size: 11, weight: abs(vm.zoomScale - scale) < 0.1 ? .bold : .regular))
        }
    }
}
