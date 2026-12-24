import SwiftUI
import AppKit

enum WorkflowPreset: String, CaseIterable {
    case nightHandheld = "Night Handheld"
    case indigoNight   = "Indigo Night (HDR)"
    case deblur        = "Deblur (1/15s)"
    case trueColor1x   = "True-Color 1x"
    case superRes2x    = "Super-Res 2x (+IBP)"
    case virtualND     = "Virtual ND (Long Exp)"
    case crowdRemoval  = "Remove Crowds (Median)"
    case custom        = "Custom"

    var subtitle: String {
        switch self {
        case .nightHandheld: return "8-DOF align • Auto-ISO Wiener • BM3D+Anscombe • RL"
        case .indigoNight:   return "Night Handheld + Local Laplacian halo-free tone map"
        case .deblur:        return "Fourier Burst Accumulation • recovers handheld motion blur"
        case .trueColor1x:   return "Demosaic-free 1× Linear RGB • Wronski + IBP • zero moiré"
        case .superRes2x:    return "2× Handheld Super-Res (4× MP) • Wronski + 2-iter IBP"
        case .virtualND:     return "8-DOF static align • silky water & clouds without tripod"
        case .crowdRemoval:  return "8-DOF static align • temporal median erases tourists/cars"
        case .custom:        return "Custom settings configured in Preferences (⌘,)"
        }
    }
}

enum OutputLocationMode: String, CaseIterable {
    case sameFolder      = "Next to source RAWs"
    case burstSubfolder  = "BurstPhoto/ subfolder"
    case picturesFolder  = "~/Pictures/Burst Photo/"
}

class AppSettings: ObservableObject {
    @AppStorage("active_preset") var active_preset: String = WorkflowPreset.nightHandheld.rawValue
    @AppStorage("output_location") var output_location: String = OutputLocationMode.sameFolder.rawValue
    @AppStorage("skip_existing_bursts") var skip_existing_bursts: Bool = true
    @AppStorage("scan_subfolders") var scan_subfolders: Bool = true
    @AppStorage("tile_size") var tile_size: String = "Medium"
    @AppStorage("search_distance") var search_distance: String = "Medium"
    @AppStorage("merging_algorithm") var merging_algorithm: String = "Higher quality"
    @AppStorage("noise_reduction") var noise_reduction: Double = 13.0
    @AppStorage("exposure_control") var exposure_control: String = " Linear (full bit range)"
    @AppStorage("output_bit_depth") var output_bit_depth: String = "Native"

    // Handheld & v3 Computational Photography
    @AppStorage("lucky_imaging") var lucky_imaging: Bool = true
    @AppStorage("blur_rejection") var blur_rejection: String = BlurRejectionMode.auto.rawValue
    @AppStorage("derotate_handheld") var derotate_handheld: Bool = true
    @AppStorage("super_resolution") var super_resolution: String = SuperResolutionMode.off.rawValue
    @AppStorage("creative_mode") var creative_mode: String = CreativeMergeMode.none.rawValue
    @AppStorage("extra_denoise") var extra_denoise: String = ExtraDenoiseLevel.medium.rawValue
    @AppStorage("denoise_engine") var denoise_engine: String = DenoiseEngine.bm3dAnscombe.rawValue
    @AppStorage("detail_sharpen") var detail_sharpen: String = SharpenLevel.medium.rawValue
    @AppStorage("local_shadows") var local_shadows: String = LocalShadowMode.off.rawValue
    @AppStorage("highlight_reconstruction") var highlight_reconstruction: Bool = true
    @AppStorage("banding_suppression") var banding_suppression: Bool = true
    @AppStorage("auto_group_bursts") var auto_group_bursts: Bool = true
    @AppStorage("auto_group_gap") var auto_group_gap: Double = 2.5

    func applyPreset(_ preset: WorkflowPreset) {
        active_preset = preset.rawValue
        if preset == .custom { return }

        // Common high-quality defaults
        merging_algorithm = "Higher quality"
        lucky_imaging = true
        derotate_handheld = true
        denoise_engine = DenoiseEngine.bm3dAnscombe.rawValue
        highlight_reconstruction = true
        banding_suppression = true
        noise_reduction = 13.0

        switch preset {
        case .nightHandheld:
            super_resolution = SuperResolutionMode.off.rawValue
            creative_mode = CreativeMergeMode.none.rawValue
            extra_denoise = ExtraDenoiseLevel.medium.rawValue
            detail_sharpen = SharpenLevel.medium.rawValue
            local_shadows = LocalShadowMode.off.rawValue
            blur_rejection = BlurRejectionMode.auto.rawValue
        case .indigoNight:
            super_resolution = SuperResolutionMode.off.rawValue
            creative_mode = CreativeMergeMode.none.rawValue
            extra_denoise = ExtraDenoiseLevel.medium.rawValue
            detail_sharpen = SharpenLevel.medium.rawValue
            local_shadows = LocalShadowMode.medium.rawValue
            blur_rejection = BlurRejectionMode.auto.rawValue
        case .deblur:
            super_resolution = SuperResolutionMode.off.rawValue
            creative_mode = CreativeMergeMode.fbaDeblur.rawValue
            extra_denoise = ExtraDenoiseLevel.medium.rawValue
            detail_sharpen = SharpenLevel.medium.rawValue
            local_shadows = LocalShadowMode.off.rawValue
            blur_rejection = BlurRejectionMode.off.rawValue
        case .trueColor1x:
            super_resolution = SuperResolutionMode.trueColor1x.rawValue
            creative_mode = CreativeMergeMode.none.rawValue
            extra_denoise = ExtraDenoiseLevel.medium.rawValue
            detail_sharpen = SharpenLevel.subtle.rawValue
            local_shadows = LocalShadowMode.off.rawValue
            blur_rejection = BlurRejectionMode.auto.rawValue
        case .superRes2x:
            super_resolution = SuperResolutionMode.scale2x.rawValue
            creative_mode = CreativeMergeMode.none.rawValue
            extra_denoise = ExtraDenoiseLevel.medium.rawValue
            detail_sharpen = SharpenLevel.subtle.rawValue
            local_shadows = LocalShadowMode.off.rawValue
            blur_rejection = BlurRejectionMode.auto.rawValue
        case .virtualND:
            super_resolution = SuperResolutionMode.off.rawValue
            creative_mode = CreativeMergeMode.virtualND.rawValue
            extra_denoise = ExtraDenoiseLevel.low.rawValue
            detail_sharpen = SharpenLevel.subtle.rawValue
            local_shadows = LocalShadowMode.off.rawValue
            blur_rejection = BlurRejectionMode.off.rawValue
        case .crowdRemoval:
            super_resolution = SuperResolutionMode.off.rawValue
            creative_mode = CreativeMergeMode.crowdRemoval.rawValue
            extra_denoise = ExtraDenoiseLevel.low.rawValue
            detail_sharpen = SharpenLevel.subtle.rawValue
            local_shadows = LocalShadowMode.off.rawValue
            blur_rejection = BlurRejectionMode.off.rawValue
        case .custom:
            break
        }
    }
}

class AppViewModel: ObservableObject {
    @Published var app_state: AppState = .main
    @Published var image_urls: [URL] = []
    @Published var last_input_urls: [URL] = []
    @Published var my_alert = MyAlert()
    @Published var saved_urls: [URL] = []
    @Published var last_ref_url: URL? = nil
    @Published var run_summary: String = ""
    @Published var drop_active: Bool = false
    @Published var user_changing_nr: Bool = false
    @Published var skip_haptic_feedback: Bool = false
    let progress = ProcessingProgress()
    var compareWindow: NSWindow? = nil

    func resetToMain() {
        guard app_state != .processing else { return }
        drop_active = false
        app_state = .main
    }

    func chooseFolderOrFiles(settings: AppSettings) {
        guard app_state != .processing else { return }
        let panel = NSOpenPanel()
        panel.title = "Select Folder or RAW Bursts"
        panel.message = "Choose a folder (e.g. SD card or trip folder) to automatically find & process all RAW bursts inside."
        panel.prompt = "Process"
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK, !panel.urls.isEmpty {
            let runner = MyDropDelegate(settings: settings, vm: self, progress: progress)
            runner.processURLs(panel.urls)
        }
    }

    func openSavedInLightroom() {
        guard !saved_urls.isEmpty else { return }
        let lrCandidates = [
            "/Applications/Adobe Lightroom/Adobe Lightroom.app",
            "/Applications/Adobe Lightroom CC/Adobe Lightroom CC.app",
            "/Applications/Adobe Lightroom Classic/Adobe Lightroom Classic.app"
        ]
        for path in lrCandidates {
            if FileManager.default.fileExists(atPath: path) {
                let appURL = URL(fileURLWithPath: path)
                let cfg = NSWorkspace.OpenConfiguration()
                NSWorkspace.shared.open(saved_urls, withApplicationAt: appURL, configuration: cfg, completionHandler: nil)
                return
            }
        }
        if let first = saved_urls.first {
            NSWorkspace.shared.open(first)
        }
    }

    func openCompareWindow() {
        guard let beforeURL = last_ref_url, let afterURL = saved_urls.first else { return }
        compareWindow?.close()

        let cvm = CompareViewModel()
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1120, height: 740),
            styleMask: [.titled, .closable, .resizable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Before / After — \(afterURL.lastPathComponent)"
        window.isReleasedWhenClosed = false
        window.center()

        let view = CompareWindowView(
            vm: cvm,
            beforeTitle: beforeURL.lastPathComponent,
            afterTitle: afterURL.lastPathComponent,
            summary: run_summary,
            onClose: { [weak window] in window?.close() }
        )
        window.contentView = NSHostingView(rootView: view)
        window.makeKeyAndOrderFront(nil)
        self.compareWindow = window
        cvm.loadImages(beforeURL: beforeURL, afterURL: afterURL)
    }
}

class AppDelegate: NSObject, NSApplicationDelegate {
    let settings = AppSettings()
    let viewModel = AppViewModel()
    
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }
    
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSWindow.allowsAutomaticWindowTabbing = false
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        
        let outDir = NSHomeDirectory() + "/Pictures/Burst Photo/"
        if !FileManager.default.fileExists(atPath: outDir) {
            try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true, attributes: nil)
        }
        
        let tmpDir = outDir + ".dngs/"
        var isDirectory: ObjCBool = true
        if FileManager.default.fileExists(atPath: tmpDir, isDirectory: &isDirectory) {
            try? FileManager.default.removeItem(atPath: tmpDir)
        }
        try? FileManager.default.createDirectory(atPath: tmpDir, withIntermediateDirectories: true)
    }
    
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        try? FileManager.default.removeItem(atPath: NSHomeDirectory() + "/Pictures/Burst Photo/.dngs/")
        return .terminateNow
    }
}

extension Scene {
    func windowResizabilityContentSize() -> some Scene {
        if #available(macOS 13.0, *) {
            return windowResizability(.contentSize)
        } else {
            return self
        }
    }
}

@main
struct burstphotoApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    
    var body: some Scene {
        WindowGroup {
            ContentView(settings: appDelegate.settings, vm: appDelegate.viewModel, progress: appDelegate.viewModel.progress)
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.willUpdateNotification), perform: { _ in disable_window_resizing()})
                .onAppear {initialize_xmp_sdk()}
                .onDisappear {terminate_xmp_sdk()}
        }
        .windowStyle(HiddenTitleBarWindowStyle())
        .windowResizabilityContentSize()
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Folder / Bursts…") {
                    appDelegate.viewModel.chooseFolderOrFiles(settings: appDelegate.settings)
                }
                .keyboardShortcut("o", modifiers: .command)

                Button("Back to Presets") {
                    appDelegate.viewModel.resetToMain()
                }
                .keyboardShortcut("n", modifiers: .command)
            }
            CommandGroup(replacing: .help) {
                Button(action: {NSWorkspace.shared.open(URL(string: "https://burst.photo/help/")!)}) {
                    Text("Burst Photo Help")
                }
            }
        }
        Settings {
            SettingsView(settings: appDelegate.settings, vm: appDelegate.viewModel)
        }
    }
    
    func disable_window_resizing() {
        for window in NSApplication.shared.windows {
            if window === appDelegate.viewModel.compareWindow { continue }
            if let zoom_button = window.standardWindowButton(NSWindow.ButtonType.zoomButton) {
                zoom_button.isHidden = true
            }
            window.collectionBehavior = .fullScreenNone
        }
    }
}
