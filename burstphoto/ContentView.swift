import SwiftUI


enum AppState {
    case main, processing, image_saved
}

struct MyAlert {
    var show: Bool = false
    var title: String?
    var message: String?
    var dismiss_button: Alert.Button?
}


struct ContentView: View {
    @ObservedObject var settings: AppSettings
    @ObservedObject var vm: AppViewModel
    @ObservedObject var progress: ProcessingProgress
    
    var body: some View {
        let drop_delegate = MyDropDelegate(
            settings: settings,
            vm: vm,
            progress: progress
        )
        
        Group {
            switch vm.app_state {
            case .main:
                MainView(settings: settings, vm: vm, drop_active: $vm.drop_active)
                    .onDrop(of: ["public.file-url"], delegate: drop_delegate)
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(vm.drop_active ? Color.accentColor : Color.clear, lineWidth: 5).opacity(0.5))
                    .ignoresSafeArea()
            case .processing:
                ProcessingView(progress: progress)
            case .image_saved:
                ImageSavedView(settings: settings, vm: vm, progress: progress, drop_active: $vm.drop_active)
                    .onDrop(of: ["public.file-url"], delegate: drop_delegate)
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(vm.drop_active ? Color.accentColor : Color.clear, lineWidth: 5).opacity(0.5))
                    .ignoresSafeArea()
            }
        }
        .alert(isPresented: $vm.my_alert.show, content: {
            return Alert(
                title: Text(vm.my_alert.title ?? "Error"),
                message: Text(vm.my_alert.message ?? ""),
                dismissButton: vm.my_alert.dismiss_button ?? .default(Text("OK"))
            )
        })
        .onReceive(progress.$show_nonbayer_hq_alert, perform: { val in
            if val {
                vm.my_alert.title = "Higher quality not supported"
                vm.my_alert.message = "Your camera only supports the \"Fast\" merging algorithm. Press OK to continue."
                vm.my_alert.dismiss_button = .default(Text("OK"))
                vm.my_alert.show = true
                settings.merging_algorithm = "Fast"
            }
        })
        .onReceive(progress.$show_nonbayer_exposure_alert, perform: { val in
            if val {
                vm.my_alert.title = "Exposure control not supported"
                vm.my_alert.message = "Exposure control is not supported for your camera sensor. Press OK to disable it."
                vm.my_alert.dismiss_button = .default(Text("OK"))
                vm.my_alert.show = true
                settings.exposure_control = " Off"
            }
        })
        .onReceive(progress.$show_nonbayer_bit_depth_alert, perform: { val in
            if val {
                vm.my_alert.title = "16 bit output bit depth not supported"
                vm.my_alert.message = "Your camera only supports the \"Native\" output bit depth."
                vm.my_alert.dismiss_button = .default(Text("OK"))
                vm.my_alert.show = true
                settings.output_bit_depth = "Native"
            }
        })
        .onReceive(progress.$show_exposure_bit_depth_alert, perform: { val in
            if val {
                vm.my_alert.title = "16 bit output bit depth not supported"
                vm.my_alert.message = "16-bit scaling requires Exposure Control to be enabled."
                vm.my_alert.dismiss_button = .default(Text("OK"))
                vm.my_alert.show = true
                settings.output_bit_depth = "Native"
            }
        })
        .frame(width: 420, height: 500)
    }
}


struct DropIcon: View {
    @Binding var drop_active: Bool
    
    var body: some View {
        if let nsImg = NSImage(named: NSImage.Name("drop_icon")) {
            Image(nsImage: nsImg)
                .resizable()
                .renderingMode(.template)
                .foregroundColor(.primary)
                .opacity(drop_active ? 0.65 : 0.4)
                .frame(width: 130, height: 130)
        } else {
            Image(systemName: "photo.stack.fill")
                .resizable()
                .scaledToFit()
                .foregroundColor(drop_active ? .accentColor : .primary)
                .opacity(drop_active ? 0.8 : 0.35)
                .frame(width: 112, height: 112)
        }
    }
}


struct BadgePill: View {
    let text: String
    let color: Color
    var body: some View {
        Text(text)
            .font(.system(size: 10, weight: .semibold))
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(color.opacity(0.18))
            .cornerRadius(4)
    }
}


struct MainView: View {
    @ObservedObject var settings: AppSettings
    @ObservedObject var vm: AppViewModel
    @Binding var drop_active: Bool

    var currentPreset: WorkflowPreset {
        WorkflowPreset(rawValue: settings.active_preset) ?? .custom
    }

    var body: some View {
        let presetBinding = Binding<String>(
            get: { settings.active_preset },
            set: { newVal in
                if let p = WorkflowPreset(rawValue: newVal) {
                    settings.applyPreset(p)
                }
            }
        )

        VStack(spacing: 8) {
            Spacer()
            
            Text("Burst Photo Mod v3")
                .font(.system(size: 13, weight: .semibold))
                .foregroundColor(.accentColor)
                .textCase(.uppercase)
                .tracking(1.0)

            Text("Drop a folder or click below to auto-process all bursts")
                .multilineTextAlignment(.center)
                .font(.system(size: 17, weight: .medium))
                .opacity(0.85)
                .frame(width: 320)
                .padding(.horizontal)
            
            Spacer()
            
            DropIcon(drop_active: $drop_active)
                .scaleEffect(0.85)
                .frame(height: 105)

            Button(action: {
                vm.chooseFolderOrFiles(settings: settings)
            }, label: {
                Label("Choose Folder or RAWs…", systemImage: "folder.badge.gearshape")
                    .font(.system(size: 13, weight: .medium))
            })
            .buttonStyle(.borderedProminent)
            .padding(.top, 2)
            
            Spacer()
            
            VStack(spacing: 6) {
                Text("*.ARW, *.NEF, *.DNG, *.CR2, *.RAF… (scans subfolders)")
                    .font(.system(size: 11, weight: .light))
                    .italic()
                    .opacity(0.8)

                // One-click v3 Workflow Preset picker
                HStack(spacing: 6) {
                    Text("Preset:")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundColor(.secondary)
                    Picker("", selection: presetBinding) {
                        ForEach(WorkflowPreset.allCases, id: \.rawValue) { preset in
                            Text(preset.rawValue).tag(preset.rawValue)
                        }
                    }
                    .pickerStyle(MenuPickerStyle())
                    .frame(width: 225)
                }

                Text(currentPreset.subtitle)
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
                    .frame(width: 375)

                HStack(spacing: 4) {
                    if is_libraw_supported() == 1 {
                        BadgePill(text: "LibRaw", color: .green)
                    }
                    if settings.derotate_handheld {
                        BadgePill(text: "8-DOF", color: .accentColor)
                    }
                    if settings.super_resolution != SuperResolutionMode.off.rawValue {
                        BadgePill(text: "SR+IBP", color: .blue)
                    }
                    if settings.creative_mode != CreativeMergeMode.none.rawValue {
                        let tag = settings.creative_mode == CreativeMergeMode.fbaDeblur.rawValue ? "FBA" :
                                  (settings.creative_mode == CreativeMergeMode.virtualND.rawValue ? "ND" : "Median")
                        BadgePill(text: tag, color: .pink)
                    }
                    if settings.extra_denoise != ExtraDenoiseLevel.off.rawValue {
                        let eng = settings.denoise_engine == DenoiseEngine.bm3dAnscombe.rawValue ? "BM3D" : "À-Trous"
                        BadgePill(text: "\(eng): \(settings.extra_denoise)", color: .purple)
                    }
                    if settings.detail_sharpen != SharpenLevel.off.rawValue {
                        BadgePill(text: "RL", color: .teal)
                    }
                    if settings.local_shadows != LocalShadowMode.off.rawValue {
                        BadgePill(text: "LLP", color: .orange)
                    }
                    if settings.output_location == OutputLocationMode.sameFolder.rawValue {
                        BadgePill(text: "In-place", color: .gray)
                    }
                }
            }
            .padding(.bottom, 4)
            
            HStack {
                SettingsButton().padding(15)
                Spacer()
                HelpButton().padding(15)
            }
        }
    }
}


struct ImageSavedView: View {
    @ObservedObject var settings: AppSettings
    @ObservedObject var vm: AppViewModel
    @ObservedObject var progress: ProcessingProgress
    @Binding var drop_active: Bool
    
    var body: some View {
        let presetBinding = Binding<String>(
            get: { settings.active_preset },
            set: { newVal in
                if let p = WorkflowPreset(rawValue: newVal) {
                    settings.applyPreset(p)
                }
            }
        )

        VStack(spacing: 8) {
            Spacer()
            
            VStack(spacing: 8) {
                Text(vm.saved_urls.count > 1 ? "\(vm.saved_urls.count) images saved" : "Image saved")
                    .multilineTextAlignment(.center)
                    .font(.system(size: 24, weight: .medium))
                    .opacity(0.88)
                
                if !vm.run_summary.isEmpty {
                    Text(vm.run_summary)
                        .multilineTextAlignment(.center)
                        .font(.system(size: 12))
                        .foregroundColor(.secondary)
                        .frame(width: 350)
                        .padding(.horizontal, 8)
                }
                
                HStack(spacing: 8) {
                    if vm.last_ref_url != nil && !vm.saved_urls.isEmpty {
                        Button(action: {
                            vm.openCompareWindow()
                        }, label: {
                            Label("Compare", systemImage: "rectangle.split.2x1")
                        })
                        .buttonStyle(.borderedProminent)
                    }
                    Button(action: {
                        NSWorkspace.shared.activateFileViewerSelecting(vm.saved_urls)
                    }, label: {
                        Text("Finder")
                    })
                    Button(action: {
                        vm.openSavedInLightroom()
                    }, label: {
                        Text("Lightroom")
                    })
                }
                .padding(.top, 4)
            }
            
            Spacer()
            
            DropIcon(drop_active: $drop_active)
                .scaleEffect(0.82)
                .frame(height: 100)
            
            VStack(spacing: 6) {
                HStack(spacing: 6) {
                    Picker("", selection: presetBinding) {
                        ForEach(WorkflowPreset.allCases, id: \.rawValue) { preset in
                            Text(preset.rawValue).tag(preset.rawValue)
                        }
                    }
                    .pickerStyle(MenuPickerStyle())
                    .frame(width: 205)

                    if !vm.last_input_urls.isEmpty {
                        Button(action: {
                            let delegate = MyDropDelegate(settings: settings, vm: vm, progress: progress)
                            delegate.processURLs(vm.last_input_urls, forceReprocess: true)
                        }, label: {
                            Label("Re-run", systemImage: "arrow.clockwise")
                        })
                    }
                }

                Text("Drop another folder or change preset & click Re-run")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            }
            
            Spacer()
            
            HStack {
                SettingsButton().padding(15)
                Spacer()
                Button(action: {
                    vm.resetToMain()
                }, label: {
                    Label("Back to Presets", systemImage: "chevron.left")
                        .font(.system(size: 12, weight: .medium))
                })
                .buttonStyle(.bordered)
                Button(action: {
                    vm.chooseFolderOrFiles(settings: settings)
                }, label: {
                    Label("Folder…", systemImage: "folder")
                        .font(.system(size: 12, weight: .medium))
                })
                .buttonStyle(.bordered)
                Spacer()
                HelpButton().padding(15)
            }
        }
    }
}


struct ProcessingView: View {
    @ObservedObject var progress: ProcessingProgress

    func progress_int_to_str(_ int: Int) -> String {
        let prefix = progress.batch_total > 1 ? "Burst \(progress.batch_index)/\(progress.batch_total) — " : ""
        if progress.includes_conversion && progress.int < 10000000 {
            return prefix + (progress.status_detail.isEmpty ? "Converting RAWs..." : progress.status_detail)
        } else if progress.int < 20000000 {
            return prefix + (progress.status_detail.isEmpty ? "Loading images..." : progress.status_detail)
        } else if progress.int < 100000000 {
            let percent = min(100.0, max(0.0, round(Double(progress.int - 20000000) / 800000 * 10) / 10.0))
            return prefix + "Processing (\(percent)%)..."
        } else {
            return prefix + "Saving merged DNG..."
        }
    }
    
    var body: some View {
        VStack(spacing: 12) {
            ProgressView(progress_int_to_str(progress.int), value: min(110000000.0, Double(progress.int)), total: 110000000.0)
                .font(.system(size: 14, weight: .medium))
                .opacity(0.85)
                .padding(.horizontal, 24)
            if !progress.status_detail.isEmpty {
                Text(progress.status_detail)
                    .font(.system(size: 12))
                    .foregroundColor(.secondary)
            }
        }
    }
}


struct SettingsView: View {
    @ObservedObject var settings: AppSettings
    @ObservedObject var vm: AppViewModel
    let tile_sizes = ["Small", "Medium", "Large"]
    let search_distances = ["Small", "Medium", "Large"]
    let merging_algorithms = ["Fast", "Higher quality"]
    let exposure_controls = [" Off", " Linear (full bit range)", " Linear (relative +1 EV)", " Non-linear (target ±0 EV)", " Non-linear (target +1 EV)"]
    let output_bit_depths = ["Native", "Scale to 16 bit"]
    let blur_rejections = BlurRejectionMode.allCases.map { $0.rawValue }
    let sr_modes = SuperResolutionMode.allCases.map { $0.rawValue }
    let creative_modes = CreativeMergeMode.allCases.map { $0.rawValue }
    let denoise_engines = DenoiseEngine.allCases.map { $0.rawValue }
    let extra_denoise_levels = ExtraDenoiseLevel.allCases.map { $0.rawValue }
    let sharpen_levels = SharpenLevel.allCases.map { $0.rawValue }
    let shadow_modes = LocalShadowMode.allCases.map { $0.rawValue }
     
    var body: some View {
        let presetBinding = Binding<String>(
            get: { settings.active_preset },
            set: { newVal in
                if let p = WorkflowPreset(rawValue: newVal) {
                    settings.applyPreset(p)
                }
            }
        )

        TabView {
            // Tab 1: Handheld & v3 Computational
            VStack(alignment: .leading, spacing: 9) {
                HStack {
                    Text("Workflow Preset").font(.system(size: 13, weight: .semibold))
                    Spacer()
                    Picker(selection: presetBinding, label: EmptyView()) {
                        ForEach(WorkflowPreset.allCases, id: \.rawValue) { Text($0.rawValue).tag($0.rawValue) }
                    }.pickerStyle(MenuPickerStyle()).frame(width: 240)
                }

                Divider()

                HStack {
                    Text("Super-Resolution (+IBP)").font(.system(size: 13, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$super_resolution, label: EmptyView()) {
                        ForEach(sr_modes, id: \.self) { Text($0) }
                    }.pickerStyle(MenuPickerStyle()).frame(width: 240)
                }

                HStack {
                    Text("Creative / Deblur mode").font(.system(size: 13, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$creative_mode, label: EmptyView()) {
                        ForEach(creative_modes, id: \.self) { Text($0) }
                    }.pickerStyle(MenuPickerStyle()).frame(width: 240)
                }

                HStack {
                    Text("Denoise engine").font(.system(size: 13, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$denoise_engine, label: EmptyView()) {
                        ForEach(denoise_engines, id: \.self) { Text($0) }
                    }.pickerStyle(SegmentedPickerStyle()).frame(width: 240)
                }

                HStack {
                    Text("Residual denoise").font(.system(size: 13, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$extra_denoise, label: EmptyView()) {
                        ForEach(extra_denoise_levels, id: \.self) { Text($0) }
                    }.pickerStyle(SegmentedPickerStyle()).frame(width: 240)
                }

                HStack {
                    Text("RL Deconvolution sharpen").font(.system(size: 13, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$detail_sharpen, label: EmptyView()) {
                        ForEach(sharpen_levels, id: \.self) { Text($0) }
                    }.pickerStyle(SegmentedPickerStyle()).frame(width: 240)
                }

                HStack {
                    Text("Local Laplacian tone map").font(.system(size: 13, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$local_shadows, label: EmptyView()) {
                        ForEach(shadow_modes, id: \.self) { Text($0) }
                    }.pickerStyle(SegmentedPickerStyle()).frame(width: 240)
                }

                Divider()

                HStack(spacing: 16) {
                    Toggle("Guided Highlights", isOn: settings.$highlight_reconstruction)
                        .font(.system(size: 13, weight: .medium))
                    Toggle("Banding (FPN) fix", isOn: settings.$banding_suppression)
                        .font(.system(size: 13, weight: .medium))
                }

                Toggle("Lucky Imaging (pick sharpest reference)", isOn: settings.$lucky_imaging)
                    .font(.system(size: 13, weight: .medium))

                HStack {
                    Text("Blurry frame rejection").font(.system(size: 13, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$blur_rejection, label: EmptyView()) {
                        ForEach(blur_rejections, id: \.self) { Text($0) }
                    }.pickerStyle(SegmentedPickerStyle()).frame(width: 240)
                }

                Toggle("8-DOF perspective & roll alignment", isOn: settings.$derotate_handheld)
                    .font(.system(size: 13, weight: .medium))

                Toggle("Auto-group bursts (EXIF gap ≤ \(String(format: "%.1fs", settings.auto_group_gap)))", isOn: settings.$auto_group_bursts)
                    .font(.system(size: 13, weight: .medium))

                if settings.auto_group_bursts {
                    Slider(value: settings.$auto_group_gap, in: 0.5...10.0, step: 0.5)
                }

                Spacer()
                Text(is_libraw_supported() == 1
                     ? "v3 Engine: LibRaw + 8-DOF Homography + BM3D/Anscombe + IBP + Local Laplacian"
                     : "RAW Engine: Adobe DNG Converter")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            }
            .padding(16)
            .tabItem { Label("Handheld", systemImage: "sparkles") }

            // Tab 2: Exposure & Noise
            VStack(alignment: .leading) {
                HStack {
                    Text("Exposure control").font(.system(size: 14, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$exposure_control, label: EmptyView()) {
                        ForEach(exposure_controls, id: \.self) {
                            Text($0)
                        }
                    }.pickerStyle(MenuPickerStyle()).frame(width: 216)
                }.padding(.horizontal, 15).padding(.top, 20).padding(.bottom, 11)
                
                VStack(alignment: .leading) {
                    Text(settings.noise_reduction == 23
                         ? "Noise reduction: max. (simple average w/o alignment)"
                         : "Noise reduction: \(Int(settings.noise_reduction)) (auto-calibrated to ISO)")
                        .font(.system(size: 14, weight: .medium))
                        .opacity(vm.user_changing_nr ? 0.75 : 1.0)
                        .padding(.top, 15)
                    
                    HStack {
                        Slider(value: settings.$noise_reduction, in: 1...23, step: 1,
                               onEditingChanged: { editing in vm.user_changing_nr = editing }
                        )
                        Stepper("", value: settings.$noise_reduction, in: 1...23,
                                onEditingChanged: { editing in
                            vm.user_changing_nr = editing
                            vm.skip_haptic_feedback = editing
                        })
                    }
                    Text("  <  more motion-safe  >     13 = auto ISO     <  stronger night NR  >")
                        .font(.system(size: 11))
                        .foregroundColor(.primary)
                    Text("")
                    Text("Frequency merge now auto-calibrates to your sensor's measured ISO noise.")
                        .font(.system(size: 12))
                        .foregroundColor(.secondary)
                    Text("Use 13 as default; raise to 15–18 for ultra-clean static night scenes.")
                        .font(.system(size: 12))
                        .foregroundColor(.secondary)
                }.padding(.horizontal, 15)
                Spacer()
                    .navigationTitle("Preferences")
            }.tabItem { Label("Exposure & Noise", systemImage: "camera") }
            
            // Tab 3: Stacking & Output
            VStack(alignment: .leading) {
                HStack {
                    Text("Tile size").font(.system(size: 14, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$tile_size, label: EmptyView()) {
                        ForEach(tile_sizes, id: \.self) {
                            Text($0)
                        }
                    }.pickerStyle(SegmentedPickerStyle()).frame(width: 216)
                }.padding(.horizontal, 15).padding(.top, 20).padding(.bottom, 11)
                
                HStack {
                    Text("Search distance").font(.system(size: 14, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$search_distance, label: EmptyView()) {
                        ForEach(search_distances, id: \.self) {
                            Text($0)
                        }
                    }.pickerStyle(SegmentedPickerStyle()).frame(width: 216)
                }.padding(.horizontal, 15).padding(.vertical, 11)
                
                HStack {
                    Text("Merging algorithm").font(.system(size: 14, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$merging_algorithm, label: EmptyView()) {
                        ForEach(merging_algorithms, id: \.self) {
                            Text($0)
                        }
                    }.pickerStyle(SegmentedPickerStyle()).frame(width: 216)
                }.padding(.horizontal, 15).padding(.vertical, 11)
                
                HStack {
                    Text("Output bit depth").font(.system(size: 14, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$output_bit_depth, label: EmptyView()) {
                        ForEach(output_bit_depths, id: \.self) {
                            Text($0)
                        }
                    }.pickerStyle(SegmentedPickerStyle()).frame(width: 216)
                }.padding(.horizontal, 15).padding(.vertical, 11)

                Divider().padding(.horizontal, 15)

                HStack {
                    Text("Save merged DNGs").font(.system(size: 14, weight: .medium))
                    Spacer()
                    Picker(selection: settings.$output_location, label: EmptyView()) {
                        ForEach(OutputLocationMode.allCases, id: \.rawValue) {
                            Text($0.rawValue).tag($0.rawValue)
                        }
                    }.pickerStyle(MenuPickerStyle()).frame(width: 216)
                }.padding(.horizontal, 15).padding(.vertical, 8)

                Toggle("Scan subfolders recursively when processing a folder", isOn: settings.$scan_subfolders)
                    .font(.system(size: 13, weight: .medium))
                    .padding(.horizontal, 15).padding(.vertical, 4)

                Toggle("Skip bursts that already have a merged DNG", isOn: settings.$skip_existing_bursts)
                    .font(.system(size: 13, weight: .medium))
                    .padding(.horizontal, 15).padding(.vertical, 4)

                Text("Tip: \"Next to source RAWs\" makes merged DNGs appear live in Lightroom Desktop's Local tab.")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
                    .padding(.horizontal, 15).padding(.top, 4)
                Spacer()
                    .navigationTitle("Preferences")
            }.tabItem { Label("Stacking & Output", systemImage: "square.3.layers.3d") }
        }
        .frame(width: 485, height: 500)
    }
}

struct MyDropDelegate: DropDelegate {
    @ObservedObject var settings: AppSettings
    @ObservedObject var vm: AppViewModel
    @ObservedObject var progress: ProcessingProgress
    
    func validateDrop(info: DropInfo) -> Bool {
        return info.hasItemsConforming(to: ["public.file-url"])
    }
    
    func dropEntered(info: DropInfo) {
        vm.drop_active = true
        if (vm.app_state != .processing) {
            NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .now)
        }
    }
    
    func dropExited(info: DropInfo) {
        vm.drop_active = false
        if (vm.app_state != .processing) {
            NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .now)
        }
    }
    
    func performDrop(info: DropInfo) -> Bool {
        guard info.hasItemsConforming(to: ["public.file-url"]) else {
            return false
        }

        let lock = NSLock()
        var all_file_urls: [URL] = []
        let items = info.itemProviders(for: ["public.file-url"])
        let group = DispatchGroup()
        for item in items {
            group.enter()
            _ = item.loadObject(ofClass: URL.self) { url, _ in
                if let url = url {
                    lock.lock()
                    all_file_urls.append(url)
                    lock.unlock()
                }
                group.leave()
            }
        }

        group.notify(queue: .main) {
            self.processURLs(all_file_urls)
        }
        return true
    }

    func processURLs(_ all_file_urls: [URL], forceReprocess: Bool = false) {
        vm.last_input_urls = all_file_urls
        if settings.tile_size != "Small" && settings.tile_size != "Medium" && settings.tile_size != "Large" {
            settings.tile_size = "Medium"
        }
        if settings.search_distance != "Small" && settings.search_distance != "Medium" && settings.search_distance != "Large" {
            settings.search_distance = "Medium"
        }
        if settings.merging_algorithm != "Fast" && settings.merging_algorithm != "Higher quality" {
            settings.merging_algorithm = "Higher quality"
        }
        if settings.exposure_control != " Off" && settings.exposure_control != " Linear (full bit range)" && settings.exposure_control != " Linear (relative +1 EV)" && settings.exposure_control != " Non-linear (target ±0 EV)" && settings.exposure_control != " Non-linear (target +1 EV)" {
            settings.exposure_control = " Linear (full bit range)"
        }
        if settings.output_bit_depth != "Native" && settings.output_bit_depth != "Scale to 16 bit" {
            settings.output_bit_depth = "Native"
        }
        if settings.noise_reduction < 1 || settings.noise_reduction > 23 {
            settings.noise_reduction = 13
        }
        
        let exposure_control_dict = [
            " Off"                       : "Off",
            " Linear (full bit range)"   : "LinearFullRange",
            " Linear (relative +1 EV)"   : "Linear1EV",
            " Non-linear (target ±0 EV)" : "Curve0EV",
            " Non-linear (target +1 EV)" : "Curve1EV",
        ]
        let exposure_control_short = exposure_control_dict[settings.exposure_control]!
        let output_bit_depth_short = (settings.output_bit_depth == "Scale to 16 bit") ? "16Bit" : "Native"
        let blur_mode = BlurRejectionMode(rawValue: settings.blur_rejection) ?? .auto
        let sr_mode = SuperResolutionMode(rawValue: settings.super_resolution) ?? .off
        let creative = CreativeMergeMode(rawValue: settings.creative_mode) ?? .none
        let extra_dn = ExtraDenoiseLevel(rawValue: settings.extra_denoise) ?? .medium
        let dn_engine = DenoiseEngine(rawValue: settings.denoise_engine) ?? .bm3dAnscombe
        let sharpen_lvl = SharpenLevel(rawValue: settings.detail_sharpen) ?? .medium
        let shadow_mode = LocalShadowMode(rawValue: settings.local_shadows) ?? .off
        let hl_recon = settings.highlight_reconstruction
        let banding_fix = settings.banding_suppression
        let lucky = settings.lucky_imaging
        let derotate = settings.derotate_handheld
        let auto_group = settings.auto_group_bursts
        let max_gap = settings.auto_group_gap
        let scan_subfolders = settings.scan_subfolders
        let skip_existing = settings.skip_existing_bursts && !forceReprocess
        let out_location = OutputLocationMode(rawValue: settings.output_location) ?? .sameFolder
        let merging_algo = settings.merging_algorithm
        let tile_sz = settings.tile_size
        let search_dist = settings.search_distance
        let nr_val = settings.noise_reduction
        let viewModel = vm
        let prog = progress
        
        DispatchQueue.global(qos: .userInitiated).async {
            DispatchQueue.main.async {
                prog.int = 0
                prog.batch_index = 1
                prog.batch_total = 1
                prog.status_detail = "Scanning folder & EXIF timestamps…"
                viewModel.app_state = .processing
            }

            var bursts_to_process: [[URL]] = []
            var skipped_singletons = 0

            if auto_group {
                let plan = group_urls_into_bursts(all_file_urls, maxGapSeconds: max_gap, recursive: scan_subfolders)
                bursts_to_process = plan.bursts
                skipped_singletons = plan.skippedSingletons
            } else {
                let (raws, _, _) = collect_raw_urls(from: all_file_urls, recursive: scan_subfolders)
                if !raws.isEmpty {
                    bursts_to_process = [raws]
                }
            }

            if bursts_to_process.isEmpty {
                DispatchQueue.main.async {
                    viewModel.my_alert.title = "No bursts found"
                    viewModel.my_alert.message = "No bursts with 2+ RAW/DNG images taken within \(String(format: "%.1fs", max_gap)) were found in the selected folder/files (or disable Auto-group in Preferences)."
                    viewModel.my_alert.dismiss_button = .cancel()
                    viewModel.my_alert.show = true
                    viewModel.app_state = .main
                }
                return
            }

            let default_out_dir = NSHomeDirectory() + "/Pictures/Burst Photo/"
            let tmp_dir = default_out_dir + ".dngs/"
            let fm = FileManager.default
            if !fm.fileExists(atPath: tmp_dir) {
                try? fm.createDirectory(atPath: tmp_dir, withIntermediateDirectories: true)
            }

            func resolveOutDir(for burst: [URL]) -> String {
                guard let firstURL = burst.first else { return default_out_dir }
                let srcDir = firstURL.deletingLastPathComponent()
                switch out_location {
                case .sameFolder:
                    return srcDir.path + "/"
                case .burstSubfolder:
                    let sub = srcDir.appendingPathComponent("BurstPhoto")
                    if !fm.fileExists(atPath: sub.path) {
                        try? fm.createDirectory(at: sub, withIntermediateDirectories: true)
                    }
                    return sub.path + "/"
                case .picturesFolder:
                    if !fm.fileExists(atPath: default_out_dir) {
                        try? fm.createDirectory(atPath: default_out_dir, withIntermediateDirectories: true)
                    }
                    return default_out_dir
                }
            }

            var skipped_existing = 0
            if skip_existing {
                var filtered: [[URL]] = []
                for burst in bursts_to_process {
                    let targetDirURL = URL(fileURLWithPath: resolveOutDir(for: burst))
                    if burst_has_existing_output(burst: burst, in: targetDirURL) {
                        skipped_existing += 1
                    } else {
                        filtered.append(burst)
                    }
                }
                bursts_to_process = filtered
            }

            if bursts_to_process.isEmpty {
                DispatchQueue.main.async {
                    viewModel.my_alert.title = "All bursts already processed"
                    viewModel.my_alert.message = "Skipped \(skipped_existing) already-processed burst(s). Click Re-run or disable \"Skip bursts that already have a merged DNG\" in Preferences to reprocess."
                    viewModel.my_alert.dismiss_button = .default(Text("OK"))
                    viewModel.my_alert.show = true
                    viewModel.app_state = .main
                }
                return
            }

            var results: [BurstProcessingResult] = []

            do {
                for (bIdx, burst_urls) in bursts_to_process.enumerated() {
                    let burst_out_dir = resolveOutDir(for: burst_urls)
                    let firstName = burst_urls.first?.lastPathComponent ?? ""
                    DispatchQueue.main.async {
                        viewModel.image_urls = burst_urls
                        prog.int = 0
                        prog.batch_index = bIdx + 1
                        prog.batch_total = bursts_to_process.count
                        prog.status_detail = "\(burst_urls.count) frames (\(firstName)…)"
                        viewModel.app_state = .processing
                    }

                    let res = try perform_denoising(
                        image_urls: burst_urls,
                        progress: prog,
                        merging_algorithm: merging_algo,
                        tile_size: tile_sz,
                        search_distance: search_dist,
                        noise_reduction: nr_val,
                        exposure_control: exposure_control_short,
                        output_bit_depth: output_bit_depth_short,
                        lucky_imaging: lucky,
                        blur_rejection: blur_mode,
                        derotate_handheld: derotate,
                        super_resolution: sr_mode,
                        creative_mode: creative,
                        extra_denoise: extra_dn,
                        denoise_engine: dn_engine,
                        sharpen: sharpen_lvl,
                        local_shadows: shadow_mode,
                        highlight_reconstruction: hl_recon,
                        banding_suppression: banding_fix,
                        out_dir: burst_out_dir,
                        tmp_dir: tmp_dir
                    )
                    results.append(res)
                }

                let urls = results.map { $0.out_url }
                let firstRef = results.first?.ref_source_url
                let summary: String
                if results.count == 1, let r = results.first {
                    let keptCount = r.sharpness_report.keptIndices.count
                    let totalCount = r.sharpness_report.entries.count
                    var parts: [String] = []
                    parts.append("Merged \(keptCount)/\(totalCount)")
                    if r.super_res_mode != .off {
                        let mp = Double(r.out_width * r.out_height) / 1_000_000.0
                        parts.append(String(format: "%@+IBP (%.1f MP)", r.super_res_mode.rawValue, mp))
                    } else if r.creative_mode != .none {
                        parts.append(r.creative_mode.rawValue)
                    }
                    parts.append("Ref: \(r.sharpness_report.originalReferenceFilename)")
                    if r.sharpness_report.droppedCount > 0 {
                        parts.append("dropped \(r.sharpness_report.droppedCount) blurry")
                    }
                    if skipped_existing > 0 {
                        parts.append("\(skipped_existing) already done")
                    }
                    if r.max_rotation_deg >= 0.12 {
                        parts.append(String(format: "8-DOF %.2f°", r.max_rotation_deg))
                    }
                    parts.append(String(format: "%.1fs", r.total_seconds))
                    summary = parts.joined(separator: " • ")
                } else {
                    let totalDropped = results.reduce(0) { $0 + $1.sharpness_report.droppedCount }
                    let totalSecs = results.reduce(0.0) { $0 + $1.total_seconds }
                    var parts = ["Processed \(results.count) bursts"]
                    if totalDropped > 0 { parts.append("dropped \(totalDropped) blurry") }
                    if skipped_existing > 0 { parts.append("\(skipped_existing) already done") }
                    if skipped_singletons > 0 { parts.append("\(skipped_singletons) single shots skipped") }
                    parts.append(String(format: "%.1fs total", totalSecs))
                    summary = parts.joined(separator: " • ")
                }

                DispatchQueue.main.async {
                    viewModel.saved_urls = urls
                    viewModel.last_ref_url = firstRef
                    viewModel.run_summary = summary
                    viewModel.app_state = .image_saved
                }
            } catch ImageIOError.load_error {
                show_error(viewModel: viewModel, title: "Unsupported format", message: "Image format not supported. Please use unprocessed RAW or DNG images.")
            } catch ImageIOError.save_error {
                show_error(viewModel: viewModel, title: "Image could not be saved", message: "The processed DNG could not be written to disk.")
            } catch AlignmentError.less_than_two_images {
                show_error(viewModel: viewModel, title: "Burst required", message: "Please drag & drop at least 2 images.")
            } catch AlignmentError.inconsistent_extensions {
                show_error(viewModel: viewModel, title: "Inconsistent formats", message: "Please make sure all images in a burst have the same format.")
            } catch AlignmentError.inconsistent_resolutions {
                show_error(viewModel: viewModel, title: "Inconsistent resolution", message: "Please make sure all images in a burst have the same resolution.")
            } catch AlignmentError.missing_dng_converter {
                show_error(viewModel: viewModel, title: "Missing RAW converter", message: "Please install Adobe DNG Converter or build with LibRaw enabled.")
            } catch AlignmentError.conversion_failed {
                show_error(viewModel: viewModel, title: "RAW decoding failed", message: "Could not decode one or more RAW images.")
            } catch AlignmentError.non_bayer_exposure_bracketing {
                show_error(viewModel: viewModel, title: "Unsupported exposure bracketing", message: "Exposure bracketing is not supported for non-Bayer sensors.")
            } catch {
                show_error(viewModel: viewModel, title: "Unknown error", message: "Something went wrong: \(error.localizedDescription)")
            }
        }
    }

    private func show_error(viewModel: AppViewModel, title: String, message: String) {
        DispatchQueue.main.async {
            viewModel.my_alert.title = title
            viewModel.my_alert.message = message
            viewModel.my_alert.dismiss_button = .cancel()
            viewModel.my_alert.show = true
            viewModel.app_state = .main
        }
    }
}


struct HelpButton: View {
    let action: () -> Void = {NSWorkspace.shared.open(URL(string: "https://burst.photo/help/")!)}

    var body: some View {
        Button(action: action, label: {
            ZStack {
                Circle()
                    .strokeBorder(Color(NSColor.separatorColor), lineWidth: 0.5)
                    .background(Circle().foregroundColor(Color(NSColor.controlColor)))
                    .shadow(color: Color(NSColor.separatorColor).opacity(0.3), radius: 1)
                    .frame(width: 25, height: 25)
                Text("?").font(.system(size: 18, weight: .medium)).opacity(0.8)
            }
        })
        .buttonStyle(PlainButtonStyle())
    }
}


struct SettingsButton: View {
    let action: () -> Void = {
        if #available(macOS 13, *) {
            NSApp.sendAction(Selector(("showSettingsWindow:")), to: nil, from: nil)
        } else {
            NSApp.sendAction(Selector(("showPreferencesWindow:")), to: nil, from: nil)
        }
    }
    
    var body: some View {
        if #available(macOS 14, *) {
            SettingsLink(label: {
                ZStack {
                    Circle()
                        .strokeBorder(Color(NSColor.separatorColor), lineWidth: 0.5)
                        .background(Circle().foregroundColor(Color(NSColor.controlColor)))
                        .shadow(color: Color(NSColor.separatorColor).opacity(0.3), radius: 1)
                        .frame(width: 25, height: 25)
                    Image(systemName: "gearshape").resizable().frame(width: 15, height: 15).opacity(0.8)
                }
            })
            .buttonStyle(PlainButtonStyle())
        } else {
            Button(action: action, label: {
                ZStack {
                    Circle()
                        .strokeBorder(Color(NSColor.separatorColor), lineWidth: 0.5)
                        .background(Circle().foregroundColor(Color(NSColor.controlColor)))
                        .shadow(color: Color(NSColor.separatorColor).opacity(0.3), radius: 1)
                        .frame(width: 25, height: 25)
                    Image(systemName: "gearshape").resizable().frame(width: 15, height: 15).opacity(0.8)
                }
            })
            .buttonStyle(PlainButtonStyle())
        }
    }
}
