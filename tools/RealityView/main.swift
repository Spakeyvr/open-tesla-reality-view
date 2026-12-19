import AppKit
import SwiftUI
import UniformTypeIdentifiers

@MainActor
final class Replay: ObservableObject {
    @Published var input: URL?
    @Published var output: URL?
    @Published var compare = true
    @Published var preview = false
    @Published var quality = "auto"
    @Published var hovering = false
    @Published var details = false
    @Published var progress = 0.0
    @Published var status = "Ready"
    @Published var log = ""
    @Published var complete = false
    @Published var process: Process?
    @Published var stopping = false
    @Published var failed = false
    var onStop: (() -> Void)?
    var onLog: ((String) -> Void)?
    private var activity: NSObjectProtocol?
    var busy: Bool { process != nil }
    var comparison: URL? {
        guard compare, let movie = output?.deletingPathExtension() else { return nil }
        return movie.deletingLastPathComponent().appendingPathComponent(movie.lastPathComponent + " Comparison.mp4")
    }

    var world: URL? { output?.deletingPathExtension().appendingPathExtension("world") }
    var worldCommand: URL? { world?.appendingPathComponent("Open Reality.command") }
    var report: URL? { output?.deletingPathExtension().appendingPathExtension("json") }
    private var commandBytes: Data?

    private func readCommand() -> Data? {
        guard let world, let worldCommand,
              (try? world.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == false,
              let info = try? worldCommand.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]),
              info.isRegularFile == true, info.isSymbolicLink == false, (1...1_048_576).contains(info.fileSize ?? 0),
              FileManager.default.isExecutableFile(atPath: worldCommand.path) else { return nil }
        return try? Data(contentsOf: worldCommand)
    }

    var verifiedCommand: URL? {
        guard complete, let commandBytes, readCommand() == commandBytes else { return nil }
        return worldCommand
    }

    func openWorld() {
        guard let command = verifiedCommand, NSWorkspace.shared.open(command) else {
            return fail("The world launcher changed or could not open. Check the .world folder in Finder.")
        }
    }

    func choose(inputMode: Bool) {
        if inputMode {
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true
            panel.allowedContentTypes = [.folder, .mpeg4Movie, .zip]
            panel.prompt = "Use Recording"
            if panel.runModal() == .OK, let url = panel.url { select(url) }
        } else {
            let panel = NSSavePanel()
            panel.allowedContentTypes = [.mpeg4Movie]
            panel.nameFieldStringValue = output?.lastPathComponent ?? "Reality View.mp4"
            panel.directoryURL = output?.deletingLastPathComponent()
            panel.prompt = "Choose"
            if panel.runModal() == .OK, let url = panel.url {
                reset()
                output = url
            }
        }
    }

    func reset() {
        complete = false
        commandBytes = nil
        failed = false
        status = "Ready"
        log = ""
        progress = 0
    }

    func select(_ url: URL) {
        guard !busy else { return }
        reset()
        input = url
        let movies = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask)[0]
        let folder = output?.deletingLastPathComponent() ?? movies
        let name = url.deletingPathExtension().lastPathComponent + " Reality"
        var i = 1
        repeat {
            output = folder.appendingPathComponent(name + (i == 1 ? "" : " \(i)") + ".mp4")
            i += 1
        } while collision
    }

    var collision: Bool {
        [output, comparison, report, world].compactMap { $0 }.contains { url in
            FileManager.default.fileExists(atPath: url.path) ||
                (try? FileManager.default.destinationOfSymbolicLink(atPath: url.path)) != nil
        }
    }

    func fail(_ message: String) {
        failed = true
        status = message
    }

    func build(cache: URL? = nil) {
        guard let root = Bundle.main.object(forInfoDictionaryKey: "RealityRepo") as? String else {
            return fail("Rebuild the launcher to locate the workspace.")
        }
        start(repo: URL(fileURLWithPath: root), cache: cache)
    }

    func start(repo: URL, cache: URL? = nil) {
        guard !busy, let input, let output else { return }
        reset()
        guard !collision else { return fail("A world, movie or report already exists. Choose a new name.") }
        func configured(_ key: String, _ fallback: URL) -> URL {
            guard let path = Bundle.main.object(forInfoDictionaryKey: key) as? String else { return fallback }
            return URL(fileURLWithPath: path)
        }
        let work = configured("RealityWork", repo.deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("work"))
        let python = repo.appendingPathComponent(".venv/bin/python")
        let weights = configured("RealityWeights", work.appendingPathComponent("models/yolo26x-seg.pt"))
        let brush = configured("RealityBrush", work.appendingPathComponent("brush/brush-app-aarch64-apple-darwin/brush_app"))
        let hf = configured("RealityHF", work.appendingPathComponent("hf"))
        let browsers = configured("RealityBrowsers", work.appendingPathComponent("browsers"))
        guard FileManager.default.isExecutableFile(atPath: python.path),
              FileManager.default.isReadableFile(atPath: weights.path) else {
            return fail("Missing local Python or model. Check the original workspace.")
        }
        let job = Process()
        job.currentDirectoryURL = repo
        job.executableURL = URL(fileURLWithPath: "/usr/bin/nice")
        var args = ["-n", "10", python.path, "-m", "tsplat", "reality", input.path,
                    "--out", output.path, "--weights", weights.path,
                    "--cache", (cache ?? work.appendingPathComponent("reality")).path,
                    "--size", "1920x1080", "--device", "mps", "--quality", quality]
        if quality == "auto" || quality == "fast" {
            args += ["--batch", "8"]
            if let fast = Bundle.main.object(forInfoDictionaryKey: "RealityFastWeights") as? String {
                args += ["--fast-weights", fast]
            }
        }
        if let comparison { args += ["--compare", comparison.path] }
        if preview { args += ["--start", "0", "--duration", "15"] }
        job.arguments = args
        var env = ProcessInfo.processInfo.environment
        // Use the installed checkout and its environment even when launched
        // from a terminal with an unrelated virtual environment activated.
        env.removeValue(forKey: "PYTHONHOME")
        env.removeValue(forKey: "PYTHONPATH")
        env["PYTHONNOUSERSITE"] = "1"
        env["PATH"] = python.deletingLastPathComponent().path + ":/opt/homebrew/bin:/usr/local/bin:" +
                      (env["PATH"] ?? "/usr/bin:/bin")
        env["YOLO_CONFIG_DIR"] = work.appendingPathComponent("yolo-config").path
        env["YOLO_OFFLINE"] = "true"
        env["PYTHONUNBUFFERED"] = "1"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "2"
        env["MPLCONFIGDIR"] = work.appendingPathComponent("mpl").path
        env["PLAYWRIGHT_BROWSERS_PATH"] = browsers.path
        if FileManager.default.isExecutableFile(atPath: brush.path) {
            env["BRUSH"] = brush.path
        } // Otherwise defer to tsplat.brush.path().
        env["HF_HOME"] = hf.path
        env["HF_HUB_OFFLINE"] = "1"
        job.environment = env
        let pipe = Pipe()
        job.standardOutput = pipe
        job.standardError = pipe
        job.standardInput = FileHandle.nullDevice
        do { try job.run() } catch { return fail(error.localizedDescription) }
        process = job
        activity = ProcessInfo.processInfo.beginActivity(
            options: .idleSystemSleepDisabled, reason: "Building a local 3D replay"
        )
        status = "Reading recording…"
        DispatchQueue.global(qos: .utility).async {
            let handle = pipe.fileHandleForReading
            var buffer = Data()
            while true {
                let bytes = handle.availableData
                buffer.append(bytes)
                if bytes.isEmpty { buffer.append(10) }
                if let end = buffer.lastIndex(of: 10) {
                    let chunk = String(decoding: buffer[...end], as: UTF8.self)
                    buffer.removeSubrange(...end)
                    DispatchQueue.main.async { self.receive(chunk) }
                }
                if bytes.isEmpty { break }
            }
            job.waitUntilExit()
            DispatchQueue.main.async { self.finish(job.terminationStatus) }
        }
    }

    func receive(_ chunk: String) {
        onLog?(chunk)
        log = String((log + chunk).suffix(8000))
        guard !stopping else { return }
        for line in chunk.split(whereSeparator: \.isNewline) where line.hasPrefix("PROGRESS ") {
            let parts = line.split(separator: " ", maxSplits: 2)
            if parts.count == 3, let fraction = Double(parts[1]), (0...1).contains(fraction) {
                progress = fraction
                status = String(parts[2])
            }
        }
    }

    func finish(_ code: Int32) {
        if let activity {
            ProcessInfo.processInfo.endActivity(activity)
            self.activity = nil
        }
        process = nil
        if stopping || code == 130 {
            status = "Cancelled"
            progress = 0
        } else if code == 0 {
            let artifacts = [output, report, comparison, world?.appendingPathComponent("index.html")].compactMap { $0 }
            if let bytes = readCommand(), artifacts.allSatisfy({
                (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
            }) {
                commandBytes = bytes
                status = "3D world and replay ready"
                progress = 1
                complete = true
            } else {
                fail("Incomplete export. Check the movies, report and .world folder.")
            }
        } else {
            fail(String(log.split(whereSeparator: \.isNewline).last ?? "Render failed. Check the log."))
        }
        stopping = false
        onStop?()
        onStop = nil
    }

    func cancel() {
        guard let process, process.isRunning, !stopping else { return }
        stopping = true
        status = "Cancelling…"
        process.interrupt()
    }
}

struct Panel: View {
    @ObservedObject var model: Replay
    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack {
                Image(systemName: "road.lanes").font(.largeTitle).foregroundStyle(.teal)
                VStack(alignment: .leading) {
                    Text("Reality View").font(.title.bold())
                    Text("HW4   •   Interactive 3D world and 1080p replay").foregroundStyle(.secondary)
                }
            }
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    VStack(alignment: .leading, spacing: 5) {
                        Text(model.input?.lastPathComponent ?? "Drop a TeslaCam recording here").font(.headline)
                        Text(model.input?.path ?? "Folder, ZIP or dated MP4 with its other cameras")
                            .foregroundStyle(.secondary).font(.callout)
                    }.lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Button("Choose…") { model.choose(inputMode: true) }
                }
                .padding(18).background(Color.teal.opacity(model.hovering ? 0.20 : 0.06))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.teal, style: StrokeStyle(dash: [5,4])))
                .onDrop(of: [.fileURL], isTargeted: $model.hovering) { items in
                    guard items.count == 1, let item = items.first else { return false }
                    item.loadDataRepresentation(forTypeIdentifier: UTType.fileURL.identifier) { data, _ in
                        if let data, let url = URL(dataRepresentation: data, relativeTo: nil), url.isFileURL {
                            DispatchQueue.main.async { model.select(url) }
                        }
                    }
                    return true
                }
                HStack {
                    Text("Save to").fontWeight(.medium)
                    Text(model.output?.path ?? "Movies").lineLimit(1).truncationMode(.middle)
                        .foregroundStyle(.secondary).help(model.output?.path ?? "")
                    Spacer()
                    Button("Change…") { model.choose(inputMode: false) }
                }
                Picker("Scenery", selection: $model.quality) {
                    Text("Auto").tag("auto")
                    Text("Fast").tag("fast")
                    Text("Standard").tag("standard")
                    Text("Refined").tag("refined")
                    Text("High detail").tag("detail")
                }
                .pickerStyle(.segmented)
                .onChange(of: model.quality) { _ in model.reset() }
                HStack {
                    Toggle("Also save a comparison", isOn: $model.compare).onChange(of: model.compare) { _ in model.reset() }
                    Spacer()
                    Toggle("First 15 seconds only", isOn: $model.preview).onChange(of: model.preview) { _ in model.reset() }
                }
                Text(model.quality == "auto"
                     ? "Reuses your best saved scenery. Builds new sections with Fast and exports every frame at 1080p."
                     : model.quality == "fast"
                     ? "Uses a shorter 3D fit across all sections, including those previously built at higher detail."
                     : model.quality == "detail"
                     ? "Uses higher-resolution camera images for scenery. A full drive can take hours on this Mac."
                     : model.quality == "refined"
                     ? "Checks camera alignment and uses smaller images to shorten processing. Exports at 1080p."
                     : "Uses the original camera alignment and a longer 3D fit. Exports at 1080p.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }.disabled(model.busy)
            Divider()
            HStack {
                Text(model.status).lineLimit(2).foregroundColor(model.failed ? .red : .primary)
                Spacer()
                if model.busy { Text(model.progress, format: .percent).monospacedDigit() }
            }
            ProgressView(value: model.progress).tint(.teal)
            HStack {
                Button("View Log") { model.details = true }.disabled(model.log.isEmpty)
                Spacer()
                if model.busy {
                    Button("Cancel") { model.cancel() }.disabled(model.stopping).keyboardShortcut(.cancelAction)
                } else if model.complete, let movie = model.output {
                    Button("Show in Finder") {
                        NSWorkspace.shared.activateFileViewerSelecting([movie, model.world].compactMap { $0 })
                    }
                    if let compare = model.comparison {
                        Button("Comparison") { NSWorkspace.shared.open(compare) }
                    }
                    Button("Replay") { NSWorkspace.shared.open(movie) }
                    Button("Open 3D World") { model.openWorld() }.keyboardShortcut(.defaultAction)
                } else {
                    Button("Build 3D World") { model.build() }
                        .disabled(model.input == nil).keyboardShortcut(.defaultAction)
                }
            }
        }
        .padding(26).frame(width: 610)
        .sheet(isPresented: $model.details) {
            VStack {
                ScrollView { Text(model.log).font(.system(.caption, design: .monospaced)).textSelection(.enabled) }
                Button("Done") { model.details = false }.keyboardShortcut(.defaultAction)
            }.padding().frame(width: 560, height: 380)
        }
    }
}

@MainActor
final class Delegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    let model = Replay()
    var window: NSWindow?
    func applicationDidFinishLaunching(_ notification: Notification) {
        let window = NSWindow(contentViewController: NSHostingController(rootView: Panel(model: model)))
        self.window = window
        window.styleMask = [.titled,.closable,.miniaturizable]
        window.title = "HW4 Reality"
        window.delegate = self
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }
    func application(_ application: NSApplication, open urls: [URL]) {
        if let url = urls.first { model.select(url) }
        window?.makeKeyAndOrderFront(nil)
    }
    func windowShouldClose(_ sender: NSWindow) -> Bool {
        NSApp.terminate(nil)
        return false
    }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard model.busy else { return .terminateNow }
        model.onStop = { sender.reply(toApplicationShouldTerminate: true) }
        model.cancel()
        return .terminateLater
    }
}

// The executable can also run one job without launching a window. Both
// entry points run the exact same build, validation and cancellation code.
@MainActor
func runOnce(_ args: ArraySlice<String>) -> Int32 {
    func error(_ message: String, _ code: Int32) -> Int32 {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        return code
    }
    let usage = "Usage: HW4Reality --build RECORDING [--out MOVIE.mp4] [--cache DIRECTORY] [--preview] [--no-comparison]"
    var args = args
    guard let input = args.popFirst(), !input.hasPrefix("--") else { return error(usage, 64) }
    let replay = Replay()
    var cache: URL?
    var movie: URL?
    while let flag = args.popFirst() {
        switch flag {
        case "--preview": replay.preview = true
        case "--no-comparison": replay.compare = false
        case "--cache", "--out":
            guard let value = args.popFirst(), !value.isEmpty, !value.hasPrefix("--") else { return error(usage, 64) }
            let url = URL(fileURLWithPath: value).standardizedFileURL
            if flag == "--cache" { cache = url }
            else {
                guard url.pathExtension.lowercased() == "mp4" else { return error(usage, 64) }
                movie = url
            }
        default: return error(usage, 64)
        }
    }
    replay.select(URL(fileURLWithPath: input).standardizedFileURL)
    if let movie { replay.output = movie }
    replay.onLog = { FileHandle.standardOutput.write(Data($0.utf8)) }
    replay.build(cache: cache)
    guard replay.busy else { return error(replay.status, 1) }
    // Install handlers only after launch. The child must inherit normal
    // signal dispositions so Python can clean up its temporary files.
    let signals = [SIGINT, SIGTERM].map { number in
        signal(number, SIG_IGN)
        let channel = DispatchSource.makeSignalSource(signal: number, queue: .main)
        channel.setEventHandler { replay.cancel() }
        channel.resume()
        return channel
    }
    defer { for channel in signals { channel.cancel() } }
    while replay.busy {
        _ = RunLoop.main.run(mode: .default, before: Date(timeIntervalSinceNow: 0.25))
    }
    if replay.complete { return 0 }
    return error(replay.status, replay.failed ? 1 : 130)
}

if CommandLine.arguments.dropFirst().first == "--build" {
    exit(runOnce(CommandLine.arguments.dropFirst(2)))
}

let app = NSApplication.shared
let delegate = Delegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
let menu = NSMenu()
let item = menu.addItem(withTitle: "HW4 Reality", action: nil, keyEquivalent: "")
item.submenu = NSMenu()
item.submenu?.addItem(withTitle: "Quit HW4 Reality", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
app.mainMenu = menu
app.run()
