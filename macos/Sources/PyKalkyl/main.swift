import AppKit
import os.log

func processAgeMilliseconds() -> Double? {
    let pid = getpid()
    var info = kinfo_proc()
    var count = MemoryLayout<kinfo_proc>.size
    var mib = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
    let status = mib.withUnsafeMutableBufferPointer {
        sysctl($0.baseAddress, u_int($0.count), &info, &count, nil, 0)
    }
    let start = info.kp_proc.p_starttime
    guard status == 0, start.tv_sec > 0 else { return nil }
    var now = timeval()
    gettimeofday(&now, nil)
    return Double(now.tv_sec - start.tv_sec) * 1000 + Double(now.tv_usec - start.tv_usec) / 1000
}

let arguments = CommandLine.arguments
let smoke = arguments.contains("--smoke-test")
let performance = !smoke && arguments.contains("--performance-test") ? DesktopBenchmark() : nil
performance?.mainEntry = processAgeMilliseconds()
let app = NSApplication.shared
let script = arguments.firstIndex(of: "--smoke-script").flatMap { index in
    arguments.indices.contains(index + 1) ? URL(fileURLWithPath: arguments[index + 1]) : nil
}
let smokeModel = arguments.firstIndex(of: "--smoke-model").flatMap { index in
    arguments.indices.contains(index + 1) ? URL(fileURLWithPath: arguments[index + 1]) : nil
}
// `--smoke-optim` / `--smoke-nn`: scripted Optimizer Studio / Network Lab checks (StudioSmokeTest.swift).
StudioSmokeTest.requested = smoke ? nil : StudioSmokeTest.tool(from: arguments)
let delegate = PyKalkylApp(smoke: smoke, performance: performance, smokeScript: script, smokeModel: smokeModel)
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()

final class PyKalkylApp: NSObject, NSApplicationDelegate {
    private let smoke: Bool
    private let performance: DesktopBenchmark?
    private let smokeScript: URL?
    private let smokeModel: URL?
    private var controller: IDEWindowController?

    init(smoke: Bool, performance: DesktopBenchmark?, smokeScript: URL?, smokeModel: URL? = nil) {
        self.smoke = smoke
        self.performance = performance
        self.smokeScript = smokeScript
        self.smokeModel = smokeModel
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        performance?.didFinishLaunching = processAgeMilliseconds()
        let processDirectory = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let access = FolderAccess.shared
        let restored = access.restore()
        let interactive = !arguments.contains { $0.hasPrefix("--smoke") || $0 == "--performance-test" }
        var directory = processDirectory.path == "/" ? FileManager.default.homeDirectoryForCurrentUser : processDirectory
        if access.isSandboxed && interactive {
            // Inside the sandbox the home folder is the empty container: use the last granted folder or ask.
            directory = restored ?? access.requestFolder(message: "Wähle den Arbeitsordner für PyKalkyl. Skripte, Daten und Ergebnisse liegen darin.") ?? directory
        }
        let controller = IDEWindowController(directory: directory, smoke: smoke, performance: performance,
                                             smokeScript: smokeScript, smokeModel: smoke ? nil : smokeModel)
        performance?.windowBuilt = processAgeMilliseconds()
        self.controller = controller
        // Update checks only in interactive runs of the direct-download edition (see Updater.swift).
        if interactive { SoftwareUpdater.shared.start() }
        NSApp.mainMenu = controller.makeMenu()
        controller.showWindow(nil)
        NSApp.activate(ignoringOtherApps: true)
        performance?.editorReady = processAgeMilliseconds()
        os_signpost(.event, log: performanceLog, name: "Editor Ready")
        controller.start()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        controller?.confirmDiscardAll() == false ? .terminateCancel : .terminateNow
    }

    func applicationWillTerminate(_ notification: Notification) {
        controller?.stop()
    }
}
