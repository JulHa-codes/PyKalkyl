import AppKit

// IDE side of Optimizer Studio and Network Lab (STUDIO.md, "Desktop"): opens the tool windows, implements
// StudioHost, routes job events by tag, and shows the running job in the status bar.

/// Studio state stored on the IDE window controller (extensions cannot add stored properties).
final class StudioIntegration {
    var optimizerWindows: [OptimizerWindowController] = []
    var networkWindows: [NetworkDesignerWindowController] = []
    /// The running job (`job_started` … `job_finished`).
    var job: StudioJobInfo?
    /// The job was started outside a Run (e.g. a profile request), so the IDE marked itself busy for it.
    var holdsBusy = false
    var observers: [UUID: (StudioChange) -> Void] = [:]
    var lastSession: StudioSessionState?
    var lastDirectory: URL?
    var smokeStarted = false
    let indicator = StudioJobIndicator()
}

/// Compact job indicator for the status bar: kind icon, title, progress, step and a stop button.
final class StudioJobIndicator: NSStackView {
    var onStop: (() -> Void)?
    var onShow: (() -> Void)?
    private let icon = NSImageView()
    private let title = NSTextField(labelWithString: "")
    private let progress = NSProgressIndicator()
    private let step = NSTextField(labelWithString: "")
    private let stop = Theme.iconButton("stop.circle.fill", tip: "Stop the running job", target: nil, action: nil)

    init() {
        super.init(frame: .zero)
        orientation = .horizontal
        alignment = .centerY
        spacing = 6
        icon.symbolConfiguration = .init(pointSize: 10.5, weight: .semibold)
        icon.contentTintColor = Theme.accent
        title.font = .systemFont(ofSize: 11, weight: .semibold)
        title.textColor = .labelColor
        title.lineBreakMode = .byTruncatingTail
        title.widthAnchor.constraint(lessThanOrEqualToConstant: 220).isActive = true
        title.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        progress.style = .bar
        progress.controlSize = .small
        progress.isIndeterminate = true
        progress.minValue = 0
        progress.widthAnchor.constraint(equalToConstant: 110).isActive = true
        step.font = .monospacedDigitSystemFont(ofSize: 10.5, weight: .regular)
        step.textColor = Theme.muted
        stop.contentTintColor = Theme.danger
        stop.target = self
        stop.action = #selector(stopClicked)
        [icon, title, progress, step, stop].forEach(addArrangedSubview)
        isHidden = true
        setAccessibilityElement(true)
        setAccessibilityRole(.group)
        addGestureRecognizer(NSClickGestureRecognizer(target: self, action: #selector(showClicked)))
    }

    required init?(coder: NSCoder) { nil }

    func show(_ job: StudioJobInfo?) {
        guard let job else {
            progress.stopAnimation(nil)
            isHidden = true
            return
        }
        isHidden = false
        icon.image = NSImage(systemSymbolName: job.kind == "training" ? "point.3.connected.trianglepath.dotted" : "target",
                             accessibilityDescription: nil)
        title.stringValue = job.title
        if let total = job.total, total > 0 {
            progress.isIndeterminate = false
            progress.maxValue = Double(total)
            progress.doubleValue = Double(min(job.step, total))
            step.stringValue = "\(job.step)/\(total)"
        } else {
            progress.isIndeterminate = true
            progress.startAnimation(nil)
            step.stringValue = job.step > 0 ? String(job.step) : ""
        }
        if job.elapsed > 0 { step.stringValue += (step.stringValue.isEmpty ? "" : " · ") + StudioFormatting.duration(job.elapsed) }
        toolTip = "\(job.title) – click to show its window"
        setAccessibilityLabel("Job running: \(job.title), \(step.stringValue)")
    }

    @objc private func stopClicked() { onStop?() }
    @objc private func showClicked() { onShow?() }
}

extension IDEWindowController: StudioHost {
    var optimizerWindows: [OptimizerWindowController] {
        get { studio.optimizerWindows }
        set { studio.optimizerWindows = newValue }
    }

    var networkWindows: [NetworkDesignerWindowController] {
        get { studio.networkWindows }
        set { studio.networkWindows = newValue }
    }

    private var studioListeners: [StudioJobListener] { optimizerWindows + networkWindows }

    // MARK: StudioHost

    func studioRequest(_ method: String, _ params: [String: Any], completion: @escaping WorkerClient.Reply) {
        guard workerReady else {
            completion(.failure(WorkerError("Python is not ready yet.")))
            return
        }
        request(method, params, completion)
    }

    var studioDirectory: URL { activeDirectory }
    var studioVariables: [WorkspaceVariable] { variables }
    var studioJob: StudioJobInfo? { studio.job }

    var studioSession: StudioSessionState {
        StudioSessionState(ready: workerReady, busy: busy, debugging: debugState != .idle, appRunning: appRunning,
                           jobTag: studio.job?.tag, jobTitle: studio.job?.title, jobRunning: studio.job != nil)
    }

    func studioObserve(_ handler: @escaping (StudioChange) -> Void) -> StudioObservation {
        let id = UUID()
        studio.observers[id] = handler
        return StudioObservation { [weak self] in self?.studio.observers[id] = nil }
    }

    @discardableResult func studioShowScript(_ url: URL, text: String?, reveal: Bool) -> EditorTab? {
        let url = url.standardizedFileURL
        let previous = selectedTab
        let editor: EditorTab
        if let existing = openEditor(for: url) {
            let content = text ?? (try? String(contentsOf: url, encoding: .utf8))
            if let content, content != existing.textView.string {
                let view = existing.textView
                let whole = NSRange(location: 0, length: (view.string as NSString).length)
                if view.isEditable, view.shouldChangeText(in: whole, replacementString: content) {
                    view.replaceCharacters(in: whole, with: content)
                    view.didChangeText()
                } else {
                    view.string = content
                }
            }
            do {
                // Marks the tab saved; the file already holds this text (written by *_generate).
                try existing.save(to: url)
            } catch {
                studioLog("Could not save \(url.lastPathComponent): \(error.localizedDescription)\n", isError: true)
            }
            editor = existing
        } else {
            if let text, (try? String(contentsOf: url, encoding: .utf8)) != text {
                do {
                    try text.write(to: url, atomically: true, encoding: .utf8)
                } catch {
                    showError(error, message: "Could not write \(url.lastPathComponent)")
                    return nil
                }
            }
            guard openScript(url, reportError: !smoke), let opened = openEditor(for: url) else { return nil }
            editor = opened
            if !reveal, let previous, previous !== opened { editors.selectTabViewItem(previous.item) }
        }
        if reveal {
            editors.selectTabViewItem(editor.item)
            window?.makeKeyAndOrderFront(nil)
            window?.makeFirstResponder(editor.textView)
        }
        reloadBrowser()
        updateControls()
        return editor
    }

    @discardableResult func studioRunScript(_ url: URL, completion: @escaping WorkerClient.Reply) -> Bool {
        guard studioSession.canRun else {
            studioLog(busy ? "Python is busy; run again when it is ready.\n" : "Python is not ready to run the script.\n",
                      isError: true)
            return false
        }
        guard continuation.isEmpty else {
            studioLog("Finish the pending console command with a blank line before running a script.\n", isError: true)
            return false
        }
        let source: String
        do {
            source = try String(contentsOf: url, encoding: .utf8)
        } catch {
            studioLog("Could not read \(url.lastPathComponent): \(error.localizedDescription)\n", isError: true)
            return false
        }
        appendOutput("Run \(url.lastPathComponent)\n")
        runRequest("execute", ["source": source, "filename": url.standardizedFileURL.path], completion: completion)
        return true
    }

    func studioStop(completion: ((Error?) -> Void)?) {
        studioRequest("job_stop", [:]) { [weak self] result in
            if case let .failure(error) = result {
                self?.studioLog(error.localizedDescription + "\n", isError: true)
                completion?(error)
            } else {
                completion?(nil)
            }
        }
    }

    func studioLog(_ text: String, isError: Bool) {
        appendOutput(text.hasSuffix("\n") ? text : text + "\n", isError: isError)
    }

    func studioClosed(_ window: NSWindowController) {
        optimizerWindows.removeAll { $0 === window }
        networkWindows.removeAll { $0 === window }
    }

    // MARK: Opening tools

    enum StudioTool: String { case optimizer, network }

    static let optimizerSpecMarker = "# >>> pykalkyl-optim-spec"
    static let networkSpecMarker = "# >>> pykalkyl-net-spec"

    /// The tool whose definition script `source` is, if any.
    static func studioTool(of source: String) -> StudioTool? {
        func has(_ marker: String) -> Bool { source.hasPrefix(marker) || source.contains("\n" + marker) }
        if has(optimizerSpecMarker) { return .optimizer }
        if has(networkSpecMarker) { return .network }
        return nil
    }

    @discardableResult func openOptimizer(path: URL?, spec: [String: Any]?) -> OptimizerWindowController {
        if let path, let existing = optimizerWindows.first(where: { $0.edits(path) }) {
            existing.showWindow(nil)
            return existing
        }
        let controller = OptimizerWindowController(host: self, path: path?.standardizedFileURL, spec: spec)
        optimizerWindows.append(controller)
        controller.showWindow(nil)
        return controller
    }

    @discardableResult func openNetwork(path: URL?, spec: [String: Any]?) -> NetworkDesignerWindowController {
        if let path, let existing = networkWindows.first(where: { $0.edits(path) }) {
            existing.showWindow(nil)
            return existing
        }
        let controller = NetworkDesignerWindowController(host: self, path: path?.standardizedFileURL, spec: spec)
        networkWindows.append(controller)
        controller.showWindow(nil)
        return controller
    }

    @objc func newOptimization() { openOptimizer(path: nil, spec: nil) }

    @objc func newNetwork() { openNetwork(path: nil, spec: nil) }

    /// Opens the tool for the definition script in the current editor tab.
    @objc func openInStudio() {
        guard let editor = selectedTab else { return }
        guard let tool = Self.studioTool(of: editor.textView.string) else {
            studioAlert("Not a tool definition script",
                        "Open in Studio works with scripts written by Optimizer Studio (…_problem.py) or Network Lab "
                        + "(…_net.py). Use New Optimization… or New Network… to start one.")
            return
        }
        guard let url = editor.url else {
            studioAlert("Save the script first",
                        "The tool writes its run and validation scripts next to the definition script, so it needs "
                        + "a saved file.")
            return
        }
        if editor.isDirty { save(editor, to: url) }
        switch tool {
        case .optimizer: openOptimizer(path: url, spec: nil)
        case .network: openNetwork(path: url, spec: nil)
        }
    }

    private func studioAlert(_ title: String, _ text: String) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = text
        if let window, !smoke { alert.beginSheetModal(for: window) } else if !smoke { alert.runModal() }
    }

    // MARK: Worker events

    /// `job_started`, `job_progress`, `job_finished` and `studio_open` from WorkerClient.onStudioEvent.
    func studioEvent(_ name: String, _ frame: [String: Any]) {
        switch name {
        case "studio_open":
            studioOpenRequested(frame)
            return
        case "job_started":
            studio.job = StudioJobInfo(started: frame)
            if !busy {
                busy = true
                studio.holdsBusy = true
            }
            status.stringValue = "Running · \(studio.job?.title ?? "job")"
        case "job_progress":
            if studio.job == nil { studio.job = StudioJobInfo(started: frame) }
            studio.job?.update(progress: frame)
        case "job_finished":
            studio.job = nil
            if studio.holdsBusy {
                studio.holdsBusy = false
                busy = false
            }
            if workerReady { status.stringValue = busy ? "Python running…" : "Python ready" }
        default:
            return
        }
        studio.indicator.show(studio.job)
        if name != "job_progress" { updateControls() }
        let tag = frame["tag"] as? String
        if let tag { studioListeners.first { $0.studioTag == tag }?.studioJobEvent(name, frame) }
    }

    private func studioOpenRequested(_ frame: [String: Any]) {
        let tool = StudioTool(rawValue: frame["tool"] as? String ?? "")
        let spec = frame["spec"] as? [String: Any]
        var path: URL?
        if let text = frame["path"] as? String, !text.isEmpty {
            path = text.hasPrefix("/") ? URL(fileURLWithPath: text) : activeDirectory.appendingPathComponent(text)
        }
        switch tool {
        case .optimizer: openOptimizer(path: path, spec: spec)
        case .network: openNetwork(path: path, spec: spec)
        case nil: studioLog("Unknown tool requested: \(frame["tool"] ?? "none")\n", isError: true)
        }
    }

    /// Wires the status bar indicator (called once from buildStatusBar).
    func studioIndicatorView() -> NSView {
        studio.indicator.onStop = { [weak self] in self?.studioStop(completion: nil) }
        studio.indicator.onShow = { [weak self] in
            guard let self, let tag = self.studio.job?.tag else { return }
            (self.studioListeners.first { $0.studioTag == tag } as? NSWindowController)?.showWindow(nil)
        }
        return studio.indicator
    }

    /// Called from updateControls: tells observers about session state changes.
    func studioSessionChanged() {
        let state = studioSession
        guard state != studio.lastSession else { return }
        studio.lastSession = state
        studio.observers.values.forEach { $0(.session(state)) }
        NotificationCenter.default.post(name: .studioSessionChanged, object: self, userInfo: ["state": state])
    }

    /// Called after the workspace variables (or the working directory) changed.
    func studioVariablesChanged() {
        let values = variables
        studio.observers.values.forEach { $0(.variables(values)) }
        NotificationCenter.default.post(name: .studioVariablesChanged, object: self, userInfo: ["variables": values])
        if studio.lastDirectory != activeDirectory {
            studio.lastDirectory = activeDirectory
            let directory = activeDirectory
            studio.observers.values.forEach { $0(.directory(directory)) }
        }
    }

    /// Python stopped: a running job ends as failed for its window, the indicator disappears.
    func studioWorkerStopped(_ message: String) {
        if let job = studio.job {
            studio.job = nil
            studio.holdsBusy = false
            studio.indicator.show(nil)
            let frame: [String: Any] = ["v": 1, "event": "job_finished", "job": job.id, "status": "failed",
                                        "summary": ["message": message], "elapsed": job.elapsed, "tag": job.tag ?? NSNull()]
            if let tag = job.tag { studioListeners.first { $0.studioTag == tag }?.studioJobEvent("job_finished", frame) }
        }
    }

    /// Menu and toolbar validation for the Studio commands; nil when `action` is not one of them.
    func validateStudioAction(_ action: Selector?) -> Bool? {
        switch action {
        case #selector(newOptimization), #selector(newNetwork): return debugState == .idle
        case #selector(openInStudio): return debugState == .idle && selectedTab != nil
        default: return nil
        }
    }

    // MARK: Smoke tests

    func startStudioSmoke(_ tool: StudioSmokeTest.Tool) {
        guard !studio.smokeStarted else { return }
        studio.smokeStarted = true
        let host = StudioSmokeTest.Host(
            studio: self,
            openOptimizer: { [unowned self] path, spec in self.openOptimizer(path: path, spec: spec) },
            openNetwork: { [unowned self] path, spec in self.openNetwork(path: path, spec: spec) },
            console: { [weak self] source, completion in
                guard let self, self.consoleReady else { return completion("The console is not ready") }
                self.sendConsole(source) { completion(nil) }
            },
            busy: { [weak self] in self?.busy ?? true },
            stop: { [weak self] in self?.stop() })
        StudioSmokeTest.start(tool, host: host)
    }
}
