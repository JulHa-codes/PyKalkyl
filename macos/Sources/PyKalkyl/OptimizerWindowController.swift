import AppKit

/// Window that handles the tool's key equivalents (⌘S, ⌘R, ⌘.) before the main menu sees them.
private final class OptimizerWindow: NSWindow {
    weak var controller: OptimizerWindowController?

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        if let controller, flags == .command, let key = event.charactersIgnoringModifiers?.lowercased() {
            switch key {
            case "s": controller.save(); return true
            case "r": controller.run(); return true
            case ".": controller.stop(); return true
            default: break
            }
        }
        return super.performKeyEquivalent(with: event)
    }
}

/// Optimizer Studio (STUDIO.md, M36): fits model parameters to data (`fit`) or minimizes an objective
/// (`minimize`). The window edits the spec in steps (Data → Model → Parameters → Run → Validation), checks it
/// with `optim_check`, writes the scripts with `optim_generate`, runs `<name>_run.py`, follows the job events
/// and shows the optimizer report.
final class OptimizerWindowController: NSWindowController, NSWindowDelegate, StudioJobListener, NSTextFieldDelegate {
    private enum Activity: Equatable {
        case idle, loading, saving, running, reporting
        case profiling(String)
    }

    private weak var host: StudioHost?
    let problem: OptimizerDocument
    private(set) var library = OptimizerLibrary.empty
    private(set) var check: OptimizerCheck?
    private(set) var report: [String: Any]?
    /// The last `job_finished` status of a run of this problem (finished, stopped, failed).
    private(set) var lastJobStatus: String?
    /// Figure ids from the last figure request.
    private(set) var lastFigures: [Int] = []
    private(set) var lastProfile: [String: Any]?
    /// Suppresses sheets and alerts (smoke tests).
    var testing = StudioSmokeTest.requested != nil
    private var activity = Activity.idle { didSet { updateControls() } }
    private var observation: StudioObservation?
    private var checkWork: DispatchWorkItem?
    private var checkGeneration = 0
    private var checkPending = false
    private var checking = false
    private var libraryPending = true
    private var parsePending: URL?
    private var reportPending = false
    private var externalRun = false
    /// A job with this tag that is not an optimizer run (e.g. a profile started elsewhere).
    private var ignoringJob = false
    private var runStatus: String?
    /// Generated files by role (problem, run, validate, data) from the last save.
    private var generated: [String: URL] = [:]
    private let textUndo = UndoManager()

    private let steps = StepSidebarView(steps: [
        .init(id: "data", title: "Data", symbol: "tablecells"),
        .init(id: "model", title: "Model", symbol: "function"),
        .init(id: "parameters", title: "Parameters", symbol: "slider.horizontal.3"),
        .init(id: "run", title: "Run", symbol: "play.circle"),
        .init(id: "validation", title: "Validation", symbol: "checkmark.seal"),
    ], title: "Optimizer Studio")
    let dataPane = OptimizerDataPane()
    let modelPane = OptimizerModelPane()
    let parametersPane = OptimizerParametersPane()
    let runPane = OptimizerRunPane()
    let validationPane = OptimizerValidationPane()
    private let container = NSView()
    private weak var shownPane: NSView?
    private lazy var checkButton = StudioToolbarRow.button("Check", symbol: "checkmark.circle", target: self,
                                                           action: #selector(checkClicked),
                                                           tip: "Check the problem and evaluate the start values")
    private lazy var saveButton = StudioToolbarRow.button("Save", symbol: "square.and.arrow.down", target: self,
                                                          action: #selector(saveClicked),
                                                          tip: "Write the definition, run and validation scripts (⌘S)")
    private lazy var scriptButton = StudioToolbarRow.button("", symbol: "doc.text", target: self, action: #selector(showScript),
                                                            tip: "Show the definition script in the editor")
    private lazy var runButton = StudioToolbarRow.button("Run", symbol: "play.fill", target: self, action: #selector(runClicked),
                                                         prominent: true, tip: "Save and run the optimization (⌘R)")
    private lazy var stopButton = StudioToolbarRow.button("Stop", symbol: "stop.fill", target: self,
                                                          action: #selector(stopClicked),
                                                          tip: "Stop the run and keep the best point so far (⌘.)")
    private lazy var validateButton = StudioToolbarRow.button("Validate", symbol: "checkmark.seal", target: self,
                                                              action: #selector(validateClicked),
                                                              tip: "Show the validation of the last result in the session")
    private let nameField = OptimizerUI.field("name", width: 130)
    private let modeControl = NSSegmentedControl(labels: ["Fit to data", "Minimize objective"], trackingMode: .selectOne,
                                                 target: nil, action: nil)
    private let statusIcon = NSImageView()
    private let statusLabel = OptimizerUI.label("", size: 11.5)
    private let savedLabel = OptimizerUI.label("", size: 11, color: Theme.muted)

    init(host: StudioHost, path: URL?, spec: [String: Any]?) {
        self.host = host
        let directory = path?.deletingLastPathComponent() ?? host.studioDirectory
        var initial: OptimizerSpec
        if let spec {
            initial = OptimizerSpec(spec)
            if spec["name"] == nil, let path { initial.name = OptimizerDocument.name(of: path) }
        } else if let path {
            initial = OptimizerSpec.newProblem(name: OptimizerDocument.name(of: path))
        } else {
            initial = OptimizerSpec.newProblem(name: OptimizerDocument.uniqueName(base: "fit", directory: directory))
        }
        problem = OptimizerDocument(spec: initial, path: spec != nil ? path : nil, directory: directory)
        let window = OptimizerWindow(contentRect: NSRect(x: 0, y: 0, width: 1120, height: 760),
                                     styleMask: [.titled, .closable, .miniaturizable, .resizable],
                                     backing: .buffered, defer: false)
        window.minSize = NSSize(width: 860, height: 560)
        window.tabbingMode = .disallowed
        super.init(window: window)
        window.controller = self
        window.delegate = self
        build()
        wire()
        window.center()
        if spec == nil, let path {
            problem.path = path
            parsePending = path
            activity = .loading
        }
        observation = host.studioObserve { [weak self] change in self?.studioChanged(change) }
        NotificationCenter.default.addObserver(self, selector: #selector(fieldEditingEnded(_:)),
                                               name: NSControl.textDidEndEditingNotification, object: nil)
        startPendingWork()
        refreshAll()
        scheduleCheck(after: 0.05)
    }

    required init?(coder: NSCoder) { nil }

    deinit { NotificationCenter.default.removeObserver(self) }

    /// Spec name: routes `job_*` events whose `tag` equals it to this window.
    var studioTag: String { problem.spec.name }

    /// The definition script (`<name>_problem.py`), nil until the first save.
    var path: URL? { problem.path }

    /// Whether this window edits the definition script at `path`.
    func edits(_ path: URL) -> Bool {
        guard let current = problem.path else { return false }
        return current.standardizedFileURL.resolvingSymlinksInPath() == path.standardizedFileURL.resolvingSymlinksInPath()
    }

    var isLoaded: Bool { activity != .loading }
    var isIdle: Bool { activity == .idle }

    // MARK: Layout

    private func build() {
        guard let window else { return }
        let surface = SurfaceView(fill: Theme.canvas)
        modeControl.target = self
        modeControl.action = #selector(modeChanged)
        modeControl.setAccessibilityLabel("Problem type")
        nameField.delegate = self
        nameField.toolTip = "Problem name: an identifier, also the prefix of the files"
        nameField.setAccessibilityLabel("Problem name")
        let nameLabel = OptimizerUI.label("Name", size: 11.5, color: .secondaryLabelColor)
        let toolbar = StudioToolbarRow([checkButton, saveButton, scriptButton, separator(), runButton, stopButton,
                                        validateButton, StudioToolbarRow.spacer(), nameLabel, nameField, modeControl])
        let line = SurfaceView(fill: Theme.cardBorder)
        statusIcon.symbolConfiguration = .init(pointSize: 11, weight: .semibold)
        statusIcon.setContentHuggingPriority(.required, for: .horizontal)
        statusLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let statusBar = StudioToolbarRow([statusIcon, statusLabel, StudioToolbarRow.spacer(), savedLabel])
        statusBar.stack.edgeInsets = NSEdgeInsets(top: 3, left: 12, bottom: 3, right: 12)
        statusBar.addGestureRecognizer(NSClickGestureRecognizer(target: self, action: #selector(statusClicked)))
        statusBar.toolTip = "Click to go to the step with the first problem"
        let sideLine = SurfaceView(fill: Theme.cardBorder)
        let topLine = SurfaceView(fill: Theme.cardBorder)
        [toolbar, line, steps, sideLine, container, topLine, statusBar].forEach {
            surface.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        let statusHeight = statusBar.constraints.first { $0.firstAttribute == .height }
        statusHeight?.isActive = false
        NSLayoutConstraint.activate([
            toolbar.topAnchor.constraint(equalTo: surface.topAnchor),
            toolbar.leadingAnchor.constraint(equalTo: surface.leadingAnchor),
            toolbar.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
            line.topAnchor.constraint(equalTo: toolbar.bottomAnchor),
            line.leadingAnchor.constraint(equalTo: surface.leadingAnchor),
            line.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
            line.heightAnchor.constraint(equalToConstant: 1),
            steps.topAnchor.constraint(equalTo: line.bottomAnchor),
            steps.leadingAnchor.constraint(equalTo: surface.leadingAnchor),
            steps.bottomAnchor.constraint(equalTo: topLine.topAnchor),
            steps.widthAnchor.constraint(equalToConstant: 200),
            sideLine.topAnchor.constraint(equalTo: line.bottomAnchor),
            sideLine.bottomAnchor.constraint(equalTo: topLine.topAnchor),
            sideLine.leadingAnchor.constraint(equalTo: steps.trailingAnchor),
            sideLine.widthAnchor.constraint(equalToConstant: 1),
            container.topAnchor.constraint(equalTo: line.bottomAnchor),
            container.leadingAnchor.constraint(equalTo: sideLine.trailingAnchor),
            container.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
            container.bottomAnchor.constraint(equalTo: topLine.topAnchor),
            topLine.leadingAnchor.constraint(equalTo: surface.leadingAnchor),
            topLine.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
            topLine.heightAnchor.constraint(equalToConstant: 1),
            topLine.bottomAnchor.constraint(equalTo: statusBar.topAnchor),
            statusBar.leadingAnchor.constraint(equalTo: surface.leadingAnchor),
            statusBar.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
            statusBar.bottomAnchor.constraint(equalTo: surface.bottomAnchor),
            statusBar.heightAnchor.constraint(equalToConstant: 26),
        ])
        window.contentView = surface
        showPane("data")
    }

    private func separator() -> NSView {
        let view = SurfaceView(fill: Theme.cardBorder)
        view.widthAnchor.constraint(equalToConstant: 1).isActive = true
        view.heightAnchor.constraint(equalToConstant: 20).isActive = true
        return view
    }

    private func wire() {
        let edit: OptimizerEdit = { [weak self] action, key, change in self?.problem.edit(action, coalescing: key, change) }
        for pane in panes.values { pane.onEdit = edit }
        modelPane.textUndo = textUndo
        modelPane.onEvaluate = { [weak self] in self?.checkNow() }
        runPane.onRun = { [weak self] in self?.run() }
        runPane.onStop = { [weak self] in self?.stop() }
        validationPane.onFigures = { [weak self] names in self?.openFigures(names) }
        validationPane.onProfile = { [weak self] name in self?.profile(name) }
        validationPane.onRefresh = { [weak self] in self?.fetchReport(select: false) }
        validationPane.solverLabel = { [weak self] id in self?.library.solver(id)?.label ?? id }
        steps.onSelect = { [weak self] _, step in self?.showPane(step.id) }
        problem.onChange = { [weak self] previous in self?.documentChanged(previous) }
    }

    private var panes: [String: OptimizerPane] {
        ["data": dataPane, "model": modelPane, "parameters": parametersPane, "run": runPane, "validation": validationPane]
    }

    /// Shows the pane of a step (data, model, parameters, run, validation).
    func showPane(_ id: String) {
        guard let pane = panes[id] else { return }
        if steps.selectedStep?.id != id { steps.select(id: id) }
        guard shownPane !== pane else { return }
        shownPane?.removeFromSuperview()
        pin(pane, in: container)
        shownPane = pane
        refreshAll()
    }

    var selectedStep: String? { steps.selectedStep?.id }

    // MARK: State

    private var state: OptimizerPaneState {
        OptimizerPaneState(spec: problem.spec, library: library, check: check, variables: host?.studioVariables ?? [],
                           session: host?.studioSession ?? StudioSessionState())
    }

    private func refreshAll() {
        let state = self.state
        for pane in panes.values { pane.update(state) }
        if nameField.currentEditor() == nil && nameField.stringValue != state.spec.name {
            nameField.stringValue = state.spec.name
            nameField.textColor = .controlTextColor
        }
        modeControl.selectedSegment = state.spec.isFit ? 0 : 1
        window?.title = "Optimizer Studio — \(state.spec.name)"
        window?.isDocumentEdited = problem.isDirty
        window?.representedURL = problem.path
        refreshSteps()
        refreshStatus()
        updateControls()
    }

    private func refreshSteps() {
        let spec = problem.spec
        for id in ["data", "model", "parameters"] {
            var status = StepSidebarView.Status.none
            if let check {
                let list = check.diagnostics(for: id, mode: spec.mode)
                status = list.contains { $0.severity == .error } ? .error : list.isEmpty ? .ok : .warning
            }
            steps.setStatus(status, for: id)
        }
        let dataSubtitle = spec.isFit
            ? "\(spec.inputs.count) input\(spec.inputs.count == 1 ? "" : "s") · \(spec.outputs.count) output\(spec.outputs.count == 1 ? "" : "s")"
            : (spec.dataNames.isEmpty ? "No data" : "\(spec.dataNames.count) constant\(spec.dataNames.count == 1 ? "" : "s")")
        steps.setSubtitle(dataSubtitle, for: "data")
        let text = spec.function.form == "code" ? "Code" : spec.function.expression
        steps.setSubtitle(text.isEmpty ? (spec.isFit ? "No model yet" : "No objective yet") : text, for: "model")
        let solver = library.solver(spec.solver)?.label ?? spec.solver
        steps.setSubtitle("\(spec.parameters.count) param. · \(solver)", for: "parameters")
        switch (activity, runStatus) {
        case (.running, _): steps.setStatus(.running, for: "run")
        case (_, "converged"?), (_, "finished"?): steps.setStatus(.ok, for: "run")
        case (_, "stopped"?), (_, "max_iter"?): steps.setStatus(.warning, for: "run")
        case (_, "failed"?): steps.setStatus(.error, for: "run")
        default: steps.setStatus(.none, for: "run")
        }
        steps.setSubtitle(runPane.lastStep > 0 ? "\(runPane.lastStep) evaluations" : nil, for: "run")
        if let report {
            let info = report["diagnostics"] as? [String: Any] ?? [:]
            let warnings = !(info["warnings"] as? [Any] ?? []).isEmpty || info["identifiable"] as? Bool == false
            steps.setStatus(report["status"] as? String == "failed" ? .error : warnings ? .warning : .ok, for: "validation")
            let train = (report["metrics"] as? [String: Any])?["train"] as? [String: Any]
            steps.setSubtitle(train?["r2"] != nil ? "R² \(StudioFormatting.number(train?["r2"], digits: 4))"
                              : "f = \(StudioFormatting.number(report["fun"], digits: 4))", for: "validation")
        } else {
            steps.setStatus(.none, for: "validation")
            steps.setSubtitle(nil, for: "validation")
        }
    }

    private func refreshStatus() {
        func show(_ text: String, _ symbol: String, _ color: NSColor) {
            statusLabel.stringValue = text
            statusLabel.toolTip = text
            statusIcon.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
            statusIcon.contentTintColor = color
        }
        switch activity {
        case .loading: show("Reading \(problem.path?.lastPathComponent ?? "the script")…", "doc.text.magnifyingglass", Theme.muted)
        case .saving: show("Writing the scripts…", "square.and.arrow.down", Theme.accent)
        case .running: show("Running \(problem.runURL.lastPathComponent)…", "play.circle.fill", Theme.accent)
        case .reporting: show("Preparing the validation…", "checkmark.seal", Theme.accent)
        case let .profiling(name): show("Profiling \(name)…", "chart.xyaxis.line", Theme.accent)
        case .idle:
            if host?.studioSession.ready != true {
                show("Waiting for Python…", "hourglass", Theme.muted)
            } else if let check, check.hasErrors {
                let count = check.errors.count
                show("\(count) problem\(count == 1 ? "" : "s"): \(check.errors[0].message)", "xmark.octagon.fill", Theme.danger)
            } else if let check, !check.warnings.isEmpty {
                show(check.warnings[0].message, "exclamationmark.triangle.fill", Theme.amber)
            } else if checking || check == nil {
                show("Checking…", "ellipsis.circle", Theme.muted)
            } else {
                show("Ready to run", "checkmark.circle.fill", Theme.success)
            }
        }
        if let path = problem.path {
            savedLabel.stringValue = (problem.isDirty ? "Edited · " : "Saved · ") + path.lastPathComponent
        } else {
            savedLabel.stringValue = "Not saved · \(problem.directory.lastPathComponent)"
        }
    }

    private var canRun: Bool {
        guard let session = host?.studioSession else { return false }
        return session.canRun && !session.jobRunning && activity == .idle && !(check?.hasErrors ?? false)
    }

    private var canStop: Bool {
        guard let session = host?.studioSession else { return false }
        if activity == .running { return true }
        if case .profiling = activity { return session.jobRunning }
        return session.jobRunning && session.jobTag == studioTag
    }

    private func updateControls() {
        let session = host?.studioSession ?? StudioSessionState()
        let quiet = session.ready && !session.busy && !session.debugging && !session.appRunning
        checkButton.isEnabled = quiet && activity == .idle
        saveButton.isEnabled = quiet && activity == .idle
        scriptButton.isEnabled = problem.path.map { FileManager.default.fileExists(atPath: $0.path) } ?? false
        runButton.isEnabled = canRun
        stopButton.isEnabled = canStop
        validateButton.isEnabled = session.canRun && activity == .idle
            && (host?.studioVariables.contains { $0.name == problem.resultName } ?? false)
        runPane.setControls(canRun: canRun, canStop: canStop)
        modeControl.isEnabled = activity == .idle || activity == .reporting
    }

    // MARK: Changes

    private func documentChanged(_ previous: OptimizerSpec) {
        refreshAll()
        if previous.name != problem.spec.name && problem.path != nil {
            // A new name writes new files at the next save.
            refreshStatus()
        }
        scheduleCheck()
    }

    private func studioChanged(_ change: StudioChange) {
        switch change {
        case .variables:
            refreshAll()
            scheduleCheck()
        case let .session(state):
            if state.ready { startPendingWork() }
            if checkPending && state.ready && !state.busy && !state.debugging && !state.appRunning { checkNow() }
            if reportPending && state.canRun && activity == .idle {
                reportPending = false
                fetchReport(select: false, quiet: true)
            }
            refreshAll()
        case let .directory(url):
            if problem.path == nil {
                problem.directory = url
                refreshStatus()
            }
        }
    }

    /// Loads the solver library and parses the definition script once Python is ready.
    private func startPendingWork() {
        guard let host, host.studioSession.ready else { return }
        if libraryPending {
            libraryPending = false
            host.studioRequest("optim_library", [:]) { [weak self] result in
                guard let self else { return }
                switch result {
                case let .success(value):
                    self.library = OptimizerLibrary(value)
                    self.refreshAll()
                case let .failure(error):
                    self.libraryPending = true
                    self.host?.studioLog("Optimizer Studio: the solver library is unavailable: \(error.localizedDescription)",
                                         isError: true)
                }
            }
        }
        if let url = parsePending, !host.studioSession.busy {
            parsePending = nil
            load(url)
        }
    }

    private func load(_ url: URL) {
        guard let host else { return }
        let source: String
        do {
            source = try String(contentsOf: url, encoding: .utf8)
        } catch {
            activity = .idle
            host.studioLog("Could not read \(url.lastPathComponent): \(error.localizedDescription)", isError: true)
            return
        }
        host.studioRequest("optim_parse", ["source": source]) { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(value):
                var spec = OptimizerSpec(value["spec"] as? [String: Any] ?? [:])
                if (value["spec"] as? [String: Any])?["name"] == nil { spec.name = OptimizerDocument.name(of: url) }
                self.problem.directory = url.deletingLastPathComponent()
                self.problem.load(spec, saved: true)
                for warning in value["warnings"] as? [String] ?? [] {
                    self.host?.studioLog("\(url.lastPathComponent): \(warning)", isError: true)
                }
            case let .failure(error):
                self.host?.studioLog("Could not open \(url.lastPathComponent) in Optimizer Studio: "
                                     + error.localizedDescription, isError: true)
                self.alert("Could not read the problem", error.localizedDescription)
            }
            self.activity = .idle
            self.refreshAll()
            self.checkNow()
        }
    }

    // MARK: Check

    private func scheduleCheck(after delay: TimeInterval = 0.4) {
        checkWork?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.checkNow() }
        checkWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
    }

    /// Runs `optim_check` now (or as soon as Python is free).
    func checkNow() {
        checkWork?.cancel()
        guard let host, activity != .loading else { return }
        let session = host.studioSession
        guard session.ready && !session.busy && !session.debugging && !session.appRunning else {
            checkPending = true
            return
        }
        checkPending = false
        checkGeneration += 1
        let generation = checkGeneration
        let spec = problem.spec
        checking = true
        refreshStatus()
        host.studioRequest("optim_check", ["spec": spec.dictionary, "directory": problem.directory.path]) { [weak self] result in
            guard let self, generation == self.checkGeneration else { return }
            self.checking = false
            switch result {
            case let .success(value):
                self.check = OptimizerCheck(value, checked: spec)
            case let .failure(error):
                // Not a problem of the spec: keep Run possible and say why there is no check.
                self.check = OptimizerCheck(["diagnostics": [["path": "", "severity": "warning",
                                                              "message": "The problem could not be checked: "
                                                                + error.localizedDescription]]], checked: spec)
            }
            self.refreshAll()
        }
    }

    // MARK: Save

    func save() { save(reveal: false, completion: nil) }

    /// Writes all files with `optim_generate` and shows the definition script in an editor tab.
    func save(reveal: Bool, completion: ((Bool) -> Void)?) {
        guard let host, activity == .idle || activity == .running else { completion?(false); return }
        let session = host.studioSession
        guard session.ready && !session.busy && !session.debugging && !session.appRunning else {
            host.studioLog("Python is busy; save again when it is ready.", isError: true)
            completion?(false)
            return
        }
        guard isIdentifier(problem.spec.name) else {
            alert("Invalid name", "The problem name must be an identifier (letters, digits and _).")
            completion?(false)
            return
        }
        let target = problem.problemURL
        let exists = FileManager.default.fileExists(atPath: target.path)
        if exists && !edits(target) && !testing, let window {
            let alert = NSAlert()
            alert.messageText = "Replace \(target.lastPathComponent)?"
            alert.informativeText = "A problem named \(problem.spec.name) already exists in this folder. Saving replaces "
                + "its scripts (code in its user region is kept)."
            alert.addButton(withTitle: "Replace")
            alert.addButton(withTitle: "Cancel")
            alert.beginSheetModal(for: window) { [weak self] response in
                if response == .alertFirstButtonReturn { self?.generate(reveal: reveal, completion: completion) }
                else { completion?(false) }
            }
            return
        }
        generate(reveal: reveal, completion: completion)
    }

    private func generate(reveal: Bool, completion: ((Bool) -> Void)?) {
        guard let host else { completion?(false); return }
        let spec = problem.spec
        var params: [String: Any] = ["spec": spec.dictionary, "directory": problem.directory.path]
        if let source = try? String(contentsOf: problem.problemURL, encoding: .utf8) {
            params["sources"] = ["problem": source]
        }
        let previous = activity
        activity = .saving
        host.studioRequest("optim_generate", params) { [weak self] result in
            guard let self else { return }
            self.activity = previous == .running ? .running : .idle
            switch result {
            case let .success(value):
                var files: [String: URL] = [:]
                var problemSource: String?
                for file in value["files"] as? [[String: Any]] ?? [] {
                    guard let path = file["path"] as? String else { continue }
                    let url = URL(fileURLWithPath: path, relativeTo: self.problem.directory).standardizedFileURL
                    let role = file["role"] as? String ?? url.lastPathComponent
                    files[role] = url
                    if role == "problem" || role == "definition" || url.lastPathComponent.hasSuffix("_problem.py") {
                        files["problem"] = url
                        problemSource = file["source"] as? String
                    }
                }
                if let data = value["data"] as? String { files["data"] = URL(fileURLWithPath: data) }
                self.generated = files
                let problem = files["problem"] ?? self.problem.problemURL
                if self.problem.spec == spec { self.problem.markSaved() }
                self.problem.path = problem
                self.host?.studioShowScript(problem, text: problemSource, reveal: reveal)
                let names = (value["files"] as? [[String: Any]] ?? []).compactMap { ($0["path"] as? String).map {
                    URL(fileURLWithPath: $0).lastPathComponent } }
                self.host?.studioLog("Optimizer Studio saved " + names.joined(separator: ", "), isError: false)
                for warning in value["warnings"] as? [String] ?? [] { self.host?.studioLog(warning, isError: true) }
                self.refreshAll()
                completion?(true)
            case let .failure(error):
                self.host?.studioLog("Could not save \(spec.name): \(error.localizedDescription)", isError: true)
                self.alert("Could not save the scripts", error.localizedDescription)
                self.refreshAll()
                completion?(false)
            }
        }
    }

    // MARK: Run

    /// Saves, then runs `<name>_run.py`; the window follows the job and shows the report afterwards.
    func run() {
        guard canRun else {
            if let check, check.hasErrors {
                showPane(check.errors[0].step(mode: problem.spec.mode) ?? "data")
                NSSound.beep()
            }
            return
        }
        save(reveal: false) { [weak self] saved in
            guard let self, saved, let host = self.host else { return }
            let url = self.generated["run"] ?? self.problem.runURL
            self.activity = .running
            self.externalRun = false
            self.runStatus = nil
            self.lastJobStatus = nil
            self.showPane("run")
            self.runPane.setStatus("Starting…", detail: url.lastPathComponent, color: Theme.accent, pulsing: true)
            let started = host.studioRunScript(url) { [weak self] result in self?.runReturned(result) }
            if !started {
                self.activity = .idle
                self.runPane.setStatus("Could not start", detail: "Python is busy", color: Theme.danger)
            }
            self.refreshAll()
        }
    }

    private func runReturned(_ result: Result<[String: Any], Error>) {
        activity = .idle
        switch result {
        case .success:
            fetchReport(select: true)
        case let .failure(error):
            if runStatus == nil { runStatus = "failed" }
            runPane.setStatus("Failed", detail: error.localizedDescription, color: Theme.danger)
            refreshAll()
        }
    }

    /// Asks the running job to stop (the best point so far is kept).
    func stop() {
        guard canStop else { return }
        host?.studioStop(completion: nil)
        runPane.setStatus("Stopping…", detail: "", color: Theme.amber, pulsing: true)
    }

    // MARK: Report, profiles, figures

    /// Fills the validation from `optim_report` of `<name>_result`.
    func fetchReport(select: Bool, quiet: Bool = false) {
        guard let host, activity == .idle else { return }
        activity = .reporting
        let name = problem.resultName
        host.studioRequest("optim_report", ["result": name]) { [weak self] result in
            guard let self else { return }
            self.activity = .idle
            switch result {
            case let .success(value):
                self.report = value
                self.validationPane.show(value)
                self.runPane.showHistory(value["history"] as? [[String: Any]] ?? [])
                if let status = value["status"] as? String { self.runStatus = status }
                if select { self.showPane("validation") }
            case let .failure(error):
                if !quiet { self.host?.studioLog("No validation for \(name): \(error.localizedDescription)", isError: true) }
                if self.report == nil {
                    self.validationPane.show(nil, message: "No result to validate yet (\(error.localizedDescription)).")
                }
            }
            self.refreshAll()
        }
    }

    /// Runs `optim_profile` for a free parameter (a job; progress arrives as job events).
    func profile(_ parameter: String) {
        guard let host, host.studioSession.canRun, activity == .idle else { return }
        activity = .profiling(parameter)
        validationPane.profileStarted(parameter)
        host.studioRequest("optim_profile", ["result": problem.resultName, "parameter": parameter, "points": 21]) {
            [weak self] result in
            guard let self else { return }
            self.activity = .idle
            if case let .success(value) = result { self.lastProfile = value }
            if case let .failure(error) = result {
                self.host?.studioLog("Profile of \(parameter) failed: \(error.localizedDescription)", isError: true)
            }
            self.validationPane.showProfile(result, parameter: parameter)
            self.refreshAll()
        }
    }

    /// Creates figures with `optim_report` and shows them in plot windows.
    func openFigures(_ names: [String]) {
        guard let host, host.studioSession.canRun, activity == .idle else { return }
        activity = .reporting
        host.studioRequest("optim_report", ["result": problem.resultName, "figures": names]) { [weak self] result in
            guard let self else { return }
            self.activity = .idle
            switch result {
            case let .success(value):
                self.lastFigures = (value["figures"] as? [Any] ?? []).compactMap { ($0 as? NSNumber)?.intValue }
                self.report = value
                self.validationPane.show(value)
                self.refreshFigures()
            case let .failure(error):
                self.host?.studioLog("Could not create the figures: \(error.localizedDescription)", isError: true)
            }
            self.refreshAll()
        }
    }

    /// The figures exist in the session's plot store; an empty script run makes the IDE take a snapshot and
    /// open their plot windows (StudioHost has no snapshot refresh of its own).
    private func refreshFigures() {
        guard let host else { return }
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("PyKalkyl", isDirectory: true)
        let url = directory.appendingPathComponent("optimizer_figures.py")
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try "# Optimizer Studio: shows the figures it created.\n".write(to: url, atomically: true, encoding: .utf8)
        } catch {
            return
        }
        host.studioRunScript(url) { _ in }
    }

    // MARK: Job events

    func studioJobEvent(_ name: String, _ frame: [String: Any]) {
        if case .profiling = activity {
            if name == "job_progress" {
                validationPane.profileProgress(step: (frame["step"] as? NSNumber)?.intValue ?? 0,
                                               total: (frame["total"] as? NSNumber)?.intValue,
                                               metrics: frame["metrics"] as? [String: Any] ?? [:])
            }
            updateControls()
            return
        }
        if name == "job_started" {
            ignoringJob = (frame["kind"] as? String ?? "optimizer") != "optimizer" && activity != .running
        }
        if ignoringJob {
            if name == "job_finished" { ignoringJob = false }
            updateControls()
            return
        }
        switch name {
        case "job_started":
            externalRun = activity != .running
            runStatus = nil
            lastJobStatus = nil
            var starts: [String: Double] = [:]
            for parameter in problem.spec.parameters { starts[parameter.name] = parameter.initial }
            runPane.reset(parameters: starts, title: frame["title"] as? String ?? "Optimizing \(studioTag)")
            if externalRun { showPane("run") }
        case "job_progress":
            runPane.progress(step: (frame["step"] as? NSNumber)?.intValue ?? 0,
                             elapsed: StudioFormatting.double(frame["elapsed"]) ?? 0,
                             metrics: frame["metrics"] as? [String: Any] ?? [:])
            if runPane.lastStep % 25 == 0 { steps.setSubtitle("\(runPane.lastStep) evaluations", for: "run") }
            return
        case "job_finished":
            let status = frame["status"] as? String ?? "failed"
            lastJobStatus = status
            let summary = frame["summary"] as? [String: Any] ?? [:]
            runPane.finish(status: status, summary: summary, elapsed: StudioFormatting.double(frame["elapsed"]))
            runStatus = summary["status"] as? String ?? (status == "finished" ? "converged" : status)
            if externalRun { reportPending = true }
        default:
            return
        }
        refreshAll()
    }

    // MARK: Actions

    @objc private func checkClicked() { checkNow() }
    @objc private func saveClicked() { save() }
    @objc private func runClicked() { run() }
    @objc private func stopClicked() { stop() }

    @objc private func validateClicked() {
        fetchReport(select: true)
        showPane("validation")
    }

    @objc private func showScript() {
        guard let path = problem.path else { return }
        host?.studioShowScript(path, text: nil, reveal: true)
    }

    @objc private func statusClicked() {
        if let first = check?.diagnostics.first, let step = first.step(mode: problem.spec.mode) { showPane(step) }
    }

    @objc private func modeChanged() {
        let mode = modeControl.selectedSegment == 1 ? "minimize" : "fit"
        guard mode != problem.spec.mode else { return }
        let library = self.library
        problem.edit(mode == "fit" ? "Fit to Data" : "Minimize Objective") { spec in
            spec.mode = mode
            if let solver = library.solver(spec.solver), solver.incompatibility(with: spec) == nil { return }
            if library.solver(spec.solver) == nil && library.solvers.isEmpty { return }
            let preferred = mode == "fit" ? ["least_squares"] : (spec.hasNonlinear || spec.hasLinear
                ? ["slsqp", "trust_constr"] : ["nelder_mead", "lbfgsb", "slsqp"])
            let choice = preferred.first { id in library.solver(id).map { $0.incompatibility(with: spec) == nil } ?? false }
                ?? library.solvers.first { $0.incompatibility(with: spec) == nil }?.id
            if let choice {
                spec.solver = choice
                spec.options = [:]
            }
        }
    }

    func controlTextDidEndEditing(_ notification: Notification) {
        guard notification.object as? NSTextField === nameField else { return }
        let name = nameField.stringValue.trimmingCharacters(in: .whitespaces)
        guard name != problem.spec.name else { return }
        guard isIdentifier(name) else {
            nameField.textColor = Theme.danger
            nameField.toolTip = "Use letters, digits and _ (not starting with a digit)"
            NSSound.beep()
            return
        }
        nameField.textColor = .controlTextColor
        let clash = problem.spec.parameterNames.contains(name) || problem.spec.inputs.contains(name)
        guard !clash else {
            nameField.textColor = Theme.danger
            nameField.toolTip = "\(name) is already a parameter or data variable"
            return
        }
        problem.edit("Rename Problem") { $0.name = name }
    }

    @objc private func fieldEditingEnded(_ notification: Notification) {
        guard let view = notification.object as? NSView, view.window === window else { return }
        textUndo.removeAllActions()
        problem.breakCoalescing()
    }

    // MARK: Window

    func windowWillReturnUndoManager(_ window: NSWindow) -> UndoManager? {
        window.firstResponder is NSTextView ? textUndo : problem.undoManager
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        guard problem.isDirty, !testing else { return true }
        let alert = NSAlert()
        alert.messageText = "Save the changes to \(problem.spec.name)?"
        alert.informativeText = "Saving writes the definition, run and validation scripts."
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Don't Save")
        alert.beginSheetModal(for: sender) { [weak self] response in
            guard let self else { return }
            switch response {
            case .alertFirstButtonReturn:
                self.save(reveal: false) { saved in if saved { sender.close() } }
            case .alertThirdButtonReturn:
                self.problem.markSaved()
                sender.close()
            default:
                break
            }
        }
        return false
    }

    func windowWillClose(_ notification: Notification) {
        checkWork?.cancel()
        observation?.invalidate()
        host?.studioClosed(self)
    }

    private func alert(_ title: String, _ text: String) {
        guard !testing, let window else { return }
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = text
        alert.beginSheetModal(for: window)
    }

    // MARK: - Test hooks (StudioSmokeTest)

    /// Writes new files to `directory` and suppresses sheets.
    func testUse(directory: URL) {
        testing = true
        if problem.path == nil { problem.directory = directory }
        refreshStatus()
    }

    /// Changes the spec through the problem (undoable, like a pane edit).
    func testEdit(_ action: String = "Test Edit", _ change: (inout OptimizerSpec) -> Void) {
        problem.edit(action, change)
    }

    /// Whether the last check describes the current spec.
    var checkIsCurrent: Bool { check?.checked == problem.spec && !checking }

    /// Confirms "Add as Parameters" for the unknown names of the model.
    func testAddUnknownParameters() -> [String] {
        let names = modelPane.unknownParameterCandidates
        modelPane.addUnknownParameters()
        return names
    }

    func testSave(completion: @escaping (Bool) -> Void) { save(reveal: false, completion: completion) }

    /// The run pane's evaluation count and status text.
    var runProgress: (step: Int, status: String) { (runPane.lastStep, runPane.statusText) }

    /// Renders the window content with the pane of `step` in light or dark appearance to a PNG file.
    @discardableResult func testRender(step: String, dark: Bool, to url: URL) -> Bool {
        guard let window, let view = window.contentView else { return false }
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        showPane(step)
        view.layoutSubtreeIfNeeded()
        view.display()
        guard let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return false }
        view.cacheDisplay(in: view.bounds, to: bitmap)
        window.appearance = nil
        guard let data = bitmap.representation(using: .png, properties: [:]) else { return false }
        return (try? data.write(to: url)) != nil
    }
}
