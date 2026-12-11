import AppKit

/// Window that handles Network Lab's key equivalents before the main menu sees them.
private final class NetworkWindow: NSWindow {
    weak var controller: NetworkDesignerWindowController?

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        guard let controller, flags.contains(.command), !flags.contains(.control), !flags.contains(.option),
              let key = event.charactersIgnoringModifiers?.lowercased() else { return super.performKeyEquivalent(with: event) }
        let shift = flags.contains(.shift)
        let editingText = firstResponder is NSText
        let onCanvas = firstResponder === controller.architecture.canvas
        switch key {
        case "s" where !shift: controller.save(); return true
        case "r" where !shift: controller.train(); return true
        case ".": controller.stopTraining(); return true
        case "d" where !shift && !editingText: controller.architecture.canvas.duplicateSelection(); return true
        case "z" where !editingText:
            if shift { controller.undo.redo() } else { controller.undo.undo() }
            return true
        case "c" where onCanvas: controller.architecture.canvas.copy(nil); return true
        case "x" where onCanvas: controller.architecture.canvas.cut(nil); return true
        case "v" where onCanvas: controller.architecture.canvas.paste(nil); return true
        case "a" where onCanvas: controller.architecture.canvas.selectAll(nil); return true
        case "=", "+": controller.architecture.zoomIn(); return true
        case "-": controller.architecture.zoomOut(); return true
        case "0": controller.architecture.zoomToFit(); return true
        default: return super.performKeyEquivalent(with: event)
        }
    }
}

/// Network Lab: chooses data, draws a neural network from a layer library, trains it with live progress and
/// shows a detailed validation (STUDIO.md, M37). Save writes `<name>_net.py`, `_train.py`, `_validate.py` (and
/// `_data.npz`) through `nn_generate`; Train runs the saved training script.
final class NetworkDesignerWindowController: NSWindowController, NSWindowDelegate, StudioJobListener, NetworkPaneHost,
    NetworkCanvasDelegate {

    private weak var host: StudioHost?
    /// The definition script (`<name>_net.py`), nil until the first save.
    private(set) var path: URL?
    let network: NetworkDocument
    let undo = UndoManager()
    private(set) var check: NetworkCheck?
    /// The last training report (`nn_report`).
    private(set) var report: [String: Any]?
    /// Files written by the last Save.
    private(set) var savedFiles: [URL] = []
    /// A Train started here is running (from Run until the report request).
    private(set) var trainingRun = false
    /// Job id of the training job this window follows.
    private var activeJob: Int?
    /// Names of the job events received (smoke test).
    private(set) var jobEvents: [String] = []
    /// Directory for new files instead of the session's working directory (smoke test).
    var directoryOverride: URL?
    private var savedSnapshot = Data()
    private var observation: StudioObservation?
    private var checkWork: DispatchWorkItem?
    private var checkGeneration = 0
    private var pendingCheck = true
    private var pendingLoad: String?
    private var libraryRequested = false

    let steps = StepSidebarView(steps: [
        .init(id: "data", title: "Data", symbol: "tablecells", subtitle: "Inputs and targets"),
        .init(id: "architecture", title: "Architecture", symbol: "point.3.connected.trianglepath.dotted", subtitle: "Layers"),
        .init(id: "training", title: "Training", symbol: "slider.horizontal.3", subtitle: "Optimizer"),
        .init(id: "progress", title: "Progress", symbol: "chart.xyaxis.line", subtitle: "Not trained"),
        .init(id: "validation", title: "Validation", symbol: "checkmark.seal", subtitle: "No results"),
    ], title: "Network Lab")
    let architecture = NetworkArchitecturePane()
    private(set) var dataPane: NetworkDataPane!
    private(set) var trainingPane: NetworkTrainingPane!
    private(set) var progressPane: NetworkProgressPane!
    private(set) var validationPane: NetworkValidationPane!
    private var panes: [String: NSView] = [:]
    private let container = NSView()
    private var checkButton: NSButton!
    private var saveButton: NSButton!
    private var trainButton: NSButton!
    private var stopButton: NSButton!
    private var validateButton: NSButton!
    private var arrangeButton: NSButton!
    private let nameField = NSTextField(string: "")
    private let taskPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let statusIcon = NSImageView()
    private let statusLabel = NSTextField(labelWithString: "")
    private let sessionLabel = NSTextField(labelWithString: "")

    init(host: StudioHost, path: URL?, spec: [String: Any]?) {
        self.host = host
        self.path = path
        var initial = spec ?? [:]
        if initial["name"] == nil {
            initial["name"] = path.map { Self.name(of: $0) }
                ?? Self.uniqueName(in: path?.deletingLastPathComponent() ?? host.studioDirectory)
        }
        network = NetworkDocument(spec: initial)
        if spec == nil, let path { pendingLoad = (try? String(contentsOf: path, encoding: .utf8)) ?? "" }
        let window = NetworkWindow(contentRect: NSRect(x: 0, y: 0, width: 1240, height: 800),
                                   styleMask: [.titled, .closable, .miniaturizable, .resizable],
                                   backing: .buffered, defer: false)
        window.minSize = NSSize(width: 900, height: 560)
        window.tabbingMode = .disallowed
        super.init(window: window)
        window.controller = self
        window.delegate = self
        undo.groupsByEvent = false
        dataPane = NetworkDataPane(host: self)
        trainingPane = NetworkTrainingPane(host: self)
        progressPane = NetworkProgressPane(host: self)
        validationPane = NetworkValidationPane(host: self)
        build()
        savedSnapshot = path == nil ? Data() : network.snapshot()
        updateTitle()
        window.center()
        observation = host.studioObserve { [weak self] change in self?.hostChanged(change) }
        refreshAll()
        showStep("architecture")
        if pendingLoad != nil { setStatus("Loading \(path?.lastPathComponent ?? "the network")…") }
        DispatchQueue.main.async { [weak self] in
            self?.architecture.canvas.updateSize()
            self?.sessionReady()
        }
    }

    required init?(coder: NSCoder) { nil }

    /// Spec name: routes `job_*` events whose `tag` equals it to this window.
    var studioTag: String { network.name }

    /// Whether this window edits the definition script at `path`.
    func edits(_ path: URL) -> Bool {
        guard let current = self.path else { return false }
        return current.standardizedFileURL.resolvingSymlinksInPath() == path.standardizedFileURL.resolvingSymlinksInPath()
    }

    /// "moons_net.py" → "moons".
    private static func name(of path: URL) -> String {
        let stem = path.deletingPathExtension().lastPathComponent
        return stem.hasSuffix("_net") ? String(stem.dropLast(4)) : stem
    }

    /// "net1", "net2", … – the first name without a definition script in `directory`.
    private static func uniqueName(in directory: URL) -> String {
        var index = 1
        while FileManager.default.fileExists(atPath: directory.appendingPathComponent("net\(index)_net.py").path) { index += 1 }
        return "net\(index)"
    }

    private var directory: URL {
        directoryOverride ?? path?.deletingLastPathComponent() ?? host?.studioDirectory
            ?? FolderAccess.shared.realHome
    }

    private var isSmoke: Bool { StudioSmokeTest.requested != nil }

    var workspaceVariables: [WorkspaceVariable] { host?.studioVariables ?? [] }

    // MARK: Layout

    private func build() {
        guard let window else { return }
        let surface = SurfaceView(fill: Theme.canvas)
        window.backgroundColor = Theme.canvas
        checkButton = StudioToolbarRow.button("Check", symbol: "checkmark.circle", target: self, action: #selector(checkClicked),
                                              tip: "Check the network and the data now")
        saveButton = StudioToolbarRow.button("Save", symbol: "square.and.arrow.down", target: self, action: #selector(saveClicked),
                                             tip: "Write the definition, training and validation scripts (⌘S)")
        trainButton = StudioToolbarRow.button("Train", symbol: "play.fill", target: self, action: #selector(trainClicked),
                                              prominent: true, tip: "Save and run the training script (⌘R)")
        stopButton = StudioToolbarRow.button("Stop", symbol: "stop.fill", target: self, action: #selector(stopClicked),
                                             tip: "Stop training (⌘.)")
        validateButton = StudioToolbarRow.button("Validate", symbol: "checkmark.seal", target: self,
                                                 action: #selector(validateClicked), tip: "Validate the trained network")
        arrangeButton = StudioToolbarRow.button("Arrange", symbol: "rectangle.3.group", target: self,
                                                action: #selector(arrangeClicked), tip: "Arrange the layers automatically")
        nameField.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        nameField.target = self
        nameField.action = #selector(nameChanged)
        nameField.widthAnchor.constraint(equalToConstant: 140).isActive = true
        nameField.toolTip = "Network name: a Python identifier, used as the file prefix"
        nameField.setAccessibilityLabel("Network name")
        nameField.cell?.sendsActionOnEndEditing = true
        taskPopup.addItems(withTitles: ["Regression", "Classification", "Sequence"])
        taskPopup.target = self
        taskPopup.action = #selector(taskChanged)
        taskPopup.toolTip = "Task of the network"
        taskPopup.setAccessibilityLabel("Task")
        let nameLabel = NetworkUI.label("Name", size: 11.5, wrapping: false)
        let taskLabel = NetworkUI.label("Task", size: 11.5, wrapping: false)
        let toolbar = StudioToolbarRow([checkButton, saveButton, trainButton, stopButton, validateButton, arrangeButton,
                                        StudioToolbarRow.spacer(), nameLabel, nameField, taskLabel, taskPopup])
        let line = SurfaceView(fill: Theme.cardBorder)

        statusIcon.symbolConfiguration = .init(pointSize: 11, weight: .semibold)
        statusLabel.font = .systemFont(ofSize: 11)
        statusLabel.lineBreakMode = .byTruncatingTail
        statusLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        sessionLabel.font = .systemFont(ofSize: 11)
        sessionLabel.textColor = Theme.muted
        let statusBar = StudioToolbarRow([statusIcon, statusLabel, StudioToolbarRow.spacer(), sessionLabel])
        statusBar.stack.edgeInsets = NSEdgeInsets(top: 3, left: 12, bottom: 3, right: 12)
        let statusLine = SurfaceView(fill: Theme.cardBorder)

        let archCard = SurfaceView(fill: Theme.card, border: Theme.cardBorder, radius: 10)
        let archInset = NSView()
        pin(architecture, in: archCard)
        pin(archCard, in: archInset, inset: 12)
        panes = ["data": dataPane, "architecture": archInset, "training": trainingPane, "progress": progressPane,
                 "validation": validationPane]

        steps.onSelect = { [weak self] _, step in self?.showStep(step.id) }
        [toolbar, line, steps, container, statusLine, statusBar].forEach {
            surface.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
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
            steps.bottomAnchor.constraint(equalTo: statusLine.topAnchor),
            steps.widthAnchor.constraint(equalToConstant: 200),
            container.topAnchor.constraint(equalTo: line.bottomAnchor),
            container.leadingAnchor.constraint(equalTo: steps.trailingAnchor),
            container.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
            container.bottomAnchor.constraint(equalTo: statusLine.topAnchor),
            statusLine.leadingAnchor.constraint(equalTo: surface.leadingAnchor),
            statusLine.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
            statusLine.heightAnchor.constraint(equalToConstant: 1),
            statusLine.bottomAnchor.constraint(equalTo: statusBar.topAnchor),
            statusBar.leadingAnchor.constraint(equalTo: surface.leadingAnchor),
            statusBar.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
            statusBar.bottomAnchor.constraint(equalTo: surface.bottomAnchor),
            statusBar.heightAnchor.constraint(equalToConstant: 28),
        ])
        window.contentView = surface

        architecture.canvas.delegate = self
        architecture.library.onInsert = { [weak self] type in self?.insertBelowSelection(type) }
        architecture.inspector.onRename = { [weak self] id, name in self?.renameNode(id, to: name) }
        architecture.inspector.onProp = { [weak self] id, name, value in self?.setProp(id, name, value) }
        architecture.inspector.onDeleteEdge = { [weak self] edge in
            self?.architecture.canvas.select([], edge: edge)
            self?.architecture.canvas.deleteSelection()
        }
        validationPane.onFigure = { [weak self] name in self?.requestReport(figures: [name], select: false) }
        window.initialFirstResponder = architecture.canvas
    }

    /// Shows the pane of a step.
    func showStep(_ id: String) {
        guard let pane = panes[id] else { return }
        steps.select(id: id)
        container.subviews.forEach { $0.removeFromSuperview() }
        pin(pane, in: container)
        if id == "architecture" { window?.makeFirstResponder(architecture.canvas) }
        if id == "data" { dataPane.update(variables: workspaceVariables) }
    }

    private func updateTitle() {
        window?.title = "Network Lab — \(network.name)"
        window?.representedURL = path
        if nameField.currentEditor() == nil { nameField.stringValue = network.name }
        let index = NetworkDocument.tasks.firstIndex(of: network.task) ?? 0
        taskPopup.selectItem(at: index)
    }

    private func setStatus(_ text: String, error: Bool = false) {
        statusLabel.stringValue = text
        statusLabel.textColor = error ? Theme.danger : .labelColor
        statusIcon.image = NSImage(systemSymbolName: error ? "exclamationmark.triangle.fill" : "info.circle",
                                   accessibilityDescription: nil)
        statusIcon.contentTintColor = error ? Theme.danger : Theme.accent
    }

    /// Re-reads every pane from the document (load, undo, task change).
    private func refreshAll() {
        updateTitle()
        architecture.library.catalog = network.catalog
        architecture.canvas.pruneSelection()
        architecture.canvas.updateSize()
        architecture.canvas.needsDisplay = true
        dataPane.refresh()
        trainingPane.refresh()
        progressPane.refreshLabels()
        refreshInspector(rebuild: true)
        updateDirty()
        updateControls()
    }

    private func refreshInspector(rebuild: Bool) {
        let canvas = architecture.canvas
        let node = canvas.selection.count == 1 ? canvas.selection.first.flatMap { network.node($0) } : nil
        architecture.inspector.show(node: node, edge: canvas.selectedEdge, document: network, check: check, rebuild: rebuild)
    }

    private func updateDirty() {
        window?.isDocumentEdited = network.snapshot() != savedSnapshot
    }

    func updateControls() {
        let state = host?.studioSession ?? StudioSessionState()
        let idle = state.ready && !state.busy && !state.debugging
        let ourJob = state.jobRunning && state.jobTag == studioTag
        checkButton.isEnabled = idle
        saveButton.isEnabled = idle && !trainingRun
        trainButton.isEnabled = canTrain
        stopButton.isEnabled = ourJob || (trainingRun && state.jobRunning)
        validateButton.isEnabled = idle && workspaceVariables.contains { $0.name == "\(network.name)_net" }
        nameField.isEnabled = !trainingRun
        taskPopup.isEnabled = !trainingRun
        architecture.canvas.isEditable = true
        sessionLabel.stringValue = !state.ready ? "Python starting…" : ourJob ? "Training \(network.name)…"
            : state.jobRunning ? "Running \(state.jobTitle ?? "a job")…" : state.busy ? "Python busy" : "Python ready"
        updateSteps()
    }

    /// Train is possible: the session is free and the last check found no problems.
    var canTrain: Bool {
        guard let host, host.studioSession.canRun, !trainingRun, let check else { return false }
        return !check.hasErrors
    }

    private func updateSteps() {
        let inputs = network.data["inputs"] as? [String] ?? []
        let targets = network.data["targets"] as? [String] ?? []
        if let check {
            steps.setStatus(!check.diagnostics(for: "data").isEmpty ? .error : inputs.isEmpty || targets.isEmpty ? .warning : .ok,
                            for: "data")
            let graphErrors = !check.diagnostics(for: "architecture").isEmpty || check.nodes.values.contains { $0.error != nil }
            steps.setStatus(graphErrors ? .error : .ok, for: "architecture")
            steps.setStatus(check.diagnostics(for: "training").isEmpty ? .ok : .error, for: "training")
            steps.setSubtitle("\(network.nodes.count) layers · \(NetworkNodeInfo.paramsText(check.totalParams)) params",
                              for: "architecture")
        } else {
            steps.setStatus(inputs.isEmpty || targets.isEmpty ? .warning : .none, for: "data")
        }
        steps.setSubtitle(inputs.isEmpty ? "Inputs and targets" : "\(inputs.joined(separator: ", ")) → \(targets.joined(separator: ", "))",
                          for: "data")
        let training = network.training
        steps.setSubtitle("\(training["optimizer"] ?? "adam") · \(training["epochs"] ?? 200) epochs", for: "training")
        switch progressPane.status {
        case .idle: steps.setStatus(.none, for: "progress")
        case .running: steps.setStatus(.running, for: "progress")
        case .finished, .earlyStopped: steps.setStatus(.ok, for: "progress")
        case .stopped: steps.setStatus(.warning, for: "progress")
        case .failed: steps.setStatus(.error, for: "progress")
        }
        steps.setSubtitle(progressPane.status.rawValue, for: "progress")
        steps.setStatus(report == nil ? .none : .ok, for: "validation")
        if let report, let metrics = (report["metrics"] as? [String: Any]).flatMap({ ($0["test"] ?? $0["validation"]) as? [String: Any] }) {
            let text = network.task == "classification" ? "accuracy " + StudioFormatting.percent(metrics["accuracy"])
                : "R² " + StudioFormatting.number(metrics["r2"], digits: 3)
            steps.setSubtitle(text, for: "validation")
        } else {
            steps.setSubtitle("No results", for: "validation")
        }
    }

    // MARK: Host and session

    private func hostChanged(_ change: StudioChange) {
        switch change {
        case let .variables(variables):
            dataPane.update(variables: variables)
            dataPane.updateSummary()
            updateControls()
            scheduleCheck()
        case .session:
            updateControls()
            sessionReady()
        case .directory:
            break
        }
    }

    /// Runs requests that wait for a free session: parse of the opened script, the library, a pending check.
    private func sessionReady() {
        guard let host else { return }
        let state = host.studioSession
        guard state.ready, !state.busy else { return }
        if let source = pendingLoad {
            pendingLoad = nil
            load(source: source)
            return
        }
        if !libraryRequested {
            libraryRequested = true
            host.studioRequest("nn_library", [:]) { [weak self] result in
                guard let self else { return }
                switch result {
                case let .success(value):
                    guard let catalog = NetworkLayerCatalog(result: value) else { return }
                    let wasClean = self.network.snapshot() == self.savedSnapshot
                    self.network.catalog = catalog
                    self.network.normalizeProps()
                    if wasClean { self.savedSnapshot = self.network.snapshot() }
                    self.refreshAll()
                case let .failure(error):
                    self.libraryRequested = false
                    self.setStatus("Layer library: \(error.localizedDescription)", error: true)
                }
            }
        }
        if pendingCheck { runCheck() }
    }

    private func load(source: String) {
        host?.studioRequest("nn_parse", ["source": source]) { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(value):
                guard let spec = value["spec"] as? [String: Any] else {
                    self.setStatus("The script holds no network specification.", error: true)
                    return
                }
                self.network.replace(with: spec)
                self.savedSnapshot = self.network.snapshot()
                self.undo.removeAllActions()
                self.refreshAll()
                let warnings = value["warnings"] as? [String] ?? []
                self.setStatus(warnings.isEmpty ? "Opened \(self.path?.lastPathComponent ?? self.network.name)."
                               : warnings.joined(separator: " "), error: !warnings.isEmpty)
            case let .failure(error):
                self.setStatus("Could not read the network: \(error.localizedDescription)", error: true)
            }
            self.pendingCheck = true
            self.sessionReady()
        }
    }

    // MARK: Editing (NetworkPaneHost, NetworkCanvasDelegate)

    func edit(_ actionName: String, _ body: (NetworkDocument) -> Void) {
        let before = network.snapshot()
        body(network)
        register(before, actionName)
    }

    private func register(_ before: Data, _ actionName: String) {
        guard before != network.snapshot() else { return }
        // One group per edit, also when several edits happen in one event (scripted edits, the smoke test).
        undo.beginUndoGrouping()
        undo.registerUndo(withTarget: self) { $0.restore(before, actionName) }
        undo.setActionName(actionName)
        undo.endUndoGrouping()
        documentChanged()
    }

    private func restore(_ snapshot: Data, _ actionName: String) {
        let current = network.snapshot()
        undo.registerUndo(withTarget: self) { $0.restore(current, actionName) }
        undo.setActionName(actionName)
        network.restore(snapshot)
        refreshAll()
        scheduleCheck()
    }

    /// After an edit: redraw, refresh the inspector without rebuilding the form, check again.
    private func documentChanged() {
        updateTitle()
        architecture.canvas.needsDisplay = true
        architecture.canvas.updateSize()
        refreshInspector(rebuild: false)
        updateDirty()
        updateControls()
        scheduleCheck()
    }

    func canvasSnapshot() -> Data { network.snapshot() }

    func canvasDidChange(_ actionName: String, before: Data) { register(before, actionName) }

    func canvasSelectionChanged() { refreshInspector(rebuild: true) }

    @discardableResult
    func canvasInsert(type: String, at point: CGPoint) -> String? {
        let spec = network.catalog.spec(type)
        let split = architecture.canvas.edge(at: point)
        var id: String?
        edit("Add \(spec?.label ?? type)") { network in
            let new = network.addNode(type: type, center: point)
            id = new
            // Dropped on a connection: insert the layer into it.
            if let split, spec?.hasInput ?? true, spec?.hasOutput ?? true {
                let port = split.port
                network.removeEdge(split)
                network.edges.append(NetworkEdge(from: split.from, to: new, port: 0))
                network.edges.append(NetworkEdge(from: new, to: split.to, port: port))
                network.renumberPorts(split.to)
            }
        }
        if let id { architecture.canvas.select([id]) }
        return id
    }

    /// Double-click in the library: inserts below the selected layer and connects it in between.
    func insertBelowSelection(_ type: String) {
        let canvas = architecture.canvas
        let spec = network.catalog.spec(type)
        guard canvas.selection.count == 1, let anchorID = canvas.selection.first, let anchor = network.node(anchorID),
              network.catalog.ports(anchor.type).outputs != 0, spec?.hasInput ?? true else {
            let visible = architecture.scroll.contentView.bounds
            let offset = CGFloat(network.nodes.count % 6) * 20
            canvasInsert(type: type, at: CGPoint(x: visible.midX + offset, y: visible.midY + offset))
            window?.makeFirstResponder(canvas)
            return
        }
        let gap = NetworkNode.size.height + 46
        var id: String?
        edit("Insert \(spec?.label ?? type)") { network in
            let downstream = network.lineage(of: anchorID).subtracting([anchorID]).filter { network.reaches(anchorID, $0) }
            for index in network.nodes.indices where downstream.contains(network.nodes[index].id) {
                network.nodes[index].y += gap
            }
            let center = CGPoint(x: anchor.frame.midX, y: anchor.frame.maxY + 46 + NetworkNode.size.height / 2)
            let new = network.addNode(type: type, center: center)
            id = new
            let outgoing = network.outgoing(anchorID)
            if spec?.hasOutput ?? true {
                for edge in outgoing {
                    network.edges.removeAll { $0 == edge }
                    network.edges.append(NetworkEdge(from: new, to: edge.to, port: edge.port))
                }
            }
            network.connect(from: anchorID, to: new)
        }
        if let id { canvas.select([id]) }
        window?.makeFirstResponder(canvas)
    }

    func canvasOpen(_ id: String) {
        showStep("architecture")
        architecture.canvas.select([id])
        architecture.inspector.focusName()
    }

    func canvasMessage(_ text: String, isError: Bool) { setStatus(text, error: isError) }

    private func renameNode(_ id: String, to name: String) -> String? {
        guard let node = network.node(id) else { return nil }
        if name == node.name { return nil }
        guard NetworkDocument.isIdentifierName(name) else {
            let problem = "\(name.isEmpty ? "An empty name" : "“\(name)”") is not a valid Python name"
            setStatus(problem, error: true)
            return problem
        }
        guard !network.isNameTaken(name, except: id) else {
            let problem = "Another layer is already named \(name)"
            setStatus(problem, error: true)
            return problem
        }
        edit("Rename Layer") { network in
            if let index = network.index(of: id) { network.nodes[index].name = name }
        }
        return nil
    }

    private func setProp(_ id: String, _ name: String, _ value: Any) {
        let label = network.node(id).flatMap { network.catalog.spec($0.type)?.prop(name)?["label"] as? String } ?? name
        edit("Change \(label)") { network in
            if let index = network.index(of: id) { network.nodes[index].props[name] = value }
        }
    }

    // MARK: Toolbar actions

    @objc private func checkClicked() { runCheck() }
    @objc private func saveClicked() { save() }
    @objc private func trainClicked() { train() }
    @objc private func stopClicked() { stopTraining() }
    @objc private func validateClicked() { requestReport(figures: [], select: true) }

    @objc private func arrangeClicked() { arrange() }

    func arrange() {
        edit("Arrange") { $0.arrange() }
        architecture.canvas.updateSize()
        architecture.zoomToFit()
    }

    @objc private func nameChanged() {
        let name = nameField.stringValue.trimmingCharacters(in: .whitespaces)
        guard name != network.name else { return }
        guard NetworkDocument.isIdentifierName(name) else {
            setStatus("The network name must be a Python identifier (letters, digits, _).", error: true)
            nameField.stringValue = network.name
            return
        }
        edit("Rename Network") { $0.name = name }
        setStatus("Renamed to \(name); Save writes \(name)_net.py.")
    }

    @objc private func taskChanged() {
        let task = NetworkDocument.tasks[max(0, taskPopup.indexOfSelectedItem)]
        setTask(task, confirm: !isSmoke)
    }

    /// Changes the task. A default network is replaced by the default of the new task; switching to sequence
    /// suggests the recurrent default (asks first when the network was edited).
    func setTask(_ task: String, confirm: Bool) {
        let old = network.task
        guard task != old else { return }
        let replaceSilently = network.isDefaultGraph(for: old)
        let hasSequenceInput = network.nodes.contains { $0.type == "SequenceInput" }
        let apply: (Bool) -> Void = { [weak self] replace in
            guard let self else { return }
            self.edit("Change Task") { network in
                network.task = task
                if replace { network.installDefaultGraph() } else { network.matchHead(to: task) }
                if task == "sequence", network.data["layout"] as? String == "table" { network.setValue("windows", at: "data.layout") }
                if task != "classification", network.value("data.split.method") as? String == "stratified" {
                    network.setValue(NSNull(), at: "data.split.method")
                }
            }
            self.refreshAll()
            if replace { self.architecture.zoomToFit() }
        }
        if replaceSilently || task != "sequence" || hasSequenceInput || !confirm {
            apply(replaceSilently)
            return
        }
        guard let window else { return apply(false) }
        let alert = NSAlert()
        alert.messageText = "Use a recurrent network for the sequence task?"
        alert.informativeText = "Sequence tasks usually start from Sequence input → LSTM → Regression output. Replace the "
            + "current network (you can undo this), or keep it and only change the task?"
        alert.addButton(withTitle: "Replace Network")
        alert.addButton(withTitle: "Keep Network")
        alert.beginSheetModal(for: window) { response in apply(response == .alertFirstButtonReturn) }
    }

    // MARK: Check

    func scheduleCheck() {
        checkWork?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.runCheck() }
        checkWork = work
        pendingCheck = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.4, execute: work)
    }

    func runCheck() {
        checkWork?.cancel()
        guard let host, host.studioSession.ready, !host.studioSession.busy else {
            pendingCheck = true
            return
        }
        pendingCheck = false
        checkGeneration += 1
        let generation = checkGeneration
        host.studioRequest("nn_check", ["spec": network.specDictionary, "directory": directory.path]) { [weak self] result in
            guard let self, generation == self.checkGeneration else { return }
            switch result {
            case let .success(value):
                self.apply(NetworkCheck(value))
            case let .failure(error):
                let state = self.host?.studioSession
                if state?.busy == true || state?.jobRunning == true {
                    self.pendingCheck = true
                } else {
                    self.setStatus("Check failed: \(error.localizedDescription)", error: true)
                }
            }
        }
    }

    private func apply(_ check: NetworkCheck) {
        self.check = check
        let canvas = architecture.canvas
        canvas.info = check.nodes
        var flagged: [String: String] = [:]
        for item in check.diagnostics {
            guard let node = item.node, check.nodes[node]?.error == nil, flagged[node] == nil else { continue }
            flagged[node] = item.message
        }
        canvas.flagged = flagged
        refreshInspector(rebuild: false)
        dataPane.updateSummary()
        trainingPane.updateCost()
        updateControls()
        if check.diagnostics.isEmpty {
            setStatus("Network checked: \(network.nodes.count) layers, \(check.totalParams) parameters.")
        } else {
            let first = check.diagnostics[0]
            let name = first.node.flatMap { network.node($0)?.name }
            setStatus((name.map { "\($0): " } ?? "") + first.message
                      + (check.diagnostics.count > 1 ? " (+\(check.diagnostics.count - 1) more)" : ""), error: true)
        }
    }

    // MARK: Save, train, stop, report

    /// Writes all files through `nn_generate` and shows the definition script in an editor tab.
    func save(completion: ((Bool) -> Void)? = nil) {
        guard let host, host.studioSession.ready, !host.studioSession.busy else {
            setStatus("Python is busy; save again when it is ready.", error: true)
            completion?(false)
            return
        }
        let folder = directory
        setStatus("Saving…")
        host.studioRequest("nn_generate", ["spec": network.specDictionary, "directory": folder.path]) { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(value):
                let files = value["files"] as? [[String: Any]] ?? []
                self.savedFiles = files.compactMap { ($0["path"] as? String).map { URL(fileURLWithPath: $0) } }
                if let data = value["data"] as? String { self.savedFiles.append(URL(fileURLWithPath: data)) }
                let definition = files.first { ($0["role"] as? String) == "net" }
                    ?? files.first { ($0["path"] as? String)?.hasSuffix("_net.py") == true }
                if let text = definition?["path"] as? String {
                    let url = URL(fileURLWithPath: text).standardizedFileURL
                    self.path = url
                    self.host?.studioShowScript(url, text: definition?["source"] as? String, reveal: false)
                }
                self.savedSnapshot = self.network.snapshot()
                self.updateDirty()
                self.updateTitle()
                let warnings = value["warnings"] as? [String] ?? []
                let names = self.savedFiles.map(\.lastPathComponent).joined(separator: ", ")
                self.host?.studioLog("Saved \(names)", isError: false)
                self.setStatus(warnings.isEmpty ? "Saved \(names)." : warnings.joined(separator: " "), error: !warnings.isEmpty)
                completion?(true)
            case let .failure(error):
                self.setStatus("Save failed: \(error.localizedDescription)", error: true)
                completion?(false)
            }
        }
    }

    /// Saves, then runs `<name>_train.py`; afterwards requests the report and shows the validation.
    func train() {
        guard canTrain else {
            if let check, check.hasErrors {
                setStatus("Fix the problems the check reported before training.", error: true)
            } else if check == nil {
                runCheck()
                setStatus("Checking the network first; press Train again when the check is done.", error: true)
            } else {
                setStatus("Python is busy; train again when it is ready.", error: true)
            }
            NSSound.beep()
            return
        }
        trainingRun = true
        updateControls()
        save { [weak self] ok in
            guard let self else { return }
            guard ok, let url = self.savedFiles.first(where: { $0.lastPathComponent == "\(self.network.name)_train.py" })
                ?? self.path?.deletingLastPathComponent().appendingPathComponent("\(self.network.name)_train.py") else {
                self.trainingRun = false
                self.updateControls()
                return
            }
            self.report = nil
            self.validationPane.show(nil)
            self.progressPane.reset(total: self.network.training["epochs"] as? Int ?? 0)
            self.showStep("progress")
            let started = self.host?.studioRunScript(url) { [weak self] result in self?.trainingReturned(result) } ?? false
            if !started {
                self.trainingRun = false
                self.setStatus("Could not start \(url.lastPathComponent).", error: true)
            } else {
                self.setStatus("Training \(self.network.name)…")
            }
            self.updateControls()
        }
    }

    private func trainingReturned(_ result: Result<[String: Any], Error>) {
        trainingRun = false
        activeJob = nil
        if case let .failure(error) = result {
            if progressPane.status == .running || progressPane.status == .idle { progressPane.failed(error.localizedDescription) }
            setStatus("Training failed: \(error.localizedDescription)", error: true)
            updateControls()
            return
        }
        updateControls()
        requestReport(figures: [], select: true)
    }

    func stopTraining() {
        guard let host, host.studioSession.jobRunning else { NSSound.beep(); return }
        setStatus("Stopping…")
        host.studioStop(completion: nil)
    }

    /// `nn_report` for `<name>_net`; with `figures` it also creates PyKalkyl figures.
    func requestReport(figures: [String], select: Bool) {
        guard let host else { return }
        let net = "\(network.name)_net"
        host.studioRequest("nn_report", ["net": net, "figures": figures]) { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(value):
                self.report = value
                self.validationPane.show(value)
                if let history = value["history"] as? [String: Any] { self.progressPane.load(history: history) }
                if select { self.showStep("validation") }
                if !figures.isEmpty { self.setStatus("Created figure \(figures.joined(separator: ", ")).") }
                self.updateControls()
            case let .failure(error):
                self.setStatus("Validation failed: \(error.localizedDescription)", error: true)
            }
        }
    }

    // MARK: Job events

    func studioJobEvent(_ name: String, _ frame: [String: Any]) {
        let job = frame["job"] as? Int
        switch name {
        case "job_started":
            guard frame["kind"] as? String == "training" else { return }
            activeJob = job
            jobEvents.append(name)
            progressPane.jobStarted(frame)
            if panes["progress"]?.superview == nil, trainingRun { showStep("progress") }
        case "job_progress":
            guard activeJob != nil, job == activeJob || job == nil else { return }
            if jobEvents.last != name { jobEvents.append(name) }
            progressPane.jobProgress(frame)
        case "job_finished":
            guard activeJob != nil, job == activeJob || job == nil else { return }
            jobEvents.append(name)
            progressPane.jobFinished(frame)
            if !trainingRun { activeJob = nil }
            if progressPane.status == .failed, let message = (frame["summary"] as? [String: Any])?["message"] as? String {
                setStatus(message, error: true)
            }
        default:
            return
        }
        updateControls()
    }

    // MARK: Window

    func windowWillReturnUndoManager(_ window: NSWindow) -> UndoManager? { undo }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        guard sender.isDocumentEdited, !isSmoke else { return true }
        let alert = NSAlert()
        alert.messageText = "Save the network \(network.name) before closing?"
        alert.informativeText = "Your changes are lost if you close without saving."
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Don’t Save")
        alert.beginSheetModal(for: sender) { [weak self] response in
            switch response {
            case .alertFirstButtonReturn:
                self?.save { ok in if ok { sender.close() } }
            case .alertThirdButtonReturn:
                self?.savedSnapshot = self?.network.snapshot() ?? Data()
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

    // MARK: Test hooks (StudioSmokeTest+Network)

    /// Sets the task (without asking) and the input and target variables.
    func testSetData(inputs: [String], targets: [String], task: String) {
        setTask(task, confirm: false)
        edit("Change Data") { network in
            network.setValue(inputs, at: "data.inputs")
            network.setValue(targets, at: "data.targets")
        }
        refreshAll()
    }

    /// Drops a layer from the library at `point` through the same pasteboard path as drag and drop.
    @discardableResult
    func testDropLayer(_ type: String, at point: CGPoint) -> String? {
        let pasteboard = NSPasteboard(name: NSPasteboard.Name("com.pykalkyl.nn-smoke-\(UUID().uuidString)"))
        defer { pasteboard.releaseGlobally() }
        pasteboard.clearContents()
        pasteboard.writeObjects([NetworkLibraryView.pasteboardItem(for: type)])
        return architecture.canvas.acceptDrop(from: pasteboard, at: point)
    }

    func testClearGraph() {
        architecture.canvas.selectAll(nil)
        architecture.canvas.deleteSelection()
    }

    func testSetProp(_ id: String, _ name: String, _ value: Any) { setProp(id, name, value) }

    func testSetTraining(_ values: [String: Any]) {
        edit("Change Training Options") { network in
            for (path, value) in values { network.setValue(value, at: "training.\(path)") }
        }
        trainingPane.refresh()
    }

    /// Selects a step (for screenshots).
    func testShowStep(_ id: String) { showStep(id) }
}
