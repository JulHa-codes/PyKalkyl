import AppKit

/// Chart window: ⌘S saves the model the chart belongs to.
private final class ChartWindow: NSWindow {
    weak var editor: ChartWindowController?

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        if let editor, flags.contains(.command), !flags.contains(.control), !flags.contains(.option),
           event.charactersIgnoringModifiers?.lowercased() == "s" {
            if flags.contains(.shift) { editor.parent?.saveModelAs() } else { editor.saveModel() }
            return true
        }
        return super.performKeyEquivalent(with: event)
    }
}

/// Editor of the `<chart>` of one `StateMachine` block (MODELING.md M31, section 6). Every change is applied to the
/// parent model document as one undoable step; the chart is validated live with `model_validate` in draft mode.
final class ChartWindowController: NSWindowController, NSWindowDelegate, ChartCanvasDelegate, NSTableViewDataSource,
    NSTableViewDelegate {

    private(set) weak var parent: ModelWindowController?
    let blockPath: [String]
    private let onClose: (ChartWindowController) -> Void
    let canvas = ChartCanvasView(frame: NSRect(x: 0, y: 0, width: 1200, height: 900))
    private let scroll = NSScrollView()
    private let table = NSTableView()
    private let status = NSTextField(wrappingLabelWithString: "")
    private var validationPending = false
    /// The open label or state sheet (read by the GUI smoke test).
    private(set) var activePrompt: TextPrompt?
    private(set) var activeStatePrompt: StatePrompt?
    /// Errors of the last draft validation (nil before the first answer).
    private(set) var lastValidation: [String]?
    private(set) var validationCount = 0

    init(parent: ModelWindowController, blockPath: [String], onClose: @escaping (ChartWindowController) -> Void) {
        self.parent = parent
        self.blockPath = blockPath
        self.onClose = onClose
        let window = ChartWindow(contentRect: NSRect(x: 0, y: 0, width: 1060, height: 680),
                                 styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.minSize = NSSize(width: 640, height: 400)
        window.tabbingMode = .disallowed
        super.init(window: window)
        window.editor = self
        window.delegate = self
        build()
        window.center()
        reload()
        scheduleValidation()
    }

    required init?(coder: NSCoder) { nil }

    /// The chart being edited (from the parent's current document).
    var chart: ChartModel? { parent?.block(at: blockPath)?.chart }

    // MARK: Layout

    private func build() {
        guard let window, let content = window.contentView else { return }
        func button(_ title: String, _ symbol: String, _ action: Selector, _ tip: String) -> NSButton {
            let button = NSButton(title: title, image: NSImage(systemSymbolName: symbol, accessibilityDescription: title) ?? NSImage(),
                                  target: self, action: action)
            button.imagePosition = .imageLeading
            button.bezelStyle = .accessoryBarAction
            button.toolTip = tip
            return button
        }
        let bar = NSStackView(views: [
            button("Add State", "plus.rectangle", #selector(addStateAction), "Add a state (inside the selected state)"),
            button("Default", "smallcircle.filled.circle", #selector(setDefaultAction),
                   "Make the selected state the default of its level"),
            button("Parallel", "rectangle.split.2x1", #selector(toggleParallelAction),
                   "Toggle parallel (AND) decomposition of the selected state"),
            button("Edit…", "pencil", #selector(editSelectionAction), "Edit the selected state or transition label"),
            button("Delete", "trash", #selector(deleteAction), "Delete the selection"),
            button("Validate", "checkmark.seal", #selector(validateAction), "Check the chart (draft validation)"),
            button("Save Model", "square.and.arrow.down", #selector(saveModel), "Save the model (⌘S)"),
        ])
        bar.orientation = .horizontal
        bar.spacing = 4
        canvas.delegate = self
        scroll.documentView = canvas
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = true
        scroll.allowsMagnification = true
        scroll.minMagnification = 0.25
        scroll.maxMagnification = 4
        scroll.borderType = .noBorder

        let title = NSTextField(labelWithString: "Data")
        title.font = .boldSystemFont(ofSize: NSFont.systemFontSize)
        for (identifier, heading, width) in [("name", "Name", 80.0), ("scope", "Scope", 92.0), ("port", "Port", 36.0),
                                             ("value", "Initial/Value", 80.0)] {
            let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier(identifier))
            column.title = heading
            column.width = width
            table.addTableColumn(column)
        }
        table.dataSource = self
        table.delegate = self
        table.rowHeight = 24
        table.usesAlternatingRowBackgroundColors = true
        table.setAccessibilityLabel("Chart data")
        let tableScroll = NSScrollView()
        tableScroll.documentView = table
        tableScroll.hasVerticalScroller = true
        let add = NSButton(image: NSImage(systemSymbolName: "plus", accessibilityDescription: "Add data") ?? NSImage(),
                           target: self, action: #selector(addDataAction))
        let remove = NSButton(image: NSImage(systemSymbolName: "minus", accessibilityDescription: "Remove data") ?? NSImage(),
                              target: self, action: #selector(removeDataAction))
        [add, remove].forEach { $0.bezelStyle = .smallSquare }
        let buttons = NSStackView(views: [add, remove])
        buttons.spacing = 0
        status.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        status.textColor = .secondaryLabelColor
        status.maximumNumberOfLines = 12
        status.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let side = NSView()
        [title, tableScroll, buttons, status].forEach {
            side.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        let left = NSView()
        [bar, scroll].forEach {
            left.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        let split = NSSplitView()
        split.isVertical = true
        split.dividerStyle = .thin
        split.addArrangedSubview(left)
        split.addArrangedSubview(side)
        split.setHoldingPriority(.defaultHigh, forSubviewAt: 1)
        split.translatesAutoresizingMaskIntoConstraints = false
        content.addSubview(split)
        NSLayoutConstraint.activate([
            split.topAnchor.constraint(equalTo: content.topAnchor),
            split.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            split.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            split.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            left.widthAnchor.constraint(greaterThanOrEqualToConstant: 360),
            side.widthAnchor.constraint(greaterThanOrEqualToConstant: 260),
            bar.topAnchor.constraint(equalTo: left.topAnchor, constant: 6),
            bar.leadingAnchor.constraint(equalTo: left.leadingAnchor, constant: 8),
            bar.trailingAnchor.constraint(lessThanOrEqualTo: left.trailingAnchor, constant: -8),
            scroll.topAnchor.constraint(equalTo: bar.bottomAnchor, constant: 6),
            scroll.leadingAnchor.constraint(equalTo: left.leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: left.trailingAnchor),
            scroll.bottomAnchor.constraint(equalTo: left.bottomAnchor),
            title.topAnchor.constraint(equalTo: side.topAnchor, constant: 10),
            title.leadingAnchor.constraint(equalTo: side.leadingAnchor, constant: 8),
            tableScroll.topAnchor.constraint(equalTo: title.bottomAnchor, constant: 6),
            tableScroll.leadingAnchor.constraint(equalTo: side.leadingAnchor, constant: 8),
            tableScroll.trailingAnchor.constraint(equalTo: side.trailingAnchor, constant: -8),
            tableScroll.heightAnchor.constraint(equalTo: side.heightAnchor, multiplier: 0.5),
            buttons.topAnchor.constraint(equalTo: tableScroll.bottomAnchor, constant: 4),
            buttons.leadingAnchor.constraint(equalTo: side.leadingAnchor, constant: 8),
            status.topAnchor.constraint(equalTo: buttons.bottomAnchor, constant: 10),
            status.leadingAnchor.constraint(equalTo: side.leadingAnchor, constant: 8),
            status.trailingAnchor.constraint(equalTo: side.trailingAnchor, constant: -8),
            status.bottomAnchor.constraint(lessThanOrEqualTo: side.bottomAnchor, constant: -8),
        ])
        DispatchQueue.main.async { split.setPosition(max(360, content.bounds.width - 330), ofDividerAt: 0) }
        window.initialFirstResponder = canvas
    }

    /// Re-reads the chart from the parent document (after edits, undo and redo).
    func reload() {
        guard let chart else { return }
        if chart.allStates.contains(where: { !$0.hasLayout }) { chart.prepareLayout() }
        canvas.chart = chart
        table.reloadData()
        let modelName = parent?.model.name ?? "model"
        window?.title = "Chart: \(([modelName] + blockPath).joined(separator: "/"))"
    }

    // MARK: Editing

    func chartEdit(_ actionName: String, _ body: (ChartModel) -> Void) {
        guard let parent else { return }
        parent.editChart(at: blockPath, actionName, body)
        reload()
        scheduleValidation()
    }

    func chartSelectionChanged() {
        switch canvas.selection {
        case let .state(id):
            guard let state = chart?.state(id) else { return }
            let kind = state.children.isEmpty ? "State" : (state.isParallel ? "Parallel state" : "Composite state")
            setStatusInfo("\(kind) \(id)")
        case let .transition(index):
            guard let transition = chart?.transitions[safe: index] else { return }
            let from = transition.isDefault ? "default" : (transition.from ?? "")
            setStatusInfo("Transition \(from) → \(transition.to)" + (transition.label.map { " \($0)" } ?? ""))
        case .none:
            break
        }
    }

    func chartEditTransition(_ index: Int) {
        guard let window, let transition = chart?.transitions[safe: index], activePrompt == nil else { return }
        let prompt = TextPrompt(title: "Transition Label",
                                message: "[condition]{condition_action}/transition_action, each part optional.",
                                fields: [("Label:", transition.label ?? "")], width: 340)
        activePrompt = prompt
        prompt.begin(for: window) { [weak self] values in
            guard let self else { return }
            self.activePrompt = nil
            if let values { self.canvas.setLabel(index, values[0]) }
        }
    }

    func chartEditState(_ id: String) {
        guard let window, let state = chart?.state(id), activeStatePrompt == nil else { return }
        let prompt = StatePrompt(state: state)
        activeStatePrompt = prompt
        prompt.begin(for: window) { [weak self] result in
            guard let self else { return }
            self.activeStatePrompt = nil
            guard let result else { return }
            self.applyState(id, result)
        }
    }

    /// Applies the values of the state sheet; an invalid or used name is rejected.
    func applyState(_ id: String, _ result: StatePrompt.Result) {
        guard let chart else { return }
        let newID = result.name.trimmingCharacters(in: .whitespaces)
        if newID != id {
            guard ModelDocument.isIdentifier(newID), !chart.isUsedName(newID) else {
                setStatusError("“\(newID)” is not a valid, unused state name.")
                NSSound.beep()
                return
            }
        }
        chartEdit(newID == id ? "Edit State" : "Rename State") { chart in
            guard let state = chart.state(id) else { return }
            func text(_ value: String) -> String? { value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : value }
            state.entry = text(result.entry)
            state.during = text(result.during)
            state.exit = text(result.exit)
            if result.parallel != state.isParallel { state.decomposition = result.parallel ? "parallel" : "exclusive" }
            if result.history != state.hasHistory { state.history = result.history ? "true" : "false" }
            if newID != id { chart.renameState(id, to: newID) }
        }
        canvas.select(.state(newID))
    }

    @objc func addStateAction() { canvas.addState(parent: canvas.selectedState?.id) }

    @objc private func setDefaultAction() {
        guard let state = canvas.selectedState else { NSSound.beep(); return }
        canvas.setDefault(state.id)
    }

    @objc private func toggleParallelAction() {
        guard canvas.selectedState != nil else { NSSound.beep(); return }
        canvas.menuToggleParallel()
    }

    @objc private func editSelectionAction() {
        switch canvas.selection {
        case let .state(id): chartEditState(id)
        case let .transition(index): chartEditTransition(index)
        case .none: NSSound.beep()
        }
    }

    @objc private func deleteAction() { canvas.deleteSelection() }

    @objc func saveModel() {
        parent?.saveModel()
        if parent?.isEdited == false { setStatusInfo("Saved the model.") }
    }

    // MARK: Data table

    func numberOfRows(in tableView: NSTableView) -> Int { chart?.data.count ?? 0 }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        guard let item = chart?.data[safe: row], let identifier = tableColumn?.identifier.rawValue else { return nil }
        if identifier == "scope" {
            let popup = NSPopUpButton()
            popup.addItems(withTitles: ChartVariable.scopes)
            if !ChartVariable.scopes.contains(item.scope) { popup.addItem(withTitle: item.scope) }
            popup.selectItem(withTitle: item.scope)
            popup.controlSize = .small
            popup.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
            popup.isBordered = false
            popup.tag = row
            popup.target = self
            popup.action = #selector(scopeChanged(_:))
            return popup
        }
        let field = NSTextField(string: "")
        field.isBordered = false
        field.drawsBackground = false
        field.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        field.tag = row
        field.identifier = NSUserInterfaceItemIdentifier(identifier)
        field.target = self
        field.action = #selector(dataFieldChanged(_:))
        switch identifier {
        case "name": field.stringValue = item.name
        case "port":
            field.stringValue = item.port ?? ""
            field.isEditable = item.scope == "input" || item.scope == "output"
            field.placeholderString = field.isEditable ? "1" : "—"
        default:
            field.stringValue = item.shownValue
            field.placeholderString = item.scope == "input" ? "—" : (item.scope == "parameter" ? "required" : "0")
            field.isEditable = item.scope != "input"
        }
        if field.isEditable == false { field.textColor = .tertiaryLabelColor }
        return field
    }

    @objc private func dataFieldChanged(_ sender: NSTextField) {
        guard let item = chart?.data[safe: sender.tag], let column = sender.identifier?.rawValue else { return }
        let value = sender.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        updateData(row: sender.tag, column: column, value: value, current: item)
    }

    /// Changes one data cell; names must be unused identifiers.
    func updateData(row: Int, column: String, value: String, current item: ChartVariable? = nil) {
        guard let chart, let item = item ?? chart.data[safe: row] else { return }
        switch column {
        case "name":
            guard value != item.name else { return }
            guard ModelDocument.isIdentifier(value), !chart.isUsedName(value) else {
                setStatusError("“\(value)” is not a valid, unused data name.")
                NSSound.beep()
                table.reloadData()
                return
            }
            chartEdit("Rename Data") { $0.data[safe: row]?.name = value }
        case "port":
            guard value != (item.port ?? "") else { return }
            chartEdit("Change Data Port") { $0.data[safe: row]?.port = value.isEmpty ? nil : value }
        default:
            guard value != item.shownValue else { return }
            chartEdit("Change Data Value") { chart in
                guard let data = chart.data[safe: row] else { return }
                if data.scope == "parameter" { data.value = value.isEmpty ? nil : value }
                else { data.initial = value.isEmpty ? nil : value }
            }
        }
    }

    @objc private func scopeChanged(_ sender: NSPopUpButton) {
        guard let scope = sender.titleOfSelectedItem else { return }
        setScope(row: sender.tag, scope)
    }

    /// Changes the scope of a data item: ports are numbered for inputs and outputs, `initial` and `value` move.
    func setScope(row: Int, _ scope: String) {
        guard let item = chart?.data[safe: row], item.scope != scope else { return }
        chartEdit("Change Data Scope") { chart in
            guard let data = chart.data[safe: row] else { return }
            let old = data.scope
            data.scope = scope
            data.port = (scope == "input" || scope == "output") ? chart.nextPort(scope) : nil
            if scope == "parameter" {
                data.value = data.value ?? data.initial ?? "0"
                data.initial = nil
            } else if old == "parameter" {
                data.initial = scope == "input" ? nil : data.value
                data.value = nil
            }
            if scope == "input" { data.initial = nil }
        }
    }

    @objc private func addDataAction() { addData(scope: "local") }

    /// Adds a data item (`data1`, …) of the given scope.
    @discardableResult
    func addData(scope: String, name: String? = nil) -> String? {
        guard let chart else { return nil }
        let newName = name ?? chart.uniqueName("data")
        guard ModelDocument.isIdentifier(newName), !chart.isUsedName(newName) else { NSSound.beep(); return nil }
        chartEdit("Add Data") { chart in
            let port = (scope == "input" || scope == "output") ? chart.nextPort(scope) : nil
            chart.data.append(ChartVariable(name: newName, scope: scope, port: port,
                                            initial: scope == "local" || scope == "output" ? "0" : nil,
                                            value: scope == "parameter" ? "0" : nil))
        }
        table.selectRowIndexes(IndexSet(integer: (self.chart?.data.count ?? 1) - 1), byExtendingSelection: false)
        return newName
    }

    @objc private func removeDataAction() {
        let row = table.selectedRow
        guard row >= 0, chart?.data[safe: row] != nil else { NSSound.beep(); return }
        chartEdit("Remove Data") { chart in
            let removed = chart.data.remove(at: row)
            // Keep the remaining ports of that scope numbered without gaps.
            if removed.scope == "input" || removed.scope == "output" {
                let sameScope = chart.data.filter { $0.scope == removed.scope }
                    .sorted { (Int($0.port ?? "") ?? 0) < (Int($1.port ?? "") ?? 0) }
                for (index, data) in sameScope.enumerated() { data.port = String(index + 1) }
            }
        }
    }

    // MARK: Validation

    @objc private func validateAction() { validateNow() }

    private func scheduleValidation() {
        guard !validationPending else { return }
        validationPending = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { [weak self] in
            self?.validationPending = false
            self?.validateNow()
        }
    }

    /// Draft validation of the whole model; errors are shown in the side panel.
    func validateNow(completion: (([String]) -> Void)? = nil) {
        parent?.validateDraft { [weak self] result in
            guard let self else { return }
            self.validationCount += 1
            switch result {
            case let .success(errors):
                self.lastValidation = errors
                if errors.isEmpty { self.setStatusInfo("Draft check: no errors.") }
                else { self.setStatusError(errors.joined(separator: "\n")) }
                completion?(errors)
            case let .failure(error):
                let message = error.localizedDescription
                self.lastValidation = [message]
                self.setStatusError(message)
                completion?([message])
            }
        }
    }

    private func setStatusInfo(_ text: String) {
        status.stringValue = text
        status.textColor = .secondaryLabelColor
    }

    private func setStatusError(_ text: String) {
        status.stringValue = text
        status.textColor = .systemRed
    }

    // MARK: Window

    func windowWillReturnUndoManager(_ window: NSWindow) -> UndoManager? { parent?.undo }

    func windowWillClose(_ notification: Notification) { onClose(self) }
}

/// Sheet editing a state: name, entry/during/exit actions, parallel decomposition and history.
final class StatePrompt {
    struct Result {
        var name: String
        var entry: String
        var during: String
        var exit: String
        var parallel: Bool
        var history: Bool
    }

    let alert = NSAlert()
    let name: NSTextField
    let actions: [NSTextView]
    let parallel: NSButton
    let history: NSButton

    init(state: ChartState) {
        alert.messageText = "State \(state.id)"
        alert.informativeText = "Actions use the chart action language (statements separated by ; or new lines)."
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        name = NSTextField(string: state.id)
        name.widthAnchor.constraint(equalToConstant: 320).isActive = true
        var rows: [[NSView]] = [[NSTextField(labelWithString: "Name:"), name]]
        var views: [NSTextView] = []
        for (title, text) in [("Entry:", state.entry), ("During:", state.during), ("Exit:", state.exit)] {
            let scroll = NSTextView.scrollableTextView()
            scroll.borderType = .bezelBorder
            scroll.widthAnchor.constraint(equalToConstant: 320).isActive = true
            scroll.heightAnchor.constraint(equalToConstant: 48).isActive = true
            let view = scroll.documentView as? NSTextView ?? NSTextView()
            view.string = text ?? ""
            view.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
            view.isAutomaticQuoteSubstitutionEnabled = false
            view.isAutomaticDashSubstitutionEnabled = false
            view.setAccessibilityLabel(title)
            views.append(view)
            rows.append([NSTextField(labelWithString: title), scroll])
        }
        actions = views
        parallel = NSButton(checkboxWithTitle: "Parallel (AND) decomposition of the children", target: nil, action: nil)
        parallel.state = state.isParallel ? .on : .off
        history = NSButton(checkboxWithTitle: "History (resume the last active child)", target: nil, action: nil)
        history.state = state.hasHistory ? .on : .off
        rows.append([NSView(), parallel])
        rows.append([NSView(), history])
        let grid = NSGridView(views: rows)
        grid.column(at: 0).xPlacement = .trailing
        grid.rowSpacing = 6
        grid.frame.size = grid.fittingSize
        alert.accessoryView = grid
        alert.window.initialFirstResponder = name
    }

    var result: Result {
        Result(name: name.stringValue, entry: actions[0].string, during: actions[1].string, exit: actions[2].string,
               parallel: parallel.state == .on, history: history.state == .on)
    }

    func begin(for window: NSWindow, completion: @escaping (Result?) -> Void) {
        alert.beginSheetModal(for: window) { [weak self] response in
            completion(response == .alertFirstButtonReturn ? self?.result : nil)
        }
    }

    /// Fills in values and presses OK (GUI smoke test).
    func confirm(name newName: String? = nil, entry: String? = nil) {
        if let newName { name.stringValue = newName }
        if let entry { actions[0].string = entry }
        alert.buttons.first?.performClick(nil)
    }
}

extension Array {
    subscript(safe index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}
