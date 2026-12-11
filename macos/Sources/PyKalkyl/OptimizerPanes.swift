import AppKit

// Optimizer Studio panes: shared building blocks, Data, Model and Run. The Parameters pane is in
// OptimizerParametersPane.swift, the Validation pane in OptimizerValidationPane.swift.

/// What every pane shows; the window passes a fresh state after each change.
struct OptimizerPaneState {
    var spec: OptimizerSpec
    var library: OptimizerLibrary
    /// The last `optim_check` result (may describe an older spec while a check is pending).
    var check: OptimizerCheck?
    var variables: [WorkspaceVariable]
    var session: StudioSessionState
}

/// An undoable change of the spec: action name, coalescing key, change.
typealias OptimizerEdit = (String, String?, (inout OptimizerSpec) -> Void) -> Void

/// Base class of the step panes.
class OptimizerPane: NSView {
    var onEdit: OptimizerEdit?
    let diagnosticsView = OptimizerDiagnosticsView()

    func update(_ state: OptimizerPaneState) {}

    func edit(_ action: String, coalescing key: String? = nil, _ change: (inout OptimizerSpec) -> Void) {
        onEdit?(action, key, change)
    }
}

// MARK: - Building blocks

enum OptimizerUI {
    static func label(_ text: String, size: CGFloat = 12, weight: NSFont.Weight = .regular,
                      color: NSColor = .labelColor) -> NSTextField {
        let field = NSTextField(labelWithString: text)
        field.font = .systemFont(ofSize: size, weight: weight)
        field.textColor = color
        field.lineBreakMode = .byTruncatingTail
        return field
    }

    /// Wrapping, muted help text.
    static func note(_ text: String, size: CGFloat = 11) -> NSTextField {
        let field = NSTextField(wrappingLabelWithString: text)
        field.font = .systemFont(ofSize: size)
        field.textColor = Theme.muted
        field.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        field.preferredMaxLayoutWidth = 560
        return field
    }

    static func field(_ placeholder: String? = nil, width: CGFloat? = nil, mono: Bool = true) -> NSTextField {
        let field = NSTextField(string: "")
        field.font = mono ? .monospacedDigitSystemFont(ofSize: 12, weight: .regular) : .systemFont(ofSize: 12)
        field.placeholderString = placeholder
        field.controlSize = .regular
        field.lineBreakMode = .byTruncatingTail
        field.usesSingleLineMode = true
        if let width { field.widthAnchor.constraint(equalToConstant: width).isActive = true }
        return field
    }

    static func popup(_ titles: [String], target: AnyObject?, action: Selector?) -> NSPopUpButton {
        let popup = NSPopUpButton(frame: .zero, pullsDown: false)
        popup.addItems(withTitles: titles)
        popup.target = target
        popup.action = action
        popup.font = .systemFont(ofSize: 12)
        return popup
    }

    static func row(_ views: [NSView], spacing: CGFloat = 8) -> NSStackView {
        let stack = NSStackView(views: views)
        stack.orientation = .horizontal
        stack.alignment = .centerY
        stack.spacing = spacing
        return stack
    }

    static func column(_ views: [NSView], spacing: CGFloat = 8) -> NSStackView {
        let stack = NSStackView(views: views)
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = spacing
        return stack
    }

    /// Two-column form (label, control) with right-aligned labels.
    static func form(_ rows: [(String, NSView)], labelWidth: CGFloat = 130) -> NSGridView {
        let grid = NSGridView(views: rows.map { title, view in
            let label = OptimizerUI.label(title, size: 11.5, color: .secondaryLabelColor)
            label.alignment = .right
            return [label, view]
        })
        grid.rowSpacing = 8
        grid.columnSpacing = 10
        grid.yPlacement = .center
        if grid.numberOfColumns > 0 {
            grid.column(at: 0).width = labelWidth
            grid.column(at: 0).xPlacement = .trailing
        }
        return grid
    }

    /// A card with a caption, optional trailing accessories and content.
    static func section(_ title: String, symbol: String?, accessories: [NSView] = [], content: NSView,
                        padding: CGFloat = 12) -> SurfaceView {
        let card = SurfaceView(fill: Theme.card, border: Theme.cardBorder, radius: 10)
        let caption = Theme.caption(title, symbol: symbol)
        let header = row([caption, StudioToolbarRow.spacer()] + accessories, spacing: 6)
        let stack = column([header, content], spacing: 10)
        stack.edgeInsets = NSEdgeInsets(top: 10, left: padding, bottom: padding, right: padding)
        pin(stack, in: card)
        header.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -2 * padding).isActive = true
        content.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -2 * padding).isActive = true
        return card
    }

    /// A vertical scroll view whose stack fills the width; add sections with `add(_:to:)`.
    static func scrollingColumn() -> (NSScrollView, NSStackView) {
        let stack = NSStackView()
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 12
        stack.edgeInsets = NSEdgeInsets(top: 14, left: 14, bottom: 18, right: 14)
        let document = OptimizerFlippedView()
        pin(stack, in: document)
        let scroll = NSScrollView()
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.borderType = .noBorder
        scroll.documentView = document
        document.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            document.topAnchor.constraint(equalTo: scroll.contentView.topAnchor),
            document.leadingAnchor.constraint(equalTo: scroll.contentView.leadingAnchor),
            document.widthAnchor.constraint(equalTo: scroll.contentView.widthAnchor),
        ])
        return (scroll, stack)
    }

    /// Adds `view` to a vertical stack, spanning its width (minus the insets).
    static func add(_ view: NSView, to stack: NSStackView) {
        stack.addArrangedSubview(view)
        view.widthAnchor.constraint(equalTo: stack.widthAnchor,
                                    constant: -(stack.edgeInsets.left + stack.edgeInsets.right)).isActive = true
    }

    /// Parses a number field: empty → nil (when `optional`), "inf"/"∞" → infinity.
    static func parseNumber(_ text: String) -> Double? {
        let trimmed = text.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "−", with: "-")
            .replacingOccurrences(of: "∞", with: "inf")
        switch trimmed.lowercased() {
        case "inf", "+inf": return .infinity
        case "-inf": return -.infinity
        default: return Double(trimmed)
        }
    }

    static func numberText(_ value: Double?) -> String {
        guard let value else { return "" }
        return StudioFormatting.number(value, digits: 10)
    }

    static func symbolImage(_ name: String, tint: NSColor, size: CGFloat = 12) -> NSImageView {
        let view = NSImageView(image: NSImage(systemSymbolName: name, accessibilityDescription: nil) ?? NSImage())
        view.symbolConfiguration = .init(pointSize: size, weight: .semibold)
        view.contentTintColor = tint
        view.setContentHuggingPriority(.required, for: .horizontal)
        return view
    }
}

final class OptimizerFlippedView: NSView {
    override var isFlipped: Bool { true }
}

/// List of diagnostics with an icon per message; hidden when empty.
final class OptimizerDiagnosticsView: SurfaceView {
    private let stack = NSStackView()
    private(set) var messages: [OptimizerDiagnostic] = []

    override init(frame: NSRect) {
        super.init(frame: frame)
        radius = 8
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 4
        stack.edgeInsets = NSEdgeInsets(top: 8, left: 10, bottom: 8, right: 10)
        pin(stack, in: self)
        isHidden = true
        setAccessibilityElement(true)
        setAccessibilityRole(.group)
    }

    required init?(coder: NSCoder) { nil }

    func show(_ diagnostics: [OptimizerDiagnostic]) {
        guard diagnostics != messages else { return }
        messages = diagnostics
        stack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        isHidden = diagnostics.isEmpty
        let errors = diagnostics.contains { $0.severity == .error }
        fill = (errors ? Theme.danger : Theme.amber).withAlphaComponent(0.09)
        border = (errors ? Theme.danger : Theme.amber).withAlphaComponent(0.25)
        for diagnostic in diagnostics.prefix(8) {
            let error = diagnostic.severity == .error
            let icon = OptimizerUI.symbolImage(error ? "xmark.octagon.fill" : "exclamationmark.triangle.fill",
                                               tint: error ? Theme.danger : Theme.amber, size: 11)
            let text = NSTextField(wrappingLabelWithString: diagnostic.message)
            text.font = .systemFont(ofSize: 11.5)
            text.textColor = .labelColor
            text.toolTip = diagnostic.path.isEmpty ? nil : diagnostic.path
            text.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
            let row = OptimizerUI.row([icon, text], spacing: 6)
            row.alignment = .firstBaseline
            stack.addArrangedSubview(row)
        }
        if diagnostics.count > 8 {
            stack.addArrangedSubview(OptimizerUI.note("… and \(diagnostics.count - 8) more"))
        }
        setAccessibilityLabel(diagnostics.map(\.message).joined(separator: ". "))
    }
}

// MARK: - Editable grid

/// Small editable table (text, number, check box and choice cells); commits a cell when editing ends.
final class OptimizerGrid: NSView, NSTableViewDataSource, NSTableViewDelegate, NSTextFieldDelegate {
    enum Kind: Equatable {
        case text
        case number
        case check
        case choice([String])
    }

    struct Column {
        let id: String
        let title: String
        let width: CGFloat
        let kind: Kind
        var placeholder: String?
        var tip: String?
    }

    let columns: [Column]
    private(set) var rows: [[String]] = []
    /// Checks an entry (row, column id, text); a message marks the cell red and keeps the entry uncommitted.
    var validate: ((Int, String, String) -> String?)?
    /// A valid entry (row, column id, text); check boxes send "1"/"0".
    var onCommit: ((Int, String, String) -> Void)?
    var onSelectionChange: ((Int?) -> Void)?
    /// Optional text colour of a cell.
    var cellTint: ((Int, String) -> NSColor?)?
    let table = NSTableView()
    private let scroll: NSScrollView
    private var height: NSLayoutConstraint?
    /// Invalid entries by "row|column": (text, reason).
    private var pending: [String: (String, String)] = [:]
    private var deferredRows: [[String]]?
    var minRows = 3
    var maxRows = 8

    init(columns: [Column], accessibilityName: String) {
        self.columns = columns
        scroll = scrolling(table, horizontal: true)
        super.init(frame: .zero)
        for column in columns {
            let item = NSTableColumn(identifier: NSUserInterfaceItemIdentifier(column.id))
            item.title = column.title
            item.width = column.width
            item.minWidth = column.kind == .check ? 44 : 50
            item.headerToolTip = column.tip
            if case .text = column.kind { item.resizingMask = [.autoresizingMask, .userResizingMask] }
            table.addTableColumn(item)
        }
        table.dataSource = self
        table.delegate = self
        table.rowHeight = 24
        table.style = .inset
        table.usesAlternatingRowBackgroundColors = true
        table.columnAutoresizingStyle = .firstColumnOnlyAutoresizingStyle
        table.allowsEmptySelection = true
        table.setAccessibilityLabel(accessibilityName)
        scroll.borderType = .noBorder
        scroll.drawsBackground = false
        let frame = SurfaceView(fill: Theme.field, border: Theme.cardBorder, radius: 6)
        pin(scroll, in: frame)
        pin(frame, in: self)
        height = heightAnchor.constraint(equalToConstant: 120)
        height?.isActive = true
        updateHeight()
    }

    required init?(coder: NSCoder) { nil }

    var selectedRow: Int? { table.selectedRow >= 0 ? table.selectedRow : nil }

    func select(_ row: Int) {
        guard rows.indices.contains(row) else { return }
        table.selectRowIndexes(IndexSet(integer: row), byExtendingSelection: false)
        table.scrollRowToVisible(row)
    }

    /// Starts editing a text cell (e.g. the name of a new row).
    func edit(row: Int, column id: String) {
        guard let column = columns.firstIndex(where: { $0.id == id }), rows.indices.contains(row) else { return }
        select(row)
        if let field = table.view(atColumn: column, row: row, makeIfNecessary: true) as? NSTextField {
            window?.makeFirstResponder(field)
        }
    }

    /// New rows; applied after the current cell edit ends.
    func setRows(_ rows: [[String]]) {
        if isEditing {
            deferredRows = rows
            return
        }
        guard rows != self.rows else { return }
        if rows.count != self.rows.count { pending = [:] }
        let selected = table.selectedRow
        self.rows = rows
        table.reloadData()
        if selected >= 0 && selected < rows.count { table.selectRowIndexes(IndexSet(integer: selected), byExtendingSelection: false) }
        updateHeight()
    }

    /// Whether a cell has an invalid entry.
    var hasInvalidEntries: Bool { !pending.isEmpty }

    private var isEditing: Bool {
        guard let text = window?.firstResponder as? NSText, let field = text.delegate as? NSView else { return false }
        return field.isDescendant(of: table)
    }

    private func updateHeight() {
        let visible = CGFloat(min(max(rows.count, minRows), maxRows))
        height?.constant = visible * (table.rowHeight + table.intercellSpacing.height) + 30
    }

    // MARK: Table

    func numberOfRows(in tableView: NSTableView) -> Int { rows.count }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        guard let id = tableColumn?.identifier.rawValue, let index = columns.firstIndex(where: { $0.id == id }) else {
            return nil
        }
        let column = columns[index]
        let text = rows[row].indices.contains(index) ? rows[row][index] : ""
        switch column.kind {
        case .check:
            let box = NSButton(checkboxWithTitle: "", target: self, action: #selector(toggled(_:)))
            box.state = text == "1" ? .on : .off
            box.identifier = NSUserInterfaceItemIdentifier(id)
            box.toolTip = column.tip
            box.setAccessibilityLabel("\(column.title), row \(row + 1)")
            return box
        case let .choice(choices):
            let popup = NSPopUpButton(frame: .zero, pullsDown: false)
            popup.controlSize = .small
            popup.font = .monospacedSystemFont(ofSize: 11.5, weight: .regular)
            popup.isBordered = false
            popup.addItems(withTitles: choices)
            if choices.contains(text) { popup.selectItem(withTitle: text) }
            popup.target = self
            popup.action = #selector(chose(_:))
            popup.identifier = NSUserInterfaceItemIdentifier(id)
            popup.setAccessibilityLabel("\(column.title), row \(row + 1)")
            return popup
        case .text, .number:
            let field = NSTextField(string: text)
            field.isEditable = true
            field.isBordered = false
            field.drawsBackground = false
            field.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
            field.alignment = column.kind == .number ? .right : .left
            field.placeholderString = column.placeholder
            field.lineBreakMode = .byTruncatingTail
            field.usesSingleLineMode = true
            field.delegate = self
            field.identifier = NSUserInterfaceItemIdentifier(id)
            field.setAccessibilityLabel("\(column.title), row \(row + 1)")
            field.toolTip = column.tip
            if let (entry, reason) = pending["\(row)|\(id)"] {
                field.stringValue = entry
                field.textColor = Theme.danger
                field.toolTip = reason
            } else {
                field.textColor = cellTint?(row, id) ?? .labelColor
            }
            return field
        }
    }

    func tableViewSelectionDidChange(_ notification: Notification) {
        onSelectionChange?(selectedRow)
    }

    func controlTextDidChange(_ notification: Notification) {
        guard let field = notification.object as? NSTextField, let id = field.identifier?.rawValue else { return }
        let row = table.row(for: field)
        guard row >= 0 else { return }
        field.textColor = validate?(row, id, field.stringValue) == nil ? .labelColor : Theme.danger
    }

    func controlTextDidEndEditing(_ notification: Notification) {
        guard let field = notification.object as? NSTextField, let id = field.identifier?.rawValue else { return }
        let row = table.row(for: field)
        if row >= 0 && rows.indices.contains(row) { commit(row, id, field.stringValue, field: field) }
        if let deferred = deferredRows {
            deferredRows = nil
            DispatchQueue.main.async { [weak self] in self?.setRows(deferred) }
        }
    }

    private func commit(_ row: Int, _ id: String, _ text: String, field: NSTextField?) {
        let key = "\(row)|\(id)"
        if let reason = validate?(row, id, text) {
            pending[key] = (text, reason)
            field?.textColor = Theme.danger
            field?.toolTip = reason
            return
        }
        pending[key] = nil
        field?.textColor = cellTint?(row, id) ?? .labelColor
        guard let index = columns.firstIndex(where: { $0.id == id }), rows[row].indices.contains(index),
              rows[row][index] != text else { return }
        rows[row][index] = text
        onCommit?(row, id, text)
    }

    @objc private func toggled(_ sender: NSButton) {
        let row = table.row(for: sender)
        guard row >= 0, let id = sender.identifier?.rawValue else { return }
        commit(row, id, sender.state == .on ? "1" : "0", field: nil)
    }

    @objc private func chose(_ sender: NSPopUpButton) {
        let row = table.row(for: sender)
        guard row >= 0, let id = sender.identifier?.rawValue, let title = sender.titleOfSelectedItem else { return }
        commit(row, id, title, field: nil)
    }
}

// MARK: - Data

final class OptimizerDataPane: OptimizerPane, NSTextFieldDelegate {
    let inputs = WorkspaceVariablePicker(mode: .multiple)
    let outputs = WorkspaceVariablePicker(mode: .multiple)
    let weights = WorkspaceVariablePicker(mode: .single)
    private let inputsTitle = OptimizerUI.label("Inputs x", size: 12, weight: .semibold)
    private let inputsNote = OptimizerUI.note("")
    private let outputsBox: NSView
    private let weightsSection: NSView
    private let clearWeights = NSButton(title: "No Weights", target: nil, action: nil)
    private let weightsLabel = OptimizerUI.label("", size: 11.5, color: Theme.muted)
    private let source = OptimizerUI.popup(["Store with scripts", "Read from workspace at run time"], target: nil, action: nil)
    private let split = OptimizerUI.popup(["No validation split", "Random rows", "Last rows (tail)"], target: nil, action: nil)
    private let fraction = OptimizerUI.field("0.2", width: 70)
    private let seed = OptimizerUI.field("0", width: 70)
    private let splitRow: NSView
    private let shapes = NSTextField(wrappingLabelWithString: "")
    private var weightsCard: NSView?
    private var optionsGrid: NSGridView?
    private static let splitMethods = ["none", "random", "tail"]
    private var spec = OptimizerSpec()

    override init(frame: NSRect) {
        let outputsTitle = OptimizerUI.label("Outputs y (measured)", size: 12, weight: .semibold)
        let outputsNote = OptimizerUI.note("One or more arrays with one value per observation.")
        outputsBox = OptimizerUI.column([outputsTitle, outputsNote, outputs], spacing: 4)
        let weightsNote = OptimizerUI.note("Optional: one weight per observation (for example 1/σ²).")
        weightsSection = OptimizerUI.column([OptimizerUI.row([weightsLabel, StudioToolbarRow.spacer(), clearWeights]),
                                             weightsNote, weights], spacing: 4)
        splitRow = OptimizerUI.row([OptimizerUI.label("Validation share", size: 11.5, color: .secondaryLabelColor),
                                    fraction, OptimizerUI.label("Seed", size: 11.5, color: .secondaryLabelColor), seed])
        super.init(frame: frame)
        let inputsBox = OptimizerUI.column([inputsTitle, inputsNote, inputs], spacing: 4)
        for picker in [inputs, outputs, weights] {
            picker.heightAnchor.constraint(equalToConstant: picker === weights ? 120 : 170).isActive = true
        }
        let pickers = NSStackView(views: [inputsBox, outputsBox])
        pickers.orientation = .horizontal
        pickers.distribution = .fillEqually
        pickers.alignment = .top
        pickers.spacing = 14
        for box in [inputsBox, outputsBox] {
            (box as? NSStackView)?.arrangedSubviews.last?.widthAnchor.constraint(equalTo: box.widthAnchor).isActive = true
        }
        (weightsSection as? NSStackView)?.arrangedSubviews.forEach {
            $0.widthAnchor.constraint(equalTo: weightsSection.widthAnchor).isActive = true
        }
        inputs.onChange = { [weak self] names in
            self?.edit("Change Inputs") { spec in
                spec.inputs = names
                spec.outputs.removeAll { names.contains($0) }
            }
        }
        outputs.onChange = { [weak self] names in
            self?.edit("Change Outputs") { spec in
                spec.outputs = names
                spec.inputs.removeAll { names.contains($0) }
            }
        }
        weights.onChange = { [weak self] names in
            self?.edit("Change Weights") { $0.weights = names.first.map { .string($0) } ?? .null }
        }
        clearWeights.bezelStyle = .rounded
        clearWeights.controlSize = .small
        clearWeights.target = self
        clearWeights.action = #selector(noWeights)
        source.target = self
        source.action = #selector(sourceChanged)
        source.toolTip = "Store with scripts saves the selected variables next to the scripts, so they run "
            + "anywhere. Read from workspace uses the session variables at run time."
        split.target = self
        split.action = #selector(splitChanged)
        split.toolTip = "Validation rows are excluded from the fit and reported separately."
        [fraction, seed].forEach { $0.delegate = self }
        fraction.toolTip = "Share of the observations used for validation (0 … 0.9)"
        shapes.font = .monospacedSystemFont(ofSize: 11.5, weight: .regular)
        shapes.textColor = .labelColor
        shapes.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        let (scroll, stack) = OptimizerUI.scrollingColumn()
        OptimizerUI.add(diagnosticsView, to: stack)
        OptimizerUI.add(OptimizerUI.section("Variables", symbol: "tablecells", content: pickers), to: stack)
        let weightsCard = OptimizerUI.section("Weights", symbol: "scalemass", content: weightsSection)
        self.weightsCard = weightsCard
        OptimizerUI.add(weightsCard, to: stack)
        let options = OptimizerUI.form([("Data source", source), ("Validation", split), ("", splitRow)])
        optionsGrid = options
        OptimizerUI.add(OptimizerUI.section("Options", symbol: "gearshape", content: options), to: stack)
        OptimizerUI.add(OptimizerUI.section("Shapes", symbol: "square.grid.3x3", content: shapes), to: stack)
        pin(scroll, in: self)
    }

    required init?(coder: NSCoder) { nil }

    override func update(_ state: OptimizerPaneState) {
        spec = state.spec
        let fit = spec.isFit
        for picker in [inputs, outputs, weights] { picker.update(state.variables) }
        if inputs.selection != spec.inputs { inputs.setSelection(spec.inputs) }
        if outputs.selection != spec.outputs { outputs.setSelection(spec.outputs) }
        let weightNames = spec.weightsName.map { [$0] } ?? []
        if weights.selection != weightNames { weights.setSelection(weightNames) }
        inputsTitle.stringValue = fit ? "Inputs x" : "Data constants"
        inputsNote.stringValue = fit ? "Arrays with one row per observation (1-D or 2-D)."
            : "Optional: arrays the objective can use by name."
        outputsBox.isHidden = !fit
        weightsCard?.isHidden = !fit
        switch spec.weights {
        case .null: weightsLabel.stringValue = "Equal weights"
        case let .string(name): weightsLabel.stringValue = "Weights: \(name)"
        case let .double(value): weightsLabel.stringValue = "Constant weight \(StudioFormatting.number(value))"
        case let .int(value): weightsLabel.stringValue = "Constant weight \(value)"
        default: weightsLabel.stringValue = "Weights per output (from the script)"
        }
        clearWeights.isEnabled = spec.weights != .null
        source.selectItem(at: spec.source == "workspace" ? 1 : 0)
        split.selectItem(at: Self.splitMethods.firstIndex(of: spec.splitMethod) ?? 0)
        split.isEnabled = fit
        optionsGrid?.row(at: 2).isHidden = !fit || spec.splitMethod == "none"
        if fraction.currentEditor() == nil { fraction.stringValue = StudioFormatting.number(spec.splitValidation, digits: 6) }
        if seed.currentEditor() == nil { seed.stringValue = String(spec.splitSeed) }
        shapes.attributedStringValue = shapesText(state)
        diagnosticsView.show(state.check?.diagnostics(for: "data", mode: spec.mode) ?? [])
    }

    private func shapesText(_ state: OptimizerPaneState) -> NSAttributedString {
        let names = spec.dataNames + (spec.isFit ? spec.outputs : []) + (spec.weightsName.map { [$0] } ?? [])
        let out = NSMutableAttributedString()
        let mono = NSFont.monospacedSystemFont(ofSize: 11.5, weight: .regular)
        let bold = NSFont.monospacedSystemFont(ofSize: 11.5, weight: .semibold)
        guard !names.isEmpty else {
            out.append(NSAttributedString(string: spec.isFit ? "Choose inputs and outputs above."
                                          : "No data constants (optional in minimize mode).",
                                          attributes: [.font: NSFont.systemFont(ofSize: 11.5), .foregroundColor: Theme.muted]))
            return out
        }
        let shapes = state.check?.shapes ?? [:]
        var rows = Set<Int>()
        for (index, name) in names.enumerated() {
            if index > 0 { out.append(NSAttributedString(string: "\n")) }
            let role = spec.inputs.contains(name) ? (spec.isFit ? "input " : "data  ")
                : spec.outputs.contains(name) ? (spec.isFit ? "output" : "data  ") : "weight"
            out.append(NSAttributedString(string: "\(role)  ", attributes: [.font: mono, .foregroundColor: Theme.muted]))
            out.append(NSAttributedString(string: name.padding(toLength: max(name.count, 12), withPad: " ", startingAt: 0),
                                          attributes: [.font: bold, .foregroundColor: NSColor.labelColor]))
            let variable = state.variables.first { $0.name == name }
            if let shape = shapes[name] ?? variable?.shape {
                if let first = shape.first { rows.insert(first) }
                out.append(NSAttributedString(string: "  " + StudioFormatting.shape(shape),
                                              attributes: [.font: mono, .foregroundColor: NSColor.labelColor]))
            } else {
                out.append(NSAttributedString(string: "  not in the workspace",
                                              attributes: [.font: mono, .foregroundColor: Theme.danger]))
            }
        }
        if spec.isFit, rows.count == 1, let count = rows.first {
            var summary = "\n\n\(count) observations"
            if spec.splitMethod != "none" {
                let validation = Int((Double(count) * spec.splitValidation).rounded())
                summary += " · \(count - validation) for fitting, \(validation) for validation"
            }
            out.append(NSAttributedString(string: summary, attributes: [.font: NSFont.systemFont(ofSize: 11.5, weight: .medium),
                                                                        .foregroundColor: Theme.accent]))
        } else if spec.isFit && rows.count > 1 {
            out.append(NSAttributedString(string: "\n\nThe variables have different numbers of rows.",
                                          attributes: [.font: NSFont.systemFont(ofSize: 11.5), .foregroundColor: Theme.danger]))
        }
        return out
    }

    @objc private func noWeights() { edit("Remove Weights") { $0.weights = .null } }

    @objc private func sourceChanged() {
        let value = source.indexOfSelectedItem == 1 ? "workspace" : "file"
        edit("Change Data Source") { $0.source = value }
    }

    @objc private func splitChanged() {
        let method = Self.splitMethods[max(0, split.indexOfSelectedItem)]
        edit("Change Validation Split") { $0.splitMethod = method }
    }

    func controlTextDidEndEditing(_ notification: Notification) {
        guard let field = notification.object as? NSTextField else { return }
        if field === fraction {
            if let value = OptimizerUI.parseNumber(field.stringValue), value >= 0, value < 0.95 {
                edit("Change Validation Share") { $0.splitValidation = value }
                field.textColor = .controlTextColor
            } else {
                field.textColor = Theme.danger
                field.toolTip = "Enter a share between 0 and 0.9"
            }
        } else if field === seed {
            if let value = Int(field.stringValue.trimmingCharacters(in: .whitespaces)), value >= 0 {
                edit("Change Split Seed") { $0.splitSeed = value }
                field.textColor = .controlTextColor
            } else {
                field.textColor = Theme.danger
            }
        }
    }
}

// MARK: - Model

final class OptimizerModelPane: OptimizerPane, NSTextFieldDelegate {
    /// "Evaluate at start values": the window runs a check now.
    var onEvaluate: (() -> Void)?
    let form = NSSegmentedControl(labels: ["Expression", "Code"], trackingMode: .selectOne, target: nil, action: nil)
    let expression = NSTextField(string: "")
    let code = EditorTab(url: nil, name: "model", source: "")
    private let sectionTitle = OptimizerUI.label("", size: 13, weight: .semibold)
    private let sectionNote = OptimizerUI.note("")
    private let tokens = NSTextField(wrappingLabelWithString: "")
    private let addParameters = NSButton(title: "Add as Parameters", target: nil, action: nil)
    private let addInputs = NSButton(title: "Use as Inputs", target: nil, action: nil)
    private let template = NSButton(title: "Insert Template", target: nil, action: nil)
    private let expressionBox: NSStackView
    private let codeBox: NSStackView
    private let evaluate = NSButton(title: "Evaluate at Start Values", target: nil, action: nil)
    private let preview = OptimizerUI.label("", size: 12, weight: .medium)
    private let functions = OptimizerUI.note("")
    private var spec = OptimizerSpec()
    private var parameterCandidates: [String] = []
    private var inputCandidates: [String] = []
    private var updatingCode = false
    /// The undo manager of text views in this window (set by the window, cleared when text is replaced).
    weak var textUndo: UndoManager?

    override init(frame: NSRect) {
        expressionBox = OptimizerUI.column([], spacing: 8)
        codeBox = OptimizerUI.column([], spacing: 8)
        super.init(frame: frame)
        form.target = self
        form.action = #selector(formChanged)
        form.selectedSegment = 0
        expression.font = .monospacedSystemFont(ofSize: 14, weight: .regular)
        expression.delegate = self
        expression.usesSingleLineMode = false
        expression.lineBreakMode = .byWordWrapping
        expression.cell?.wraps = true
        expression.cell?.isScrollable = false
        expression.setAccessibilityLabel("Model expression")
        expression.heightAnchor.constraint(greaterThanOrEqualToConstant: 46).isActive = true
        tokens.font = .monospacedSystemFont(ofSize: 11.5, weight: .regular)
        tokens.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        for button in [addParameters, addInputs, template, evaluate] {
            button.bezelStyle = .rounded
            button.target = self
        }
        addParameters.action = #selector(addUnknownParameters)
        addParameters.image = NSImage(systemSymbolName: "plus.circle", accessibilityDescription: nil)
        addParameters.imagePosition = .imageLeading
        addInputs.action = #selector(addUnknownInputs)
        template.action = #selector(insertTemplate)
        template.toolTip = "Replaces the code with a function of the current inputs and parameters"
        evaluate.action = #selector(evaluateClicked)
        evaluate.image = NSImage(systemSymbolName: "function", accessibilityDescription: nil)
        evaluate.imagePosition = .imageLeading
        let candidates = OptimizerUI.row([addParameters, addInputs, StudioToolbarRow.spacer()])
        [expression, tokens, candidates].forEach(expressionBox.addArrangedSubview)
        [expression, tokens, candidates].forEach { $0.widthAnchor.constraint(equalTo: expressionBox.widthAnchor).isActive = true }
        code.allowsBreakpointChanges = false
        code.textView.setAccessibilityLabel("Model code")
        let codeView = code.item.view ?? NSView()
        let codeFrame = SurfaceView(fill: Theme.card, border: Theme.cardBorder, radius: 6)
        pin(codeView, in: codeFrame, inset: 1)
        codeFrame.heightAnchor.constraint(equalToConstant: 260).isActive = true
        let codeTools = OptimizerUI.row([template, StudioToolbarRow.spacer()])
        [codeFrame, codeTools].forEach(codeBox.addArrangedSubview)
        [codeFrame, codeTools].forEach { $0.widthAnchor.constraint(equalTo: codeBox.widthAnchor).isActive = true }
        NotificationCenter.default.addObserver(self, selector: #selector(codeChanged), name: NSText.didChangeNotification,
                                               object: code.textView)

        let header = OptimizerUI.row([sectionTitle, StudioToolbarRow.spacer(), form])
        let body = OptimizerUI.column([header, sectionNote, expressionBox, codeBox], spacing: 10)
        for view in [header, sectionNote, expressionBox, codeBox] {
            view.widthAnchor.constraint(equalTo: body.widthAnchor).isActive = true
        }
        let previewBody = OptimizerUI.row([evaluate, preview, StudioToolbarRow.spacer()], spacing: 12)
        let (scroll, stack) = OptimizerUI.scrollingColumn()
        OptimizerUI.add(diagnosticsView, to: stack)
        OptimizerUI.add(OptimizerUI.section("Function", symbol: "function", content: body), to: stack)
        OptimizerUI.add(OptimizerUI.section("Start values", symbol: "scope", content: previewBody), to: stack)
        OptimizerUI.add(OptimizerUI.section("Available math", symbol: "sum", content: functions), to: stack)
        pin(scroll, in: self)
    }

    required init?(coder: NSCoder) { nil }

    deinit { NotificationCenter.default.removeObserver(self) }

    override func update(_ state: OptimizerPaneState) {
        spec = state.spec
        let function = spec.function
        let fit = spec.isFit
        sectionTitle.stringValue = fit ? "Model  y = f(x, p)" : "Objective  f(p)"
        sectionNote.stringValue = fit
            ? "One Python expression of the inputs, the parameters and math functions, for example "
                + "a*exp(-k*t) + c. Several outputs: a tuple (f1, f2)."
            : "One expression of the parameters (and data constants) whose value is minimized, for example "
                + "(a - 1)**2 + 100*(b - a**2)**2."
        expression.placeholderString = fit ? "a*exp(-k*t) + c" : "(a - 1)**2 + 100*(b - a**2)**2"
        expression.setAccessibilityLabel(fit ? "Model expression" : "Objective expression")
        form.selectedSegment = function.form == "code" ? 1 : 0
        expressionBox.isHidden = function.form == "code"
        codeBox.isHidden = function.form != "code"
        if expression.stringValue != function.expression { expression.stringValue = function.expression }
        if code.textView.string != function.code {
            updatingCode = true
            code.textView.string = function.code
            updatingCode = false
            textUndo?.removeAllActions()
        }
        updateTokens(state)
        evaluate.isEnabled = state.session.ready && !state.session.busy
        preview.attributedStringValue = previewText(state)
        let names = state.library.functions.isEmpty ? ["exp", "log", "sqrt", "sin", "cos", "tanh", "abs", "where",
                                                       "maximum", "minimum", "pi"] : state.library.functions
        functions.stringValue = names.joined(separator: "  ") + "\n\nNumPy is available as np. The code form "
            + "defines def \(spec.functionKey)(\(((fit ? spec.inputs : []) + spec.parameterNames).joined(separator: ", "))) "
            + "and returns \(fit ? "an array of shape (N,) or (N, outputs)" : "a number")."
        diagnosticsView.show(state.check?.diagnostics(for: "model", mode: spec.mode) ?? [])
    }

    /// Detected names: from the check when it describes the current text, otherwise a local scan.
    private func updateTokens(_ state: OptimizerPaneState) {
        let function = spec.function
        var inputs: [String] = [], parameters: [String] = [], functions: [String] = [], unknown: [String] = []
        if let check = state.check, check.checked.function == function, check.checked.parameterNames == spec.parameterNames,
           check.checked.dataNames == spec.dataNames {
            inputs = check.inputs
            parameters = check.parameters
            functions = check.functions
            unknown = check.unknown
        } else if function.form == "expression" {
            let known = Set(state.library.functions + ["np", "numpy"])
            for name in Self.identifiers(in: function.expression) {
                if spec.parameterNames.contains(name) { parameters.append(name) }
                else if spec.dataNames.contains(name) { inputs.append(name) }
                else if known.contains(name) { functions.append(name) }
                else { unknown.append(name) }
            }
        }
        let out = NSMutableAttributedString()
        func group(_ title: String, _ names: [String], _ color: NSColor) {
            guard !names.isEmpty else { return }
            if out.length > 0 { out.append(NSAttributedString(string: "    ")) }
            out.append(NSAttributedString(string: title + " ", attributes: [
                .font: NSFont.systemFont(ofSize: 10.5, weight: .bold), .foregroundColor: Theme.muted]))
            out.append(NSAttributedString(string: names.joined(separator: " "), attributes: [
                .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .semibold), .foregroundColor: color]))
        }
        group(spec.isFit ? "INPUTS" : "DATA", inputs, Theme.accent)
        group("PARAMETERS", parameters, Theme.category("continuous"))
        group("FUNCTIONS", functions, Theme.muted)
        group("UNKNOWN", unknown, Theme.danger)
        tokens.attributedStringValue = out
        tokens.isHidden = out.length == 0
        let workspace = Set(state.variables.map(\.name))
        let excluded = Set(spec.outputs + spec.dataNames + spec.parameterNames)
        parameterCandidates = unknown.filter { !excluded.contains($0) && !workspace.contains($0) && isIdentifier($0) }
        inputCandidates = unknown.filter { workspace.contains($0) && !excluded.contains($0) }
        addParameters.isHidden = parameterCandidates.isEmpty
        addParameters.title = "Add \(parameterCandidates.joined(separator: ", ")) as Parameters"
        addInputs.isHidden = inputCandidates.isEmpty
        addInputs.title = "Use \(inputCandidates.joined(separator: ", ")) as \(spec.isFit ? "Inputs" : "Data")"
    }

    /// Identifiers read by an expression (not attribute names, keywords or keyword-argument names).
    static func identifiers(in text: String) -> [String] {
        var out: [String] = []
        let characters = Array(text)
        var index = 0
        while index < characters.count {
            let character = characters[index]
            if character == "\"" || character == "'" {
                index += 1
                while index < characters.count && characters[index] != character { index += 1 }
                index += 1
                continue
            }
            if character.isLetter || character == "_" {
                var end = index
                while end < characters.count && (characters[end].isLetter || characters[end].isNumber || characters[end] == "_") {
                    end += 1
                }
                let word = String(characters[index..<end])
                let previous = index > 0 ? characters[index - 1] : " "
                var next = end
                while next < characters.count && characters[next] == " " { next += 1 }
                let keyword = next < characters.count && characters[next] == "="
                    && (next + 1 >= characters.count || characters[next + 1] != "=")
                if previous != "." && !previous.isNumber && !keyword && !OptimizerSpec.keywords.contains(word)
                    && !out.contains(word) {
                    out.append(word)
                }
                index = end
                continue
            }
            index += 1
        }
        return out
    }

    private func previewText(_ state: OptimizerPaneState) -> NSAttributedString {
        guard let check = state.check else {
            return NSAttributedString(string: "Checking…", attributes: [.foregroundColor: Theme.muted])
        }
        let preview = check.preview
        var parts: [String] = []
        if spec.isFit {
            if preview["sse"] != nil { parts.append("SSE \(StudioFormatting.number(preview["sse"], digits: 5))") }
            if preview["rms"] != nil { parts.append("RMS \(StudioFormatting.number(preview["rms"], digits: 4))") }
        } else if preview["value"] != nil {
            parts.append("f(p₀) = \(StudioFormatting.number(preview["value"], digits: 6))")
        }
        if let violation = StudioFormatting.double(preview["violation"]) {
            parts.append("start violates constraints by \(StudioFormatting.number(violation))")
        }
        if parts.isEmpty {
            let message = check.hasErrors ? "Fix the problems above to evaluate the start values."
                : "No value at the start values."
            return NSAttributedString(string: message, attributes: [.foregroundColor: Theme.muted,
                                                                    .font: NSFont.systemFont(ofSize: 12)])
        }
        let stale = check.checked != spec
        return NSAttributedString(string: parts.joined(separator: "   ·   ") + (stale ? "   (updating…)" : ""), attributes: [
            .foregroundColor: stale ? Theme.muted : NSColor.labelColor,
            .font: NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .medium)])
    }

    @objc private func formChanged() {
        let toCode = form.selectedSegment == 1
        edit(toCode ? "Use Code" : "Use Expression") { spec in
            var function = spec.function
            function.form = toCode ? "code" : "expression"
            if toCode && function.code.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                function.code = spec.codeTemplate(body: function.expression)
            }
            spec.function = function
        }
    }

    func controlTextDidChange(_ notification: Notification) {
        guard notification.object as? NSTextField === expression else { return }
        let text = expression.stringValue
        edit("Edit Expression", coalescing: "expression") { $0.function.expression = text }
    }

    @objc private func codeChanged() {
        guard !updatingCode else { return }
        let text = code.textView.string
        edit("Edit Code", coalescing: "code") { $0.function.code = text }
    }

    @objc func addUnknownParameters() {
        let names = parameterCandidates
        guard !names.isEmpty else { return }
        edit("Add Parameters") { spec in
            for name in names where !spec.parameterNames.contains(name) {
                spec.parameters.append(OptimizerParameter(name: name))
            }
        }
    }

    @objc private func addUnknownInputs() {
        let names = inputCandidates
        edit(spec.isFit ? "Add Inputs" : "Add Data") { spec in
            for name in names where !spec.inputs.contains(name) {
                spec.inputs.append(name)
                spec.outputs.removeAll { $0 == name }
            }
        }
    }

    @objc private func insertTemplate() {
        edit("Insert Template") { spec in
            spec.function.code = spec.codeTemplate(body: spec.function.expression)
        }
    }

    @objc private func evaluateClicked() { onEvaluate?() }

    /// Names "Add as Parameters" would add (test hook).
    var unknownParameterCandidates: [String] { parameterCandidates }
}

// MARK: - Run

final class OptimizerRunPane: OptimizerPane {
    var onRun: (() -> Void)?
    var onStop: (() -> Void)?
    let runButton = StudioToolbarRow.button("Run", symbol: "play.fill", target: nil, action: nil, prominent: true,
                                            tip: "Save the scripts and run the optimization (⌘R)")
    let stopButton = StudioToolbarRow.button("Stop", symbol: "stop.fill", target: nil, action: nil,
                                             tip: "Stop the optimization and keep the best point (⌘.)")
    let objective = TrainingChartView()
    let traces = TrainingChartView()
    private let statusIcon = StatusDot()
    private let status = OptimizerUI.label("Not run yet", size: 12.5, weight: .medium)
    private let detail = OptimizerUI.label("", size: 11.5, color: Theme.muted)
    private let logY = NSButton(checkboxWithTitle: "Logarithmic", target: nil, action: nil)
    private let relative = NSButton(checkboxWithTitle: "Relative to start", target: nil, action: nil)
    let evaluations = MetricCard(title: "Evaluations")
    let elapsed = MetricCard(title: "Elapsed")
    let best = MetricCard(title: "Best objective")
    let violation = MetricCard(title: "Violation", tint: Theme.success)
    let start = MetricCard(title: "Start", tint: Theme.category("continuous"))
    private var starts = 1
    private var parameterStarts: [String: Double] = [:]
    private var rawTraces: [String: (x: [Double], y: [Double])] = [:]
    private(set) var lastStep = 0
    private(set) var finishedStatus: String?

    override init(frame: NSRect) {
        super.init(frame: frame)
        runButton.target = self
        runButton.action = #selector(runClicked)
        stopButton.target = self
        stopButton.action = #selector(stopClicked)
        statusIcon.color = Theme.muted
        status.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        detail.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let texts = OptimizerUI.column([status, detail], spacing: 1)
        let header = OptimizerUI.row([runButton, stopButton, statusIcon, texts, StudioToolbarRow.spacer()], spacing: 10)
        let cards = NSStackView(views: [evaluations, elapsed, best, violation, start])
        cards.orientation = .horizontal
        cards.distribution = .fillEqually
        cards.spacing = 10
        cards.heightAnchor.constraint(equalToConstant: 70).isActive = true

        objective.title = "Objective"
        objective.xLabel = "Evaluations"
        objective.yLabel = "Objective"
        objective.addSeries("best", color: Theme.accent, width: 2.2)
        objective.addSeries("current", color: Theme.muted.withAlphaComponent(0.6), width: 1)
        objective.bestSeries = "best"
        objective.emptyMessage = "Run to follow the objective"
        traces.title = "Parameters"
        traces.xLabel = "Evaluations"
        traces.emptyMessage = "Parameter values appear during the run"
        logY.target = self
        logY.action = #selector(logChanged)
        logY.toolTip = "Logarithmic objective axis (positive values)"
        relative.target = self
        relative.action = #selector(relativeChanged)
        relative.toolTip = "Shows each parameter divided by its start value"
        let objectiveBox = SurfaceView(fill: Theme.card, border: Theme.cardBorder, radius: 10)
        let tracesBox = SurfaceView(fill: Theme.card, border: Theme.cardBorder, radius: 10)
        for (box, chart, option) in [(objectiveBox, objective, logY), (tracesBox, traces, relative)] {
            let column = OptimizerUI.column([OptimizerUI.row([StudioToolbarRow.spacer(), option]), chart], spacing: 0)
            column.edgeInsets = NSEdgeInsets(top: 6, left: 6, bottom: 6, right: 8)
            column.arrangedSubviews.forEach { $0.widthAnchor.constraint(equalTo: column.widthAnchor, constant: -14).isActive = true }
            pin(column, in: box)
        }
        let column = OptimizerUI.column([header, diagnosticsView, cards, objectiveBox, tracesBox], spacing: 12)
        column.edgeInsets = NSEdgeInsets(top: 14, left: 14, bottom: 14, right: 14)
        for view in column.arrangedSubviews {
            view.widthAnchor.constraint(equalTo: column.widthAnchor, constant: -28).isActive = true
        }
        objectiveBox.heightAnchor.constraint(equalTo: tracesBox.heightAnchor, multiplier: 1.4).isActive = true
        tracesBox.heightAnchor.constraint(greaterThanOrEqualToConstant: 140).isActive = true
        pin(column, in: self)
        objective.setAccessibilityLabel("Objective chart")
        traces.setAccessibilityLabel("Parameter chart")
    }

    required init?(coder: NSCoder) { nil }

    override func update(_ state: OptimizerPaneState) {
        starts = max(1, state.spec.multistartCount)
        diagnosticsView.show(state.check?.errors ?? [])
    }

    func setControls(canRun: Bool, canStop: Bool) {
        runButton.isEnabled = canRun
        stopButton.isEnabled = canStop
    }

    /// Clears the charts at `job_started`.
    func reset(parameters: [String: Double], title: String) {
        objective.reset(keepSeries: true)
        traces.reset()
        rawTraces = [:]
        parameterStarts = parameters
        lastStep = 0
        finishedStatus = nil
        for name in parameters.keys.sorted() { traces.addSeries(name) }
        evaluations.value = "0"
        elapsed.value = StudioFormatting.missing
        best.value = StudioFormatting.missing
        violation.value = "0"
        violation.tint = Theme.success
        start.value = starts > 1 ? "1 / \(starts)" : "1"
        setStatus(title, detail: "Started", color: Theme.accent, pulsing: true)
    }

    func progress(step: Int, elapsed seconds: Double, metrics: [String: Any]) {
        lastStep = step
        let x = Double(step)
        let bestValue = StudioFormatting.double(metrics["best"])
        let current = StudioFormatting.double(metrics["fun"])
        objective.append(["best": bestValue, "current": current], x: x)
        if let params = metrics["params"] as? [String: Any] {
            for (name, value) in params {
                guard let y = StudioFormatting.double(value) else { continue }
                var series = rawTraces[name] ?? ([], [])
                series.x.append(x)
                series.y.append(y)
                rawTraces[name] = series
                traces.append(series: name, x: x, y: relative.state == .on ? relativeValue(name, y) : y)
            }
        }
        evaluations.value = String(step)
        elapsed.value = StudioFormatting.duration(seconds)
        best.value = StudioFormatting.number(bestValue, digits: 6)
        let violationValue = StudioFormatting.double(metrics["violation"]) ?? 0
        violation.value = StudioFormatting.number(violationValue, digits: 3)
        violation.tint = violationValue > 1e-6 ? Theme.amber : Theme.success
        if let index = (metrics["start"] as? NSNumber)?.intValue {
            start.value = starts > 1 ? "\(index + 1) / \(starts)" : String(index + 1)
        }
        detail.stringValue = "\(step) evaluations · \(StudioFormatting.duration(seconds))"
    }

    /// `job_finished`: status finished/stopped/failed and the summary.
    func finish(status jobStatus: String, summary: [String: Any], elapsed seconds: Double?) {
        let resultStatus = summary["status"] as? String ?? jobStatus
        finishedStatus = resultStatus
        if let nfev = (summary["nfev"] as? NSNumber)?.intValue {
            evaluations.value = String(nfev)
            lastStep = max(lastStep, nfev)
        }
        if let seconds = seconds ?? StudioFormatting.double(summary["elapsed"]) {
            elapsed.value = StudioFormatting.duration(seconds)
        }
        if summary["fun"] != nil { best.value = StudioFormatting.number(summary["fun"], digits: 6) }
        let message = summary["message"] as? String ?? ""
        switch resultStatus {
        case "converged", "finished":
            setStatus("Converged", detail: message.isEmpty ? "The solver met its tolerance" : message, color: Theme.success)
        case "stopped":
            setStatus("Stopped", detail: message.isEmpty ? "Stopped by the user; the best point so far is kept" : message,
                      color: Theme.amber)
        case "max_iter":
            setStatus("Iteration limit reached", detail: message, color: Theme.amber)
        default:
            setStatus("Failed", detail: message.isEmpty ? "The run did not finish" : message, color: Theme.danger)
        }
    }

    func setStatus(_ text: String, detail: String = "", color: NSColor, pulsing: Bool = false) {
        status.stringValue = text
        self.detail.stringValue = detail
        self.detail.toolTip = detail.isEmpty ? nil : detail
        statusIcon.color = color
        statusIcon.pulsing = pulsing
    }

    var statusText: String { status.stringValue }

    /// Replaces the live objective curve with the report history when the run was too fast for many events.
    func showHistory(_ history: [[String: Any]]) {
        guard history.count > objective.points(of: "best").x.count else { return }
        let steps = history.map { StudioFormatting.double($0["step"]) ?? .nan }
        objective.setSeries("best", x: steps, y: history.map { StudioFormatting.double($0["best"]) }, color: Theme.accent)
        objective.setSeries("current", x: steps, y: history.map { StudioFormatting.double($0["fun"]) },
                            color: Theme.muted.withAlphaComponent(0.6))
    }

    private func relativeValue(_ name: String, _ value: Double) -> Double {
        guard let base = parameterStarts[name], base != 0 else { return value }
        return value / base
    }

    @objc private func runClicked() { onRun?() }
    @objc private func stopClicked() { onStop?() }

    @objc private func logChanged() { objective.logY = logY.state == .on }

    @objc private func relativeChanged() {
        for (name, series) in rawTraces {
            let values = relative.state == .on ? series.y.map { relativeValue(name, $0) } : series.y
            traces.setSeries(name, x: series.x, y: values)
        }
        traces.yLabel = relative.state == .on ? "Value / start" : ""
    }
}
