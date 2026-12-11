import AppKit

// Shared foundation of Optimizer Studio and Network Lab (STUDIO.md, "Desktop"): the host protocol the tool
// windows use to talk to the IDE, job event routing, and reusable views in the Kalkyl Studio look.

// MARK: - Host protocol

/// Session state as seen by a tool window (enables Run, Stop, Save).
struct StudioSessionState: Equatable {
    var ready = false
    /// A script, console command or job holds the session.
    var busy = false
    var debugging = false
    /// A GUI builder app window is open.
    var appRunning = false
    /// The running job (`job_started` … `job_finished`), if any.
    var jobTag: String?
    var jobTitle: String?
    var jobRunning = false

    /// A tool may start a script now.
    var canRun: Bool { ready && !busy && !debugging && !appRunning }
}

/// Progress of the running job, as the status bar shows it.
struct StudioJobInfo {
    var id: Int
    var kind: String
    var title: String
    var tag: String?
    var total: Int?
    var step = 0
    var elapsed = 0.0
    var metrics: [String: Any] = [:]

    init(started frame: [String: Any]) {
        id = frame["job"] as? Int ?? 0
        kind = frame["kind"] as? String ?? ""
        title = frame["title"] as? String ?? "Job"
        tag = frame["tag"] as? String
        total = frame["total"] as? Int
    }

    mutating func update(progress frame: [String: Any]) {
        step = frame["step"] as? Int ?? step
        if let value = frame["total"] as? Int { total = value }
        elapsed = StudioFormatting.double(frame["elapsed"]) ?? elapsed
        metrics = frame["metrics"] as? [String: Any] ?? metrics
    }
}

/// A change a tool window may want to follow.
enum StudioChange {
    case variables([WorkspaceVariable])
    case session(StudioSessionState)
    case directory(URL)
}

/// Keeps a `studioObserve` registration alive; the handler is removed on `invalidate()` or deinit.
final class StudioObservation {
    private var cancel: (() -> Void)?

    init(cancel: @escaping () -> Void) { self.cancel = cancel }

    func invalidate() {
        cancel?()
        cancel = nil
    }

    deinit { cancel?() }
}

extension Notification.Name {
    /// Posted by the IDE (object: the host) after the workspace variables changed; userInfo["variables"].
    static let studioVariablesChanged = Notification.Name("PyKalkyl.studioVariablesChanged")
    /// Posted by the IDE (object: the host) after the session state changed; userInfo["state"].
    static let studioSessionChanged = Notification.Name("PyKalkyl.studioSessionChanged")
}

/// What Optimizer Studio and Network Lab need from the IDE window. All calls and callbacks run on the main queue.
protocol StudioHost: AnyObject {
    /// Sends a worker request (`optim_*`, `nn_*`, `job_status`, `snapshot`, …). Fails at once when Python is not
    /// ready. While a job runs the worker accepts only its job methods (STUDIO.md, "Jobs").
    func studioRequest(_ method: String, _ params: [String: Any], completion: @escaping WorkerClient.Reply)
    /// The session's working directory (where new tool files go by default).
    var studioDirectory: URL { get }
    /// Workspace variables from the last snapshot (name, type, shape, preview).
    var studioVariables: [WorkspaceVariable] { get }
    var studioSession: StudioSessionState { get }
    /// The running job, if any.
    var studioJob: StudioJobInfo? { get }
    /// Calls `handler` on every change of variables, session state or directory until the observation ends.
    func studioObserve(_ handler: @escaping (StudioChange) -> Void) -> StudioObservation
    /// Shows a generated script in an editor tab: an open tab gets `text` (or the file's content when nil)
    /// and is marked saved; otherwise the file is opened (and written first when `text` differs from it).
    /// `reveal` selects the tab and brings the IDE window to the front.
    @discardableResult func studioShowScript(_ url: URL, text: String?, reveal: Bool) -> EditorTab?
    /// Executes a saved script file like Run does (console output, busy state, snapshot and figures).
    /// Returns false (and does not call `completion`) when the session cannot run it now.
    @discardableResult func studioRunScript(_ url: URL, completion: @escaping WorkerClient.Reply) -> Bool
    /// Asks the running job to stop (`job_stop`); the job then ends with `job_finished` status `stopped`.
    func studioStop(completion: ((Error?) -> Void)?)
    /// Writes a message to the console (e.g. "Saved decay_problem.py").
    func studioLog(_ text: String, isError: Bool)
    /// A tool window closed; the IDE forgets it.
    func studioClosed(_ window: NSWindowController)
}

/// A window that follows `job_*` events whose `tag` equals its `studioTag` (the spec name).
protocol StudioJobListener: AnyObject {
    var studioTag: String { get }
    /// `name` is `job_started`, `job_progress` or `job_finished`; `frame` is the event message. When Python
    /// stops during a job the IDE sends a synthetic `job_finished` with status `failed` and summary `message`.
    func studioJobEvent(_ name: String, _ frame: [String: Any])
}

// MARK: - Formatting

enum StudioFormatting {
    static let missing = "—"

    /// A JSON number as Double; nil for null, NaN-free strings, booleans and non-numbers.
    static func double(_ value: Any?) -> Double? {
        guard let value, !(value is NSNull) else { return nil }
        if let number = value as? NSNumber {
            if CFGetTypeID(number) == CFBooleanGetTypeID() { return nil }
            return number.doubleValue
        }
        if let text = value as? String { return Double(text.trimmingCharacters(in: .whitespaces)) }
        return nil
    }

    /// Number with `digits` significant digits; null, NaN and non-numbers give "—".
    static func number(_ value: Any?, digits: Int = 4) -> String {
        if let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() {
            return number.boolValue ? "true" : "false"
        }
        guard let double = double(value) else { return missing }
        return number(double, digits: digits)
    }

    static func number(_ value: Double, digits: Int = 4) -> String {
        if value.isNaN { return missing }
        if value.isInfinite { return value > 0 ? "∞" : "−∞" }
        if value == 0 { return "0" }
        if value == value.rounded(), abs(value) < 1e9 { return String(Int(value)) }
        return String(format: "%.\(max(1, digits))g", value)
    }

    /// Value in [0, 1] as percent ("93.4 %").
    static func percent(_ value: Any?, digits: Int = 1) -> String {
        guard let double = double(value), double.isFinite else { return missing }
        return String(format: "%.\(digits)f %%", double * 100)
    }

    /// Seconds as "0.42 s", "12.3 s", "4 min 05 s".
    static func duration(_ seconds: Any?) -> String {
        guard let value = double(seconds), value.isFinite, value >= 0 else { return missing }
        if value < 10 { return String(format: "%.2f s", value) }
        if value < 60 { return String(format: "%.1f s", value) }
        let total = Int(value.rounded())
        return total < 3600 ? String(format: "%d min %02d s", total / 60, total % 60)
            : String(format: "%d h %02d min", total / 3600, total % 3600 / 60)
    }

    static func shape(_ shape: [Int]) -> String {
        shape.isEmpty ? "Scalar" : shape.map(String.init).joined(separator: " × ")
    }

    /// Whether a workspace variable is plausibly numeric data (arrays, numbers, tables of numbers).
    static func isNumeric(_ variable: WorkspaceVariable) -> Bool {
        let type = variable.type.lowercased()
        if variable.preview.hasPrefix("<") && !type.contains("ndarray") { return false }
        let numeric = ["ndarray", "matrix", "float", "int", "complex", "bool", "number", "series", "dataframe",
                       "categorical", "list", "tuple"]
        return numeric.contains { type.contains($0) }
    }
}

// MARK: - Step sidebar

/// Vertical list of the tool's steps (Data → Model → … → Validation) with a status dot per step.
final class StepSidebarView: SurfaceView {
    enum Status { case none, ok, warning, error, running }

    struct Step {
        var id: String
        var title: String
        var symbol: String
        var subtitle: String?
        var status: Status = .none
        var enabled = true

        init(id: String, title: String, symbol: String, subtitle: String? = nil) {
            self.id = id
            self.title = title
            self.symbol = symbol
            self.subtitle = subtitle
        }
    }

    /// Called when the user picks a step (not for `select(_:)` calls).
    var onSelect: ((Int, Step) -> Void)?
    private(set) var steps: [Step]
    private(set) var selectedIndex = 0
    private let stack = NSStackView()

    init(steps: [Step], title: String? = nil) {
        self.steps = steps
        super.init(frame: .zero)
        fill = Theme.cardHeader
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 2
        stack.edgeInsets = NSEdgeInsets(top: 10, left: 8, bottom: 10, right: 8)
        var views: [NSView] = []
        if let title {
            let header = NSStackView(views: [Theme.caption(title)])
            header.edgeInsets = NSEdgeInsets(top: 0, left: 16, bottom: 0, right: 0)
            views.append(header)
        }
        let column = NSStackView(views: views + [stack])
        column.orientation = .vertical
        column.alignment = .leading
        column.spacing = 6
        column.edgeInsets = NSEdgeInsets(top: title == nil ? 0 : 12, left: 0, bottom: 0, right: 0)
        addSubview(column)
        column.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            column.topAnchor.constraint(equalTo: topAnchor),
            column.leadingAnchor.constraint(equalTo: leadingAnchor),
            column.trailingAnchor.constraint(equalTo: trailingAnchor),
            column.bottomAnchor.constraint(lessThanOrEqualTo: bottomAnchor),
            stack.widthAnchor.constraint(equalTo: column.widthAnchor),
            widthAnchor.constraint(greaterThanOrEqualToConstant: 170),
        ])
        setAccessibilityElement(true)
        setAccessibilityRole(.list)
        setAccessibilityLabel(title ?? "Steps")
        reload()
    }

    required init?(coder: NSCoder) { nil }

    func setSteps(_ steps: [Step]) {
        self.steps = steps
        selectedIndex = min(selectedIndex, max(steps.count - 1, 0))
        reload()
    }

    /// Selects a step; `notify` also calls `onSelect`.
    func select(_ index: Int, notify: Bool = false) {
        guard steps.indices.contains(index) else { return }
        selectedIndex = index
        reload()
        if notify { onSelect?(index, steps[index]) }
    }

    func select(id: String, notify: Bool = false) {
        if let index = steps.firstIndex(where: { $0.id == id }) { select(index, notify: notify) }
    }

    var selectedStep: Step? { steps.indices.contains(selectedIndex) ? steps[selectedIndex] : nil }

    func setStatus(_ status: Status, for id: String) { update(id) { $0.status = status } }
    func setEnabled(_ enabled: Bool, for id: String) { update(id) { $0.enabled = enabled } }
    func setSubtitle(_ subtitle: String?, for id: String) { update(id) { $0.subtitle = subtitle } }

    private func update(_ id: String, _ change: (inout Step) -> Void) {
        guard let index = steps.firstIndex(where: { $0.id == id }) else { return }
        change(&steps[index])
        reload()
    }

    private func reload() {
        stack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        for (index, step) in steps.enumerated() {
            let row = StepRow(step: step, number: index + 1, selected: index == selectedIndex)
            row.onPress = { [weak self] in
                guard let self, self.steps[index].enabled else { return }
                self.select(index, notify: true)
            }
            stack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -16).isActive = true
        }
    }

    override var acceptsFirstResponder: Bool { true }

    override func keyDown(with event: NSEvent) {
        let delta: Int
        switch event.keyCode {
        case 125: delta = 1   // down arrow
        case 126: delta = -1  // up arrow
        default: return super.keyDown(with: event)
        }
        var index = selectedIndex + delta
        while steps.indices.contains(index) && !steps[index].enabled { index += delta }
        if steps.indices.contains(index) { select(index, notify: true) }
    }
}

private final class StepRow: SurfaceView {
    var onPress: (() -> Void)?
    private let selected: Bool
    private let enabled: Bool
    private var hovering = false { didSet { updateFill() } }

    init(step: StepSidebarView.Step, number: Int, selected: Bool) {
        self.selected = selected
        enabled = step.enabled
        super.init(frame: .zero)
        radius = 7
        let icon = NSImageView(image: NSImage(systemSymbolName: step.symbol, accessibilityDescription: nil)
                               ?? NSImage(systemSymbolName: "circle", accessibilityDescription: nil)!)
        icon.symbolConfiguration = .init(pointSize: 13, weight: .medium)
        icon.contentTintColor = selected ? Theme.accent : Theme.muted
        icon.widthAnchor.constraint(equalToConstant: 20).isActive = true
        let title = NSTextField(labelWithString: step.title)
        title.font = .systemFont(ofSize: 12.5, weight: selected ? .semibold : .regular)
        title.textColor = selected ? .labelColor : .secondaryLabelColor
        title.lineBreakMode = .byTruncatingTail
        var texts: [NSView] = [title]
        if let subtitle = step.subtitle, !subtitle.isEmpty {
            let detail = NSTextField(labelWithString: subtitle)
            detail.font = .systemFont(ofSize: 10.5)
            detail.textColor = Theme.muted
            detail.lineBreakMode = .byTruncatingTail
            texts.append(detail)
        }
        let labels = NSStackView(views: texts)
        labels.orientation = .vertical
        labels.alignment = .leading
        labels.spacing = 1
        labels.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let dot = StatusDot()
        switch step.status {
        case .none: dot.isHidden = true
        case .ok: dot.color = Theme.success
        case .warning: dot.color = Theme.amber
        case .error: dot.color = Theme.danger
        case .running: dot.color = Theme.accent
        }
        dot.setContentHuggingPriority(.required, for: .horizontal)
        let spacer = NSView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        let row = NSStackView(views: [icon, labels, spacer, dot])
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 8
        row.detachesHiddenViews = false
        addSubview(row)
        row.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            row.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            row.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -10),
            row.topAnchor.constraint(equalTo: topAnchor, constant: 6),
            row.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -6),
            heightAnchor.constraint(greaterThanOrEqualToConstant: 32),
        ])
        dot.pulsing = step.status == .running
        alphaValue = enabled ? 1 : 0.45
        toolTip = step.subtitle.map { "\(step.title) – \($0)" } ?? step.title
        setAccessibilityElement(true)
        setAccessibilityRole(.radioButton)
        let state: String
        switch step.status {
        case .none: state = ""
        case .ok: state = ", done"
        case .warning: state = ", needs attention"
        case .error: state = ", has errors"
        case .running: state = ", running"
        }
        setAccessibilityLabel("Step \(number): \(step.title)\(state)")
        setAccessibilityValue(selected)
        setAccessibilityEnabled(enabled)
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseEnteredAndExited, .activeInActiveApp, .inVisibleRect],
                                       owner: self, userInfo: nil))
        updateFill()
    }

    required init?(coder: NSCoder) { nil }

    private func updateFill() {
        fill = selected ? Theme.accentSoft : (hovering && enabled ? Theme.cardBorder : .clear)
    }

    override func mouseEntered(with event: NSEvent) { hovering = true }
    override func mouseExited(with event: NSEvent) { hovering = false }
    override func mouseDown(with event: NSEvent) { if enabled { onPress?() } }
    override func accessibilityPerformPress() -> Bool { if enabled { onPress?() }; return enabled }
}

// MARK: - Property form

/// Form built from a property schema (`{name, kind, default, label, choices?, min?, max?, help?}` with kind
/// `int`, `float`, `bool`, `choice`, `text` or `shape`). Used for layer masks and solver options.
final class PropertyForm: NSView, NSTextFieldDelegate {
    enum Kind: String { case int, float, bool, choice, text, shape }

    struct Property {
        let name: String
        let kind: Kind
        let label: String
        let defaultValue: Any?
        let choices: [Any]
        let min: Double?
        let max: Double?
        let help: String?

        init?(_ entry: [String: Any]) {
            guard let name = entry["name"] as? String else { return nil }
            self.name = name
            kind = Kind(rawValue: entry["kind"] as? String ?? "text") ?? .text
            label = entry["label"] as? String ?? name
            defaultValue = entry["default"]
            choices = entry["choices"] as? [Any] ?? []
            min = StudioFormatting.double(entry["min"])
            max = StudioFormatting.double(entry["max"])
            help = (entry["help"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        }

        /// Whether an empty field means null (the default is null).
        var nullable: Bool { defaultValue == nil || defaultValue is NSNull }
    }

    /// Called with the property name and its new value (Int, Double, Bool, String, [Int] or NSNull).
    var onChange: ((String, Any) -> Void)?
    private(set) var schema: [Property] = []
    private(set) var values: [String: Any] = [:]
    /// Properties whose field holds an invalid entry, with the reason.
    private(set) var invalid: [String: String] = [:]
    var isEnabled = true { didSet { controls.values.forEach { $0.isEnabled = isEnabled } } }
    var labelWidth: CGFloat = 120 { didSet { rebuild(schema: rawSchema, values: values) } }
    private var rawSchema: [[String: Any]] = []
    private var controls: [String: NSControl] = [:]
    private var steppers: [String: NSStepper] = [:]
    private var names: [ObjectIdentifier: String] = [:]
    private let grid = NSGridView()
    private let empty = NSTextField(labelWithString: "No properties")

    init(schema: [[String: Any]] = [], values: [String: Any] = [:]) {
        super.init(frame: .zero)
        grid.rowSpacing = 8
        grid.columnSpacing = 10
        grid.yPlacement = .center
        addSubview(grid)
        grid.translatesAutoresizingMaskIntoConstraints = false
        // Rows keep their natural height; extra space stays below the form.
        NSLayoutConstraint.activate([
            grid.topAnchor.constraint(equalTo: topAnchor),
            grid.leadingAnchor.constraint(equalTo: leadingAnchor),
            grid.trailingAnchor.constraint(equalTo: trailingAnchor),
            grid.bottomAnchor.constraint(lessThanOrEqualTo: bottomAnchor),
        ])
        empty.font = .systemFont(ofSize: 11.5)
        empty.textColor = Theme.muted
        rebuild(schema: schema, values: values)
    }

    required init?(coder: NSCoder) { nil }

    /// Replaces the schema; values missing from `values` take their defaults.
    func rebuild(schema: [[String: Any]], values: [String: Any]) {
        rawSchema = schema
        self.schema = schema.compactMap(Property.init)
        self.values = [:]
        invalid = [:]
        controls = [:]
        steppers = [:]
        names = [:]
        // NSGridView.removeRow keeps the row's views as subviews, so remove them explicitly.
        while grid.numberOfRows > 0 { grid.removeRow(at: 0) }
        grid.subviews.forEach { $0.removeFromSuperview() }
        empty.removeFromSuperview()
        if self.schema.isEmpty {
            grid.addRow(with: [empty])
            return
        }
        for property in self.schema {
            let value = values[property.name] ?? property.defaultValue ?? NSNull()
            self.values[property.name] = value
            let label = NSTextField(labelWithString: property.label)
            label.font = .systemFont(ofSize: 11.5)
            label.textColor = .secondaryLabelColor
            label.alignment = .right
            label.lineBreakMode = .byTruncatingTail
            label.toolTip = property.help
            let control = makeControl(property, value: value)
            control.toolTip = property.help
            control.isEnabled = isEnabled
            control.setAccessibilityLabel(property.label)
            controls[property.name] = control
            names[ObjectIdentifier(control)] = property.name
            var cell: NSView = control
            if let stepper = steppers[property.name] {
                let pair = NSStackView(views: [control, stepper])
                pair.spacing = 4
                cell = pair
            }
            grid.addRow(with: [label, cell])
        }
        grid.column(at: 0).width = labelWidth
        grid.column(at: 0).xPlacement = .trailing
        grid.column(at: 1).xPlacement = .fill
    }

    /// Shows new values without rebuilding (unknown names are ignored).
    func setValues(_ values: [String: Any]) {
        for (name, value) in values {
            guard let property = schema.first(where: { $0.name == name }), let control = controls[name] else { continue }
            self.values[name] = value
            invalid[name] = nil
            show(value, of: property, in: control)
        }
    }

    private func makeControl(_ property: Property, value: Any) -> NSControl {
        switch property.kind {
        case .bool:
            let box = NSButton(checkboxWithTitle: "", target: self, action: #selector(toggled(_:)))
            box.state = (value as? Bool ?? false) ? .on : .off
            return box
        case .choice:
            let popup = NSPopUpButton(frame: .zero, pullsDown: false)
            popup.controlSize = .small
            popup.font = .systemFont(ofSize: 11.5)
            popup.addItems(withTitles: property.choices.map { Self.text($0) })
            popup.target = self
            popup.action = #selector(chose(_:))
            show(value, of: property, in: popup)
            return popup
        default:
            let field = NSTextField(string: "")
            field.font = property.kind == .text ? .systemFont(ofSize: 12) : .monospacedDigitSystemFont(ofSize: 12, weight: .regular)
            field.controlSize = .small
            field.delegate = self
            field.placeholderString = property.nullable ? "none" : (property.kind == .shape ? "e.g. 20, 3" : nil)
            field.widthAnchor.constraint(greaterThanOrEqualToConstant: 90).isActive = true
            show(value, of: property, in: field)
            if property.kind == .int {
                let stepper = NSStepper()
                stepper.controlSize = .small
                stepper.minValue = property.min ?? -1e9
                stepper.maxValue = property.max ?? 1e9
                stepper.increment = 1
                stepper.valueWraps = false
                stepper.doubleValue = StudioFormatting.double(value) ?? 0
                stepper.target = self
                stepper.action = #selector(stepped(_:))
                stepper.toolTip = property.help
                steppers[property.name] = stepper
                names[ObjectIdentifier(stepper)] = property.name
            }
            return field
        }
    }

    private func show(_ value: Any, of property: Property, in control: NSControl) {
        switch control {
        case let box as NSButton where property.kind == .bool:
            box.state = (value as? Bool ?? false) ? .on : .off
        case let popup as NSPopUpButton:
            let title = Self.text(value)
            if popup.itemTitles.contains(title) { popup.selectItem(withTitle: title) }
        case let field as NSTextField:
            switch property.kind {
            case .shape: field.stringValue = (value as? [Any] ?? []).map { Self.text($0) }.joined(separator: ", ")
            case .text: field.stringValue = value is NSNull ? "" : Self.text(value)
            default: field.stringValue = value is NSNull ? "" : StudioFormatting.number(value, digits: 8)
            }
            field.textColor = .controlTextColor
            field.toolTip = property.help
            if let stepper = steppers[property.name] { stepper.doubleValue = StudioFormatting.double(value) ?? 0 }
        default: break
        }
    }

    private static func text(_ value: Any) -> String {
        if let string = value as? String { return string }
        if value is NSNull { return "none" }
        return StudioFormatting.number(value, digits: 8)
    }

    /// Parses a field; nil plus a reason when invalid.
    private func parse(_ text: String, as property: Property) -> (Any?, String?) {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty && property.kind != .text {
            if property.kind == .shape { return ([Int](), nil) }
            if property.nullable { return (NSNull(), nil) }
            return (nil, "\(property.label) needs a value")
        }
        func checkRange(_ number: Double) -> String? {
            if let min = property.min, number < min { return "\(property.label) must be at least \(StudioFormatting.number(min))" }
            if let max = property.max, number > max { return "\(property.label) must be at most \(StudioFormatting.number(max))" }
            return nil
        }
        switch property.kind {
        case .int:
            guard let number = Int(trimmed) else { return (nil, "\(property.label) must be a whole number") }
            if let reason = checkRange(Double(number)) { return (nil, reason) }
            return (number, nil)
        case .float:
            guard let number = Double(trimmed.replacingOccurrences(of: "−", with: "-")), number.isFinite else {
                return (nil, "\(property.label) must be a number")
            }
            if let reason = checkRange(number) { return (nil, reason) }
            return (number, nil)
        case .shape:
            let parts = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: "()[] "))
                .split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
            let numbers = parts.compactMap { Int($0) }
            guard numbers.count == parts.count, numbers.allSatisfy({ $0 > 0 || $0 == -1 }) else {
                return (nil, "\(property.label) must be a list of positive whole numbers, e.g. 20, 3")
            }
            return (numbers, nil)
        default:
            return (text, nil)
        }
    }

    private func commit(_ name: String, _ value: Any) {
        values[name] = value
        invalid[name] = nil
        onChange?(name, value)
    }

    private func commitField(_ field: NSTextField) {
        guard let name = names[ObjectIdentifier(field)], let property = schema.first(where: { $0.name == name }) else { return }
        let (value, reason) = parse(field.stringValue, as: property)
        if let reason {
            invalid[name] = reason
            field.textColor = Theme.danger
            field.toolTip = reason
            return
        }
        field.textColor = .controlTextColor
        field.toolTip = property.help
        if let value {
            if let stepper = steppers[name] { stepper.doubleValue = StudioFormatting.double(value) ?? stepper.doubleValue }
            commit(name, value)
        }
    }

    func controlTextDidEndEditing(_ notification: Notification) {
        if let field = notification.object as? NSTextField { commitField(field) }
    }

    func controlTextDidChange(_ notification: Notification) {
        // Live feedback: mark invalid entries while typing, commit on end of editing.
        guard let field = notification.object as? NSTextField, let name = names[ObjectIdentifier(field)],
              let property = schema.first(where: { $0.name == name }) else { return }
        let (_, reason) = parse(field.stringValue, as: property)
        field.textColor = reason == nil ? .controlTextColor : Theme.danger
    }

    @objc private func toggled(_ sender: NSButton) {
        if let name = names[ObjectIdentifier(sender)] { commit(name, sender.state == .on) }
    }

    @objc private func chose(_ sender: NSPopUpButton) {
        guard let name = names[ObjectIdentifier(sender)], let property = schema.first(where: { $0.name == name }),
              property.choices.indices.contains(sender.indexOfSelectedItem) else { return }
        commit(name, property.choices[sender.indexOfSelectedItem])
    }

    @objc private func stepped(_ sender: NSStepper) {
        guard let name = names[ObjectIdentifier(sender)], let field = controls[name] as? NSTextField else { return }
        field.stringValue = String(Int(sender.doubleValue))
        commitField(field)
    }
}

// MARK: - Workspace variable picker

/// Table of workspace variables with check boxes (several) or radio buttons (one), showing size and type.
final class WorkspaceVariablePicker: NSView, NSTableViewDataSource, NSTableViewDelegate {
    enum Mode { case multiple, single }

    var mode: Mode { didSet { table.reloadData() } }
    /// Shows only variables that look numeric (`StudioFormatting.isNumeric`), unless `filter` is set.
    var numericOnly: Bool { didSet { applyFilter() } }
    /// Custom filter; overrides `numericOnly`.
    var filter: ((WorkspaceVariable) -> Bool)? { didSet { applyFilter() } }
    /// Called with the selected names (in selection order) after the user changes the selection.
    var onChange: (([String]) -> Void)?
    private(set) var selection: [String] = []
    private(set) var variables: [WorkspaceVariable] = []
    private var shown: [WorkspaceVariable] = []
    private let table = NSTableView()
    private let placeholder = NSTextField(labelWithString: "No matching variables in the workspace")

    init(mode: Mode = .multiple, numericOnly: Bool = true) {
        self.mode = mode
        self.numericOnly = numericOnly
        super.init(frame: .zero)
        for (id, title, width) in [("pick", "", 26.0), ("name", "Name", 130.0), ("size", "Size", 90.0), ("type", "Type", 80.0)] {
            let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier(id))
            column.title = title
            column.width = width
            column.minWidth = id == "pick" ? 26 : 50
            if id == "pick" { column.maxWidth = 26 }
            table.addTableColumn(column)
        }
        table.dataSource = self
        table.delegate = self
        table.rowHeight = 22
        table.style = .inset
        table.usesAlternatingRowBackgroundColors = false
        table.backgroundColor = .clear
        table.allowsEmptySelection = true
        table.target = self
        table.doubleAction = #selector(doubleClicked)
        table.setAccessibilityLabel("Workspace variables")
        let scroll = scrolling(table)
        scroll.drawsBackground = false
        pin(scroll, in: self)
        placeholder.font = .systemFont(ofSize: 11.5)
        placeholder.textColor = Theme.muted
        addSubview(placeholder)
        placeholder.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            placeholder.centerXAnchor.constraint(equalTo: centerXAnchor),
            placeholder.centerYAnchor.constraint(equalTo: centerYAnchor),
        ])
    }

    required init?(coder: NSCoder) { nil }

    /// New workspace contents; selected names that disappeared stay selected (shown as missing by the tool).
    func update(_ variables: [WorkspaceVariable]) {
        guard variables != self.variables else { return }
        self.variables = variables
        applyFilter()
    }

    func setSelection(_ names: [String]) {
        selection = mode == .single ? Array(names.prefix(1)) : names
        table.reloadData()
    }

    private func applyFilter() {
        let test = filter ?? { [numericOnly] in !numericOnly || StudioFormatting.isNumeric($0) }
        shown = variables.filter(test)
        placeholder.isHidden = !shown.isEmpty
        table.reloadData()
    }

    func numberOfRows(in tableView: NSTableView) -> Int { shown.count }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        let variable = shown[row]
        switch tableColumn?.identifier.rawValue {
        case "pick":
            let picked = selection.contains(variable.name)
            let button = mode == .single
                ? NSButton(radioButtonWithTitle: "", target: self, action: #selector(toggle(_:)))
                : NSButton(checkboxWithTitle: "", target: self, action: #selector(toggle(_:)))
            button.state = picked ? .on : .off
            button.tag = row
            button.setAccessibilityLabel("Use \(variable.name)")
            return button
        case "name":
            return label(variable.name, font: .monospacedSystemFont(ofSize: 11.5, weight: .medium), color: .labelColor)
        case "size":
            return label(variable.sizeLabel, font: .monospacedDigitSystemFont(ofSize: 11, weight: .regular), color: Theme.muted)
        default:
            return label(variable.type, font: .systemFont(ofSize: 11), color: Theme.muted)
        }
    }

    private func label(_ text: String, font: NSFont, color: NSColor) -> NSView {
        let field = NSTextField(labelWithString: text)
        field.font = font
        field.textColor = color
        field.lineBreakMode = .byTruncatingTail
        return field
    }

    @objc private func toggle(_ sender: NSButton) {
        guard shown.indices.contains(sender.tag) else { return }
        flip(shown[sender.tag].name)
    }

    @objc private func doubleClicked() {
        let row = table.clickedRow
        if shown.indices.contains(row) { flip(shown[row].name) }
    }

    private func flip(_ name: String) {
        if mode == .single {
            selection = [name]
        } else if let index = selection.firstIndex(of: name) {
            selection.remove(at: index)
        } else {
            selection.append(name)
        }
        table.reloadData()
        onChange?(selection)
    }
}

// MARK: - Metric card

/// Small card with a caption, a large value and a subtitle (e.g. "R²  0.987  validation").
final class MetricCard: SurfaceView {
    var title: String { get { titleLabel.stringValue } set { titleLabel.stringValue = newValue.uppercased() } }
    var value: String { get { valueLabel.stringValue } set { valueLabel.stringValue = newValue; updateAccessibility() } }
    var subtitle: String {
        get { subtitleLabel.stringValue }
        set { subtitleLabel.stringValue = newValue; subtitleLabel.isHidden = newValue.isEmpty; updateAccessibility() }
    }
    var tint: NSColor { didSet { bar.fill = tint; valueLabel.textColor = tint } }
    private let titleLabel = NSTextField(labelWithString: "")
    private let valueLabel = NSTextField(labelWithString: "")
    private let subtitleLabel = NSTextField(labelWithString: "")
    private let bar = SurfaceView()

    init(title: String, value: String = StudioFormatting.missing, subtitle: String = "", tint: NSColor = Theme.accent) {
        self.tint = tint
        super.init(frame: .zero)
        fill = Theme.card
        border = Theme.cardBorder
        radius = 10
        titleLabel.font = .systemFont(ofSize: 10, weight: .bold)
        titleLabel.textColor = Theme.muted
        valueLabel.font = .monospacedDigitSystemFont(ofSize: 21, weight: .semibold)
        valueLabel.textColor = tint
        valueLabel.lineBreakMode = .byTruncatingTail
        subtitleLabel.font = .systemFont(ofSize: 10.5)
        subtitleLabel.textColor = Theme.muted
        subtitleLabel.lineBreakMode = .byTruncatingTail
        bar.fill = tint
        bar.radius = 1.5
        let column = NSStackView(views: [titleLabel, valueLabel, subtitleLabel])
        column.orientation = .vertical
        column.alignment = .leading
        column.spacing = 2
        addSubview(bar)
        addSubview(column)
        bar.translatesAutoresizingMaskIntoConstraints = false
        column.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            bar.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            bar.topAnchor.constraint(equalTo: topAnchor, constant: 10),
            bar.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -10),
            bar.widthAnchor.constraint(equalToConstant: 3),
            column.leadingAnchor.constraint(equalTo: bar.trailingAnchor, constant: 9),
            column.trailingAnchor.constraint(lessThanOrEqualTo: trailingAnchor, constant: -10),
            column.centerYAnchor.constraint(equalTo: centerYAnchor),
            column.topAnchor.constraint(greaterThanOrEqualTo: topAnchor, constant: 8),
            widthAnchor.constraint(greaterThanOrEqualToConstant: 110),
        ])
        self.title = title
        self.value = value
        self.subtitle = subtitle
        setAccessibilityElement(true)
        setAccessibilityRole(.group)
    }

    required init?(coder: NSCoder) { nil }

    private func updateAccessibility() {
        setAccessibilityLabel("\(titleLabel.stringValue.capitalized): \(valueLabel.stringValue) \(subtitleLabel.stringValue)")
    }
}

// MARK: - Metrics table

/// Read-only table from rows of strings with headers; numbers are right aligned; ⌘C copies tab-separated text.
final class MetricsTableView: NSView, NSTableViewDataSource, NSTableViewDelegate {
    private(set) var headers: [String] = []
    private(set) var rows: [[String]] = []
    /// Optional text colour per cell (row, column), e.g. to mark active constraints.
    var cellTint: ((Int, Int) -> NSColor?)? { didSet { table.reloadData() } }
    private let table = CopyingTableView()

    init(headers: [String] = []) {
        super.init(frame: .zero)
        table.dataSource = self
        table.delegate = self
        table.rowHeight = 20
        table.style = .inset
        table.usesAlternatingRowBackgroundColors = true
        table.allowsMultipleSelection = true
        table.columnAutoresizingStyle = .uniformColumnAutoresizingStyle
        table.onCopy = { [weak self] in self?.copySelection() }
        let menu = NSMenu()
        menu.addItem(NSMenuItem(title: "Copy", action: #selector(copySelectionAction), keyEquivalent: ""))
        menu.addItem(NSMenuItem(title: "Copy All", action: #selector(copyAllAction), keyEquivalent: ""))
        menu.items.forEach { $0.target = self }
        table.menu = menu
        let scroll = scrolling(table, horizontal: true)
        pin(scroll, in: self)
        setRows([], headers: headers)
    }

    required init?(coder: NSCoder) { nil }

    var accessibilityName: String {
        get { table.accessibilityLabel() ?? "" }
        set { table.setAccessibilityLabel(newValue) }
    }

    func setRows(_ rows: [[String]], headers: [String]? = nil) {
        if let headers, headers != self.headers {
            self.headers = headers
            table.tableColumns.forEach(table.removeTableColumn)
            for (index, title) in headers.enumerated() {
                let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier(String(index)))
                column.title = title
                column.minWidth = 40
                column.width = index == 0 ? 130 : 86
                table.addTableColumn(column)
            }
        }
        self.rows = rows
        table.reloadData()
    }

    /// Tab-separated text of all rows with the header line.
    var tabSeparatedText: String { text(for: IndexSet(rows.indices)) }

    func numberOfRows(in tableView: NSTableView) -> Int { rows.count }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        guard let id = tableColumn.flatMap({ Int($0.identifier.rawValue) }) else { return nil }
        let text = rows[row].indices.contains(id) ? rows[row][id] : ""
        let field = NSTextField(labelWithString: text)
        let numeric = id > 0 && Self.looksNumeric(text)
        field.font = numeric ? .monospacedDigitSystemFont(ofSize: 11.5, weight: .regular) : .systemFont(ofSize: 11.5)
        field.alignment = numeric ? .right : .left
        field.lineBreakMode = .byTruncatingTail
        field.textColor = cellTint?(row, id) ?? (text == StudioFormatting.missing ? Theme.muted : .labelColor)
        field.toolTip = text.count > 14 ? text : nil
        return field
    }

    private static func looksNumeric(_ text: String) -> Bool {
        guard let first = text.unicodeScalars.first else { return false }
        return CharacterSet.decimalDigits.contains(first) || "-−+.∞—".unicodeScalars.contains(first)
    }

    private func text(for rows: IndexSet) -> String {
        var lines = [headers.joined(separator: "\t")]
        for row in rows where self.rows.indices.contains(row) { lines.append(self.rows[row].joined(separator: "\t")) }
        return lines.joined(separator: "\n") + "\n"
    }

    private func copySelection() {
        let selected = table.selectedRowIndexes.isEmpty ? IndexSet(rows.indices) : table.selectedRowIndexes
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text(for: selected), forType: .string)
    }

    @objc private func copySelectionAction() { copySelection() }

    @objc private func copyAllAction() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(tabSeparatedText, forType: .string)
    }
}

private final class CopyingTableView: NSTableView {
    var onCopy: (() -> Void)?

    @objc func copy(_ sender: Any?) { onCopy?() }

    override func validateUserInterfaceItem(_ item: any NSValidatedUserInterfaceItem) -> Bool {
        item.action == #selector(copy(_:)) ? numberOfRows > 0 : super.validateUserInterfaceItem(item)
    }
}

// MARK: - Toolbar row

/// Horizontal bar of buttons and labels above a pane (Run, Stop, Save, …).
final class StudioToolbarRow: SurfaceView {
    let stack = NSStackView()

    init(_ views: [NSView] = [], fill: NSColor? = Theme.cardHeader) {
        super.init(frame: .zero)
        self.fill = fill
        stack.orientation = .horizontal
        stack.alignment = .centerY
        stack.spacing = 8
        stack.edgeInsets = NSEdgeInsets(top: 6, left: 12, bottom: 6, right: 12)
        views.forEach(stack.addArrangedSubview)
        pin(stack, in: self)
        heightAnchor.constraint(greaterThanOrEqualToConstant: 38).isActive = true
    }

    required init?(coder: NSCoder) { nil }

    /// A push button with an SF Symbol; `prominent` tints it with the accent (the main action).
    static func button(_ title: String, symbol: String?, target: AnyObject?, action: Selector?,
                       prominent: Bool = false, tip: String? = nil) -> NSButton {
        let button = NSButton(title: title, target: target, action: action)
        button.bezelStyle = .rounded
        button.controlSize = .regular
        if let symbol, let image = NSImage(systemSymbolName: symbol, accessibilityDescription: title) {
            button.image = image
            button.imagePosition = title.isEmpty ? .imageOnly : .imageLeading
        }
        if prominent {
            button.bezelColor = Theme.accent
            button.keyEquivalent = ""
            button.hasDestructiveAction = false
        }
        button.toolTip = tip ?? title
        return button
    }

    /// A flexible gap that pushes the following views to the trailing edge.
    static func spacer() -> NSView {
        let view = NSView()
        view.setContentHuggingPriority(.init(1), for: .horizontal)
        view.setContentCompressionResistancePriority(.init(1), for: .horizontal)
        return view
    }
}
