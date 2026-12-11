import AppKit

// Network Lab panes: Data, Training and Progress (the Architecture and Validation panes have their own files).

/// What the panes need from the window controller.
protocol NetworkPaneHost: AnyObject {
    var network: NetworkDocument { get }
    var check: NetworkCheck? { get }
    var workspaceVariables: [WorkspaceVariable] { get }
    /// Applies an undoable change to the document (marks it edited and schedules a check).
    func edit(_ actionName: String, _ body: (NetworkDocument) -> Void)
    func stopTraining()
}

// MARK: - nn_check result

struct NetworkCheck {
    struct Diagnostic {
        let node: String?
        let path: String?
        let message: String

        /// Step the diagnostic belongs to: "data", "training" or "architecture".
        var step: String {
            let key = (path ?? message).lowercased()
            if node != nil { return "architecture" }
            if key.hasPrefix("data") || key.hasPrefix("task") { return "data" }
            if key.hasPrefix("training") { return "training" }
            return "architecture"
        }
    }

    var nodes: [String: NetworkNodeInfo] = [:]
    var totalParams = 0
    var flopsPerSample = 0.0
    var diagnostics: [Diagnostic] = []
    var data: [String: Any] = [:]

    init(_ result: [String: Any]) {
        for (id, entry) in result["nodes"] as? [String: Any] ?? [:] {
            if let entry = entry as? [String: Any] { nodes[id] = NetworkNodeInfo(entry) }
        }
        totalParams = result["total_params"] as? Int ?? Int(StudioFormatting.double(result["total_params"]) ?? 0)
        flopsPerSample = StudioFormatting.double(result["flops_per_sample"]) ?? 0
        diagnostics = (result["diagnostics"] as? [Any] ?? []).compactMap { item in
            if let text = item as? String { return Diagnostic(node: nil, path: nil, message: text) }
            guard let entry = item as? [String: Any], let message = entry["message"] as? String else { return nil }
            return Diagnostic(node: entry["node"] as? String, path: entry["path"] as? String, message: message)
        }
        data = result["data"] as? [String: Any] ?? [:]
    }

    var hasErrors: Bool { !diagnostics.isEmpty || nodes.values.contains { $0.error != nil } }

    func diagnostics(for step: String) -> [Diagnostic] { diagnostics.filter { $0.step == step } }

    /// Training samples (or all samples when the split is not known).
    var samples: Int? {
        if let count = data["samples"] as? Int { return count }
        if let split = data["samples"] as? [String: Any] {
            return (split["train"] as? Int) ?? split.values.compactMap { $0 as? Int }.reduce(0, +)
        }
        return nil
    }

    var classes: [String]? {
        (data["classes"] as? [Any])?.map { ($0 as? String) ?? StudioFormatting.number($0) }
    }

    static func flopsText(_ value: Double) -> String {
        let units: [(Double, String)] = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")]
        for (scale, unit) in units where value >= scale { return String(format: "%.1f %@", value / scale, unit) }
        return String(format: "%.0f", value)
    }

    /// Readable text of a value from `data` (shapes, name → shape maps, split counts).
    static func describe(_ value: Any?) -> String {
        switch value {
        case let shape as [Int]: return "(" + shape.map(String.init).joined(separator: ", ") + ")"
        case let variables as [[String: Any]] where variables.allSatisfy({ $0["name"] != nil }):
            return variables.map { "\($0["name"] ?? "") \(describe($0["shape"]))" }.joined(separator: ", ")
        case let list as [Any]: return list.map { describe($0) }.joined(separator: ", ")
        case let map as [String: Any]:
            return map.keys.sorted().map { "\($0) \(describe(map[$0]))" }.joined(separator: " · ")
        case let text as String: return text
        case nil, is NSNull: return StudioFormatting.missing
        default: return StudioFormatting.number(value)
        }
    }
}

// MARK: - Layout helpers

enum NetworkUI {
    /// Card with a caption and padded content.
    static func section(_ title: String, symbol: String, content: NSView, accessories: [NSView] = [],
                        padding: CGFloat = 12) -> CardView {
        let body = NSView()
        pin(content, in: body, inset: padding)
        return CardView(title: title, symbol: symbol, accessories: accessories, content: body)
    }

    /// Vertical scrolling column; arranged views fill the width.
    static func column(_ views: [NSView], spacing: CGFloat = 12, inset: CGFloat = 14) -> (NSScrollView, NSStackView) {
        let stack = NSStackView(views: views)
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = spacing
        stack.edgeInsets = NSEdgeInsets(top: inset, left: inset, bottom: inset, right: inset)
        let document = NetworkFlippedView()
        document.addSubview(stack)
        stack.translatesAutoresizingMaskIntoConstraints = false
        let scroll = scrolling(document)
        scroll.drawsBackground = false
        document.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            document.topAnchor.constraint(equalTo: scroll.contentView.topAnchor),
            document.leadingAnchor.constraint(equalTo: scroll.contentView.leadingAnchor),
            document.widthAnchor.constraint(equalTo: scroll.contentView.widthAnchor),
            stack.topAnchor.constraint(equalTo: document.topAnchor),
            stack.leadingAnchor.constraint(equalTo: document.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: document.trailingAnchor),
            stack.bottomAnchor.constraint(equalTo: document.bottomAnchor),
        ])
        for view in views { fill(view, in: stack) }
        return (scroll, stack)
    }

    static func fill(_ view: NSView, in stack: NSStackView) {
        view.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -(stack.edgeInsets.left + stack.edgeInsets.right))
            .isActive = true
    }

    /// Absorbs extra height at the end of a vertical stack.
    static func verticalSpacer() -> NSView {
        let view = NSView()
        view.setContentHuggingPriority(.init(1), for: .vertical)
        view.setContentCompressionResistancePriority(.init(1), for: .vertical)
        view.heightAnchor.constraint(greaterThanOrEqualToConstant: 0).isActive = true
        return view
    }

    static func label(_ text: String = "", size: CGFloat = 11.5, color: NSColor = Theme.muted, wrapping: Bool = true) -> NSTextField {
        let field = wrapping ? NSTextField(wrappingLabelWithString: text) : NSTextField(labelWithString: text)
        field.font = .systemFont(ofSize: size)
        field.textColor = color
        field.isSelectable = wrapping
        return field
    }

    static func row(_ views: [NSView], spacing: CGFloat = 12, equal: Bool = false) -> NSStackView {
        let row = NSStackView(views: views)
        row.orientation = .horizontal
        row.alignment = .top
        row.spacing = spacing
        row.distribution = equal ? .fillEqually : .fill
        return row
    }

    static func choice(_ name: String, _ label: String, _ choices: [String], _ value: String, help: String) -> [String: Any] {
        ["name": name, "kind": "choice", "label": label, "choices": choices, "default": value, "help": help]
    }

    static func int(_ name: String, _ label: String, _ value: Int, min: Int? = nil, max: Int? = nil, help: String) -> [String: Any] {
        var entry: [String: Any] = ["name": name, "kind": "int", "label": label, "default": value, "help": help]
        if let min { entry["min"] = min }
        if let max { entry["max"] = max }
        return entry
    }

    static func float(_ name: String, _ label: String, _ value: Any, min: Double? = nil, max: Double? = nil,
                      help: String) -> [String: Any] {
        var entry: [String: Any] = ["name": name, "kind": "float", "label": label, "default": value, "help": help]
        if let min { entry["min"] = min }
        if let max { entry["max"] = max }
        return entry
    }

    static func bool(_ name: String, _ label: String, _ value: Bool, help: String) -> [String: Any] {
        ["name": name, "kind": "bool", "label": label, "default": value, "help": help]
    }

    static func diagnosticsText(_ items: [NetworkCheck.Diagnostic]) -> String {
        items.map { "⚠︎ " + $0.message }.joined(separator: "\n")
    }
}

// MARK: - Form slot

/// Hosts a PropertyForm. A new schema gets a fresh form instead of `rebuild` (a rebuilt grid keeps the views
/// of its removed rows on screen); the same schema only updates the values.
final class NetworkFormSlot: NSView {
    var onChange: ((String, Any) -> Void)?
    private(set) var form = PropertyForm()
    private let labelWidth: CGFloat
    private var signature = ""

    init(labelWidth: CGFloat = 120) {
        self.labelWidth = labelWidth
        super.init(frame: .zero)
        form.labelWidth = labelWidth
        pin(form, in: self)
        // The form's grid is pinned only above its bottom; keep the slot as short as the rows.
        heightAnchor.constraint(equalToConstant: 0).withPriority(.init(200)).isActive = true
    }

    required init?(coder: NSCoder) { nil }

    func show(schema: [[String: Any]], values: [String: Any]) {
        let key = schema.map { entry in
            "\(entry["name"] ?? "")|\(entry["kind"] ?? "")|\((entry["choices"] as? [Any] ?? []).map { "\($0)" })"
        }.joined(separator: ";")
        if key == signature {
            var complete: [String: Any] = [:]
            for entry in schema {
                guard let name = entry["name"] as? String else { continue }
                complete[name] = values[name] ?? entry["default"] ?? NSNull()
            }
            form.setValues(complete)
            return
        }
        let fresh = PropertyForm()
        fresh.labelWidth = labelWidth
        fresh.rebuild(schema: schema, values: values)
        fresh.onChange = { [weak self] name, value in self?.onChange?(name, value) }
        form.removeFromSuperview()
        form = fresh
        pin(fresh, in: self)
        signature = key
    }
}

// MARK: - Data pane

final class NetworkDataPane: NSView {
    weak var host: NetworkPaneHost?
    let inputs = WorkspaceVariablePicker(mode: .multiple, numericOnly: true)
    let targets = WorkspaceVariablePicker(mode: .multiple, numericOnly: true)
    private let layoutForm = NetworkFormSlot(labelWidth: 118)
    private let splitForm = NetworkFormSlot(labelWidth: 118)
    private let normalizeForm = NetworkFormSlot(labelWidth: 118)
    private let summary = NetworkUI.label("", size: 12, color: .labelColor)
    private let problems = NetworkUI.label("", size: 11.5, color: Theme.danger)
    private let targetHint = NetworkUI.label("")

    init(host: NetworkPaneHost) {
        self.host = host
        super.init(frame: .zero)
        inputs.onChange = { [weak self] names in self?.host?.edit("Change Inputs") { $0.setValue(names, at: "data.inputs") } }
        targets.onChange = { [weak self] names in self?.host?.edit("Change Targets") { $0.setValue(names, at: "data.targets") } }
        inputs.setAccessibilityLabel("Input variables")
        targets.setAccessibilityLabel("Target variables")
        layoutForm.onChange = { [weak self] name, value in
            let path = ["length", "horizon", "stride", "mode"].contains(name) ? "data.window.\(name)" : "data.\(name)"
            self?.host?.edit("Change Layout") { $0.setValue(value, at: path) }
            if name == "layout" { self?.refresh() }
        }
        splitForm.onChange = { [weak self] name, value in
            let stored: Any = name == "method" && value as? String == "auto" ? NSNull() : value
            self?.host?.edit("Change Split") { $0.setValue(stored, at: "data.split.\(name)") }
        }
        normalizeForm.onChange = { [weak self] name, value in
            self?.host?.edit("Change Normalization") { $0.setValue(value, at: "data.normalize.\(name)") }
        }
        inputs.heightAnchor.constraint(equalToConstant: 190).isActive = true
        targets.heightAnchor.constraint(equalToConstant: 190).isActive = true
        let targetBox = NSStackView(views: [targets, targetHint])
        targetBox.orientation = .vertical
        targetBox.alignment = .leading
        targetBox.spacing = 6
        targets.widthAnchor.constraint(equalTo: targetBox.widthAnchor).isActive = true
        targetHint.widthAnchor.constraint(equalTo: targetBox.widthAnchor).isActive = true
        let left = NSStackView(views: [
            NetworkUI.section("Inputs", symbol: "arrow.down.to.line", content: inputs, padding: 4),
            NetworkUI.section("Targets", symbol: "target", content: targetBox, padding: 4),
        ])
        left.orientation = .vertical
        left.spacing = 12
        left.alignment = .leading
        left.arrangedSubviews.forEach { $0.widthAnchor.constraint(equalTo: left.widthAnchor).isActive = true }
        left.addArrangedSubview(NetworkUI.verticalSpacer())
        let summaryBox = NSStackView(views: [summary, problems])
        summaryBox.orientation = .vertical
        summaryBox.alignment = .leading
        summaryBox.spacing = 8
        let right = NSStackView(views: [
            NetworkUI.section("Layout", symbol: "square.grid.3x1.below.line.grid.1x2", content: layoutForm),
            NetworkUI.section("Split", symbol: "scissors", content: splitForm),
            NetworkUI.section("Normalization", symbol: "dial.medium", content: normalizeForm),
            NetworkUI.section("Summary", symbol: "list.bullet.rectangle", content: summaryBox),
        ])
        right.orientation = .vertical
        right.spacing = 12
        right.alignment = .leading
        right.arrangedSubviews.forEach { $0.widthAnchor.constraint(equalTo: right.widthAnchor).isActive = true }
        right.widthAnchor.constraint(equalToConstant: 360).isActive = true
        right.addArrangedSubview(NetworkUI.verticalSpacer())
        let row = NetworkUI.row([left, right])
        let (scroll, _) = NetworkUI.column([row])
        pin(scroll, in: self)
        refresh()
    }

    required init?(coder: NSCoder) { nil }

    /// Re-reads the document (after edits from elsewhere, undo or loading).
    func refresh() {
        guard let document = host?.network else { return }
        let data = document.data
        let classification = document.task == "classification"
        targets.filter = classification
            ? { StudioFormatting.isNumeric($0) || $0.type.lowercased().contains("str") || $0.type.lowercased().contains("categor") }
            : nil
        targetHint.stringValue = classification
            ? "Labels may be numbers, text or categorical values, or a one-hot matrix (N × K)."
            : document.task == "sequence" ? "Numeric time series (T,) or (T, K); with sliding windows the target is taken "
                + "horizon steps after each window." : "Numeric targets (N,) or (N, K)."
        inputs.setSelection(data["inputs"] as? [String] ?? [])
        targets.setSelection(data["targets"] as? [String] ?? [])
        let layout = data["layout"] as? String ?? "table"
        let window = data["window"] as? [String: Any] ?? [:]
        var schema: [[String: Any]] = [
            NetworkUI.choice("layout", "Layout", ["table", "windows", "sequences"], layout,
                             help: "table: one sample per row; windows: sliding windows cut from time series; "
                                + "sequences: one input array of shape (N, T, F)."),
        ]
        if layout == "windows" {
            schema += [
                NetworkUI.int("length", "Window length", 20, min: 1, help: "Time steps per window."),
                NetworkUI.int("horizon", "Horizon", 1, min: 0, help: "Steps between the window end and the target."),
                NetworkUI.int("stride", "Stride", 1, min: 1, help: "Steps between the starts of two windows."),
                NetworkUI.choice("mode", "Targets", ["many_to_one", "many_to_many"], "many_to_one",
                                 help: "many_to_one: one target per window; many_to_many: a target for every step."),
            ]
        }
        schema.append(NetworkUI.choice("source", "Data source", ["file", "workspace"], "file",
                                       help: "file: the selected variables are stored next to the scripts on Save, so "
                                        + "they run anywhere; workspace: the scripts read them from the session."))
        var values: [String: Any] = window
        values["layout"] = layout
        values["source"] = data["source"] ?? "file"
        layoutForm.show(schema: schema, values: values)
        let split = data["split"] as? [String: Any] ?? [:]
        let methods = ["auto", "random", "chronological"] + (classification ? ["stratified"] : [])
        let method = (split["method"] as? String) ?? "auto"
        let splitSchema: [[String: Any]] = [
            NetworkUI.choice("method", "Method", methods, method,
                             help: "auto: chronological for windows, stratified for classification, random otherwise."),
            NetworkUI.float("validation", "Validation", 0.15, min: 0, max: 0.9, help: "Fraction of samples for validation."),
            NetworkUI.float("test", "Test", 0.15, min: 0, max: 0.9, help: "Fraction of samples kept for the final test."),
            NetworkUI.int("seed", "Seed", 0, min: 0, help: "Seed of the random split."),
        ]
        var splitValues = split
        splitValues["method"] = methods.contains(method) ? method : "auto"
        splitForm.show(schema: splitSchema, values: splitValues)
        let normalize = data["normalize"] as? [String: Any] ?? [:]
        normalizeForm.show(schema: [
            NetworkUI.choice("inputs", "Inputs", ["standard", "minmax", "none"], "standard",
                             help: "Scaling of the inputs, fitted on the training split."),
            NetworkUI.choice("targets", "Targets", ["standard", "minmax", "none"], "standard",
                             help: "Scaling of numeric targets (regression and sequence tasks)."),
        ], values: normalize)
        update(variables: host?.workspaceVariables ?? [])
        updateSummary()
    }

    func update(variables: [WorkspaceVariable]) {
        inputs.update(variables)
        targets.update(variables)
    }

    func updateSummary() {
        guard let host else { return }
        let document = host.network
        var lines: [String] = []
        let names = Set(host.workspaceVariables.map(\.name))
        let missing = ((document.data["inputs"] as? [String] ?? []) + (document.data["targets"] as? [String] ?? []))
            .filter { !names.contains($0) }
        if let check = host.check {
            let data = check.data
            if let split = data["samples"] as? [String: Any] {
                let parts = ["train", "validation", "test"].compactMap { key in (split[key] as? Int).map { "\(key) \($0)" } }
                lines.append("Samples        \(split["total"] ?? "?") (\(parts.joined(separator: " · ")))")
            } else if let samples = data["samples"], !(samples is NSNull) {
                lines.append("Samples        \(NetworkCheck.describe(samples))")
            }
            if let inputs = data["inputs"] as? [Any], !inputs.isEmpty { lines.append("Inputs         \(NetworkCheck.describe(inputs))") }
            if let targets = data["targets"] as? [Any], !targets.isEmpty { lines.append("Targets        \(NetworkCheck.describe(targets))") }
            if let shape = data["input_shape"] as? [Int] { lines.append("Sample shape   \(NetworkCheck.describe(shape))") }
            if let size = data["output_size"] as? Int { lines.append("Outputs        \(size)") }
            if let classes = check.classes { lines.append("Classes        \(classes.count): \(classes.prefix(8).joined(separator: ", "))"
                                                          + (classes.count > 8 ? ", …" : "")) }
        }
        if lines.isEmpty { lines.append("Choose input and target variables from the workspace.") }
        summary.stringValue = lines.joined(separator: "\n")
        summary.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        var issues = host.check?.diagnostics(for: "data").map { "⚠︎ " + $0.message } ?? []
        if !missing.isEmpty { issues.append("⚠︎ Not in the workspace: " + missing.joined(separator: ", ")) }
        problems.stringValue = issues.joined(separator: "\n")
        problems.isHidden = issues.isEmpty
    }
}

// MARK: - Training pane

final class NetworkTrainingPane: NSView {
    weak var host: NetworkPaneHost?
    let optimizerForm = NetworkFormSlot(labelWidth: 130)
    let scheduleForm = NetworkFormSlot(labelWidth: 130)
    let stoppingForm = NetworkFormSlot(labelWidth: 130)
    let numericsForm = NetworkFormSlot(labelWidth: 130)
    private let cost = NetworkUI.label("", size: 11.5, color: .labelColor)
    private let warning = NetworkUI.label("", size: 11.5, color: Theme.amber)
    private let problems = NetworkUI.label("", size: 11.5, color: Theme.danger)

    init(host: NetworkPaneHost) {
        self.host = host
        super.init(frame: .zero)
        optimizerForm.onChange = { [weak self] name, value in
            self?.host?.edit("Change \(name == "learning_rate" ? "Learning Rate" : "Training Option")") {
                $0.setValue(value, at: "training.\(name)")
            }
            self?.updateCost()
        }
        scheduleForm.onChange = { [weak self] name, value in
            self?.host?.edit("Change Schedule") { $0.setValue(value, at: "training.schedule.\(name)") }
            if name == "type" { self?.refresh() }
        }
        stoppingForm.onChange = { [weak self] name, value in
            self?.host?.edit("Change Early Stopping") { $0.setValue(value, at: "training.early_stopping.\(name)") }
        }
        numericsForm.onChange = { [weak self] name, value in
            self?.host?.edit("Change Training Option") { $0.setValue(value, at: "training.\(name)") }
        }
        cost.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        let costBox = NSStackView(views: [cost, warning, problems])
        costBox.orientation = .vertical
        costBox.alignment = .leading
        costBox.spacing = 8
        let left = NSStackView(views: [
            NetworkUI.section("Optimizer", symbol: "speedometer", content: optimizerForm),
            NetworkUI.section("Learning rate schedule", symbol: "chart.line.downtrend.xyaxis", content: scheduleForm),
        ])
        let right = NSStackView(views: [
            NetworkUI.section("Early stopping", symbol: "stop.circle", content: stoppingForm),
            NetworkUI.section("Numerics", symbol: "number", content: numericsForm),
            NetworkUI.section("Estimated cost", symbol: "gauge.with.dots.needle.33percent", content: costBox),
        ])
        for stack in [left, right] {
            stack.orientation = .vertical
            stack.alignment = .leading
            stack.spacing = 12
            stack.arrangedSubviews.forEach {
                $0.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true
                $0.setContentHuggingPriority(.defaultHigh, for: .vertical)
            }
            stack.setHuggingPriority(.defaultHigh, for: .vertical)
            stack.addArrangedSubview(NetworkUI.verticalSpacer())
        }
        let row = NetworkUI.row([left, right], equal: true)
        let (scroll, _) = NetworkUI.column([row])
        pin(scroll, in: self)
        refresh()
    }

    required init?(coder: NSCoder) { nil }

    func refresh() {
        guard let document = host?.network else { return }
        let training = document.training
        let catalog = document.catalog
        optimizerForm.show(schema: [
            NetworkUI.choice("optimizer", "Optimizer", catalog.optimizers, "adam",
                             help: "adam/adamw: adaptive moments; sgd: stochastic gradient descent with momentum; "
                                + "rmsprop: running RMS scaling; lbfgs: full-batch quasi-Newton (small networks)."),
            NetworkUI.float("learning_rate", "Learning rate", 0.001, min: 1e-12, help: "Initial step size."),
            NetworkUI.int("epochs", "Epochs", 200, min: 1, max: 1_000_000, help: "Maximum number of passes over the training data."),
            NetworkUI.int("batch_size", "Batch size", 32, min: 1, help: "Samples per gradient step (ignored by lbfgs)."),
            NetworkUI.float("momentum", "Momentum", 0.9, min: 0, max: 0.999, help: "Momentum of sgd and rmsprop."),
            NetworkUI.float("weight_decay", "Weight decay", 0.0, min: 0, help: "Decoupled weight decay (adamw) or L2 term."),
        ], values: training)
        let schedule = training["schedule"] as? [String: Any] ?? [:]
        let type = schedule["type"] as? String ?? "constant"
        var scheduleSchema: [[String: Any]] = [
            NetworkUI.choice("type", "Schedule", catalog.schedules, "constant",
                             help: "constant; step: multiply by factor every step epochs; exponential: multiply by "
                                + "factor every epoch; cosine: decay to the minimum; plateau: reduce when the "
                                + "validation loss stalls."),
        ]
        if type == "step" { scheduleSchema.append(NetworkUI.int("step", "Every (epochs)", 50, min: 1, help: "Epochs between reductions.")) }
        if ["step", "exponential", "plateau"].contains(type) {
            scheduleSchema.append(NetworkUI.float("factor", "Factor", 0.5, min: 1e-9, max: 1, help: "Multiplier applied at each reduction."))
        }
        if type == "plateau" {
            scheduleSchema.append(NetworkUI.int("patience", "Patience", 5, min: 0, help: "Epochs without improvement before a reduction."))
        }
        if ["cosine", "plateau", "step", "exponential"].contains(type) {
            scheduleSchema.append(NetworkUI.float("min_lr", "Minimum rate", 1e-6, min: 0, help: "Lower limit of the learning rate."))
        }
        scheduleForm.show(schema: scheduleSchema, values: schedule)
        stoppingForm.show(schema: [
            NetworkUI.bool("enabled", "Enabled", true, help: "End training when the monitored value stops improving."),
            NetworkUI.choice("monitor", "Monitor", ["val_loss", "loss", "val_metric", "metric"], "val_loss",
                             help: "Value watched for improvement (metric: R² or accuracy, higher is better)."),
            NetworkUI.int("patience", "Patience", 20, min: 0, help: "Epochs without improvement before stopping."),
            NetworkUI.float("min_delta", "Minimum change", 0.0, min: 0, help: "Smallest change that counts as improvement."),
            NetworkUI.bool("restore_best", "Restore best", true, help: "Load the weights of the best epoch at the end."),
        ], values: training["early_stopping"] as? [String: Any] ?? [:])
        numericsForm.show(schema: [
            NetworkUI.float("clip_norm", "Gradient clipping", NSNull(), min: 1e-12,
                            help: "Rescale gradients whose norm exceeds this value; empty: no clipping."),
            NetworkUI.int("seed", "Seed", 0, min: 0, help: "Seed of weight initialization and batch order."),
            NetworkUI.choice("dtype", "Precision", ["float32", "float64"], "float32",
                             help: "float32 is faster; float64 is more accurate."),
        ], values: training)
        updateCost()
    }

    func updateCost() {
        guard let host else { return }
        let document = host.network
        problems.stringValue = NetworkUI.diagnosticsText(host.check?.diagnostics(for: "training") ?? [])
        problems.isHidden = problems.stringValue.isEmpty
        guard let check = host.check else {
            cost.stringValue = "The estimate appears after the network is checked."
            warning.isHidden = true
            return
        }
        let epochs = document.training["epochs"] as? Int ?? 200
        var lines = ["Parameters        \(check.totalParams)",
                     "Per sample        \(NetworkCheck.flopsText(check.flopsPerSample)) operations"]
        let recurrent = document.nodes.contains { ["LSTM", "GRU", "SimpleRNN", "MultiHeadAttention"].contains($0.type) }
        var heavy = false
        if let samples = check.samples, samples > 0 {
            // Forward plus backward pass ≈ 3 × forward operations.
            let perEpoch = 3 * check.flopsPerSample * Double(samples)
            lines.append("Training samples  \(samples)")
            lines.append("Per epoch         \(NetworkCheck.flopsText(perEpoch)) operations")
            lines.append("All epochs        \(NetworkCheck.flopsText(perEpoch * Double(epochs))) operations (at most)")
            heavy = perEpoch * Double(epochs) > (recurrent ? 2e11 : 2e12)
        }
        cost.stringValue = lines.joined(separator: "\n")
        warning.stringValue = heavy ? "⚠︎ This is a heavy model for NumPy training\(recurrent ? " (recurrent layers step through time in Python)" : ""). "
            + "Consider fewer units, shorter windows or fewer epochs." : ""
        warning.isHidden = !heavy
    }
}

// MARK: - Progress pane

final class NetworkProgressPane: NSView {
    weak var host: NetworkPaneHost?
    enum Status: String {
        case idle = "Not trained yet"
        case running = "Running"
        case finished = "Finished"
        case earlyStopped = "Early stopped"
        case stopped = "Stopped"
        case failed = "Failed"
    }

    private(set) var status = Status.idle
    let lossChart = TrainingChartView()
    let metricChart = TrainingChartView()
    let rateChart = TrainingChartView()
    private let dot = StatusDot()
    private let statusLabel = NSTextField(labelWithString: Status.idle.rawValue)
    private let detail = NSTextField(labelWithString: "")
    private let epochBar = NSProgressIndicator()
    private let batchBar = NSProgressIndicator()
    private let epochLabel = NSTextField(labelWithString: "")
    private let timeLabel = NSTextField(labelWithString: "")
    private let message = NetworkUI.label("")
    private let stop: NSButton
    private let logToggle = NSButton(checkboxWithTitle: "Log scale", target: nil, action: nil)
    let lossCard = MetricCard(title: "Loss")
    let valLossCard = MetricCard(title: "Validation loss", tint: KalkylPalette.colors[1])
    let metricCard = MetricCard(title: "Metric", tint: KalkylPalette.colors[2])
    let rateCard = MetricCard(title: "Learning rate", tint: KalkylPalette.colors[4])
    private var total = 0
    /// Epoch → metrics from the events of the current run.
    private var epochs: [Int: [String: Double?]] = [:]
    private var lastStep = 0
    private var startTime: Date?

    init(host: NetworkPaneHost) {
        self.host = host
        stop = StudioToolbarRow.button("Stop", symbol: "stop.fill", target: nil, action: nil, tip: "Stop training (⌘.)")
        super.init(frame: .zero)
        stop.target = self
        stop.action = #selector(stopClicked)
        stop.isEnabled = false
        statusLabel.font = .systemFont(ofSize: 14, weight: .semibold)
        detail.font = .systemFont(ofSize: 11.5)
        detail.textColor = Theme.muted
        epochLabel.font = .monospacedDigitSystemFont(ofSize: 11.5, weight: .medium)
        timeLabel.font = .monospacedDigitSystemFont(ofSize: 11.5, weight: .regular)
        timeLabel.textColor = Theme.muted
        for bar in [epochBar, batchBar] {
            bar.style = .bar
            bar.isIndeterminate = false
            bar.minValue = 0
            bar.maxValue = 1
        }
        batchBar.controlSize = .small
        epochBar.setAccessibilityLabel("Epoch progress")
        batchBar.setAccessibilityLabel("Batch progress")
        dot.color = Theme.muted
        let titles = NSStackView(views: [statusLabel, detail])
        titles.orientation = .vertical
        titles.alignment = .leading
        titles.spacing = 1
        let head = NSStackView(views: [dot, titles, StudioToolbarRow.spacer(), timeLabel, stop])
        head.alignment = .centerY
        head.spacing = 10
        let bars = NSStackView(views: [epochLabel, epochBar, batchBar])
        bars.orientation = .vertical
        bars.alignment = .leading
        bars.spacing = 5
        epochBar.widthAnchor.constraint(equalTo: bars.widthAnchor).isActive = true
        batchBar.widthAnchor.constraint(equalTo: bars.widthAnchor).isActive = true
        let statusBox = NSStackView(views: [head, bars, message])
        statusBox.orientation = .vertical
        statusBox.alignment = .leading
        statusBox.spacing = 10
        [head, bars, message].forEach { $0.widthAnchor.constraint(equalTo: statusBox.widthAnchor).isActive = true }
        let cards = NetworkUI.row([lossCard, valLossCard, metricCard, rateCard], equal: true)
        cards.heightAnchor.constraint(equalToConstant: 74).isActive = true

        lossChart.title = "Loss"
        lossChart.xLabel = "epoch"
        lossChart.addSeries("loss", color: KalkylPalette.colors[0])
        lossChart.addSeries("val_loss", color: KalkylPalette.colors[1], dashed: true)
        lossChart.bestSeries = "val_loss"
        lossChart.emptyMessage = "Train the network to see the loss"
        metricChart.xLabel = "epoch"
        metricChart.bestMode = .maximum
        metricChart.emptyMessage = "Waiting for the first epoch…"
        rateChart.title = "Learning rate"
        rateChart.xLabel = "epoch"
        rateChart.showsLegend = false
        rateChart.addSeries("lr", color: KalkylPalette.colors[4])
        rateChart.emptyMessage = ""
        logToggle.target = self
        logToggle.action = #selector(toggleLog)
        logToggle.controlSize = .small
        logToggle.state = .on
        lossChart.logY = true
        lossChart.heightAnchor.constraint(equalToConstant: 280).isActive = true
        metricChart.heightAnchor.constraint(equalToConstant: 280).isActive = true
        rateChart.heightAnchor.constraint(equalToConstant: 150).isActive = true
        let charts = NetworkUI.row([
            NetworkUI.section("Loss", symbol: "chart.line.downtrend.xyaxis", content: lossChart, accessories: [logToggle], padding: 6),
            NetworkUI.section("Metric", symbol: "chart.line.uptrend.xyaxis", content: metricChart, padding: 6),
        ], equal: true)
        let (scroll, _) = NetworkUI.column([
            NetworkUI.section("Training", symbol: "figure.run", content: statusBox),
            cards, charts,
            NetworkUI.section("Learning rate", symbol: "dial.low", content: rateChart, padding: 6),
        ])
        pin(scroll, in: self)
        refreshLabels()
        reset(total: 0)
    }

    required init?(coder: NSCoder) { nil }

    var metricName: String {
        switch host?.network.task {
        case "classification": return "accuracy"
        default: return "R²"
        }
    }

    func refreshLabels() {
        metricChart.title = metricName == "accuracy" ? "Accuracy" : "R²"
        metricChart.addSeries(metricName, color: KalkylPalette.colors[2])
        metricChart.addSeries("val_" + metricName, color: KalkylPalette.colors[3], dashed: true)
        metricChart.bestSeries = "val_" + metricName
        metricCard.title = metricName == "accuracy" ? "Validation accuracy" : "Validation R²"
    }

    func reset(total: Int) {
        self.total = total
        epochs = [:]
        lastStep = 0
        lossChart.reset(keepSeries: true)
        metricChart.reset()
        rateChart.reset(keepSeries: true)
        refreshLabels()
        let hint: ClosedRange<Double>? = total > 1 ? 1...Double(total) : nil
        [lossChart, metricChart, rateChart].forEach { $0.xRangeHint = hint }
        epochBar.doubleValue = 0
        batchBar.doubleValue = 0
        [lossCard, valLossCard, metricCard, rateCard].forEach { $0.value = StudioFormatting.missing; $0.subtitle = "" }
    }

    // MARK: Job events

    func jobStarted(_ frame: [String: Any]) {
        reset(total: frame["total"] as? Int ?? 0)
        startTime = Date()
        setStatus(.running, detail: frame["title"] as? String ?? "Training")
        message.stringValue = ""
        epochLabel.stringValue = total > 0 ? "Epoch 0 / \(total)" : "Epoch 0"
        timeLabel.stringValue = ""
    }

    func jobProgress(_ frame: [String: Any]) {
        if status != .running { setStatus(.running, detail: "Training") }
        let step = frame["step"] as? Int ?? lastStep
        if let value = frame["total"] as? Int, value != total {
            total = value
            [lossChart, metricChart, rateChart].forEach { $0.xRangeHint = value > 1 ? 1...Double(value) : nil }
        }
        let metrics = frame["metrics"] as? [String: Any] ?? [:]
        let batch = metrics["batch"] as? Int, batches = metrics["batches"] as? Int
        let endOfEpoch = batch == nil || batches == nil || batch == batches
        if endOfEpoch, step > 0 {
            var values: [String: Double?] = [:]
            for key in ["loss", "val_loss", "metric", "val_metric", "lr"] { values[key] = StudioFormatting.double(metrics[key]) }
            if epochs[step] == nil {
                epochs[step] = values
                append(epoch: step, values)
            }
            lastStep = max(lastStep, step)
        }
        let elapsed = StudioFormatting.double(frame["elapsed"]) ?? 0
        let current = endOfEpoch ? step : step + 1
        epochLabel.stringValue = total > 0 ? "Epoch \(min(current, total)) / \(total)" : "Epoch \(current)"
        if let batch, let batches, batches > 0 {
            epochLabel.stringValue += "   ·   batch \(batch) / \(batches)"
            batchBar.doubleValue = Double(batch) / Double(batches)
        }
        let fraction = total > 0 ? (Double(step) + (endOfEpoch ? 0 : Double(batch ?? 0) / Double(max(batches ?? 1, 1)))) / Double(total) : 0
        epochBar.doubleValue = min(max(fraction, 0), 1)
        var time = "elapsed " + StudioFormatting.duration(elapsed)
        if fraction > 0.001, fraction < 1 { time += "   ETA " + StudioFormatting.duration(elapsed / fraction * (1 - fraction)) }
        timeLabel.stringValue = time
        updateCards(metrics)
    }

    func jobFinished(_ frame: [String: Any]) {
        let summary = frame["summary"] as? [String: Any] ?? [:]
        let jobStatus = frame["status"] as? String ?? "finished"
        let detailStatus = summary["status"] as? String
        let text = summary["message"] as? String ?? ""
        switch (jobStatus, detailStatus) {
        case ("stopped", _), (_, "stopped"): setStatus(.stopped, detail: "Stopped by the user")
        case ("failed", _), (_, "failed"): setStatus(.failed, detail: "Training failed")
        case (_, "early_stopped"): setStatus(.earlyStopped, detail: "Early stopping ended the run")
        default: setStatus(.finished, detail: "Training finished")
        }
        if status == .finished || status == .earlyStopped { epochBar.doubleValue = 1 }
        batchBar.doubleValue = 0
        if let elapsed = StudioFormatting.double(frame["elapsed"]) { timeLabel.stringValue = "elapsed " + StudioFormatting.duration(elapsed) }
        var lines: [String] = []
        if let epochs = summary["epochs"] as? Int { lines.append("\(epochs) epochs") }
        if let best = summary["best_epoch"] as? Int { lines.append("best epoch \(best)") }
        message.stringValue = ([lines.joined(separator: " · ")] + (text.isEmpty ? [] : [text])).filter { !$0.isEmpty }
            .joined(separator: "\n")
        if message.stringValue.isEmpty, let failure = summary["message"] { message.stringValue = "\(failure)" }
    }

    /// A run that could not start (e.g. the script failed before the job began).
    func failed(_ text: String) {
        setStatus(.failed, detail: "Training failed")
        message.stringValue = text
    }

    /// Fills the charts from a report's `history` (complete, unlike the throttled events).
    func load(history: [String: Any]) {
        let epochValues = (history["epoch"] as? [Any] ?? []).compactMap { StudioFormatting.double($0) }
        guard !epochValues.isEmpty else { return }
        func values(_ key: String) -> [Double?] { (history[key] as? [Any] ?? []).map { StudioFormatting.double($0) } }
        lossChart.setSeries("loss", x: epochValues, y: values("loss"), color: KalkylPalette.colors[0])
        lossChart.setSeries("val_loss", x: epochValues, y: values("val_loss"), color: KalkylPalette.colors[1], dashed: true)
        metricChart.setSeries(metricName, x: epochValues, y: values("metric"), color: KalkylPalette.colors[2])
        metricChart.setSeries("val_" + metricName, x: epochValues, y: values("val_metric"), color: KalkylPalette.colors[3], dashed: true)
        rateChart.setSeries("lr", x: epochValues, y: values("lr"), color: KalkylPalette.colors[4])
        var last: [String: Any] = [:]
        for key in ["loss", "val_loss", "metric", "val_metric", "lr"] { last[key] = values(key).last ?? nil }
        updateCards(last.mapValues { $0 })
    }

    private func append(epoch: Int, _ values: [String: Double?]) {
        let x = Double(epoch)
        lossChart.append(["loss": values["loss"] ?? nil, "val_loss": values["val_loss"] ?? nil], x: x)
        metricChart.append([metricName: values["metric"] ?? nil, "val_" + metricName: values["val_metric"] ?? nil], x: x)
        rateChart.append(series: "lr", x: x, y: values["lr"] ?? nil)
    }

    private func updateCards(_ metrics: [String: Any]) {
        lossCard.value = StudioFormatting.number(metrics["loss"], digits: 4)
        valLossCard.value = StudioFormatting.number(metrics["val_loss"], digits: 4)
        if let best = lossChart.best(of: "val_loss") {
            valLossCard.subtitle = "best \(StudioFormatting.number(best.y, digits: 4)) @ \(Int(best.x))"
        }
        metricCard.value = metricName == "accuracy" ? StudioFormatting.percent(metrics["val_metric"])
            : StudioFormatting.number(metrics["val_metric"], digits: 4)
        metricCard.subtitle = "train " + (metricName == "accuracy" ? StudioFormatting.percent(metrics["metric"])
                                          : StudioFormatting.number(metrics["metric"], digits: 4))
        rateCard.value = StudioFormatting.number(metrics["lr"], digits: 3)
    }

    private func setStatus(_ status: Status, detail text: String) {
        self.status = status
        statusLabel.stringValue = status.rawValue
        detail.stringValue = text
        switch status {
        case .idle: dot.color = Theme.muted
        case .running: dot.color = Theme.accent
        case .finished: dot.color = Theme.success
        case .earlyStopped: dot.color = Theme.success
        case .stopped: dot.color = Theme.amber
        case .failed: dot.color = Theme.danger
        }
        dot.pulsing = status == .running
        stop.isEnabled = status == .running
    }

    @objc private func stopClicked() { host?.stopTraining() }

    @objc private func toggleLog() { lossChart.logY = logToggle.state == .on }
}
