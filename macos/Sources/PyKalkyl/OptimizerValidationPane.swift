import AppKit

/// Optimizer Studio "Validation" step: the optimizer report (STUDIO.md, "Optimizer report") as cards, tables,
/// native charts, profiles and buttons that open the full figures.
final class OptimizerValidationPane: OptimizerPane {
    /// Opens figures by name (`optim_report` with `figures`).
    var onFigures: (([String]) -> Void)?
    /// Profiles a free parameter (`optim_profile`).
    var onProfile: ((String) -> Void)?
    /// Refreshes the report from the session (`optim_report`).
    var onRefresh: (() -> Void)?
    /// Display name of a solver id (the library label).
    var solverLabel: ((String) -> String)?

    private(set) var report: [String: Any]?
    private let placeholder = OptimizerUI.note("Run the optimization to see its validation: estimates with confidence "
                                               + "intervals, fit quality, residual checks and constraints.", size: 12.5)
    private let banner = OptimizerDiagnosticsView()
    let status = MetricCard(title: "Status")
    let objectiveCard = MetricCard(title: "Objective")
    let r2Train = MetricCard(title: "R² fit", tint: Theme.success)
    let r2Validation = MetricCard(title: "R² validation", tint: Theme.success)
    let rmse = MetricCard(title: "RMSE", tint: Theme.category("continuous"))
    let evaluations = MetricCard(title: "Evaluations", tint: Theme.muted)
    let time = MetricCard(title: "Time", tint: Theme.muted)
    let parameters = MetricsTableView(headers: ["Parameter", "Estimate", "SE", "CI low", "CI high", "t", "p", "Bound"])
    let metrics = MetricsTableView(headers: ["Metric", "Fit rows", "Validation rows"])
    let diagnostics = MetricsTableView(headers: ["Check", "Value", "Meaning"])
    let constraintTable = MetricsTableView(headers: ["Constraint", "Value", "Sense", "Right side", "Active", "Violation",
                                                 "Multiplier"])
    let multistart = MetricsTableView(headers: ["Start", "Objective", "Status", "Optimum", "Parameters"])
    let correlation = MatrixHeatView()
    let parity = OptimizerScatterView()
    let residuals = OptimizerScatterView()
    let convergence = TrainingChartView()
    let profile = TrainingChartView()
    private let profileParameter = NSPopUpButton(frame: .zero, pullsDown: false)
    private let profileButton = NSButton(title: "Profile…", target: nil, action: nil)
    private let profileStatus = OptimizerUI.label("", size: 11.5, color: Theme.muted)
    private let profileProgress = NSProgressIndicator()
    private var cards: NSStackView?
    private var sections: [String: NSView] = [:]
    private var content: NSStackView?
    private var figureButtons: [NSButton] = []
    private var canAct = false
    private var mode = "fit"
    private(set) var profileResult: [String: Any]?

    override init(frame: NSRect) {
        super.init(frame: frame)
        let cards = NSStackView(views: [status, objectiveCard, r2Train, r2Validation, rmse, evaluations, time])
        cards.orientation = .horizontal
        cards.distribution = .fillEqually
        cards.spacing = 8
        cards.heightAnchor.constraint(equalToConstant: 70).isActive = true
        self.cards = cards

        parameters.accessibilityName = "Parameter estimates"
        metrics.accessibilityName = "Fit metrics"
        diagnostics.accessibilityName = "Diagnostics"
        constraintTable.accessibilityName = "Constraints at the optimum"
        multistart.accessibilityName = "Multi-start results"
        parameters.cellTint = { [weak self] row, column in self?.parameterTint(row, column) }
        constraintTable.cellTint = { [weak self] row, column in self?.constraintTint(row, column) }
        for (table, height) in [(parameters, 150.0), (metrics, 172.0), (diagnostics, 172.0), (constraintTable, 110.0),
                                (multistart, 130.0)] {
            table.heightAnchor.constraint(equalToConstant: height).isActive = true
        }
        profileParameter.font = .systemFont(ofSize: 12)
        profileParameter.controlSize = .small
        profileParameter.setAccessibilityLabel("Parameter to profile")
        profileButton.bezelStyle = .rounded
        profileButton.controlSize = .small
        profileButton.target = self
        profileButton.action = #selector(profileClicked)
        profileButton.toolTip = "Objective profile along one parameter (re-optimizes the others in fit mode)"
        let refresh = Theme.iconButton("arrow.clockwise", tip: "Refresh the report from the session", target: self,
                                       action: #selector(refreshClicked))

        correlation.scale = .diverging
        correlation.range = -1...1
        correlation.valueDigits = 2
        correlation.emptyMessage = "No correlation (fit mode with free parameters)"
        correlation.setAccessibilityLabel("Parameter correlation")
        parity.title = "Observed vs predicted"
        parity.xLabel = "Predicted"
        parity.yLabel = "Observed"
        parity.identityLine = true
        residuals.title = "Residuals"
        residuals.xLabel = "Predicted"
        residuals.yLabel = "Observed − predicted"
        residuals.zeroLine = true
        convergence.title = "Convergence"
        convergence.xLabel = "Evaluations"
        convergence.yLabel = "Objective"
        convergence.addSeries("best", color: Theme.accent, width: 2)
        convergence.addSeries("current", color: Theme.muted.withAlphaComponent(0.55), width: 1)
        convergence.bestSeries = "best"
        convergence.emptyMessage = "No history"
        profile.xLabel = "Parameter value"
        profile.yLabel = "Objective"
        profile.addSeries("objective", color: Theme.accent, width: 2)
        profile.addSeries("threshold", color: Theme.amber, dashed: true, width: 1.4)
        profile.emptyMessage = "Choose a parameter and click Profile…"
        profileProgress.style = .bar
        profileProgress.controlSize = .small
        profileProgress.isIndeterminate = false
        profileProgress.minValue = 0
        profileProgress.isHidden = true
        profileProgress.widthAnchor.constraint(equalToConstant: 120).isActive = true

        let figureNames: [(String, String)] = [("parity", "Parity"), ("residuals", "Residuals"), ("histogram", "Histogram"),
                                               ("fit", "Fit"), ("convergence", "Convergence"),
                                               ("correlation", "Correlation"), ("profiles", "Profiles"),
                                               ("multistart", "Multi-start")]
        for (name, title) in figureNames {
            let button = NSButton(title: title, target: self, action: #selector(figureClicked(_:)))
            button.bezelStyle = .rounded
            button.controlSize = .small
            button.identifier = NSUserInterfaceItemIdentifier(name)
            button.toolTip = "Opens the \(title.lowercased()) figure in a plot window"
            figureButtons.append(button)
        }
        let allFigures = NSButton(title: "All Figures", target: self, action: #selector(allFiguresClicked))
        allFigures.bezelStyle = .rounded
        allFigures.controlSize = .small
        figureButtons.append(allFigures)

        let (scroll, stack) = OptimizerUI.scrollingColumn()
        content = stack
        OptimizerUI.add(placeholder, to: stack)
        OptimizerUI.add(banner, to: stack)
        OptimizerUI.add(cards, to: stack)
        let parameterTools = OptimizerUI.row([profileParameter, profileButton, refresh], spacing: 6)
        add("parameters", OptimizerUI.section("Parameters", symbol: "slider.horizontal.3", accessories: [parameterTools],
                                              content: parameters), to: stack)
        let fitRow = equalRow([parity, residuals], height: 240)
        add("fit", OptimizerUI.section("Fit", symbol: "chart.dots.scatter", content: fitRow), to: stack)
        let correlationBox = NSView()
        pin(correlation, in: correlationBox)
        let structure = equalRow([correlationBox, convergence], height: 240)
        add("structure", OptimizerUI.section("Correlation and convergence", symbol: "square.grid.3x3.fill",
                                             content: structure), to: stack)
        add("metrics", OptimizerUI.section("Metrics", symbol: "list.number", content: metrics), to: stack)
        add("diagnostics", OptimizerUI.section("Diagnostics", symbol: "stethoscope", content: diagnostics), to: stack)
        add("constraints", OptimizerUI.section("Constraints", symbol: "lessthan.circle", content: constraintTable), to: stack)
        add("multistart", OptimizerUI.section("Multi-start", symbol: "point.3.filled.connected.trianglepath.dotted",
                                              content: multistart), to: stack)
        profile.heightAnchor.constraint(equalToConstant: 220).isActive = true
        add("profile", OptimizerUI.section("Profile", symbol: "chart.xyaxis.line",
                                           accessories: [profileStatus, profileProgress], content: profile), to: stack)
        let figureRow = OptimizerUI.row(figureButtons + [StudioToolbarRow.spacer()], spacing: 6)
        add("figures", OptimizerUI.section("Figures", symbol: "chart.bar.xaxis", content: figureRow), to: stack)
        pin(scroll, in: self)
        show(nil)
    }

    required init?(coder: NSCoder) { nil }

    private func add(_ id: String, _ section: NSView, to stack: NSStackView) {
        sections[id] = section
        OptimizerUI.add(section, to: stack)
    }

    private func equalRow(_ views: [NSView], height: CGFloat) -> NSStackView {
        let row = NSStackView(views: views)
        row.orientation = .horizontal
        row.distribution = .fillEqually
        row.spacing = 12
        row.heightAnchor.constraint(equalToConstant: height).isActive = true
        return row
    }

    override func update(_ state: OptimizerPaneState) {
        mode = state.spec.mode
        canAct = state.session.canRun && report != nil
        figureButtons.forEach { $0.isEnabled = canAct }
        profileButton.isEnabled = canAct && profileParameter.numberOfItems > 0
    }

    // MARK: Report

    /// Fills the pane from an optimizer report; nil shows the placeholder.
    func show(_ report: [String: Any]?, message: String? = nil) {
        self.report = report
        let has = report != nil
        placeholder.isHidden = has
        if let message { placeholder.stringValue = message }
        cards?.isHidden = !has
        sections.values.forEach { $0.isHidden = !has }
        banner.show([])
        guard let report else { return }
        let fit = (report["mode"] as? String ?? mode) == "fit"
        let train = (report["metrics"] as? [String: Any])?["train"] as? [String: Any]
        let validation = (report["metrics"] as? [String: Any])?["validation"] as? [String: Any]
        let statusText = report["status"] as? String ?? "failed"
        status.value = Self.statusTitle(statusText)
        status.tint = Self.statusColor(statusText)
        status.subtitle = report["message"] as? String ?? ""
        status.toolTip = report["message"] as? String
        objectiveCard.title = fit ? "SSE" : "Objective"
        objectiveCard.value = StudioFormatting.number(report["fun"], digits: 5)
        objectiveCard.subtitle = fit ? "weighted, fit rows" : "at the optimum"
        r2Train.value = StudioFormatting.number(train?["r2"], digits: 5)
        r2Train.subtitle = train.map { "n = \(StudioFormatting.number($0["n"]))" } ?? ""
        r2Validation.value = StudioFormatting.number(validation?["r2"], digits: 5)
        r2Validation.subtitle = validation.map { "n = \(StudioFormatting.number($0["n"]))" } ?? "no split"
        rmse.value = StudioFormatting.number(train?["rmse"], digits: 4)
        rmse.subtitle = validation.map { "validation \(StudioFormatting.number($0["rmse"], digits: 4))" } ?? "fit rows"
        evaluations.value = StudioFormatting.number(report["nfev"])
        let solver = report["solver"] as? String ?? ""
        evaluations.subtitle = solverLabel?(solver) ?? solver
        evaluations.toolTip = evaluations.subtitle
        time.value = StudioFormatting.duration(report["elapsed"])
        [r2Train, r2Validation, rmse].forEach { $0.isHidden = !fit }
        if let r2 = StudioFormatting.double(train?["r2"]) { r2Train.tint = r2 > 0.9 ? Theme.success : r2 > 0.5 ? Theme.amber : Theme.danger }

        fillParameters(report, fit: fit)
        fillWarnings(report)
        fillMetrics(train, validation)
        fillDiagnostics(report["diagnostics"] as? [String: Any] ?? [:], fit: fit)
        fillConstraints(report["constraints"] as? [[String: Any]] ?? [])
        fillMultistart(report["multistart"] as? [[String: Any]] ?? [], names: (report["params"] as? [[String: Any]] ?? [])
            .compactMap { $0["name"] as? String })
        fillCharts(report, fit: fit)
        sections["fit"]?.isHidden = !fit
        sections["metrics"]?.isHidden = !fit
        if profileResult == nil { sections["profile"]?.isHidden = false }
    }

    static func statusTitle(_ status: String) -> String {
        switch status {
        case "converged": return "Converged"
        case "stopped": return "Stopped"
        case "max_iter": return "Limit reached"
        case "finished": return "Finished"
        default: return "Failed"
        }
    }

    static func statusColor(_ status: String) -> NSColor {
        switch status {
        case "converged", "finished": return Theme.success
        case "stopped", "max_iter": return Theme.amber
        default: return Theme.danger
        }
    }

    private var parameterRows: [[String: Any]] = []

    private func fillParameters(_ report: [String: Any], fit: Bool) {
        parameterRows = report["params"] as? [[String: Any]] ?? []
        let confidence = "CI"
        parameters.setRows(parameterRows.map { row in
            let fixed = row["fixed"] as? Bool ?? false
            let bound = (row["at_bound"] as? String).map { "at \($0)" } ?? (fixed ? "fixed" : "")
            return [row["name"] as? String ?? "", StudioFormatting.number(row["estimate"], digits: 6),
                    StudioFormatting.number(row["se"], digits: 3), StudioFormatting.number(row["ci_low"], digits: 5),
                    StudioFormatting.number(row["ci_high"], digits: 5), StudioFormatting.number(row["t"], digits: 3),
                    Self.pValue(row["p"]), bound]
        }, headers: ["Parameter", "Estimate", "SE", "\(confidence) low", "\(confidence) high", "t", "p", "Bound"])
        let free = parameterRows.filter { !($0["fixed"] as? Bool ?? false) }.compactMap { $0["name"] as? String }
        let selected = profileParameter.titleOfSelectedItem
        profileParameter.removeAllItems()
        profileParameter.addItems(withTitles: free)
        if let selected, free.contains(selected) { profileParameter.selectItem(withTitle: selected) }
        profileButton.isEnabled = canAct && !free.isEmpty
    }

    static func pValue(_ value: Any?) -> String {
        guard let p = StudioFormatting.double(value) else { return StudioFormatting.missing }
        return p < 1e-4 ? "< 0.0001" : String(format: "%.4f", p)
    }

    private func parameterTint(_ row: Int, _ column: Int) -> NSColor? {
        guard parameterRows.indices.contains(row) else { return nil }
        let entry = parameterRows[row]
        if entry["fixed"] as? Bool == true { return Theme.muted }
        if entry["at_bound"] is String { return column == 0 || column == 1 || column == 7 ? Theme.amber : nil }
        if column == 6, let p = StudioFormatting.double(entry["p"]), p > 0.05 { return Theme.amber }
        return nil
    }

    private func fillWarnings(_ report: [String: Any]) {
        let info = report["diagnostics"] as? [String: Any] ?? [:]
        var messages: [OptimizerDiagnostic] = []
        if info["identifiable"] as? Bool == false {
            messages.append(OptimizerDiagnostic(path: "", message: "Some parameters are not identifiable from the data: "
                                                + "their standard errors are undefined or very large. Fix or remove "
                                                + "parameters, or add data that separates them."))
        }
        for warning in info["warnings"] as? [String] ?? [] {
            messages.append(OptimizerDiagnostic(path: "", message: warning, severity: .warning))
        }
        if (report["status"] as? String) == "failed", let message = report["message"] as? String, !message.isEmpty {
            messages.insert(OptimizerDiagnostic(path: "", message: message), at: 0)
        }
        banner.show(messages)
    }

    private func fillMetrics(_ train: [String: Any]?, _ validation: [String: Any]?) {
        let rows: [(String, String, Int)] = [("Observations", "n", 0), ("R²", "r2", 5), ("Adjusted R²", "adj_r2", 5),
                                             ("RMSE", "rmse", 5), ("MAE", "mae", 5), ("AIC", "aic", 6), ("BIC", "bic", 6)]
        metrics.setRows(rows.map { title, key, digits in
            [title, StudioFormatting.number(train?[key], digits: max(digits, 1)),
             validation == nil ? StudioFormatting.missing : StudioFormatting.number(validation?[key], digits: max(digits, 1))]
        })
    }

    private func fillDiagnostics(_ info: [String: Any], fit: Bool) {
        var rows: [[String]] = []
        func add(_ title: String, _ value: String, _ meaning: String) { rows.append([title, value, meaning]) }
        if let identifiable = info["identifiable"] as? Bool {
            add("Identifiable", identifiable ? "yes" : "no",
                identifiable ? "Every free parameter is determined by the data" : "Some parameters cannot be separated")
        }
        if info["condition"] != nil {
            let condition = StudioFormatting.double(info["condition"])
            add("Condition number", StudioFormatting.number(info["condition"], digits: 3),
                (condition ?? 0) > 1e8 ? "High: parameters are strongly coupled" : "Sensitivity of the solution")
        }
        if fit {
            let dw = StudioFormatting.double(info["durbin_watson"])
            add("Durbin–Watson", StudioFormatting.number(info["durbin_watson"], digits: 3),
                dw.map { (1.0...3.0).contains($0) ? "No strong residual autocorrelation" : "Residuals are autocorrelated" }
                    ?? "Not available")
            let shapiro = StudioFormatting.double(info["shapiro_p"])
            add("Shapiro–Wilk p", StudioFormatting.number(info["shapiro_p"], digits: 3),
                shapiro.map { $0 < 0.05 ? "Residuals deviate from a normal distribution" : "Residuals look normal" }
                    ?? "Not available")
        }
        add("Gradient norm", StudioFormatting.number(info["gradient_norm"], digits: 3), "Close to 0 at an unconstrained optimum")
        let eigen = (info["hessian_eigenvalues"] as? [Any] ?? []).compactMap { StudioFormatting.double($0) }
        if !eigen.isEmpty {
            let text = eigen.prefix(6).map { StudioFormatting.number($0, digits: 3) }.joined(separator: ", ")
                + (eigen.count > 6 ? ", …" : "")
            add("Hessian eigenvalues", text, eigen.allSatisfy { $0 > 0 } ? "Positive: a local minimum" : "Not all positive")
        }
        let sensitivity = (report?["sensitivity"] as? [[String: Any]] ?? []).compactMap { item -> String? in
            guard let name = item["name"] as? String else { return nil }
            return "\(name) \(StudioFormatting.number(item["value"], digits: 2))"
        }
        if !sensitivity.isEmpty { add("Sensitivity", sensitivity.joined(separator: ", "), "Relative effect of each parameter") }
        diagnostics.setRows(rows)
    }

    private var constraintRows: [[String: Any]] = []

    private func fillConstraints(_ rows: [[String: Any]]) {
        constraintRows = rows
        sections["constraints"]?.isHidden = rows.isEmpty
        constraintTable.setRows(rows.map { row in
            [row["label"] as? String ?? "", StudioFormatting.number(row["value"], digits: 6), row["sense"] as? String ?? "",
             StudioFormatting.number(row["rhs"], digits: 6), (row["active"] as? Bool ?? false) ? "active" : "",
             StudioFormatting.number(row["violation"], digits: 3), StudioFormatting.number(row["multiplier"], digits: 4)]
        })
    }

    private func constraintTint(_ row: Int, _ column: Int) -> NSColor? {
        guard constraintRows.indices.contains(row) else { return nil }
        if let violation = StudioFormatting.double(constraintRows[row]["violation"]), violation > 1e-6 { return Theme.danger }
        if constraintRows[row]["active"] as? Bool == true && (column == 0 || column == 4) { return Theme.accent }
        return nil
    }

    private func fillMultistart(_ rows: [[String: Any]], names: [String]) {
        sections["multistart"]?.isHidden = rows.isEmpty
        let best = rows.compactMap { StudioFormatting.double($0["fun"]) }.min()
        multistart.setRows(rows.map { row in
            let params = row["params"] as? [String: Any] ?? [:]
            let text = names.compactMap { name in params[name].map { "\(name)=\(StudioFormatting.number($0, digits: 4))" } }
                .joined(separator: "  ")
            let fun = StudioFormatting.double(row["fun"])
            let marker = fun != nil && fun == best ? " ★" : ""
            return [StudioFormatting.number(row["start"]), StudioFormatting.number(row["fun"], digits: 6) + marker,
                    row["status"] as? String ?? "", StudioFormatting.number(row["optimum"]), text]
        })
    }

    private func fillCharts(_ report: [String: Any], fit: Bool) {
        let correlationInfo = report["correlation"] as? [String: Any] ?? [:]
        let names = correlationInfo["names"] as? [String] ?? []
        correlation.set(json: correlationInfo["matrix"], rowLabels: names, columnLabels: names)
        let series = report["series"] as? [String: Any] ?? [:]
        let observed = (series["observed"] as? [Any] ?? []).map { StudioFormatting.double($0) ?? .nan }
        let predicted = (series["predicted"] as? [Any] ?? []).map { StudioFormatting.double($0) ?? .nan }
        let residual = (series["residuals"] as? [Any] ?? []).map { StudioFormatting.double($0) ?? .nan }
        let split = series["split"] as? [String] ?? []
        let validation = split.map { $0 == "validation" }
        parity.set(x: predicted, y: observed, highlighted: validation)
        residuals.set(x: predicted, y: residual, highlighted: validation)
        let history = report["history"] as? [[String: Any]] ?? []
        let steps = history.map { StudioFormatting.double($0["step"]) ?? .nan }
        convergence.setSeries("best", x: steps, y: history.map { StudioFormatting.double($0["best"]) })
        convergence.setSeries("current", x: steps, y: history.map { StudioFormatting.double($0["fun"]) })
        let values = history.compactMap { StudioFormatting.double($0["best"]) }
        convergence.logY = values.count > 2 && values.allSatisfy { $0 > 0 } && (values.max() ?? 1) / max(values.min() ?? 1, 1e-300) > 100
    }

    // MARK: Profile

    func profileStarted(_ parameter: String) {
        sections["profile"]?.isHidden = false
        profileStatus.stringValue = "Profiling \(parameter)…"
        profileProgress.isHidden = false
        profileProgress.doubleValue = 0
        profile.title = "Profile of \(parameter)"
        profile.reset(keepSeries: true)
        profileButton.isEnabled = false
    }

    func profileProgress(step: Int, total: Int?, metrics: [String: Any]) {
        if let total, total > 0 {
            profileProgress.maxValue = Double(total)
            profileProgress.doubleValue = Double(step)
            profileStatus.stringValue = "\(step) / \(total)"
        } else {
            profileProgress.maxValue = 21
            profileProgress.doubleValue = Double(step)
            profileStatus.stringValue = "\(step) points"
        }
        if let x = StudioFormatting.double(metrics["value"]), let y = StudioFormatting.double(metrics["objective"]) {
            profile.append(series: "objective", x: x, y: y)
        }
    }

    /// The `optim_profile` result: values, objective, threshold.
    func showProfile(_ result: Result<[String: Any], Error>, parameter: String) {
        profileProgress.isHidden = true
        profileButton.isEnabled = canAct
        switch result {
        case let .success(values):
            profileResult = values
            let xs = (values["values"] as? [Any] ?? []).map { StudioFormatting.double($0) ?? .nan }
            let ys = (values["objective"] as? [Any] ?? []).map { StudioFormatting.double($0) }
            let order = xs.indices.sorted { xs[$0] < xs[$1] }
            profile.title = "Profile of \(parameter)"
            profile.setSeries("objective", x: order.map { xs[$0] }, y: order.map { ys[$0] }, color: Theme.accent)
            if let threshold = StudioFormatting.double(values["threshold"]), let low = xs.min(), let high = xs.max() {
                profile.setSeries("threshold", x: [low, high], y: [threshold, threshold], color: Theme.amber, dashed: true)
                profileStatus.stringValue = "Dashed: \(Int((StudioFormatting.double(report?["confidence"]) ?? 0.95) * 100)) % "
                    + "confidence limit"
            } else {
                profile.setSeries("threshold", x: [], y: [], color: Theme.amber, dashed: true)
                profileStatus.stringValue = values["status"] as? String == "stopped" ? "Stopped" : "Objective along \(parameter)"
            }
            if values["status"] as? String == "stopped" { profileStatus.stringValue = "Stopped – partial profile" }
        case let .failure(error):
            profileStatus.stringValue = error.localizedDescription
            profileStatus.toolTip = error.localizedDescription
        }
    }

    // MARK: Actions

    @objc private func profileClicked() {
        guard let name = profileParameter.titleOfSelectedItem else { return }
        onProfile?(name)
    }

    @objc private func refreshClicked() { onRefresh?() }

    @objc private func figureClicked(_ sender: NSButton) {
        guard let name = sender.identifier?.rawValue else { return }
        onFigures?([name])
    }

    @objc private func allFiguresClicked() {
        var names = ["parity", "residuals", "histogram", "fit", "convergence", "correlation"]
        if mode != "fit" { names = ["convergence"] }
        if !(report?["multistart"] as? [Any] ?? []).isEmpty { names.append("multistart") }
        if profileResult != nil { names.append("profiles") }
        onFigures?(names)
    }

    /// Selects the parameter to profile (test hook).
    func selectProfileParameter(_ name: String) { profileParameter.selectItem(withTitle: name) }
}

// MARK: - Scatter chart

/// Scatter plot of observed vs predicted or residuals, with an optional y = x or y = 0 line; highlighted points
/// (validation rows) in a second colour.
final class OptimizerScatterView: NSView {
    var title = "" { didSet { needsDisplay = true } }
    var xLabel = "" { didSet { needsDisplay = true } }
    var yLabel = "" { didSet { needsDisplay = true } }
    var identityLine = false { didSet { needsDisplay = true } }
    var zeroLine = false { didSet { needsDisplay = true } }
    var emptyMessage = "No data" { didSet { needsDisplay = true } }
    private(set) var xs: [Double] = []
    private(set) var ys: [Double] = []
    private var highlighted: [Bool] = []

    override init(frame: NSRect) {
        super.init(frame: frame)
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
    }

    required init?(coder: NSCoder) { nil }

    func set(x: [Double], y: [Double], highlighted: [Bool] = []) {
        let count = min(x.count, y.count)
        xs = Array(x.prefix(count))
        ys = Array(y.prefix(count))
        self.highlighted = highlighted
        setAccessibilityLabel("\(title): \(count) points")
        needsDisplay = true
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        needsDisplay = true
    }

    private static func ticks(_ low: Double, _ high: Double, count: Int) -> [Double] {
        let span = high - low
        guard span > 0, span.isFinite else { return [low] }
        let raw = span / Double(max(count, 1))
        let magnitude = pow(10, floor(log10(raw)))
        let step = [1, 2, 2.5, 5, 10].map { $0 * magnitude }.first { $0 >= raw } ?? raw
        var values: [Double] = []
        var value = ceil(low / step - 1e-9) * step
        while value <= high + step * 1e-9 && values.count < 30 {
            values.append(abs(value) < step * 1e-9 ? 0 : value)
            value += step
        }
        return values
    }

    override func draw(_ dirtyRect: NSRect) {
        let muted: [NSAttributedString.Key: Any] = [.font: NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .regular),
                                                    .foregroundColor: Theme.muted]
        let labels: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 10.5, weight: .medium),
                                                     .foregroundColor: Theme.muted]
        let plot = CGRect(x: 62, y: 38, width: max(bounds.width - 76, 10), height: max(bounds.height - 66, 10))
        Theme.card.setFill()
        NSBezierPath(roundedRect: bounds, xRadius: 6, yRadius: 6).fill()
        (title as NSString).draw(at: CGPoint(x: plot.minX, y: plot.maxY + 8), withAttributes: [
            .font: NSFont.systemFont(ofSize: 11.5, weight: .semibold), .foregroundColor: NSColor.labelColor])
        let xText = xLabel as NSString
        xText.draw(at: CGPoint(x: plot.midX - xText.size(withAttributes: labels).width / 2, y: 4), withAttributes: labels)
        NSGraphicsContext.saveGraphicsState()
        let transform = NSAffineTransform()
        let yText = yLabel as NSString
        transform.translateX(by: 14, yBy: plot.midY - yText.size(withAttributes: labels).width / 2)
        transform.rotate(byDegrees: 90)
        transform.concat()
        yText.draw(at: CGPoint(x: 0, y: -yText.size(withAttributes: labels).height + 2), withAttributes: labels)
        NSGraphicsContext.restoreGraphicsState()

        let points = zip(xs, ys).filter { $0.0.isFinite && $0.1.isFinite }
        guard !points.isEmpty else {
            Theme.cardBorder.setStroke()
            NSBezierPath(rect: plot).stroke()
            let text = emptyMessage as NSString
            let size = text.size(withAttributes: muted)
            text.draw(at: CGPoint(x: plot.midX - size.width / 2, y: plot.midY - size.height / 2), withAttributes: muted)
            return
        }
        var x0 = points.map(\.0).min()!, x1 = points.map(\.0).max()!
        var y0 = points.map(\.1).min()!, y1 = points.map(\.1).max()!
        if identityLine {
            x0 = min(x0, y0); y0 = x0
            x1 = max(x1, y1); y1 = x1
        }
        if zeroLine { y0 = min(y0, 0); y1 = max(y1, 0) }
        if x1 - x0 < 1e-12 { x0 -= 0.5; x1 += 0.5 }
        if y1 - y0 < 1e-12 { y0 -= 0.5; y1 += 0.5 }
        let padX = (x1 - x0) * 0.05, padY = (y1 - y0) * 0.06
        x0 -= padX; x1 += padX; y0 -= padY; y1 += padY
        func px(_ x: Double) -> CGFloat { plot.minX + CGFloat((x - x0) / (x1 - x0)) * plot.width }
        func py(_ y: Double) -> CGFloat { plot.minY + CGFloat((y - y0) / (y1 - y0)) * plot.height }
        let grid = NSBezierPath()
        grid.lineWidth = 0.5
        for tick in Self.ticks(x0, x1, count: max(Int(plot.width / 80), 2)) {
            grid.move(to: CGPoint(x: px(tick), y: plot.minY))
            grid.line(to: CGPoint(x: px(tick), y: plot.maxY))
            let text = StudioFormatting.number(tick, digits: 3) as NSString
            let size = text.size(withAttributes: muted)
            text.draw(at: CGPoint(x: px(tick) - size.width / 2, y: plot.minY - size.height - 3), withAttributes: muted)
        }
        for tick in Self.ticks(y0, y1, count: max(Int(plot.height / 40), 2)) {
            grid.move(to: CGPoint(x: plot.minX, y: py(tick)))
            grid.line(to: CGPoint(x: plot.maxX, y: py(tick)))
            let text = StudioFormatting.number(tick, digits: 3) as NSString
            let size = text.size(withAttributes: muted)
            text.draw(at: CGPoint(x: plot.minX - size.width - 5, y: py(tick) - size.height / 2), withAttributes: muted)
        }
        Theme.cardBorder.setStroke()
        grid.stroke()
        Theme.muted.withAlphaComponent(0.5).setStroke()
        NSBezierPath(rect: plot).stroke()
        NSGraphicsContext.saveGraphicsState()
        NSBezierPath(rect: plot).addClip()
        if identityLine || zeroLine {
            let line = NSBezierPath()
            line.lineWidth = 1.2
            line.setLineDash([5, 3], count: 2, phase: 0)
            if identityLine {
                line.move(to: CGPoint(x: px(x0), y: py(x0)))
                line.line(to: CGPoint(x: px(x1), y: py(x1)))
            } else {
                line.move(to: CGPoint(x: plot.minX, y: py(0)))
                line.line(to: CGPoint(x: plot.maxX, y: py(0)))
            }
            Theme.muted.setStroke()
            line.stroke()
        }
        let radius: CGFloat = points.count > 600 ? 1.8 : 2.8
        for (index, (x, y)) in zip(xs, ys).enumerated() where x.isFinite && y.isFinite {
            let marked = highlighted.indices.contains(index) && highlighted[index]
            (marked ? Theme.amber : Theme.accent).withAlphaComponent(0.8).setFill()
            NSBezierPath(ovalIn: CGRect(x: px(x) - radius, y: py(y) - radius, width: 2 * radius, height: 2 * radius)).fill()
        }
        NSGraphicsContext.restoreGraphicsState()
        if highlighted.contains(true) {
            var x = plot.maxX
            for (name, color) in [("validation", Theme.amber), ("fit", Theme.accent)] {
                let text = name as NSString
                let size = text.size(withAttributes: labels)
                x -= size.width + 16
                color.setFill()
                NSBezierPath(ovalIn: CGRect(x: x, y: plot.maxY + 11, width: 7, height: 7)).fill()
                text.draw(at: CGPoint(x: x + 10, y: plot.maxY + 7), withAttributes: labels)
                x -= 8
            }
        }
    }
}
