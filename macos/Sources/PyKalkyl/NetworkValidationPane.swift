import AppKit

// Network Lab, Validation step: metrics per split, task-specific views (parity and residuals, confusion matrix
// and ROC curves, observed vs predicted over time), learning curves and permutation importance from `nn_report`.

/// Native scatter plot (observed vs predicted, residuals) with a reference line.
final class NetworkScatterView: NSView {
    enum Reference { case none, identity, zero }

    var title = "" { didSet { needsDisplay = true } }
    var xLabel = "" { didSet { needsDisplay = true } }
    var yLabel = "" { didSet { needsDisplay = true } }
    var reference = Reference.identity { didSet { needsDisplay = true } }
    var color = KalkylPalette.colors[0] { didSet { needsDisplay = true } }
    var emptyMessage = "No data" { didSet { needsDisplay = true } }
    private(set) var points: [CGPoint] = []

    override init(frame: NSRect) {
        super.init(frame: frame)
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
    }

    required init?(coder: NSCoder) { nil }

    func set(x: [Double], y: [Double]) {
        points = zip(x, y).filter { $0.0.isFinite && $0.1.isFinite }.map { CGPoint(x: $0.0, y: $0.1) }
        setAccessibilityLabel("\(title), \(points.count) points")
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
        Theme.card.setFill()
        NSBezierPath(roundedRect: bounds, xRadius: 6, yRadius: 6).fill()
        let muted: [NSAttributedString.Key: Any] = [.font: NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .regular),
                                                    .foregroundColor: Theme.muted]
        let labels: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 10.5, weight: .medium),
                                                     .foregroundColor: Theme.muted]
        let titleAttributes: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 11.5, weight: .semibold),
                                                              .foregroundColor: NSColor.labelColor]
        let plot = CGRect(x: 64, y: 40, width: max(bounds.width - 80, 10), height: max(bounds.height - 72, 10))
        (title as NSString).draw(at: CGPoint(x: plot.minX, y: plot.maxY + 8), withAttributes: titleAttributes)
        let xText = xLabel as NSString
        xText.draw(at: CGPoint(x: plot.midX - xText.size(withAttributes: labels).width / 2, y: 6), withAttributes: labels)
        if !yLabel.isEmpty {
            NSGraphicsContext.saveGraphicsState()
            let transform = NSAffineTransform()
            let size = (yLabel as NSString).size(withAttributes: labels)
            transform.translateX(by: 14, yBy: plot.midY - size.width / 2)
            transform.rotate(byDegrees: 90)
            transform.concat()
            (yLabel as NSString).draw(at: CGPoint(x: 0, y: -size.height + 2), withAttributes: labels)
            NSGraphicsContext.restoreGraphicsState()
        }
        Theme.cardBorder.setStroke()
        guard !points.isEmpty else {
            NSBezierPath(rect: plot).stroke()
            let text = emptyMessage as NSString
            let size = text.size(withAttributes: muted)
            text.draw(at: CGPoint(x: plot.midX - size.width / 2, y: plot.midY - size.height / 2), withAttributes: muted)
            return
        }
        var x0 = Double(points.map(\.x).min() ?? 0), x1 = Double(points.map(\.x).max() ?? 1)
        var y0 = Double(points.map(\.y).min() ?? 0), y1 = Double(points.map(\.y).max() ?? 1)
        if reference == .identity { x0 = min(x0, y0); y0 = x0; x1 = max(x1, y1); y1 = x1 }
        if reference == .zero { let limit = max(abs(y0), abs(y1)); y0 = -limit; y1 = limit }
        if x1 - x0 < 1e-12 { x0 -= 0.5; x1 += 0.5 }
        if y1 - y0 < 1e-12 { y0 -= 0.5; y1 += 0.5 }
        let padX = (x1 - x0) * 0.05, padY = (y1 - y0) * 0.05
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
        for tick in Self.ticks(y0, y1, count: max(Int(plot.height / 42), 2)) {
            grid.move(to: CGPoint(x: plot.minX, y: py(tick)))
            grid.line(to: CGPoint(x: plot.maxX, y: py(tick)))
            let text = StudioFormatting.number(tick, digits: 3) as NSString
            let size = text.size(withAttributes: muted)
            text.draw(at: CGPoint(x: plot.minX - size.width - 5, y: py(tick) - size.height / 2), withAttributes: muted)
        }
        grid.stroke()
        Theme.muted.withAlphaComponent(0.5).setStroke()
        NSBezierPath(rect: plot).stroke()
        NSGraphicsContext.saveGraphicsState()
        NSBezierPath(rect: plot).addClip()
        let line = NSBezierPath()
        switch reference {
        case .identity:
            line.move(to: CGPoint(x: px(x0), y: py(x0)))
            line.line(to: CGPoint(x: px(x1), y: py(x1)))
        case .zero:
            line.move(to: CGPoint(x: plot.minX, y: py(0)))
            line.line(to: CGPoint(x: plot.maxX, y: py(0)))
        case .none: break
        }
        line.lineWidth = 1.2
        line.setLineDash([5, 3], count: 2, phase: 0)
        KalkylPalette.colors[1].setStroke()
        line.stroke()
        let radius: CGFloat = points.count > 800 ? 1.6 : 2.4
        color.withAlphaComponent(points.count > 800 ? 0.45 : 0.7).setFill()
        for point in points {
            NSBezierPath(ovalIn: CGRect(x: px(point.x) - radius, y: py(point.y) - radius, width: 2 * radius, height: 2 * radius)).fill()
        }
        NSGraphicsContext.restoreGraphicsState()
    }
}

/// Horizontal bars with ± std whiskers (permutation importance).
final class NetworkImportanceView: NSView {
    private(set) var entries: [(String, Double, Double)] = []

    override var isFlipped: Bool { true }

    func set(_ entries: [(String, Double, Double)]) {
        self.entries = entries.sorted { $0.1 > $1.1 }
        invalidateIntrinsicContentSize()
        needsDisplay = true
    }

    override var intrinsicContentSize: NSSize {
        NSSize(width: NSView.noIntrinsicMetric, height: CGFloat(max(entries.count, 1)) * 22 + 12)
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        let label: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 11), .foregroundColor: NSColor.labelColor]
        let value: [NSAttributedString.Key: Any] = [.font: NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .regular),
                                                    .foregroundColor: Theme.muted]
        guard !entries.isEmpty else {
            ("No importance values" as NSString).draw(at: CGPoint(x: 8, y: 6), withAttributes: value)
            return
        }
        let labelWidth = min(entries.map { ($0.0 as NSString).size(withAttributes: label).width }.max() ?? 60, bounds.width * 0.3) + 12
        let maximum = max(entries.map { $0.1 + $0.2 }.max() ?? 1, 1e-12)
        let barWidth = bounds.width - labelWidth - 90
        for (index, entry) in entries.enumerated() {
            let y = 6 + CGFloat(index) * 22
            let rect = CGRect(x: 4, y: y + 2, width: labelWidth - 10, height: 16)
            (entry.0 as NSString).draw(with: rect, options: [.usesLineFragmentOrigin, .truncatesLastVisibleLine], attributes: label)
            let width = CGFloat(max(entry.1, 0) / maximum) * barWidth
            let bar = CGRect(x: labelWidth, y: y + 3, width: max(width, 1), height: 14)
            KalkylPalette.colors[2].withAlphaComponent(0.8).setFill()
            NSBezierPath(roundedRect: bar, xRadius: 3, yRadius: 3).fill()
            if entry.2 > 0 {
                let low = labelWidth + CGFloat(max(entry.1 - entry.2, 0) / maximum) * barWidth
                let high = labelWidth + CGFloat((entry.1 + entry.2) / maximum) * barWidth
                let whisker = NSBezierPath()
                whisker.move(to: CGPoint(x: low, y: y + 10))
                whisker.line(to: CGPoint(x: high, y: y + 10))
                whisker.move(to: CGPoint(x: high, y: y + 6))
                whisker.line(to: CGPoint(x: high, y: y + 14))
                whisker.lineWidth = 1
                Theme.muted.setStroke()
                whisker.stroke()
            }
            let text = StudioFormatting.number(entry.1, digits: 3) + (entry.2 > 0 ? " ± " + StudioFormatting.number(entry.2, digits: 2) : "")
            (text as NSString).draw(at: CGPoint(x: labelWidth + barWidth + 8, y: y + 3), withAttributes: value)
        }
    }
}

final class NetworkValidationPane: NSView {
    weak var host: NetworkPaneHost?
    /// Called with figure names to create PyKalkyl figures (`nn_report` with `figures`).
    var onFigure: ((String) -> Void)?
    private(set) var report: [String: Any]?
    private let empty = NetworkUI.label("Train the network to see the validation.", size: 13)
    private let headline = NetworkUI.label("", size: 12, color: .labelColor)
    private let notes = NetworkUI.label("")
    private let figureMenu = NSPopUpButton(frame: .zero, pullsDown: true)
    let trainCard = MetricCard(title: "Train")
    let validationCard = MetricCard(title: "Validation", tint: KalkylPalette.colors[1])
    let testCard = MetricCard(title: "Test", tint: KalkylPalette.colors[2])
    let targetTable = MetricsTableView(headers: ["Target", "R²", "RMSE", "MAE", "MAPE"])
    let parity = NetworkScatterView()
    let residuals = NetworkScatterView()
    let confusion = MatrixHeatView()
    private let normalize = NSSegmentedControl(labels: ["Counts", "Row %"], trackingMode: .selectOne, target: nil, action: nil)
    let classTable = MetricsTableView(headers: ["Class", "Precision", "Recall", "F1", "Support", "AUC"])
    let roc = TrainingChartView()
    let sequence = TrainingChartView()
    let learning = TrainingChartView()
    let importance = NetworkImportanceView()
    private var regressionViews: [NSView] = []
    private var classificationViews: [NSView] = []
    private var sequenceViews: [NSView] = []
    private var resultViews: [NSView] = []

    init(host: NetworkPaneHost) {
        self.host = host
        super.init(frame: .zero)
        figureMenu.addItem(withTitle: "Create Figure")
        figureMenu.target = self
        figureMenu.action = #selector(figureChosen(_:))
        figureMenu.bezelStyle = .rounded
        figureMenu.toolTip = "Create a full PyKalkyl figure from the trained network"
        let headerRow = NSStackView(views: [headline, StudioToolbarRow.spacer(), figureMenu])
        headerRow.alignment = .top
        let header = NSStackView(views: [headerRow, notes])
        header.orientation = .vertical
        header.alignment = .leading
        header.spacing = 6
        headerRow.widthAnchor.constraint(equalTo: header.widthAnchor).isActive = true
        notes.widthAnchor.constraint(equalTo: header.widthAnchor).isActive = true
        headline.font = .monospacedDigitSystemFont(ofSize: 12, weight: .regular)
        let cards = NetworkUI.row([trainCard, validationCard, testCard], equal: true)
        cards.heightAnchor.constraint(equalToConstant: 82).isActive = true

        parity.title = "Observed vs predicted"
        parity.xLabel = "observed"
        parity.yLabel = "predicted"
        residuals.title = "Residuals"
        residuals.xLabel = "predicted"
        residuals.yLabel = "observed − predicted"
        residuals.reference = .zero
        residuals.color = KalkylPalette.colors[4]
        for view in [parity, residuals] { view.heightAnchor.constraint(equalToConstant: 290).isActive = true }
        targetTable.heightAnchor.constraint(equalToConstant: 120).isActive = true
        targetTable.accessibilityName = "Metrics per target"
        let regression = [
            NetworkUI.section("Per target", symbol: "tablecells", content: targetTable, padding: 4),
            NetworkUI.row([NetworkUI.section("Parity", symbol: "circle.grid.cross", content: parity, padding: 6),
                           NetworkUI.section("Residuals", symbol: "chart.dots.scatter", content: residuals, padding: 6)], equal: true),
        ]

        confusion.rowTitle = "true class"
        confusion.columnTitle = "predicted class"
        confusion.heightAnchor.constraint(equalToConstant: 320).isActive = true
        normalize.selectedSegment = 0
        normalize.controlSize = .small
        normalize.target = self
        normalize.action = #selector(normalizeChanged)
        classTable.heightAnchor.constraint(equalToConstant: 180).isActive = true
        classTable.accessibilityName = "Metrics per class"
        roc.title = "ROC curves"
        roc.xLabel = "false positive rate"
        roc.yLabel = "true positive rate"
        roc.emptyMessage = "No ROC curves"
        roc.heightAnchor.constraint(equalToConstant: 320).isActive = true
        let classification = [
            NetworkUI.row([NetworkUI.section("Confusion matrix", symbol: "square.grid.3x3", content: confusion,
                                             accessories: [normalize], padding: 6),
                           NetworkUI.section("ROC", symbol: "chart.line.uptrend.xyaxis", content: roc, padding: 6)], equal: true),
            NetworkUI.section("Per class", symbol: "tablecells", content: classTable, padding: 4),
        ]

        sequence.title = "Observed and predicted (test split)"
        sequence.xLabel = "sample"
        sequence.heightAnchor.constraint(equalToConstant: 280).isActive = true
        let sequenceSection = NetworkUI.section("Over time", symbol: "waveform.path.ecg", content: sequence, padding: 6)

        learning.title = "Learning curves"
        learning.xLabel = "epoch"
        learning.logY = true
        learning.bestSeries = "val_loss"
        learning.heightAnchor.constraint(equalToConstant: 260).isActive = true
        let learningSection = NetworkUI.section("Learning curves", symbol: "chart.xyaxis.line", content: learning, padding: 6)
        let importanceSection = NetworkUI.section("Permutation importance", symbol: "chart.bar.xaxis", content: importance)

        let headerSection = NetworkUI.section("Result", symbol: "checkmark.seal", content: header)
        let (scroll, _) = NetworkUI.column([empty, headerSection, cards, sequenceSection] + regression + classification
                                           + [learningSection, importanceSection])
        pin(scroll, in: self)
        regressionViews = regression
        classificationViews = classification
        sequenceViews = [sequenceSection]
        resultViews = [headerSection, cards, learningSection, importanceSection]
        show(nil)
    }

    required init?(coder: NSCoder) { nil }

    /// Whether the confusion matrix holds values (read by the smoke test).
    var hasConfusionMatrix: Bool { !confusion.matrix.isEmpty }

    func show(_ report: [String: Any]?) {
        self.report = report
        let task = (report?["task"] as? String) ?? host?.network.task ?? "regression"
        empty.isHidden = report != nil
        resultViews.forEach { $0.isHidden = report == nil }
        regressionViews.forEach { $0.isHidden = report == nil || task == "classification" }
        classificationViews.forEach { $0.isHidden = report == nil || task != "classification" }
        sequenceViews.forEach { $0.isHidden = report == nil || task != "sequence" }
        figureMenu.removeAllItems()
        figureMenu.addItem(withTitle: "Create Figure")
        let figures = task == "classification" ? ["learning", "confusion", "roc", "pr", "importance"]
            : task == "sequence" ? ["learning", "sequence", "parity", "residuals", "histogram", "importance"]
            : ["learning", "parity", "residuals", "histogram", "importance"]
        let titles = ["learning": "Learning Curves", "parity": "Parity Plot", "residuals": "Residuals",
                      "histogram": "Residual Histogram", "confusion": "Confusion Matrix", "roc": "ROC Curves",
                      "pr": "Precision–Recall Curves", "sequence": "Sequence Prediction", "importance": "Importance"]
        for name in figures {
            figureMenu.addItem(withTitle: titles[name] ?? name)
            figureMenu.lastItem?.representedObject = name
        }
        figureMenu.isEnabled = report != nil
        guard let report else { return }
        fillHeader(report)
        fillCards(report, task: task)
        if task == "classification" { fillClassification(report) } else { fillRegression(report) }
        if task == "sequence" { fillSequence(report) }
        fillLearning(report["history"] as? [String: Any] ?? [:], task: task)
        let entries = (report["importance"] as? [[String: Any]] ?? []).compactMap { entry -> (String, Double, Double)? in
            guard let mean = StudioFormatting.double(entry["mean"]) else { return nil }
            return ("\(entry["feature"] ?? "?")", mean, StudioFormatting.double(entry["std"]) ?? 0)
        }
        importance.set(entries)
    }

    private func fillHeader(_ report: [String: Any]) {
        let status = report["status"] as? String ?? "finished"
        let statusText = ["finished": "Finished", "early_stopped": "Early stopped", "stopped": "Stopped", "failed": "Failed"][status] ?? status
        var parts = ["Status \(statusText)"]
        if let epochs = report["epochs"] as? Int { parts.append("\(epochs) epochs") }
        if let best = report["best_epoch"] as? Int { parts.append("best epoch \(best)") }
        if let elapsed = report["elapsed"] { parts.append(StudioFormatting.duration(elapsed)) }
        if let params = report["total_params"] as? Int { parts.append("\(params) parameters") }
        headline.stringValue = parts.joined(separator: "  ·  ")
        notes.stringValue = report["message"] as? String ?? ""
        notes.isHidden = notes.stringValue.isEmpty
    }

    private func fillCards(_ report: [String: Any], task: String) {
        let metrics = report["metrics"] as? [String: Any] ?? [:]
        for (card, split) in [(trainCard, "train"), (validationCard, "validation"), (testCard, "test")] {
            guard let values = metrics[split] as? [String: Any] else {
                card.value = StudioFormatting.missing
                card.subtitle = split == "test" ? "no test split" : "no data"
                continue
            }
            if task == "classification" {
                card.value = StudioFormatting.percent(values["accuracy"])
                card.subtitle = "accuracy · F1 \(StudioFormatting.number(values["f1"], digits: 3))"
                    + (values["auc"].flatMap { StudioFormatting.double($0) } != nil ? " · AUC \(StudioFormatting.number(values["auc"], digits: 3))" : "")
                    + " · loss \(StudioFormatting.number(values["loss"], digits: 3))"
            } else {
                card.value = StudioFormatting.number(values["r2"], digits: 4)
                card.subtitle = "R² · RMSE \(StudioFormatting.number(values["rmse"], digits: 3)) · MAE \(StudioFormatting.number(values["mae"], digits: 3))"
            }
        }
    }

    private func fillRegression(_ report: [String: Any]) {
        let rows = (report["per_target"] as? [[String: Any]] ?? []).map { entry -> [String] in
            ["\(entry["name"] ?? "")", StudioFormatting.number(entry["r2"]), StudioFormatting.number(entry["rmse"]),
             StudioFormatting.number(entry["mae"]), StudioFormatting.percent(entry["mape"])]
        }
        targetTable.setRows(rows)
        let series = report["series"] as? [String: Any] ?? [:]
        let observed = (series["observed"] as? [Any] ?? []).map { StudioFormatting.double($0) ?? .nan }
        let predicted = (series["predicted"] as? [Any] ?? []).map { StudioFormatting.double($0) ?? .nan }
        parity.set(x: observed, y: predicted)
        residuals.set(x: predicted, y: zip(observed, predicted).map { $0 - $1 })
    }

    private func fillClassification(_ report: [String: Any]) {
        if let matrix = report["confusion"] as? [String: Any] {
            let labels = (matrix["labels"] as? [Any])?.map { ($0 as? String) ?? StudioFormatting.number($0) }
            confusion.set(json: matrix["matrix"], rowLabels: labels, columnLabels: labels)
        } else {
            confusion.set(matrix: [])
            confusion.emptyMessage = "No confusion matrix (multi-label task)"
        }
        classTable.setRows((report["per_class"] as? [[String: Any]] ?? []).map { entry in
            [(entry["label"] as? String) ?? StudioFormatting.number(entry["label"]),
             StudioFormatting.number(entry["precision"], digits: 3), StudioFormatting.number(entry["recall"], digits: 3),
             StudioFormatting.number(entry["f1"], digits: 3), StudioFormatting.number(entry["support"]),
             StudioFormatting.number(entry["auc"], digits: 3)]
        })
        roc.reset()
        let curves = (report["curves"] as? [String: Any])?["roc"] as? [String: Any] ?? [:]
        roc.setSeries("chance", x: [0, 1], y: [0, 1], color: Theme.muted, dashed: true)
        for (index, label) in curves.keys.sorted().enumerated() {
            guard let curve = curves[label] as? [String: Any] else { continue }
            let fpr = (curve["fpr"] as? [Any] ?? []).compactMap { StudioFormatting.double($0) }
            let tpr = (curve["tpr"] as? [Any] ?? []).map { StudioFormatting.double($0) }
            roc.setSeries(label, x: fpr, y: tpr, color: KalkylPalette.colors[index % KalkylPalette.colors.count])
        }
    }

    private func fillSequence(_ report: [String: Any]) {
        let series = report["series"] as? [String: Any] ?? [:]
        let observed = (series["observed"] as? [Any] ?? []).map { StudioFormatting.double($0) }
        let predicted = (series["predicted"] as? [Any] ?? []).map { StudioFormatting.double($0) }
        sequence.reset()
        sequence.setSeries("observed", x: observed.indices.map(Double.init), y: observed, color: KalkylPalette.colors[0])
        sequence.setSeries("predicted", x: predicted.indices.map(Double.init), y: predicted, color: KalkylPalette.colors[1])
    }

    private func fillLearning(_ history: [String: Any], task: String) {
        learning.reset()
        let epochs = (history["epoch"] as? [Any] ?? []).compactMap { StudioFormatting.double($0) }
        func values(_ key: String) -> [Double?] { (history[key] as? [Any] ?? []).map { StudioFormatting.double($0) } }
        learning.setSeries("loss", x: epochs, y: values("loss"), color: KalkylPalette.colors[0])
        learning.setSeries("val_loss", x: epochs, y: values("val_loss"), color: KalkylPalette.colors[1], dashed: true)
    }

    @objc private func normalizeChanged() { confusion.normalizeRows = normalize.selectedSegment == 1 }

    @objc private func figureChosen(_ sender: NSPopUpButton) {
        guard let name = sender.selectedItem?.representedObject as? String else { return }
        onFigure?(name)
    }
}
