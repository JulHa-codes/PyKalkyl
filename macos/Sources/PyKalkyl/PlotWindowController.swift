import AppKit
import os.log

/// Figure commands sent from the main menu to the key figure window.
@objc protocol PlotCommands {
    func plotZoomIn(_ sender: Any?)
    func plotZoomOut(_ sender: Any?)
    func plotPan(_ sender: Any?)
    func plotDataTips(_ sender: Any?)
    func plotCursor(_ sender: Any?)
    func plotRotate(_ sender: Any?)
    func plotRestoreView(_ sender: Any?)
    func plotClearDataTips(_ sender: Any?)
    func plotToggleLegend(_ sender: Any?)
    func plotToggleGrid(_ sender: Any?)
    func plotToggleColorbar(_ sender: Any?)
    func plotShowLayers(_ sender: Any?)
    func plotShowAttributes(_ sender: Any?)
    func plotExport(_ sender: Any?)
}

/// Pointer interaction of a figure window (axes toolbar modes).
enum PlotMode: Int, CaseIterable {
    case zoomIn, zoomOut, pan, dataTip, cursor, rotate

    var title: String {
        ["Zoom In", "Zoom Out", "Pan", "Value Labels", "Crosshair", "Rotate"][rawValue]
    }

    var symbol: String {
        ["plus.magnifyingglass", "minus.magnifyingglass", "hand.raised", "text.bubble", "scope",
         "rotate.3d"][rawValue]
    }

    var hint: String {
        [
            "Drag a rectangle to zoom, or click to zoom in. Drag along one axis to zoom that axis only.",
            "Click to zoom out around a point.",
            "Drag to move the visible range.",
            "Click a data point to add a value label. ⌥-click removes the nearest label.",
            "Move the pointer to read data coordinates.",
            "Drag a 3-D axes to change the view angles.",
        ][rawValue]
    }
}

/// Position and limits of one axes in chart view coordinates.
struct AxesGeometry {
    let panel: Int
    let rect: CGRect
    let x: (Double, Double)
    let y: (Double, Double)
    let xlog: Bool
    let ylog: Bool
    let spatial: Bool

    static func forward(_ value: Double, _ log: Bool) -> Double { log ? log10(max(value, .leastNonzeroMagnitude)) : value }
    static func inverse(_ value: Double, _ log: Bool) -> Double { log ? pow(10, value) : value }

    var tx: (Double, Double) { (Self.forward(x.0, xlog), Self.forward(x.1, xlog)) }
    var ty: (Double, Double) { (Self.forward(y.0, ylog), Self.forward(y.1, ylog)) }

    func data(at point: CGPoint) -> (x: Double, y: Double) {
        let fx = Double((point.x - rect.minX) / rect.width)
        let fy = Double((point.y - rect.minY) / rect.height)
        let (x0, x1) = tx, (y0, y1) = ty
        return (Self.inverse(x0 + fx * (x1 - x0), xlog), Self.inverse(y0 + fy * (y1 - y0), ylog))
    }

    func point(x value: Double, y other: Double) -> CGPoint? {
        guard !spatial, (!xlog || value > 0), (!ylog || other > 0) else { return nil }
        let (x0, x1) = tx, (y0, y1) = ty
        guard x1 != x0, y1 != y0 else { return nil }
        let fx = (Self.forward(value, xlog) - x0) / (x1 - x0)
        let fy = (Self.forward(other, ylog) - y0) / (y1 - y0)
        return CGPoint(x: rect.minX + CGFloat(fx) * rect.width, y: rect.minY + CGFloat(fy) * rect.height)
    }

    /// Size of one screen point in (logarithmic) data units.
    var xPerPoint: Double { abs(tx.1 - tx.0) / Double(max(rect.width, 1)) }
    var yPerPoint: Double { abs(ty.1 - ty.0) / Double(max(rect.height, 1)) }
}

/// Visible limits chosen interactively for one axes; nil keeps the automatic limit.
struct AxesView: Equatable {
    var x: ClosedRange<Double>?
    var y: ClosedRange<Double>?
}

struct DataTip {
    let panel: Int
    let x: Double
    let y: Double
    let lines: [String]
}

final class PlotWindowController: NSWindowController, NSWindowDelegate, NSToolbarDelegate, PlotCommands,
    NSMenuItemValidation {
    private let id: Int
    private let request: IDERequest
    private let onClose: () -> Void
    private let onFirstDraw: ((String) -> Void)?
    private let onCommand: ((String) -> Void)?
    private let chart = ChartView()
    private let status = NSTextField(labelWithString: "")
    private let coordinates = NSTextField(labelWithString: "")
    private let modes = NSSegmentedControl()
    private let layersPanel = LayersPanelView()
    private let attributesPanel = AttributesPanelView()
    private let split = NSSplitView()
    private var revision: Int?
    private var requestScheduled: DispatchWorkItem?
    private var requestInFlight = false
    private var refreshPending = false
    private var suppressClose = false
    private var preserveViewOnce = false
    private var views: [Int: AxesView] = [:]
    private var mode: PlotMode?
    private(set) var info: [String: Any]?
    private var infoLoading = false
    private var infoCallbacks: [([String: Any]) -> Void] = []
    private var selection: PlotSelection = .figure
    private var rotation: (panel: Int, start: CGPoint, view: (Double, Double))?
    private var rotationInFlight = false
    private var pendingRotation: (Int, Double, Double)?

    init(id: Int, request: @escaping IDERequest, onClose: @escaping () -> Void,
         onFirstDraw: ((String) -> Void)? = nil, onCommand: ((String) -> Void)? = nil) {
        self.id = id
        self.request = request
        self.onClose = onClose
        self.onFirstDraw = onFirstDraw
        self.onCommand = onCommand
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 760, height: 540),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered, defer: false
        )
        window.title = "Plot \(id)"
        window.minSize = NSSize(width: 420, height: 300)
        window.tabbingMode = .disallowed
        super.init(window: window)
        window.delegate = self
        window.center()
        let offset = CGFloat(id % 7) * 22
        window.setFrameTopLeftPoint(NSPoint(x: window.frame.minX + offset, y: window.frame.maxY - offset))
        build()
    }

    required init?(coder: NSCoder) { nil }

    // MARK: - Layout

    private func build() {
        guard let window, let content = window.contentView else { return }
        let toolbar = NSToolbar(identifier: "PyKalkyl.Figure")
        toolbar.displayMode = .iconOnly
        toolbar.delegate = self
        window.toolbar = toolbar
        window.toolbarStyle = .unified

        chart.setAccessibilityLabel("Plot area")
        chart.controller = self
        chart.onFirstDraw = { [weak self] title in self?.onFirstDraw?(title) }
        layersPanel.onSelect = { [weak self] selection in self?.select(selection) }
        layersPanel.onVisibility = { [weak self] panel, item, visible in
            self?.edit(["Visible": visible], panel: panel, item: item)
        }
        attributesPanel.onEdit = { [weak self] changes, panel, item in self?.edit(changes, panel: panel, item: item) }
        attributesPanel.onSelect = { [weak self] selection in
            self?.select(selection)
            self?.layersPanel.select(selection)
        }
        split.isVertical = true
        split.dividerStyle = .thin
        split.autosaveName = nil
        split.addArrangedSubview(layersPanel)
        split.addArrangedSubview(chart)
        split.addArrangedSubview(attributesPanel)
        split.setHoldingPriority(.defaultLow - 1, forSubviewAt: 1)
        split.setHoldingPriority(.defaultHigh, forSubviewAt: 0)
        split.setHoldingPriority(.defaultHigh, forSubviewAt: 2)
        layersPanel.isHidden = true
        attributesPanel.isHidden = true

        status.font = .systemFont(ofSize: 11)
        status.textColor = .secondaryLabelColor
        status.lineBreakMode = .byTruncatingTail
        status.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        coordinates.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        coordinates.textColor = .secondaryLabelColor
        coordinates.alignment = .right
        coordinates.setContentHuggingPriority(.required, for: .horizontal)
        let bar = NSStackView(views: [status, coordinates])
        bar.orientation = .horizontal
        bar.edgeInsets = NSEdgeInsets(top: 3, left: 10, bottom: 4, right: 10)
        let divider = NSBox()
        divider.boxType = .separator
        [split, divider, bar].forEach {
            content.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            split.topAnchor.constraint(equalTo: content.topAnchor),
            split.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            split.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            divider.topAnchor.constraint(equalTo: split.bottomAnchor),
            divider.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            divider.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            bar.topAnchor.constraint(equalTo: divider.bottomAnchor),
            bar.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            bar.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            bar.bottomAnchor.constraint(equalTo: content.bottomAnchor)
        ])
        updateStatus()
    }

    // MARK: - Toolbar

    private enum Item: String, CaseIterable {
        case export, modes, restore, legend, grid, colorbar, layersPanel, attributesPanel

        var identifier: NSToolbarItem.Identifier { .init("figure.\(rawValue)") }
    }

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [Item.layersPanel.identifier, Item.export.identifier, .space, Item.modes.identifier, Item.restore.identifier,
         .space, Item.legend.identifier, Item.grid.identifier, Item.colorbar.identifier, .flexibleSpace,
         Item.attributesPanel.identifier]
    }

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar)
    }

    func toolbar(_ toolbar: NSToolbar, itemForItemIdentifier identifier: NSToolbarItem.Identifier,
                 willBeInsertedIntoToolbar flag: Bool) -> NSToolbarItem? {
        guard let kind = Item.allCases.first(where: { $0.identifier == identifier }) else { return nil }
        let item = NSToolbarItem(itemIdentifier: identifier)
        if kind == .modes {
            modes.segmentCount = PlotMode.allCases.count
            modes.trackingMode = .selectAny
            modes.segmentStyle = .separated
            for mode in PlotMode.allCases {
                modes.setImage(NSImage(systemSymbolName: mode.symbol, accessibilityDescription: mode.title),
                               forSegment: mode.rawValue)
                modes.setToolTip(mode.title, forSegment: mode.rawValue)
                modes.setWidth(30, forSegment: mode.rawValue)
            }
            modes.target = self
            modes.action = #selector(modeClicked(_:))
            item.view = modes
            item.label = "Interaction"
            item.paletteLabel = "Interaction"
            return item
        }
        let (label, symbol, action): (String, String, Selector) = {
            switch kind {
            case .export: return ("Export", "square.and.arrow.up", #selector(plotExport(_:)))
            case .restore: return ("Restore View", "arrow.counterclockwise", #selector(plotRestoreView(_:)))
            case .legend: return ("Legend", "list.bullet.rectangle", #selector(plotToggleLegend(_:)))
            case .grid: return ("Grid", "grid", #selector(plotToggleGrid(_:)))
            case .colorbar: return ("Colorbar", "thermometer.medium", #selector(plotToggleColorbar(_:)))
            case .layersPanel: return ("Layers", "sidebar.left", #selector(plotShowLayers(_:)))
            case .attributesPanel: return ("Attributes", "sidebar.right", #selector(plotShowAttributes(_:)))
            case .modes: return ("", "", #selector(plotRestoreView(_:)))
            }
        }()
        item.label = label
        item.paletteLabel = label
        item.toolTip = label
        item.image = NSImage(systemSymbolName: symbol, accessibilityDescription: label)
        item.isBordered = true
        item.target = self
        item.action = action
        return item
    }

    @objc private func modeClicked(_ sender: NSSegmentedControl) {
        let clicked = PlotMode(rawValue: sender.selectedSegment)
        setMode(clicked == mode ? nil : clicked)
    }

    func setMode(_ value: PlotMode?) {
        mode = value
        for segment in PlotMode.allCases {
            modes.setSelected(segment == value, forSegment: segment.rawValue)
        }
        chart.mode = value
        chart.window?.invalidateCursorRects(for: chart)
        if value == .rotate { loadInfo { _ in } }
        updateStatus()
    }

    private func updateStatus(_ message: String? = nil) {
        if let message {
            status.stringValue = message
        } else if let mode {
            status.stringValue = mode.hint
        } else {
            status.stringValue = "Scroll to zoom · double-click to restore the view · choose a tool in the toolbar"
        }
    }

    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        let selectors: [(Selector, PlotMode)] = [
            (#selector(plotZoomIn(_:)), .zoomIn), (#selector(plotZoomOut(_:)), .zoomOut),
            (#selector(plotPan(_:)), .pan), (#selector(plotDataTips(_:)), .dataTip),
            (#selector(plotCursor(_:)), .cursor), (#selector(plotRotate(_:)), .rotate),
        ]
        if let match = selectors.first(where: { $0.0 == menuItem.action }) {
            menuItem.state = mode == match.1 ? .on : .off
        }
        if menuItem.action == #selector(plotShowLayers(_:)) { menuItem.state = layersPanel.isHidden ? .off : .on }
        if menuItem.action == #selector(plotShowAttributes(_:)) { menuItem.state = attributesPanel.isHidden ? .off : .on }
        if menuItem.action == #selector(plotClearDataTips(_:)) { return !chart.dataTips.isEmpty }
        return true
    }

    // MARK: - Commands

    func plotZoomIn(_ sender: Any?) { setMode(mode == .zoomIn ? nil : .zoomIn) }
    func plotZoomOut(_ sender: Any?) { setMode(mode == .zoomOut ? nil : .zoomOut) }
    func plotPan(_ sender: Any?) { setMode(mode == .pan ? nil : .pan) }
    func plotDataTips(_ sender: Any?) { setMode(mode == .dataTip ? nil : .dataTip) }
    func plotCursor(_ sender: Any?) { setMode(mode == .cursor ? nil : .cursor) }
    func plotRotate(_ sender: Any?) { setMode(mode == .rotate ? nil : .rotate) }

    func plotRestoreView(_ sender: Any?) {
        guard !views.isEmpty else { return }
        views.removeAll()
        updatePlot()
    }

    func plotClearDataTips(_ sender: Any?) {
        chart.dataTips.removeAll()
    }

    private func toggleAxesFlag(_ key: String) {
        loadInfo { [weak self] info in
            guard let self, let panel = self.currentPanel(info) else { return }
            let value = (panel[key] as? Bool) ?? false
            self.edit([key: !value], panel: panel["panel"] as? Int, item: nil)
        }
    }

    func plotToggleLegend(_ sender: Any?) { toggleAxesFlag("legend") }
    func plotToggleGrid(_ sender: Any?) { toggleAxesFlag("grid") }
    func plotToggleColorbar(_ sender: Any?) { toggleAxesFlag("colorbar") }

    func plotShowLayers(_ sender: Any?) { toggleSidebar(layersPanel, width: 210) }
    func plotShowAttributes(_ sender: Any?) { toggleSidebar(attributesPanel, width: 290) }

    private func toggleSidebar(_ view: NSView, width: CGFloat) {
        guard let window else { return }
        let showing = view.isHidden
        var frame = window.frame
        let delta = showing ? width : -view.frame.width
        frame.size.width += delta
        if view === layersPanel { frame.origin.x -= delta }
        view.isHidden = !showing
        if showing {
            view.frame.size.width = width
            loadInfo { _ in }
        }
        window.setFrame(window.constrainFrameRect(frame, to: window.screen), display: true, animate: false)
        split.adjustSubviews()
        if showing {
            if view === layersPanel { split.setPosition(width, ofDividerAt: 0) }
            else { split.setPosition(split.bounds.width - width, ofDividerAt: 1) }
        }
    }

    func plotExport(_ sender: Any?) {
        guard let window else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Plot \(id).png"
        panel.allowedContentTypes = [.png, .pdf, .svg]
        panel.message = "Export the plot as PNG, PDF or SVG using its full data"
        panel.beginSheetModal(for: window) { [weak self] response in
            guard let self, response == .OK, let url = panel.url else { return }
            let path = url.path.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "'", with: "\\'")
            self.onCommand?("exportgraphics(\(self.id), '\(path)')")
        }
    }

    // MARK: - Figure info, selection and editing

    private func currentPanel(_ info: [String: Any]) -> [String: Any]? {
        let panels = info["panels"] as? [[String: Any]] ?? []
        if case let .axes(panel) = selection, let match = panels.first(where: { $0["panel"] as? Int == panel }) {
            return match
        }
        if case let .item(panel, _) = selection, let match = panels.first(where: { $0["panel"] as? Int == panel }) {
            return match
        }
        let current = info["current"] as? Int
        return panels.first { $0["panel"] as? Int == current } ?? panels.first
    }

    func loadInfo(force: Bool = false, _ completion: @escaping ([String: Any]) -> Void) {
        if let info, !force {
            completion(info)
            return
        }
        infoCallbacks.append(completion)
        guard !infoLoading else { return }
        infoLoading = true
        request("figure_info", ["figure": id]) { [weak self] result in
            guard let self else { return }
            self.infoLoading = false
            let callbacks = self.infoCallbacks
            self.infoCallbacks.removeAll()
            if case let .success(values) = result {
                self.applyInfo(values)
                callbacks.forEach { $0(values) }
            } else if case let .failure(error) = result {
                self.updateStatus(error.localizedDescription)
            }
        }
    }

    private func applyInfo(_ values: [String: Any]) {
        info = values
        layersPanel.update(values)
        layersPanel.select(selection)
        attributesPanel.show(selection, info: values)
    }

    private func select(_ value: PlotSelection) {
        selection = value
        if let info { attributesPanel.show(value, info: info) }
        chart.highlight = value
    }

    func selectItem(panel: Int, item: Int) {
        guard !layersPanel.isHidden || !attributesPanel.isHidden else { return }
        selection = .item(panel: panel, item: item)
        layersPanel.select(selection)
        if let info { attributesPanel.show(selection, info: info) }
    }

    private func edit(_ changes: [String: Any], panel: Int?, item: Int?) {
        var params: [String: Any] = ["figure": id, "changes": changes]
        if let panel { params["panel"] = panel }
        if let item { params["item"] = item }
        request("figure_edit", params) { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(values):
                if let figures = values["figures"] as? [[String: Any]],
                   let entry = figures.first(where: { $0["id"] as? Int == self.id }),
                   let value = entry["revision"] as? Int {
                    self.revision = value
                }
                if let info = values["info"] as? [String: Any] { self.applyInfo(info) }
                self.updatePlot()
            case let .failure(error):
                self.updateStatus(error.localizedDescription)
                NSSound.beep()
                if let info = self.info { self.attributesPanel.show(self.selection, info: info) }
            }
        }
    }

    // MARK: - Views from pointer interaction

    func setView(_ view: AxesView, panel: Int) {
        views[panel] = view
        updatePlot()
    }

    func currentView(_ panel: Int) -> AxesView? { views[panel] }

    func zoom(_ geometry: AxesGeometry, around point: CGPoint, factor: Double, axes: (Bool, Bool) = (true, true)) {
        guard !geometry.spatial else { return }
        let center = geometry.data(at: point)
        func scaled(_ range: (Double, Double), _ log: Bool, _ c: Double) -> ClosedRange<Double> {
            let t = AxesGeometry.forward(c, log)
            let a = t + (AxesGeometry.forward(range.0, log) - t) * factor
            let b = t + (AxesGeometry.forward(range.1, log) - t) * factor
            let lo = AxesGeometry.inverse(min(a, b), log), hi = AxesGeometry.inverse(max(a, b), log)
            return lo...hi
        }
        var view = views[geometry.panel] ?? AxesView()
        if axes.0 { view.x = scaled(geometry.x, geometry.xlog, center.x) }
        if axes.1 { view.y = scaled(geometry.y, geometry.ylog, center.y) }
        guard valid(view) else { return }
        setView(view, panel: geometry.panel)
    }

    func zoom(_ geometry: AxesGeometry, to rect: CGRect) {
        guard !geometry.spatial else { return }
        let a = geometry.data(at: CGPoint(x: rect.minX, y: rect.minY))
        let b = geometry.data(at: CGPoint(x: rect.maxX, y: rect.maxY))
        var view = views[geometry.panel] ?? AxesView()
        let horizontalOnly = rect.height < 6
        let verticalOnly = rect.width < 6
        if !verticalOnly { view.x = min(a.x, b.x)...max(a.x, b.x) }
        if !horizontalOnly { view.y = min(a.y, b.y)...max(a.y, b.y) }
        guard valid(view) else { return }
        setView(view, panel: geometry.panel)
    }

    func pan(_ geometry: AxesGeometry, by delta: CGSize) {
        guard !geometry.spatial else { return }
        func shifted(_ range: (Double, Double), _ log: Bool, _ amount: Double) -> ClosedRange<Double> {
            let a = AxesGeometry.forward(range.0, log) + amount, b = AxesGeometry.forward(range.1, log) + amount
            return AxesGeometry.inverse(min(a, b), log)...AxesGeometry.inverse(max(a, b), log)
        }
        let dx = -Double(delta.width) * (geometry.tx.1 - geometry.tx.0) / Double(geometry.rect.width)
        let dy = -Double(delta.height) * (geometry.ty.1 - geometry.ty.0) / Double(geometry.rect.height)
        let view = AxesView(x: shifted(geometry.x, geometry.xlog, dx), y: shifted(geometry.y, geometry.ylog, dy))
        guard valid(view) else { return }
        setView(view, panel: geometry.panel)
    }

    private func valid(_ view: AxesView) -> Bool {
        for range in [view.x, view.y].compactMap({ $0 }) {
            guard range.lowerBound.isFinite, range.upperBound.isFinite, range.lowerBound < range.upperBound,
                  (range.upperBound - range.lowerBound) > abs(range.lowerBound) * 1e-12 else { return false }
        }
        return true
    }

    func requestDataTip(_ geometry: AxesGeometry, at point: CGPoint, select: Bool) {
        let position = geometry.data(at: point)
        var params: [String: Any] = ["figure": id, "panel": geometry.panel, "x": position.x, "y": position.y,
                                     "xscale": geometry.xPerPoint, "yscale": geometry.yPerPoint]
        if geometry.xlog { params["x"] = position.x }
        request("datatip", params) { [weak self] result in
            guard let self, case let .success(values) = result else { return }
            guard values["found"] as? Bool == true,
                  let x = values["x"] as? Double, let y = values["y"] as? Double else {
                if !select { self.updateStatus("No data point near the pointer") }
                return
            }
            let item = values["item"] as? Int ?? 0
            if select {
                self.selectItem(panel: geometry.panel, item: item)
                return
            }
            var lines: [String] = []
            if let name = values["name"] as? String, !name.isEmpty { lines.append(name) }
            if let value = values["value"] as? Double {
                lines += ["X \(format(x)) Y \(format(y))",
                          "[R,C] [\(values["row"] as? Int ?? 0),\(values["column"] as? Int ?? 0)]",
                          "Value \(format(value))"]
            } else {
                lines += ["X \(format(x))", "Y \(format(y))"]
                if let index = values["index"] as? Int { lines.append("Index \(index)") }
            }
            self.chart.dataTips.append(DataTip(panel: geometry.panel, x: x, y: y, lines: lines))
            self.updateStatus("Value label added · \(self.chart.dataTips.count) in plot")
        }
    }

    func showCoordinates(_ text: String) { coordinates.stringValue = text }

    func startRotation(_ geometry: AxesGeometry, at point: CGPoint) {
        guard geometry.spatial else {
            updateStatus("Rotate 3D works on 3-D axes. Use Pan or Zoom for 2-D axes.")
            return
        }
        let panels = info?["panels"] as? [[String: Any]] ?? []
        let entry = panels.first { $0["panel"] as? Int == geometry.panel }
        let view = entry?["view"] as? [Double] ?? [-37.5, 30]
        rotation = (geometry.panel, point, (view[0], view.count > 1 ? view[1] : 30))
    }

    func continueRotation(to point: CGPoint) {
        guard let rotation else { return }
        let azimuth = rotation.view.0 - Double(point.x - rotation.start.x) * 0.6
        let elevation = max(-90, min(90, rotation.view.1 - Double(point.y - rotation.start.y) * 0.6))
        coordinates.stringValue = String(format: "Az %.1f°  El %.1f°", azimuth, elevation)
        pendingRotation = (rotation.panel, azimuth, elevation)
        sendRotation()
    }

    func endRotation() { rotation = nil }

    private func sendRotation() {
        guard !rotationInFlight, let (panel, azimuth, elevation) = pendingRotation else { return }
        pendingRotation = nil
        rotationInFlight = true
        request("figure_edit", ["figure": id, "panel": panel, "changes": ["view": [azimuth, elevation]]]) { [weak self] result in
            guard let self else { return }
            self.rotationInFlight = false
            if case let .success(values) = result {
                if let figures = values["figures"] as? [[String: Any]],
                   let entry = figures.first(where: { $0["id"] as? Int == self.id }),
                   let value = entry["revision"] as? Int { self.revision = value }
                if let info = values["info"] as? [String: Any] { self.info = info }
                self.updatePlot()
            }
            if self.pendingRotation != nil { self.sendRotation() }
        }
    }

    // MARK: - Rendering

    func setRevision(_ value: Int) {
        guard revision != value else { return }
        revision = value
        if preserveViewOnce {
            preserveViewOnce = false
        } else {
            views.removeAll()
            chart.dataTips.removeAll()
        }
        info = nil
        if !layersPanel.isHidden || !attributesPanel.isHidden { loadInfo { _ in } }
        updatePlot()
    }

    func closeWithoutRequest() {
        suppressClose = true
        requestScheduled?.cancel()
        close()
    }

    private func updatePlot() {
        guard !suppressClose else { return }
        if requestInFlight {
            refreshPending = true
            return
        }
        guard let window else { return }
        window.contentView?.layoutSubtreeIfNeeded()
        let scale = window.backingScaleFactor
        var params: [String: Any] = [
            "figure": id,
            "width": max(1, Int(chart.bounds.width * scale)),
            "height": max(1, Int(chart.bounds.height * scale))
        ]
        if !views.isEmpty {
            var encoded: [String: Any] = [:]
            for (panel, view) in views {
                let bounds: [Double?] = [view.x?.lowerBound, view.x?.upperBound, view.y?.lowerBound, view.y?.upperBound]
                encoded[String(panel)] = bounds.map { $0.map { $0 as Any } ?? NSNull() }
            }
            params["views"] = encoded
        }
        requestInFlight = true
        request("plot", params) { [weak self] result in
            guard let self, !self.suppressClose else { return }
            self.requestInFlight = false
            switch result {
            case let .success(values):
                if let data = ChartData(values) {
                    self.chart.data = data
                    self.chart.displayIfNeeded()
                } else {
                    self.updateStatus("The worker returned invalid plot data.")
                }
            case let .failure(error):
                // An interactive view the worker rejects (for example a log axis at zero) is dropped.
                if !self.views.isEmpty {
                    self.views.removeAll()
                    self.refreshPending = true
                }
                self.updateStatus(error.localizedDescription)
            }
            if self.refreshPending {
                self.refreshPending = false
                self.updatePlot()
            }
        }
    }

    func windowDidResize(_ notification: Notification) {
        requestScheduled?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.updatePlot() }
        requestScheduled = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.075, execute: work)
    }

    func windowDidChangeBackingProperties(_ notification: Notification) { windowDidResize(notification) }

    func windowWillClose(_ notification: Notification) {
        requestScheduled?.cancel()
        if !suppressClose { onClose() }
        suppressClose = true
    }
}

func format(_ value: Double) -> String {
    if value == value.rounded() && abs(value) < 1e9 { return String(format: "%.0f", value) }
    return String(format: "%.5g", value)
}

struct ChartData {
    let title: String
    let xlabel: String
    let ylabel: String
    let x: ClosedRange<Double>
    let y: ClosedRange<Double>
    let series: [[CGPoint?]]
    let image: NSImage?
    let axes: [(panel: Int, rect: CGRect, x: (Double, Double)?, y: (Double, Double)?, xlog: Bool, ylog: Bool, spatial: Bool)]
    let grid: Bool

    init?(_ values: [String: Any]) {
        title = values["title"] as? String ?? ""
        xlabel = values["xlabel"] as? String ?? ""
        ylabel = values["ylabel"] as? String ?? ""
        grid = values["grid"] as? Bool ?? true
        if let png = values["png"] as? String {
            guard let bytes = Data(base64Encoded: png), let preview = NSImage(data: bytes),
                  preview.size.width > 0, preview.size.height > 0 else { return nil }
            image = preview
            series = []
            x = 0...1
            y = 0...1
            var entries: [(Int, CGRect, (Double, Double)?, (Double, Double)?, Bool, Bool, Bool)] = []
            for entry in values["axes"] as? [[String: Any]] ?? [] {
                guard let panel = entry["panel"] as? Int, let rect = entry["rect"] as? [Double], rect.count == 4,
                      rect.allSatisfy({ $0.isFinite }) else { continue }
                let spatial = entry["spatial"] as? Bool ?? false
                var xr: (Double, Double)?, yr: (Double, Double)?
                if let xs = entry["xlim"] as? [Double], xs.count == 2, xs[0] != xs[1] { xr = (xs[0], xs[1]) }
                if let ys = entry["ylim"] as? [Double], ys.count == 2, ys[0] != ys[1] { yr = (ys[0], ys[1]) }
                if !spatial && (xr == nil || yr == nil) { continue }
                entries.append((panel, CGRect(x: rect[0], y: rect[1], width: rect[2], height: rect[3]), xr, yr,
                                entry["xlog"] as? Bool ?? false, entry["ylog"] as? Bool ?? false, spatial))
            }
            axes = entries.map { (panel: $0.0, rect: $0.1, x: $0.2, y: $0.3, xlog: $0.4, ylog: $0.5, spatial: $0.6) }
            return
        }
        guard let xmin = values["xmin"] as? Double, let xmax = values["xmax"] as? Double,
              let ymin = values["ymin"] as? Double, let ymax = values["ymax"] as? Double,
              xmin < xmax, ymin < ymax,
              let lines = values["series"] as? [[Any]] else { return nil }
        x = xmin...xmax
        y = ymin...ymax
        image = nil
        axes = []
        series = lines.map { line in
            line.map { point in
                guard let pair = point as? [Double], pair.count == 2 else { return nil }
                return CGPoint(x: pair[0], y: pair[1])
            }
        }
    }
}

final class ChartView: NSView {
    weak var controller: PlotWindowController?
    var data: ChartData? { didSet { panShift = .zero; needsDisplay = true } }
    var dataTips: [DataTip] = [] { didSet { needsDisplay = true } }
    var mode: PlotMode? { didSet { needsDisplay = true } }
    var highlight: PlotSelection = .figure
    var onFirstDraw: ((String) -> Void)?
    private var drawn = false
    private var dragStart: CGPoint?
    private var dragEnd: CGPoint?
    private var dragGeometry: AxesGeometry?
    private var panShift = CGSize.zero
    private var hover: CGPoint?
    private var tracking: NSTrackingArea?
    private var scrollWork: DispatchWorkItem?

    private let palette: [NSColor] = KalkylPalette.colors

    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    var plotRect: CGRect {
        CGRect(x: 88, y: 62, width: max(1, bounds.width - 112), height: max(1, bounds.height - 101))
    }

    private func imageRect(_ image: NSImage) -> CGRect {
        let scale = min(bounds.width / image.size.width, bounds.height / image.size.height)
        let width = image.size.width * scale
        let height = image.size.height * scale
        return CGRect(x: bounds.midX - width / 2, y: bounds.midY - height / 2, width: width, height: height)
    }

    /// The axes of the current plot in view coordinates.
    var geometries: [AxesGeometry] {
        guard let data else { return [] }
        guard let image = data.image else {
            return [AxesGeometry(panel: 1, rect: plotRect, x: (data.x.lowerBound, data.x.upperBound),
                                 y: (data.y.lowerBound, data.y.upperBound), xlog: false, ylog: false, spatial: false)]
        }
        let frame = imageRect(image)
        return data.axes.map { entry in
            let rect = CGRect(x: frame.minX + entry.rect.minX * frame.width, y: frame.minY + entry.rect.minY * frame.height,
                              width: entry.rect.width * frame.width, height: entry.rect.height * frame.height)
            return AxesGeometry(panel: entry.panel, rect: rect, x: entry.x ?? (0, 1), y: entry.y ?? (0, 1),
                                xlog: entry.xlog, ylog: entry.ylog, spatial: entry.spatial)
        }
    }

    private func geometry(at point: CGPoint) -> AxesGeometry? {
        geometries.first { $0.rect.insetBy(dx: -2, dy: -2).contains(point) }
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let tracking { removeTrackingArea(tracking) }
        let area = NSTrackingArea(rect: bounds, options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow,
                                                          .inVisibleRect, .cursorUpdate], owner: self)
        addTrackingArea(area)
        tracking = area
    }

    override func cursorUpdate(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        guard geometry(at: point) != nil, let mode else {
            NSCursor.arrow.set()
            return
        }
        switch mode {
        case .pan: (dragStart != nil ? NSCursor.closedHand : NSCursor.openHand).set()
        case .zoomIn, .zoomOut, .cursor, .dataTip: NSCursor.crosshair.set()
        case .rotate: NSCursor.openHand.set()
        }
    }

    // MARK: Drawing

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        NSColor.textBackgroundColor.setFill()
        bounds.fill()
        guard let data, let context = NSGraphicsContext.current?.cgContext else { return }
        if let image = data.image {
            let frame = imageRect(image)
            if panShift != .zero, let geometry = dragGeometry {
                // Draw everything but the panned axes unchanged, then the axes shifted by the drag.
                context.saveGState()
                let outside = CGMutablePath()
                outside.addRect(frame)
                outside.addRect(geometry.rect)
                context.addPath(outside)
                context.clip(using: .evenOdd)
                image.draw(in: frame)
                context.restoreGState()
                context.saveGState()
                context.clip(to: geometry.rect)
                image.draw(in: frame.offsetBy(dx: panShift.width, dy: panShift.height))
                context.restoreGState()
            } else {
                image.draw(in: frame)
            }
            drawOverlays(context)
            firstDraw(data.title)
            return
        }
        drawNative(data, context)
        drawOverlays(context)
        firstDraw(data.title)
    }

    private func drawNative(_ data: ChartData, _ context: CGContext) {
        let box = plotRect
        let caption = NSFont.systemFont(ofSize: 11)
        let xSpan = data.x.upperBound - data.x.lowerBound
        let ySpan = data.y.upperBound - data.y.lowerBound
        guard xSpan.isFinite, ySpan.isFinite else { return }
        context.setLineWidth(1)
        context.setStrokeColor(NSColor.gridColor.cgColor)
        for tick in 0...4 {
            let fraction = CGFloat(tick) / 4
            let x = box.minX + fraction * box.width
            let y = box.minY + fraction * box.height
            if data.grid {
                context.move(to: CGPoint(x: x, y: box.minY))
                context.addLine(to: CGPoint(x: x, y: box.maxY))
                context.move(to: CGPoint(x: box.minX, y: y))
                context.addLine(to: CGPoint(x: box.maxX, y: y))
                context.strokePath()
            }
            drawLabel(String(format: "%.4g", data.x.lowerBound + Double(fraction) * xSpan),
                      at: CGPoint(x: x, y: box.minY - 21), font: caption, alignment: .center)
            drawLabel(String(format: "%.4g", data.y.lowerBound + Double(fraction) * ySpan),
                      at: CGPoint(x: box.minX - 7, y: y - 6), font: caption, alignment: .right)
        }
        drawLabel(data.title, at: CGPoint(x: box.midX, y: box.maxY + 11),
                  font: .systemFont(ofSize: 13, weight: .semibold), alignment: .center)
        drawLabel(data.xlabel, at: CGPoint(x: box.midX, y: box.minY - 42), font: caption, alignment: .center)
        context.saveGState()
        context.translateBy(x: 14, y: box.midY)
        context.rotate(by: .pi / 2)
        drawLabel(data.ylabel, at: .zero, font: caption, alignment: .center)
        context.restoreGState()
        context.setStrokeColor(NSColor.secondaryLabelColor.cgColor)
        context.stroke(box)

        context.saveGState()
        context.clip(to: box)
        context.translateBy(x: panShift.width, y: panShift.height)
        for (index, series) in data.series.enumerated() {
            let selected: Bool = {
                if case let .item(_, item) = highlight { return item == index }
                return false
            }()
            context.setLineWidth(selected ? 2.6 : 1.4)
            context.setStrokeColor(palette[index % palette.count].cgColor)
            context.setFillColor(palette[index % palette.count].cgColor)
            let lines = CGMutablePath()
            let markers = CGMutablePath()
            var previous: CGPoint?
            var hasSegment = false
            for point in series + [nil] {
                guard let point else {
                    if let previous, !hasSegment {
                        markers.addEllipse(in: CGRect(x: previous.x - 2, y: previous.y - 2, width: 4, height: 4))
                    }
                    previous = nil
                    hasSegment = false
                    continue
                }
                let position = CGPoint(
                    x: box.minX + (point.x - data.x.lowerBound) / xSpan * box.width,
                    y: box.minY + (point.y - data.y.lowerBound) / ySpan * box.height
                )
                if previous == nil {
                    lines.move(to: position)
                } else {
                    lines.addLine(to: position)
                    hasSegment = true
                }
                previous = position
            }
            context.addPath(lines)
            context.strokePath()
            context.addPath(markers)
            context.fillPath()
        }
        context.restoreGState()
    }

    private func drawOverlays(_ context: CGContext) {
        let axes = geometries
        // Zoom rectangle.
        if mode == .zoomIn, let start = dragStart, let end = dragEnd, let geometry = dragGeometry {
            var rect = CGRect(x: min(start.x, end.x), y: min(start.y, end.y),
                              width: abs(end.x - start.x), height: abs(end.y - start.y))
            if rect.height < 6 { rect = CGRect(x: rect.minX, y: geometry.rect.minY, width: rect.width, height: geometry.rect.height) }
            else if rect.width < 6 { rect = CGRect(x: geometry.rect.minX, y: rect.minY, width: geometry.rect.width, height: rect.height) }
            context.setFillColor(NSColor.systemBlue.withAlphaComponent(0.15).cgColor)
            context.fill(rect)
            context.setStrokeColor(NSColor.systemBlue.withAlphaComponent(0.8).cgColor)
            context.setLineWidth(1)
            context.setLineDash(phase: 0, lengths: [4, 3])
            context.stroke(rect)
            context.setLineDash(phase: 0, lengths: [])
        }
        // Crosshair cursor.
        if mode == .cursor, let hover, let geometry = axes.first(where: { $0.rect.contains(hover) }), !geometry.spatial {
            context.saveGState()
            context.clip(to: geometry.rect)
            context.setStrokeColor(NSColor.labelColor.withAlphaComponent(0.55).cgColor)
            context.setLineWidth(0.8)
            context.setLineDash(phase: 0, lengths: [3, 3])
            context.move(to: CGPoint(x: hover.x, y: geometry.rect.minY))
            context.addLine(to: CGPoint(x: hover.x, y: geometry.rect.maxY))
            context.move(to: CGPoint(x: geometry.rect.minX, y: hover.y))
            context.addLine(to: CGPoint(x: geometry.rect.maxX, y: hover.y))
            context.strokePath()
            context.restoreGState()
            let value = geometry.data(at: hover)
            drawTip(["X \(format(value.x))", "Y \(format(value.y))"], at: hover, in: geometry.rect, marker: false,
                    context)
        }
        // Data tips.
        for tip in dataTips {
            guard let geometry = axes.first(where: { $0.panel == tip.panel }),
                  let point = geometry.point(x: tip.x, y: tip.y),
                  geometry.rect.insetBy(dx: -1, dy: -1).contains(point) else { continue }
            drawTip(tip.lines, at: point, in: geometry.rect, marker: true, context)
        }
    }

    /// Draws a data tip: a marker and a label box beside the point.
    private func drawTip(_ lines: [String], at point: CGPoint, in area: CGRect, marker: Bool, _ context: CGContext) {
        let font = NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .regular)
        let attributes: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: NSColor.black]
        let strings = lines.map { NSAttributedString(string: $0, attributes: attributes) }
        let width = (strings.map { $0.size().width }.max() ?? 0) + 10
        let lineHeight: CGFloat = 13
        let height = CGFloat(strings.count) * lineHeight + 6
        var origin = CGPoint(x: point.x + 9, y: point.y + 9)
        if origin.x + width > bounds.maxX - 4 { origin.x = point.x - width - 9 }
        if origin.y + height > bounds.maxY - 4 { origin.y = point.y - height - 9 }
        let box = CGRect(origin: origin, size: CGSize(width: width, height: height))
        if marker {
            context.setFillColor(NSColor.black.cgColor)
            context.fillEllipse(in: CGRect(x: point.x - 3.5, y: point.y - 3.5, width: 7, height: 7))
            context.setFillColor(NSColor.systemYellow.cgColor)
            context.fillEllipse(in: CGRect(x: point.x - 2, y: point.y - 2, width: 4, height: 4))
            context.setStrokeColor(NSColor.black.withAlphaComponent(0.5).cgColor)
            context.setLineWidth(0.8)
            context.move(to: point)
            context.addLine(to: CGPoint(x: box.midX, y: box.midY))
            context.strokePath()
        }
        let path = CGPath(roundedRect: box, cornerWidth: 3, cornerHeight: 3, transform: nil)
        context.addPath(path)
        context.setFillColor(NSColor(calibratedRed: 1, green: 1, blue: 0.88, alpha: 0.96).cgColor)
        context.fillPath()
        context.addPath(path)
        context.setStrokeColor(NSColor.black.withAlphaComponent(0.55).cgColor)
        context.setLineWidth(0.8)
        context.strokePath()
        for (index, string) in strings.enumerated() {
            string.draw(at: CGPoint(x: box.minX + 5, y: box.maxY - 3 - CGFloat(index + 1) * lineHeight))
        }
    }

    private func firstDraw(_ title: String) {
        if !drawn {
            drawn = true
            os_signpost(.event, log: performanceLog, name: "Plot Draw")
            DispatchQueue.main.async { [weak self] in self?.onFirstDraw?(title) }
        }
    }

    private func drawLabel(_ label: String, at point: CGPoint, font: NSFont, alignment: NSTextAlignment) {
        guard !label.isEmpty else { return }
        let value = NSAttributedString(string: label, attributes: [.font: font, .foregroundColor: NSColor.labelColor])
        let width = value.size().width
        var origin = point
        if alignment == .center { origin.x -= width / 2 }
        if alignment == .right { origin.x -= width }
        value.draw(at: origin)
    }

    // MARK: Pointer interaction

    override func mouseMoved(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        hover = point
        if let geometry = geometry(at: point), !geometry.spatial {
            let value = geometry.data(at: point)
            controller?.showCoordinates("X \(format(value.x))   Y \(format(value.y))")
        } else {
            controller?.showCoordinates("")
        }
        if mode == .cursor { needsDisplay = true }
    }

    override func mouseExited(with event: NSEvent) {
        hover = nil
        controller?.showCoordinates("")
        if mode == .cursor { needsDisplay = true }
    }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let point = convert(event.locationInWindow, from: nil)
        guard let geometry = geometry(at: point) else { return }
        if event.clickCount == 2 {
            controller?.plotRestoreView(nil)
            return
        }
        dragStart = point
        dragEnd = point
        dragGeometry = geometry
        switch mode {
        case .pan: NSCursor.closedHand.set()
        case .rotate: controller?.startRotation(geometry, at: point)
        default: break
        }
    }

    override func mouseDragged(with event: NSEvent) {
        guard let start = dragStart, let geometry = dragGeometry else { return }
        let point = convert(event.locationInWindow, from: nil)
        switch mode {
        case .zoomIn:
            dragEnd = CGPoint(x: min(max(point.x, geometry.rect.minX), geometry.rect.maxX),
                              y: min(max(point.y, geometry.rect.minY), geometry.rect.maxY))
            needsDisplay = true
        case .pan:
            guard !geometry.spatial else { return }
            panShift = CGSize(width: point.x - start.x, height: point.y - start.y)
            needsDisplay = true
        case .rotate:
            controller?.continueRotation(to: point)
        default:
            dragEnd = point
        }
    }

    override func mouseUp(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        defer {
            dragStart = nil
            dragEnd = nil
            if mode != .pan { dragGeometry = nil }
            needsDisplay = true
            cursorUpdate(with: event)
        }
        guard let start = dragStart, let geometry = dragGeometry, let controller else { return }
        let moved = hypot(point.x - start.x, point.y - start.y) > 4
        switch mode {
        case .zoomIn:
            let end = dragEnd ?? point
            let rect = CGRect(x: min(start.x, end.x), y: min(start.y, end.y),
                              width: abs(end.x - start.x), height: abs(end.y - start.y))
            if rect.width < 6 && rect.height < 6 {
                controller.zoom(geometry, around: point, factor: 0.5)
            } else {
                controller.zoom(geometry, to: rect)
            }
        case .zoomOut:
            controller.zoom(geometry, around: point, factor: 2)
        case .pan:
            if moved && !geometry.spatial {
                controller.pan(geometry, by: CGSize(width: point.x - start.x, height: point.y - start.y))
            } else {
                panShift = .zero
            }
        case .dataTip:
            if event.modifierFlags.contains(.option) {
                removeNearestTip(to: point)
            } else if !geometry.spatial {
                controller.requestDataTip(geometry, at: point, select: false)
            }
        case .rotate:
            controller.endRotation()
        case .cursor:
            break
        case nil:
            if !moved && !geometry.spatial { controller.requestDataTip(geometry, at: point, select: true) }
        }
    }

    private func removeNearestTip(to point: CGPoint) {
        let axes = geometries
        let distances = dataTips.enumerated().compactMap { index, tip -> (Int, CGFloat)? in
            guard let geometry = axes.first(where: { $0.panel == tip.panel }),
                  let position = geometry.point(x: tip.x, y: tip.y) else { return nil }
            return (index, hypot(position.x - point.x, position.y - point.y))
        }
        if let nearest = distances.min(by: { $0.1 < $1.1 }), nearest.1 < 40 { dataTips.remove(at: nearest.0) }
    }

    override func scrollWheel(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        guard let geometry = geometry(at: point), !geometry.spatial, let controller else {
            super.scrollWheel(with: event)
            return
        }
        let amount = event.hasPreciseScrollingDeltas ? event.scrollingDeltaY / 120 : event.scrollingDeltaY / 6
        guard abs(amount) > 0.001 else { return }
        let factor = pow(0.8, Double(max(-3, min(3, amount))))
        controller.zoom(geometry, around: point, factor: factor)
    }

    override func magnify(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        guard let geometry = geometry(at: point), !geometry.spatial else { return }
        controller?.zoom(geometry, around: point, factor: 1 / (1 + Double(event.magnification)))
    }

    override func keyDown(with event: NSEvent) {
        if event.keyCode == 51 || event.keyCode == 117, !dataTips.isEmpty {
            dataTips.removeLast()
        } else if event.keyCode == 53 {
            controller?.setMode(nil)
        } else {
            super.keyDown(with: event)
        }
    }

    override func menu(for event: NSEvent) -> NSMenu? {
        let menu = NSMenu()
        let point = convert(event.locationInWindow, from: nil)
        func add(_ title: String, _ selector: Selector) {
            let item = NSMenuItem(title: title, action: selector, keyEquivalent: "")
            item.target = controller
            menu.addItem(item)
        }
        add("Restore View", #selector(PlotCommands.plotRestoreView(_:)))
        if !dataTips.isEmpty {
            let remove = NSMenuItem(title: "Delete Nearest Value Label", action: #selector(deleteTip(_:)), keyEquivalent: "")
            remove.target = self
            remove.representedObject = NSValue(point: point)
            menu.addItem(remove)
            add("Delete All Value Labels", #selector(PlotCommands.plotClearDataTips(_:)))
        }
        menu.addItem(.separator())
        add("Show Legend", #selector(PlotCommands.plotToggleLegend(_:)))
        add("Toggle Grid", #selector(PlotCommands.plotToggleGrid(_:)))
        add("Attributes", #selector(PlotCommands.plotShowAttributes(_:)))
        menu.addItem(.separator())
        if data?.image != nil {
            let copy = NSMenuItem(title: "Copy Plot", action: #selector(copyFigure), keyEquivalent: "")
            copy.target = self
            menu.addItem(copy)
        }
        add("Export Plot…", #selector(PlotCommands.plotExport(_:)))
        return menu
    }

    @objc private func deleteTip(_ sender: NSMenuItem) {
        if let value = sender.representedObject as? NSValue { removeNearestTip(to: value.pointValue) }
    }

    @objc private func copyFigure() {
        guard let image = data?.image else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.writeObjects([image])
    }
}
