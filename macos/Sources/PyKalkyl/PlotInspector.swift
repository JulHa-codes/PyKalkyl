import AppKit

/// PyKalkyl's own line color order, shared with the Python renderer (`plot_types.LINE_COLORS`).
enum KalkylPalette {
    static let hex = ["#2a6fdb", "#e4572e", "#17a398", "#f3a712", "#7a4fbf", "#c6427a", "#4a5568"]
    static let colors: [NSColor] = hex.compactMap { NSColor(hex: $0) }
}

/// The object shown in the Attributes panel.
enum PlotSelection: Equatable {
    case figure
    case axes(Int)
    case item(panel: Int, item: Int)
}

// MARK: - Layers panel

/// Lists the axes of a figure and their graphics objects, with visibility check boxes.
final class LayersPanelView: NSView, NSOutlineViewDataSource, NSOutlineViewDelegate {
    private final class Node {
        let selection: PlotSelection
        let title: String
        let detail: String
        let symbol: String
        let color: NSColor?
        let visible: Bool?
        var children: [Node] = []

        init(_ selection: PlotSelection, _ title: String, _ detail: String, _ symbol: String,
             color: NSColor? = nil, visible: Bool? = nil) {
            self.selection = selection
            self.title = title
            self.detail = detail
            self.symbol = symbol
            self.color = color
            self.visible = visible
        }
    }

    var onSelect: ((PlotSelection) -> Void)?
    var onVisibility: ((Int, Int, Bool) -> Void)?
    private let outline = NSOutlineView()
    private var root: Node?
    private var updating = false

    override init(frame: NSRect) {
        super.init(frame: frame)
        let column = NSTableColumn(identifier: .init("object"))
        outline.addTableColumn(column)
        outline.outlineTableColumn = column
        outline.headerView = nil
        outline.rowHeight = 22
        outline.dataSource = self
        outline.delegate = self
        outline.style = .sourceList
        outline.setAccessibilityLabel("Layers")
        let pane = titledPane("Layers", content: scrolling(outline))
        pin(pane, in: self)
        widthAnchor.constraint(greaterThanOrEqualToConstant: 160).isActive = true
    }

    required init?(coder: NSCoder) { nil }

    func update(_ info: [String: Any]) {
        let figure = info["figure"] as? Int ?? 1
        let heading = info["heading"] as? String ?? ""
        let node = Node(.figure, "Plot \(figure)", heading, "macwindow")
        for panel in info["panels"] as? [[String: Any]] ?? [] {
            let number = panel["panel"] as? Int ?? 1
            let title = panel["title"] as? String ?? ""
            let spatial = panel["spatial"] as? Bool ?? false
            let axes = Node(.axes(number), spatial ? "Axes \(number) (3-D)" : "Axes \(number)", title,
                            spatial ? "cube" : "chart.xyaxis.line")
            for item in panel["items"] as? [[String: Any]] ?? [] {
                let index = item["index"] as? Int ?? 0
                let kind = item["kind"] as? String ?? "Object"
                let name = item["name"] as? String ?? ""
                let color = (item["color"] as? String).flatMap(NSColor.init(hex:))
                axes.children.append(Node(.item(panel: number, item: index), kind,
                                          name.isEmpty ? "data\(index + 1)" : name,
                                          symbol(for: kind), color: color, visible: item["visible"] as? Bool ?? true))
            }
            node.children.append(axes)
        }
        root = node
        updating = true
        outline.reloadData()
        outline.expandItem(nil, expandChildren: true)
        updating = false
    }

    private func symbol(for kind: String) -> String {
        switch kind {
        case "Line", "ConstantLine", "Stair", "ErrorBar": return "line.diagonal"
        case "Scatter": return "circle.grid.cross"
        case "Bar", "Histogram": return "chart.bar"
        case "Area": return "chart.line.uptrend.xyaxis"
        case "Image": return "photo"
        case "Surface": return "square.3.layers.3d"
        case "Contour": return "circle.circle"
        default: return "scribble"
        }
    }

    func select(_ selection: PlotSelection) {
        guard let root else { return }
        func find(_ node: Node) -> Node? {
            if node.selection == selection { return node }
            for child in node.children { if let match = find(child) { return match } }
            return nil
        }
        guard let node = find(root) else { return }
        let row = outline.row(forItem: node)
        updating = true
        if row >= 0 { outline.selectRowIndexes([row], byExtendingSelection: false) }
        updating = false
    }

    func outlineView(_ outlineView: NSOutlineView, numberOfChildrenOfItem item: Any?) -> Int {
        guard let node = item as? Node else { return root == nil ? 0 : 1 }
        return node.children.count
    }

    func outlineView(_ outlineView: NSOutlineView, child index: Int, ofItem item: Any?) -> Any {
        guard let node = item as? Node else { return root! }
        return node.children[index]
    }

    func outlineView(_ outlineView: NSOutlineView, isItemExpandable item: Any) -> Bool {
        !((item as? Node)?.children.isEmpty ?? true)
    }

    func outlineView(_ outlineView: NSOutlineView, viewFor tableColumn: NSTableColumn?, item: Any) -> NSView? {
        guard let node = item as? Node else { return nil }
        let icon = NSImageView(image: NSImage(systemSymbolName: node.symbol, accessibilityDescription: nil) ?? NSImage())
        icon.contentTintColor = node.color ?? .secondaryLabelColor
        icon.setContentHuggingPriority(.required, for: .horizontal)
        let title = NSTextField(labelWithString: node.title)
        title.font = .systemFont(ofSize: 12, weight: node.children.isEmpty ? .regular : .medium)
        let detail = NSTextField(labelWithString: node.detail)
        detail.font = .systemFont(ofSize: 11)
        detail.textColor = .secondaryLabelColor
        detail.lineBreakMode = .byTruncatingTail
        detail.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        var views: [NSView] = []
        if let visible = node.visible, case let .item(panel, index) = node.selection {
            let box = VisibilityBox(checkboxWithTitle: "", target: self, action: #selector(toggleVisibility(_:)))
            box.state = visible ? .on : .off
            box.panel = panel
            box.item = index
            box.toolTip = "Show or hide this object"
            views.append(box)
        }
        views += [icon, title, detail]
        let stack = NSStackView(views: views)
        stack.orientation = .horizontal
        stack.spacing = 5
        stack.alignment = .centerY
        return stack
    }

    @objc private func toggleVisibility(_ sender: VisibilityBox) {
        onVisibility?(sender.panel, sender.item, sender.state == .on)
    }

    func outlineViewSelectionDidChange(_ notification: Notification) {
        guard !updating, let node = outline.item(atRow: outline.selectedRow) as? Node else { return }
        onSelect?(node.selection)
    }
}

private final class VisibilityBox: NSButton {
    var panel = 1
    var item = 0
}

// MARK: - Attributes panel

/// Edits the properties of the selected figure, axes or graphics object. Changes apply when a field is committed.
final class AttributesPanelView: NSView, NSTextFieldDelegate {
    var onEdit: (([String: Any], Int?, Int?) -> Void)?
    var onSelect: ((PlotSelection) -> Void)?
    private let stack = NSStackView()
    private let header = NSTextField(labelWithString: "")
    private var panel: Int?
    private var item: Int?
    private var fieldKeys: [ObjectIdentifier: (String, (String) -> Any?)] = [:]

    private static let lineStyles: [(String, String)] = [
        ("Solid  —", "-"), ("Dashed  - -", "--"), ("Dotted  ···", ":"), ("Dash-dot  -·", "-."), ("None", "none")
    ]
    private static let markers: [(String, String)] = [
        ("None", "none"), ("Circle  o", "o"), ("Plus  +", "+"), ("Asterisk  *", "*"), ("Point  .", "."),
        ("Cross  x", "x"), ("Square  s", "s"), ("Diamond  d", "d"), ("Triangle up  ^", "^"),
        ("Triangle down  v", "v"), ("Triangle right  >", ">"), ("Triangle left  <", "<"),
        ("Pentagram  p", "p"), ("Hexagram  h", "h"), ("Horizontal line  _", "_"), ("Vertical line  |", "|"),
    ]
    private static let locations = ["best", "northeast", "northwest", "southeast", "southwest", "north", "south",
                                    "east", "west"]

    override init(frame: NSRect) {
        super.init(frame: frame)
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 6
        stack.edgeInsets = NSEdgeInsets(top: 8, left: 10, bottom: 12, right: 10)
        let document = FlippedView()
        document.translatesAutoresizingMaskIntoConstraints = false
        stack.translatesAutoresizingMaskIntoConstraints = false
        document.addSubview(stack)
        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.drawsBackground = false
        scroll.documentView = document
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: document.topAnchor),
            stack.leadingAnchor.constraint(equalTo: document.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: document.trailingAnchor),
            stack.bottomAnchor.constraint(equalTo: document.bottomAnchor),
            document.widthAnchor.constraint(equalTo: scroll.contentView.widthAnchor)
        ])
        let pane = titledPane("Attributes", content: scroll)
        pin(pane, in: self)
        widthAnchor.constraint(greaterThanOrEqualToConstant: 240).isActive = true
    }

    required init?(coder: NSCoder) { nil }

    func show(_ selection: PlotSelection, info: [String: Any]) {
        if let editor = window?.firstResponder as? NSTextView, editor.isFieldEditor,
           let field = editor.delegate as? NSTextField, field.isDescendant(of: self) {
            // Keep the field the user is editing; its commit refreshes the inspector.
            return
        }
        stack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        fieldKeys.removeAll()
        let panels = info["panels"] as? [[String: Any]] ?? []
        switch selection {
        case .figure:
            panel = nil
            item = nil
            title("Plot \(info["figure"] as? Int ?? 1)", "macwindow")
            group("Plot")
            text("Title (sgtitle)", "heading", info["heading"] as? String ?? "")
            note("Select an axes or a graphics object in the Layers panel, or click a line in the plot.")
            if let first = panels.first?["panel"] as? Int {
                let button = NSButton(title: "Edit Axes \(first)", target: self, action: #selector(selectFirstAxes))
                button.controlSize = .small
                button.tag = first
                stack.addArrangedSubview(button)
            }
        case let .axes(number):
            guard let axes = panels.first(where: { $0["panel"] as? Int == number }) else { return }
            panel = number
            item = nil
            showAxes(axes)
        case let .item(number, index):
            guard let axes = panels.first(where: { $0["panel"] as? Int == number }),
                  let entry = (axes["items"] as? [[String: Any]])?.first(where: { $0["index"] as? Int == index }) else { return }
            panel = number
            item = index
            showItem(entry)
        }
    }

    @objc private func selectFirstAxes(_ sender: NSButton) {
        onSelect?(.axes(sender.tag))
    }

    private func showAxes(_ axes: [String: Any]) {
        let spatial = axes["spatial"] as? Bool ?? false
        title("Axes \(axes["panel"] as? Int ?? 1)", spatial ? "cube" : "chart.xyaxis.line")
        group("Labels")
        text("Title", "title", axes["title"] as? String ?? "")
        text("X label", "xlabel", axes["xlabel"] as? String ?? "")
        text("Y label", "ylabel", axes["ylabel"] as? String ?? "")
        if spatial { text("Z label", "zlabel", axes["zlabel"] as? String ?? "") }
        if !spatial {
            group("Limits")
            limits("X limits", "xlim", axes["xlim"] as? [Double] ?? [0, 1], auto: axes["xlim_auto"] as? Bool ?? true)
            limits("Y limits", "ylim", axes["ylim"] as? [Double] ?? [0, 1], auto: axes["ylim_auto"] as? Bool ?? true)
            group("Scale")
            popup("X scale", "xscale", ["linear", "log"], ["Linear", "Logarithmic"], axes["xscale"] as? String ?? "linear")
            popup("Y scale", "yscale", ["linear", "log"], ["Linear", "Logarithmic"], axes["yscale"] as? String ?? "linear")
            group("Ticks")
            numbers("X ticks", "xticks", axes["xticks"] as? [Double])
            labels("X tick labels", "xticklabels", axes["xticklabels"] as? [String])
            number("X tick angle", "xtickangle", axes["xtickangle"] as? Double ?? 0, suffix: "°")
            numbers("Y ticks", "yticks", axes["yticks"] as? [Double])
            labels("Y tick labels", "yticklabels", axes["yticklabels"] as? [String])
            number("Y tick angle", "ytickangle", axes["ytickangle"] as? Double ?? 0, suffix: "°")
        } else if let view = axes["view"] as? [Double], view.count == 2 {
            group("View")
            number("Azimuth", "view.azimuth", view[0], suffix: "°") { [weak self] value in
                guard let value = Double(value) else { return nil }
                self?.onEdit?(["view": [value, view[1]]], self?.panel, nil)
                return nil
            }
            number("Elevation", "view.elevation", view[1], suffix: "°") { [weak self] value in
                guard let value = Double(value) else { return nil }
                self?.onEdit?(["view": [view[0], value]], self?.panel, nil)
                return nil
            }
        }
        group("Appearance")
        check("Grid", "grid", axes["grid"] as? Bool ?? false)
        check("Minor grid", "minor_grid", axes["minor_grid"] as? Bool ?? false)
        if !spatial { check("Box", "box", axes["box"] as? Bool ?? true) }
        popup("Aspect ratio", "aspect", ["normal", "equal", "square"], ["Normal", "Equal", "Square"],
              axes["aspect"] as? String ?? "normal")
        check("Colorbar", "colorbar", axes["colorbar"] as? Bool ?? false)
        group("Legend")
        check("Show legend", "legend", axes["legend"] as? Bool ?? false)
        popup("Location", "legend_location", Self.locations, Self.locations.map { $0.capitalized },
              axes["legend_location"] as? String ?? "best")
    }

    private func showItem(_ entry: [String: Any]) {
        let kind = entry["kind"] as? String ?? "Object"
        title(kind, "scribble")
        group("Identification")
        text("Display name", "DisplayName", entry["name"] as? String ?? "")
        check("Visible", "Visible", entry["visible"] as? Bool ?? true)
        if entry["colorable"] as? Bool == true {
            group("Color")
            colorRow("Color", (entry["color"] as? String).flatMap(NSColor.init(hex:)) ?? KalkylPalette.colors[0])
        }
        if entry["line"] as? Bool == true {
            group("Line")
            popup("Line style", "LineStyle", Self.lineStyles.map(\.1), Self.lineStyles.map(\.0),
                  entry["linestyle"] as? String ?? "-")
            number("Line width", "LineWidth", entry["linewidth"] as? Double ?? 0.5, suffix: "pt")
            group("Markers")
            popup("Marker", "Marker", Self.markers.map(\.1), Self.markers.map(\.0), entry["marker"] as? String ?? "none")
            number("Marker size", "MarkerSize", entry["markersize"] as? Double ?? 6, suffix: "pt")
        }
    }

    // MARK: Rows

    private func title(_ text: String, _ symbol: String) {
        let icon = NSImageView(image: NSImage(systemSymbolName: symbol, accessibilityDescription: nil) ?? NSImage())
        icon.contentTintColor = .controlAccentColor
        let label = NSTextField(labelWithString: text)
        label.font = .systemFont(ofSize: 13, weight: .semibold)
        let row = NSStackView(views: [icon, label])
        row.spacing = 6
        stack.addArrangedSubview(row)
    }

    private func group(_ text: String) {
        let label = NSTextField(labelWithString: text.uppercased())
        label.font = .systemFont(ofSize: 10, weight: .semibold)
        label.textColor = .secondaryLabelColor
        let line = NSBox()
        line.boxType = .separator
        let row = NSStackView(views: [label, line])
        row.spacing = 6
        stack.addArrangedSubview(row)
        stack.setCustomSpacing(4, after: row)
        if let previous = stack.arrangedSubviews.dropLast().last { stack.setCustomSpacing(12, after: previous) }
        row.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -20).isActive = true
    }

    private func note(_ text: String) {
        let label = NSTextField(wrappingLabelWithString: text)
        label.font = .systemFont(ofSize: 11)
        label.textColor = .secondaryLabelColor
        stack.addArrangedSubview(label)
        label.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -20).isActive = true
    }

    private func row(_ label: String, _ control: NSView) {
        let caption = NSTextField(labelWithString: label)
        caption.font = .systemFont(ofSize: 11)
        caption.textColor = .secondaryLabelColor
        caption.alignment = .right
        caption.translatesAutoresizingMaskIntoConstraints = false
        caption.widthAnchor.constraint(equalToConstant: 82).isActive = true
        let line = NSStackView(views: [caption, control])
        line.spacing = 6
        line.alignment = .centerY
        stack.addArrangedSubview(line)
        line.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -20).isActive = true
    }

    private func field(_ value: String, key: String, placeholder: String = "",
                       parse: @escaping (String) -> Any?) -> NSTextField {
        let field = NSTextField(string: value)
        field.controlSize = .small
        field.font = .systemFont(ofSize: 11)
        field.placeholderString = placeholder
        field.delegate = self
        field.target = self
        field.action = #selector(commitField(_:))
        field.lineBreakMode = .byTruncatingTail
        field.cell?.sendsActionOnEndEditing = true
        fieldKeys[ObjectIdentifier(field)] = (key, parse)
        return field
    }

    private func text(_ label: String, _ key: String, _ value: String) {
        row(label, field(value, key: key) { $0 })
    }

    private func number(_ label: String, _ key: String, _ value: Double, suffix: String,
                        custom: ((String) -> Any?)? = nil) {
        let input = field(format(value), key: key, parse: custom ?? { Double($0.replacingOccurrences(of: ",", with: ".")) })
        input.translatesAutoresizingMaskIntoConstraints = false
        input.widthAnchor.constraint(equalToConstant: 64).isActive = true
        let unit = NSTextField(labelWithString: suffix)
        unit.font = .systemFont(ofSize: 11)
        unit.textColor = .tertiaryLabelColor
        let line = NSStackView(views: [input, unit])
        line.spacing = 4
        row(label, line)
    }

    private func numbers(_ label: String, _ key: String, _ values: [Double]?) {
        let text = values?.map(format).joined(separator: ", ") ?? ""
        row(label, field(text, key: key, placeholder: "auto") { value in
            let parts = value.split(whereSeparator: { $0 == "," || $0 == ";" || $0 == " " })
            if parts.isEmpty { return "auto" }
            let numbers = parts.compactMap { Double($0) }
            return numbers.count == parts.count ? numbers : nil
        })
    }

    private func labels(_ label: String, _ key: String, _ values: [String]?) {
        let text = values?.joined(separator: "; ") ?? ""
        row(label, field(text, key: key, placeholder: "auto (separate with ;)") { value in
            let trimmed = value.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { return "auto" }
            return trimmed.components(separatedBy: ";").map { $0.trimmingCharacters(in: .whitespaces) }
        })
    }

    private func limits(_ label: String, _ key: String, _ values: [Double], auto: Bool) {
        let low = field(format(min(values[0], values[1])), key: key + ".min") { [weak self] text in
            self?.commitLimit(key, low: text, high: nil, values: values)
            return nil
        }
        let high = field(format(max(values[0], values[1])), key: key + ".max") { [weak self] text in
            self?.commitLimit(key, low: nil, high: text, values: values)
            return nil
        }
        [low, high].forEach {
            $0.translatesAutoresizingMaskIntoConstraints = false
            $0.widthAnchor.constraint(equalToConstant: 58).isActive = true
            $0.textColor = auto ? .secondaryLabelColor : .labelColor
        }
        let automatic = NSButton(checkboxWithTitle: "Auto", target: self, action: #selector(toggleAutoLimits(_:)))
        automatic.controlSize = .small
        automatic.font = .systemFont(ofSize: 11)
        automatic.state = auto ? .on : .off
        automatic.identifier = NSUserInterfaceItemIdentifier(key)
        automatic.toolTip = "Use automatic limits"
        let line = NSStackView(views: [low, NSTextField(labelWithString: "–"), high, automatic])
        line.spacing = 4
        row(label, line)
    }

    private func commitLimit(_ key: String, low: String?, high: String?, values: [Double]) {
        let current = [min(values[0], values[1]), max(values[0], values[1])]
        let lo = low.flatMap { Double($0.replacingOccurrences(of: ",", with: ".")) } ?? current[0]
        let hi = high.flatMap { Double($0.replacingOccurrences(of: ",", with: ".")) } ?? current[1]
        guard lo != current[0] || hi != current[1] else { return }
        onEdit?([key: [lo, hi]], panel, item)
    }

    @objc private func toggleAutoLimits(_ sender: NSButton) {
        guard let key = sender.identifier?.rawValue, sender.state == .on else {
            // Unchecking keeps the current limits as manual limits.
            if let key = sender.identifier?.rawValue, let controller = window?.windowController as? PlotWindowController,
               let info = controller.info, let panel,
               let axes = (info["panels"] as? [[String: Any]])?.first(where: { $0["panel"] as? Int == panel }),
               let values = axes[key] as? [Double] {
                onEdit?([key: [min(values[0], values[1]), max(values[0], values[1])]], panel, nil)
            }
            return
        }
        onEdit?([key: "auto"], panel, item)
    }

    private func check(_ label: String, _ key: String, _ value: Bool) {
        let box = NSButton(checkboxWithTitle: "", target: self, action: #selector(toggleCheck(_:)))
        box.state = value ? .on : .off
        box.identifier = NSUserInterfaceItemIdentifier(key)
        row(label, box)
    }

    @objc private func toggleCheck(_ sender: NSButton) {
        guard let key = sender.identifier?.rawValue else { return }
        onEdit?([key: sender.state == .on], panel, item)
    }

    private func popup(_ label: String, _ key: String, _ values: [String], _ titles: [String], _ current: String) {
        let menu = KeyedPopUp()
        menu.addItems(withTitles: titles)
        menu.values = values
        menu.key = key
        menu.controlSize = .small
        menu.font = .systemFont(ofSize: 11)
        if let index = values.firstIndex(of: current) { menu.selectItem(at: index) }
        menu.target = self
        menu.action = #selector(choose(_:))
        row(label, menu)
    }

    @objc private func choose(_ sender: KeyedPopUp) {
        let index = sender.indexOfSelectedItem
        guard sender.values.indices.contains(index) else { return }
        onEdit?([sender.key: sender.values[index]], panel, item)
    }

    private func colorRow(_ label: String, _ color: NSColor) {
        let well = NSColorWell(style: .minimal)
        well.color = color
        well.target = self
        well.action = #selector(pickColor(_:))
        well.translatesAutoresizingMaskIntoConstraints = false
        well.widthAnchor.constraint(equalToConstant: 44).isActive = true
        well.heightAnchor.constraint(equalToConstant: 22).isActive = true
        let swatches = NSStackView(views: [well])
        swatches.spacing = 3
        // PyKalkyl line color order for quick choices.
        for hex in KalkylPalette.hex + ["#000000"] {
            let button = SwatchButton(hex: hex, target: self, action: #selector(pickSwatch(_:)))
            swatches.addArrangedSubview(button)
        }
        row(label, swatches)
    }

    private var colorWork: DispatchWorkItem?

    @objc private func pickColor(_ sender: NSColorWell) {
        // The color panel sends continuous changes; apply the last one.
        colorWork?.cancel()
        let hex = sender.color.hexString
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.onEdit?(["Color": hex], self.panel, self.item)
        }
        colorWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25, execute: work)
    }

    @objc private func pickSwatch(_ sender: SwatchButton) {
        onEdit?(["Color": sender.hex], panel, item)
    }

    @objc private func commitField(_ sender: NSTextField) {
        guard let (key, parse) = fieldKeys[ObjectIdentifier(sender)] else { return }
        let value = sender.stringValue
        guard let parsed = parse(value) else {
            if !key.contains(".") { NSSound.beep() }
            return
        }
        onEdit?([key: parsed], panel, item)
    }
}

private final class KeyedPopUp: NSPopUpButton {
    var values: [String] = []
    var key = ""
}

private final class SwatchButton: NSButton {
    let hex: String

    init(hex: String, target: AnyObject, action: Selector) {
        self.hex = hex
        super.init(frame: NSRect(x: 0, y: 0, width: 14, height: 14))
        self.target = target
        self.action = action
        isBordered = false
        title = ""
        wantsLayer = true
        layer?.backgroundColor = NSColor(hex: hex)?.cgColor
        layer?.cornerRadius = 3
        layer?.borderWidth = 0.5
        layer?.borderColor = NSColor.separatorColor.cgColor
        toolTip = hex
        translatesAutoresizingMaskIntoConstraints = false
        widthAnchor.constraint(equalToConstant: 14).isActive = true
        heightAnchor.constraint(equalToConstant: 14).isActive = true
    }

    required init?(coder: NSCoder) { nil }
}

private final class FlippedView: NSView {
    override var isFlipped: Bool { true }
}

extension NSColor {
    convenience init?(hex: String) {
        var text = hex.trimmingCharacters(in: .whitespaces)
        if text.hasPrefix("#") { text.removeFirst() }
        guard text.count == 6, let value = Int(text, radix: 16) else { return nil }
        self.init(srgbRed: CGFloat((value >> 16) & 0xff) / 255, green: CGFloat((value >> 8) & 0xff) / 255,
                  blue: CGFloat(value & 0xff) / 255, alpha: 1)
    }

    var hexString: String {
        guard let color = usingColorSpace(.sRGB) else { return "#000000" }
        return String(format: "#%02x%02x%02x", Int(round(color.redComponent * 255)),
                      Int(round(color.greenComponent * 255)), Int(round(color.blueComponent * 255)))
    }
}
