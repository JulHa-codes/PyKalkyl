import AppKit

// Network Lab, Architecture step: layer library (drag source), the network canvas and the layer inspector.

/// Library item: a category group or a layer type.
final class NetworkLibraryItem: NSObject {
    let category: String
    let layer: NetworkLayerSpec?
    var children: [NetworkLibraryItem] = []

    init(category: String, layer: NetworkLayerSpec?) {
        self.category = category
        self.layer = layer
    }
}

/// Layer library grouped by category, with search; rows drag onto the canvas as `com.pykalkyl.nnlayer`.
final class NetworkLibraryView: NSView, NSOutlineViewDataSource, NSOutlineViewDelegate, NSSearchFieldDelegate {
    /// Double-click on a layer.
    var onInsert: ((String) -> Void)?
    var catalog = NetworkLayerCatalog.builtin { didSet { rebuild() } }
    private let outline = NSOutlineView()
    private let search = NSSearchField()
    private var groups: [NetworkLibraryItem] = []

    init() {
        super.init(frame: .zero)
        search.placeholderString = "Search layers"
        search.delegate = self
        search.target = self
        search.action = #selector(filter)
        search.setAccessibilityLabel("Search layers")
        let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("layer"))
        outline.addTableColumn(column)
        outline.outlineTableColumn = column
        outline.headerView = nil
        outline.style = .sourceList
        outline.rowSizeStyle = .custom
        outline.rowHeight = 26
        outline.intercellSpacing = NSSize(width: 0, height: 2)
        outline.dataSource = self
        outline.delegate = self
        outline.target = self
        outline.doubleAction = #selector(doubleClicked)
        outline.setDraggingSourceOperationMask(.copy, forLocal: false)
        outline.setAccessibilityLabel("Layer library")
        let scroll = NSScrollView()
        scroll.documentView = outline
        scroll.hasVerticalScroller = true
        scroll.drawsBackground = false
        let title = Theme.caption("Layers", symbol: "square.stack.3d.up")
        [title, search, scroll].forEach {
            addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            title.topAnchor.constraint(equalTo: topAnchor, constant: 10),
            title.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12),
            search.topAnchor.constraint(equalTo: title.bottomAnchor, constant: 8),
            search.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            search.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -8),
            scroll.topAnchor.constraint(equalTo: search.bottomAnchor, constant: 6),
            scroll.leadingAnchor.constraint(equalTo: leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: trailingAnchor),
            scroll.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
        rebuild()
    }

    required init?(coder: NSCoder) { nil }

    /// The drag item of a layer type (what the library puts on the dragging pasteboard).
    static func pasteboardItem(for type: String) -> NSPasteboardItem {
        let item = NSPasteboardItem()
        item.setString(type, forType: .networkLayer)
        return item
    }

    @objc private func filter() { rebuild() }
    func controlTextDidChange(_ obj: Notification) { rebuild() }

    private func rebuild() {
        let query = search.stringValue.trimmingCharacters(in: .whitespaces).lowercased()
        groups = catalog.categories.compactMap { category in
            let layers = catalog.layers.filter {
                $0.category == category && (query.isEmpty || $0.type.lowercased().contains(query)
                                            || $0.label.lowercased().contains(query) || category.lowercased().contains(query)
                                            || $0.help.lowercased().contains(query))
            }
            guard !layers.isEmpty else { return nil }
            let group = NetworkLibraryItem(category: category, layer: nil)
            group.children = layers.map { NetworkLibraryItem(category: category, layer: $0) }
            return group
        }
        outline.reloadData()
        outline.expandItem(nil, expandChildren: true)
    }

    func outlineView(_ outlineView: NSOutlineView, numberOfChildrenOfItem item: Any?) -> Int {
        (item as? NetworkLibraryItem)?.children.count ?? groups.count
    }

    func outlineView(_ outlineView: NSOutlineView, child index: Int, ofItem item: Any?) -> Any {
        (item as? NetworkLibraryItem)?.children[index] ?? groups[index]
    }

    func outlineView(_ outlineView: NSOutlineView, isItemExpandable item: Any) -> Bool { (item as? NetworkLibraryItem)?.layer == nil }
    func outlineView(_ outlineView: NSOutlineView, isGroupItem item: Any) -> Bool { (item as? NetworkLibraryItem)?.layer == nil }
    func outlineView(_ outlineView: NSOutlineView, shouldSelectItem item: Any) -> Bool { (item as? NetworkLibraryItem)?.layer != nil }

    func outlineView(_ outlineView: NSOutlineView, viewFor tableColumn: NSTableColumn?, item: Any) -> NSView? {
        guard let entry = item as? NetworkLibraryItem else { return nil }
        let tint = Theme.category(entry.category)
        let cell = NSTableCellView()
        let text = NSTextField(labelWithString: "")
        text.lineBreakMode = .byTruncatingTail
        cell.textField = text
        let row: NSStackView
        if let layer = entry.layer {
            text.stringValue = layer.label
            text.font = .systemFont(ofSize: 12)
            let icon = NSImageView(image: NSImage(systemSymbolName: layer.symbol, accessibilityDescription: nil)
                                   ?? NSImage(systemSymbolName: "square", accessibilityDescription: nil)!)
            icon.symbolConfiguration = .init(pointSize: 11.5, weight: .medium)
            icon.contentTintColor = tint
            icon.widthAnchor.constraint(equalToConstant: 18).isActive = true
            row = NSStackView(views: [icon, text])
            let props = layer.props.compactMap { $0["label"] as? String }.joined(separator: ", ")
            cell.toolTip = layer.help.isEmpty ? layer.label : layer.help + (props.isEmpty ? "" : "\n\nProperties: \(props)")
            cell.setAccessibilityLabel("\(layer.label), \(entry.category)")
        } else {
            text.attributedStringValue = NSAttributedString(string: entry.category.uppercased(), attributes: [
                .font: NSFont.systemFont(ofSize: 10.5, weight: .bold), .foregroundColor: tint, .kern: 0.7,
            ])
            let count = NSTextField(labelWithString: String(entry.children.count))
            count.font = .monospacedDigitSystemFont(ofSize: 10, weight: .semibold)
            count.textColor = Theme.muted
            row = NSStackView(views: [text, count])
        }
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 7
        cell.addSubview(row)
        row.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            row.leadingAnchor.constraint(equalTo: cell.leadingAnchor, constant: 2),
            row.trailingAnchor.constraint(lessThanOrEqualTo: cell.trailingAnchor, constant: -4),
            row.centerYAnchor.constraint(equalTo: cell.centerYAnchor),
        ])
        return cell
    }

    func outlineView(_ outlineView: NSOutlineView, pasteboardWriterForItem item: Any) -> NSPasteboardWriting? {
        guard let type = (item as? NetworkLibraryItem)?.layer?.type else { return nil }
        return Self.pasteboardItem(for: type)
    }

    @objc private func doubleClicked() {
        guard let type = (outline.item(atRow: outline.clickedRow) as? NetworkLibraryItem)?.layer?.type else { return }
        onInsert?(type)
    }
}

/// Property mask of the selected layer (name, props from the catalog schema), its shape and help; the network
/// summary when nothing is selected.
final class NetworkInspectorView: NSView, NSTextFieldDelegate {
    /// Rename request; returns a problem description or nil.
    var onRename: ((String, String) -> String?)?
    var onProp: ((String, String, Any) -> Void)?
    var onDeleteEdge: ((NetworkEdge) -> Void)?
    private let header = NSStackView()
    private let icon = NSImageView()
    private let titleLabel = NSTextField(labelWithString: "")
    private let typeLabel = NSTextField(labelWithString: "")
    private let nameField = NSTextField(string: "")
    private let nameRow = NSStackView()
    private let form = NetworkFormSlot(labelWidth: 104)
    private let shapeLabel = NSTextField(wrappingLabelWithString: "")
    private let errorLabel = NSTextField(wrappingLabelWithString: "")
    private let helpLabel = NSTextField(wrappingLabelWithString: "")
    private let deleteEdge = NSButton(title: "Delete Connection", target: nil, action: nil)
    private var nodeID: String?
    private var edge: NetworkEdge?

    init() {
        super.init(frame: .zero)
        icon.symbolConfiguration = .init(pointSize: 16, weight: .semibold)
        titleLabel.font = .systemFont(ofSize: 13, weight: .semibold)
        titleLabel.lineBreakMode = .byTruncatingTail
        typeLabel.font = .systemFont(ofSize: 11)
        typeLabel.textColor = Theme.muted
        let titles = NSStackView(views: [titleLabel, typeLabel])
        titles.orientation = .vertical
        titles.alignment = .leading
        titles.spacing = 1
        header.setViews([icon, titles], in: .leading)
        header.spacing = 9
        let nameLabel = NSTextField(labelWithString: "Name")
        nameLabel.font = .systemFont(ofSize: 11.5)
        nameLabel.textColor = .secondaryLabelColor
        nameLabel.alignment = .right
        nameLabel.widthAnchor.constraint(equalToConstant: 104).isActive = true
        nameField.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        nameField.controlSize = .small
        nameField.delegate = self
        nameField.setAccessibilityLabel("Layer name")
        nameField.toolTip = "Python name of the layer in the generated code"
        nameRow.setViews([nameLabel, nameField], in: .leading)
        nameRow.spacing = 10
        form.onChange = { [weak self] name, value in
            guard let self, let id = self.nodeID else { return }
            self.onProp?(id, name, value)
        }
        for label in [shapeLabel, errorLabel, helpLabel] {
            label.font = .systemFont(ofSize: 11.5)
            label.textColor = Theme.muted
            label.isSelectable = true
        }
        shapeLabel.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        shapeLabel.textColor = .labelColor
        errorLabel.textColor = Theme.danger
        deleteEdge.bezelStyle = .rounded
        deleteEdge.target = self
        deleteEdge.action = #selector(deleteEdgeClicked)
        let stack = NSStackView(views: [header, nameRow, form, shapeLabel, errorLabel, helpLabel, deleteEdge])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 12
        stack.edgeInsets = NSEdgeInsets(top: 12, left: 12, bottom: 12, right: 12)
        stack.setCustomSpacing(16, after: header)
        let document = NetworkFlippedView()
        document.addSubview(stack)
        stack.translatesAutoresizingMaskIntoConstraints = false
        let scroll = scrolling(document)
        scroll.drawsBackground = false
        pin(scroll, in: self)
        document.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            document.topAnchor.constraint(equalTo: scroll.contentView.topAnchor),
            document.leadingAnchor.constraint(equalTo: scroll.contentView.leadingAnchor),
            document.widthAnchor.constraint(equalTo: scroll.contentView.widthAnchor),
            stack.topAnchor.constraint(equalTo: document.topAnchor),
            stack.leadingAnchor.constraint(equalTo: document.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: document.trailingAnchor),
            stack.bottomAnchor.constraint(equalTo: document.bottomAnchor),
            form.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -24),
            nameRow.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -24),
            shapeLabel.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -24),
            errorLabel.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -24),
            helpLabel.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -24),
        ])
    }

    required init?(coder: NSCoder) { nil }

    /// The property form (read by the smoke test).
    var propertyForm: PropertyForm { form.form }

    /// Shows a node, an edge or (both nil) the network summary. `rebuild` false keeps the form (while typing).
    func show(node: NetworkNode?, edge: NetworkEdge?, document: NetworkDocument, check: NetworkCheck?, rebuild: Bool = true) {
        let previous = nodeID
        nodeID = node?.id
        self.edge = node == nil ? edge : nil
        deleteEdge.isHidden = self.edge == nil
        if let node {
            let spec = document.catalog.spec(node.type)
            let tint = Theme.category(spec?.category ?? "")
            icon.image = NSImage(systemSymbolName: spec?.symbol ?? "square", accessibilityDescription: nil)
            icon.contentTintColor = tint
            titleLabel.stringValue = spec?.label ?? node.type
            typeLabel.stringValue = "\(spec?.category ?? "Layer") · \(node.type)"
            nameRow.isHidden = false
            if nameField.currentEditor() == nil || previous != node.id { nameField.stringValue = node.name }
            form.isHidden = false
            if rebuild || previous != node.id {
                form.show(schema: spec?.props ?? [], values: node.props)
            }
            let info = check?.nodes[node.id]
            var lines: [String] = []
            if let shape = info?.shapeText { lines.append("Output shape   \(shape)") }
            if let params = info?.params { lines.append("Parameters     \(params)") }
            let incoming = document.incoming(node.id).compactMap { document.node($0.from)?.name }
            if !incoming.isEmpty { lines.append("Inputs         \(incoming.joined(separator: ", "))") }
            shapeLabel.stringValue = lines.isEmpty ? (check == nil ? "Shapes appear after the network is checked." : "") : lines.joined(separator: "\n")
            shapeLabel.isHidden = shapeLabel.stringValue.isEmpty
            let errors = [info?.error] + (check?.diagnostics.filter { $0.node == node.id }.map(\.message) ?? [])
            let unique = Array(NSOrderedSet(array: errors.compactMap { $0 })) as? [String] ?? []
            errorLabel.stringValue = unique.map { "⚠︎ " + $0 }.joined(separator: "\n")
            errorLabel.isHidden = unique.isEmpty
            helpLabel.stringValue = spec?.help ?? ""
            helpLabel.isHidden = helpLabel.stringValue.isEmpty
            if spec?.props.isEmpty ?? true, !(document.catalog.loaded) {
                helpLabel.stringValue = "The layer library is loading; properties appear when Python is ready."
                helpLabel.isHidden = false
            }
            return
        }
        nameRow.isHidden = true
        form.isHidden = true
        icon.contentTintColor = Theme.accent
        if let edge = self.edge, let from = document.node(edge.from), let to = document.node(edge.to) {
            icon.image = NSImage(systemSymbolName: "arrow.down", accessibilityDescription: nil)
            titleLabel.stringValue = "Connection"
            typeLabel.stringValue = "\(from.name) → \(to.name)"
            let merge = document.catalog.ports(to.type).inputs == NetworkLayerSpec.many
            shapeLabel.stringValue = merge ? "Input \(edge.port + 1) of \(to.name)" : ""
            shapeLabel.isHidden = !merge
            if let shape = check?.nodes[from.id]?.shapeText {
                shapeLabel.stringValue += (merge ? "\n" : "") + "Carries        \(shape)"
                shapeLabel.isHidden = false
            }
            errorLabel.isHidden = true
            helpLabel.stringValue = "Drag from an output port to another layer to add connections. Merge layers "
                + "(Add, Multiply, Concatenate) take several inputs in the order they were connected."
            helpLabel.isHidden = false
            return
        }
        icon.image = NSImage(systemSymbolName: "point.3.connected.trianglepath.dotted", accessibilityDescription: nil)
        titleLabel.stringValue = document.name
        typeLabel.stringValue = "\(document.nodes.count) layers · \(document.edges.count) connections"
        var lines: [String] = []
        if let check {
            lines.append("Parameters     \(check.totalParams)")
            if check.flopsPerSample > 0 { lines.append("Operations     \(NetworkCheck.flopsText(check.flopsPerSample)) per sample") }
        }
        shapeLabel.stringValue = lines.joined(separator: "\n")
        shapeLabel.isHidden = lines.isEmpty
        let problems = check?.diagnostics.map { message -> String in
            let name = message.node.flatMap { document.node($0)?.name }
            return "⚠︎ " + (name.map { "\($0): " } ?? "") + message.message
        } ?? []
        errorLabel.stringValue = problems.joined(separator: "\n")
        errorLabel.isHidden = problems.isEmpty
        helpLabel.stringValue = "Drag layers from the library onto the canvas, or double-click a layer to add it below "
            + "the selection. Connect layers by dragging from the port at the bottom of a layer to another layer. "
            + "Select a layer to edit its properties."
        helpLabel.isHidden = false
    }

    func focusName() {
        guard !nameRow.isHidden else { return }
        window?.makeFirstResponder(nameField)
    }

    func controlTextDidEndEditing(_ obj: Notification) {
        guard let id = nodeID else { return }
        let text = nameField.stringValue.trimmingCharacters(in: .whitespaces)
        if let problem = onRename?(id, text) {
            nameField.textColor = Theme.danger
            nameField.toolTip = problem
        } else {
            nameField.textColor = .controlTextColor
            nameField.toolTip = "Python name of the layer in the generated code"
        }
    }

    @objc private func deleteEdgeClicked() { if let edge { onDeleteEdge?(edge) } }
}

final class NetworkFlippedView: NSView {
    override var isFlipped: Bool { true }
}

/// Library | canvas | inspector.
final class NetworkArchitecturePane: NSView {
    let library = NetworkLibraryView()
    let canvas = NetworkCanvasView(frame: NSRect(x: 0, y: 0, width: 1200, height: 1000))
    let scroll = NSScrollView()
    let inspector = NetworkInspectorView()
    private let zoomLabel = NSTextField(labelWithString: "100 %")

    init() {
        super.init(frame: .zero)
        scroll.documentView = canvas
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = true
        scroll.allowsMagnification = true
        scroll.minMagnification = 0.3
        scroll.maxMagnification = 3
        scroll.borderType = .noBorder
        scroll.drawsBackground = true
        scroll.backgroundColor = Theme.modelBackground
        NotificationCenter.default.addObserver(self, selector: #selector(magnified), name: NSScrollView.didEndLiveMagnifyNotification,
                                               object: scroll)
        let left = NSVisualEffectView()
        left.material = .sidebar
        left.blendingMode = .withinWindow
        pin(library, in: left)
        let right = SurfaceView(fill: Theme.card)
        let caption = Theme.caption("Inspector", symbol: "slider.horizontal.3")
        [caption, inspector].forEach {
            right.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            caption.topAnchor.constraint(equalTo: right.topAnchor, constant: 10),
            caption.leadingAnchor.constraint(equalTo: right.leadingAnchor, constant: 12),
            inspector.topAnchor.constraint(equalTo: caption.bottomAnchor, constant: 2),
            inspector.leadingAnchor.constraint(equalTo: right.leadingAnchor),
            inspector.trailingAnchor.constraint(equalTo: right.trailingAnchor),
            inspector.bottomAnchor.constraint(equalTo: right.bottomAnchor),
        ])
        zoomLabel.font = .monospacedDigitSystemFont(ofSize: 10.5, weight: .semibold)
        zoomLabel.textColor = Theme.muted
        let zoomOut = Theme.iconButton("minus.magnifyingglass", tip: "Zoom out (⌘−)", target: self, action: #selector(zoomOutClicked))
        let zoomIn = Theme.iconButton("plus.magnifyingglass", tip: "Zoom in (⌘+)", target: self, action: #selector(zoomInClicked))
        let fit = Theme.iconButton("arrow.up.left.and.down.right.magnifyingglass", tip: "Fit network (⌘0)", target: self,
                                   action: #selector(fitClicked))
        let zoomBar = SurfaceView(fill: Theme.card, border: Theme.cardBorder, radius: 8)
        let zoomRow = NSStackView(views: [zoomOut, zoomLabel, zoomIn, fit])
        zoomRow.spacing = 4
        zoomRow.edgeInsets = NSEdgeInsets(top: 3, left: 6, bottom: 3, right: 6)
        pin(zoomRow, in: zoomBar)
        let center = NSView()
        [scroll, zoomBar].forEach {
            center.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            scroll.topAnchor.constraint(equalTo: center.topAnchor),
            scroll.leadingAnchor.constraint(equalTo: center.leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: center.trailingAnchor),
            scroll.bottomAnchor.constraint(equalTo: center.bottomAnchor),
            zoomBar.trailingAnchor.constraint(equalTo: center.trailingAnchor, constant: -12),
            zoomBar.bottomAnchor.constraint(equalTo: center.bottomAnchor, constant: -12),
        ])
        let split = NSSplitView()
        split.isVertical = true
        split.dividerStyle = .thin
        split.addArrangedSubview(left)
        split.addArrangedSubview(center)
        split.addArrangedSubview(right)
        split.setHoldingPriority(.defaultHigh, forSubviewAt: 0)
        split.setHoldingPriority(.defaultLow, forSubviewAt: 1)
        split.setHoldingPriority(.defaultHigh, forSubviewAt: 2)
        pin(split, in: self)
        NSLayoutConstraint.activate([
            left.widthAnchor.constraint(greaterThanOrEqualToConstant: 170),
            left.widthAnchor.constraint(lessThanOrEqualToConstant: 320),
            center.widthAnchor.constraint(greaterThanOrEqualToConstant: 320),
            right.widthAnchor.constraint(greaterThanOrEqualToConstant: 240),
            right.widthAnchor.constraint(lessThanOrEqualToConstant: 420),
            left.widthAnchor.constraint(equalToConstant: 210).withPriority(.defaultLow),
            right.widthAnchor.constraint(equalToConstant: 290).withPriority(.defaultLow),
        ])
    }

    required init?(coder: NSCoder) { nil }

    private var visibleCenter: CGPoint {
        let visible = scroll.contentView.bounds
        return CGPoint(x: visible.midX, y: visible.midY)
    }

    func zoomIn() { scroll.setMagnification(min(scroll.magnification * 1.25, scroll.maxMagnification), centeredAt: visibleCenter); magnified() }
    func zoomOut() { scroll.setMagnification(max(scroll.magnification / 1.25, scroll.minMagnification), centeredAt: visibleCenter); magnified() }

    func zoomToFit() {
        let content = canvas.contentBounds
        guard !content.isNull else { scroll.magnification = 1; magnified(); return }
        scroll.magnify(toFit: content.insetBy(dx: -50, dy: -50))
        if scroll.magnification > 1.2 { scroll.setMagnification(1.2, centeredAt: CGPoint(x: content.midX, y: content.midY)) }
        magnified()
    }

    @objc private func magnified() { zoomLabel.stringValue = String(format: "%.0f %%", scroll.magnification * 100) }
    @objc private func zoomInClicked() { zoomIn() }
    @objc private func zoomOutClicked() { zoomOut() }
    @objc private func fitClicked() { zoomToFit() }
}
