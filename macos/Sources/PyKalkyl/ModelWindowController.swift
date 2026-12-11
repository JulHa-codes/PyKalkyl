import AppKit
import UniformTypeIdentifiers

/// Window that forwards the editor's key equivalents before the main menu sees them.
private final class ModelWindow: NSWindow {
    weak var editor: ModelWindowController?

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        if let editor, flags.contains(.command), !flags.contains(.control), !flags.contains(.option),
           let key = event.charactersIgnoringModifiers?.lowercased() {
            let shift = flags.contains(.shift)
            switch key {
            case "s":
                if shift { editor.saveModelAs() } else { editor.saveModel() }
                return true
            case "r" where !shift:
                editor.canvas.rotateBlocks(nil)
                return true
            case "i" where shift:
                editor.canvas.flipBlocks(nil)
                return true
            case "=", "+": editor.zoomIn(); return true
            case "-": editor.zoomOut(); return true
            case "0": editor.zoomToFit(); return true
            default: break
            }
        }
        return super.performKeyEquivalent(with: event)
    }
}

/// Graphical block diagram editor (MODELING.md, desktop editor).
final class ModelWindowController: NSWindowController, NSWindowDelegate, ModelCanvasDelegate, NSToolbarDelegate,
    NSOutlineViewDataSource, NSOutlineViewDelegate, NSSearchFieldDelegate {

    static let fileExtensions = ["pkmodel", "xml", "mplmodel"]  // .mplmodel: files saved by earlier versions

    private let request: IDERequest
    private let onOpen: (URL?) -> Void
    private let onClose: (ModelWindowController) -> Void
    private(set) var fileURL: URL?
    private(set) var model: ModelDocument
    private(set) var library = ModelLibrary.builtin
    private var path: [String] = []
    let undo = UndoManager()
    let canvas = ModelCanvasView(frame: NSRect(x: 0, y: 0, width: 1600, height: 1200))
    private let scroll = NSScrollView()
    private let sidebar = NSOutlineView()
    private let search = NSSearchField()
    private let breadcrumb = NSStackView()
    private let status = NSTextField(wrappingLabelWithString: "")
    private let statusIcon = NSImageView()
    private let blockCount = NSTextField(labelWithString: "")
    private var groups: [LibraryItem] = []
    private var errorPaths: Set<String> = []
    private(set) var scopes: [String: ModelScopeWindowController] = [:]
    private(set) var busy = false
    /// Signal widths from the last validation, keyed by flattened "block:output".
    private var signalWidths: [String: Int] = [:]
    /// Open chart editors keyed by the dotted path of their StateMachine block.
    private(set) var charts: [String: ChartWindowController] = [:]

    var isEdited: Bool { window?.isDocumentEdited ?? false }

    /// Opens a model file, or a new empty model when `url` is nil. Unfinished
    /// (draft) diagrams load as they are; validation reports what is missing.
    convenience init(url: URL?, request: @escaping IDERequest, onOpen: @escaping (URL?) -> Void,
                     onClose: @escaping (ModelWindowController) -> Void) throws {
        var document = ModelDocument()
        if let url {
            document = try ModelDocument(data: Data(contentsOf: url))
            let stem = url.deletingPathExtension().lastPathComponent
            if document.name == "untitled", ModelDocument.isIdentifier(stem) { document.name = stem }
        }
        self.init(document: document, url: url, edited: false, request: request, onOpen: onOpen, onClose: onClose)
    }

    /// Opens a model sent by the worker (`model_open` event from `open_model`).
    convenience init(xml: String, name: String, url: URL?, request: @escaping IDERequest,
                     onOpen: @escaping (URL?) -> Void, onClose: @escaping (ModelWindowController) -> Void) throws {
        let document = try ModelDocument(data: Data(xml.utf8))
        if document.name == "untitled", ModelDocument.isIdentifier(name) { document.name = name }
        self.init(document: document, url: url, edited: Self.differsFromDisk(xml, url: url), request: request,
                  onOpen: onOpen, onClose: onClose)
    }

    init(document: ModelDocument, url: URL?, edited: Bool, request: @escaping IDERequest,
         onOpen: @escaping (URL?) -> Void, onClose: @escaping (ModelWindowController) -> Void) {
        self.request = request
        self.onOpen = onOpen
        self.onClose = onClose
        model = document
        fileURL = url?.standardizedFileURL
        let window = ModelWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1100, height: 720),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered, defer: false
        )
        window.minSize = NSSize(width: 640, height: 400)
        window.tabbingMode = .disallowed
        super.init(window: window)
        window.editor = self
        window.delegate = self
        model.prepareLayout(library: library)
        build()
        window.center()
        updateTitle()
        window.isDocumentEdited = edited
        showSystem()
        loadLibrary()
    }

    /// Whether `xml` describes a different model than the file at `url` (unsaved console changes).
    private static func differsFromDisk(_ xml: String, url: URL?) -> Bool {
        guard let url else { return false }
        guard let data = try? Data(contentsOf: url), let disk = try? ModelDocument(data: data),
              let sent = try? ModelDocument(data: Data(xml.utf8)) else { return true }
        return disk.xmlString() != sent.xmlString()
    }

    /// Replaces the diagram with a version sent by the worker, keeping unsaved edits.
    /// Returns false when the window has unsaved changes and was left unchanged.
    @discardableResult
    func reload(xml: String, name: String, url: URL?) -> Bool {
        guard !isEdited else {
            setStatus("open_model: \(name) has unsaved changes here; the console version was not loaded.", error: true)
            return false
        }
        guard let document = try? ModelDocument(data: Data(xml.utf8)) else {
            setStatus("open_model sent a model that could not be read.", error: true)
            return false
        }
        if document.name == "untitled", ModelDocument.isIdentifier(name) { document.name = name }
        document.prepareLayout(library: library)
        let before = model.xmlString()
        if before != document.xmlString() {
            undo.registerUndo(withTarget: self) { $0.restore(before, "Reload Model") }
            undo.setActionName("Reload Model")
        }
        model = document
        if let url { fileURL = url.standardizedFileURL }
        window?.isDocumentEdited = Self.differsFromDisk(xml, url: fileURL)
        signalWidths.removeAll()
        errorPaths.removeAll()
        updateTitle()
        showSystem()
        setStatus("Opened \(name) from the console.")
        return true
    }

    required init?(coder: NSCoder) { nil }

    // MARK: Layout

    private func build() {
        guard let window, let content = window.contentView else { return }
        let toolbar = NSToolbar(identifier: "PyKalkyl.ModelStudio")
        toolbar.delegate = self
        toolbar.displayMode = .iconOnly
        toolbar.allowsUserCustomization = true
        toolbar.autosavesConfiguration = true
        window.toolbar = toolbar
        window.toolbarStyle = .unified
        window.backgroundColor = Theme.modelBackground

        search.placeholderString = "Search blocks"
        search.delegate = self
        search.target = self
        search.action = #selector(filterLibrary)
        search.setAccessibilityLabel("Search blocks")
        let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("block"))
        column.title = "Library"
        sidebar.addTableColumn(column)
        sidebar.outlineTableColumn = column
        sidebar.headerView = nil
        sidebar.style = .sourceList
        sidebar.rowSizeStyle = .custom
        sidebar.rowHeight = 26
        sidebar.intercellSpacing = NSSize(width: 0, height: 2)
        sidebar.dataSource = self
        sidebar.delegate = self
        sidebar.target = self
        sidebar.doubleAction = #selector(insertLibrarySelection)
        sidebar.setDraggingSourceOperationMask(.copy, forLocal: false)
        sidebar.setAccessibilityLabel("Block library")
        let sidebarScroll = NSScrollView()
        sidebarScroll.documentView = sidebar
        sidebarScroll.hasVerticalScroller = true
        sidebarScroll.drawsBackground = false
        let left = NSVisualEffectView()
        left.material = .sidebar
        left.blendingMode = .behindWindow
        let libraryTitle = Theme.caption("Block Library", symbol: "square.grid.2x2")
        [libraryTitle].forEach {
            left.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            libraryTitle.topAnchor.constraint(equalTo: left.topAnchor, constant: 10),
            libraryTitle.leadingAnchor.constraint(equalTo: left.leadingAnchor, constant: 12),
        ])
        [search, sidebarScroll].forEach {
            left.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }

        breadcrumb.orientation = .horizontal
        breadcrumb.spacing = 2
        breadcrumb.alignment = .centerY
        breadcrumb.setAccessibilityLabel("System path")
        canvas.delegate = self
        scroll.documentView = canvas
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = true
        scroll.allowsMagnification = true
        scroll.minMagnification = 0.25
        scroll.maxMagnification = 4
        scroll.borderType = .noBorder
        scroll.drawsBackground = true
        scroll.backgroundColor = Theme.modelBackground
        status.textColor = Theme.muted
        status.font = .systemFont(ofSize: 11.5, weight: .medium)
        status.maximumNumberOfLines = 4
        status.lineBreakMode = .byTruncatingTail
        status.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        statusIcon.image = NSImage(systemSymbolName: "info.circle", accessibilityDescription: nil)
        statusIcon.symbolConfiguration = .init(pointSize: 12, weight: .semibold)
        statusIcon.contentTintColor = Theme.accent
        statusIcon.setContentHuggingPriority(.required, for: .horizontal)
        blockCount.font = .monospacedDigitSystemFont(ofSize: 10.5, weight: .semibold)
        blockCount.textColor = Theme.muted
        blockCount.setContentHuggingPriority(.required, for: .horizontal)
        let pathBar = SurfaceView(fill: Theme.card)
        let separator = SurfaceView(fill: Theme.cardBorder)
        // Floating status card over the bottom of the canvas.
        let hud = SurfaceView(fill: Theme.card, border: Theme.cardBorder, radius: 10)
        let hudRow = NSStackView(views: [statusIcon, status, blockCount])
        hudRow.orientation = .horizontal
        hudRow.alignment = .centerY
        hudRow.spacing = 8
        pin(hudRow, in: hud, inset: 0)
        hudRow.edgeInsets = NSEdgeInsets(top: 7, left: 10, bottom: 7, right: 12)
        hud.shadow = {
            let shadow = NSShadow()
            shadow.shadowColor = NSColor.black.withAlphaComponent(0.18)
            shadow.shadowBlurRadius = 10
            shadow.shadowOffset = NSSize(width: 0, height: -3)
            return shadow
        }()
        let right = NSView()
        [pathBar, breadcrumb, separator, scroll, hud].forEach {
            right.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            pathBar.topAnchor.constraint(equalTo: right.topAnchor),
            pathBar.leadingAnchor.constraint(equalTo: right.leadingAnchor),
            pathBar.trailingAnchor.constraint(equalTo: right.trailingAnchor),
            pathBar.bottomAnchor.constraint(equalTo: separator.topAnchor),
            separator.heightAnchor.constraint(equalToConstant: 1),
            hud.leadingAnchor.constraint(equalTo: right.leadingAnchor, constant: 14),
            hud.trailingAnchor.constraint(lessThanOrEqualTo: right.trailingAnchor, constant: -14),
            hud.bottomAnchor.constraint(equalTo: right.bottomAnchor, constant: -14),
            scroll.bottomAnchor.constraint(equalTo: right.bottomAnchor),
        ])

        let split = NSSplitView()
        split.isVertical = true
        split.dividerStyle = .thin
        split.addArrangedSubview(left)
        split.addArrangedSubview(right)
        split.setHoldingPriority(.defaultHigh, forSubviewAt: 0)
        split.translatesAutoresizingMaskIntoConstraints = false
        content.addSubview(split)
        NSLayoutConstraint.activate([
            split.topAnchor.constraint(equalTo: content.topAnchor),
            split.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            split.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            split.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            left.widthAnchor.constraint(greaterThanOrEqualToConstant: 170),
            left.widthAnchor.constraint(lessThanOrEqualToConstant: 360),
            right.widthAnchor.constraint(greaterThanOrEqualToConstant: 360),
            search.topAnchor.constraint(equalTo: libraryTitle.bottomAnchor, constant: 8),
            search.leadingAnchor.constraint(equalTo: left.leadingAnchor, constant: 8),
            search.trailingAnchor.constraint(equalTo: left.trailingAnchor, constant: -8),
            sidebarScroll.topAnchor.constraint(equalTo: search.bottomAnchor, constant: 6),
            sidebarScroll.leadingAnchor.constraint(equalTo: left.leadingAnchor),
            sidebarScroll.trailingAnchor.constraint(equalTo: left.trailingAnchor),
            sidebarScroll.bottomAnchor.constraint(equalTo: left.bottomAnchor),
            breadcrumb.topAnchor.constraint(equalTo: right.topAnchor, constant: 7),
            breadcrumb.leadingAnchor.constraint(equalTo: right.leadingAnchor, constant: 10),
            breadcrumb.trailingAnchor.constraint(lessThanOrEqualTo: right.trailingAnchor, constant: -10),
            breadcrumb.heightAnchor.constraint(equalToConstant: 24),
            separator.topAnchor.constraint(equalTo: breadcrumb.bottomAnchor, constant: 7),
            separator.leadingAnchor.constraint(equalTo: right.leadingAnchor),
            separator.trailingAnchor.constraint(equalTo: right.trailingAnchor),
            scroll.topAnchor.constraint(equalTo: separator.bottomAnchor),
            scroll.leadingAnchor.constraint(equalTo: right.leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: right.trailingAnchor),
        ])
        DispatchQueue.main.async { split.setPosition(230, ofDividerAt: 0) }
        rebuildGroups()
        window.initialFirstResponder = canvas
    }

    private func updateTitle() {
        guard let window else { return }
        window.title = fileURL?.lastPathComponent ?? "\(model.name) (Model)"
        window.representedURL = fileURL
    }

    private func setStatus(_ text: String, error: Bool = false) {
        status.stringValue = text
        status.textColor = error ? Theme.danger : .labelColor
        let symbol = error ? "exclamation.triangle.fill"
            : text.hasPrefix("Model is valid") || text.hasPrefix("Saved") || text.hasPrefix("Wrote") ? "checkmark.circle.fill"
            : text.hasPrefix("Simulated") ? "waveform.path.ecg" : text.hasSuffix("…") ? "hourglass" : "info.circle"
        statusIcon.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
        statusIcon.contentTintColor = error ? Theme.danger : symbol == "checkmark.circle.fill" ? Theme.success : Theme.accent
    }

    // MARK: Library sidebar

    private func loadLibrary() {
        request("model_library", [:]) { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(value):
                guard let loaded = ModelLibrary(result: value), !loaded.blocks.isEmpty else { return }
                self.library = loaded
                self.model.prepareLayout(library: loaded)
                self.rebuildGroups()
                self.canvas.needsDisplay = true
            case .failure:
                // The built-in table from MODELING.md stays in use until the worker is ready.
                break
            }
        }
    }

    @objc private func filterLibrary() { rebuildGroups() }

    func controlTextDidChange(_ obj: Notification) { rebuildGroups() }

    private func rebuildGroups() {
        let query = search.stringValue.trimmingCharacters(in: .whitespaces).lowercased()
        groups = library.categories.compactMap { category in
            let blocks = library.blocks.filter {
                $0.category == category && (query.isEmpty || $0.type.lowercased().contains(query)
                                            || category.lowercased().contains(query))
            }
            guard !blocks.isEmpty else { return nil }
            let group = LibraryItem(category: category, type: nil)
            group.children = blocks.map { LibraryItem(category: category, type: $0.type) }
            return group
        }
        sidebar.reloadData()
        sidebar.expandItem(nil, expandChildren: true)
    }

    func outlineView(_ outlineView: NSOutlineView, numberOfChildrenOfItem item: Any?) -> Int {
        guard let item = item as? LibraryItem else { return groups.count }
        return item.children.count
    }

    func outlineView(_ outlineView: NSOutlineView, child index: Int, ofItem item: Any?) -> Any {
        guard let item = item as? LibraryItem else { return groups[index] }
        return item.children[index]
    }

    func outlineView(_ outlineView: NSOutlineView, isItemExpandable item: Any) -> Bool { (item as? LibraryItem)?.type == nil }
    func outlineView(_ outlineView: NSOutlineView, isGroupItem item: Any) -> Bool { (item as? LibraryItem)?.type == nil }
    func outlineView(_ outlineView: NSOutlineView, shouldSelectItem item: Any) -> Bool { (item as? LibraryItem)?.type != nil }

    func outlineView(_ outlineView: NSOutlineView, viewFor tableColumn: NSTableColumn?, item: Any) -> NSView? {
        guard let entry = item as? LibraryItem else { return nil }
        let tint = Theme.category(entry.category)
        let cell = NSTableCellView()
        let text = NSTextField(labelWithString: "")
        text.lineBreakMode = .byTruncatingTail
        cell.textField = text
        let row: NSStackView
        if let type = entry.type {
            text.stringValue = type
            text.font = .systemFont(ofSize: 12)
            // Small chip in the category colour, like the accent band on the canvas.
            let chip = SurfaceView(fill: tint.withAlphaComponent(0.16), border: tint.withAlphaComponent(0.55), radius: 4)
            chip.widthAnchor.constraint(equalToConstant: 16).isActive = true
            chip.heightAnchor.constraint(equalToConstant: 12).isActive = true
            let band = SurfaceView(fill: tint, radius: 0)
            chip.addSubview(band)
            band.translatesAutoresizingMaskIntoConstraints = false
            NSLayoutConstraint.activate([
                band.leadingAnchor.constraint(equalTo: chip.leadingAnchor),
                band.topAnchor.constraint(equalTo: chip.topAnchor),
                band.bottomAnchor.constraint(equalTo: chip.bottomAnchor),
                band.widthAnchor.constraint(equalToConstant: 3),
            ])
            row = NSStackView(views: [chip, text])
            let names = library.spec(type)?.params.map(\.name).joined(separator: ", ") ?? ""
            cell.toolTip = names.isEmpty ? type : "\(type) (\(names))"
        } else {
            text.attributedStringValue = NSAttributedString(string: entry.category.uppercased(), attributes: [
                .font: NSFont.systemFont(ofSize: 10.5, weight: .bold), .foregroundColor: tint, .kern: 0.7,
            ])
            let icon = NSImageView(image: NSImage(systemSymbolName: Theme.categorySymbol(entry.category),
                                                  accessibilityDescription: nil) ?? NSImage())
            icon.symbolConfiguration = .init(pointSize: 10.5, weight: .bold)
            icon.contentTintColor = tint
            let count = NSTextField(labelWithString: String(entry.children.count))
            count.font = .monospacedDigitSystemFont(ofSize: 10, weight: .semibold)
            count.textColor = Theme.muted
            row = NSStackView(views: [icon, text, count])
            cell.toolTip = nil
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
        guard let type = (item as? LibraryItem)?.type else { return nil }
        let entry = NSPasteboardItem()
        entry.setString(type, forType: .modelBlockType)
        return entry
    }

    @objc private func insertLibrarySelection() {
        guard let type = (sidebar.item(atRow: sidebar.clickedRow) as? LibraryItem)?.type else { return }
        let visible = canvas.visibleRect
        let offset = CGFloat(currentSystem.blocks.count % 8) * 16
        canvasInsert(type: type, at: CGPoint(x: visible.midX - 35 + offset, y: visible.midY - 22 + offset))
        window?.makeFirstResponder(canvas)
    }

    // MARK: Navigation

    var currentSystem: ModelSystem {
        var system = model.root
        for id in path {
            guard let inner = system.block(id)?.system else { break }
            system = inner
        }
        return system
    }

    private func showSystem() {
        // Drop path entries that no longer exist (after undo, for example).
        var system = model.root
        var valid: [String] = []
        for id in path {
            guard let inner = system.block(id)?.system else { break }
            valid.append(id)
            system = inner
        }
        path = valid
        canvas.system = system
        refreshCharts()
        canvas.updateSize()
        refreshErrorMarks()
        refreshSignalWidths()
        breadcrumb.arrangedSubviews.forEach { $0.removeFromSuperview() }
        let names = [model.name] + path
        for (index, name) in names.enumerated() {
            if index > 0 {
                let arrow = NSImageView(image: NSImage(systemSymbolName: "chevron.compact.right",
                                                       accessibilityDescription: nil) ?? NSImage())
                arrow.contentTintColor = Theme.muted
                breadcrumb.addArrangedSubview(arrow)
            }
            let current = index == names.count - 1
            let button = NSButton(title: name, target: self, action: #selector(breadcrumbClicked))
            button.bezelStyle = .accessoryBarAction
            button.image = NSImage(systemSymbolName: index == 0 ? "point.3.connected.trianglepath.dotted" : "square.on.square",
                                   accessibilityDescription: nil)
            button.imagePosition = .imageLeading
            button.contentTintColor = current ? Theme.accent : Theme.muted
            button.tag = index
            button.font = .systemFont(ofSize: 12, weight: current ? .semibold : .regular)
            button.toolTip = index == 0 ? "Model root" : "Submodel \(name)"
            breadcrumb.addArrangedSubview(button)
        }
        updateBlockCount()
    }

    private func updateBlockCount() {
        let system = currentSystem
        let blocks = system.blocks.count
        blockCount.stringValue = "\(blocks) block\(blocks == 1 ? "" : "s") · \(system.connections.count) lines"
    }

    @objc private func breadcrumbClicked(_ sender: NSButton) {
        path = Array(path.prefix(sender.tag))
        showSystem()
    }

    @objc func goUp() {
        guard !path.isEmpty else { return }
        path.removeLast()
        showSystem()
    }

    // MARK: Canvas delegate and editing

    func canvasSnapshot() -> String { model.xmlString() }

    func canvasDidChange(_ actionName: String, before: String) {
        undo.registerUndo(withTarget: self) { $0.restore(before, actionName) }
        undo.setActionName(actionName)
        window?.isDocumentEdited = true
        errorPaths.removeAll()
        refreshErrorMarks()
        updateBlockCount()
    }

    private func restore(_ xml: String, _ actionName: String) {
        let current = model.xmlString()
        undo.registerUndo(withTarget: self) { $0.restore(current, actionName) }
        undo.setActionName(actionName)
        guard let restored = try? ModelDocument(data: Data(xml.utf8)) else { return }
        restored.prepareLayout(library: library)
        model = restored
        window?.isDocumentEdited = true
        updateTitle()
        showSystem()
    }

    private func edit(_ actionName: String, _ body: () -> Void) {
        let before = model.xmlString()
        body()
        canvasDidChange(actionName, before: before)
        canvas.updateSize()
        canvas.needsDisplay = true
    }

    func canvasInsert(type: String, at point: CGPoint) {
        let system = currentSystem
        let block = ModelBlock(id: system.uniqueID(base: type), type: type,
                               params: library.initialParams(for: type, in: system))
        if type == "Submodel" {
            let inner = ModelSystem()
            let input = ModelBlock(id: "in1", type: "Input", x: 40, y: 80, params: [ModelParam(name: "port", value: "1")])
            let output = ModelBlock(id: "out1", type: "Output", x: 240, y: 80, params: [ModelParam(name: "port", value: "1")])
            inner.blocks = [input, output]
            inner.connections = [ModelConnection(from: "in1", output: 1, to: "out1", input: 1)]
            for item in inner.blocks { item.frame.size = library.defaultSize(for: item, in: inner) }
            block.system = inner
        }
        if type == "StateMachine" { block.chart = ChartModel() }
        let size = library.defaultSize(for: block, in: system)
        block.frame = CGRect(x: max(0, (point.x - size.width / 2) / 10).rounded() * 10,
                             y: max(0, (point.y - size.height / 2) / 10).rounded() * 10,
                             width: size.width, height: size.height)
        edit("Add \(type)") { system.blocks.append(block) }
        canvas.select([block.id])
    }

    func canvasOpen(_ block: ModelBlock) {
        if block.type == "Submodel", block.system != nil {
            path.append(block.id)
            showSystem()
        } else if block.type == "StateMachine" {
            openChart(block)
        } else {
            editParameters(block)
        }
    }

    func canvasShowParameters(_ block: ModelBlock) { editParameters(block) }

    func canvasSelectionChanged() {
        let selection = canvas.selection
        if selection.count == 1, let id = selection.first, let block = currentSystem.block(id) {
            let params = block.params.map { "\($0.name)=\($0.value)" }.joined(separator: ", ")
            setStatus("\(block.id) (\(block.type))" + (params.isEmpty ? "" : ": \(params)"))
        } else if selection.count > 1 {
            setStatus("\(selection.count) blocks selected")
        }
    }

    /// Removes lines that point at ports a block no longer has.
    private func pruneConnections(_ system: ModelSystem) {
        system.connections.removeAll { line in
            guard let source = system.block(line.from), let target = system.block(line.to) else { return true }
            return line.output > library.ports(of: source).outputs || line.input > library.ports(of: target).inputs
        }
    }

    private func editParameters(_ block: ModelBlock) {
        guard let window else { return }
        let system = currentSystem
        let spec = library.spec(block.type)
        var names = spec?.params.map(\.name) ?? []
        for param in block.params where !names.contains(param.name) { names.append(param.name) }
        let alert = NSAlert()
        alert.messageText = "\(block.type) Parameters"
        alert.informativeText = names.isEmpty ? "This block has no parameters." :
            "Numbers use matrix literal syntax, vectors as [1 2 3]. A numeric field may also name a workspace "
            + "variable (K, plant.num); its value is read when the model runs. Empty fields use the library default."
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        var rows: [[NSView]] = []
        func field(_ value: String, placeholder: String) -> NSTextField {
            let field = NSTextField(string: value)
            field.placeholderString = placeholder
            field.widthAnchor.constraint(equalToConstant: 240).isActive = true
            return field
        }
        let idField = field(block.id, placeholder: "identifier")
        rows.append([NSTextField(labelWithString: "Block ID:"), idField])
        var fields: [(String, NSTextField)] = []
        for name in names {
            let defaultValue = spec?.params.first { $0.name == name }?.value ?? ""
            let input = field(block.param(name) ?? "", placeholder: defaultValue.isEmpty ? "required" : defaultValue)
            input.setAccessibilityLabel(name)
            fields.append((name, input))
            rows.append([NSTextField(labelWithString: "\(name):"), input])
        }
        let sampleField = field(block.sampleTime ?? "", placeholder: "inherited")
        if block.type != "Submodel" {
            rows.append([NSTextField(labelWithString: "Sample time:"), sampleField])
        }
        let grid = NSGridView(views: rows)
        grid.column(at: 0).xPlacement = .trailing
        grid.rowSpacing = 6
        grid.frame.size = grid.fittingSize
        alert.accessoryView = grid
        alert.window.initialFirstResponder = fields.first?.1 ?? idField
        alert.beginSheetModal(for: window) { [weak self] response in
            guard let self, response == .alertFirstButtonReturn else { return }
            let newID = idField.stringValue.trimmingCharacters(in: .whitespaces)
            if newID != block.id {
                guard ModelDocument.isIdentifier(newID), system.block(newID) == nil else {
                    self.setStatus("“\(newID)” is not a valid, unused block ID.", error: true)
                    NSSound.beep()
                    return
                }
            }
            self.edit("Change Parameters") {
                if newID != block.id { system.rename(block.id, to: newID) }
                for (name, input) in fields {
                    let value = input.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
                    block.setParam(name, value.isEmpty ? nil : value)
                }
                let sample = sampleField.stringValue.trimmingCharacters(in: .whitespaces)
                block.sampleTime = sample.isEmpty ? nil : sample
                let size = self.library.defaultSize(for: block, in: system)
                if block.direction.isVertical { block.width = max(block.width, size.width) }
                else { block.height = max(block.height, size.height) }
                self.pruneConnections(system)
            }
            self.showSystem()
            self.canvas.select([newID])
            if block.type == "FMU" { self.refreshFMUPorts(block) }
        }
    }

    /// Reads the inputs and outputs of an FMU block's file and updates its port counts.
    private func refreshFMUPorts(_ block: ModelBlock) {
        guard let file = block.param("file"), !file.isEmpty else { return }
        request("model_fmu_info", ["path": file]) { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(value):
                let inputs = (value["inputs"] as? [Any])?.count ?? 0
                let outputs = (value["outputs"] as? [Any])?.count ?? 0
                guard block.param("inputs") != String(inputs) || block.param("outputs") != String(outputs) else { return }
                self.edit("Update FMU Ports") {
                    block.setParam("inputs", String(inputs))
                    block.setParam("outputs", String(outputs))
                    self.pruneConnections(self.currentSystem)
                }
                self.showSystem()
                self.setStatus("FMU \(value["name"] as? String ?? file): \(inputs) input(s), \(outputs) output(s).")
            case let .failure(error):
                self.setStatus(Self.cleanError(error.localizedDescription), error: true)
            }
        }
    }

    // MARK: Chart editors (M31, section 6)

    /// Block at a path of IDs from the root (submodels first, the block last).
    func block(at blockPath: [String]) -> ModelBlock? {
        var system = model.root
        for id in blockPath.dropLast() {
            guard let inner = system.block(id)?.system else { return nil }
            system = inner
        }
        return blockPath.last.flatMap { system.block($0) }
    }

    private func system(at blockPath: [String]) -> ModelSystem? {
        var system = model.root
        for id in blockPath.dropLast() {
            guard let inner = system.block(id)?.system else { return nil }
            system = inner
        }
        return system
    }

    /// Opens (or brings to front) the chart editor of a StateMachine block of the current system.
    @discardableResult
    func openChart(_ block: ModelBlock) -> ChartWindowController? {
        let blockPath = path + [block.id]
        let key = blockPath.joined(separator: ".")
        if let existing = charts[key] {
            existing.showWindow(nil)
            return existing
        }
        if block.chart == nil { block.chart = ChartModel() }
        let controller = ChartWindowController(parent: self, blockPath: blockPath) { [weak self] closed in
            guard let self else { return }
            for (key, value) in self.charts where value === closed { self.charts.removeValue(forKey: key) }
        }
        charts[key] = controller
        controller.showWindow(nil)
        return controller
    }

    /// Re-reads every chart editor after the document was replaced (undo, reload, rename).
    private func refreshCharts() {
        for (key, controller) in charts {
            if let block = block(at: controller.blockPath), block.type == "StateMachine", block.chart != nil {
                controller.reload()
            } else {
                charts.removeValue(forKey: key)
                controller.close()
            }
        }
    }

    /// Applies a chart edit as one undoable change of the model document. The chart switches to its canonical
    /// form, lines to ports the chart no longer has are removed, and the canvas is redrawn.
    func editChart(at blockPath: [String], _ actionName: String, _ body: (ChartModel) -> Void) {
        guard let block = block(at: blockPath), let system = system(at: blockPath) else { return }
        let chart = block.chart ?? ChartModel()
        edit(actionName) {
            block.chart = chart
            body(chart)
            chart.raw = nil
            pruneConnections(system)
        }
    }

    /// `model_validate` with `draft: true` on the current document (chart editor live validation).
    func validateDraft(completion: @escaping (Result<[String], Error>) -> Void) {
        request("model_validate", ["xml": model.xmlString(), "draft": true]) { result in
            switch result {
            case let .success(value):
                completion(.success((value["errors"] as? [Any] ?? []).map { Self.cleanError("\($0)") }))
            case let .failure(error):
                completion(.failure(error))
            }
        }
    }

    // MARK: Model configuration

    @objc func editConfiguration() {
        guard let window else { return }
        let alert = NSAlert()
        alert.messageText = "Model Configuration"
        alert.informativeText = "Fixed-step solver settings used by Validate, Simulate and code export. "
            + "External input names a workspace variable [t, u1, …, un] (or a struct with time and values) "
            + "that drives the top-level Input blocks during simulation."
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        func field(_ value: String) -> NSTextField {
            let field = NSTextField(string: value)
            field.widthAnchor.constraint(equalToConstant: 180).isActive = true
            return field
        }
        let name = field(model.name)
        let solver = NSPopUpButton()
        solver.addItems(withTitles: ModelDocument.solvers)
        if !ModelDocument.solvers.contains(model.solver) { solver.addItem(withTitle: model.solver) }
        solver.selectItem(withTitle: model.solver)
        let step = field(model.fixedStep), start = field(model.startTime), stop = field(model.stopTime)
        let external = field(model.externalInput)
        external.placeholderString = "none (workspace variable)"
        external.setAccessibilityLabel("External input")
        let grid = NSGridView(views: [
            [NSTextField(labelWithString: "Model name:"), name],
            [NSTextField(labelWithString: "Solver:"), solver],
            [NSTextField(labelWithString: "Fixed step size:"), step],
            [NSTextField(labelWithString: "Start time:"), start],
            [NSTextField(labelWithString: "Stop time:"), stop],
            [NSTextField(labelWithString: "External input:"), external],
        ])
        grid.column(at: 0).xPlacement = .trailing
        grid.rowSpacing = 6
        grid.frame.size = grid.fittingSize
        alert.accessoryView = grid
        alert.beginSheetModal(for: window) { [weak self] response in
            guard let self, response == .alertFirstButtonReturn else { return }
            let values = [step, start, stop].map { $0.stringValue.trimmingCharacters(in: .whitespaces) }
            let numbers = values.map { Double($0) }
            guard let h = numbers[0], let t0 = numbers[1], let t1 = numbers[2], h > 0, t1 > t0,
                  h.isFinite, t0.isFinite, t1.isFinite else {
                self.setStatus("Step size must be positive and the stop time must exceed the start time.", error: true)
                NSSound.beep()
                return
            }
            let externalName = external.stringValue.trimmingCharacters(in: .whitespaces)
            guard ModelDocument.isWorkspaceName(externalName) else {
                self.setStatus("External input must be a workspace variable name such as u_in or data.u.", error: true)
                NSSound.beep()
                return
            }
            let newName = name.stringValue.trimmingCharacters(in: .whitespaces)
            self.edit("Model Configuration") {
                self.model.externalInput = externalName
                if ModelDocument.isIdentifier(newName) { self.model.name = newName }
                self.model.solver = solver.titleOfSelectedItem ?? "ode4"
                self.model.fixedStep = values[0]
                self.model.startTime = values[1]
                self.model.stopTime = values[2]
            }
            self.updateTitle()
            self.showSystem()
            self.setStatus("Solver \(self.model.solver), step \(values[0]), t = \(values[1]) … \(values[2])")
        }
    }

    // MARK: Files

    @objc func newModel() { onOpen(nil) }

    @objc func openModel() {
        guard let window else { return }
        let picker = NSOpenPanel()
        picker.allowedContentTypes = Self.fileExtensions.compactMap { UTType(filenameExtension: $0) }
        picker.directoryURL = fileURL?.deletingLastPathComponent()
        picker.beginSheetModal(for: window) { [weak self] response in
            if response == .OK, let url = picker.url { self?.onOpen(url) }
        }
    }

    @objc func saveModel() {
        if let fileURL { write(to: fileURL) } else { saveModelAs() }
    }

    @objc func saveModelAs() {
        guard let window else { return }
        let picker = NSSavePanel()
        picker.allowedContentTypes = Self.fileExtensions.compactMap { UTType(filenameExtension: $0) }
        picker.allowsOtherFileTypes = false
        picker.nameFieldStringValue = fileURL?.lastPathComponent ?? "\(model.name).pkmodel"
        picker.beginSheetModal(for: window) { [weak self] response in
            if response == .OK, let url = picker.url { self?.write(to: url) }
        }
    }

    /// Saves the diagram as XML version 2. Unfinished diagrams (drafts) are saved as they are.
    @discardableResult
    func write(to url: URL) -> Bool {
        do {
            try model.xmlString().write(to: url, atomically: true, encoding: .utf8)
            fileURL = url.standardizedFileURL
            window?.isDocumentEdited = false
            updateTitle()
            setStatus("Saved \(url.lastPathComponent)")
            return true
        } catch {
            showError(error, message: "Could not save \(url.lastPathComponent)")
            return false
        }
    }

    /// Asks before discarding unsaved changes (used when quitting).
    func confirmDiscard() -> Bool {
        guard isEdited else { return true }
        window?.makeKeyAndOrderFront(nil)
        let alert = NSAlert()
        alert.messageText = "Discard changes to \(window?.title ?? "the model")?"
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Discard Changes")
        let discard = alert.runModal() == .alertSecondButtonReturn
        if discard { window?.isDocumentEdited = false }
        return discard
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        guard isEdited else { return true }
        let alert = NSAlert()
        alert.messageText = "Save changes to \(sender.title)?"
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Don’t Save")
        alert.beginSheetModal(for: sender) { [weak self] response in
            guard let self else { return }
            switch response {
            case .alertFirstButtonReturn:
                self.saveModel()
                if !self.isEdited { sender.close() }
            case .alertThirdButtonReturn:
                sender.isDocumentEdited = false
                sender.close()
            default:
                break
            }
        }
        return false
    }

    func windowWillClose(_ notification: Notification) {
        let open = Array(scopes.values)
        scopes.removeAll()
        open.forEach { $0.close() }
        let editors = Array(charts.values)
        charts.removeAll()
        editors.forEach { $0.close() }
        onClose(self)
    }

    func windowWillReturnUndoManager(_ window: NSWindow) -> UndoManager? { undo }

    private func showError(_ error: Error, message: String) {
        guard let window else { return }
        let dialog = NSAlert()
        dialog.messageText = message
        dialog.informativeText = error.localizedDescription
        dialog.beginSheetModal(for: window)
    }

    // MARK: Worker actions

    private func run(_ method: String, _ extra: [String: Any] = [:], label: String,
                     failure: ((String) -> Void)? = nil, completion: @escaping ([String: Any]) -> Void) {
        guard !busy else { NSSound.beep(); failure?("The editor is busy"); return }
        busy = true
        setStatus("\(label)…")
        window?.toolbar?.validateVisibleItems()
        if !library.fromWorker { loadLibrary() }
        var parameters = extra
        parameters["xml"] = model.xmlString()
        request(method, parameters) { [weak self] result in
            guard let self else { return }
            self.busy = false
            self.window?.toolbar?.validateVisibleItems()
            switch result {
            case let .success(value):
                completion(value)
            case let .failure(error):
                let message = Self.cleanError(error.localizedDescription)
                self.markErrors([message])
                self.setStatus(message, error: true)
                failure?(message)
            }
        }
    }

    private static func cleanError(_ message: String) -> String {
        for prefix in ["ModelError: ", "ValueError: "] where message.hasPrefix(prefix) {
            return String(message.dropFirst(prefix.count))
        }
        return message
    }

    @objc func validateModel() { validate(completion: nil) }

    /// Validates the model; `completion` receives the error messages (empty when valid).
    func validate(completion: (([String]) -> Void)?) {
        run("model_validate", label: "Validating", failure: { completion?([$0]) }) { [weak self] value in
            guard let self else { return }
            let errors = (value["errors"] as? [Any] ?? []).map { Self.cleanError("\($0)") }
            self.applySignalWidths(value)
            defer { completion?(errors) }
            self.markErrors(errors)
            if errors.isEmpty {
                let inputs = (value["inputs"] as? [Any])?.count ?? 0
                let outputs = (value["outputs"] as? [Any])?.count ?? 0
                let states = (value["states"] as? [Any])?.count ?? 0
                self.setStatus("Model is valid: \(inputs) input(s), \(outputs) output(s), \(states) block(s) with state.")
            } else {
                self.setStatus(errors.joined(separator: "\n"), error: true)
            }
        }
    }

    @objc func simulateModel() { simulate(completion: nil) }

    /// Simulates and opens scope windows; `completion` receives nil on success, else the error.
    func simulate(completion: ((String?) -> Void)?) {
        run("model_simulate", label: "Simulating", failure: { completion?($0) }) { [weak self] value in
            guard let self else { return }
            self.markErrors([])
            self.showResults(value)
            self.refreshWidthsQuietly()
            completion?(nil)
        }
    }

    // MARK: Signal widths (vector lines)

    /// Reads `signals` (list of block, output, width) from a `model_validate` result.
    private func applySignalWidths(_ value: [String: Any]) {
        guard let entries = value["signals"] as? [[String: Any]] else { return }
        var widths: [String: Int] = [:]
        for entry in entries {
            guard let block = entry["block"] as? String else { continue }
            let output = (entry["output"] as? NSNumber)?.intValue ?? 1
            let width = (entry["width"] as? NSNumber)?.intValue ?? 1
            widths["\(block):\(output)"] = width
        }
        signalWidths = widths
        refreshSignalWidths()
    }

    /// After a simulation the line widths are refreshed with a silent validation.
    private func refreshWidthsQuietly() {
        request("model_validate", ["xml": model.xmlString()]) { [weak self] result in
            if case let .success(value) = result { self?.applySignalWidths(value) }
        }
    }

    private func refreshSignalWidths() {
        let prefix = path.isEmpty ? "" : path.joined(separator: ".") + "."
        var local: [String: Int] = [:]
        for (key, width) in signalWidths where key.hasPrefix(prefix) {
            let rest = String(key.dropFirst(prefix.count))
            // Only blocks of this level, not inner blocks of submodels.
            guard let colon = rest.lastIndex(of: ":"), !rest[..<colon].contains(".") else { continue }
            local[rest] = width
        }
        canvas.signalWidths = local
    }

    /// Code export targets: C11 source, dependency-free Python module or FMI 2.0 Co-Simulation FMU.
    private enum ExportTarget: Int, CaseIterable {
        case c, python, fmu

        var title: String {
            switch self {
            case .c: return "C11 source (.c)"
            case .python: return "Python module (.py)"
            case .fmu: return "FMU – FMI 2.0 Co-Simulation (.fmu)"
            }
        }

        var fileExtension: String { ["c", "py", "fmu"][rawValue] }
    }

    @objc func generateCode() {
        guard let window else { return }
        let alert = NSAlert()
        alert.messageText = "Export Model Code"
        alert.informativeText = "C and Python reproduce the simulation step by step. The FMU contains the C sources "
            + "and, if a C compiler is installed, a binary for this Mac. Workspace variables are inlined with their "
            + "current values."
        alert.addButton(withTitle: "Export…")
        alert.addButton(withTitle: "Cancel")
        let picker = NSPopUpButton()
        picker.addItems(withTitles: ExportTarget.allCases.map(\.title))
        picker.selectItem(at: UserDefaults.standard.integer(forKey: "ModelExportTarget"))
        picker.setAccessibilityLabel("Export format")
        picker.frame.size = picker.fittingSize
        alert.accessoryView = picker
        alert.beginSheetModal(for: window) { [weak self] response in
            guard let self, response == .alertFirstButtonReturn,
                  let target = ExportTarget(rawValue: picker.indexOfSelectedItem) else { return }
            UserDefaults.standard.set(target.rawValue, forKey: "ModelExportTarget")
            DispatchQueue.main.async { self.export(target) }
        }
    }

    private func export(_ target: ExportTarget) {
        guard let window else { return }
        if target == .fmu {
            let picker = NSSavePanel()
            picker.allowedContentTypes = [UTType(filenameExtension: "fmu") ?? .zip]
            picker.nameFieldStringValue = "\(model.name).fmu"
            picker.directoryURL = fileURL?.deletingLastPathComponent()
            picker.beginSheetModal(for: window) { [weak self] response in
                guard let self, response == .OK, let url = picker.url else { return }
                self.run("model_export_fmu", ["path": url.path], label: "Exporting FMU") { [weak self] value in
                    let binary = value["binary"] as? String
                    self?.setStatus("Wrote \(url.lastPathComponent)"
                                    + (binary.map { " with a \($0) binary." } ?? " (C sources only, no compiler found)."))
                }
            }
            return
        }
        let language = target == .python ? "python" : "c"
        run("model_codegen", ["language": language], label: "Generating \(target == .python ? "Python" : "C") code") {
            [weak self] value in
            guard let self, let window = self.window, let source = value["source"] as? String else { return }
            self.setStatus("Code generated (\(source.split(separator: "\n").count) lines).")
            let picker = NSSavePanel()
            picker.allowedContentTypes = [UTType(filenameExtension: target.fileExtension)
                                          ?? (target == .python ? .pythonScript : .cSource)]
            picker.nameFieldStringValue = target == .python ? "\(self.model.name)_model.py" : "\(self.model.name).c"
            picker.directoryURL = self.fileURL?.deletingLastPathComponent()
            picker.beginSheetModal(for: window) { [weak self] response in
                guard response == .OK, let url = picker.url else { return }
                do {
                    try source.write(to: url, atomically: true, encoding: .utf8)
                    self?.setStatus("Wrote \(url.lastPathComponent)")
                } catch {
                    self?.showError(error, message: "Could not write \(url.lastPathComponent)")
                }
            }
        }
    }

    private func showResults(_ value: [String: Any]) {
        let time = (value["time"] as? [Any] ?? []).map { ($0 as? NSNumber)?.doubleValue }
        let signals = value["signals"] as? [String: Any] ?? [:]
        func series(_ name: String) -> (name: String, values: [Double?])? {
            guard let values = signals[name] as? [Any] else { return nil }
            return (name, values.map { ($0 as? NSNumber)?.doubleValue })
        }
        let logged = value["logged"] as? [String: Any] ?? [:]
        let outputs = (value["outputs"] as? [String]) ?? []
        var scopeIDs = Set<String>()
        collectScopes(model.root, prefix: "", into: &scopeIDs)
        var windows: [(String, [(name: String, values: [Double?])])] = []
        var rest: [(name: String, values: [Double?])] = outputs.compactMap(series)
        for name in logged.keys.sorted() {
            let entries = (logged[name] as? [String] ?? []).compactMap(series)
            if scopeIDs.contains(name) { windows.append(("Plot: \(name)", entries)) } else { rest += entries }
        }
        if !rest.isEmpty || windows.isEmpty {
            let shown = rest.isEmpty ? signals.keys.sorted().compactMap(series) : rest
            windows.insert(("Simulation Results: \(model.name)", shown), at: 0)
        }
        for (title, entries) in windows {
            let controller = scopes[title] ?? ModelScopeWindowController(title: title) { [weak self] in
                self?.scopes.removeValue(forKey: title)
            }
            scopes[title] = controller
            controller.show(time: time, series: entries)
        }
        let rows = value["rows"] as? Int ?? time.count
        let decimation = value["decimation"] as? Int ?? 1
        setStatus("Simulated \(rows) steps" + (decimation > 1 ? " (showing every \(decimation)th row)" : "") +
                  ", \(signals.count) signal(s).")
    }

    private func collectScopes(_ system: ModelSystem, prefix: String, into ids: inout Set<String>) {
        for block in system.blocks {
            if block.type == "SignalPlot" { ids.insert(prefix + block.id) }
            if let inner = block.system { collectScopes(inner, prefix: prefix + block.id + ".", into: &ids) }
        }
    }

    // MARK: Error marks

    private func allPaths(_ system: ModelSystem, prefix: String, into paths: inout Set<String>) {
        for block in system.blocks {
            paths.insert(prefix + block.id)
            if let inner = block.system { allPaths(inner, prefix: prefix + block.id + ".", into: &paths) }
        }
    }

    /// Marks blocks whose (flattened) IDs appear in error messages; quoted names win.
    private func markErrors(_ messages: [String]) {
        var known = Set<String>()
        allPaths(model.root, prefix: "", into: &known)
        var found = Set<String>()
        let quoted = try? NSRegularExpression(pattern: "['\"‘“]([A-Za-z_][A-Za-z0-9_.]*)['\"’”]")
        let bare = try? NSRegularExpression(pattern: "[A-Za-z_][A-Za-z0-9_]*(?:\\.[A-Za-z_][A-Za-z0-9_]*)*")
        for message in messages {
            let range = NSRange(message.startIndex..., in: message)
            let quotedNames = quoted?.matches(in: message, range: range).compactMap {
                Range($0.range(at: 1), in: message).map { String(message[$0]) }
            }.filter { known.contains($0) } ?? []
            if !quotedNames.isEmpty {
                found.formUnion(quotedNames)
                continue
            }
            for match in bare?.matches(in: message, range: range) ?? [] {
                guard let tokenRange = Range(match.range, in: message) else { continue }
                let token = String(message[tokenRange])
                if known.contains(token) { found.insert(token) }
            }
        }
        errorPaths = found
        refreshErrorMarks()
    }

    private func refreshErrorMarks() {
        let prefix = path.isEmpty ? "" : path.joined(separator: ".") + "."
        canvas.errorIDs = Set(currentSystem.blocks.map(\.id).filter { id in
            let full = prefix + id
            return errorPaths.contains(full) || errorPaths.contains { $0.hasPrefix(full + ".") }
        })
    }

    // MARK: Zoom

    @objc func zoomIn() { scroll.setMagnification(min(scroll.magnification * 1.25, 4), centeredAt: center) }
    @objc func zoomOut() { scroll.setMagnification(max(scroll.magnification / 1.25, 0.25), centeredAt: center) }

    @objc func zoomToFit() {
        let content = canvas.contentBounds
        guard !content.isNull else { scroll.magnification = 1; return }
        scroll.magnify(toFit: content.insetBy(dx: -40, dy: -40))
        if scroll.magnification > 1.5 { scroll.setMagnification(1.5, centeredAt: CGPoint(x: content.midX, y: content.midY)) }
    }

    private var center: CGPoint { CGPoint(x: canvas.visibleRect.midX, y: canvas.visibleRect.midY) }

    // MARK: Toolbar

    private static let tools: [String: (String, String, Selector, String)] = [
        "new": ("New", "square.and.pencil", #selector(newModel), "New model"),
        "open": ("Open", "folder", #selector(openModel), "Open a model file"),
        "save": ("Save", "arrow.down.doc", #selector(saveModel), "Save the model (⌘S)"),
        "up": ("Up", "arrow.turn.left.up", #selector(goUp), "Go to the parent system"),
        "config": ("Configuration", "slider.horizontal.3", #selector(editConfiguration), "Solver, step size and stop time"),
        "validate": ("Validate", "checkmark.seal", #selector(validateModel), "Check the model for errors"),
        "simulate": ("Simulate", "play.circle.fill", #selector(simulateModel), "Run the simulation and show scopes"),
        "codegen": ("Export Code", "shippingbox", #selector(generateCode),
                    "Export the model as C11 code, a Python module or an FMU"),
        "zoomOut": ("Zoom Out", "minus.magnifyingglass", #selector(zoomOut), "Zoom out (⌘-)"),
        "zoomIn": ("Zoom In", "plus.magnifyingglass", #selector(zoomIn), "Zoom in (⌘+)"),
        "fit": ("Fit", "arrow.up.left.and.down.right.magnifyingglass", #selector(zoomToFit), "Fit diagram (⌘0)"),
    ]

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        let id = NSToolbarItem.Identifier.init(rawValue:)
        return [id("new"), id("open"), id("save"), id("up"), .flexibleSpace,
                id("config"), id("validate"), id("simulate"), id("codegen"), .flexibleSpace,
                id("zoomOut"), id("fit"), id("zoomIn")]
    }

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar) + [.space, .flexibleSpace]
    }

    func toolbar(_ toolbar: NSToolbar, itemForItemIdentifier identifier: NSToolbarItem.Identifier,
                 willBeInsertedIntoToolbar flag: Bool) -> NSToolbarItem? {
        guard let (label, symbol, action, tip) = Self.tools[identifier.rawValue] else { return nil }
        let item = NSToolbarItem(itemIdentifier: identifier)
        item.label = label
        item.paletteLabel = label
        item.toolTip = tip
        var image = NSImage(systemSymbolName: symbol, accessibilityDescription: label)
        switch identifier.rawValue {
        case "simulate": image = image?.withSymbolConfiguration(.init(paletteColors: [.white, Theme.accent]))
        case "validate": image = image?.withSymbolConfiguration(.init(paletteColors: [Theme.success]))
        default: break
        }
        item.image = image
        item.isBordered = true
        item.target = self
        item.action = action
        return item
    }
}

extension ModelWindowController: NSUserInterfaceValidations {
    func validateUserInterfaceItem(_ item: any NSValidatedUserInterfaceItem) -> Bool {
        switch item.action {
        case #selector(validateModel), #selector(simulateModel), #selector(generateCode): return !busy
        case #selector(goUp): return !path.isEmpty
        default: return true
        }
    }
}

/// Library sidebar row: a category group (`type == nil`) or a block type.
final class LibraryItem: NSObject {
    let category: String
    let type: String?
    var children: [LibraryItem] = []

    init(category: String, type: String?) {
        self.category = category
        self.type = type
    }
}
