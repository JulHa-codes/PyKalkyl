import AppKit

/// What the GUI builder needs from the main window.
protocol GuiBuilderHost: AnyObject {
    func guiRequest(_ method: String, _ parameters: [String: Any],
                    reply: @escaping (Result<[String: Any], Error>) -> Void)
    /// The editor tab of the builder's script: the open tab, the file reopened, or a new untitled tab with `text`.
    func guiEditor(url: URL?, name: String, text: String) -> EditorTab
    func guiShow(_ editor: EditorTab)
    func guiRun(_ editor: EditorTab)
    func guiSave(_ editor: EditorTab, completion: @escaping () -> Void)
    func guiBuilderClosed(_ builder: GuiBuilderWindowController)
}

/// Window that forwards the builder's key equivalents before the main menu sees them.
private final class GuiBuilderWindow: NSWindow {
    weak var builder: GuiBuilderWindowController?

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        if let builder, flags == .command, let key = event.charactersIgnoringModifiers?.lowercased() {
            switch key {
            case "s": builder.saveScript(); return true
            case "r": builder.runApp(); return true
            default: break
            }
        }
        return super.performKeyEquivalent(with: event)
    }
}

/// Drag-and-drop editor for a window class; keeps a Python script in sync (gui_builder.py).
final class GuiBuilderWindowController: NSWindowController, NSWindowDelegate, GuiCanvasDelegate, NSToolbarDelegate,
    NSOutlineViewDataSource, NSOutlineViewDelegate {

    private weak var host: GuiBuilderHost?
    private(set) weak var editor: EditorTab?
    private(set) var scriptURL: URL?
    private var scriptName: String
    private(set) var library = GuiLibrary.empty
    private(set) var form: GuiForm
    /// The layout the editor text was last generated from or parsed into.
    private var syncedForm: GuiForm
    /// The editor text after the last generation or parse.
    private var syncedText: String?
    private var syncScheduled = false
    private var syncInFlight = false
    private var waitingForEditable = false
    private var afterSync: [() -> Void] = []
    let undo = UndoManager()
    let canvas = GuiCanvasView(frame: NSRect(x: 0, y: 0, width: 900, height: 700))
    private let scroll = NSScrollView()
    private let palette = NSOutlineView()
    private var groups: [LibraryItem] = []
    private let inspector = NSStackView()
    private let status = NSTextField(wrappingLabelWithString: "")
    private let statusIcon = NSImageView()
    private var controlActions: [ObjectIdentifier: (NSControl) -> Void] = [:]
    private var geometryFields: [String: NSTextField] = [:]

    /// Opens the builder for an editor tab that holds a builder script.
    init(host: GuiBuilderHost, editor: EditorTab) {
        self.host = host
        self.editor = editor
        scriptURL = editor.url
        scriptName = editor.name
        form = GuiForm()
        syncedForm = form
        super.init(window: Self.makeWindow())
        setUp()
        undo.groupsByEvent = false
        loadLibrary { [weak self] in self?.reparse(force: true) }
    }

    /// Starts a new window class; the script tab is created by the first generation.
    init(host: GuiBuilderHost, className: String) {
        self.host = host
        var form = GuiForm()
        form.className = className
        form.title = className
        self.form = form
        syncedForm = form
        scriptName = "\(className).py"
        super.init(window: Self.makeWindow())
        setUp()
        undo.groupsByEvent = false
        loadLibrary { [weak self] in self?.sync() }
    }

    required init?(coder: NSCoder) { nil }

    private static func makeWindow() -> NSWindow {
        let window = GuiBuilderWindow(contentRect: NSRect(x: 0, y: 0, width: 1180, height: 760),
                                      styleMask: [.titled, .closable, .miniaturizable, .resizable],
                                      backing: .buffered, defer: false)
        window.minSize = NSSize(width: 760, height: 460)
        window.tabbingMode = .disallowed
        return window
    }

    private func setUp() {
        guard let window = window as? GuiBuilderWindow else { return }
        window.builder = self
        window.delegate = self
        build()
        window.center()
        updateTitle()
        setStatus("Drag elements from the palette onto the window. Double-click an element to write its callback.")
    }

    /// Whether this builder edits `editor` (or the file it shows).
    func edits(_ tab: EditorTab) -> Bool {
        if let editor, editor === tab { return true }
        guard let url = tab.url, let scriptURL else { return false }
        return url.standardizedFileURL == scriptURL.standardizedFileURL
    }

    // MARK: Layout

    private func build() {
        guard let window, let content = window.contentView else { return }
        let toolbar = NSToolbar(identifier: "PyKalkyl.GuiBuilder")
        toolbar.delegate = self
        toolbar.displayMode = .iconOnly
        window.toolbar = toolbar
        window.toolbarStyle = .unified
        window.backgroundColor = Theme.modelBackground

        let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("widget"))
        palette.addTableColumn(column)
        palette.outlineTableColumn = column
        palette.headerView = nil
        palette.style = .sourceList
        palette.rowSizeStyle = .custom
        palette.rowHeight = 26
        palette.dataSource = self
        palette.delegate = self
        palette.target = self
        palette.doubleAction = #selector(insertPaletteSelection)
        palette.setDraggingSourceOperationMask(.copy, forLocal: false)
        palette.setAccessibilityLabel("Elements")
        let paletteScroll = NSScrollView()
        paletteScroll.documentView = palette
        paletteScroll.hasVerticalScroller = true
        paletteScroll.drawsBackground = false
        let left = NSVisualEffectView()
        left.material = .sidebar
        left.blendingMode = .behindWindow
        let paletteTitle = Theme.caption("Elements", symbol: "square.grid.2x2")
        [paletteTitle, paletteScroll].forEach {
            left.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }

        canvas.delegate = self
        scroll.documentView = canvas
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = true
        scroll.autohidesScrollers = true
        scroll.borderType = .noBorder
        scroll.drawsBackground = true
        scroll.backgroundColor = Theme.modelBackground
        scroll.contentView.postsBoundsChangedNotifications = true
        status.textColor = Theme.muted
        status.font = .systemFont(ofSize: 11.5, weight: .medium)
        status.maximumNumberOfLines = 3
        status.lineBreakMode = .byTruncatingTail
        status.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        statusIcon.symbolConfiguration = .init(pointSize: 12, weight: .semibold)
        statusIcon.setContentHuggingPriority(.required, for: .horizontal)
        let hud = SurfaceView(fill: Theme.card, border: Theme.cardBorder, radius: 10)
        let hudRow = NSStackView(views: [statusIcon, status])
        hudRow.orientation = .horizontal
        hudRow.alignment = .centerY
        hudRow.spacing = 8
        hudRow.edgeInsets = NSEdgeInsets(top: 7, left: 10, bottom: 7, right: 12)
        pin(hudRow, in: hud)
        let center = NSView()
        [scroll, hud].forEach {
            center.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }

        inspector.orientation = .vertical
        inspector.alignment = .leading
        inspector.spacing = 10
        inspector.edgeInsets = NSEdgeInsets(top: 12, left: 12, bottom: 16, right: 12)
        let inspectorDocument = FlippedStack()
        pin(inspector, in: inspectorDocument)
        let inspectorScroll = NSScrollView()
        inspectorScroll.documentView = inspectorDocument
        inspectorScroll.hasVerticalScroller = true
        inspectorScroll.drawsBackground = false
        inspectorDocument.translatesAutoresizingMaskIntoConstraints = false
        let right = SurfaceView(fill: Theme.card)
        let inspectorTitle = Theme.caption("Inspector", symbol: "slider.horizontal.3")
        [inspectorTitle, inspectorScroll].forEach {
            right.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }

        let split = NSSplitView()
        split.isVertical = true
        split.dividerStyle = .thin
        split.addArrangedSubview(left)
        split.addArrangedSubview(center)
        split.addArrangedSubview(right)
        split.setHoldingPriority(.defaultHigh, forSubviewAt: 0)
        split.setHoldingPriority(.defaultHigh, forSubviewAt: 2)
        split.translatesAutoresizingMaskIntoConstraints = false
        content.addSubview(split)
        NSLayoutConstraint.activate([
            split.topAnchor.constraint(equalTo: content.topAnchor),
            split.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            split.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            split.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            left.widthAnchor.constraint(greaterThanOrEqualToConstant: 160),
            left.widthAnchor.constraint(lessThanOrEqualToConstant: 300),
            right.widthAnchor.constraint(greaterThanOrEqualToConstant: 250),
            right.widthAnchor.constraint(lessThanOrEqualToConstant: 420),
            center.widthAnchor.constraint(greaterThanOrEqualToConstant: 320),
            paletteTitle.topAnchor.constraint(equalTo: left.topAnchor, constant: 10),
            paletteTitle.leadingAnchor.constraint(equalTo: left.leadingAnchor, constant: 12),
            paletteScroll.topAnchor.constraint(equalTo: paletteTitle.bottomAnchor, constant: 8),
            paletteScroll.leadingAnchor.constraint(equalTo: left.leadingAnchor),
            paletteScroll.trailingAnchor.constraint(equalTo: left.trailingAnchor),
            paletteScroll.bottomAnchor.constraint(equalTo: left.bottomAnchor),
            scroll.topAnchor.constraint(equalTo: center.topAnchor),
            scroll.leadingAnchor.constraint(equalTo: center.leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: center.trailingAnchor),
            scroll.bottomAnchor.constraint(equalTo: center.bottomAnchor),
            hud.leadingAnchor.constraint(equalTo: center.leadingAnchor, constant: 14),
            hud.trailingAnchor.constraint(lessThanOrEqualTo: center.trailingAnchor, constant: -14),
            hud.bottomAnchor.constraint(equalTo: center.bottomAnchor, constant: -14),
            inspectorTitle.topAnchor.constraint(equalTo: right.topAnchor, constant: 10),
            inspectorTitle.leadingAnchor.constraint(equalTo: right.leadingAnchor, constant: 12),
            inspectorScroll.topAnchor.constraint(equalTo: inspectorTitle.bottomAnchor, constant: 4),
            inspectorScroll.leadingAnchor.constraint(equalTo: right.leadingAnchor),
            inspectorScroll.trailingAnchor.constraint(equalTo: right.trailingAnchor),
            inspectorScroll.bottomAnchor.constraint(equalTo: right.bottomAnchor),
            inspectorDocument.leadingAnchor.constraint(equalTo: inspectorScroll.contentView.leadingAnchor),
            inspectorDocument.trailingAnchor.constraint(equalTo: inspectorScroll.contentView.trailingAnchor),
            inspectorDocument.topAnchor.constraint(equalTo: inspectorScroll.contentView.topAnchor),
        ])
        DispatchQueue.main.async {
            split.setPosition(200, ofDividerAt: 0)
            split.setPosition(split.bounds.width - 300, ofDividerAt: 1)
            self.canvas.updateSize()
        }
        NotificationCenter.default.addObserver(self, selector: #selector(viewportChanged),
                                               name: NSView.frameDidChangeNotification, object: scroll.contentView)
        window.initialFirstResponder = canvas
        rebuildInspector()
    }

    @objc private func viewportChanged() { canvas.updateSize() }

    private func updateTitle() {
        let name = editor?.displayName ?? scriptURL?.lastPathComponent ?? scriptName
        window?.title = "GUI Builder – \(name)"
        window?.representedURL = editor?.url ?? scriptURL
    }

    private func setStatus(_ text: String, error: Bool = false, warning: Bool = false) {
        status.stringValue = text
        status.textColor = error ? Theme.danger : .labelColor
        let symbol = error ? "exclamation.triangle.fill" : warning ? "exclamation.circle" : "info.circle"
        statusIcon.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
        statusIcon.contentTintColor = error ? Theme.danger : warning ? Theme.amber : Theme.accent
    }

    // MARK: Library

    private func loadLibrary(then next: @escaping () -> Void) {
        setStatus("Waiting for Python…")
        host?.guiRequest("gui_library", [:]) { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(value):
                guard let library = GuiLibrary(result: value) else { return }
                self.library = library
                self.rebuildPalette()
                self.canvas.needsDisplay = true
                self.setStatus("Drag elements from the palette onto the window. Double-click an element to write its callback.")
                next()
            case let .failure(error):
                self.setStatus("The element library is unavailable: \(error.localizedDescription)", error: true)
            }
        }
    }

    private func rebuildPalette() {
        groups = library.categories.map { category in
            let group = LibraryItem(category: category, type: nil)
            group.children = library.widgets.filter { $0.category == category }.map {
                LibraryItem(category: category, type: $0.type)
            }
            return group
        }
        palette.reloadData()
        palette.expandItem(nil, expandChildren: true)
    }

    private static func symbol(_ type: String) -> String {
        [
            "Label": "character.textbox", "Button": "rectangle.and.hand.point.up.left", "Checkbox": "checkmark.square",
            "Radio": "smallcircle.filled.circle", "Slider": "slider.horizontal.3", "Entry": "character.cursor.ibeam",
            "Spinbox": "plusminus", "Dropdown": "chevron.up.chevron.down", "TextArea": "text.alignleft",
            "ListBox": "list.bullet", "Table": "tablecells", "ProgressBar": "hourglass", "Separator": "minus",
            "Group": "square.dashed", "Tabs": "menubar.rectangle", "Canvas": "paintbrush.pointed",
            "Plot": "chart.xyaxis.line",
        ][type] ?? "square"
    }

    func outlineView(_ outlineView: NSOutlineView, numberOfChildrenOfItem item: Any?) -> Int {
        (item as? LibraryItem)?.children.count ?? groups.count
    }

    func outlineView(_ outlineView: NSOutlineView, child index: Int, ofItem item: Any?) -> Any {
        (item as? LibraryItem)?.children[index] ?? groups[index]
    }

    func outlineView(_ outlineView: NSOutlineView, isItemExpandable item: Any) -> Bool { (item as? LibraryItem)?.type == nil }
    func outlineView(_ outlineView: NSOutlineView, isGroupItem item: Any) -> Bool { (item as? LibraryItem)?.type == nil }
    func outlineView(_ outlineView: NSOutlineView, shouldSelectItem item: Any) -> Bool { (item as? LibraryItem)?.type != nil }

    func outlineView(_ outlineView: NSOutlineView, viewFor tableColumn: NSTableColumn?, item: Any) -> NSView? {
        guard let entry = item as? LibraryItem else { return nil }
        let cell = NSTableCellView()
        let text = NSTextField(labelWithString: "")
        cell.textField = text
        let row: NSStackView
        if let type = entry.type, let spec = library.spec(type) {
            text.stringValue = spec.label
            text.font = .systemFont(ofSize: 12)
            let icon = NSImageView(image: NSImage(systemSymbolName: Self.symbol(type), accessibilityDescription: nil) ?? NSImage())
            icon.symbolConfiguration = .init(pointSize: 12, weight: .regular)
            icon.contentTintColor = Theme.accent
            icon.widthAnchor.constraint(equalToConstant: 18).isActive = true
            row = NSStackView(views: [icon, text])
            cell.toolTip = "\(spec.label) – drag onto the window"
        } else {
            text.attributedStringValue = NSAttributedString(string: entry.category.uppercased(), attributes: [
                .font: NSFont.systemFont(ofSize: 10.5, weight: .bold), .foregroundColor: Theme.muted, .kern: 0.7])
            row = NSStackView(views: [text])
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
        entry.setString(type, forType: .guiWidgetType)
        return entry
    }

    @objc private func insertPaletteSelection() {
        guard let type = (palette.item(atRow: palette.clickedRow) as? LibraryItem)?.type else { return }
        let content = canvas.windowContentRect
        let offset = CGFloat(form.widgets.count % 6) * 16
        canvasInsert(type: type, at: CGPoint(x: content.minX + 100 + offset, y: content.minY + 40 + offset))
        window?.makeFirstResponder(canvas)
    }

    // MARK: Canvas delegate

    func canvasPreview(_ form: GuiForm) {
        self.form = form
        canvas.needsDisplay = true
        refreshGeometryFields()
    }

    func canvasCommit(_ form: GuiForm, before: GuiForm, action: String) {
        guard form != before else {
            self.form = form
            canvas.needsDisplay = true
            return
        }
        // One undo step per change, also for changes made outside an event (callbacks, scripted tests).
        undo.beginUndoGrouping()
        undo.registerUndo(withTarget: self) { target in target.restore(before, action: action) }
        undo.setActionName(action)
        undo.endUndoGrouping()
        self.form = form
        canvas.select(canvas.selection)  // drops deleted widgets
        canvas.updateSize()
        canvas.needsDisplay = true
        canvas.window?.invalidateCursorRects(for: canvas)
        rebuildInspector()
        scheduleSync()
    }

    private func restore(_ form: GuiForm, action: String) {
        let current = self.form
        undo.registerUndo(withTarget: self) { target in target.restore(current, action: action) }
        undo.setActionName(action)
        self.form = form
        canvas.select(canvas.selection)
        canvas.updateSize()
        rebuildInspector()
        scheduleSync()
    }

    func canvasInsert(type: String, at point: CGPoint) {
        guard let spec = library.spec(type) else { return }
        let before = form
        var next = form
        let placement = canvas.placement(for: type, at: point)
        var props: [String: String] = [:]
        for prop in spec.props { props[prop.name] = prop.defaultValue }
        let name = next.uniqueName(prefix: spec.prefix)
        if type == "Button" { props["text"] = "Button" }
        let uid = next.makeUID()
        next.widgets.append(GuiWidget(uid: uid, name: name, type: type, frame: placement.frame, anchors: "LT",
                                      props: props, events: [:], parent: placement.parent, page: placement.page))
        canvasCommit(next, before: before, action: "Add \(spec.label)")
        canvas.select([uid])
    }

    func canvasSelectionChanged() {
        rebuildInspector()
        canvas.window?.invalidateCursorRects(for: canvas)
    }

    func canvasOpen(_ uid: Int) {
        guard let widget = form.widget(uid), let event = library.spec(widget.type)?.events.first else {
            setStatus("This element has no events.", warning: true)
            return
        }
        connect(event: event.name, of: uid)
    }

    /// Gives the event a callback (default name when empty) and shows its method in the script.
    private func connect(event: String, of uid: Int?) {
        var callback: String
        if let uid {
            guard let widget = form.widget(uid) else { return }
            callback = widget.events[event] ?? ""
            if callback.isEmpty {
                callback = "on_\(widget.name)_\(event)"
                let before = form
                var next = form
                if let index = next.index(uid) { next.widgets[index].events[event] = callback }
                canvasCommit(next, before: before, action: "Connect Callback")
            }
        } else {
            callback = form.events[event] ?? ""
            if callback.isEmpty {
                callback = event == "start" ? "setup" : "on_\(event)"
                let before = form
                var next = form
                next.events[event] = callback
                canvasCommit(next, before: before, action: "Connect Callback")
            }
        }
        whenSynced { [weak self] in
            guard let self, let editor = self.editor else { return }
            self.host?.guiShow(editor)
            if !editor.revealDefinition(callback) {
                self.setStatus("The method \(callback) was not found in the script.", warning: true)
            }
        }
    }

    // MARK: Script synchronisation

    private func scheduleSync() {
        guard !syncScheduled else { return }
        syncScheduled = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { [weak self] in
            guard let self else { return }
            self.syncScheduled = false
            self.sync()
        }
    }

    private var needsSync: Bool { syncedText == nil || form != syncedForm || syncScheduled }

    /// Runs `action` once the script reflects the current layout.
    func whenSynced(_ action: @escaping () -> Void) {
        if !needsSync && !syncInFlight && editor != nil {
            action()
        } else {
            afterSync.append(action)
            if !syncScheduled && !syncInFlight { sync() }
        }
    }

    /// The tab is read-only while a script runs; the builder catches up afterwards.
    func editorBecameEditable() {
        guard waitingForEditable else { return }
        waitingForEditable = false
        sync()
    }

    private func currentEditor(creatingWith text: String?) -> EditorTab? {
        if let editor { return editor }
        guard let host, scriptURL != nil || text != nil else { return nil }
        let tab = host.guiEditor(url: scriptURL, name: scriptName, text: text ?? "")
        editor = tab
        scriptURL = tab.url
        updateTitle()
        return tab
    }

    private func sync() {
        guard !library.widgets.isEmpty, !syncInFlight else { return }
        let existing = currentEditor(creatingWith: nil)
        if let existing, !existing.textView.isEditable {
            waitingForEditable = true
            setStatus("The script is running; the builder updates it when the run ends.", warning: true)
            return
        }
        let source = existing?.textView.string ?? ""
        let sent = form
        var parameters: [String: Any] = ["layout": sent.layout,
                                         "renames": sent.renames(since: syncedForm)]
        if !source.isEmpty { parameters["source"] = source }
        syncInFlight = true
        host?.guiRequest("gui_generate", parameters) { [weak self] result in
            guard let self else { return }
            self.syncInFlight = false
            switch result {
            case let .success(value):
                guard let text = value["source"] as? String else { return }
                let tab = self.currentEditor(creatingWith: text)
                guard let tab else { return }
                if existing != nil {
                    guard tab.textView.string == source else {  // edited meanwhile: generate again
                        self.sync()
                        return
                    }
                    guard tab.textView.isEditable else {
                        self.waitingForEditable = true
                        return
                    }
                    tab.replaceText(with: text)
                }
                self.syncedText = tab.textView.string
                self.syncedForm = sent
                self.report(value)
                if self.form != sent {
                    self.sync()
                    return
                }
                let actions = self.afterSync
                self.afterSync.removeAll()
                actions.forEach { $0() }
            case let .failure(error):
                self.afterSync.removeAll()
                self.setStatus(Self.clean(error.localizedDescription), error: true)
            }
        }
    }

    private func report(_ value: [String: Any]) {
        let warnings = value["warnings"] as? [String] ?? []
        let orphaned = value["orphaned"] as? [String] ?? []
        if !orphaned.isEmpty {
            setStatus("No longer connected (kept in the script): \(orphaned.joined(separator: ", "))", warning: true)
        } else if let warning = warnings.first {
            setStatus(warning, warning: true)
        } else {
            setStatus("Script updated · \(form.widgets.count) element(s)")
        }
    }

    private static func clean(_ message: String) -> String {
        for prefix in ["GuiScriptError: ", "_GuiError: ", "ValueError: "] where message.hasPrefix(prefix) {
            return String(message.dropFirst(prefix.count))
        }
        return message
    }

    /// Reads the layout from the script again when it was edited outside the builder.
    private func reparse(force: Bool = false) {
        guard !library.widgets.isEmpty, !syncInFlight, let editor = currentEditor(creatingWith: nil) else { return }
        let text = editor.textView.string
        guard force || (text != syncedText && !needsSync) else { return }
        host?.guiRequest("gui_parse", ["source": text]) { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(value):
                guard let layout = value["layout"] as? [String: Any] else { return }
                let parsed = GuiForm(layout: layout)
                if parsed.layout as NSDictionary != self.form.layout as NSDictionary || force {
                    self.form = parsed
                    self.undo.removeAllActions()
                    self.canvas.select([])
                }
                self.syncedForm = self.form
                self.syncedText = text
                self.canvas.updateSize()
                self.canvas.needsDisplay = true
                self.rebuildInspector()
                if let warning = (value["warnings"] as? [String])?.first { self.setStatus(warning, warning: true) }
            case let .failure(error):
                self.setStatus(Self.clean(error.localizedDescription), error: true)
            }
        }
    }

    // MARK: Actions

    @objc func runApp() {
        whenSynced { [weak self] in
            guard let self, let editor = self.editor else { return }
            self.host?.guiRun(editor)
        }
    }

    @objc func saveScript() {
        whenSynced { [weak self] in
            guard let self, let editor = self.editor else { return }
            self.host?.guiSave(editor) { [weak self] in
                self?.scriptURL = editor.url
                self?.updateTitle()
            }
        }
    }

    @objc func showScript() {
        whenSynced { [weak self] in
            guard let self, let editor = self.editor else { return }
            self.host?.guiShow(editor)
        }
    }

    // MARK: Window

    func windowDidBecomeKey(_ notification: Notification) {
        if let editor, editor.url != scriptURL {
            scriptURL = editor.url
            updateTitle()
        }
        reparse()
    }

    func windowWillReturnUndoManager(_ window: NSWindow) -> UndoManager? { undo }

    func windowWillClose(_ notification: Notification) {
        if needsSync && editor != nil { sync() }
        host?.guiBuilderClosed(self)
    }

    // MARK: Inspector

    private func rebuildInspector() {
        inspector.arrangedSubviews.forEach { $0.removeFromSuperview() }
        controlActions.removeAll()
        geometryFields.removeAll()
        let selected = canvas.selection.compactMap { form.widget($0) }
        if selected.count > 1 {
            buildMultipleInspector(selected)
        } else if let widget = selected.first {
            buildWidgetInspector(widget)
        } else {
            buildWindowInspector()
        }
    }

    private func section(_ title: String) {
        let label = NSTextField(labelWithString: title.uppercased())
        label.attributedStringValue = NSAttributedString(string: title.uppercased(), attributes: [
            .font: NSFont.systemFont(ofSize: 10, weight: .bold), .foregroundColor: Theme.muted, .kern: 0.8])
        inspector.addArrangedSubview(label)
        if inspector.arrangedSubviews.count > 1 { inspector.setCustomSpacing(16, after: inspector.arrangedSubviews[inspector.arrangedSubviews.count - 2]) }
    }

    private func grid(_ rows: [(String, NSView)]) {
        guard !rows.isEmpty else { return }
        let grid = NSGridView(views: rows.map { title, view in
            let label = NSTextField(labelWithString: title)
            label.font = .systemFont(ofSize: 11.5)
            label.textColor = .secondaryLabelColor
            label.alignment = .right
            return [label, view]
        })
        grid.columnSpacing = 8
        grid.rowSpacing = 6
        grid.column(at: 0).xPlacement = .trailing
        grid.column(at: 0).width = 78
        grid.rowAlignment = .firstBaseline
        inspector.addArrangedSubview(grid)
        grid.widthAnchor.constraint(equalTo: inspector.widthAnchor, constant: -24).isActive = true
    }

    private func textField(_ value: String, placeholder: String = "", monospaced: Bool = false,
                           action: @escaping (String) -> Void) -> NSTextField {
        let field = NSTextField(string: value)
        field.placeholderString = placeholder
        field.font = monospaced ? .monospacedSystemFont(ofSize: 11.5, weight: .regular) : .systemFont(ofSize: 12)
        field.controlSize = .small
        field.lineBreakMode = .byTruncatingTail
        field.cell?.sendsActionOnEndEditing = true
        field.target = self
        field.action = #selector(controlChanged(_:))
        field.setContentHuggingPriority(.defaultLow, for: .horizontal)
        controlActions[ObjectIdentifier(field)] = { control in action(control.stringValue) }
        return field
    }

    private func numberField(_ value: CGFloat, action: @escaping (CGFloat) -> Void) -> NSTextField {
        let field = textField(String(Int(value.rounded())), monospaced: true) { text in
            if let number = Double(text.trimmingCharacters(in: .whitespaces)) { action(CGFloat(number)) }
        }
        field.alignment = .right
        field.widthAnchor.constraint(equalToConstant: 64).isActive = true
        return field
    }

    private func checkbox(_ title: String, _ value: Bool, action: @escaping (Bool) -> Void) -> NSButton {
        let button = NSButton(checkboxWithTitle: title, target: self, action: #selector(controlChanged(_:)))
        button.state = value ? .on : .off
        button.controlSize = .small
        button.font = .systemFont(ofSize: 11.5)
        controlActions[ObjectIdentifier(button)] = { control in action((control as? NSButton)?.state == .on) }
        return button
    }

    private func popup(_ choices: [String], _ value: String, action: @escaping (String) -> Void) -> NSPopUpButton {
        let button = NSPopUpButton(frame: .zero, pullsDown: false)
        button.addItems(withTitles: choices)
        button.selectItem(withTitle: value)
        button.controlSize = .small
        button.font = .systemFont(ofSize: 11.5)
        button.target = self
        button.action = #selector(controlChanged(_:))
        controlActions[ObjectIdentifier(button)] = { control in
            if let title = (control as? NSPopUpButton)?.titleOfSelectedItem { action(title) }
        }
        return button
    }

    private func smallButton(_ symbol: String, tip: String, action: @escaping () -> Void) -> NSButton {
        let button = Theme.iconButton(symbol, tip: tip, target: self, action: #selector(controlChanged(_:)))
        button.contentTintColor = Theme.accent
        controlActions[ObjectIdentifier(button)] = { _ in action() }
        return button
    }

    @objc private func controlChanged(_ sender: NSControl) {
        controlActions[ObjectIdentifier(sender)]?(sender)
    }

    private func pair(_ a: NSView, _ b: NSView) -> NSStackView {
        let stack = NSStackView(views: [a, b])
        stack.orientation = .horizontal
        stack.spacing = 6
        return stack
    }

    /// Applies `change` as one undoable step (no step when nothing changed).
    private func change(_ action: String, _ change: (inout GuiForm) -> Void) {
        let before = form
        var next = form
        change(&next)
        canvasCommit(next, before: before, action: action)
    }

    /// Renames an element; callbacks still carrying the default name (`on_<old>_<event>`) follow it.
    func renameWidget(_ uid: Int, to name: String) {
        change("Rename Element") { form in
            guard let index = form.index(uid) else { return }
            let old = form.widgets[index].name
            form.widgets[index].name = name
            for (event, callback) in form.widgets[index].events where callback == "on_\(old)_\(event)" {
                let renamed = "on_\(name)_\(event)"
                if !form.usedNames.contains(renamed) { form.widgets[index].events[event] = renamed }
            }
        }
    }

    private func validName(_ name: String, current: String) -> Bool {
        guard name != current else { return true }
        guard GuiForm.isIdentifier(name), !name.hasPrefix("_") else {
            setStatus("“\(name)” is not a valid Python name.", error: true)
            return false
        }
        guard !form.usedNames.contains(name) else {
            setStatus("The name “\(name)” is already used.", error: true)
            return false
        }
        return true
    }

    private func buildWindowInspector() {
        section("Window")
        grid([
            ("Class", textField(form.className, monospaced: true) { [weak self] value in
                guard let self else { return }
                let name = value.trimmingCharacters(in: .whitespaces)
                guard GuiForm.isIdentifier(name) else {
                    self.setStatus("“\(name)” is not a valid class name.", error: true)
                    self.rebuildInspector()
                    return
                }
                self.change("Rename Class") { $0.className = name }
            }),
            ("Title", textField(form.title) { [weak self] value in self?.change("Window Title") { $0.title = value } }),
            ("Size", pair(geometry("width", form.width) { [weak self] value in
                self?.change("Window Size") { $0.width = max(80, value) }
            }, geometry("height", form.height) { [weak self] value in
                self?.change("Window Size") { $0.height = max(60, value) }
            })),
            ("", checkbox("Resizable", form.resizable) { [weak self] value in
                self?.change("Window Resizable") { $0.resizable = value }
            }),
        ])
        section("Window Events")
        grid(library.windowEvents.map { event in
            (event.label, eventRow(event: event.name, callback: form.events[event.name] ?? "", uid: nil,
                                   placeholder: event.name == "start" ? "setup" : "on_\(event.name)"))
        })
        let hint = NSTextField(wrappingLabelWithString:
            "Select an element to edit it. Callbacks become methods of the class; the builder adds new ones and never deletes your code.")
        hint.font = .systemFont(ofSize: 11)
        hint.textColor = Theme.muted
        inspector.addArrangedSubview(hint)
        hint.widthAnchor.constraint(equalTo: inspector.widthAnchor, constant: -24).isActive = true
    }

    private func geometry(_ key: String, _ value: CGFloat, action: @escaping (CGFloat) -> Void) -> NSTextField {
        let field = numberField(value, action: action)
        geometryFields[key] = field
        return field
    }

    private func refreshGeometryFields() {
        let selected = canvas.selection.count == 1 ? canvas.selection.first.flatMap { form.widget($0) } : nil
        let values: [String: CGFloat]
        if let widget = selected {
            values = ["x": widget.frame.minX, "y": widget.frame.minY, "w": widget.frame.width, "h": widget.frame.height]
        } else {
            values = ["width": form.width, "height": form.height]
        }
        for (key, value) in values { geometryFields[key]?.stringValue = String(Int(value.rounded())) }
    }

    private func eventRow(event: String, callback: String, uid: Int?, placeholder: String) -> NSView {
        let field = textField(callback, placeholder: placeholder, monospaced: true) { [weak self] value in
            guard let self else { return }
            let name = value.trimmingCharacters(in: .whitespaces)
            if !name.isEmpty && (!GuiForm.isIdentifier(name) || name.hasPrefix("_")) {
                self.setStatus("“\(name)” is not a valid method name.", error: true)
                self.rebuildInspector()
                return
            }
            self.change(name.isEmpty ? "Disconnect Callback" : "Set Callback") { form in
                if let uid, let index = form.index(uid) { form.widgets[index].events[event] = name }
                else if uid == nil { form.events[event] = name }
            }
        }
        let go = smallButton("arrow.right.circle", tip: "Show the callback in the script (creates it if needed)") {
            [weak self] in self?.connect(event: event, of: uid)
        }
        return pair(field, go)
    }

    private func buildWidgetInspector(_ widget: GuiWidget) {
        guard let spec = library.spec(widget.type) else { return }
        let uid = widget.uid
        section(spec.label)
        grid([
            ("Name", textField(widget.name, monospaced: true) { [weak self] value in
                guard let self else { return }
                let name = value.trimmingCharacters(in: .whitespaces)
                guard self.validName(name, current: widget.name) else {
                    self.rebuildInspector()
                    return
                }
                self.renameWidget(uid, to: name)
            }),
            ("Position", pair(geometry("x", widget.frame.minX) { [weak self] value in
                self?.change("Move Element") { form in if let i = form.index(uid) { form.widgets[i].frame.origin.x = value } }
            }, geometry("y", widget.frame.minY) { [weak self] value in
                self?.change("Move Element") { form in if let i = form.index(uid) { form.widgets[i].frame.origin.y = value } }
            })),
            ("Size", pair(geometry("w", widget.frame.width) { [weak self] value in
                self?.change("Resize Element") { form in if let i = form.index(uid) { form.widgets[i].frame.size.width = max(4, value) } }
            }, geometry("h", widget.frame.height) { [weak self] value in
                self?.change("Resize Element") { form in if let i = form.index(uid) { form.widgets[i].frame.size.height = max(2, value) } }
            })),
            ("Anchors", anchorControl(widget)),
        ])
        if !spec.props.isEmpty {
            section("Properties")
            grid(spec.props.map { prop in
                let value = widget.props[prop.name] ?? prop.defaultValue
                let setter: (String) -> Void = { [weak self] value in
                    self?.change("Change \(prop.label)") { form in
                        if let index = form.index(uid) { form.widgets[index].props[prop.name] = value }
                    }
                }
                let control: NSView
                switch prop.kind {
                case "bool": control = checkbox("", value == "true") { setter($0 ? "true" : "false") }
                case "choice": control = popup(prop.choices, value, action: setter)
                case "number":
                    control = textField(value, monospaced: true) { [weak self] text in
                        let trimmed = text.trimmingCharacters(in: .whitespaces)
                        guard Double(trimmed) != nil else {
                            self?.setStatus("\(prop.label) must be a number.", error: true)
                            self?.rebuildInspector()
                            return
                        }
                        setter(trimmed)
                    }
                case "list": control = textField(value, placeholder: "comma-separated", action: setter)
                default: control = textField(value, action: setter)
                }
                return (prop.label, control)
            })
        }
        if !spec.events.isEmpty {
            section("Events")
            grid(spec.events.map { event in
                (event.label, eventRow(event: event.name, callback: widget.events[event.name] ?? "", uid: uid,
                                       placeholder: "on_\(widget.name)_\(event.name)"))
            })
        }
        let access = NSTextField(wrappingLabelWithString: accessHint(widget))
        access.font = .monospacedSystemFont(ofSize: 10.5, weight: .regular)
        access.textColor = Theme.muted
        access.isSelectable = true
        inspector.addArrangedSubview(access)
        access.widthAnchor.constraint(equalTo: inspector.widthAnchor, constant: -24).isActive = true
    }

    /// How callbacks reach the widget and its value.
    private func accessHint(_ widget: GuiWidget) -> String {
        let name = widget.name
        switch widget.type {
        case "Entry", "Spinbox", "Dropdown", "Slider", "Checkbox", "ProgressBar":
            return "self.\(name)\nself.\(name)_var.get() / .set(…)"
        case "Radio": return "self.\(name)\nself.\(widget.props["group"] ?? "choice")_var.get()"
        case "Plot": return "self.\(name)_ax.plot(x, y)\nself.\(name)_canvas.draw_idle()"
        case "TextArea": return "self.\(name).get('1.0', 'end-1c')"
        case "ListBox": return "self.\(name).curselection()"
        case "Table": return "self.\(name).insert('', 'end', values=(…))"
        case "Tabs": return "self.\(name)_page1 … (page frames)"
        default: return "self.\(name)"
        }
    }

    private func anchorControl(_ widget: GuiWidget) -> NSView {
        let uid = widget.uid
        let boxes = [("L", "Left"), ("T", "Top"), ("R", "Right"), ("B", "Bottom")].map { letter, title in
            let box = checkbox(letter, widget.anchors.contains(letter)) { [weak self] on in
                self?.change("Change Anchors") { form in
                    guard let index = form.index(uid) else { return }
                    var anchors = form.widgets[index].anchors.replacingOccurrences(of: letter, with: "")
                    if on { anchors += letter }
                    form.widgets[index].anchors = "LRTB".filter { anchors.contains($0) }
                }
            }
            box.toolTip = "Keep the distance to the \(title.lowercased()) edge when the window is resized"
            return box
        }
        let stack = NSStackView(views: boxes)
        stack.orientation = .horizontal
        stack.spacing = 4
        return stack
    }

    private func buildMultipleInspector(_ widgets: [GuiWidget]) {
        section("\(widgets.count) Elements")
        let uids = Set(widgets.map(\.uid))
        func align(_ title: String, _ symbol: String, _ transform: @escaping (inout CGRect, CGRect) -> Void) -> NSButton {
            smallButton(symbol, tip: title) { [weak self] in
                guard let self else { return }
                let reference = widgets.first!.frame
                self.change(title) { form in
                    for index in form.widgets.indices where uids.contains(form.widgets[index].uid) {
                        transform(&form.widgets[index].frame, reference)
                    }
                }
            }
        }
        let buttons = [
            align("Align Left Edges", "align.horizontal.left") { $0.origin.x = $1.minX },
            align("Align Centers", "align.horizontal.center") { $0.origin.x = $1.midX - $0.width / 2 },
            align("Align Right Edges", "align.horizontal.right") { $0.origin.x = $1.maxX - $0.width },
            align("Align Top Edges", "align.vertical.top") { $0.origin.y = $1.minY },
            align("Align Bottom Edges", "align.vertical.bottom") { $0.origin.y = $1.maxY - $0.height },
            align("Same Width", "arrow.left.and.right") { $0.size.width = $1.width },
            align("Same Height", "arrow.up.and.down") { $0.size.height = $1.height },
        ]
        let row = NSStackView(views: buttons)
        row.orientation = .horizontal
        row.spacing = 4
        inspector.addArrangedSubview(row)
        let hint = NSTextField(wrappingLabelWithString: "Alignment uses the first selected element as reference.")
        hint.font = .systemFont(ofSize: 11)
        hint.textColor = Theme.muted
        inspector.addArrangedSubview(hint)
    }

    // MARK: Toolbar

    private static let tools: [String: (String, String, Selector, String)] = [
        "run": ("Run App", "play.circle.fill", #selector(runApp), "Run the window in the session (⌘R)"),
        "script": ("Script", "doc.text", #selector(showScript), "Show the script in the editor"),
        "save": ("Save", "arrow.down.doc", #selector(saveScript), "Save the script (⌘S)"),
        "delete": ("Delete", "trash", #selector(GuiCanvasView.delete(_:)), "Delete the selected elements"),
        "front": ("Bring to Front", "square.3.layers.3d.top.filled", #selector(GuiCanvasView.bringToFront(_:)),
                  "Draw the selected elements above the others"),
    ]

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        let id = NSToolbarItem.Identifier.init(rawValue:)
        return [id("save"), id("script"), .flexibleSpace, id("delete"), id("front"), .flexibleSpace, id("run")]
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
        if identifier.rawValue == "run" { image = image?.withSymbolConfiguration(.init(paletteColors: [.white, Theme.accent])) }
        item.image = image
        item.isBordered = true
        // Canvas commands travel the responder chain; the others go to the builder.
        if ["delete", "front"].contains(identifier.rawValue) {
            item.target = canvas
        } else {
            item.target = self
        }
        item.action = action
        return item
    }
}

/// Document view for the inspector scroll view (content starts at the top).
private final class FlippedStack: NSView {
    override var isFlipped: Bool { true }
}
