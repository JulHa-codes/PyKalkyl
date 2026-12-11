import AppKit
import os.log
import UniformTypeIdentifiers

final class IDEWindowController: NSWindowController, NSWindowDelegate, NSTableViewDataSource,
    NSTableViewDelegate, NSOutlineViewDataSource, NSOutlineViewDelegate, NSTabViewDelegate, NSTextFieldDelegate {

    /// Workspace archive extensions; `.mplworkspace` files were saved by earlier versions.
    static let workspaceExtensions = ["pkworkspace", "mplworkspace"]

    private final class FileEntry {
        let url: URL
        let directory: Bool
        var children: [FileEntry]?

        init(url: URL, directory: Bool) {
            self.url = url
            self.directory = directory
        }
    }

    let smoke: Bool
    private let smokeScript: URL?
    private let performance: DesktopBenchmark?
    private(set) var activeDirectory: URL
    private var root: FileEntry
    private var paths: [String] = []
    private var workerGeneration = 0
    private lazy var worker = makeWorker()
    private(set) var workerReady = false
    private var workerStarting = true
    var busy = false
    enum DebugState { case idle, running, paused }
    private(set) var debugState = DebugState.idle
    /// A console command is running in the paused frame.
    private var debugConsoleBusy = false
    private var debugLocation: DebugLocation?
    private weak var debugEntry: EditorTab?
    private weak var debugEditor: EditorTab?
    /// A GUI builder window runs in the session (`app_running` … `app_closed`).
    private(set) var appRunning = false
    private var appTitle = ""
    private var guiBuilders: [GuiBuilderWindowController] = []
    private var guiSmoke: GuiSmokeTest?
    /// Optimizer Studio and Network Lab windows, job indicator (IDEWindowController+Studio.swift).
    let studio = StudioIntegration()

    private let browser = NSOutlineView()
    private let directoryLabel = NSTextField(labelWithString: "")
    let editors = NSTabView()
    private var tabs: [EditorTab] = []
    private var nextTab = 1
    private let console = NSTextView(usingTextLayoutManager: true)
    private let input = NSTextField(string: "")
    private let prompt = NSTextField(labelWithString: ">>>")
    private var pendingOutput: [(String, Bool)] = []
    private var outputScheduled = false
    private var consoleSucceeded = false
    private(set) var continuation = ""
    private var historyCursor: Int?
    private var savedInput = ""
    private let workspace = NSTableView()
    private let historyTable = NSTableView()
    private(set) var variables: [WorkspaceVariable] = []
    private var history: [String]
    private var detailWindows: [String: WorkspaceWindowController] = [:]
    private var figures: [Int: PlotWindowController] = [:]
    private var pendingFigureCloses: Set<Int> = []
    private var helpWindow: HelpWindowController?
    private var licensesWindow: LicensesWindowController?
    private var modelWindows: [ModelWindowController] = []
    let status = NSTextField(labelWithString: "Starting Python…")
    private let closeEditor = NSButton()
    private let debugLocationLabel = NSTextField(labelWithString: "")
    private var importWindow: ImportWindowController?
    private let debugControls = NSStackView()
    private let stepIn = NSButton()
    private let stepOver = NSButton()
    private let continueDebug = NSButton()
    private let stopDebug = NSButton()
    private let send = NSButton()
    private var smokeStarted = false
    private var smokeWorkspaceVisible = false
    private var smokePlots: [Int: String] = [:]
    private var smokeEditVerified = false
    private var smokeDebugging = false
    private var smokeUsedPausedConsole = false
    private var smokeDebugSteps: [(line: Int, button: NSButton)] = []

    /// `--smoke-model PATH`: scripted block diagram editor check (ModelSmokeTest).
    private let smokeModel: URL?
    private var modelSmoke: ModelSmokeTest?

    init(directory: URL, smoke: Bool, performance: DesktopBenchmark?, smokeScript: URL?, smokeModel: URL? = nil) {
        self.smoke = smoke
        self.smokeScript = smokeScript
        self.smokeModel = smokeModel
        self.performance = performance
        activeDirectory = directory
        root = FileEntry(url: directory, directory: true)
        history = smoke || performance != nil ? [] : (UserDefaults.standard.stringArray(forKey: "commandHistory") ?? [])
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1300, height: 825),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered, defer: false
        )
        window.title = "PyKalkyl"
        window.minSize = NSSize(width: 830, height: 500)
        window.tabbingMode = .disallowed
        super.init(window: window)
        window.delegate = self
        buildView()
        if !smoke && performance == nil && smokeModel == nil && !CommandLine.arguments.contains("--smoke-gui")
            && StudioSmokeTest.requested == nil {
            window.setFrameAutosaveName("PyKalkyl.MainWindow")
        }
        if smoke || performance != nil || !window.setFrameUsingName("PyKalkyl.MainWindow") { window.center() }
        newFile()
        updateControls()
    }

    required init?(coder: NSCoder) { nil }

    func start() {
        worker.start()
        if smoke {
            DispatchQueue.main.asyncAfter(deadline: .now() + 20) { [weak self] in
                self?.finishSmoke("Timed out")
            }
        }
        if performance != nil {
            DispatchQueue.main.asyncAfter(deadline: .now() + 35) { [weak self] in
                self?.finishPerformance("Timed out")
            }
        }
    }

    func stop() {
        worker.shutdown()
    }

    // MARK: Layout ("Kalkyl Studio")
    //
    // Navigator sidebar (files / history) · editor and console cards · variables inspector.
    // The navigator and the inspector collapse from the toolbar; nothing is removed.

    private func buildView() {
        guard let window else { return }
        window.backgroundColor = Theme.canvas
        let navigatorView = buildNavigator()
        let editorView = buildEditors()
        let consoleView = buildConsole()
        let workspaceView = buildWorkspace()

        let center = NSSplitViewController()
        center.splitView.isVertical = false
        center.splitView.dividerStyle = .thin
        for (view, minimum) in [(editorView, CGFloat(160)), (consoleView, 110)] {
            let item = NSSplitViewItem(viewController: controller(for: padded(view)))
            item.minimumThickness = minimum
            center.addSplitViewItem(item)
        }
        let centerView = SurfaceView(fill: Theme.canvas)
        let centerHost = NSViewController()
        centerHost.view = centerView
        centerHost.addChild(center)
        pin(center.view, in: centerView, inset: 0)

        let sidebarItem = NSSplitViewItem(sidebarWithViewController: controller(for: navigatorView))
        sidebarItem.minimumThickness = 170
        sidebarItem.maximumThickness = 420
        sidebarItem.canCollapse = true
        let centerItem = NSSplitViewItem(viewController: centerHost)
        centerItem.minimumThickness = 360
        let inspectorHost = controller(for: padded(workspaceView, leading: 0))
        let inspector = NSSplitViewItem(viewController: inspectorHost)
        inspector.minimumThickness = 220
        inspector.maximumThickness = 520
        inspector.canCollapse = true
        let panes = NSSplitViewController()
        panes.splitView.isVertical = true
        panes.splitView.dividerStyle = .thin
        [sidebarItem, centerItem, inspector].forEach(panes.addSplitViewItem)
        navigatorItem = sidebarItem
        inspectorItem = inspector
        DispatchQueue.main.async { [weak panes] in
            guard let split = panes?.splitView else { return }
            split.setPosition(220, ofDividerAt: 0)
            split.setPosition(split.bounds.width - 290, ofDividerAt: 1)
            let inner = center.splitView
            inner.setPosition(inner.bounds.height * 0.66, ofDividerAt: 0)
        }

        let statusBar = buildStatusBar()
        let controller = NSViewController()
        let container = SurfaceView(fill: Theme.canvas)
        controller.view = container
        controller.addChild(panes)
        [panes.view, statusBar].forEach {
            container.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            panes.view.topAnchor.constraint(equalTo: container.topAnchor),
            panes.view.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            panes.view.trailingAnchor.constraint(equalTo: container.trailingAnchor),
            panes.view.bottomAnchor.constraint(equalTo: statusBar.topAnchor),
            statusBar.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            statusBar.trailingAnchor.constraint(equalTo: container.trailingAnchor),
            statusBar.bottomAnchor.constraint(equalTo: container.bottomAnchor),
            statusBar.heightAnchor.constraint(equalToConstant: 26),
        ])
        window.contentViewController = controller
        let toolbar = NSToolbar(identifier: "PyKalkyl.Studio")
        toolbar.displayMode = .iconOnly
        toolbar.allowsUserCustomization = true
        toolbar.autosavesConfiguration = true
        window.toolbarStyle = .unified
        toolbar.delegate = self
        window.toolbar = toolbar
    }

    private var navigatorItem: NSSplitViewItem?
    private var inspectorItem: NSSplitViewItem?
    private let navigatorPages = NSTabView()
    private let navigatorSwitch = NSSegmentedControl()
    private let tabStrip = EditorTabStrip()
    private let statusDot = StatusDot()
    private let folderLabel = NSTextField(labelWithString: "")
    private let variableCount = NSTextField(labelWithString: "")

    @objc private func toggleNavigator() {
        guard let item = navigatorItem else { return }
        item.animator().isCollapsed.toggle()
    }

    @objc private func toggleInspector() {
        guard let item = inspectorItem else { return }
        item.animator().isCollapsed.toggle()
    }

    @objc private func showFiles() { selectNavigatorPage(0) }
    @objc private func showHistory() { selectNavigatorPage(1) }

    private func selectNavigatorPage(_ index: Int) {
        if navigatorItem?.isCollapsed == true { navigatorItem?.animator().isCollapsed = false }
        navigatorSwitch.selectedSegment = index
        navigatorPages.selectTabViewItem(at: index)
    }

    @objc private func navigatorSwitched(_ sender: NSSegmentedControl) {
        navigatorPages.selectTabViewItem(at: max(0, sender.selectedSegment))
    }

    /// Wraps a card with the gap that separates the floating cards.
    private func padded(_ view: NSView, leading: CGFloat = 6) -> NSView {
        let host = SurfaceView(fill: Theme.canvas)
        host.addSubview(view)
        view.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            view.topAnchor.constraint(equalTo: host.topAnchor, constant: 6),
            view.bottomAnchor.constraint(equalTo: host.bottomAnchor, constant: -2),
            view.leadingAnchor.constraint(equalTo: host.leadingAnchor, constant: leading),
            view.trailingAnchor.constraint(equalTo: host.trailingAnchor, constant: -6),
        ])
        return host
    }

    private func controller(for view: NSView) -> NSViewController {
        let controller = NSViewController()
        controller.view = view
        return controller
    }

    private func buildNavigator() -> NSView {
        let content = NSView()
        navigatorSwitch.segmentCount = 2
        navigatorSwitch.segmentStyle = .automatic
        navigatorSwitch.trackingMode = .selectOne
        for (index, (label, symbol)) in [("Files", "folder"), ("History", "clock.arrow.circlepath")].enumerated() {
            navigatorSwitch.setImage(NSImage(systemSymbolName: symbol, accessibilityDescription: label), forSegment: index)
            navigatorSwitch.setLabel(label, forSegment: index)
            navigatorSwitch.setImageScaling(.scaleProportionallyDown, forSegment: index)
            navigatorSwitch.setToolTip(label, forSegment: index)
        }
        navigatorSwitch.selectedSegment = 0
        navigatorSwitch.target = self
        navigatorSwitch.action = #selector(navigatorSwitched(_:))
        navigatorSwitch.setAccessibilityLabel("Navigator")
        navigatorPages.tabViewType = .noTabsNoBorder
        navigatorPages.drawsBackground = false
        for (identifier, view) in [("files", buildBrowser()), ("history", buildHistory())] {
            let item = NSTabViewItem(identifier: identifier)
            item.view = view
            navigatorPages.addTabViewItem(item)
        }
        [navigatorSwitch, navigatorPages].forEach {
            content.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            navigatorSwitch.topAnchor.constraint(equalTo: content.topAnchor, constant: 8),
            navigatorSwitch.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 10),
            navigatorSwitch.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -10),
            navigatorPages.topAnchor.constraint(equalTo: navigatorSwitch.bottomAnchor, constant: 8),
            navigatorPages.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            navigatorPages.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            navigatorPages.bottomAnchor.constraint(equalTo: content.bottomAnchor),
        ])
        return content
    }

    private func buildBrowser() -> NSView {
        let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("files"))
        column.minWidth = 125
        browser.addTableColumn(column)
        browser.outlineTableColumn = column
        browser.headerView = nil
        browser.style = .sourceList
        browser.rowHeight = 24
        browser.backgroundColor = .clear
        browser.usesAlternatingRowBackgroundColors = false
        browser.columnAutoresizingStyle = .lastColumnOnlyAutoresizingStyle
        browser.dataSource = self
        browser.delegate = self
        browser.target = self
        browser.doubleAction = #selector(openBrowserSelection)
        browser.setAccessibilityLabel("Project files")
        let content = NSView()
        directoryLabel.font = .systemFont(ofSize: 11, weight: .semibold)
        directoryLabel.textColor = Theme.muted
        directoryLabel.lineBreakMode = .byTruncatingHead
        directoryLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        updateDirectoryLabel()
        let parentButton = Theme.iconButton("arrow.up.circle", tip: "Parent folder", target: self,
                                            action: #selector(goToParent))
        let chooser = Theme.iconButton("folder.badge.plus", tip: "Choose active folder", target: self,
                                       action: #selector(chooseDirectory))
        let spacer = NSView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        let controls = NSStackView(views: [directoryLabel, spacer, parentButton, chooser])
        controls.orientation = .horizontal
        controls.spacing = 4
        let scroller = scrolling(browser)
        scroller.drawsBackground = false
        [controls, scroller].forEach {
            content.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            controls.topAnchor.constraint(equalTo: content.topAnchor, constant: 2),
            controls.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 14),
            controls.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -8),
            scroller.topAnchor.constraint(equalTo: controls.bottomAnchor, constant: 4),
            scroller.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            scroller.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            scroller.bottomAnchor.constraint(equalTo: content.bottomAnchor)
        ])
        return content
    }

    private func buildEditors() -> NSView {
        editors.tabViewType = .noTabsNoBorder
        editors.drawsBackground = false
        editors.delegate = self
        editors.setAccessibilityLabel("Editor tabs")
        tabStrip.onSelect = { [weak self] index in
            guard let self, self.tabs.indices.contains(index) else { return }
            self.editors.selectTabViewItem(self.tabs[index].item)
        }
        tabStrip.onClose = { [weak self] index in
            guard let self, self.tabs.indices.contains(index) else { return }
            self.editors.selectTabViewItem(self.tabs[index].item)
            self.closeTab()
        }
        // The run and file commands live in the window toolbar. While a script is
        // paused, a debug bar above the editor shows the location and step controls.
        let actions: [(NSButton, String, String, Selector, NSColor?)] = [
            (continueDebug, "Continue", "play.fill", #selector(debugContinue), Theme.success),
            (stepOver, "Step", "arrow.turn.down.right", #selector(debugStepOver), nil),
            (stepIn, "Step In", "arrow.down.to.line", #selector(debugStepIn), nil),
            (stopDebug, "Stop", "stop.fill", #selector(debugStop), Theme.danger),
        ]
        for (button, title, symbol, action, tint) in actions {
            button.title = title
            button.image = NSImage(systemSymbolName: symbol, accessibilityDescription: title)
            button.imagePosition = .imageLeading
            button.contentTintColor = tint
            button.bezelStyle = .accessoryBarAction
            button.controlSize = .small
            button.font = .systemFont(ofSize: 11, weight: .medium)
            button.target = self
            button.action = action
            let shortcuts = [#selector(debugContinue): "F5", #selector(debugStepOver): "F6",
                             #selector(debugStepIn): "F7", #selector(debugStop): "⇧F5"]
            button.toolTip = shortcuts[action].map { "\(title) (\($0))" } ?? title
        }
        let pauseIcon = NSImageView(image: NSImage(systemSymbolName: "pause.circle.fill",
                                                   accessibilityDescription: "Paused")!)
        pauseIcon.contentTintColor = Theme.amber
        debugLocationLabel.font = .systemFont(ofSize: 11, weight: .semibold)
        debugLocationLabel.lineBreakMode = .byTruncatingMiddle
        debugLocationLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let spacer = NSView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        [pauseIcon, debugLocationLabel, spacer, continueDebug, stepOver, stepIn, stopDebug].forEach {
            debugControls.addArrangedSubview($0)
        }
        debugControls.orientation = .horizontal
        debugControls.spacing = 6
        debugControls.edgeInsets = NSEdgeInsets(top: 4, left: 10, bottom: 4, right: 8)
        debugControls.wantsLayer = true
        debugControls.layer?.backgroundColor = Theme.rgb(0xFFB547, alpha: 0.16).cgColor
        debugControls.setAccessibilityLabel("Debugger controls")
        let bars = NSStackView(views: [tabStrip, debugControls])
        bars.orientation = .vertical
        bars.alignment = .leading
        bars.spacing = 0
        bars.detachesHiddenViews = true
        for view in [tabStrip, debugControls] as [NSView] {
            view.widthAnchor.constraint(equalTo: bars.widthAnchor).isActive = true
        }
        bars.setHuggingPriority(.required, for: .vertical)
        let stack = NSView()
        [bars, editors].forEach {
            stack.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            bars.topAnchor.constraint(equalTo: stack.topAnchor),
            bars.leadingAnchor.constraint(equalTo: stack.leadingAnchor),
            bars.trailingAnchor.constraint(equalTo: stack.trailingAnchor),
            editors.topAnchor.constraint(equalTo: bars.bottomAnchor),
            editors.leadingAnchor.constraint(equalTo: stack.leadingAnchor),
            editors.trailingAnchor.constraint(equalTo: stack.trailingAnchor),
            editors.bottomAnchor.constraint(equalTo: stack.bottomAnchor),
        ])
        let add = Theme.iconButton("plus", tip: "New script (⌘N)", target: self, action: #selector(newFile))
        closeEditor.image = NSImage(systemSymbolName: "xmark", accessibilityDescription: "Close tab")
        closeEditor.target = self
        closeEditor.action = #selector(closeTab)
        closeEditor.bezelStyle = .accessoryBarAction
        closeEditor.isBordered = false
        closeEditor.symbolConfiguration = .init(pointSize: 11, weight: .medium)
        closeEditor.toolTip = "Close tab (⌘W)"
        closeEditor.contentTintColor = Theme.muted
        return CardView(title: "Editor", symbol: "chevron.left.forwardslash.chevron.right",
                        accessories: [add, closeEditor], content: stack)
    }

    private func buildConsole() -> NSView {
        let content = SurfaceView(fill: Theme.console)
        let font = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
        console.isEditable = false
        console.isRichText = true
        console.font = font
        console.usesFindBar = true
        console.drawsBackground = true
        console.backgroundColor = Theme.console
        console.setAccessibilityLabel("Console output")
        let output = textScroll(console)
        output.drawsBackground = false
        prompt.font = .monospacedSystemFont(ofSize: 12, weight: .bold)
        prompt.textColor = Theme.accent
        prompt.setContentHuggingPriority(.required, for: .horizontal)
        input.placeholderString = "Run Python …  (↑ ↓ history)"
        input.font = font
        input.isBordered = false
        input.drawsBackground = false
        input.focusRingType = .none
        input.delegate = self
        input.target = self
        input.action = #selector(sendInput)
        input.setAccessibilityLabel("Console input")
        send.image = NSImage(systemSymbolName: "arrow.up.circle.fill", accessibilityDescription: "Execute")
        send.symbolConfiguration = .init(pointSize: 16, weight: .regular)
        send.target = self
        send.action = #selector(sendInput)
        send.bezelStyle = .accessoryBarAction
        send.isBordered = false
        send.contentTintColor = Theme.accent
        send.toolTip = "Execute (Return)"
        let command = NSStackView(views: [prompt, input, send])
        command.orientation = .horizontal
        command.spacing = 8
        command.alignment = .centerY
        let field = SurfaceView(fill: Theme.field, border: Theme.accentSoft, radius: 8)
        field.addSubview(command)
        command.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            command.leadingAnchor.constraint(equalTo: field.leadingAnchor, constant: 10),
            command.trailingAnchor.constraint(equalTo: field.trailingAnchor, constant: -6),
            command.topAnchor.constraint(equalTo: field.topAnchor, constant: 5),
            command.bottomAnchor.constraint(equalTo: field.bottomAnchor, constant: -5),
        ])
        [output, field].forEach {
            content.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            output.topAnchor.constraint(equalTo: content.topAnchor),
            output.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            output.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            output.bottomAnchor.constraint(equalTo: field.topAnchor, constant: -6),
            field.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 8),
            field.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -8),
            field.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -8)
        ])
        let clear = Theme.iconButton("trash", tip: "Clear console", target: self, action: #selector(clearConsole))
        return CardView(title: "Console", symbol: "terminal", accessories: [clear], content: content)
    }

    private func buildWorkspace() -> NSView {
        configure(workspace, columns: [("variable", "Variable", 240)], action: #selector(openWorkspaceSelection))
        workspace.headerView = nil
        workspace.rowHeight = 42
        workspace.usesAlternatingRowBackgroundColors = false
        workspace.style = .inset
        workspace.backgroundColor = Theme.card
        workspace.setAccessibilityLabel("Session variables")
        variableCount.font = .monospacedDigitSystemFont(ofSize: 10, weight: .semibold)
        variableCount.textColor = Theme.muted
        let scroll = scrolling(workspace)
        scroll.drawsBackground = false
        return CardView(title: "Variables", symbol: "cube.transparent", accessories: [variableCount], content: scroll)
    }

    private func buildHistory() -> NSView {
        configure(historyTable, columns: [("command", "Command", 235)], action: #selector(replayHistory))
        historyTable.headerView = nil
        historyTable.style = .sourceList
        historyTable.backgroundColor = .clear
        historyTable.usesAlternatingRowBackgroundColors = false
        historyTable.setAccessibilityLabel("History")
        let scroll = scrolling(historyTable)
        scroll.drawsBackground = false
        let hint = NSTextField(labelWithString: "Double-click to run again")
        hint.font = .systemFont(ofSize: 10.5)
        hint.textColor = Theme.muted
        let content = NSView()
        [hint, scroll].forEach {
            content.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            hint.topAnchor.constraint(equalTo: content.topAnchor, constant: 4),
            hint.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 14),
            scroll.topAnchor.constraint(equalTo: hint.bottomAnchor, constant: 4),
            scroll.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            scroll.bottomAnchor.constraint(equalTo: content.bottomAnchor),
        ])
        return content
    }

    private func buildStatusBar() -> NSView {
        let bar = SurfaceView(fill: Theme.canvas)
        status.font = .systemFont(ofSize: 11, weight: .medium)
        status.textColor = Theme.muted
        status.lineBreakMode = .byTruncatingTail
        status.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        status.setAccessibilityLabel("Python session status")
        statusDot.setContentHuggingPriority(.required, for: .horizontal)
        let folderIcon = NSImageView(image: NSImage(systemSymbolName: "folder.fill", accessibilityDescription: nil)!)
        folderIcon.symbolConfiguration = .init(pointSize: 10, weight: .regular)
        folderIcon.contentTintColor = Theme.muted
        folderLabel.font = .systemFont(ofSize: 11)
        folderLabel.textColor = Theme.muted
        folderLabel.lineBreakMode = .byTruncatingHead
        folderLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let brand = NSTextField(labelWithString: "PyKalkyl")
        brand.font = .systemFont(ofSize: 10.5, weight: .heavy)
        brand.textColor = Theme.accent
        let spacer = NSView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        let row = NSStackView(views: [statusDot, status, spacer, studioIndicatorView(), folderIcon, folderLabel, brand])
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 7
        row.setCustomSpacing(16, after: folderLabel)
        row.setCustomSpacing(16, after: studio.indicator)
        bar.addSubview(row)
        row.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            row.leadingAnchor.constraint(equalTo: bar.leadingAnchor, constant: 12),
            row.trailingAnchor.constraint(equalTo: bar.trailingAnchor, constant: -12),
            row.centerYAnchor.constraint(equalTo: bar.centerYAnchor),
            folderLabel.widthAnchor.constraint(lessThanOrEqualTo: bar.widthAnchor, multiplier: 0.45),
        ])
        return bar
    }

    /// Reflects the session state in the status dot.
    private func updateStatusDot() {
        if !workerReady {
            statusDot.color = workerStarting ? Theme.amber : Theme.danger
            statusDot.pulsing = workerStarting
        } else if debugState == .paused {
            statusDot.color = Theme.amber
            statusDot.pulsing = false
        } else if busy || debugState == .running {
            statusDot.color = Theme.accent
            statusDot.pulsing = true
        } else {
            statusDot.color = Theme.success
            statusDot.pulsing = false
        }
    }

    private func reloadTabStrip() {
        tabStrip.reload(tabs.map { tab in
            EditorTabStrip.Entry(title: tab.displayName, dirty: tab.isDirty, selected: tab.item == editors.selectedTabViewItem,
                                 tooltip: tab.url?.path ?? tab.name)
        }, closable: debugState == .idle)
    }

    private func configure(_ table: NSTableView, columns: [(String, String, CGFloat)], action: Selector) {
        for (id, title, width) in columns {
            let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier(id))
            column.title = title
            column.width = width
            table.addTableColumn(column)
        }
        table.rowHeight = 24
        table.columnAutoresizingStyle = .lastColumnOnlyAutoresizingStyle
        table.dataSource = self
        table.delegate = self
        table.target = self
        table.doubleAction = action
    }

    var selectedTab: EditorTab? {
        guard let selected = editors.selectedTabViewItem else { return nil }
        return tabs.first { $0.item == selected }
    }

    @objc private func newFile() {
        let title = nextTab == 1 ? "Untitled.py" : "Untitled \(nextTab).py"
        nextTab += 1
        addEditor(EditorTab(url: nil, name: title, source: ""))
    }

    private func addEditor(_ editor: EditorTab) {
        editor.onLabelChange = { [weak self] in self?.reloadTabStrip() }
        editor.onBreakpointsChange = { [weak self] in self?.breakpointsChangedWhileRunning() }
        editor.onHover = { [weak self, weak editor] name, reply in
            guard let self, let editor else { return reply(nil) }
            self.describeVariable(name, in: editor, reply: reply)
        }
        tabs.append(editor)
        editors.addTabViewItem(editor.item)
        editors.selectTabViewItem(editor.item)
        window?.makeFirstResponder(editor.textView)
        updateControls()
    }

    func tabView(_ tabView: NSTabView, didSelect tabViewItem: NSTabViewItem?) {
        if let editor = selectedTab { window?.makeFirstResponder(editor.textView) }
        updateControls()
    }

    @objc private func chooseScript() {
        guard let window else { return }
        let picker = NSOpenPanel()
        picker.directoryURL = activeDirectory
        picker.allowsMultipleSelection = true
        picker.allowedContentTypes = [UTType(filenameExtension: "py") ?? .plainText]
        picker.beginSheetModal(for: window) { [weak self] response in
            if response == .OK { picker.urls.forEach { self?.openScript($0) } }
        }
    }

    @discardableResult func openScript(_ url: URL, reportError: Bool = true) -> Bool {
        let url = url.standardizedFileURL
        if let existing = openEditor(for: url) {
            editors.selectTabViewItem(existing.item)
            window?.makeFirstResponder(existing.textView)
            return true
        }
        do {
            let script = try String(contentsOf: url, encoding: .utf8)
            addEditor(EditorTab(url: url, name: url.lastPathComponent, source: script))
            return true
        } catch {
            if !smoke && reportError { showError(error, message: "Could not open \(url.lastPathComponent)") }
            return false
        }
    }

    @objc private func chooseMScript() {
        guard let window, workerReady, !busy else { return }
        let picker = NSOpenPanel()
        picker.directoryURL = activeDirectory
        picker.allowedContentTypes = [UTType(filenameExtension: "m") ?? .plainText]
        picker.beginSheetModal(for: window) { [weak self] response in
            if response == .OK, let url = picker.url { self?.importMScript(url) }
        }
    }

    private func importMScript(_ url: URL, completion: ((Result<EditorTab, Error>) -> Void)? = nil) {
        let finish: (Result<EditorTab, Error>) -> Void = { [weak self] result in
            if let completion {
                completion(result)
            } else if case let .failure(error) = result {
                self?.showMScriptImportError(error, file: url)
            }
        }
        do {
            guard workerReady && !busy else { throw WorkerError("Wait for Python to be ready before importing.") }
            guard url.pathExtension.lowercased() == "m" else { throw WorkerError("Select an .m script.") }
            let source = try String(contentsOf: url, encoding: .utf8)
            busy = true
            updateControls()
            status.stringValue = "Translating .m script…"
            request("translate_m_script", ["source": source, "filename": url.path]) { [weak self] result in
                guard let self else { return }
                self.busy = false
                self.updateControls()
                if self.workerReady { self.status.stringValue = "Python ready" }
                finish(result.flatMap { data in
                    guard let python = data["source"] as? String else {
                        return .failure(WorkerError("The worker did not return translated Python."))
                    }
                    let name = url.deletingPathExtension().lastPathComponent + ".py"
                    let editor = EditorTab(url: nil, name: name, source: python, isDirty: true)
                    self.addEditor(editor)
                    return .success(editor)
                })
            }
        } catch {
            finish(.failure(error))
        }
    }

    /// Shows the importer's diagnostic without the file path; missing functions get their own title.
    private func showMScriptImportError(_ error: Error, file url: URL) {
        let name = url.lastPathComponent
        guard let diagnostic = (error as? WorkerError)?.diagnostic,
              let message = diagnostic["message"] as? String else {
            showError(error, message: "Could not import \(name)")
            return
        }
        if diagnostic["functions"] != nil {
            showError(WorkerError(message), message: "\(name) uses functions that cannot be imported")
        } else {
            let line = diagnostic["line"] as? Int ?? 1, column = diagnostic["column"] as? Int ?? 1
            showError(WorkerError("Line \(line), column \(column): \(message)"), message: "Could not import \(name)")
        }
    }

    @objc private func saveScript() {
        if let model = keyModelWindow { model.saveModel(); return }
        guard debugState == .idle, let editor = selectedTab else { return }
        if let url = editor.url { save(editor, to: url) }
        else { chooseScriptDestination(editor) }
    }

    @objc private func saveScriptAs() {
        if let model = keyModelWindow { model.saveModelAs(); return }
        if debugState == .idle, let editor = selectedTab { chooseScriptDestination(editor) }
    }

    private func chooseScriptDestination(_ editor: EditorTab) {
        guard let window else { return }
        let picker = NSSavePanel()
        picker.directoryURL = editor.url?.deletingLastPathComponent() ?? activeDirectory
        picker.nameFieldStringValue = editor.url?.lastPathComponent ?? editor.name
        picker.allowedContentTypes = [UTType(filenameExtension: "py") ?? .plainText]
        picker.beginSheetModal(for: window) { [weak self] response in
            guard response == .OK, let url = picker.url else { return }
            self?.save(editor, to: url)
        }
    }

    func save(_ editor: EditorTab, to url: URL) {
        do {
            try saveEditor(editor, to: url)
        } catch {
            showError(error, message: "Could not save \(url.lastPathComponent)")
        }
    }

    private func saveEditor(_ editor: EditorTab, to url: URL) throws {
        if openEditor(for: url, excluding: editor) != nil {
            throw EditorDestinationConflict(filename: url.lastPathComponent)
        }
        try editor.save(to: url)
        reloadBrowser()
    }

    func openEditor(for url: URL, excluding excluded: EditorTab? = nil) -> EditorTab? {
        let destination = url.standardizedFileURL.resolvingSymlinksInPath()
        let destinationID = try? destination.resourceValues(forKeys: [.fileResourceIdentifierKey]).fileResourceIdentifier
        return tabs.first { editor in
            guard editor !== excluded, let url = editor.url else { return false }
            let current = url.resolvingSymlinksInPath()
            if current == destination { return true }
            guard let destinationID,
                  let currentID = try? current.resourceValues(forKeys: [.fileResourceIdentifierKey]).fileResourceIdentifier
            else { return false }
            return destinationID.isEqual(currentID)
        }
    }

    private struct EditorDestinationConflict: LocalizedError {
        let filename: String

        var errorDescription: String? {
            "\(filename) is already open in another tab. Choose a different file or close that tab first."
        }
    }

    @objc private func closeTab() {
        guard debugState == .idle, let editor = selectedTab else { return }
        let close = { [weak self] in
            guard let self else { return }
            self.editors.removeTabViewItem(editor.item)
            self.tabs.removeAll { $0 === editor }
            if self.tabs.isEmpty { self.newFile() }
            self.updateControls()
        }
        guard editor.isDirty, let window else {
            close()
            return
        }
        let alert = NSAlert()
        alert.messageText = "Discard changes to \(editor.url?.lastPathComponent ?? editor.name)?"
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Discard Changes")
        alert.beginSheetModal(for: window) { response in
            if response == .alertSecondButtonReturn { close() }
        }
    }

    private var discardConfirmed = false

    func confirmDiscardAll() -> Bool {
        if discardConfirmed { return true }
        for model in modelWindows where !model.confirmDiscard() { return false }
        if !tabs.contains(where: \.isDirty) { return true }
        let alert = NSAlert()
        alert.messageText = "Close with unsaved scripts?"
        alert.informativeText = "Changes in unsaved editor tabs will be discarded."
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Discard Changes")
        discardConfirmed = alert.runModal() == .alertSecondButtonReturn
        return discardConfirmed
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        guard confirmDiscardAll() else { return false }
        NSApp.terminate(nil)
        return false
    }

    private func workerChanged(_ state: WorkerState) {
        switch state {
        case .starting:
            workerReady = false
            workerStarting = true
            status.stringValue = "Starting Python…"
        case .ready:
            workerReady = true
            workerStarting = false
            status.stringValue = "Python ready"
            if smoke && !smokeStarted { startSmoke() }
            else if performance != nil { startPerformance() }
            else if let smokeModel, modelSmoke == nil { startModelSmoke(smokeModel) }
            else if CommandLine.arguments.contains("--smoke-gui"), guiSmoke == nil { startGuiSmoke() }
            else if let tool = StudioSmokeTest.requested, !studio.smokeStarted { startStudioSmoke(tool) }
            else {
                request("snapshot", [:]) { [weak self] result in
                    if case let .success(snapshot) = result { self?.apply(snapshot) }
                    if self?.smoke == true {
                        self?.verifySmokeRestart(result)
                    }
                }
            }
        case let .stopped(message):
            workerReady = false
            workerStarting = false
            busy = false
            clearDebugging()
            continuation = ""
            prompt.stringValue = ">>>"
            status.stringValue = "Python stopped · \(message)"
            appendOutput("Python stopped: \(message)\n", isError: true)
            studioWorkerStopped(message)
            clearSessionViews()
            if smokeExpectingCrash {
                smokeExpectingCrash = false
                smokeRestarting = true
                restartSession()
            } else if smoke { finishSmoke(message) }
            else if performance != nil { finishPerformance(message) }
            else if let modelSmoke { modelSmoke.workerStopped(message) }
        }
        updateControls()
    }

    @objc private func restartWorker() {
        if busy {
            let alert = NSAlert()
            alert.messageText = "Restart Python?"
            alert.informativeText = "This stops the running script and clears the current workspace."
            alert.addButton(withTitle: "Cancel")
            alert.addButton(withTitle: "Restart")
            guard alert.runModal() == .alertSecondButtonReturn else { return }
        }
        restartSession()
    }

    private func restartSession() {
        workerGeneration += 1
        worker.shutdown()
        clearSessionViews()
        continuation = ""
        prompt.stringValue = ">>>"
        busy = false
        clearDebugging()
        workerReady = false
        workerStarting = true
        worker = makeWorker()
        worker.start()
    }

    private func makeWorker() -> WorkerClient {
        let generation = workerGeneration
        return WorkerClient(cwd: activeDirectory, onOutput: { [weak self] output, isError in
            guard let self, self.workerGeneration == generation else { return }
            self.appendOutput(output, isError: isError)
        }, onState: { [weak self] state in
            guard let self, self.workerGeneration == generation else { return }
            self.workerChanged(state)
        }, onDebugPause: { [weak self] location in
            guard let self, self.workerGeneration == generation else { return }
            self.debugPaused(at: location)
        }, onModelOpen: { [weak self] request in
            guard let self, self.workerGeneration == generation else { return }
            self.modelOpenRequested(request)
        }, onAppEvent: { [weak self] event, message in
            guard let self, self.workerGeneration == generation else { return }
            self.appEvent(event, message)
        }, onStudioEvent: { [weak self] event, message in
            guard let self, self.workerGeneration == generation else { return }
            self.studioEvent(event, message)
        })
    }

    func updateControls() {
        input.isEnabled = workerReady
        closeEditor.isEnabled = debugState == .idle && selectedTab != nil
        send.isEnabled = consoleReady
        debugControls.isHidden = debugState == .idle && !appRunning
        for button in [stepIn, stepOver, continueDebug, stopDebug] {
            button.isEnabled = canResume
        }
        stopDebug.isEnabled = canResume || canStopApp
        if appRunning && debugState != .paused {
            debugLocationLabel.stringValue = "App running\(appTitle.isEmpty ? "" : " · " + appTitle) · console and variables stay usable"
        }
        for tab in tabs {
            tab.textView.isEditable = debugState == .idle && !appRunning
            tab.allowsBreakpointChanges = debugState != .running || appRunning
        }
        if debugState == .idle && !appRunning { guiBuilders.forEach { $0.editorBecameEditable() } }
        updateStatusDot()
        reloadTabStrip()
        window?.toolbar?.validateVisibleItems()
        studioSessionChanged()
    }

    @objc private func runScript() {
        // GUI builder scripts always run under the debugger, so breakpoints set later still pause callbacks.
        if tabs.contains(where: { !$0.breakpoints.isEmpty }) || Self.isGuiScript(selectedTab?.textView.string ?? "") {
            startDebugging(stopOnEntry: false)
        } else { executeSelectedScript() }
    }

    static func isGuiScript(_ source: String) -> Bool {
        source.hasPrefix("# >>> pykalkyl-gui-layout") || source.contains("\n# >>> pykalkyl-gui-layout")
    }

    @objc private func debugScript() { startDebugging(stopOnEntry: true) }
    @objc private func debugStepIn() { resumeDebugging("step_in") }
    @objc private func debugStepOver() { resumeDebugging("step_over") }
    @objc private func debugContinue() { resumeDebugging("continue") }
    @objc private func debugStop() {
        if canStopApp && !canResume {
            request("app_stop", [:]) { [weak self] result in
                if case let .failure(error) = result { self?.appendOutput(error.localizedDescription + "\n", isError: true) }
            }
        } else {
            resumeDebugging("stop")
        }
    }

    private var canStopApp: Bool { workerReady && appRunning && debugState != .paused }

    /// F5: continue while paused, otherwise run the script (with the debugger if breakpoints are set).
    @objc private func runOrContinue() {
        if debugState == .paused { debugContinue() }
        else if debugState == .idle { runScript() }
    }

    private var canResume: Bool { workerReady && debugState == .paused && !debugConsoleBusy }
    /// The console takes commands when Python is idle, paused in the debugger or showing an app window.
    var consoleReady: Bool {
        workerReady && (!busy || ((debugState == .paused || appRunning) && !debugConsoleBusy))
    }

    private func refreshSnapshot() {
        request("snapshot", [:]) { [weak self] result in
            if case let .success(snapshot) = result { self?.apply(snapshot) }
        }
    }

    private func describeVariable(_ name: String, in editor: EditorTab, reply: @escaping (String?) -> Void) {
        // While paused the values belong to the file being executed.
        let available = workerReady && !debugConsoleBusy
            && (debugState == .paused ? editor === debugEditor : (!busy || appRunning))
        guard available else { return reply(nil) }
        request("peek", ["name": name]) { result in
            guard case let .success(info) = result, info["found"] as? Bool == true,
                  let type = info["type"] as? String, let text = info["text"] as? String else { return reply(nil) }
            let shape = (info["shape"] as? [Int] ?? []).map(String.init).joined(separator: " × ")
            reply("\(name)  ·  \(type)\(shape.isEmpty ? "" : "  ·  " + shape)\n\(text)")
        }
    }

    /// Runs the `# %%` (or `%%`) section around the cursor. Leading blank
    /// lines keep the line numbers of tracebacks aligned with the editor.
    @objc private func runSection() {
        guard let editor = selectedTab, workerReady, !busy else { return }
        guard continuation.isEmpty else {
            appendOutput("Finish the pending console command with a blank line before running a section.\n", isError: true)
            return
        }
        let lines = editor.textView.string.components(separatedBy: "\n")
        let cursor = min(max(editor.selectedLine - 1, 0), max(lines.count - 1, 0))
        func marker(_ line: String) -> Bool {
            let text = line.trimmingCharacters(in: .whitespaces)
            return text.hasPrefix("# %%") || text.hasPrefix("#%%") || text.hasPrefix("%%")
        }
        var start = cursor
        while start > 0 && !marker(lines[start]) { start -= 1 }
        var end = cursor + 1
        while end < lines.count && !marker(lines[end]) { end += 1 }
        let section = lines[start..<end].joined(separator: "\n")
        let source = String(repeating: "\n", count: start) + section
        appendOutput("Run section \(start + 1)–\(end) of \(editor.url?.lastPathComponent ?? editor.name)\n")
        runRequest("execute", ["source": source, "filename": editor.filename])
    }

    static let dataExtensions: Set<String> = ["csv", "txt", "dat", "tsv", "tab", "asc", "xlsx", "xlsm", "xltx", "xltm"]

    @objc private func chooseImportFile() {
        guard let window, workerReady, !busy else { return }
        let picker = NSOpenPanel()
        picker.directoryURL = activeDirectory
        picker.message = "Choose a delimited text file or an Excel workbook to import"
        picker.prompt = "Import"
        picker.allowedContentTypes = Self.dataExtensions.compactMap { UTType(filenameExtension: $0) }
        picker.beginSheetModal(for: window) { [weak self] response in
            if response == .OK, let url = picker.url { self?.openImportTool(url) }
        }
    }

    private func openImportTool(_ url: URL) {
        importWindow?.close()
        let controller = ImportWindowController(url: url, request: request, onImport: { [weak self] source in
            guard let self else { return }
            self.sendConsole(source.trimmingCharacters(in: .newlines))
        }, onFunction: { [weak self] name, source in
            guard let self else { return }
            let editor = EditorTab(url: nil, name: "\(name).py", source: source)
            self.addEditor(editor)
            self.appendOutput("Generated \(name).py. Save it in the active folder or on the search path to call \(name)(filename).\n")
            self.window?.makeKeyAndOrderFront(nil)
        }, onScript: { [weak self] source in
            guard let self else { return }
            if let editor = self.selectedTab, editor.textView.isEditable {
                let text = editor.textView.string
                let insertion = (text.isEmpty || text.hasSuffix("\n") ? "" : "\n") + source
                editor.textView.textStorage?.append(NSAttributedString(
                    string: insertion, attributes: editor.textView.typingAttributes))
                editor.textView.didChangeText()
            } else {
                self.addEditor(EditorTab(url: nil, name: "import_script.py", source: source))
            }
            self.window?.makeKeyAndOrderFront(nil)
        }, onClose: { [weak self] in self?.importWindow = nil })
        importWindow = controller
        controller.showWindow(nil)
    }

    @objc private func toggleBreakpoint() {
        if let editor = selectedTab { editor.toggleBreakpoint(on: editor.selectedLine) }
    }

    private var debugBreakpoints: [String: [Int]] {
        var breakpoints: [String: [Int]] = [:]
        for editor in tabs where !editor.breakpoints.isEmpty {
            breakpoints[editor.debugFilename] = editor.breakpoints.sorted()
        }
        return breakpoints
    }

    private func startDebugging(stopOnEntry: Bool) {
        guard workerReady && !busy, let editor = selectedTab else { return }
        guard continuation.isEmpty else {
            appendOutput("Finish the pending console command with a blank line before debugging a script.\n", isError: true)
            return
        }
        debugEntry = editor
        debugState = .running
        appendOutput("Debug \(editor.url?.lastPathComponent ?? editor.name)\n")
        runRequest("debug_start", ["source": editor.textView.string, "filename": editor.filename,
                                   "breakpoints": debugBreakpoints, "stop_on_entry": stopOnEntry],
                   completion: smokeDebugging ? finishSmokeDebugger : nil)
    }

    private func debugPaused(at location: DebugLocation) {
        guard debugState != .idle else { return }
        debugState = .paused
        debugLocation = location
        debugEditor?.revealExecutionLine(nil)
        let editor = tabs.first { $0.debugFilename == location.filename }
        let name = editor?.url?.lastPathComponent ?? editor?.name ?? URL(fileURLWithPath: location.filename).lastPathComponent
        let function = location.function == "<module>" ? "" : " · \(location.function)"
        let label = "Paused · \(name):\(location.line)\(function)"
        status.stringValue = label
        debugLocationLabel.stringValue = "Paused at \(name), line \(location.line)\(function)"
        if let editor, editor.isDirty && editor !== debugEntry && editor.url != nil {
            status.stringValue = label + " · Saved source is running"
        } else if let editor {
            editors.selectTabViewItem(editor.item)
            debugEditor = editor
            editor.revealExecutionLine(location.line)
        } else if location.filename.hasPrefix("/"),
                  openScript(URL(fileURLWithPath: location.filename), reportError: false) {
            debugEditor = selectedTab
            debugEditor?.revealExecutionLine(location.line)
        }
        updateControls()
        // Show the variables of the paused frame (the locals inside a function).
        request("snapshot", [:]) { [weak self] result in
            guard let self else { return }
            if case let .success(snapshot) = result { self.apply(snapshot) }
            if self.smokeDebugging { self.verifySmokeDebugPause(location) }
        }
    }

    private func resumeDebugging(_ action: String) {
        guard canResume else { return }
        debugState = .running
        continuation = ""
        prompt.stringValue = ">>>"
        tabs.forEach { $0.closeHover() }
        debugEditor?.revealExecutionLine(nil)
        status.stringValue = "Python running…"
        updateControls()
        request("debug_resume", ["action": action, "breakpoints": debugBreakpoints]) { [weak self] result in
            guard let self, case let .failure(error) = result, self.workerReady,
                  let location = self.debugLocation else { return }
            self.appendOutput(error.localizedDescription + "\n", isError: true)
            self.debugPaused(at: location)
        }
    }

    private func clearDebugging() {
        appRunning = false
        debugEditor?.revealExecutionLine(nil)
        debugEditor = nil
        debugEntry = nil
        debugLocation = nil
        debugState = .idle
        debugConsoleBusy = false
        tabs.forEach { $0.closeHover() }
    }

    private func executeSelectedScript(completion: ((Result<[String: Any], Error>) -> Void)? = nil) {
        guard let editor = selectedTab else { return }
        guard continuation.isEmpty else {
            appendOutput("Finish the pending console command with a blank line before running a script.\n", isError: true)
            return
        }
        if workerReady && !busy { appendOutput("Run \(editor.url?.lastPathComponent ?? editor.name)\n") }
        runRequest("execute", ["source": editor.textView.string, "filename": editor.filename], completion: completion)
    }

    @objc private func sendInput() { sendConsole(input.stringValue) }

    func sendConsole(_ source: String, completion: (() -> Void)? = nil) {
        guard consoleReady, !source.isEmpty || !continuation.isEmpty else { return }
        appendOutput("\(prompt.stringValue) \(source)\n")
        input.stringValue = ""
        historyCursor = nil
        savedInput = ""
        continuation += continuation.isEmpty ? source : "\n" + source
        // A pasted complete history entry is passed as one console request.
        let finished: (Result<[String: Any], Error>) -> Void = { [weak self] result in
            guard let self else { return }
            if case let .success(snapshot) = result, snapshot["incomplete"] as? Bool == true {
                self.prompt.stringValue = "..."
            } else {
                self.prompt.stringValue = ">>>"
                self.recordHistory(self.continuation)
                self.continuation = ""
            }
            completion?()
        }
        guard debugState == .paused || appRunning else {
            runRequest("console", ["source": source], completion: finished)
            return
        }
        // The script's own request is still open, so this one bypasses `busy`.
        debugConsoleBusy = true
        updateControls()
        request("console", ["source": source]) { [weak self] result in
            guard let self else { return }
            self.debugConsoleBusy = false
            switch result {
            case let .success(snapshot):
                self.apply(snapshot)
            case let .failure(error):
                if self.workerReady {
                    self.appendOutput(error.localizedDescription + "\n", isError: true)
                    self.refreshSnapshot()
                }
            }
            self.updateControls()
            finished(result)
        }
    }

    private func recordHistory(_ command: String) {
        guard !command.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        history.insert(command, at: 0)
        if history.count > 300 { history.removeLast(history.count - 300) }
        historyTable.reloadData()
        if !smoke && performance == nil { UserDefaults.standard.set(history, forKey: "commandHistory") }
    }

    func control(_ control: NSControl, textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
        guard control == input else { return false }
        if commandSelector == #selector(NSResponder.moveUp(_:)) {
            guard !history.isEmpty else { return false }
            if historyCursor == nil { savedInput = input.stringValue }
            let index = min((historyCursor ?? -1) + 1, history.count - 1)
            historyCursor = index
            textView.string = history[index]
            return true
        }
        if commandSelector == #selector(NSResponder.moveDown(_:)), let cursor = historyCursor {
            if cursor == 0 {
                historyCursor = nil
                textView.string = savedInput
            } else {
                historyCursor = cursor - 1
                textView.string = history[cursor - 1]
            }
            return true
        }
        return false
    }

    func runRequest(_ method: String, _ parameters: [String: Any],
                            completion: ((Result<[String: Any], Error>) -> Void)? = nil) {
        guard workerReady && !busy else { return }
        busy = true
        updateControls()
        status.stringValue = "Python running…"
        request(method, parameters) { [weak self] result in
            guard let self else { return }
            self.busy = false
            if method == "debug_start" { self.clearDebugging() }
            self.updateControls()
            if self.workerReady { self.status.stringValue = "Python ready" }
            switch result {
            case let .success(snapshot):
                if method == "console" && !self.consoleSucceeded && snapshot["incomplete"] as? Bool != true {
                    self.consoleSucceeded = true
                    os_signpost(.event, log: performanceLog, name: "First Console Success")
                }
                self.apply(snapshot, receivedAt: DispatchTime.now())
                if snapshot["stopped"] as? Bool == true { self.appendOutput("Debugger stopped.\n") }
                if let skipped = snapshot["skipped"] as? [String], !skipped.isEmpty {
                    self.appendOutput("Variables saved. Skipped: \(skipped.joined(separator: ", "))\n", isError: true)
                }
            case let .failure(error):
                if self.workerReady {
                    self.appendOutput(error.localizedDescription + "\n", isError: true)
                    self.request("snapshot", [:]) { [weak self] outcome in
                        if case let .success(snapshot) = outcome { self?.apply(snapshot) }
                    }
                }
            }
            completion?(result)
        }
    }

    func appendOutput(_ text: String, isError: Bool = false) {
        guard !text.isEmpty else { return }
        if performance != nil && text.contains("PYKALKYL_BENCH_WORKER_BUSY") { collectEditorSamples() }
        pendingOutput.append((text, isError))
        guard !outputScheduled else { return }
        outputScheduled = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.025) { [weak self] in self?.flushOutput() }
    }

    private func flushOutput() {
        outputScheduled = false
        guard let manager = console.textLayoutManager,
              let content = manager.textContentManager as? NSTextContentStorage,
              let storage = content.textStorage else { return }
        let entries = pendingOutput
        pendingOutput.removeAll(keepingCapacity: true)
        let font = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
        let batch = NSMutableAttributedString()
        for (text, isError) in entries {
            batch.append(NSAttributedString(
                string: text, attributes: [.font: font, .foregroundColor: isError ? NSColor.systemRed : NSColor.textColor]
            ))
        }
        if batch.length > 180_000 {
            let start = (batch.string as NSString).rangeOfComposedCharacterSequence(at: batch.length - 180_000).location
            batch.deleteCharacters(in: NSRange(location: 0, length: start))
        }
        content.performEditingTransaction {
            storage.beginEditing()
            storage.append(batch)
            if storage.length > 220_000 {
                let start = (storage.string as NSString).rangeOfComposedCharacterSequence(at: storage.length - 180_000).location
                storage.deleteCharacters(in: NSRange(location: 0, length: start))
            }
            storage.endEditing()
        }
        console.scrollRangeToVisible(NSRange(location: storage.length, length: 0))
    }

    private func apply(_ snapshot: [String: Any], receivedAt: DispatchTime = .now()) {
        var studioChanged = false
        if let cwd = snapshot["cwd"] as? String, cwd != activeDirectory.path {
            activeDirectory = URL(fileURLWithPath: cwd, isDirectory: true)
            updateDirectoryLabel()
            reloadBrowser()
            studioChanged = true
        }
        if let paths = snapshot["paths"] as? [String] { self.paths = paths }
        if let values = snapshot["variables"] as? [[String: Any]] {
            let newValues = values.compactMap(WorkspaceVariable.init)
            if variables != newValues {
                variables = newValues
                workspace.reloadData()
                studioChanged = true
            }
            variableCount.stringValue = variables.isEmpty ? "" : String(variables.count)
            for (name, controller) in detailWindows {
                if let value = newValues.first(where: { $0.name == name }) {
                    controller.refresh(value)
                } else {
                    controller.close()
                }
            }
        }
        if let values = snapshot["figures"] as? [[String: Any]] {
            let surviving = Set(values.compactMap { $0["id"] as? Int })
            for (id, controller) in figures where !surviving.contains(id) {
                figures.removeValue(forKey: id)
                controller.closeWithoutRequest()
            }
            for entry in values {
                guard let id = entry["id"] as? Int, let revision = entry["revision"] as? Int,
                      !pendingFigureCloses.contains(id) else { continue }
                if let performance, id == 91, figures[id] == nil {
                    performance.plotReadyAt = receivedAt
                }
                let controller = figures[id] ?? addFigure(id)
                controller.setRevision(revision)
            }
        }
        if studioChanged { studioVariablesChanged() }
    }

    var request: IDERequest {
        { [weak self] method, parameters, completion in
            guard let self else { return }
            let generation = self.workerGeneration
            self.worker.request(method, parameters) { [weak self] result in
                guard let self, self.workerGeneration == generation else { return }
                completion(result)
            }
        }
    }

    private func addFigure(_ id: Int) -> PlotWindowController {
        let controller = PlotWindowController(id: id, request: request, onClose: { [weak self] in
            guard let self else { return }
            self.figures.removeValue(forKey: id)
            self.pendingFigureCloses.insert(id)
            self.request("close_figure", ["figure": id]) { [weak self] result in
                guard let self else { return }
                self.pendingFigureCloses.remove(id)
                switch result {
                case let .success(snapshot):
                    self.apply(snapshot)
                case let .failure(error):
                    if self.workerReady { self.appendOutput(error.localizedDescription + "\n", isError: true) }
                }
            }
        }, onFirstDraw: { [weak self] title in
            guard let self else { return }
            if self.smoke {
                self.smokePlots[id] = title
                self.checkSmokeProgress()
            }
            if let performance = self.performance, id == 91, let ready = performance.plotReadyAt {
                performance.plotDrawn = DesktopBenchmark.milliseconds(since: ready)
                self.checkPerformanceProgress()
            }
        }, onCommand: { [weak self] command in
            self?.sendConsole(command)
        })
        figures[id] = controller
        controller.showWindow(nil)
        return controller
    }

    private func clearSessionViews() {
        variables = []
        paths = []
        workspace.reloadData()
        studioVariablesChanged()
        let openDetails = Array(detailWindows.values)
        detailWindows.removeAll()
        openDetails.forEach { $0.close() }
        let openFigures = Array(figures.values)
        figures.removeAll()
        pendingFigureCloses.removeAll()
        openFigures.forEach { $0.closeWithoutRequest() }
    }

    @objc private func openWorkspaceSelection() {
        let row = workspace.clickedRow
        if variables.indices.contains(row) { openWorkspace(variables[row]) }
    }

    private func openWorkspace(_ variable: WorkspaceVariable) {
        if let existing = detailWindows[variable.name] {
            existing.showWindow(nil)
            return
        }
        let openedAt = DispatchTime.now()
        let controller = WorkspaceWindowController(
            variable: variable, request: request, onSnapshot: { [weak self] in self?.apply($0) },
            onClose: { [weak self] in self?.detailWindows.removeValue(forKey: variable.name) },
            onFirstViewport: { [weak self] in
                guard let self else { return }
                if self.smoke {
                    self.smokeWorkspaceVisible = true
                    self.checkSmokeProgress()
                }
                if let performance = self.performance, variable.name == "bench_matrix" {
                    performance.matrixVisible = DesktopBenchmark.milliseconds(since: openedAt)
                    self.checkPerformanceProgress()
                }
            }
        )
        detailWindows[variable.name] = controller
        controller.showWindow(nil)
    }

    @objc private func replayHistory() {
        replayHistoryEntry(at: historyTable.clickedRow)
    }

    private func replayHistoryEntry(at row: Int, completion: (() -> Void)? = nil) {
        guard history.indices.contains(row) else { return }
        guard continuation.isEmpty else {
            appendOutput("Finish the pending console command before replaying history.\n", isError: true)
            return
        }
        sendConsole(history[row], completion: completion)
    }

    func numberOfRows(in tableView: NSTableView) -> Int {
        tableView == workspace ? variables.count : history.count
    }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        if tableView == workspace {
            guard variables.indices.contains(row) else { return nil }
            return variableCell(variables[row])
        }
        guard history.indices.contains(row) else { return nil }
        let command = history[row]
        let chevron = NSTextField(labelWithString: "›")
        chevron.font = .monospacedSystemFont(ofSize: 11, weight: .bold)
        chevron.textColor = Theme.accent
        chevron.setContentHuggingPriority(.required, for: .horizontal)
        let text = NSTextField(labelWithString: command.replacingOccurrences(of: "\n", with: " ↵ "))
        text.lineBreakMode = .byTruncatingTail
        text.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        text.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let cell = NSStackView(views: [chevron, text])
        cell.orientation = .horizontal
        cell.spacing = 5
        cell.alignment = .centerY
        cell.toolTip = command
        return cell
    }

    /// Variable row: name and type badge, then size and a value preview.
    private func variableCell(_ variable: WorkspaceVariable) -> NSView {
        let name = NSTextField(labelWithString: variable.name)
        name.font = .monospacedSystemFont(ofSize: 12, weight: .semibold)
        name.lineBreakMode = .byTruncatingTail
        name.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let badge = BadgeView(variable.type.isEmpty ? "?" : variable.type, tint: Self.typeTint(variable.type))
        badge.setContentCompressionResistancePriority(.defaultHigh, for: .horizontal)
        let spacer = NSView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        let top = NSStackView(views: [name, spacer, badge])
        top.orientation = .horizontal
        top.spacing = 6
        top.alignment = .centerY
        let preview = variable.preview.replacingOccurrences(of: "\n", with: " ")
        let detail = NSTextField(labelWithString: variable.sizeLabel + (preview.isEmpty ? "" : "  ·  " + preview))
        detail.font = .monospacedSystemFont(ofSize: 10.5, weight: .regular)
        detail.textColor = Theme.muted
        detail.lineBreakMode = .byTruncatingTail
        detail.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let cell = NSStackView(views: [top, detail])
        cell.orientation = .vertical
        cell.alignment = .leading
        cell.spacing = 2
        cell.edgeInsets = NSEdgeInsets(top: 0, left: 4, bottom: 0, right: 4)
        top.widthAnchor.constraint(equalTo: cell.widthAnchor, constant: -8).isActive = true
        cell.toolTip = "\(variable.name) · \(variable.type) · \(variable.sizeLabel)\n\(variable.preview)"
        cell.setAccessibilityElement(true)
        cell.setAccessibilityLabel("\(variable.name), \(variable.type), \(variable.sizeLabel)")
        return cell
    }

    private static func typeTint(_ type: String) -> NSColor {
        let key = type.lowercased()
        if ["str", "char", "string"].contains(where: key.contains) { return Theme.string }
        if ["dict", "struct", "table", "list", "tuple", "cell"].contains(where: key.contains) { return Theme.keyword }
        if ["func", "lambda", "model", "sym"].contains(where: key.contains) { return Theme.amber }
        if ["bool", "logical"].contains(where: key.contains) { return Theme.category("logic") }
        return Theme.accent
    }

    private func updateDirectoryLabel() {
        directoryLabel.stringValue = activeDirectory.lastPathComponent.isEmpty ? activeDirectory.path
            : activeDirectory.lastPathComponent
        directoryLabel.toolTip = activeDirectory.path
        FolderAccess.shared.remember(lastFolder: activeDirectory)
        let home = FolderAccess.shared.realHome.path
        folderLabel.stringValue = activeDirectory.path.hasPrefix(home)
            ? "~" + activeDirectory.path.dropFirst(home.count) : activeDirectory.path
        folderLabel.toolTip = activeDirectory.path
    }

    func reloadBrowser() {
        root = FileEntry(url: activeDirectory, directory: true)
        browser.reloadData()
    }

    @objc private func chooseDirectory() {
        guard let window else { return }
        let picker = NSOpenPanel()
        picker.canChooseDirectories = true
        picker.canChooseFiles = false
        picker.directoryURL = activeDirectory
        picker.beginSheetModal(for: window) { [weak self] response in
            if response == .OK, let url = picker.url {
                FolderAccess.shared.grant(url)
                self?.changeDirectory(url)
            }
        }
    }

    @objc private func goToParent() {
        let parent = activeDirectory.deletingLastPathComponent()
        // In the sandbox the parent is only reachable when it lies inside a folder the user granted.
        guard FolderAccess.shared.covers(parent) else { NSSound.beep(); return }
        changeDirectory(parent)
    }

    private func changeDirectory(_ url: URL) {
        if workerReady {
            runRequest("cd", ["path": url.path])
        } else if workerStarting {
            let requested = url.standardizedFileURL
            guard requested != activeDirectory else { return }
            activeDirectory = requested
            updateDirectoryLabel()
            reloadBrowser()
            restartSession()
        } else if !busy {
            activeDirectory = url
            updateDirectoryLabel()
            reloadBrowser()
        }
    }

    @objc private func openBrowserSelection() {
        let row = browser.clickedRow
        guard row >= 0, let entry = browser.item(atRow: row) as? FileEntry else { return }
        if entry.directory {
            changeDirectory(entry.url)
        } else if entry.url.pathExtension.lowercased() == "py" {
            openScript(entry.url)
        } else if entry.url.pathExtension.lowercased() == "m" {
            importMScript(entry.url)
        } else if Self.workspaceExtensions.contains(entry.url.pathExtension.lowercased()) {
            runRequest("load", ["path": entry.url.path])
        } else if Self.isModelFile(entry.url) {
            openModel(entry.url)
        } else if Self.dataExtensions.contains(entry.url.pathExtension.lowercased()), workerReady, !busy {
            openImportTool(entry.url)
        }
    }

    private func children(of item: Any?) -> [FileEntry] {
        let entry = (item as? FileEntry) ?? root
        guard entry.directory else { return [] }
        if let children = entry.children { return children }
        let keys: [URLResourceKey] = [.isDirectoryKey, .isSymbolicLinkKey, .isRegularFileKey]
        let items = (try? FileManager.default.contentsOfDirectory(
            at: entry.url, includingPropertiesForKeys: keys, options: [.skipsHiddenFiles, .skipsPackageDescendants]
        )) ?? []
        let result: [FileEntry] = items.compactMap { url in
            guard let values = try? url.resourceValues(forKeys: Set(keys)) else { return nil }
            let isDirectory = values.isDirectory == true && values.isSymbolicLink != true
            let extensionName = url.pathExtension.lowercased()
            guard isDirectory || (((["py", "m"] + Self.workspaceExtensions).contains(extensionName)
                                   || Self.dataExtensions.contains(extensionName) || Self.isModelFile(url)) &&
                                   (values.isRegularFile == true || values.isSymbolicLink == true)) else { return nil }
            return FileEntry(url: url, directory: isDirectory)
        }.sorted {
            if $0.directory != $1.directory { return $0.directory }
            return $0.url.lastPathComponent.localizedStandardCompare($1.url.lastPathComponent) == .orderedAscending
        }
        entry.children = result
        return result
    }

    func outlineView(_ outlineView: NSOutlineView, numberOfChildrenOfItem item: Any?) -> Int { children(of: item).count }
    func outlineView(_ outlineView: NSOutlineView, child index: Int, ofItem item: Any?) -> Any { children(of: item)[index] }
    func outlineView(_ outlineView: NSOutlineView, isItemExpandable item: Any) -> Bool { (item as? FileEntry)?.directory == true }

    func outlineView(_ outlineView: NSOutlineView, viewFor tableColumn: NSTableColumn?, item: Any) -> NSView? {
        guard let entry = item as? FileEntry else { return nil }
        let name = NSTextField(labelWithString: entry.url.lastPathComponent)
        name.lineBreakMode = .byTruncatingMiddle
        name.font = .systemFont(ofSize: 12)
        let icon = NSImageView()
        let isData = Self.dataExtensions.contains(entry.url.pathExtension.lowercased())
        icon.image = NSImage(systemSymbolName: entry.directory ? "folder" : (isData ? "tablecells" : "doc.text"),
                             accessibilityDescription: nil)
        let isModel = Self.isModelFile(entry.url)
        if isModel { icon.image = NSImage(systemSymbolName: "square.on.square.squareshape.controlhandles", accessibilityDescription: nil) }
        if entry.url.pathExtension.lowercased() == "py" {
            icon.image = NSImage(systemSymbolName: "chevron.left.forwardslash.chevron.right", accessibilityDescription: nil)
        }
        icon.symbolConfiguration = .init(pointSize: 11, weight: .medium)
        icon.contentTintColor = entry.directory ? Theme.accent : isModel ? Theme.category("continuous")
            : isData ? Theme.amber : Theme.muted
        icon.setContentHuggingPriority(.required, for: .horizontal)
        let row = NSStackView(views: [icon, name])
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 6
        row.toolTip = entry.url.path
        return row
    }

    @objc private func editSearchPaths() {
        guard let window, workerReady && !busy else { return }
        let dialog = NSAlert()
        dialog.messageText = "Search Paths"
        dialog.informativeText = "Enter one directory per line, from highest to lowest priority. Built-in functions and the active folder take priority. Subfolders can be added explicitly."
        dialog.addButton(withTitle: "Apply")
        dialog.addButton(withTitle: "Cancel")
        let text = NSTextView(frame: NSRect(x: 0, y: 0, width: 420, height: 170))
        text.string = paths.joined(separator: "\n")
        text.isRichText = false
        text.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        let scroll = textScroll(text)
        scroll.frame = NSRect(x: 0, y: 0, width: 420, height: 170)
        dialog.accessoryView = scroll
        dialog.window.initialFirstResponder = text
        dialog.beginSheetModal(for: window) { [weak self] response in
            guard response == .alertFirstButtonReturn else { return }
            let directories = text.string.components(separatedBy: .newlines)
                .map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
            self?.runRequest("paths", ["paths": directories])
        }
    }

    @objc private func saveWorkspace() {
        guard let window, workerReady && !busy else { return }
        let picker = NSSavePanel()
        picker.directoryURL = activeDirectory
        picker.nameFieldStringValue = "Workspace.pkworkspace"
        picker.allowedContentTypes = [UTType(filenameExtension: "pkworkspace") ?? .data]
        picker.beginSheetModal(for: window) { [weak self] response in
            guard response == .OK, let url = picker.url else { return }
            self?.runRequest("save", ["path": url.path]) { [weak self] result in
                if case .success = result { self?.reloadBrowser() }
            }
        }
    }

    @objc private func loadWorkspace() {
        guard let window, workerReady && !busy else { return }
        let picker = NSOpenPanel()
        picker.directoryURL = activeDirectory
        picker.allowedContentTypes = Self.workspaceExtensions.map { UTType(filenameExtension: $0) ?? .data }
        picker.beginSheetModal(for: window) { [weak self] response in
            guard response == .OK, let url = picker.url else { return }
            self?.runRequest("load", ["path": url.path])
        }
    }

    @objc private func clearWorkspace() {
        if continuation.isEmpty { sendConsole("clear()") }
    }

    @objc private func clearConsole() {
        pendingOutput.removeAll()
        console.string = ""
    }

    @objc private func showAbout() {
        NSApp.orderFrontStandardAboutPanel(options: [.credits: LegalNotices.credits()])
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc private func showLicenses() {
        if let licensesWindow {
            licensesWindow.showWindow(nil)
            return
        }
        let controller = LicensesWindowController { [weak self] in self?.licensesWindow = nil }
        licensesWindow = controller
        controller.showWindow(nil)
    }

    @objc private func showHelp() {
        if let helpWindow {
            helpWindow.showWindow(nil)
            return
        }
        let controller = HelpWindowController(request: request) { [weak self] in self?.helpWindow = nil }
        helpWindow = controller
        controller.showWindow(nil)
        controller.search()
    }

    /// `.pkmodel` files, and `.xml` files whose root element is `<model`.
    static func isModelFile(_ url: URL) -> Bool {
        switch url.pathExtension.lowercased() {
        case "pkmodel", "mplmodel": return true  // .mplmodel: files saved by earlier versions
        case "xml":
            guard let handle = try? FileHandle(forReadingFrom: url) else { return false }
            defer { try? handle.close() }
            let head = String(decoding: (try? handle.read(upToCount: 1024)) ?? Data(), as: UTF8.self)
            guard let start = head.range(of: "<model") else { return false }
            // Only the XML declaration and comments may precede the root element.
            let prefix = head[..<start.lowerBound].replacingOccurrences(
                of: "<\\?xml[^>]*\\?>|<!--[\\s\\S]*?-->", with: "", options: .regularExpression)
            return prefix.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        default: return false
        }
    }

    @objc private func newModel() { openModel(nil) }

    @objc private func chooseModel() {
        guard let window else { return }
        let picker = NSOpenPanel()
        picker.directoryURL = activeDirectory
        picker.allowsMultipleSelection = true
        picker.allowedContentTypes = ModelWindowController.fileExtensions.compactMap { UTType(filenameExtension: $0) }
        picker.beginSheetModal(for: window) { [weak self] response in
            if response == .OK { picker.urls.forEach { self?.openModel($0) } }
        }
    }

    @discardableResult
    func openModel(_ url: URL?) -> ModelWindowController? {
        if let url, let existing = modelWindows.first(where: { $0.fileURL == url.standardizedFileURL }) {
            existing.showWindow(nil)
            return existing
        }
        do {
            let controller = try ModelWindowController(url: url, request: request, onOpen: modelOpenHandler,
                                                       onClose: modelCloseHandler)
            modelWindows.append(controller)
            controller.showWindow(nil)
            return controller
        } catch {
            showError(error, message: "Could not open \(url?.lastPathComponent ?? "the model")")
            return nil
        }
    }

    private var modelOpenHandler: (URL?) -> Void { { [weak self] url in self?.openModel(url) } }
    private var modelCloseHandler: (ModelWindowController) -> Void {
        { [weak self] controller in self?.modelWindows.removeAll { $0 === controller } }
    }

    /// Number of `model_open` events handled (read by the model smoke test).
    private(set) var modelOpenEvents = 0

    /// `open_model` in the console: show the model, refreshing a window of the same file or name.
    private func modelOpenRequested(_ request: ModelOpenRequest) {
        modelOpenEvents += 1
        let url = request.path.map { URL(fileURLWithPath: $0).standardizedFileURL }
        let existing = modelWindows.first { window in
            if let url { return window.fileURL == url }
            return window.fileURL == nil && window.model.name == request.name
        }
        if let existing {
            existing.reload(xml: request.xml, name: request.name, url: url)
            existing.showWindow(nil)
            existing.window?.makeKeyAndOrderFront(nil)
            return
        }
        do {
            let controller = try ModelWindowController(xml: request.xml, name: request.name, url: url,
                                                       request: self.request, onOpen: modelOpenHandler,
                                                       onClose: modelCloseHandler)
            modelWindows.append(controller)
            controller.showWindow(nil)
            controller.window?.makeKeyAndOrderFront(nil)
        } catch {
            appendOutput("open_model: could not show \(request.name): \(error.localizedDescription)\n", isError: true)
        }
    }

    /// The model editor in the key window, if any (⌘S and the Save menu items go there).
    private var keyModelWindow: ModelWindowController? {
        let controller = NSApp.keyWindow?.windowController
        return controller as? ModelWindowController ?? (controller as? ChartWindowController)?.parent
    }

    func showError(_ error: Error, message: String) {
        guard let window else { return }
        let dialog = NSAlert()
        dialog.messageText = message
        dialog.informativeText = error.localizedDescription
        dialog.beginSheetModal(for: window)
    }

    func makeMenu() -> NSMenu {
        let menu = NSMenu()
        func submenu(_ name: String) -> NSMenu {
            let root = NSMenuItem()
            root.title = name
            let child = NSMenu(title: name)
            root.submenu = child
            menu.addItem(root)
            return child
        }
        func item(_ title: String, _ selector: Selector, key: String = "") -> NSMenuItem {
            let item = NSMenuItem(title: title, action: selector, keyEquivalent: key)
            item.target = self
            return item
        }
        let appMenu = submenu("PyKalkyl")
        appMenu.addItem(item("About PyKalkyl", #selector(showAbout)))
        if let updates = SoftwareUpdater.shared.menuItem() { appMenu.addItem(updates) }
        appMenu.addItem(item("Third-Party Licenses…", #selector(showLicenses)))
        appMenu.addItem(.separator())
        let quit = NSMenuItem(title: "Quit PyKalkyl", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        quit.target = NSApp
        appMenu.addItem(quit)
        let files = submenu("File")
        files.addItem(item("New Python Script", #selector(newFile), key: "n"))
        files.addItem(item("Open Python Script…", #selector(chooseScript), key: "o"))
        files.addItem(item("Import .m Script…", #selector(chooseMScript)))
        files.addItem(item("Import File…", #selector(chooseImportFile), key: "I"))
        files.addItem(.separator())
        files.addItem(item("New Model", #selector(newModel), key: "M"))
        files.addItem(item("Open Model…", #selector(chooseModel)))
        files.addItem(.separator())
        files.addItem(item("New GUI…", #selector(newGui)))
        files.addItem(item("Open in GUI Builder", #selector(openGuiBuilder)))
        files.addItem(.separator())
        let optimization = item("New Optimization…", #selector(newOptimization), key: "o")
        optimization.keyEquivalentModifierMask = [.command, .option]
        files.addItem(optimization)
        let network = item("New Network…", #selector(newNetwork), key: "n")
        network.keyEquivalentModifierMask = [.command, .option]
        files.addItem(network)
        files.addItem(item("Open in Studio", #selector(openInStudio)))
        files.addItem(.separator())
        files.addItem(item("Save Script", #selector(saveScript), key: "s"))
        files.addItem(item("Save Script As…", #selector(saveScriptAs), key: "S"))
        files.addItem(item("Close Tab", #selector(closeTab), key: "w"))
        files.addItem(.separator())
        files.addItem(item("Choose Active Folder…", #selector(chooseDirectory)))
        let edit = submenu("Edit")
        edit.addItem(NSMenuItem(title: "Undo", action: Selector(("undo:")), keyEquivalent: "z"))
        edit.addItem(NSMenuItem(title: "Redo", action: Selector(("redo:")), keyEquivalent: "Z"))
        edit.addItem(.separator())
        edit.addItem(NSMenuItem(title: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x"))
        edit.addItem(NSMenuItem(title: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c"))
        edit.addItem(NSMenuItem(title: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v"))
        edit.addItem(NSMenuItem(title: "Duplicate", action: #selector(ModelCanvasView.duplicate(_:)), keyEquivalent: "d"))
        edit.addItem(NSMenuItem(title: "Delete", action: #selector(ModelCanvasView.delete(_:)), keyEquivalent: ""))
        edit.addItem(NSMenuItem(title: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a"))
        let view = submenu("View")
        func viewItem(_ title: String, _ selector: Selector, key: String) -> NSMenuItem {
            let entry = item(title, selector, key: key)
            entry.keyEquivalentModifierMask = [.command, .control]
            return entry
        }
        view.addItem(viewItem("Files", #selector(showFiles), key: "1"))
        view.addItem(viewItem("History", #selector(showHistory), key: "2"))
        view.addItem(.separator())
        view.addItem(viewItem("Toggle Navigator", #selector(toggleNavigator), key: "s"))
        view.addItem(viewItem("Toggle Variables Inspector", #selector(toggleInspector), key: "i"))
        let session = submenu("Session")
        session.addItem(item("Run Script", #selector(runScript), key: "r"))
        session.addItem(item("Run Cell", #selector(runSection), key: "\r"))
        session.addItem(item("Restart Python", #selector(restartWorker)))
        session.addItem(item("Clear Console Output", #selector(clearConsole)))
        session.addItem(.separator())
        session.addItem(item("Search Paths…", #selector(editSearchPaths)))
        session.addItem(item("Save Variables…", #selector(saveWorkspace)))
        session.addItem(item("Load Variables…", #selector(loadWorkspace)))
        session.addItem(item("Clear Variables", #selector(clearWorkspace)))
        let debugger = submenu("Debug")
        debugger.addItem(item("Debug Script", #selector(debugScript), key: "R"))
        debugger.addItem(item("Toggle Breakpoint", #selector(toggleBreakpoint), key: "b"))
        debugger.addItem(.separator())
        func functionKey(_ title: String, _ selector: Selector, _ key: Int,
                         modifiers: NSEvent.ModifierFlags = []) {
            let entry = item(title, selector, key: String(UnicodeScalar(key)!))
            entry.keyEquivalentModifierMask = modifiers
            debugger.addItem(entry)
        }
        functionKey("Run / Continue", #selector(runOrContinue), NSF5FunctionKey)
        functionKey("Step Over", #selector(debugStepOver), NSF6FunctionKey)
        functionKey("Step In", #selector(debugStepIn), NSF7FunctionKey)
        functionKey("Stop Debugging", #selector(debugStop), NSF5FunctionKey, modifiers: .shift)
        // Block diagram commands go to the canvas through the responder chain. In model windows the window
        // itself handles ⌘R and ⇧⌘I first, so Run Script and Import Data keep these keys elsewhere.
        let diagram = submenu("Diagram")
        let rotate = NSMenuItem(title: "Rotate Block", action: #selector(ModelCanvasView.rotateBlocks(_:)), keyEquivalent: "r")
        diagram.addItem(rotate)
        let flip = NSMenuItem(title: "Flip Block", action: #selector(ModelCanvasView.flipBlocks(_:)), keyEquivalent: "I")
        diagram.addItem(flip)
        diagram.addItem(NSMenuItem(title: "Name Line…", action: #selector(ModelCanvasView.nameLine(_:)), keyEquivalent: ""))
        let figureMenu = submenu("Plot")
        func plotItem(_ title: String, _ selector: Selector, key: String = "",
                      modifiers: NSEvent.ModifierFlags = [.command]) -> NSMenuItem {
            // Sent to the key figure window through the responder chain.
            let item = NSMenuItem(title: title, action: selector, keyEquivalent: key)
            item.keyEquivalentModifierMask = modifiers
            return item
        }
        figureMenu.addItem(plotItem("Zoom In", #selector(PlotCommands.plotZoomIn(_:))))
        figureMenu.addItem(plotItem("Zoom Out", #selector(PlotCommands.plotZoomOut(_:))))
        figureMenu.addItem(plotItem("Pan", #selector(PlotCommands.plotPan(_:))))
        figureMenu.addItem(plotItem("Value Labels", #selector(PlotCommands.plotDataTips(_:))))
        figureMenu.addItem(plotItem("Crosshair", #selector(PlotCommands.plotCursor(_:))))
        figureMenu.addItem(plotItem("Rotate 3D", #selector(PlotCommands.plotRotate(_:))))
        figureMenu.addItem(plotItem("Restore View", #selector(PlotCommands.plotRestoreView(_:)), key: "0"))
        figureMenu.addItem(plotItem("Clear Value Labels", #selector(PlotCommands.plotClearDataTips(_:))))
        figureMenu.addItem(.separator())
        figureMenu.addItem(plotItem("Legend", #selector(PlotCommands.plotToggleLegend(_:))))
        figureMenu.addItem(plotItem("Grid", #selector(PlotCommands.plotToggleGrid(_:))))
        figureMenu.addItem(plotItem("Colorbar", #selector(PlotCommands.plotToggleColorbar(_:))))
        figureMenu.addItem(.separator())
        figureMenu.addItem(plotItem("Layers", #selector(PlotCommands.plotShowLayers(_:)), key: "1",
                                    modifiers: [.command, .option]))
        figureMenu.addItem(plotItem("Attributes", #selector(PlotCommands.plotShowAttributes(_:)), key: "2",
                                    modifiers: [.command, .option]))
        figureMenu.addItem(plotItem("Export Plot…", #selector(PlotCommands.plotExport(_:)), key: "E"))
        let help = submenu("Help")
        help.addItem(item("Function Reference", #selector(showHelp), key: "?"))
        help.addItem(.separator())
        help.addItem(item("Third-Party Licenses…", #selector(showLicenses)))
        return menu
    }

    private func startModelSmoke(_ url: URL) {
        let host = ModelSmokeTest.Host(
            openModel: { [weak self] url in self?.openModel(url) },
            request: request,
            console: { [weak self] source, completion in
                guard let self else { return completion("The IDE window is gone") }
                guard self.workerReady && !self.busy else { return completion("The console is busy") }
                self.runRequest("console", ["source": source]) { result in
                    switch result {
                    case .success: completion(nil)
                    case let .failure(error): completion(error.localizedDescription)
                    }
                }
            },
            modelOpenEvents: { [weak self] in self?.modelOpenEvents ?? 0 },
            modelWindows: { [weak self] in self?.modelWindows ?? [] },
            saveMenuItem: {
                NSApp.mainMenu?.items.first { $0.submenu?.title == "File" }?.submenu?.items
                    .first { $0.action == #selector(IDEWindowController.saveScript) }
            },
            stop: { [weak self] in self?.stop() })
        let test = ModelSmokeTest(source: url, host: host)
        modelSmoke = test
        test.start()
    }

    private var smokeExpectingCrash = false
    private var smokeRestarting = false
    private var smokeDirectory: URL?

    private func startSmoke() {
        smokeStarted = true
        do {
            try prepareSmokeEditors()
        } catch {
            finishSmoke(error.localizedDescription)
            return
        }
        if let script = smokeScript {
            guard openScript(script) else {
                finishSmoke("Could not open requested script")
                return
            }
        }
        sendConsole("smoke_scalar = 41") { [weak self] in
            self?.sendConsole("smoke_scalar += 1") { [weak self] in
                self?.replayHistoryEntry(at: 0) { [weak self] in self?.verifySmokeConsole() }
            }
        }
    }

    private func prepareSmokeEditors() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("pykalkyl-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        smokeDirectory = directory
        let first = directory.appendingPathComponent("first.py")
        let second = directory.appendingPathComponent("second.py")
        let source = "smoke_editor = 7\n"
        let editor = EditorTab(url: nil, name: "first.py", source: source)
        addEditor(editor)
        try saveEditor(editor, to: first)
        try "smoke_editor = 9\n".write(to: second, atomically: true, encoding: .utf8)
        guard openScript(second), selectedTab?.url == second.standardizedFileURL else {
            throw WorkerError("Could not switch to the second editor tab")
        }
        let conflictingSave: Void? = try? saveEditor(editor, to: second)
        let contents = try String(contentsOf: second, encoding: .utf8)
        guard conflictingSave == nil, contents == "smoke_editor = 9\n" else {
            throw WorkerError("An editor overwrote a file owned by another tab")
        }
        closeTab()
        guard openScript(first), selectedTab === editor else {
            throw WorkerError("Could not switch back to the saved editor tab")
        }
        closeTab()
        guard openScript(first), selectedTab !== editor, selectedTab?.textView.string == source else {
            throw WorkerError("Could not reopen the saved editor contents")
        }
    }

    private func verifySmokeConsole() {
        guard variables.contains(where: { $0.name == "smoke_scalar" && $0.preview == "43" }), consoleSucceeded,
              history.prefix(2).elementsEqual(["smoke_scalar += 1", "smoke_scalar += 1"]) else {
            finishSmoke("Replaying console history did not execute the previous command")
            return
        }
        executeSelectedScript { [weak self] result in
            guard let self else { return }
            guard case .success = result, let directory = self.smokeDirectory else {
                self.finishSmoke("Could not run the script from the editor")
                return
            }
            self.verifySmokeMScriptImport(directory)
        }
    }

    private func verifySmokeMScriptImport(_ directory: URL) {
        let valid = directory.appendingPathComponent("matrix.m")
        let invalid = directory.appendingPathComponent("unsupported.m")
        let missing = directory.appendingPathComponent("missing.m")
        let original = "% Matrix product\nsmoke_mscript = [1, 2; 3, 4] * [2; 1];\n"
        do {
            try original.write(to: valid, atomically: true, encoding: .utf8)
            try "% original line\nfunction foo()\nend\n".write(to: invalid, atomically: true, encoding: .utf8)
            try "x = 1;\ny = not_in_pykalkyl(x);\n".write(to: missing, atomically: true, encoding: .utf8)
        } catch {
            finishSmoke(error.localizedDescription)
            return
        }
        let tabCount = tabs.count
        importMScript(invalid) { [weak self] result in
            guard let self else { return }
            guard case let .failure(error) = result, error.localizedDescription.contains("unsupported.m:2:1:"),
                  self.tabs.count == tabCount else {
                self.finishSmoke(".m import did not report the original line")
                return
            }
            self.importMScript(missing) { [weak self] result in
                guard let self else { return }
                guard case let .failure(error) = result,
                      let functions = (error as? WorkerError)?.diagnostic?["functions"] as? [[String: Any]],
                      functions.compactMap({ $0["name"] as? String }) == ["not_in_pykalkyl"],
                      self.tabs.count == tabCount else {
                    self.finishSmoke(".m import did not list the missing function")
                    return
                }
                self.verifySmokeValidMScript(valid, original: original)
            }
        }
    }

    private func verifySmokeValidMScript(_ valid: URL, original: String) {
        importMScript(valid) { [weak self] result in
            guard let self else { return }
            guard case let .success(editor) = result, editor === self.selectedTab, editor.isDirty,
                  editor.url == nil, editor.name == "matrix.py", editor.textView.isEditable,
                  !self.variables.contains(where: { $0.name == "smoke_mscript" }) else {
                self.finishSmoke(".m import did not open an unexecuted Python tab")
                return
            }
            self.verifySmokeTranslatedScript(editor, originalURL: valid, originalSource: original)
        }
    }

    private func verifySmokeTranslatedScript(_ editor: EditorTab, originalURL: URL, originalSource: String) {
        editor.textView.string += "smoke_mscript_edit = 17\n"
        let directory = originalURL.deletingLastPathComponent()
        executeSelectedScript { [weak self] result in
            guard let self else { return }
            guard case .success = result,
                  self.variables.contains(where: { $0.name == "smoke_mscript" && $0.shape == [2, 1] }),
                  self.variables.contains(where: { $0.name == "smoke_mscript_edit" && $0.preview == "17" }) else {
                self.finishSmoke("Could not run the edited .m translation")
                return
            }
            let slice: [String: Any] = ["name": "smoke_mscript", "row": 0, "column": 0, "rows": 2, "columns": 1]
            self.request("inspect", slice) { [weak self] result in
                guard let self else { return }
                do {
                    guard case let .success(data) = result, let cells = data["values"] as? [[String]],
                          cells.compactMap({ $0.first.flatMap(Double.init) }) == [4, 10] else {
                        throw WorkerError("Imported .m matrix product has incorrect values")
                    }
                    try self.saveEditor(editor, to: directory.appendingPathComponent(editor.name))
                    guard try String(contentsOf: originalURL, encoding: .utf8) == originalSource else {
                        throw WorkerError("Saving imported Python changed the .m source")
                    }
                } catch {
                    self.finishSmoke(error.localizedDescription)
                    return
                }
                self.verifySmokePathsAndHelp(directory)
            }
        }
    }

    private func verifySmokePathsAndHelp(_ directory: URL) {
        let orderedPaths = [directory.path, activeDirectory.path]
        runRequest("paths", ["paths": orderedPaths]) { [weak self] result in
            guard let self else { return }
            let normalize: (String) -> String = { URL(fileURLWithPath: $0).resolvingSymlinksInPath().path }
            guard case .success = result, self.paths.map(normalize) == orderedPaths.map(normalize) else {
                self.finishSmoke("Could not apply the ordered search paths")
                return
            }
            self.request("help", ["query": "linsolve"]) { [weak self] result in
                guard let self else { return }
                guard case let .success(data) = result, let entries = data["entries"] as? [[String: String]],
                      entries.contains(where: { $0["name"] == "linsolve" }) else {
                    self.finishSmoke("Function reference lookup failed")
                    return
                }
                self.runSmokeFixture()
            }
        }
    }

    private func runSmokeFixture() {
        runRequest("execute", [
            "source": """
            smoke_matrix = ones(2, 3)
            figure(81)
            plot([0, 1], [0, 1])
            title('Smoke 81')
            figure(82)
            plot([0, 1], [1, 0])
            title('Smoke 82')
            figure(83)
            tiledlayout(1, 2)
            nexttile()
            histogram([0, 1, 1, 2, 4], 4)
            nexttile()
            surf(peaks(12))
            sgtitle('Smoke 83')
            """,
            "filename": "<smoke.py>"
        ]) { [weak self] result in
            guard let self else { return }
            guard case .success = result,
                  let matrix = self.variables.first(where: { $0.name == "smoke_matrix" }),
                  matrix.shape == [2, 3], matrix.editable,
                  self.figures[81] != nil, self.figures[82] != nil, self.figures[83] != nil else {
                self.finishSmoke("Script did not create an editable matrix and figure")
                return
            }
            self.openWorkspace(matrix)
            self.request("edit", ["name": matrix.name, "row": 0, "column": 1, "value": "8.5"]) { [weak self] edit in
                guard let self else { return }
                guard case let .success(snapshot) = edit else {
                    self.finishSmoke("Matrix edit failed")
                    return
                }
                self.apply(snapshot)
                self.request("inspect", ["name": matrix.name, "row": 0, "column": 1, "rows": 1, "columns": 1]) {
                    [weak self] inspection in
                    guard let self else { return }
                    guard case let .success(result) = inspection, let values = result["values"] as? [[String]],
                          let display = values.first?.first, Double(display) == 8.5 else {
                        self.finishSmoke("Edited matrix value is incorrect")
                        return
                    }
                    self.smokeEditVerified = true
                    self.checkSmokeProgress()
                }
            }
        }
    }

    private func checkSmokeProgress() {
        guard smokeWorkspaceVisible && smokePlots[81] == "Smoke 81" && smokePlots[82] == "Smoke 82"
                && smokePlots[83] == "Smoke 83" && smokeEditVerified,
              !smokeCheckingClose, let directory = smokeDirectory else { return }
        smokeCheckingClose = true
        request("execute", ["source": "figure(81)", "filename": "<smoke-close.py>"]) { [weak self] result in
            if case let .success(snapshot) = result { self?.apply(snapshot) }
        }
        figures[81]?.close()
        request("snapshot", [:]) { [weak self] result in
            guard let self else { return }
            guard case let .success(snapshot) = result, self.figures[81] == nil,
                  let figures = snapshot["figures"] as? [[String: Any]],
                  !figures.contains(where: { $0["id"] as? Int == 81 }) else {
                self.finishSmoke("Closed plot window reappeared after a script")
                return
            }
            let archive = directory.appendingPathComponent("Workspace.pkworkspace")
            self.runRequest("save", ["path": archive.path, "names": ["smoke_scalar", "smoke_matrix"]]) {
                [weak self] result in
                guard let self else { return }
                guard case .success = result else {
                    self.finishSmoke("Could not save the workspace before restart")
                    return
                }
                self.smokeExpectingCrash = true
                self.request("execute", ["source": "import os\nos._exit(23)", "filename": "<smoke-crash.py>"]) {
                    [weak self] result in
                    if case .success = result { self?.finishSmoke("Worker unexpectedly survived crash fixture") }
                }
            }
        }
    }

    private var smokeCheckingClose = false

    private func verifySmokeRestart(_ result: Result<[String: Any], Error>) {
        guard smokeRestarting, case let .success(snapshot) = result,
              let variables = snapshot["variables"] as? [[String: Any]], variables.isEmpty,
              let figures = snapshot["figures"] as? [[String: Any]], figures.isEmpty,
              let directory = smokeDirectory else {
            finishSmoke("Restart did not return an empty workspace")
            return
        }
        runRequest("load", ["path": directory.appendingPathComponent("Workspace.pkworkspace").path]) {
            [weak self] result in
            guard let self else { return }
            guard case .success = result,
                  self.variables.contains(where: { $0.name == "smoke_scalar" && $0.preview == "43" }),
                  self.variables.contains(where: { $0.name == "smoke_matrix" && $0.preview.contains("8.5") }) else {
                self.finishSmoke("Workspace values were not restored after restart")
                return
            }
            self.startSmokeDebugger()
        }
    }

    private func startSmokeDebugger() {
        let source = """
        def smoke_own_function(value):
            angle = cosd(value)
            return angle + 2
        debug_value = smoke_own_function(0)
        debug_count = len([debug_value])
        debug_result = debug_value + debug_count
        assert debug_result == 4
        """
        let editor = EditorTab(url: nil, name: "Debugger smoke.py", source: source)
        addEditor(editor)
        editor.textView.setSelectedRange((source as NSString).range(of: "assert"))
        toggleBreakpoint()
        guard editor.breakpoints == [7], workerReady && !busy else {
            finishSmoke("The editor did not set the debugger breakpoint")
            return
        }
        smokeDebugSteps = [
            (1, stepOver), (4, stepIn), (2, stepIn), (3, stepOver),
            (5, stepIn), (6, continueDebug), (7, continueDebug),
        ]
        smokeDebugging = true
        debugScript()
    }

    private func verifySmokeDebugPause(_ location: DebugLocation) {
        guard let stop = smokeDebugSteps.first,
              location.filename == debugEntry?.debugFilename,
              location.line == stop.line,
              selectedTab?.executionLine == stop.line,
              stop.button.isEnabled, !debugControls.isHidden,
              location.function == "<module>" || variables.contains(where: { $0.name == "value" }) else {
            finishSmoke("Unexpected debugger pause at line \(location.line)")
            return
        }
        smokeDebugSteps.removeFirst()
        let resume = { [weak self] in
            guard let self, let window = self.window else { return }
            let keys = [self.continueDebug: (NSF5FunctionKey, UInt16(96)), self.stepOver: (NSF6FunctionKey, UInt16(97)),
                        self.stepIn: (NSF7FunctionKey, UInt16(98))]
            guard let (function, code) = keys[stop.button] else { return }
            let characters = String(UnicodeScalar(function)!)
            // Sent through the application, so the menu shortcut must win over the focused editor.
            NSApp.sendEvent(NSEvent.keyEvent(
                with: .keyDown, location: .zero, modifierFlags: [.function],
                timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber, context: nil,
                characters: characters, charactersIgnoringModifiers: characters, isARepeat: false, keyCode: code)!)
            if self.debugState == .paused { self.finishSmoke("A debugger shortcut had no effect") }
        }
        guard location.function != "<module>", !smokeUsedPausedConsole else {
            DispatchQueue.main.async(execute: resume)
            return
        }
        smokeUsedPausedConsole = true
        sendConsole("smoke_local = value + 1") { [weak self] in
            guard let self else { return }
            guard self.variables.contains(where: { $0.name == "smoke_local" && $0.preview == "1" }) else {
                self.finishSmoke("The console did not run in the paused function")
                return
            }
            self.describeVariable("smoke_local", in: self.debugEditor!) { text in
                guard text?.hasSuffix("\n1") == true else {
                    self.finishSmoke("No mouse-over value for a local variable")
                    return
                }
                resume()
            }
        }
    }

    private func finishSmokeDebugger(_ result: Result<[String: Any], Error>) {
        smokeDebugging = false
        guard case .success = result, smokeDebugSteps.isEmpty,
              debugState == .idle, debugControls.isHidden, selectedTab?.executionLine == nil,
              variables.contains(where: { $0.name == "debug_result" && Double($0.preview) == 4 }) else {
            finishSmoke("The debugger did not finish the script and restore editor controls")
            return
        }
        finishSmoke(nil)
    }

    private func finishSmoke(_ error: String?) {
        stop()
        if let smokeDirectory { try? FileManager.default.removeItem(at: smokeDirectory) }
        if let error {
            FileHandle.standardError.write(Data("PYKALKYL_SMOKE_FAILED \(error)\n".utf8))
            exit(1)
        }
        FileHandle.standardOutput.write(Data("PYKALKYL_SMOKE_OK tabs save history paths help workspace plots restart m-import debugger\n".utf8))
        exit(0)
    }

    private func startPerformance() {
        guard let performance else { return }
        runRequest("console", ["source": "1 + 1"]) { [weak self] result in
            guard let self else { return }
            guard case .success = result else {
                self.finishPerformance("Console probe failed")
                return
            }
            performance.firstConsole = processAgeMilliseconds()
            self.measureEditor()
        }
    }

    private func measureEditor() {
        let source = String(repeating: "bench_value = 1  # keep this line visible\n", count: 50_000)
        let editor = EditorTab(url: nil, name: "50,000 Lines.py", source: source)
        addEditor(editor)
        let text = editor.textView
        let end = (source as NSString).length
        text.setSelectedRange(NSRange(location: end, length: 0))
        text.scrollRangeToVisible(NSRange(location: end, length: 0))
        window?.displayIfNeeded()
        runRequest("execute", [
            "source": """
            import time as bench_time
            bench_samples = linspace(0, 100, 500000)
            print('PYKALKYL_BENCH_WORKER_BUSY', flush=True)
            bench_end = bench_time.monotonic() + 4
            while bench_time.monotonic() < bench_end:
                sum(sin(bench_samples))
            """,
            "filename": "<editor-benchmark.py>"
        ]) { [weak self] result in
            guard let self else { return }
            guard case .success = result, self.performance?.editorInputP95 != nil else {
                self.finishPerformance("Editor input samples did not finish during computation")
                return
            }
            self.measureMatrix()
        }
    }

    private func collectEditorSamples() {
        guard let performance, let editor = selectedTab, let window,
              !performance.editorSamplingStarted else { return }
        performance.editorSamplingStarted = true
        var samples: [Double] = []
        func edit() {
            guard self.busy, let event = NSEvent.keyEvent(
                with: .keyDown, location: .zero, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
                windowNumber: window.windowNumber, context: nil,
                characters: "x", charactersIgnoringModifiers: "x", isARepeat: false, keyCode: 7
            ) else {
                self.finishPerformance("Could not send a key event during computation")
                return
            }
            let start = DispatchTime.now()
            editor.textView.keyDown(with: event)
            window.displayIfNeeded()
            samples.append(DesktopBenchmark.milliseconds(since: start))
            if samples.count < 30 {
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.025, execute: edit)
            } else {
                let ordered = samples.sorted()
                performance.editorInputP95 = ordered[Int(ceil(0.95 * Double(ordered.count))) - 1]
            }
        }
        edit()
    }

    private func measureMatrix() {
        runRequest("execute", ["source": "bench_matrix = zeros(10000, 10000)", "filename": "<matrix-benchmark.py>"]) {
            [weak self] result in
            guard let self else { return }
            guard case .success = result,
                  let matrix = self.variables.first(where: { $0.name == "bench_matrix" }),
                  matrix.shape == [10_000, 10_000] else {
                self.finishPerformance("Matrix fixture was not created")
                return
            }
            self.openWorkspace(matrix)
        }
    }

    private func measurePlot() {
        runRequest("execute", [
            "source": """
            bench_x = linspace(0, 100, 1000000)
            figure(91)
            plot(bench_x, sin(bench_x))
            title('Million-point plot')
            """,
            "filename": "<plot-benchmark.py>"
        ]) { [weak self] result in
            if case .failure = result { self?.finishPerformance("Plot fixture was not created") }
        }
    }

    private func checkPerformanceProgress() {
        guard let performance, performance.matrixVisible != nil else { return }
        if !performance.plotScheduled {
            performance.plotScheduled = true
            DispatchQueue.main.async { [weak self] in self?.measurePlot() }
        } else if performance.plotDrawn != nil {
            finishPerformance(nil)
        }
    }

    private func finishPerformance(_ error: String?) {
        stop()
        guard let performance, error == nil,
              let mainEntry = performance.mainEntry, let didFinishLaunching = performance.didFinishLaunching,
              let windowBuilt = performance.windowBuilt,
              let editorReady = performance.editorReady, let firstConsole = performance.firstConsole,
              let editorInputP95 = performance.editorInputP95, let matrixVisible = performance.matrixVisible,
              let plotDrawn = performance.plotDrawn else {
            FileHandle.standardError.write(Data("PYKALKYL_PERFORMANCE_FAILED \(error ?? "Missing timing")\n".utf8))
            exit(1)
        }
        let passed = editorReady <= 2_000 && editorInputP95 < 50 && matrixVisible < 250 && plotDrawn <= 500
        let values: [String: Any] = [
            "main_entry_ms": mainEntry, "did_finish_launching_ms": didFinishLaunching, "window_built_ms": windowBuilt,
            "editor_ready_ms": editorReady, "first_console_ms": firstConsole, "editor_input_p95_ms": editorInputP95,
            "editor_input_samples": 30, "matrix_viewport_ms": matrixVisible, "plot_draw_ms": plotDrawn,
            "passed": passed
        ]
        if let payload = try? JSONSerialization.data(withJSONObject: values, options: [.sortedKeys]) {
            FileHandle.standardOutput.write(payload)
            FileHandle.standardOutput.write(Data("\n".utf8))
        }
        exit(passed ? 0 : 1)
    }
}

final class DesktopBenchmark {
    var mainEntry: Double?
    var didFinishLaunching: Double?
    var windowBuilt: Double?
    var editorReady: Double?
    var firstConsole: Double?
    var editorSamplingStarted = false
    var editorInputP95: Double?
    var matrixVisible: Double?
    var plotScheduled = false
    var plotReadyAt: DispatchTime?
    var plotDrawn: Double?

    static func milliseconds(since start: DispatchTime) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1_000_000
    }
}

extension IDEWindowController: NSToolbarDelegate {
    /// Toolbar entries: label, SF Symbol, action and an optional tint.
    private static let toolstrip: [String: (String, String, Selector, NSColor?, String)] = [
        "navigator": ("Navigator", "sidebar.leading", #selector(toggleNavigator), nil, "Show or hide the navigator (⌃⌘S)"),
        "inspector": ("Variables", "sidebar.trailing", #selector(toggleInspector), nil,
                      "Show or hide the variables inspector (⌃⌘I)"),
        "new": ("New", "square.and.pencil", #selector(newFile), nil, "New Python script (⌘N)"),
        "open": ("Open", "folder", #selector(chooseScript), nil, "Open a Python script (⌘O)"),
        "save": ("Save", "arrow.down.doc", #selector(saveScript), nil, "Save the current script (⌘S)"),
        "import": ("Import", "tablecells.badge.ellipsis", #selector(chooseImportFile), nil,
                   "Import data from CSV, text or Excel files (⇧⌘I)"),
        "model": ("Model", "square.on.square.squareshape.controlhandles", #selector(newModel), nil,
                  "New block diagram model (⇧⌘M)"),
        "gui": ("GUI", "macwindow.badge.plus", #selector(openGuiBuilder), nil,
                "Design the window of the current GUI script, or start a new GUI"),
        "optim": ("Optimize", "target", #selector(newOptimization), nil,
                  "Fit model parameters or minimize an objective in Optimizer Studio (⌥⌘O)"),
        "net": ("Network", "point.3.connected.trianglepath.dotted", #selector(newNetwork), nil,
                "Design and train a neural network in Network Lab (⌥⌘N)"),
        "run": ("Run", "play.circle.fill", #selector(runScript), Theme.accent, "Run the current script (⌘R)"),
        "section": ("Run Cell", "text.line.first.and.arrowtriangle.forward", #selector(runSection), Theme.accent,
                    "Run the # %% cell at the cursor (⌘↩)"),
        "debug": ("Debug", "ladybug", #selector(debugScript), Theme.amber, "Debug from the first executable line (⇧⌘R)"),
        "breakpoint": ("Breakpoint", "tag.fill", #selector(toggleBreakpoint), Theme.danger,
                       "Toggle a breakpoint on the current line (⌘B)"),
        "continue": ("Continue", "forward.fill", #selector(debugContinue), nil, "Continue to the next breakpoint (F5)"),
        "stepOver": ("Step", "arrow.turn.down.right", #selector(debugStepOver), nil, "Step over the current line (F6)"),
        "stepIn": ("Step In", "arrow.down.to.line", #selector(debugStepIn), nil, "Step into the called function (F7)"),
        "stop": ("Stop", "stop.fill", #selector(debugStop), Theme.danger, "Stop debugging (⇧F5)"),
        "paths": ("Search Paths", "point.3.filled.connected.trianglepath.dotted", #selector(editSearchPaths), nil,
                  "Edit the search path"),
        "help": ("Help", "book", #selector(showHelp), nil, "Function reference (⌘?)"),
    ]

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar) + ["continue", "stepOver", "stepIn", "stop"].map {
            NSToolbarItem.Identifier($0)
        } + [.space, .flexibleSpace]
    }

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        let id = NSToolbarItem.Identifier.init(rawValue:)
        // Step, Continue and Stop sit in the debug bar above the editor while a script is paused.
        return [id("navigator"), id("new"), id("open"), id("save"), .flexibleSpace,
                id("run"), id("section"), id("debug"), id("breakpoint"), .flexibleSpace,
                id("import"), id("model"), id("gui"), id("optim"), id("net"), id("paths"), id("help"), id("inspector")]
    }

    private func toolstripItem(_ key: String) -> NSToolbarItem {
        let (label, symbol, action, tint, tip) = Self.toolstrip[key]!
        let item = NSToolbarItem(itemIdentifier: NSToolbarItem.Identifier(key))
        item.label = label
        item.paletteLabel = label
        item.toolTip = tip
        var image = NSImage(systemSymbolName: symbol, accessibilityDescription: label)
        if let tint {
            let colors: [NSColor] = symbol.hasSuffix(".circle.fill") ? [.white, tint] : [tint]
            image = image?.withSymbolConfiguration(.init(paletteColors: colors))
        }
        item.image = image
        item.isBordered = true
        item.target = self
        item.action = action
        return item
    }

    func toolbar(_ toolbar: NSToolbar, itemForItemIdentifier identifier: NSToolbarItem.Identifier,
                 willBeInsertedIntoToolbar flag: Bool) -> NSToolbarItem? {
        guard Self.toolstrip[identifier.rawValue] != nil else { return nil }
        return toolstripItem(identifier.rawValue)
    }
}

extension IDEWindowController: NSUserInterfaceValidations {
    func validateUserInterfaceItem(_ item: any NSValidatedUserInterfaceItem) -> Bool {
        if let studio = validateStudioAction(item.action) { return studio }
        switch item.action {
        case #selector(runScript), #selector(debugScript), #selector(runSection):
            return workerReady && !busy && selectedTab != nil
        case #selector(chooseImportFile): return workerReady && !busy
        case #selector(toggleBreakpoint): return (debugState != .running || appRunning) && selectedTab != nil
        case #selector(debugStepIn), #selector(debugStepOver), #selector(debugContinue): return canResume
        case #selector(debugStop): return canResume || canStopApp
        case #selector(newGui): return true
        case #selector(openGuiBuilder): return selectedTab != nil
        case #selector(runOrContinue):
            return keyModelWindow == nil && (canResume || (workerReady && !busy && selectedTab != nil))
        case #selector(saveScript), #selector(saveScriptAs):
            let model = keyModelWindow != nil
            if let menuItem = item as? NSMenuItem, menuItem.menu?.title == "File" {
                let saveAs = item.action == #selector(saveScriptAs)
                menuItem.title = model ? (saveAs ? "Save Model As…" : "Save Model")
                    : (saveAs ? "Save Script As…" : "Save Script")
            }
            return model || (debugState == .idle && selectedTab != nil)
        case #selector(closeTab):
            return debugState == .idle && selectedTab != nil
        case #selector(editSearchPaths), #selector(saveWorkspace), #selector(loadWorkspace),
             #selector(clearWorkspace), #selector(showHelp), #selector(chooseMScript): return workerReady && !busy
        default: return true
        }
    }
}

// MARK: GUI builder

extension IDEWindowController: GuiBuilderHost {
    fileprivate func appEvent(_ event: String, _ message: [String: Any]) {
        switch event {
        case "app_running":
            appRunning = true
            appTitle = message["title"] as? String ?? ""
            status.stringValue = "App running"
            appendOutput("App window opened\(appTitle.isEmpty ? "" : ": " + appTitle). The console stays usable; "
                         + "close the window or press Stop to end it.\n")
        case "workspace_changed":
            if debugState != .paused && !debugConsoleBusy { refreshSnapshot() }
        case "app_closed":
            appRunning = false
            appTitle = ""
            if workerReady { status.stringValue = busy ? "Python running…" : "Python ready" }
        default: break
        }
        updateControls()
    }

    fileprivate func breakpointsChangedWhileRunning() {
        guard appRunning, debugState == .running else { return }
        request("debug_breakpoints", ["breakpoints": debugBreakpoints]) { _ in }
    }

    @objc func newGui() {
        let alert = NSAlert()
        alert.messageText = "New GUI"
        alert.informativeText = "Name of the window class. The builder creates a Python script with this class; "
            + "you then write the callbacks."
        let field = NSTextField(string: "MyApp")
        field.frame = NSRect(x: 0, y: 0, width: 240, height: 24)
        alert.accessoryView = field
        alert.addButton(withTitle: "Create")
        alert.addButton(withTitle: "Cancel")
        alert.window.initialFirstResponder = field
        let create = { [weak self] in
            guard let self else { return }
            let name = field.stringValue.trimmingCharacters(in: .whitespaces)
            guard GuiForm.isIdentifier(name) else {
                self.showError(WorkerError("“\(name)” is not a valid Python class name."), message: "Could not create the GUI")
                return
            }
            let builder = GuiBuilderWindowController(host: self, className: name)
            self.guiBuilders.append(builder)
            builder.showWindow(nil)
        }
        if let window, !smoke {
            alert.beginSheetModal(for: window) { response in if response == .alertFirstButtonReturn { create() } }
        } else if alert.runModal() == .alertFirstButtonReturn {
            create()
        }
    }

    @objc func openGuiBuilder() {
        guard let editor = selectedTab else { return newGui() }
        if let existing = guiBuilders.first(where: { $0.edits(editor) }) {
            existing.showWindow(nil)
            return
        }
        guard Self.isGuiScript(editor.textView.string) else {
            newGui()
            return
        }
        let builder = GuiBuilderWindowController(host: self, editor: editor)
        guiBuilders.append(builder)
        builder.showWindow(nil)
    }

    func guiRequest(_ method: String, _ parameters: [String: Any],
                    reply: @escaping (Result<[String: Any], Error>) -> Void) {
        guard workerReady else {
            reply(.failure(WorkerError("Python is not ready yet.")))
            return
        }
        request(method, parameters, reply)
    }

    func guiEditor(url: URL?, name: String, text: String) -> EditorTab {
        if let url {
            if let existing = openEditor(for: url) { return existing }
            if openScript(url, reportError: false), let opened = openEditor(for: url) { return opened }
        }
        let editor = EditorTab(url: nil, name: name, source: text, isDirty: true)
        addEditor(editor)
        return editor
    }

    func guiShow(_ editor: EditorTab) {
        if !tabs.contains(where: { $0 === editor }) { addEditor(editor) }
        editors.selectTabViewItem(editor.item)
        window?.makeKeyAndOrderFront(nil)
        window?.makeFirstResponder(editor.textView)
    }

    func guiRun(_ editor: EditorTab) {
        guard workerReady && !busy else {
            appendOutput(appRunning ? "The app is already running.\n" : "Python is busy; run the GUI when it is ready.\n",
                         isError: true)
            return
        }
        if !tabs.contains(where: { $0 === editor }) { addEditor(editor) }
        editors.selectTabViewItem(editor.item)
        runScript()
    }

    func guiSave(_ editor: EditorTab, completion: @escaping () -> Void) {
        guard debugState == .idle && !appRunning else {
            appendOutput("Stop the running script before saving.\n", isError: true)
            return
        }
        if let url = editor.url {
            save(editor, to: url)
            completion()
            return
        }
        guard let window else { return }
        let picker = NSSavePanel()
        picker.directoryURL = activeDirectory
        picker.nameFieldStringValue = editor.name
        picker.allowedContentTypes = [UTType(filenameExtension: "py") ?? .plainText]
        let parent = guiBuilders.first { $0.editor === editor }?.window ?? window
        picker.beginSheetModal(for: parent) { [weak self] response in
            guard response == .OK, let url = picker.url else { return }
            self?.save(editor, to: url)
            completion()
        }
    }

    fileprivate func startGuiSmoke() {
        let host = GuiSmokeTest.Host(
            newBuilder: { [unowned self] name in
                let builder = GuiBuilderWindowController(host: self, className: name)
                self.guiBuilders.append(builder)
                builder.showWindow(nil)
                return builder
            },
            openBuilder: { [weak self] editor in
                guard let self else { return nil }
                self.editors.selectTabViewItem(editor.item)
                self.openGuiBuilder()
                return self.guiBuilders.first { $0.edits(editor) }
            },
            request: request,
            run: { [weak self] editor in self?.guiRun(editor) },
            save: { [weak self] editor, url in self?.save(editor, to: url) },
            console: { [weak self] source, completion in
                guard let self, self.consoleReady else { return completion("The console is not ready") }
                self.sendConsole(source) { completion(nil) }
            },
            appRunning: { [weak self] in self?.appRunning ?? false },
            busy: { [weak self] in self?.busy ?? true })
        let test = GuiSmokeTest(host: host)
        guiSmoke = test
        test.start()
    }

    func guiBuilderClosed(_ builder: GuiBuilderWindowController) {
        guiBuilders.removeAll { $0 === builder }
    }
}
