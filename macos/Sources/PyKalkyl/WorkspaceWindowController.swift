import AppKit
import os.log

struct WorkspaceVariable: Equatable {
    let name: String
    let type: String
    let shape: [Int]
    let editable: Bool
    let preview: String

    init?(_ data: [String: Any]) {
        guard let name = data["name"] as? String else { return nil }
        self.name = name
        type = data["type"] as? String ?? ""
        shape = data["shape"] as? [Int] ?? []
        editable = data["editable"] as? Bool ?? false
        preview = data["preview"] as? String ?? ""
    }

    var sizeLabel: String {
        shape.isEmpty ? "Scalar" : shape.map(String.init).joined(separator: " × ")
    }

    var rows: Int { shape.count == 2 ? max(0, shape[0]) : 1 }
    var columns: Int { shape.count == 2 ? max(0, shape[1]) : max(0, shape.first ?? 1) }
}

typealias IDERequest = (String, [String: Any], @escaping (Result<[String: Any], Error>) -> Void) -> Void

final class WorkspaceWindowController: NSWindowController, NSTableViewDataSource, NSTableViewDelegate, NSWindowDelegate {
    private struct Tile: Hashable {
        let row: Int
        let column: Int
    }

    private var variable: WorkspaceVariable
    private let request: IDERequest
    private let onSnapshot: ([String: Any]) -> Void
    private let onClose: () -> Void
    private let onFirstViewport: (() -> Void)?
    private let table = NSTableView()
    private let details = NSTextField(labelWithString: "")
    private let columnPage = NSTextField(labelWithString: "")
    private let cellAddress = NSTextField(string: "")
    private let scroll = NSScrollView()
    private var tiles: [Tile: [[String]]] = [:]
    private var pending: Set<Tile> = []
    private var failed: Set<Tile> = []
    private var columnOffset = 0
    private var generation = 0
    private var displayedViewport = false
    private var requestedViewport = false
    private var visibleTiles: Set<Tile> = []
    private var needsVisibleTiles = false
    private let tileRows = 24
    private let tileColumns = 8
    private let columnsPerPage = 16

    init(variable: WorkspaceVariable, request: @escaping IDERequest,
         onSnapshot: @escaping ([String: Any]) -> Void,
         onClose: @escaping () -> Void, onFirstViewport: (() -> Void)? = nil) {
        self.variable = variable
        self.request = request
        self.onSnapshot = onSnapshot
        self.onClose = onClose
        self.onFirstViewport = onFirstViewport
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 660, height: 460),
            styleMask: [.titled, .closable, .resizable, .miniaturizable],
            backing: .buffered, defer: false
        )
        window.title = variable.name
        window.minSize = NSSize(width: 390, height: 240)
        window.animationBehavior = .none
        super.init(window: window)
        window.delegate = self
        window.center()
        buildView()
    }

    required init?(coder: NSCoder) { nil }

    private func buildView() {
        guard let content = window?.contentView else { return }
        table.dataSource = self
        table.delegate = self
        table.target = self
        table.doubleAction = #selector(editSelection)
        table.rowHeight = 24
        table.gridStyleMask = [.solidHorizontalGridLineMask, .solidVerticalGridLineMask]
        table.usesAlternatingRowBackgroundColors = true
        table.columnAutoresizingStyle = .noColumnAutoresizing
        table.allowsColumnReordering = false
        table.allowsMultipleSelection = false
        table.setAccessibilityLabel("Variable values")
        scroll.documentView = table
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = true
        scroll.autohidesScrollers = true
        scroll.contentView.postsBoundsChangedNotifications = true
        NotificationCenter.default.addObserver(
            self, selector: #selector(viewportChanged), name: NSView.boundsDidChangeNotification,
            object: scroll.contentView
        )
        let previous = NSButton(title: "Previous", target: self, action: #selector(previousColumns))
        let next = NSButton(title: "Next", target: self, action: #selector(nextColumns))
        cellAddress.placeholderString = "Row, column"
        cellAddress.setAccessibilityLabel("Go to row and column")
        cellAddress.target = self
        cellAddress.action = #selector(goToCell)
        cellAddress.widthAnchor.constraint(equalToConstant: 100).isActive = true
        let controls = NSStackView(views: [previous, next, columnPage, cellAddress])
        controls.orientation = .horizontal
        controls.spacing = 7
        [details, controls, scroll].forEach {
            content.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        details.lineBreakMode = .byTruncatingTail
        NSLayoutConstraint.activate([
            details.topAnchor.constraint(equalTo: content.topAnchor, constant: 10),
            details.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 12),
            details.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -12),
            controls.topAnchor.constraint(equalTo: details.bottomAnchor, constant: 8),
            controls.leadingAnchor.constraint(equalTo: details.leadingAnchor),
            controls.trailingAnchor.constraint(lessThanOrEqualTo: details.trailingAnchor),
            scroll.topAnchor.constraint(equalTo: controls.bottomAnchor, constant: 8),
            scroll.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            scroll.bottomAnchor.constraint(equalTo: content.bottomAnchor)
        ])
        rebuildColumns()
        updateDetails()
    }

    func refresh(_ newValue: WorkspaceVariable) {
        let shapeChanged = variable.shape != newValue.shape
        variable = newValue
        generation += 1
        tiles.removeAll()
        pending.removeAll()
        failed.removeAll()
        if shapeChanged {
            columnOffset = min(columnOffset, max(0, (variable.columns - 1) / columnsPerPage * columnsPerPage))
            rebuildColumns()
        } else {
            table.reloadData()
        }
        updateDetails()
        viewportChanged()
    }

    private func rebuildColumns() {
        table.tableColumns.forEach { table.removeTableColumn($0) }
        let index = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("row"))
        index.title = "#"
        index.width = 64
        table.addTableColumn(index)
        let end = min(columnOffset + columnsPerPage, variable.columns)
        for column in columnOffset..<end {
            let item = NSTableColumn(identifier: NSUserInterfaceItemIdentifier(String(column)))
            item.title = String(column + 1)
            item.width = 104
            table.addTableColumn(item)
        }
        table.reloadData()
        columnPage.stringValue = end > columnOffset ? "\(columnOffset + 1)–\(end) of \(variable.columns)" : "0 columns"
        viewportChanged()
    }

    private func updateDetails() {
        let base = "\(variable.type)   \(variable.sizeLabel)"
        details.stringValue = variable.editable ? base + "   Double-click a cell to edit" : base + "   " + variable.preview
    }

    @objc private func viewportChanged() {
        guard !needsVisibleTiles else { return }
        needsVisibleTiles = true
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.needsVisibleTiles = false
            self.requestVisibleTiles()
        }
    }

    private func requestVisibleTiles() {
        guard window?.isVisible == true, variable.rows > 0, variable.columns > 0, variable.shape.count < 3 else { return }
        let visible = table.visibleRect
        let rowRange = table.rows(in: visible)
        guard rowRange.location != NSNotFound, rowRange.length > 0 else { return }
        let firstRow = rowRange.location
        guard firstRow < variable.rows else { return }
        let lastRow = min(variable.rows - 1, firstRow + max(rowRange.length - 1, 0))
        let visibleColumns = table.columnIndexes(in: visible)
        let firstColumn = columnOffset + max(0, (visibleColumns.first ?? 1) - 1)
        let lastColumn = min(variable.columns - 1, columnOffset + max(0, (visibleColumns.last ?? 1) - 1))
        guard firstColumn <= lastColumn else { return }
        let rowStarts = Array(stride(from: firstRow / tileRows * tileRows, through: lastRow, by: tileRows))
        let columnStarts = Array(stride(from: firstColumn / tileColumns * tileColumns, through: lastColumn, by: tileColumns))
        visibleTiles = Set(rowStarts.flatMap { row in columnStarts.map { Tile(row: row, column: $0) } })
        if !requestedViewport {
            requestedViewport = true
            os_signpost(.event, log: performanceLog, name: "Workspace Viewport Requested")
        }
        for start in stride(from: 0, to: rowStarts.count, by: 4) {
            let rows = rowStarts[start..<min(start + 4, rowStarts.count)]
            let needed = rows.flatMap { row in columnStarts.map { Tile(row: row, column: $0) } }.filter {
                tiles[$0] == nil && !failed.contains($0) && !pending.contains($0)
            }
            requestTiles(needed)
        }
        completeFirstViewport()
    }

    private func requestTiles(_ requested: [Tile]) {
        guard let first = requested.first, let last = requested.last,
              let firstColumn = requested.map(\.column).min(), let lastColumn = requested.map(\.column).max() else { return }
        let rowCount = min(last.row + tileRows, variable.rows) - first.row
        let columnCount = min(lastColumn + tileColumns, variable.columns) - firstColumn
        pending.formUnion(requested)
        let generation = generation
        request("inspect", [
            "name": variable.name, "row": first.row, "column": firstColumn,
            "rows": rowCount, "columns": columnCount
        ]) { [weak self] result in
            guard let self, self.generation == generation else { return }
            self.pending.subtract(requested)
            switch result {
            case let .success(data):
                guard let values = data["values"] as? [[String]] else { return }
                if self.tiles.count >= 128 {
                    self.tiles = self.tiles.filter { self.visibleTiles.contains($0.key) }
                }
                for tile in requested {
                    let offset = tile.row - first.row
                    let columnOffset = tile.column - firstColumn
                    self.tiles[tile] = values.dropFirst(offset).prefix(self.tileRows).map {
                        Array($0.dropFirst(columnOffset).prefix(self.tileColumns))
                    }
                }
                let visibleStart = max(firstColumn, self.columnOffset)
                let visibleEnd = min(lastColumn + self.tileColumns, self.columnOffset + self.table.numberOfColumns - 1)
                if visibleStart < visibleEnd, !values.isEmpty {
                    self.table.reloadData(
                        forRowIndexes: IndexSet(integersIn: first.row..<(first.row + values.count)),
                        columnIndexes: IndexSet(
                            integersIn: (visibleStart - self.columnOffset + 1)..<(visibleEnd - self.columnOffset + 1)
                        )
                    )
                }
                self.completeFirstViewport()
            case let .failure(error):
                self.failed.formUnion(requested)
                self.details.stringValue = error.localizedDescription
            }
        }
    }

    private func completeFirstViewport() {
        guard !displayedViewport, !visibleTiles.isEmpty, visibleTiles.allSatisfy({ tiles[$0] != nil }) else { return }
        displayedViewport = true
        table.displayIfNeeded()
        os_signpost(.event, log: performanceLog, name: "Workspace Viewport")
        onFirstViewport?()
    }

    func numberOfRows(in tableView: NSTableView) -> Int {
        variable.shape.count < 3 ? variable.rows : 0
    }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        guard let identifier = tableColumn?.identifier.rawValue else { return nil }
        let value: String
        if let column = Int(identifier) {
            value = cellValue(row: row, column: column) ?? ""
        } else {
            value = String(row + 1)
        }
        let reuse = NSUserInterfaceItemIdentifier("workspace-cell")
        let view: NSTextField
        if let existing = tableView.makeView(withIdentifier: reuse, owner: nil) as? NSTextField {
            view = existing
        } else {
            view = NSTextField(labelWithString: "")
            view.identifier = reuse
            view.font = .monospacedDigitSystemFont(ofSize: 12, weight: .regular)
            view.alignment = .right
            view.lineBreakMode = .byTruncatingTail
        }
        view.stringValue = value
        view.toolTip = value
        return view
    }

    private func cellValue(row: Int, column: Int) -> String? {
        let tile = Tile(row: row / tileRows * tileRows, column: column / tileColumns * tileColumns)
        guard let values = tiles[tile], values.indices.contains(row - tile.row),
              values[row - tile.row].indices.contains(column - tile.column) else { return nil }
        return values[row - tile.row][column - tile.column]
    }

    @objc private func editSelection() {
        let row = table.clickedRow
        let col = table.clickedColumn
        guard variable.editable, row >= 0, col > 0, let window else { return }
        let column = columnOffset + col - 1
        guard let previous = cellValue(row: row, column: column) else { return }
        let dialog = NSAlert()
        dialog.messageText = "\(variable.name) [\(row + 1), \(column + 1)]"
        dialog.addButton(withTitle: "Update")
        dialog.addButton(withTitle: "Cancel")
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 275, height: 24))
        field.stringValue = previous
        field.setAccessibilityLabel("New cell value")
        dialog.accessoryView = field
        dialog.window.initialFirstResponder = field
        dialog.beginSheetModal(for: window) { [weak self] response in
            guard response == .alertFirstButtonReturn, let self else { return }
            self.request("edit", ["name": self.variable.name, "row": row, "column": column, "value": field.stringValue]) {
                [weak self] result in
                switch result {
                case let .success(snapshot): self?.onSnapshot(snapshot)
                case let .failure(error): self?.details.stringValue = error.localizedDescription
                }
            }
        }
    }

    @objc private func previousColumns() { goToColumn(max(0, columnOffset - columnsPerPage)) }
    @objc private func nextColumns() {
        let next = columnOffset + columnsPerPage
        if next < variable.columns { goToColumn(next) }
    }

    private func goToColumn(_ column: Int) {
        let offset = column / columnsPerPage * columnsPerPage
        if columnOffset != offset {
            columnOffset = offset
            rebuildColumns()
        }
        table.scrollColumnToVisible(column - columnOffset + 1)
    }

    @objc private func goToCell() {
        let parts = cellAddress.stringValue.split(whereSeparator: { $0 == "," || $0.isWhitespace })
        guard parts.count == 2, let row = Int(parts[0]), let column = Int(parts[1]),
              row > 0, row <= variable.rows, column > 0, column <= variable.columns else {
            NSSound.beep()
            return
        }
        goToColumn(column - 1)
        table.scrollRowToVisible(row - 1)
        table.selectRowIndexes(IndexSet(integer: row - 1), byExtendingSelection: false)
        viewportChanged()
    }

    func windowDidBecomeKey(_ notification: Notification) { viewportChanged() }
    func windowDidResize(_ notification: Notification) { viewportChanged() }
    func windowWillClose(_ notification: Notification) { onClose() }
}
