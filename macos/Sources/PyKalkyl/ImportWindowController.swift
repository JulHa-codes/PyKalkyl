import AppKit

/// Interactive data import tool. The worker detects the
/// layout of a delimited text file or an Excel workbook; the user adjusts the options,
/// checks the preview and imports the data, or generates a script statement or a
/// reusable function that reads other files with the same layout.
final class ImportWindowController: NSWindowController, NSWindowDelegate, NSTableViewDataSource,
    NSTableViewDelegate, NSTextFieldDelegate {

    private struct Column {
        var name: String
        var type: String
        var selected: Bool
    }

    private let url: URL
    private let request: IDERequest
    private let onImport: (String) -> Void
    private let onFunction: (String, String) -> Void
    private let onScript: (String) -> Void
    private let onClose: () -> Void

    private var kind = "text"
    private var columns: [Column] = []
    private var columnsEdited = false
    private var rows: [[String]] = []
    private var invalid: Set<[Int]> = []
    private var types: [String] = ["double", "string", "datetime", "logical"]
    private var sheets: [String] = []
    private var namesLine = 1
    private var dataStart = 2
    private var dataEnd: Int?
    private var totalRows = 0
    private var encoding = ""
    private var pending: DispatchWorkItem?
    private var generation = 0

    private let delimiter = NSPopUpButton()
    private let customDelimiter = NSTextField(string: "")
    private let decimal = NSPopUpButton()
    private let thousands = NSPopUpButton()
    private let sheet = NSPopUpButton()
    private let namesField = NSTextField(string: "")
    private let startField = NSTextField(string: "")
    private let endField = NSTextField(string: "")
    private let output = NSPopUpButton()
    private let variableName = NSTextField(string: "")
    private let missing = NSPopUpButton()
    private let variablesTable = NSTableView()
    private let previewTable = NSTableView()
    private let status = NSTextField(labelWithString: "Reading file…")
    private let importButton = NSButton()
    private let generateButton = NSButton()
    private var delimiterGroup: NSView?
    private var sheetGroup: NSView?

    private static let delimiters: [(String, String)] = [
        ("Comma", ","), ("Tab", "\t"), ("Semicolon", ";"), ("Space", " "), ("Bar", "|"), ("Other…", "")
    ]
    private static let outputs: [(String, String)] = [
        ("Table", "table"), ("Column vectors", "columns"), ("Numeric matrix", "matrix"), ("Cell array", "cell")
    ]

    init(url: URL, request: @escaping IDERequest, onImport: @escaping (String) -> Void,
         onFunction: @escaping (String, String) -> Void, onScript: @escaping (String) -> Void,
         onClose: @escaping () -> Void) {
        self.url = url
        self.request = request
        self.onImport = onImport
        self.onFunction = onFunction
        self.onScript = onScript
        self.onClose = onClose
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1060, height: 660),
                              styleMask: [.titled, .closable, .miniaturizable, .resizable],
                              backing: .buffered, defer: false)
        window.title = "Import – \(url.lastPathComponent)"
        window.minSize = NSSize(width: 760, height: 420)
        super.init(window: window)
        window.delegate = self
        window.center()
        build()
        refresh(immediately: true)
    }

    required init?(coder: NSCoder) { nil }

    // MARK: - Layout

    private func caption(_ text: String) -> NSTextField {
        let label = NSTextField(labelWithString: text)
        label.font = .systemFont(ofSize: 10)
        label.textColor = .secondaryLabelColor
        label.alignment = .center
        return label
    }

    private func small(_ text: String) -> NSTextField {
        let label = NSTextField(labelWithString: text)
        label.font = .systemFont(ofSize: 11)
        return label
    }

    /// A toolstrip section: controls above, a caption below and a separator to the right.
    private func section(_ title: String, _ rows: [[NSView]]) -> NSView {
        let lines = rows.map { views -> NSStackView in
            let line = NSStackView(views: views)
            line.orientation = .horizontal
            line.spacing = 5
            line.alignment = .centerY
            return line
        }
        let body = NSStackView(views: lines)
        body.orientation = .vertical
        body.alignment = .leading
        body.spacing = 5
        let stack = NSStackView(views: [body, caption(title)])
        stack.orientation = .vertical
        stack.alignment = .centerX
        stack.spacing = 4
        stack.distribution = .equalSpacing
        return stack
    }

    private func separator() -> NSView {
        let line = NSBox()
        line.boxType = .separator
        line.translatesAutoresizingMaskIntoConstraints = false
        line.widthAnchor.constraint(equalToConstant: 1).isActive = true
        return line
    }

    private func configure(_ popup: NSPopUpButton, _ titles: [String]) {
        popup.removeAllItems()
        popup.addItems(withTitles: titles)
        popup.controlSize = .small
        popup.font = .systemFont(ofSize: 11)
        popup.target = self
        popup.action = #selector(optionChanged(_:))
    }

    private func configure(_ field: NSTextField, width: CGFloat, placeholder: String = "") {
        field.controlSize = .small
        field.font = .systemFont(ofSize: 11)
        field.placeholderString = placeholder
        field.delegate = self
        field.target = self
        field.action = #selector(optionChanged(_:))
        field.translatesAutoresizingMaskIntoConstraints = false
        field.widthAnchor.constraint(equalToConstant: width).isActive = true
    }

    private func build() {
        guard let content = window?.contentView else { return }
        configure(delimiter, Self.delimiters.map(\.0))
        configure(customDelimiter, width: 34, placeholder: "e.g. #")
        customDelimiter.isHidden = true
        configure(decimal, ["Period (.)", "Comma (,)"])
        configure(thousands, ["None", "Period (.)", "Comma (,)", "Apostrophe (')", "Space"])
        configure(sheet, [])
        configure(namesField, width: 44, placeholder: "none")
        configure(startField, width: 52)
        configure(endField, width: 52, placeholder: "end")
        configure(output, Self.outputs.map(\.0))
        configure(variableName, width: 110)
        variableName.stringValue = Self.defaultName(for: url)
        configure(missing, ["Replace with NaN", "Exclude rows"])
        output.action = #selector(outputChanged)
        variableName.action = nil
        missing.toolTip = "How unimportable or missing cells are handled"

        importButton.title = "Import Selection"
        importButton.image = NSImage(systemSymbolName: "checkmark.circle.fill", accessibilityDescription: nil)
        importButton.imagePosition = .imageAbove
        importButton.bezelStyle = .regularSquare
        importButton.isBordered = false
        importButton.contentTintColor = .systemGreen
        importButton.font = .systemFont(ofSize: 11)
        importButton.target = self
        importButton.action = #selector(importSelection)
        importButton.keyEquivalent = "\r"
        importButton.toolTip = "Import the selected variables into the workspace"
        generateButton.title = "Generate ▾"
        generateButton.image = NSImage(systemSymbolName: "function", accessibilityDescription: nil)
        generateButton.imagePosition = .imageAbove
        generateButton.bezelStyle = .regularSquare
        generateButton.isBordered = false
        generateButton.font = .systemFont(ofSize: 11)
        generateButton.target = self
        generateButton.action = #selector(showGenerateMenu(_:))
        generateButton.toolTip = "Generate a script statement or a reusable import function"

        let delimiterSection = section("Delimiters", [
            [small("Column"), delimiter, customDelimiter],
            [small("Decimal"), decimal, small("Thousands"), thousands],
        ])
        let sheetSection = section("Worksheet", [[small("Sheet"), sheet]])
        let rangeSection = section("Range", [
            [small("Variable names row"), namesField],
            [small("Data rows"), startField, small("to"), endField],
        ])
        let outputSection = section("Imported Data", [
            [small("Output type"), output],
            [small("Name"), variableName],
        ])
        let missingSection = section("Unimportable Cells", [[missing]])
        let actionSection = section("Import", [[importButton, generateButton]])
        delimiterGroup = delimiterSection
        sheetGroup = sheetSection
        let strip = NSStackView(views: [sheetSection, delimiterSection, separator(), rangeSection, separator(),
                                        outputSection, separator(), missingSection, separator(), actionSection])
        strip.orientation = .horizontal
        strip.alignment = .top
        strip.spacing = 14
        strip.edgeInsets = NSEdgeInsets(top: 8, left: 12, bottom: 6, right: 12)
        strip.detachesHiddenViews = true
        sheetSection.isHidden = true
        let stripBackground = NSVisualEffectView()
        stripBackground.material = .headerView
        stripBackground.blendingMode = .withinWindow
        pin(strip, in: stripBackground)

        // Variables list on the left, raw preview on the right.
        let selectColumn = NSTableColumn(identifier: .init("selected"))
        selectColumn.title = ""
        selectColumn.width = 22
        let nameColumn = NSTableColumn(identifier: .init("name"))
        nameColumn.title = "Variable"
        nameColumn.width = 120
        let typeColumn = NSTableColumn(identifier: .init("type"))
        typeColumn.title = "Type"
        typeColumn.width = 104
        [selectColumn, nameColumn, typeColumn].forEach(variablesTable.addTableColumn)
        variablesTable.rowHeight = 22
        variablesTable.dataSource = self
        variablesTable.delegate = self
        variablesTable.usesAlternatingRowBackgroundColors = true
        variablesTable.setAccessibilityLabel("Variables to import")
        previewTable.rowHeight = 18
        previewTable.dataSource = self
        previewTable.delegate = self
        previewTable.usesAlternatingRowBackgroundColors = false
        previewTable.gridStyleMask = [.solidVerticalGridLineMask, .solidHorizontalGridLineMask]
        previewTable.gridColor = .separatorColor
        previewTable.columnAutoresizingStyle = .noColumnAutoresizing
        previewTable.allowsColumnSelection = false
        previewTable.setAccessibilityLabel("File preview")
        let left = titledPane("Variables", content: scrolling(variablesTable))
        let right = titledPane("Preview", content: scrolling(previewTable, horizontal: true))
        let split = NSSplitView()
        split.isVertical = true
        split.dividerStyle = .thin
        split.addArrangedSubview(left)
        split.addArrangedSubview(right)
        left.widthAnchor.constraint(greaterThanOrEqualToConstant: 200).isActive = true
        status.font = .systemFont(ofSize: 11)
        status.textColor = .secondaryLabelColor
        status.lineBreakMode = .byTruncatingTail
        let legend = legendView()
        let footer = NSStackView(views: [status, NSView(), legend])
        footer.orientation = .horizontal
        footer.edgeInsets = NSEdgeInsets(top: 4, left: 10, bottom: 5, right: 10)
        let divider = NSBox()
        divider.boxType = .separator
        [stripBackground, divider, split, footer].forEach {
            content.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            stripBackground.topAnchor.constraint(equalTo: content.topAnchor),
            stripBackground.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            stripBackground.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            divider.topAnchor.constraint(equalTo: stripBackground.bottomAnchor),
            divider.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            divider.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            split.topAnchor.constraint(equalTo: divider.bottomAnchor),
            split.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            split.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            split.bottomAnchor.constraint(equalTo: footer.topAnchor),
            footer.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            footer.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            footer.bottomAnchor.constraint(equalTo: content.bottomAnchor)
        ])
        DispatchQueue.main.async { split.setPosition(270, ofDividerAt: 0) }
    }

    private func legendView() -> NSView {
        func swatch(_ color: NSColor, _ text: String) -> NSView {
            let box = NSView()
            box.wantsLayer = true
            box.layer?.backgroundColor = color.cgColor
            box.layer?.cornerRadius = 2
            box.translatesAutoresizingMaskIntoConstraints = false
            box.widthAnchor.constraint(equalToConstant: 10).isActive = true
            box.heightAnchor.constraint(equalToConstant: 10).isActive = true
            let label = NSTextField(labelWithString: text)
            label.font = .systemFont(ofSize: 10)
            label.textColor = .secondaryLabelColor
            let stack = NSStackView(views: [box, label])
            stack.spacing = 4
            return stack
        }
        let stack = NSStackView(views: [swatch(Self.headerColor, "Variable names"),
                                        swatch(Self.invalidColor, "Unimportable"),
                                        swatch(NSColor.tertiaryLabelColor.withAlphaComponent(0.25), "Not imported")])
        stack.spacing = 12
        return stack
    }

    private static let headerColor = NSColor.controlAccentColor.withAlphaComponent(0.22)
    private static let invalidColor = NSColor.systemRed.withAlphaComponent(0.25)

    private static func defaultName(for url: URL) -> String {
        var name = url.deletingPathExtension().lastPathComponent
            .replacingOccurrences(of: "[^A-Za-z0-9_]", with: "_", options: .regularExpression)
        if name.isEmpty { name = "data" }
        if let first = name.first, first.isNumber { name = "x" + name }
        return name
    }

    // MARK: - Options

    private func currentOptions() -> [String: Any] {
        var options: [String: Any] = [:]
        if kind == "text" {
            let index = max(0, delimiter.indexOfSelectedItem)
            let value = Self.delimiters[index].1
            options["delimiter"] = value.isEmpty ? (customDelimiter.stringValue.isEmpty ? "auto" : customDelimiter.stringValue) : value
        } else if let title = sheet.titleOfSelectedItem {
            options["sheet"] = title
        }
        options["decimal"] = decimal.indexOfSelectedItem == 1 ? "," : "."
        options["thousands"] = ["", ".", ",", "'", " "][max(0, thousands.indexOfSelectedItem)]
        options["names_line"] = Int(namesField.stringValue) ?? 0
        options["data_start"] = max(1, Int(startField.stringValue) ?? dataStart)
        if let end = Int(endField.stringValue), end > 0 { options["data_end"] = end }
        options["missing"] = missing.indexOfSelectedItem == 1 ? "omitrow" : "fill"
        if columnsEdited {
            options["columns"] = columns.map { ["name": $0.name, "type": $0.type, "selected": $0.selected] }
        }
        return options
    }

    private var firstLoad = true

    private func refresh(immediately: Bool = false) {
        pending?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.loadPreview() }
        pending = work
        DispatchQueue.main.asyncAfter(deadline: .now() + (immediately ? 0 : 0.25), execute: work)
    }

    private func loadPreview() {
        generation += 1
        let current = generation
        status.stringValue = "Reading \(url.lastPathComponent)…"
        let options: [String: Any]? = firstLoad ? nil : currentOptions()
        var params: [String: Any] = ["path": url.path]
        if let options { params["options"] = options }
        request("import_preview", params) { [weak self] result in
            guard let self, current == self.generation else { return }
            switch result {
            case let .success(values): self.apply(values)
            case let .failure(error):
                self.status.stringValue = error.localizedDescription
                self.status.textColor = .systemRed
            }
        }
    }

    private func apply(_ values: [String: Any]) {
        status.textColor = .secondaryLabelColor
        kind = values["kind"] as? String ?? "text"
        types = values["types"] as? [String] ?? types
        sheets = values["sheets"] as? [String] ?? []
        namesLine = values["names_line"] as? Int ?? 0
        dataStart = values["data_start"] as? Int ?? 1
        dataEnd = values["data_end"] as? Int
        totalRows = values["rows"] as? Int ?? 0
        encoding = values["encoding"] as? String ?? ""
        rows = values["preview"] as? [[String]] ?? []
        invalid = Set((values["invalid"] as? [[Int]]) ?? [])
        columns = (values["columns"] as? [[String: Any]] ?? []).map {
            Column(name: $0["name"] as? String ?? "", type: $0["type"] as? String ?? "double",
                   selected: $0["selected"] as? Bool ?? true)
        }
        // Reflect the detected options in the controls.
        sheetGroup?.isHidden = kind != "spreadsheet"
        delimiter.superview?.isHidden = kind == "spreadsheet"
        if kind == "spreadsheet" {
            sheet.removeAllItems()
            sheet.addItems(withTitles: sheets)
            if let current = values["sheet"] as? String { sheet.selectItem(withTitle: current) }
        } else if let value = values["delimiter"] as? String {
            if let index = Self.delimiters.firstIndex(where: { $0.1 == value && !$0.1.isEmpty }) {
                delimiter.selectItem(at: index)
                customDelimiter.isHidden = true
            } else {
                delimiter.selectItem(at: Self.delimiters.count - 1)
                customDelimiter.isHidden = false
                customDelimiter.stringValue = value
            }
        }
        decimal.selectItem(at: (values["decimal"] as? String) == "," ? 1 : 0)
        let thousandsValue = values["thousands"] as? String ?? ""
        thousands.selectItem(at: ["", ".", ",", "'", " "].firstIndex(of: thousandsValue) ?? 0)
        namesField.stringValue = namesLine > 0 ? String(namesLine) : ""
        startField.stringValue = String(dataStart)
        endField.stringValue = dataEnd.map(String.init) ?? ""
        missing.selectItem(at: (values["missing"] as? String) == "omitrow" ? 1 : 0)
        firstLoad = false
        rebuildPreviewColumns()
        variablesTable.reloadData()
        previewTable.reloadData()
        let dataCount = max(0, (dataEnd ?? totalRows) - dataStart + 1)
        var parts = ["\(totalRows) rows in file", "\(dataCount) data rows",
                     "\(columns.filter(\.selected).count) of \(columns.count) variables selected"]
        if kind == "text" && !encoding.isEmpty { parts.append(encoding.uppercased()) }
        if !invalid.isEmpty { parts.append("\(invalid.count) unimportable cells") }
        if rows.count < totalRows { parts.append("preview shows the first \(rows.count) rows") }
        status.stringValue = parts.joined(separator: " · ")
    }

    private func rebuildPreviewColumns() {
        let width = max(columns.count, rows.map(\.count).max() ?? 0)
        while previewTable.tableColumns.count > width + 1 {
            previewTable.removeTableColumn(previewTable.tableColumns.last!)
        }
        if previewTable.tableColumns.isEmpty {
            let number = NSTableColumn(identifier: .init("row"))
            number.title = "#"
            number.width = 40
            previewTable.addTableColumn(number)
        }
        while previewTable.tableColumns.count < width + 1 {
            let index = previewTable.tableColumns.count - 1
            let column = NSTableColumn(identifier: .init("c\(index)"))
            column.width = 110
            column.minWidth = 40
            previewTable.addTableColumn(column)
        }
        for index in 0..<width {
            let column = previewTable.tableColumns[index + 1]
            let name = index < columns.count ? columns[index].name : "Var\(index + 1)"
            let type = index < columns.count ? columns[index].type : ""
            column.title = type.isEmpty ? name : "\(name)  ·  \(type)"
            column.headerToolTip = "Variable \(name) of type \(type)"
        }
    }

    @objc private func optionChanged(_ sender: Any?) {
        if let popup = sender as? NSPopUpButton, popup == delimiter {
            customDelimiter.isHidden = Self.delimiters[delimiter.indexOfSelectedItem].1 != ""
            if !customDelimiter.isHidden {
                window?.makeFirstResponder(customDelimiter)
                return
            }
        }
        // Layout changes re-detect names and types; row changes keep the user's choices.
        let structural = [delimiter, customDelimiter, decimal, thousands, sheet, namesField] as [NSView]
        if let view = sender as? NSView, structural.contains(view) { columnsEdited = false }
        refresh()
    }

    func controlTextDidEndEditing(_ notification: Notification) {
        guard let field = notification.object as? NSTextField else { return }
        if field == variableName { return }
        if [namesField, startField, endField, customDelimiter].contains(field) {
            optionChanged(field)
            return
        }
        // A variable name edited in the variables table.
        let row = variablesTable.row(for: field)
        guard columns.indices.contains(row) else { return }
        let name = field.stringValue.trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty, name != columns[row].name else {
            field.stringValue = columns[row].name
            return
        }
        columns[row].name = name
        columnsEdited = true
        refresh()
    }

    @objc private func outputChanged() {
        variableName.isEnabled = Self.outputs[output.indexOfSelectedItem].1 != "columns"
    }

    @objc private func toggleColumn(_ sender: NSButton) {
        let row = variablesTable.row(for: sender)
        guard columns.indices.contains(row) else { return }
        columns[row].selected = sender.state == .on
        columnsEdited = true
        previewTable.reloadData()
        refresh()
    }

    @objc private func changeType(_ sender: NSPopUpButton) {
        let row = variablesTable.row(for: sender)
        guard columns.indices.contains(row), let title = sender.titleOfSelectedItem else { return }
        columns[row].type = title
        columnsEdited = true
        refresh()
    }

    // MARK: - Actions

    private func generate(kind codeKind: String, function: String = "importfile",
                          completion: @escaping (String) -> Void) {
        let outputType = Self.outputs[max(0, output.indexOfSelectedItem)].1
        var options = currentOptions()
        options["columns"] = columns.map { ["name": $0.name, "type": $0.type, "selected": $0.selected] }
        let params: [String: Any] = ["path": url.path, "options": options, "output": outputType,
                                     "name": variableName.stringValue, "kind": codeKind, "function": function]
        request("import_code", params) { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(values):
                if let source = values["source"] as? String { completion(source) }
            case let .failure(error):
                self.showError(error.localizedDescription)
            }
        }
    }

    @objc private func importSelection() {
        window?.makeFirstResponder(nil)
        generate(kind: "script") { [weak self] source in
            guard let self else { return }
            self.onImport(source)
            let target = Self.outputs[self.output.indexOfSelectedItem].1 == "columns"
                ? self.columns.filter(\.selected).map(\.name).joined(separator: ", ")
                : self.variableName.stringValue
            self.status.stringValue = "Imported \(target) into the workspace."
        }
    }

    @objc private func showGenerateMenu(_ sender: NSButton) {
        let menu = NSMenu()
        let script = NSMenuItem(title: "Generate Script", action: #selector(generateScript), keyEquivalent: "")
        script.target = self
        let function = NSMenuItem(title: "Generate Function…", action: #selector(generateFunction), keyEquivalent: "")
        function.target = self
        menu.addItem(script)
        menu.addItem(function)
        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: sender.bounds.height + 4), in: sender)
    }

    @objc private func generateScript() {
        window?.makeFirstResponder(nil)
        generate(kind: "script") { [weak self] source in self?.onScript(source) }
    }

    @objc private func generateFunction() {
        guard let window else { return }
        window.makeFirstResponder(nil)
        let alert = NSAlert()
        alert.messageText = "Generate Import Function"
        alert.informativeText = "The function reads other files with the same layout as \(url.lastPathComponent). Save it as a .py file of the same name in the active folder or on the search path."
        alert.addButton(withTitle: "Generate")
        alert.addButton(withTitle: "Cancel")
        let field = NSTextField(string: "import" + Self.defaultName(for: url).lowercased())
        field.frame = NSRect(x: 0, y: 0, width: 260, height: 24)
        field.placeholderString = "Function name"
        alert.accessoryView = field
        alert.window.initialFirstResponder = field
        alert.beginSheetModal(for: window) { [weak self] response in
            guard let self, response == .alertFirstButtonReturn else { return }
            let name = field.stringValue.trimmingCharacters(in: .whitespaces)
            self.generate(kind: "function", function: name) { [weak self] source in
                self?.onFunction(name, source)
            }
        }
    }

    private func showError(_ message: String) {
        guard let window else { return }
        let alert = NSAlert()
        alert.messageText = "Import failed"
        alert.informativeText = message
        alert.beginSheetModal(for: window)
    }

    func windowWillClose(_ notification: Notification) {
        pending?.cancel()
        onClose()
    }

    // MARK: - Tables

    func numberOfRows(in tableView: NSTableView) -> Int {
        tableView == variablesTable ? columns.count : rows.count
    }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        guard let identifier = tableColumn?.identifier.rawValue else { return nil }
        if tableView == variablesTable {
            let column = columns[row]
            switch identifier {
            case "selected":
                let box = NSButton(checkboxWithTitle: "", target: self, action: #selector(toggleColumn(_:)))
                box.state = column.selected ? .on : .off
                return box
            case "name":
                let field = NSTextField(string: column.name)
                field.isBordered = false
                field.drawsBackground = false
                field.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
                field.delegate = self
                field.textColor = column.selected ? .labelColor : .tertiaryLabelColor
                return field
            default:
                let popup = NSPopUpButton()
                popup.addItems(withTitles: types)
                popup.selectItem(withTitle: column.type)
                popup.controlSize = .small
                popup.font = .systemFont(ofSize: 11)
                popup.isBordered = false
                popup.target = self
                popup.action = #selector(changeType(_:))
                popup.isEnabled = column.selected
                return popup
            }
        }
        let line = row + 1
        let isHeader = line == namesLine
        let isData = line >= dataStart && (dataEnd == nil || line <= dataEnd!)
        let cell = PreviewCell()
        if identifier == "row" {
            cell.text.stringValue = String(line)
            cell.text.alignment = .right
            cell.text.textColor = .secondaryLabelColor
            cell.text.font = .monospacedDigitSystemFont(ofSize: 10, weight: .regular)
            return cell
        }
        let index = Int(identifier.dropFirst()) ?? 0
        let values = rows[row]
        cell.text.stringValue = index < values.count ? values[index] : ""
        let selected = index < columns.count ? columns[index].selected : false
        if isHeader {
            cell.fill = Self.headerColor
            cell.text.font = .systemFont(ofSize: 11, weight: .semibold)
        } else if !isData || !selected {
            cell.fill = NSColor.tertiaryLabelColor.withAlphaComponent(0.12)
            cell.text.textColor = .tertiaryLabelColor
        } else if invalid.contains([row, index]) {
            cell.fill = Self.invalidColor
        }
        return cell
    }

    func tableView(_ tableView: NSTableView, shouldSelectRow row: Int) -> Bool { tableView == variablesTable }
}

/// A preview cell with a colored background for header, excluded and invalid cells.
private final class PreviewCell: NSTableCellView {
    let text = NSTextField(labelWithString: "")
    var fill: NSColor? { didSet { needsDisplay = true } }

    init() {
        super.init(frame: .zero)
        text.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        text.lineBreakMode = .byTruncatingTail
        text.translatesAutoresizingMaskIntoConstraints = false
        addSubview(text)
        NSLayoutConstraint.activate([
            text.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 4),
            text.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -4),
            text.centerYAnchor.constraint(equalTo: centerYAnchor)
        ])
    }

    required init?(coder: NSCoder) { nil }

    override func draw(_ dirtyRect: NSRect) {
        if let fill {
            fill.setFill()
            bounds.fill()
        }
        super.draw(dirtyRect)
    }
}
