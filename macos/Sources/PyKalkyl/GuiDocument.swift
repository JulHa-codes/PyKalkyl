import AppKit

extension NSPasteboard.PasteboardType {
    /// Widget type dragged from the GUI builder palette onto the form.
    static let guiWidgetType = NSPasteboard.PasteboardType("org.pykalkyl.gui-widget-type")
    /// Copied widgets as layout JSON.
    static let guiFragment = NSPasteboard.PasteboardType("org.pykalkyl.gui-fragment")
}

/// One property of a widget type (`gui_library`).
struct GuiPropertySpec {
    let name: String
    let kind: String  // text, number, bool, list, choice
    let defaultValue: String
    let label: String
    let choices: [String]
}

struct GuiEventSpec {
    let name: String
    let kind: String  // command or bind
    let label: String
}

struct GuiWidgetSpec {
    let type: String
    let label: String
    let category: String
    let prefix: String
    let size: CGSize
    let container: Bool
    /// Content area inset of a container: left, top, right, bottom.
    let inset: NSEdgeInsets
    let props: [GuiPropertySpec]
    let events: [GuiEventSpec]
}

/// Widget catalogue sent by the worker (`gui_library`).
struct GuiLibrary {
    let widgets: [GuiWidgetSpec]
    let windowEvents: [GuiEventSpec]

    static let empty = GuiLibrary(widgets: [], windowEvents: [])

    var categories: [String] {
        var seen: [String] = []
        for widget in widgets where !seen.contains(widget.category) { seen.append(widget.category) }
        return seen
    }

    func spec(_ type: String) -> GuiWidgetSpec? { widgets.first { $0.type == type } }

    init(widgets: [GuiWidgetSpec], windowEvents: [GuiEventSpec]) {
        self.widgets = widgets
        self.windowEvents = windowEvents
    }

    init?(result: [String: Any]) {
        guard let entries = result["widgets"] as? [[String: Any]] else { return nil }
        func events(_ value: Any?) -> [GuiEventSpec] {
            (value as? [[String: Any]] ?? []).compactMap { event in
                guard let name = event["name"] as? String else { return nil }
                return GuiEventSpec(name: name, kind: event["kind"] as? String ?? "command",
                                    label: event["label"] as? String ?? name)
            }
        }
        widgets = entries.compactMap { entry in
            guard let type = entry["type"] as? String else { return nil }
            let size = (entry["size"] as? [NSNumber])?.map { CGFloat(truncating: $0) } ?? [80, 24]
            let inset = (entry["inset"] as? [NSNumber])?.map { CGFloat(truncating: $0) } ?? [0, 0, 0, 0]
            let props: [GuiPropertySpec] = (entry["props"] as? [[String: Any]] ?? []).compactMap { prop in
                guard let name = prop["name"] as? String else { return nil }
                return GuiPropertySpec(name: name, kind: prop["kind"] as? String ?? "text",
                                       defaultValue: GuiForm.text(prop["default"]),
                                       label: prop["label"] as? String ?? name,
                                       choices: prop["choices"] as? [String] ?? [])
            }
            return GuiWidgetSpec(
                type: type, label: entry["label"] as? String ?? type, category: entry["category"] as? String ?? "Other",
                prefix: entry["prefix"] as? String ?? "w", size: CGSize(width: size.first ?? 80, height: size.last ?? 24),
                container: entry["container"] as? Bool ?? false,
                inset: NSEdgeInsets(top: inset.count > 1 ? inset[1] : 0, left: inset.first ?? 0,
                                    bottom: inset.count > 3 ? inset[3] : 0, right: inset.count > 2 ? inset[2] : 0),
                props: props, events: events(entry["events"]))
        }
        windowEvents = events(result["window_events"])
    }
}

/// A widget on the form. `uid` is stable while the builder is open, so renames
/// can be told apart from deletions; it is not saved.
struct GuiWidget: Equatable {
    var uid: Int
    var name: String
    var type: String
    var frame: CGRect
    var anchors: String
    var props: [String: String]
    var events: [String: String]
    var parent: Int?
    var page: Int
}

/// The window described by a builder script's layout block.
struct GuiForm: Equatable {
    var className = "App"
    var title = "App"
    var width: CGFloat = 480
    var height: CGFloat = 320
    var resizable = true
    var events: [String: String] = ["start": "setup"]
    var widgets: [GuiWidget] = []
    private(set) var nextUID = 1

    static func text(_ value: Any?) -> String {
        switch value {
        case let bool as Bool: return bool ? "true" : "false"
        case let number as NSNumber:
            if CFGetTypeID(number) == CFBooleanGetTypeID() { return number.boolValue ? "true" : "false" }
            let double = number.doubleValue
            return double.rounded() == double && abs(double) < 1e15 ? String(Int(double)) : String(double)
        case let string as String: return string
        case nil: return ""
        default: return "\(value!)"
        }
    }

    static func isIdentifier(_ name: String) -> Bool {
        name.range(of: "^[A-Za-z_][A-Za-z0-9_]*$", options: .regularExpression) != nil
    }

    init() {}

    /// Reads the `layout` object of `gui_parse` / `gui_generate`.
    init(layout: [String: Any]) {
        className = layout["class"] as? String ?? "App"
        title = layout["title"] as? String ?? className
        width = CGFloat((layout["width"] as? NSNumber)?.doubleValue ?? 480)
        height = CGFloat((layout["height"] as? NSNumber)?.doubleValue ?? 320)
        resizable = layout["resizable"] as? Bool ?? true
        events = (layout["events"] as? [String: Any] ?? [:]).compactMapValues { $0 as? String }
        let entries = layout["widgets"] as? [[String: Any]] ?? []
        var uids: [String: Int] = [:]
        for entry in entries {
            guard let name = entry["name"] as? String else { continue }
            uids[name] = nextUID
            nextUID += 1
        }
        widgets = entries.compactMap { entry in
            guard let name = entry["name"] as? String, let type = entry["type"] as? String,
                  let uid = uids[name] else { return nil }
            func number(_ key: String) -> CGFloat { CGFloat((entry[key] as? NSNumber)?.doubleValue ?? 0) }
            return GuiWidget(
                uid: uid, name: name, type: type,
                frame: CGRect(x: number("x"), y: number("y"), width: number("width"), height: number("height")),
                anchors: entry["anchors"] as? String ?? "LT",
                props: (entry["props"] as? [String: Any] ?? [:]).mapValues { Self.text($0) },
                events: (entry["events"] as? [String: Any] ?? [:]).compactMapValues { $0 as? String },
                parent: (entry["parent"] as? String).flatMap { uids[$0] },
                page: (entry["page"] as? NSNumber)?.intValue ?? 0)
        }
    }

    /// The layout object sent to `gui_generate`.
    var layout: [String: Any] {
        let names = Dictionary(uniqueKeysWithValues: widgets.map { ($0.uid, $0.name) })
        return [
            "version": 1, "class": className, "title": title, "width": Int(width.rounded()),
            "height": Int(height.rounded()), "resizable": resizable, "events": events.filter { !$0.value.isEmpty },
            "widgets": widgets.map { widget -> [String: Any] in
                var entry: [String: Any] = [
                    "name": widget.name, "type": widget.type,
                    "x": Int(widget.frame.minX.rounded()), "y": Int(widget.frame.minY.rounded()),
                    "width": Int(widget.frame.width.rounded()), "height": Int(widget.frame.height.rounded()),
                    "anchors": widget.anchors, "props": widget.props,
                    "events": widget.events.filter { !$0.value.isEmpty },
                ]
                if let parent = widget.parent, let name = names[parent] {
                    entry["parent"] = name
                    entry["page"] = widget.page
                }
                return entry
            },
        ]
    }

    mutating func makeUID() -> Int {
        defer { nextUID += 1 }
        return nextUID
    }

    func widget(_ uid: Int) -> GuiWidget? { widgets.first { $0.uid == uid } }
    func index(_ uid: Int) -> Int? { widgets.firstIndex { $0.uid == uid } }
    func children(of uid: Int?) -> [GuiWidget] { widgets.filter { $0.parent == uid } }

    /// `uid` and everything placed inside it.
    func subtree(_ uid: Int) -> Set<Int> {
        var result: Set<Int> = [uid]
        var changed = true
        while changed {
            changed = false
            for widget in widgets where widget.parent.map(result.contains) == true && !result.contains(widget.uid) {
                result.insert(widget.uid)
                changed = true
            }
        }
        return result
    }

    /// Every name the generated code uses (widgets, derived attributes, callbacks).
    var usedNames: Set<String> {
        var names = Set(widgets.map(\.name))
        names.formUnion(widgets.flatMap { $0.events.values })
        names.formUnion(events.values)
        return names
    }

    func uniqueName(prefix: String) -> String {
        let used = usedNames
        var index = 1
        while used.contains("\(prefix)\(index)") || used.contains("\(prefix)\(index)_var") { index += 1 }
        return "\(prefix)\(index)"
    }

    /// Renames since `old`, matched by widget uid and event: what `gui_generate` needs to fix user code.
    func renames(since old: GuiForm) -> [String: Any] {
        var widgetRenames: [String: String] = [:]
        var callbackRenames: [String: String] = [:]
        let oldCallbacks = Set(old.widgets.flatMap { $0.events.values }).union(old.events.values)
        let newCallbacks = Set(widgets.flatMap { $0.events.values }).union(events.values)
        func callback(_ before: String?, _ after: String?) {
            guard let before, let after, !before.isEmpty, !after.isEmpty, before != after,
                  !newCallbacks.contains(before), !oldCallbacks.contains(after) else { return }
            callbackRenames[before] = after
        }
        for widget in widgets {
            guard let previous = old.widget(widget.uid) else { continue }
            if previous.name != widget.name { widgetRenames[previous.name] = widget.name }
            for (event, name) in widget.events { callback(previous.events[event], name) }
        }
        for (event, name) in events { callback(old.events[event], name) }
        return ["widgets": widgetRenames, "callbacks": callbackRenames]
    }
}

extension EditorTab {
    /// Replaces the text with `text`, changing only the lines that differ so that
    /// breakpoints, the selection and the undo history stay meaningful.
    func replaceText(with text: String) {
        let old = textView.string
        guard old != text else { return }
        // Lines keep their terminators, so joining a slice reproduces the text exactly.
        func lines(_ string: String) -> [String] {
            var result: [String] = []
            var current = ""
            for character in string {
                current.append(character)
                if character == "\n" || character == "\r\n" {
                    result.append(current)
                    current = ""
                }
            }
            if !current.isEmpty { result.append(current) }
            return result
        }
        let oldLines = lines(old)
        let newLines = lines(text)
        var removed = Set<Int>()
        var inserted: [Int: String] = [:]
        for change in newLines.difference(from: oldLines) {
            switch change {
            case let .remove(offset, _, _): removed.insert(offset)
            case let .insert(offset, element, _): inserted[offset] = element
            }
        }
        // Contiguous runs of removed old lines and inserted new lines form one hunk each.
        var hunks: [(range: Range<Int>, text: String)] = []
        var oldIndex = 0
        var newIndex = 0
        while oldIndex < oldLines.count || newIndex < newLines.count {
            let start = oldIndex
            var replacement = ""
            while oldIndex < oldLines.count && removed.contains(oldIndex) { oldIndex += 1 }
            while newIndex < newLines.count, let line = inserted[newIndex] {
                replacement += line
                newIndex += 1
            }
            if start != oldIndex || !replacement.isEmpty {
                hunks.append((start..<oldIndex, replacement))
            } else {
                oldIndex += 1
                newIndex += 1
            }
        }
        var starts = [0]
        for line in oldLines { starts.append(starts.last! + (line as NSString).length) }
        let undo = textView.undoManager
        undo?.beginUndoGrouping()
        for hunk in hunks.reversed() {
            let lower = starts[min(hunk.range.lowerBound, oldLines.count)]
            let upper = starts[min(hunk.range.upperBound, oldLines.count)]
            replace(NSRange(location: lower, length: upper - lower), with: hunk.text)
        }
        if textView.string != text {
            replace(NSRange(location: 0, length: (textView.string as NSString).length), with: text)
        }
        undo?.endUndoGrouping()
        undo?.setActionName("GUI Builder Change")
    }

    private func replace(_ range: NSRange, with text: String) {
        guard textView.shouldChangeText(in: range, replacementString: text) else { return }
        textView.textStorage?.replaceCharacters(in: range, with: text)
        textView.didChangeText()
    }

    /// Selects the definition of method `name` and scrolls it into view; false when it is missing.
    @discardableResult
    func revealDefinition(_ name: String) -> Bool {
        let text = textView.string as NSString
        let pattern = "^[ \\t]*def[ \\t]+\(NSRegularExpression.escapedPattern(for: name))[ \\t]*\\("
        guard let expression = try? NSRegularExpression(pattern: pattern, options: [.anchorsMatchLines]),
              let match = expression.firstMatch(in: text as String, range: NSRange(location: 0, length: text.length))
        else { return false }
        // Put the cursor on the first line of the body.
        let lineEnd = text.lineRange(for: match.range).upperBound
        var target = NSRange(location: min(lineEnd, text.length), length: 0)
        let body = text.lineRange(for: target)
        if body.location < text.length {
            let line = text.substring(with: body)
            let indent = line.prefix { $0 == " " || $0 == "\t" }.utf16.count
            target = NSRange(location: body.location + indent, length: max(0, line.trimmingCharacters(in: .newlines).utf16.count - indent))
        }
        textView.setSelectedRange(target)
        textView.scrollRangeToVisible(target)
        return true
    }
}
