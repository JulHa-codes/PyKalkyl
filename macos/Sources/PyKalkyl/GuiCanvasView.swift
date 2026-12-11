import AppKit

protocol GuiCanvasDelegate: AnyObject {
    var library: GuiLibrary { get }
    var form: GuiForm { get }
    /// Live update during a gesture: redraw and refresh the inspector, no undo entry, no script update.
    func canvasPreview(_ form: GuiForm)
    /// A finished change: undo entry from `before` and a script update.
    func canvasCommit(_ form: GuiForm, before: GuiForm, action: String)
    func canvasInsert(type: String, at point: CGPoint)
    func canvasSelectionChanged()
    /// Double-click: connect and show the widget's main callback.
    func canvasOpen(_ uid: Int)
}

/// Form editor of the GUI builder: the window with its widgets, drawn like the
/// running tkinter/ttk window. Coordinates are flipped (origin top left).
final class GuiCanvasView: NSView, NSMenuItemValidation {
    weak var delegate: GuiCanvasDelegate?
    private(set) var selection: Set<Int> = []
    /// Page shown for each Tabs widget.
    var pages: [Int: Int] = [:]
    var pasteboard = NSPasteboard.general
    let grid: CGFloat = 8
    /// Top left corner of the window frame (title bar) on the canvas.
    let windowOrigin = CGPoint(x: 28, y: 28)
    let titleBarHeight: CGFloat = 28

    private enum Drag {
        case none
        case move(start: CGPoint, before: GuiForm, origins: [Int: CGRect], moved: Bool)
        case resize(uid: Int, handle: Int, start: CGPoint, before: GuiForm, frame: CGRect)
        case resizeWindow(start: CGPoint, before: GuiForm, size: CGSize)
        case band(start: CGPoint, current: CGPoint, base: Set<Int>)
    }
    private var drag = Drag.none
    private var guides: [(CGPoint, CGPoint)] = []
    private var dropHighlight: Int?? = nil

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override init(frame: NSRect) {
        super.init(frame: frame)
        registerForDraggedTypes([.guiWidgetType])
        setAccessibilityRole(.layoutArea)
        setAccessibilityLabel("Window layout")
    }

    required init?(coder: NSCoder) { nil }

    private var form: GuiForm { delegate?.form ?? GuiForm() }
    private var library: GuiLibrary { delegate?.library ?? .empty }

    // MARK: Geometry

    var contentOrigin: CGPoint { CGPoint(x: windowOrigin.x, y: windowOrigin.y + titleBarHeight) }

    var windowContentRect: CGRect {
        CGRect(origin: contentOrigin, size: CGSize(width: form.width, height: form.height))
    }

    func updateSize() {
        guard let scroll = enclosingScrollView else { return }
        let visible = scroll.contentSize
        let width = max(visible.width, windowContentRect.maxX + 80)
        let height = max(visible.height, windowContentRect.maxY + 80)
        if frame.size != CGSize(width: width, height: height) { setFrameSize(CGSize(width: width, height: height)) }
        needsDisplay = true
    }

    /// Absolute origin of the content area of a container (nil: the window).
    func origin(of container: Int?) -> CGPoint {
        guard let container, let widget = form.widget(container) else { return contentOrigin }
        let frame = absoluteFrame(widget)
        let inset = library.spec(widget.type)?.inset ?? NSEdgeInsets()
        return CGPoint(x: frame.minX + inset.left, y: frame.minY + inset.top)
    }

    func contentRect(of container: Int?) -> CGRect {
        guard let container, let widget = form.widget(container) else { return windowContentRect }
        let frame = absoluteFrame(widget)
        let inset = library.spec(widget.type)?.inset ?? NSEdgeInsets()
        return CGRect(x: frame.minX + inset.left, y: frame.minY + inset.top,
                      width: max(1, frame.width - inset.left - inset.right),
                      height: max(1, frame.height - inset.top - inset.bottom))
    }

    func absoluteFrame(_ widget: GuiWidget) -> CGRect {
        widget.frame.offsetBy(dx: origin(of: widget.parent).x, dy: origin(of: widget.parent).y)
    }

    /// Whether every Tabs ancestor shows the widget's page.
    func isVisible(_ widget: GuiWidget) -> Bool {
        var current = widget
        while let parent = current.parent, let container = form.widget(parent) {
            if container.type == "Tabs" && (pages[parent] ?? 0) != current.page { return false }
            current = container
        }
        return true
    }

    /// Widgets with containers before their children, in stacking order.
    var ordered: [GuiWidget] {
        var result: [GuiWidget] = []
        func visit(_ parent: Int?) {
            for widget in form.widgets where widget.parent == parent {
                result.append(widget)
                visit(widget.uid)
            }
        }
        visit(nil)
        return result
    }

    private func widget(at point: CGPoint) -> GuiWidget? {
        ordered.reversed().first { isVisible($0) && absoluteFrame($0).insetBy(dx: -2, dy: -2).contains(point) }
    }

    /// Deepest visible container whose content area contains `point`, skipping `excluded` widgets.
    func container(at point: CGPoint, excluding excluded: Set<Int> = []) -> Int? {
        ordered.reversed().first { widget in
            library.spec(widget.type)?.container == true && !excluded.contains(widget.uid) && isVisible(widget)
                && contentRect(of: widget.uid).contains(point)
        }?.uid
    }

    private func snap(_ value: CGFloat, enabled: Bool = true) -> CGFloat {
        enabled ? (value / grid).rounded() * grid : value.rounded()
    }

    private func handleRects(_ rect: CGRect) -> [CGRect] {
        let size: CGFloat = 7
        let xs = [rect.minX, rect.midX, rect.maxX]
        let ys = [rect.minY, rect.midY, rect.maxY]
        // 0 top left, 1 top, 2 top right, 3 right, 4 bottom right, 5 bottom, 6 bottom left, 7 left
        let points = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[2], ys[0]), (xs[2], ys[1]),
                      (xs[2], ys[2]), (xs[1], ys[2]), (xs[0], ys[2]), (xs[0], ys[1])]
        return points.map { CGRect(x: $0.0 - size / 2, y: $0.1 - size / 2, width: size, height: size) }
    }

    private var windowHandle: CGRect {
        let rect = windowContentRect
        return CGRect(x: rect.maxX - 6, y: rect.maxY - 6, width: 12, height: 12)
    }

    func tabRects(_ widget: GuiWidget, in rect: CGRect) -> [CGRect] {
        let names = Self.items(widget.props["pages"] ?? "")
        let font = NSFont.systemFont(ofSize: 11)
        let widths = names.map { ($0 as NSString).size(withAttributes: [.font: font]).width + 20 }
        var x = rect.midX - widths.reduce(0, +) / 2
        return widths.map { width in
            defer { x += width }
            return CGRect(x: x, y: rect.minY + 4, width: width, height: 22)
        }
    }

    static func items(_ text: String) -> [String] {
        text.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    // MARK: Selection

    func select(_ uids: Set<Int>) {
        let valid = uids.filter { form.widget($0) != nil }
        guard valid != selection else { return }
        selection = valid
        // Show the page that contains a selected widget.
        for uid in valid {
            var current = form.widget(uid)
            while let widget = current, let parent = widget.parent, let container = form.widget(parent) {
                if container.type == "Tabs" { pages[parent] = widget.page }
                current = container
            }
        }
        needsDisplay = true
        delegate?.canvasSelectionChanged()
    }

    /// Selected widgets without those inside another selected container.
    var topSelection: [Int] {
        selection.filter { uid in
            var parent = form.widget(uid)?.parent
            while let current = parent {
                if selection.contains(current) { return false }
                parent = form.widget(current)?.parent
            }
            return true
        }.sorted { (form.index($0) ?? 0) < (form.index($1) ?? 0) }
    }

    // MARK: Mouse

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let point = convert(event.locationInWindow, from: nil)
        let shift = event.modifierFlags.contains(.shift) || event.modifierFlags.contains(.command)
        if event.clickCount == 2, let hit = widget(at: point) {
            delegate?.canvasOpen(hit.uid)
            return
        }
        if selection.count == 1, let uid = selection.first, let widget = form.widget(uid), isVisible(widget),
           let handle = handleRects(absoluteFrame(widget)).firstIndex(where: { $0.insetBy(dx: -3, dy: -3).contains(point) }) {
            drag = .resize(uid: uid, handle: handle, start: point, before: form, frame: widget.frame)
            return
        }
        if windowHandle.insetBy(dx: -4, dy: -4).contains(point) {
            drag = .resizeWindow(start: point, before: form, size: CGSize(width: form.width, height: form.height))
            return
        }
        guard let hit = widget(at: point) else {
            if !shift { select([]) }
            drag = .band(start: point, current: point, base: shift ? selection : [])
            return
        }
        if hit.type == "Tabs", let index = tabRects(hit, in: absoluteFrame(hit)).firstIndex(where: { $0.contains(point) }) {
            pages[hit.uid] = index
            needsDisplay = true
        }
        if shift {
            var next = selection
            if next.contains(hit.uid) { next.remove(hit.uid) } else { next.insert(hit.uid) }
            select(next)
        } else if !selection.contains(hit.uid) {
            select([hit.uid])
        }
        let origins = Dictionary(uniqueKeysWithValues: topSelection.compactMap { uid in
            form.widget(uid).map { (uid, absoluteFrame($0)) }
        })
        drag = .move(start: point, before: form, origins: origins, moved: false)
    }

    override func mouseDragged(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        let snapping = !event.modifierFlags.contains(.option)
        switch drag {
        case .none: break
        case let .move(start, before, origins, moved):
            var dx = point.x - start.x
            var dy = point.y - start.y
            guard moved || hypot(dx, dy) > 3 else { return }
            guides.removeAll()
            if let first = origins.values.first, origins.count >= 1 {
                // Snap the first widget's corner to the grid of its parent, then to aligned siblings.
                let bounds = origins.values.reduce(first) { $0.union($1) }
                let target = CGPoint(x: bounds.minX + dx, y: bounds.minY + dy)
                let parentOrigin = origin(of: before.widget(origins.keys.first!)?.parent)
                dx = snap(target.x - parentOrigin.x, enabled: snapping) + parentOrigin.x - bounds.minX
                dy = snap(target.y - parentOrigin.y, enabled: snapping) + parentOrigin.y - bounds.minY
                if snapping { (dx, dy) = align(bounds.offsetBy(dx: dx, dy: dy), dx: dx, dy: dy, moving: Set(origins.keys)) }
            }
            var next = before
            for (uid, frame) in origins {
                guard let index = next.index(uid) else { continue }
                let parentOrigin = origin(of: next.widgets[index].parent)
                next.widgets[index].frame.origin = CGPoint(x: frame.minX + dx - parentOrigin.x,
                                                           y: frame.minY + dy - parentOrigin.y)
            }
            let excluded = origins.keys.reduce(into: Set<Int>()) { $0.formUnion(before.subtree($1)) }
            dropHighlight = .some(container(at: point, excluding: excluded))
            drag = .move(start: start, before: before, origins: origins, moved: true)
            delegate?.canvasPreview(next)
        case let .resize(uid, handle, start, before, frame):
            guard let index = before.index(uid) else { return }
            var rect = frame
            let dx = point.x - start.x
            let dy = point.y - start.y
            if [0, 6, 7].contains(handle) { rect.origin.x = snap(frame.minX + dx, enabled: snapping); rect.size.width = frame.maxX - rect.minX }
            if [2, 3, 4].contains(handle) { rect.size.width = snap(frame.maxX + dx, enabled: snapping) - frame.minX }
            if [0, 1, 2].contains(handle) { rect.origin.y = snap(frame.minY + dy, enabled: snapping); rect.size.height = frame.maxY - rect.minY }
            if [4, 5, 6].contains(handle) { rect.size.height = snap(frame.maxY + dy, enabled: snapping) - frame.minY }
            rect.size.width = max(rect.width, 4)
            rect.size.height = max(rect.height, 2)
            var next = before
            next.widgets[index].frame = rect
            delegate?.canvasPreview(next)
        case let .resizeWindow(start, before, size):
            var next = before
            next.width = max(80, snap(size.width + point.x - start.x, enabled: snapping))
            next.height = max(60, snap(size.height + point.y - start.y, enabled: snapping))
            delegate?.canvasPreview(next)
            updateSize()
        case let .band(start, _, base):
            drag = .band(start: start, current: point, base: base)
            let band = rect(start, point)
            let hits = ordered.filter { isVisible($0) && absoluteFrame($0).intersects(band) }.map(\.uid)
            select(base.union(hits))
            needsDisplay = true
        }
    }

    override func mouseUp(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        defer {
            drag = .none
            guides.removeAll()
            dropHighlight = nil
            needsDisplay = true
        }
        switch drag {
        case let .move(_, before, origins, moved):
            guard moved else { return }
            var next = form
            let excluded = origins.keys.reduce(into: Set<Int>()) { $0.formUnion(before.subtree($1)) }
            let target = container(at: point, excluding: excluded)
            let targetOrigin = origin(of: target)
            let page = target.map { pages[$0] ?? 0 } ?? 0
            for uid in origins.keys {
                guard let index = next.index(uid) else { continue }
                let absolute = absoluteFrame(next.widgets[index])
                guard next.widgets[index].parent != target || (target != nil && next.widgets[index].page != page) else {
                    continue
                }
                next.widgets[index].parent = target
                next.widgets[index].page = page
                next.widgets[index].frame.origin = CGPoint(x: absolute.minX - targetOrigin.x,
                                                           y: absolute.minY - targetOrigin.y)
            }
            delegate?.canvasCommit(next, before: before, action: origins.count == 1 ? "Move Widget" : "Move Widgets")
        case let .resize(_, _, _, before, _):
            if form != before { delegate?.canvasCommit(form, before: before, action: "Resize Widget") }
        case let .resizeWindow(_, before, _):
            if form != before { delegate?.canvasCommit(form, before: before, action: "Resize Window") }
        default: break
        }
    }

    /// Snaps a moved rectangle to edges and centres of its siblings; adds guide lines.
    private func align(_ moving: CGRect, dx: CGFloat, dy: CGFloat, moving uids: Set<Int>) -> (CGFloat, CGFloat) {
        let parent = uids.first.flatMap { form.widget($0)?.parent }
        let others = form.widgets.filter { $0.parent == parent && !uids.contains($0.uid) && isVisible($0) }
            .map { absoluteFrame($0) } + [contentRect(of: parent)]
        let tolerance: CGFloat = 4
        var bestX: (CGFloat, CGFloat)?  // correction, guide x
        var bestY: (CGFloat, CGFloat)?
        for other in others {
            for (mine, theirs) in [(moving.minX, other.minX), (moving.maxX, other.maxX), (moving.midX, other.midX),
                                   (moving.minX, other.maxX), (moving.maxX, other.minX)] {
                let delta = theirs - mine
                if abs(delta) <= tolerance && abs(delta) < abs(bestX?.0 ?? .infinity) { bestX = (delta, theirs) }
            }
            for (mine, theirs) in [(moving.minY, other.minY), (moving.maxY, other.maxY), (moving.midY, other.midY),
                                   (moving.minY, other.maxY), (moving.maxY, other.minY)] {
                let delta = theirs - mine
                if abs(delta) <= tolerance && abs(delta) < abs(bestY?.0 ?? .infinity) { bestY = (delta, theirs) }
            }
        }
        let region = contentRect(of: parent)
        if let (delta, x) = bestX { guides.append((CGPoint(x: x, y: region.minY), CGPoint(x: x, y: region.maxY))); _ = delta }
        if let (delta, y) = bestY { guides.append((CGPoint(x: region.minX, y: y), CGPoint(x: region.maxX, y: y))); _ = delta }
        return (dx + (bestX?.0 ?? 0), dy + (bestY?.0 ?? 0))
    }

    private func rect(_ a: CGPoint, _ b: CGPoint) -> CGRect {
        CGRect(x: min(a.x, b.x), y: min(a.y, b.y), width: abs(a.x - b.x), height: abs(a.y - b.y))
    }

    override func resetCursorRects() {
        addCursorRect(windowHandle, cursor: .crosshair)
        if selection.count == 1, let uid = selection.first, let widget = form.widget(uid), isVisible(widget) {
            let handles = handleRects(absoluteFrame(widget))
            for (index, handle) in handles.enumerated() {
                addCursorRect(handle, cursor: index % 4 == 1 ? .resizeUpDown : index % 4 == 3 ? .resizeLeftRight : .crosshair)
            }
        }
    }

    // MARK: Keyboard and edit commands

    override func keyDown(with event: NSEvent) {
        let step: CGFloat = event.modifierFlags.contains(.shift) ? grid : 1
        switch event.keyCode {
        case 51, 117: delete(nil)
        case 123: nudge(dx: -step, dy: 0)
        case 124: nudge(dx: step, dy: 0)
        case 125: nudge(dx: 0, dy: step)
        case 126: nudge(dx: 0, dy: -step)
        case 36, 76: if let uid = selection.first, selection.count == 1 { delegate?.canvasOpen(uid) }
        case 53: select([])
        default: super.keyDown(with: event)
        }
    }

    private func nudge(dx: CGFloat, dy: CGFloat) {
        guard !selection.isEmpty else { return }
        let before = form
        var next = form
        for uid in topSelection {
            guard let index = next.index(uid) else { continue }
            next.widgets[index].frame.origin.x += dx
            next.widgets[index].frame.origin.y += dy
        }
        delegate?.canvasCommit(next, before: before, action: "Move Widget")
    }

    @objc func delete(_ sender: Any?) {
        guard !selection.isEmpty else { return }
        let before = form
        var next = form
        let removed = selection.reduce(into: Set<Int>()) { $0.formUnion(before.subtree($1)) }
        next.widgets.removeAll { removed.contains($0.uid) }
        selection.removeAll()
        delegate?.canvasCommit(next, before: before, action: removed.count == 1 ? "Delete Widget" : "Delete Widgets")
        delegate?.canvasSelectionChanged()
    }

    @objc override func selectAll(_ sender: Any?) {
        select(Set(form.widgets.filter { isVisible($0) }.map(\.uid)))
    }

    @objc func copy(_ sender: Any?) {
        guard !selection.isEmpty else { return }
        let included = topSelection.reduce(into: Set<Int>()) { $0.formUnion(form.subtree($1)) }
        let fragment = form.widgets.filter { included.contains($0.uid) }.map { widget -> [String: Any] in
            var entry: [String: Any] = [
                "uid": widget.uid, "name": widget.name, "type": widget.type, "anchors": widget.anchors,
                "x": widget.frame.minX, "y": widget.frame.minY, "width": widget.frame.width,
                "height": widget.frame.height, "props": widget.props, "page": widget.page,
            ]
            if let parent = widget.parent { entry["parent"] = parent }
            return entry
        }
        guard let data = try? JSONSerialization.data(withJSONObject: fragment),
              let text = String(data: data, encoding: .utf8) else { return }
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .guiFragment)
    }

    @objc func cut(_ sender: Any?) {
        copy(sender)
        delete(sender)
    }

    @objc func paste(_ sender: Any?) {
        guard let text = pasteboard.string(forType: .guiFragment),
              let entries = (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? [[String: Any]] else { return }
        insertFragment(entries, offset: 16, action: "Paste")
    }

    @objc func duplicate(_ sender: Any?) {
        copy(sender)
        paste(sender)
    }

    /// Inserts copied widgets with new names and ids; callbacks are not copied.
    private func insertFragment(_ entries: [[String: Any]], offset: CGFloat, action: String) {
        let before = form
        var next = form
        var mapping: [Int: Int] = [:]
        for entry in entries { if let uid = entry["uid"] as? Int { mapping[uid] = next.makeUID() } }
        var inserted: Set<Int> = []
        for entry in entries {
            guard let uid = (entry["uid"] as? Int).flatMap({ mapping[$0] }), let type = entry["type"] as? String,
                  let spec = library.spec(type) else { continue }
            let original = entry["name"] as? String ?? spec.prefix
            let name = next.usedNames.contains(original) ? next.uniqueName(prefix: spec.prefix) : original
            let oldParent = entry["parent"] as? Int
            let parent = oldParent.flatMap { mapping[$0] } ?? oldParent.flatMap { before.widget($0)?.uid }
            func number(_ key: String) -> CGFloat { CGFloat((entry[key] as? NSNumber)?.doubleValue ?? 0) }
            let shift = oldParent.flatMap({ mapping[$0] }) == nil ? offset : 0
            next.widgets.append(GuiWidget(
                uid: uid, name: name, type: type,
                frame: CGRect(x: number("x") + shift, y: number("y") + shift, width: number("width"), height: number("height")),
                anchors: entry["anchors"] as? String ?? "LT",
                props: entry["props"] as? [String: String] ?? [:], events: [:], parent: parent,
                page: (entry["page"] as? NSNumber)?.intValue ?? 0))
            if oldParent.flatMap({ mapping[$0] }) == nil { inserted.insert(uid) }
        }
        guard !inserted.isEmpty else { return }
        delegate?.canvasCommit(next, before: before, action: action)
        select(inserted)
    }

    @objc func bringToFront(_ sender: Any?) { reorder(toFront: true) }
    @objc func sendToBack(_ sender: Any?) { reorder(toFront: false) }

    private func reorder(toFront: Bool) {
        guard !selection.isEmpty else { return }
        let before = form
        var next = form
        let moving = next.widgets.filter { selection.contains($0.uid) }
        next.widgets.removeAll { selection.contains($0.uid) }
        next.widgets = toFront ? next.widgets + moving : moving + next.widgets
        delegate?.canvasCommit(next, before: before, action: toFront ? "Bring to Front" : "Send to Back")
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        switch item.action {
        case #selector(copy(_:)), #selector(cut(_:)), #selector(delete(_:)), #selector(duplicate(_:)),
             #selector(bringToFront(_:)), #selector(sendToBack(_:)):
            return !selection.isEmpty
        case #selector(paste(_:)): return pasteboard.availableType(from: [.guiFragment]) != nil
        default: return true
        }
    }

    override func menu(for event: NSEvent) -> NSMenu? {
        let point = convert(event.locationInWindow, from: nil)
        if let hit = widget(at: point), !selection.contains(hit.uid) { select([hit.uid]) }
        let menu = NSMenu()
        if selection.count == 1, let uid = selection.first, let widget = form.widget(uid),
           let event = library.spec(widget.type)?.events.first {
            let open = NSMenuItem(title: "Edit Callback (\(event.label))", action: #selector(openSelection), keyEquivalent: "")
            open.target = self
            menu.addItem(open)
            menu.addItem(.separator())
        }
        for (title, action) in [("Cut", #selector(cut(_:))), ("Copy", #selector(copy(_:))), ("Paste", #selector(paste(_:))),
                                ("Duplicate", #selector(duplicate(_:))), ("Delete", #selector(delete(_:)))] {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
            item.target = self
            menu.addItem(item)
        }
        menu.addItem(.separator())
        for (title, action) in [("Bring to Front", #selector(bringToFront(_:))), ("Send to Back", #selector(sendToBack(_:)))] {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
            item.target = self
            menu.addItem(item)
        }
        return menu
    }

    @objc private func openSelection() {
        if let uid = selection.first { delegate?.canvasOpen(uid) }
    }

    // MARK: Drag and drop from the palette

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { draggingUpdated(sender) }

    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation {
        guard sender.draggingPasteboard.string(forType: .guiWidgetType) != nil else { return [] }
        let point = convert(sender.draggingLocation, from: nil)
        let target: Int?? = .some(container(at: point))
        if target != dropHighlight {
            dropHighlight = target
            needsDisplay = true
        }
        return .copy
    }

    override func draggingExited(_ sender: NSDraggingInfo?) {
        dropHighlight = nil
        needsDisplay = true
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        dropHighlight = nil
        guard let type = sender.draggingPasteboard.string(forType: .guiWidgetType) else { return false }
        delegate?.canvasInsert(type: type, at: convert(sender.draggingLocation, from: nil))
        window?.makeFirstResponder(self)
        return true
    }

    /// Frame of a new widget dropped at `point`, relative to the container under the point.
    func placement(for type: String, at point: CGPoint) -> (parent: Int?, page: Int, frame: CGRect) {
        let size = library.spec(type)?.size ?? CGSize(width: 80, height: 24)
        let parent = container(at: point)
        let base = origin(of: parent)
        let frame = CGRect(x: snap(point.x - base.x - size.width / 2), y: snap(point.y - base.y - size.height / 2),
                           width: size.width, height: size.height)
        return (parent, parent.map { pages[$0] ?? 0 } ?? 0, frame)
    }

    // MARK: Drawing

    override func draw(_ dirtyRect: NSRect) {
        Theme.modelBackground.setFill()
        dirtyRect.fill()
        drawWindow()
        NSGraphicsContext.saveGraphicsState()
        NSBezierPath(rect: windowContentRect).addClip()
        for widget in ordered where isVisible(widget) {
            let rect = absoluteFrame(widget)
            guard rect.intersects(dirtyRect.insetBy(dx: -10, dy: -10)) else { continue }
            NSGraphicsContext.saveGraphicsState()
            if let parent = widget.parent { NSBezierPath(rect: contentRect(of: parent)).addClip() }
            GuiWidgetRenderer.draw(widget, in: rect, canvas: self)
            NSGraphicsContext.restoreGraphicsState()
        }
        NSGraphicsContext.restoreGraphicsState()
        if case let .some(target) = dropHighlight {
            let rect = contentRect(of: target).insetBy(dx: 1, dy: 1)
            Theme.accent.withAlphaComponent(0.8).setStroke()
            let path = NSBezierPath(rect: rect)
            path.lineWidth = 2
            path.setLineDash([5, 3], count: 2, phase: 0)
            path.stroke()
        }
        drawSelection()
        Theme.accent.setStroke()
        for (from, to) in guides {
            let path = NSBezierPath()
            path.move(to: from)
            path.line(to: to)
            path.lineWidth = 1
            path.setLineDash([4, 3], count: 2, phase: 0)
            path.stroke()
        }
        if case let .band(start, current, _) = drag {
            let band = rect(start, current)
            Theme.accentSoft.setFill()
            band.fill()
            Theme.accent.setStroke()
            NSBezierPath(rect: band).stroke()
        }
    }

    private func drawWindow() {
        let content = windowContentRect
        let frame = CGRect(x: windowOrigin.x, y: windowOrigin.y, width: content.width, height: content.height + titleBarHeight)
        NSGraphicsContext.saveGraphicsState()
        let shadow = NSShadow()
        shadow.shadowColor = NSColor.black.withAlphaComponent(0.25)
        shadow.shadowBlurRadius = 14
        shadow.shadowOffset = NSSize(width: 0, height: -4)
        shadow.set()
        NSColor.windowBackgroundColor.setFill()
        NSBezierPath(roundedRect: frame, xRadius: 10, yRadius: 10).fill()
        NSGraphicsContext.restoreGraphicsState()
        // Title bar with traffic lights and the window title.
        let bar = CGRect(x: frame.minX, y: frame.minY, width: frame.width, height: titleBarHeight)
        let barPath = NSBezierPath(roundedRect: bar, xRadius: 10, yRadius: 10)
        barPath.append(NSBezierPath(rect: CGRect(x: bar.minX, y: bar.midY, width: bar.width, height: bar.height / 2)))
        NSColor.underPageBackgroundColor.withAlphaComponent(0.6).setFill()
        barPath.fill()
        for (index, color) in [NSColor.systemRed, .systemYellow, .systemGreen].enumerated() {
            color.setFill()
            NSBezierPath(ovalIn: CGRect(x: bar.minX + 12 + CGFloat(index) * 20, y: bar.midY - 6, width: 12, height: 12)).fill()
        }
        let title = NSAttributedString(string: form.title, attributes: [
            .font: NSFont.systemFont(ofSize: 13, weight: .semibold), .foregroundColor: NSColor.labelColor])
        let size = title.size()
        title.draw(at: CGPoint(x: bar.midX - size.width / 2, y: bar.midY - size.height / 2))
        NSColor.separatorColor.setStroke()
        NSBezierPath(roundedRect: frame, xRadius: 10, yRadius: 10).stroke()
        // Resize grip and size label.
        let grip = windowHandle
        Theme.accent.setFill()
        NSBezierPath(ovalIn: grip.insetBy(dx: 2, dy: 2)).fill()
        let label = NSAttributedString(string: "\(Int(form.width)) × \(Int(form.height))", attributes: [
            .font: NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .medium), .foregroundColor: Theme.muted])
        label.draw(at: CGPoint(x: content.maxX - label.size().width, y: content.maxY + 8))
    }

    private func drawSelection() {
        for uid in selection {
            guard let widget = form.widget(uid), isVisible(widget) else { continue }
            let rect = absoluteFrame(widget)
            Theme.accent.setStroke()
            let outline = NSBezierPath(rect: rect.insetBy(dx: -1.5, dy: -1.5))
            outline.lineWidth = 1.5
            outline.stroke()
            let name = NSAttributedString(string: " \(widget.name) ", attributes: [
                .font: NSFont.monospacedSystemFont(ofSize: 9.5, weight: .semibold), .foregroundColor: NSColor.white,
                .backgroundColor: Theme.accent])
            name.draw(at: CGPoint(x: rect.minX - 1.5, y: rect.minY - 15))
            guard selection.count == 1 else { continue }
            for handle in handleRects(rect) {
                NSColor.white.setFill()
                let path = NSBezierPath(rect: handle)
                path.fill()
                Theme.accent.setStroke()
                path.stroke()
            }
        }
    }
}

/// Draws widgets roughly as the running ttk window shows them.
enum GuiWidgetRenderer {
    private static let font = NSFont.systemFont(ofSize: 12)

    private static func text(_ string: String, in rect: CGRect, align: NSTextAlignment = .left,
                             color: NSColor = .labelColor, font: NSFont = font) {
        let style = NSMutableParagraphStyle()
        style.alignment = align
        style.lineBreakMode = .byTruncatingTail
        let attributed = NSAttributedString(string: string, attributes: [
            .font: font, .foregroundColor: color, .paragraphStyle: style])
        let height = attributed.size().height
        attributed.draw(in: CGRect(x: rect.minX, y: rect.midY - height / 2, width: rect.width, height: height))
    }

    private static func field(_ rect: CGRect) {
        NSColor.textBackgroundColor.setFill()
        let path = NSBezierPath(roundedRect: rect.insetBy(dx: 0.5, dy: 0.5), xRadius: 4, yRadius: 4)
        path.fill()
        NSColor.separatorColor.setStroke()
        path.stroke()
    }

    private static func bezel(_ rect: CGRect, radius: CGFloat = 6) {
        NSColor.controlColor.setFill()
        let path = NSBezierPath(roundedRect: rect.insetBy(dx: 0.5, dy: 0.5), xRadius: radius, yRadius: radius)
        path.fill()
        NSColor.separatorColor.setStroke()
        path.stroke()
    }

    private static func color(named name: String) -> NSColor {
        let key = name.trimmingCharacters(in: .whitespaces).lowercased()
        if key.hasPrefix("#"), let value = UInt32(key.dropFirst(), radix: 16), key.count == 7 { return Theme.rgb(value) }
        let table: [String: NSColor] = ["white": .white, "black": .black, "red": .systemRed, "green": .systemGreen,
                                        "blue": .systemBlue, "yellow": .systemYellow, "gray": .systemGray,
                                        "grey": .systemGray, "orange": .systemOrange, "purple": .systemPurple]
        return table[key] ?? .textBackgroundColor
    }

    static func draw(_ widget: GuiWidget, in rect: CGRect, canvas: GuiCanvasView) {
        let props = widget.props
        let bool: (String) -> Bool = { props[$0] == "true" }
        let number: (String) -> Double = { Double(props[$0] ?? "") ?? 0 }
        switch widget.type {
        case "Label":
            let align: NSTextAlignment = props["align"] == "center" ? .center : props["align"] == "right" ? .right : .left
            text(props["text"] ?? "", in: rect, align: align)
        case "Button":
            bezel(rect)
            text(props["text"] ?? "", in: rect.insetBy(dx: 6, dy: 0), align: .center)
        case "Checkbox", "Radio":
            let box = CGRect(x: rect.minX + 2, y: rect.midY - 7, width: 14, height: 14)
            let path = widget.type == "Radio" ? NSBezierPath(ovalIn: box) : NSBezierPath(roundedRect: box, xRadius: 3, yRadius: 3)
            let on = bool(widget.type == "Radio" ? "selected" : "checked")
            (on ? Theme.accent : NSColor.textBackgroundColor).setFill()
            path.fill()
            NSColor.separatorColor.setStroke()
            path.stroke()
            if on {
                NSColor.white.setFill()
                if widget.type == "Radio" { NSBezierPath(ovalIn: box.insetBy(dx: 4.5, dy: 4.5)).fill() }
                else { text("✓", in: box, align: .center, color: .white, font: .boldSystemFont(ofSize: 10)) }
            }
            text(props["text"] ?? "", in: CGRect(x: box.maxX + 6, y: rect.minY, width: max(0, rect.maxX - box.maxX - 6), height: rect.height))
        case "Slider":
            let vertical = props["orientation"] == "vertical"
            let low = number("minimum"), high = number("maximum")
            let fraction = high == low ? 0 : CGFloat(min(max((number("value") - low) / (high - low), 0), 1))
            NSColor.separatorColor.setFill()
            if vertical {
                NSBezierPath(roundedRect: CGRect(x: rect.midX - 2, y: rect.minY + 8, width: 4, height: rect.height - 16), xRadius: 2, yRadius: 2).fill()
                let y = rect.minY + 8 + (rect.height - 16) * fraction
                knob(CGPoint(x: rect.midX, y: y))
            } else {
                NSBezierPath(roundedRect: CGRect(x: rect.minX + 8, y: rect.midY - 2, width: rect.width - 16, height: 4), xRadius: 2, yRadius: 2).fill()
                Theme.accent.setFill()
                NSBezierPath(roundedRect: CGRect(x: rect.minX + 8, y: rect.midY - 2, width: (rect.width - 16) * fraction, height: 4), xRadius: 2, yRadius: 2).fill()
                knob(CGPoint(x: rect.minX + 8 + (rect.width - 16) * fraction, y: rect.midY))
            }
        case "Entry":
            field(rect)
            text(props["value"] ?? "", in: rect.insetBy(dx: 6, dy: 0))
        case "Spinbox":
            field(rect)
            text(props["value"] ?? "", in: rect.insetBy(dx: 6, dy: 0).divided(atDistance: 16, from: .maxXEdge).remainder)
            text("⌃\n⌄", in: CGRect(x: rect.maxX - 18, y: rect.minY, width: 14, height: rect.height), align: .center,
                 color: Theme.muted, font: .systemFont(ofSize: 8))
        case "Dropdown":
            if bool("editable") { field(rect) } else { bezel(rect) }
            text(props["value"] ?? "", in: rect.insetBy(dx: 8, dy: 0).divided(atDistance: 18, from: .maxXEdge).remainder)
            text("⌄", in: CGRect(x: rect.maxX - 20, y: rect.minY - 3, width: 14, height: rect.height), align: .center,
                 color: Theme.muted, font: .boldSystemFont(ofSize: 11))
        case "TextArea":
            field(rect)
            let style = NSMutableParagraphStyle()
            style.lineBreakMode = bool("wrap") ? .byWordWrapping : .byClipping
            NSAttributedString(string: props["text"] ?? "", attributes: [.font: font, .foregroundColor: NSColor.labelColor,
                                                                        .paragraphStyle: style])
                .draw(in: rect.insetBy(dx: 5, dy: 4))
        case "ListBox":
            field(rect)
            for (index, item) in GuiCanvasView.items(props["items"] ?? "").enumerated() {
                let row = CGRect(x: rect.minX + 1, y: rect.minY + 2 + CGFloat(index) * 18, width: rect.width - 2, height: 18)
                guard row.maxY <= rect.maxY else { break }
                if index == 0 { Theme.accentSoft.setFill(); row.fill() }
                text(item, in: row.insetBy(dx: 5, dy: 0))
            }
        case "Table":
            field(rect)
            let columns = GuiCanvasView.items(props["columns"] ?? "")
            let header = CGRect(x: rect.minX + 1, y: rect.minY + 1, width: rect.width - 2, height: 22)
            NSColor.controlColor.setFill()
            header.fill()
            NSColor.separatorColor.setStroke()
            let width = header.width / CGFloat(max(columns.count, 1))
            for (index, column) in columns.enumerated() {
                let cell = CGRect(x: header.minX + CGFloat(index) * width, y: header.minY, width: width, height: header.height)
                text(column, in: cell.insetBy(dx: 6, dy: 0), font: .systemFont(ofSize: 11, weight: .semibold))
                if index > 0 {
                    let line = NSBezierPath()
                    line.move(to: CGPoint(x: cell.minX, y: rect.minY + 1))
                    line.line(to: CGPoint(x: cell.minX, y: rect.maxY - 1))
                    line.stroke()
                }
            }
            let line = NSBezierPath()
            line.move(to: CGPoint(x: header.minX, y: header.maxY))
            line.line(to: CGPoint(x: header.maxX, y: header.maxY))
            line.stroke()
        case "ProgressBar":
            let track = CGRect(x: rect.minX, y: rect.midY - 3, width: rect.width, height: 6)
            NSColor.separatorColor.setFill()
            NSBezierPath(roundedRect: track, xRadius: 3, yRadius: 3).fill()
            let maximum = max(number("maximum"), 1e-9)
            let fraction = props["mode"] == "indeterminate" ? 0.3 : CGFloat(min(max(number("value") / maximum, 0), 1))
            Theme.accent.setFill()
            NSBezierPath(roundedRect: CGRect(x: track.minX, y: track.minY, width: track.width * fraction, height: 6), xRadius: 3, yRadius: 3).fill()
        case "Separator":
            NSColor.separatorColor.setFill()
            if props["orientation"] == "vertical" {
                CGRect(x: rect.midX - 0.5, y: rect.minY, width: 1, height: rect.height).fill()
            } else {
                CGRect(x: rect.minX, y: rect.midY - 0.5, width: rect.width, height: 1).fill()
            }
        case "Group":
            let title = props["text"] ?? ""
            let box = CGRect(x: rect.minX, y: rect.minY + 8, width: rect.width, height: max(0, rect.height - 8))
            NSColor.quaternaryLabelColor.withAlphaComponent(0.08).setFill()
            let path = NSBezierPath(roundedRect: box.insetBy(dx: 0.5, dy: 0.5), xRadius: 6, yRadius: 6)
            path.fill()
            NSColor.separatorColor.setStroke()
            path.stroke()
            if !title.isEmpty {
                let attributed = NSAttributedString(string: " \(title) ", attributes: [
                    .font: NSFont.systemFont(ofSize: 11), .foregroundColor: NSColor.secondaryLabelColor,
                    .backgroundColor: NSColor.windowBackgroundColor])
                attributed.draw(at: CGPoint(x: rect.minX + 8, y: rect.minY + 1))
            }
        case "Tabs":
            let content = CGRect(x: rect.minX, y: rect.minY + 14, width: rect.width, height: max(0, rect.height - 14))
            NSColor.quaternaryLabelColor.withAlphaComponent(0.08).setFill()
            let path = NSBezierPath(roundedRect: content.insetBy(dx: 0.5, dy: 0.5), xRadius: 6, yRadius: 6)
            path.fill()
            NSColor.separatorColor.setStroke()
            path.stroke()
            let names = GuiCanvasView.items(props["pages"] ?? "")
            let current = canvas.pages[widget.uid] ?? 0
            for (index, tab) in canvas.tabRects(widget, in: rect).enumerated() {
                let selected = index == current
                (selected ? Theme.accent : NSColor.controlColor).setFill()
                let pill = NSBezierPath(roundedRect: tab, xRadius: 5, yRadius: 5)
                pill.fill()
                NSColor.separatorColor.setStroke()
                pill.stroke()
                text(names[index], in: tab, align: .center, color: selected ? .white : .labelColor, font: .systemFont(ofSize: 11))
            }
        case "Canvas":
            color(named: props["background"] ?? "white").setFill()
            rect.fill()
            NSColor.separatorColor.setStroke()
            NSBezierPath(rect: rect.insetBy(dx: 0.5, dy: 0.5)).stroke()
            text("Canvas", in: rect, align: .center, color: NSColor.systemGray, font: .systemFont(ofSize: 11))
        case "Plot":
            drawPlot(widget, in: rect)
        default:
            bezel(rect)
            text(widget.type, in: rect, align: .center)
        }
    }

    private static func knob(_ center: CGPoint) {
        NSColor.white.setFill()
        let path = NSBezierPath(ovalIn: CGRect(x: center.x - 7, y: center.y - 7, width: 14, height: 14))
        path.fill()
        NSColor.separatorColor.setStroke()
        path.stroke()
    }

    private static func drawPlot(_ widget: GuiWidget, in rect: CGRect) {
        NSColor.white.setFill()
        rect.fill()
        NSColor.separatorColor.setStroke()
        NSBezierPath(rect: rect.insetBy(dx: 0.5, dy: 0.5)).stroke()
        let toolbar = widget.props["toolbar"] == "true"
        var area = rect.insetBy(dx: 0, dy: 0)
        if toolbar {
            let bar = CGRect(x: rect.minX, y: rect.maxY - 26, width: rect.width, height: 26)
            NSColor(white: 0.93, alpha: 1).setFill()
            bar.fill()
            text("⌂  ←  →  ✥  ⌕  ⎙", in: bar.insetBy(dx: 8, dy: 0), color: .darkGray, font: .systemFont(ofSize: 11))
            area.size.height -= 26
        }
        let title = widget.props["title"] ?? ""
        let axes = CGRect(x: area.minX + 38, y: area.minY + (title.isEmpty ? 12 : 26), width: max(0, area.width - 52),
                          height: max(0, area.height - (title.isEmpty ? 40 : 54)))
        if !title.isEmpty {
            text(title, in: CGRect(x: axes.minX, y: area.minY + 4, width: axes.width, height: 18), align: .center,
                 color: .black, font: .systemFont(ofSize: 11, weight: .semibold))
        }
        NSColor.black.setStroke()
        NSBezierPath(rect: axes).stroke()
        if widget.props["grid"] == "true" {
            NSColor(white: 0.85, alpha: 1).setStroke()
            for step in 1..<4 {
                let x = axes.minX + axes.width * CGFloat(step) / 4
                let y = axes.minY + axes.height * CGFloat(step) / 4
                let path = NSBezierPath()
                path.move(to: CGPoint(x: x, y: axes.minY)); path.line(to: CGPoint(x: x, y: axes.maxY))
                path.move(to: CGPoint(x: axes.minX, y: y)); path.line(to: CGPoint(x: axes.maxX, y: y))
                path.stroke()
            }
        }
        guard axes.width > 4, axes.height > 4 else { return }
        let curve = NSBezierPath()
        for step in 0...60 {
            let t = CGFloat(step) / 60
            let point = CGPoint(x: axes.minX + axes.width * t, y: axes.midY - sin(t * 2 * .pi) * axes.height * 0.35)
            if step == 0 { curve.move(to: point) } else { curve.line(to: point) }
        }
        NSColor(srgbRed: 0.12, green: 0.47, blue: 0.71, alpha: 1).setStroke()
        curve.lineWidth = 1.5
        curve.stroke()
        if let label = widget.props["xlabel"], !label.isEmpty {
            text(label, in: CGRect(x: axes.minX, y: axes.maxY + 4, width: axes.width, height: 14), align: .center,
                 color: .black, font: .systemFont(ofSize: 10))
        }
    }
}
