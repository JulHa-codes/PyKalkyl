import AppKit

/// Shape, parameter count and error of a node from `nn_check` (`nodes`).
struct NetworkNodeInfo {
    var shape: [Int]?
    var params: Int
    var error: String?

    init(_ entry: [String: Any]) {
        shape = (entry["shape"] as? [Any])?.compactMap { ($0 as? Int) ?? (StudioFormatting.double($0).map { Int($0) }) }
        params = entry["params"] as? Int ?? Int(StudioFormatting.double(entry["params"]) ?? 0)
        error = (entry["error"] as? String).flatMap { $0.isEmpty ? nil : $0 }
    }

    var shapeText: String? {
        guard let shape else { return nil }
        return shape.isEmpty ? "scalar" : shape.map(String.init).joined(separator: " × ")
    }

    static func paramsText(_ count: Int) -> String {
        if count >= 1_000_000 { return String(format: "%.1fM", Double(count) / 1e6) }
        if count >= 10_000 { return String(format: "%.0fk", Double(count) / 1e3) }
        if count >= 1000 { return String(format: "%.1fk", Double(count) / 1e3) }
        return String(count)
    }
}

protocol NetworkCanvasDelegate: AnyObject {
    var network: NetworkDocument { get }
    /// Snapshot of the document, taken before a change.
    func canvasSnapshot() -> Data
    /// Registers an undoable change that started from `before`.
    func canvasDidChange(_ actionName: String, before: Data)
    func canvasSelectionChanged()
    /// Inserts a layer dropped from the library at `point` (canvas coordinates); returns the new node id.
    @discardableResult func canvasInsert(type: String, at point: CGPoint) -> String?
    /// Double-click on a node.
    func canvasOpen(_ id: String)
    func canvasMessage(_ text: String, isError: Bool)
}

/// Draws and edits the network graph: vertical flow (inputs on top), node cards coloured by category, curved
/// edges with arrowheads, ports, live shape badges, rubber band selection, copy/paste and drop from the library.
/// Coordinates are flipped (origin top left) and are the `x`/`y` of the spec's nodes.
final class NetworkCanvasView: NSView {
    weak var delegate: NetworkCanvasDelegate?
    private(set) var selection: Set<String> = []
    private(set) var selectedEdge: NetworkEdge?
    /// Shapes, parameters and errors per node id from the last `nn_check`.
    var info: [String: NetworkNodeInfo] = [:] { didSet { needsDisplay = true } }
    /// Nodes named by diagnostics without a per-node error (e.g. "the head is missing an input").
    var flagged: [String: String] = [:] { didSet { needsDisplay = true } }
    var isEditable = true
    /// Pasteboard used by copy and paste (the general one unless a test sets another).
    var pasteboard = NSPasteboard.general
    private var pasteCount = 0
    private var pasteChangeCount = -1
    private var hoverNode: String?
    private var hoverEdge: NetworkEdge?
    private var dropHighlight: CGPoint?

    private enum Drag {
        case none
        case move(start: CGPoint, origins: [String: CGPoint], before: Data, moved: Bool)
        case connect(from: String, current: CGPoint)
        case band(start: CGPoint, current: CGPoint, base: Set<String>)
        case pan(start: CGPoint, origin: CGPoint)
    }
    private var drag = Drag.none
    private let grid: CGFloat = 10

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override init(frame: NSRect) {
        super.init(frame: frame)
        registerForDraggedTypes([.networkLayer])
        setAccessibilityElement(true)
        setAccessibilityRole(.group)
        setAccessibilityLabel("Network diagram")
    }

    required init?(coder: NSCoder) { nil }

    private var document: NetworkDocument? { delegate?.network }
    private var catalog: NetworkLayerCatalog { document?.catalog ?? .builtin }

    // MARK: Geometry

    func inputPoint(_ node: NetworkNode, port: Int = 0, count: Int = 1) -> CGPoint {
        let frame = node.frame
        guard count > 1 else { return CGPoint(x: frame.midX, y: frame.minY) }
        let span = min(frame.width - 40, CGFloat(count - 1) * 34)
        return CGPoint(x: frame.midX - span / 2 + span * CGFloat(port) / CGFloat(count - 1), y: frame.minY)
    }

    func outputPoint(_ node: NetworkNode) -> CGPoint { CGPoint(x: node.frame.midX, y: node.frame.maxY) }

    /// End point of an edge on its target (merge layers spread their ports along the top edge).
    func endPoint(of edge: NetworkEdge, target: NetworkNode) -> CGPoint {
        guard let document else { return inputPoint(target) }
        let incoming = document.incoming(target.id)
        guard catalog.ports(target.type).inputs == NetworkLayerSpec.many, incoming.count > 1,
              let position = incoming.firstIndex(of: edge) else { return inputPoint(target) }
        return inputPoint(target, port: position, count: incoming.count)
    }

    /// Cubic curve of an edge: leaves the output downwards and enters the input from above.
    private func curve(_ start: CGPoint, _ end: CGPoint) -> (CGPoint, CGPoint) {
        let reach = max(36, abs(end.y - start.y) / 2, end.y < start.y ? 80 : 0)
        return (CGPoint(x: start.x, y: start.y + reach), CGPoint(x: end.x, y: end.y - reach))
    }

    private func edgePoints(_ edge: NetworkEdge) -> (CGPoint, CGPoint)? {
        guard let document, let source = document.node(edge.from), let target = document.node(edge.to) else { return nil }
        return (outputPoint(source), endPoint(of: edge, target: target))
    }

    private func sampled(_ start: CGPoint, _ end: CGPoint) -> [CGPoint] {
        let (c1, c2) = curve(start, end)
        return (0...24).map { (step: Int) -> CGPoint in
            let t = CGFloat(step) / 24, u = 1 - t
            let a: CGFloat = u * u * u, b: CGFloat = 3 * u * u * t, c: CGFloat = 3 * u * t * t, d: CGFloat = t * t * t
            let x: CGFloat = a * start.x + b * c1.x + c * c2.x + d * end.x
            let y: CGFloat = a * start.y + b * c1.y + c * c2.y + d * end.y
            return CGPoint(x: x, y: y)
        }
    }

    private static func distance(_ p: CGPoint, _ a: CGPoint, _ b: CGPoint) -> CGFloat {
        let dx = b.x - a.x, dy = b.y - a.y
        let length = dx * dx + dy * dy
        let t = length == 0 ? 0 : max(0, min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / length))
        return hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy))
    }

    func node(at point: CGPoint) -> NetworkNode? {
        document?.nodes.last { $0.frame.insetBy(dx: -2, dy: -2).contains(point) }
    }

    private func outputPort(at point: CGPoint) -> NetworkNode? {
        document?.nodes.last { node in
            catalog.ports(node.type).outputs != 0
                && hypot(outputPoint(node).x - point.x, outputPoint(node).y - point.y) <= 10
        }
    }

    func edge(at point: CGPoint) -> NetworkEdge? {
        guard let document else { return nil }
        for edge in document.edges.reversed() {
            guard let (start, end) = edgePoints(edge) else { continue }
            let points = sampled(start, end)
            if zip(points, points.dropFirst()).contains(where: { Self.distance(point, $0, $1) <= 5 }) { return edge }
        }
        return nil
    }

    /// The node a connection dragged to `point` would end on (its body or its input port).
    private func connectionTarget(at point: CGPoint) -> NetworkNode? {
        document?.nodes.last { node in
            catalog.ports(node.type).inputs != 0
                && (node.frame.insetBy(dx: -6, dy: -6).contains(point)
                    || hypot(inputPoint(node).x - point.x, inputPoint(node).y - point.y) <= 14)
        }
    }

    var contentBounds: CGRect { document?.nodes.reduce(CGRect.null) { $0.union($1.frame) } ?? .null }

    func updateSize() {
        let content = contentBounds.isNull ? .zero : contentBounds
        let visible = enclosingScrollView?.contentView.bounds.size ?? .zero
        let size = NSSize(width: max(content.maxX + 400, visible.width, 900), height: max(content.maxY + 400, visible.height, 900))
        if frame.size != size { setFrameSize(size) }
    }

    // MARK: Selection

    func select(_ ids: Set<String>, edge: NetworkEdge? = nil) {
        selection = ids
        selectedEdge = edge
        needsDisplay = true
        delegate?.canvasSelectionChanged()
    }

    override func selectAll(_ sender: Any?) { select(Set(document?.nodes.map(\.id) ?? [])) }

    /// Drops ids that no longer exist (after undo).
    func pruneSelection() {
        guard let document else { return }
        let ids = Set(document.nodes.map(\.id))
        let kept = selection.intersection(ids)
        let edge = selectedEdge.flatMap { document.edges.contains($0) ? $0 : nil }
        if kept != selection || edge != selectedEdge { select(kept, edge: edge) }
    }

    // MARK: Editing

    func change(_ name: String, _ body: (NetworkDocument) -> Void) {
        guard let delegate, isEditable else { return }
        let before = delegate.canvasSnapshot()
        body(delegate.network)
        delegate.canvasDidChange(name, before: before)
        updateSize()
        needsDisplay = true
    }

    func deleteSelection() {
        guard isEditable, !selection.isEmpty || selectedEdge != nil else { NSSound.beep(); return }
        let ids = selection, edge = selectedEdge
        change(ids.isEmpty ? "Delete Connection" : ids.count == 1 ? "Delete Layer" : "Delete Layers") { document in
            if let edge { document.removeEdge(edge) }
            document.remove(ids: ids)
        }
        select([])
    }

    @objc func delete(_ sender: Any?) { deleteSelection() }

    /// Connects two nodes like dragging from an output port does. Returns false (and reports why) when the
    /// edge is not allowed.
    @discardableResult
    func connect(from source: String, to target: String) -> Bool {
        guard let document, isEditable else { return false }
        if let problem = document.connectionProblem(from: source, to: target) {
            delegate?.canvasMessage(problem, isError: true)
            NSSound.beep()
            return false
        }
        let replacing = catalog.ports(document.node(target)?.type ?? "").inputs != NetworkLayerSpec.many
            && !document.incoming(target).isEmpty
        change(replacing ? "Replace Connection" : "Connect") { $0.connect(from: source, to: target) }
        select([], edge: document.edges.last)
        return true
    }

    private func nudge(dx: CGFloat, dy: CGFloat) {
        guard !selection.isEmpty else { return }
        let ids = selection
        change("Move") { document in
            for index in document.nodes.indices where ids.contains(document.nodes[index].id) {
                document.nodes[index].x = max(0, document.nodes[index].x + dx)
                document.nodes[index].y = max(0, document.nodes[index].y + dy)
            }
        }
    }

    // MARK: Clipboard

    @discardableResult
    func copySelection() -> Bool {
        guard let document, !selection.isEmpty,
              let data = try? JSONSerialization.data(withJSONObject: document.fragment(ids: selection)),
              let text = String(data: data, encoding: .utf8) else { return false }
        pasteboard.clearContents()
        pasteboard.declareTypes([.networkFragment], owner: nil)
        pasteboard.setString(text, forType: .networkFragment)
        pasteCount = 0
        pasteChangeCount = pasteboard.changeCount
        return true
    }

    var canPaste: Bool { pasteboard.availableType(from: [.networkFragment]) != nil }

    @discardableResult
    func pasteFragment() -> [String] {
        guard isEditable, let text = pasteboard.string(forType: .networkFragment),
              let fragment = (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? [String: Any] else {
            NSSound.beep()
            return []
        }
        if pasteboard.changeCount != pasteChangeCount {
            pasteChangeCount = pasteboard.changeCount
            pasteCount = 0
        }
        pasteCount += 1
        let shift = CGFloat(pasteCount) * 30
        var added: [String] = []
        change("Paste") { added = $0.paste(fragment, offset: CGPoint(x: shift, y: shift)) }
        select(Set(added))
        return added
    }

    @discardableResult
    func duplicateSelection() -> [String] {
        guard let document, isEditable, !selection.isEmpty else { NSSound.beep(); return [] }
        let fragment = document.fragment(ids: selection)
        var added: [String] = []
        change("Duplicate") { added = $0.paste(fragment, offset: CGPoint(x: 30, y: 30)) }
        select(Set(added))
        return added
    }

    @objc func copy(_ sender: Any?) { if !copySelection() { NSSound.beep() } }

    @objc func cut(_ sender: Any?) {
        guard copySelection() else { NSSound.beep(); return }
        deleteSelection()
    }

    @objc func paste(_ sender: Any?) { pasteFragment() }
    @objc func duplicate(_ sender: Any?) { duplicateSelection() }

    // MARK: Mouse

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let point = convert(event.locationInWindow, from: nil)
        let extend = event.modifierFlags.contains(.shift) || event.modifierFlags.contains(.command)
        if event.clickCount == 2, let node = node(at: point) {
            drag = .none
            select([node.id])
            delegate?.canvasOpen(node.id)
            return
        }
        if isEditable, let node = outputPort(at: point) {
            drag = .connect(from: node.id, current: point)
            return
        }
        if let node = node(at: point) {
            if extend {
                var ids = selection
                if ids.contains(node.id) { ids.remove(node.id) } else { ids.insert(node.id) }
                select(ids)
            } else if !selection.contains(node.id) || selectedEdge != nil {
                select([node.id])
            }
            guard let delegate, isEditable, selection.contains(node.id) else { drag = .none; return }
            var origins: [String: CGPoint] = [:]
            for item in delegate.network.nodes where selection.contains(item.id) { origins[item.id] = item.frame.origin }
            drag = .move(start: point, origins: origins, before: delegate.canvasSnapshot(), moved: false)
            return
        }
        if let edge = edge(at: point) {
            select([], edge: edge)
            drag = .none
            return
        }
        if event.modifierFlags.contains(.option), let clip = enclosingScrollView?.contentView {
            drag = .pan(start: event.locationInWindow, origin: clip.bounds.origin)
            NSCursor.closedHand.push()
            return
        }
        if !extend { select([]) }
        drag = .band(start: point, current: point, base: extend ? selection : [])
    }

    override func mouseDragged(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        switch drag {
        case .none:
            return
        case let .move(start, origins, before, _):
            guard let document else { return }
            let dx = ((point.x - start.x) / grid).rounded() * grid
            let dy = ((point.y - start.y) / grid).rounded() * grid
            for index in document.nodes.indices {
                guard let origin = origins[document.nodes[index].id] else { continue }
                document.nodes[index].x = max(0, origin.x + dx)
                document.nodes[index].y = max(0, origin.y + dy)
            }
            drag = .move(start: start, origins: origins, before: before, moved: dx != 0 || dy != 0)
            autoscroll(with: event)
        case let .connect(from, _):
            drag = .connect(from: from, current: point)
            autoscroll(with: event)
        case let .band(start, _, base):
            drag = .band(start: start, current: point, base: base)
            let rect = CGRect(x: min(start.x, point.x), y: min(start.y, point.y),
                              width: abs(point.x - start.x), height: abs(point.y - start.y))
            selection = base.union(document?.nodes.filter { rect.intersects($0.frame) }.map(\.id) ?? [])
            selectedEdge = nil
            autoscroll(with: event)
        case let .pan(start, origin):
            guard let scroll = enclosingScrollView else { return }
            let scale = max(scroll.magnification, 0.01)
            let dx = (event.locationInWindow.x - start.x) / scale
            let dy = (event.locationInWindow.y - start.y) / scale
            scroll.contentView.scroll(to: CGPoint(x: max(0, origin.x - dx), y: max(0, origin.y + dy)))
            scroll.reflectScrolledClipView(scroll.contentView)
        }
        needsDisplay = true
    }

    override func mouseUp(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        let finished = drag
        drag = .none
        switch finished {
        case let .move(_, _, before, moved):
            if moved {
                delegate?.canvasDidChange(selection.count == 1 ? "Move Layer" : "Move Layers", before: before)
                updateSize()
            }
        case let .connect(from, _):
            if let target = connectionTarget(at: point), target.id != from { connect(from: from, to: target.id) }
        case .band:
            delegate?.canvasSelectionChanged()
        case .pan:
            NSCursor.pop()
        case .none:
            break
        }
        needsDisplay = true
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow,
                                                              .inVisibleRect], owner: self))
    }

    override func mouseMoved(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        let node = node(at: point)?.id
        let edge = node == nil ? edge(at: point) : nil
        if outputPort(at: point) != nil { NSCursor.crosshair.set() } else { NSCursor.arrow.set() }
        if node != hoverNode || edge != hoverEdge {
            hoverNode = node
            hoverEdge = edge
            toolTip = tooltip(node: node, edge: edge)
            needsDisplay = true
        }
    }

    override func mouseExited(with event: NSEvent) {
        hoverNode = nil
        hoverEdge = nil
        needsDisplay = true
    }

    private func tooltip(node id: String?, edge: NetworkEdge?) -> String? {
        guard let document else { return nil }
        if let id, let node = document.node(id) {
            var lines = ["\(node.name) (\(document.label(of: node.type)))"]
            if let text = info[id]?.shapeText { lines.append("Output shape: \(text)") }
            if let params = info[id]?.params, params > 0 { lines.append("Parameters: \(params)") }
            if let error = info[id]?.error ?? flagged[id] { lines.append("⚠︎ " + error) }
            return lines.joined(separator: "\n")
        }
        if let edge, let from = document.node(edge.from), let to = document.node(edge.to) {
            return "\(from.name) → \(to.name)" + (catalog.ports(to.type).inputs == NetworkLayerSpec.many ? " (input \(edge.port + 1))" : "")
        }
        return nil
    }

    override func keyDown(with event: NSEvent) {
        let step: CGFloat = event.modifierFlags.contains(.shift) ? grid : 1
        switch event.keyCode {
        case 51, 117: deleteSelection()
        case 123: nudge(dx: -step, dy: 0)
        case 124: nudge(dx: step, dy: 0)
        case 125: nudge(dx: 0, dy: step)
        case 126: nudge(dx: 0, dy: -step)
        case 36, 76: if selection.count == 1, let id = selection.first { delegate?.canvasOpen(id) }
        case 53: select([])
        default: super.keyDown(with: event)
        }
    }

    override func menu(for event: NSEvent) -> NSMenu? {
        let point = convert(event.locationInWindow, from: nil)
        let menu = NSMenu()
        func add(_ title: String, _ action: Selector, enabled: Bool = true) {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
            item.target = self
            item.isEnabled = enabled && isEditable
            menu.addItem(item)
        }
        menu.autoenablesItems = false
        if let node = node(at: point) {
            if !selection.contains(node.id) { select([node.id]) }
            add("Cut", #selector(cut(_:)))
            add("Copy", #selector(copy(_:)))
            add("Duplicate", #selector(duplicate(_:)))
            menu.addItem(.separator())
            add("Delete", #selector(delete(_:)))
        } else if let edge = edge(at: point) {
            select([], edge: edge)
            add("Delete Connection", #selector(delete(_:)))
        } else {
            add("Paste", #selector(paste(_:)), enabled: canPaste)
            add("Select All", #selector(selectAll(_:)))
        }
        return menu
    }

    // MARK: Drop from the library

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        guard isEditable, sender.draggingPasteboard.string(forType: .networkLayer) != nil else { return [] }
        dropHighlight = convert(sender.draggingLocation, from: nil)
        needsDisplay = true
        return .copy
    }

    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation { draggingEntered(sender) }

    override func draggingExited(_ sender: NSDraggingInfo?) {
        dropHighlight = nil
        needsDisplay = true
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        dropHighlight = nil
        return acceptDrop(from: sender.draggingPasteboard, at: convert(sender.draggingLocation, from: nil)) != nil
    }

    /// Inserts the layer on `pasteboard` at `point`: the drop path of drag and drop (also used by the smoke test).
    @discardableResult
    func acceptDrop(from pasteboard: NSPasteboard, at point: CGPoint) -> String? {
        guard isEditable, let type = pasteboard.string(forType: .networkLayer) else { return nil }
        let id = delegate?.canvasInsert(type: type, at: point)
        window?.makeFirstResponder(self)
        needsDisplay = true
        return id
    }

    // MARK: Drawing

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        Theme.modelBackground.setFill()
        dirtyRect.fill()
        drawGrid(dirtyRect)
        guard let document else { return }
        let lineage = hoverNode.map { document.lineage(of: $0) } ?? []
        for edge in document.edges {
            guard let (start, end) = edgePoints(edge) else { continue }
            let selected = edge == selectedEdge
            let lit = edge == hoverEdge || (lineage.contains(edge.from) && lineage.contains(edge.to))
            if selected { drawEdge(start, end, color: Theme.accent.withAlphaComponent(0.22), width: 7, arrow: false) }
            drawEdge(start, end, color: selected || lit ? Theme.accent : Theme.wire, width: selected || lit ? 2.2 : 1.5,
                     arrow: true)
        }
        // Port numbers of merge layers.
        for node in document.nodes where catalog.ports(node.type).inputs == NetworkLayerSpec.many {
            let incoming = document.incoming(node.id)
            guard incoming.count > 1 else { continue }
            for (position, _) in incoming.enumerated() {
                let point = inputPoint(node, port: position, count: incoming.count)
                drawPortNumber(position + 1, at: CGPoint(x: point.x + 8, y: point.y - 15))
            }
        }
        for node in document.nodes {
            drawNode(node, lit: lineage.contains(node.id) && hoverNode != nil)
        }
        if case let .connect(from, current) = drag, let source = document.node(from) {
            let target = connectionTarget(at: current)
            let end = target.map { inputPoint($0) } ?? current
            let valid = target.map { document.connectionProblem(from: from, to: $0.id) == nil } ?? true
            drawEdge(outputPoint(source), end, color: valid ? Theme.accent : Theme.danger, width: 2, arrow: true, dashed: true)
            if let target {
                (valid ? Theme.accent : Theme.danger).setStroke()
                let ring = NSBezierPath(roundedRect: target.frame.insetBy(dx: -4, dy: -4), xRadius: 14, yRadius: 14)
                ring.lineWidth = 1.5
                ring.setLineDash([4, 3], count: 2, phase: 0)
                ring.stroke()
            }
        }
        if case let .band(start, current, _) = drag {
            let rect = CGRect(x: min(start.x, current.x), y: min(start.y, current.y),
                              width: abs(current.x - start.x), height: abs(current.y - start.y))
            Theme.accent.withAlphaComponent(0.08).setFill()
            rect.fill()
            Theme.accent.withAlphaComponent(0.7).setStroke()
            NSBezierPath(rect: rect).stroke()
        }
        if let dropHighlight {
            let size = NetworkNode.size
            let rect = CGRect(x: dropHighlight.x - size.width / 2, y: dropHighlight.y - size.height / 2,
                              width: size.width, height: size.height)
            Theme.accent.withAlphaComponent(0.08).setFill()
            let path = NSBezierPath(roundedRect: rect, xRadius: 12, yRadius: 12)
            path.fill()
            Theme.accent.setStroke()
            path.setLineDash([5, 4], count: 2, phase: 0)
            path.stroke()
        }
        if document.nodes.isEmpty {
            let text = "Drag layers from the library onto the canvas" as NSString
            let attributes: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 13), .foregroundColor: Theme.muted]
            let size = text.size(withAttributes: attributes)
            let visible = visibleRect
            text.draw(at: CGPoint(x: visible.midX - size.width / 2, y: visible.midY - size.height / 2), withAttributes: attributes)
        }
    }

    private func drawGrid(_ rect: CGRect) {
        let spacing: CGFloat = 20
        Theme.modelGrid.withAlphaComponent(0.5).setFill()
        var y = floor(rect.minY / spacing) * spacing
        while y <= rect.maxY {
            var x = floor(rect.minX / spacing) * spacing
            while x <= rect.maxX {
                CGRect(x: x - 0.6, y: y - 0.6, width: 1.2, height: 1.2).fill()
                x += spacing
            }
            y += spacing
        }
    }

    private func drawEdge(_ start: CGPoint, _ end: CGPoint, color: NSColor, width: CGFloat, arrow: Bool, dashed: Bool = false) {
        let (c1, c2) = curve(start, end)
        let tip = arrow ? CGPoint(x: end.x, y: end.y - 1) : end
        let path = NSBezierPath()
        path.move(to: start)
        // Stop the line at the arrowhead's base.
        let angle = atan2(tip.y - c2.y, tip.x - c2.x)
        let base = arrow ? CGPoint(x: tip.x - cos(angle) * 7, y: tip.y - sin(angle) * 7) : tip
        path.curve(to: base, controlPoint1: c1, controlPoint2: c2)
        path.lineWidth = width
        path.lineCapStyle = .round
        if dashed { path.setLineDash([6, 4], count: 2, phase: 0) }
        color.setStroke()
        path.stroke()
        guard arrow else { return }
        let head = NSBezierPath()
        let size: CGFloat = 8 + width
        head.move(to: tip)
        head.line(to: CGPoint(x: tip.x - cos(angle - 0.42) * size, y: tip.y - sin(angle - 0.42) * size))
        head.line(to: CGPoint(x: tip.x - cos(angle + 0.42) * size, y: tip.y - sin(angle + 0.42) * size))
        head.close()
        color.setFill()
        head.fill()
    }

    private func drawPortNumber(_ number: Int, at point: CGPoint) {
        let text = String(number) as NSString
        let attributes: [NSAttributedString.Key: Any] = [.font: NSFont.monospacedDigitSystemFont(ofSize: 9, weight: .bold),
                                                         .foregroundColor: Theme.card]
        let size = text.size(withAttributes: attributes)
        let rect = CGRect(x: point.x - 1, y: point.y, width: max(size.width + 6, 13), height: 13)
        Theme.muted.setFill()
        NSBezierPath(roundedRect: rect, xRadius: 6.5, yRadius: 6.5).fill()
        text.draw(at: CGPoint(x: rect.midX - size.width / 2, y: rect.midY - size.height / 2), withAttributes: attributes)
    }

    private func drawNode(_ node: NetworkNode, lit: Bool) {
        guard let document else { return }
        let spec = catalog.spec(node.type)
        let tint = Theme.category(spec?.category ?? "Other")
        let frame = node.frame
        let selected = selection.contains(node.id)
        let error = info[node.id]?.error ?? flagged[node.id]
        let card = NSBezierPath(roundedRect: frame, xRadius: 12, yRadius: 12)

        NSGraphicsContext.saveGraphicsState()
        let shadow = NSShadow()
        shadow.shadowColor = NSColor.black.withAlphaComponent(selected ? 0.22 : 0.12)
        shadow.shadowBlurRadius = selected ? 10 : 5
        shadow.shadowOffset = NSSize(width: 0, height: -2)
        shadow.set()
        Theme.blockFill.setFill()
        card.fill()
        NSGraphicsContext.restoreGraphicsState()

        // Category band on the left.
        NSGraphicsContext.saveGraphicsState()
        card.addClip()
        tint.withAlphaComponent(0.10).setFill()
        CGRect(x: frame.minX, y: frame.minY, width: 44, height: frame.height).fill()
        tint.setFill()
        CGRect(x: frame.minX, y: frame.minY, width: 4, height: frame.height).fill()
        NSGraphicsContext.restoreGraphicsState()

        let stroke: NSColor = error != nil ? Theme.danger : selected ? Theme.accent : lit ? Theme.accent.withAlphaComponent(0.6)
            : tint.withAlphaComponent(0.45)
        stroke.setStroke()
        card.lineWidth = error != nil || selected ? 2 : 1
        card.stroke()

        // Symbol.
        let symbol = spec?.symbol ?? Theme.categorySymbol(spec?.category ?? "")
        if let image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)?
            .withSymbolConfiguration(NSImage.SymbolConfiguration(pointSize: 15, weight: .semibold)
                .applying(NSImage.SymbolConfiguration(paletteColors: [tint]))) {
            let size = image.size
            let scale = min(22 / max(size.width, 1), 22 / max(size.height, 1), 1)
            let rect = CGRect(x: frame.minX + 24 - size.width * scale / 2, y: frame.midY - size.height * scale / 2 - 4,
                              width: size.width * scale, height: size.height * scale)
            image.draw(in: rect, from: .zero, operation: .sourceOver, fraction: 1, respectFlipped: true, hints: nil)
        }

        // Texts.
        let left = frame.minX + 52
        let width = frame.width - 60
        let nameAttributes: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 12, weight: .semibold),
                                                             .foregroundColor: NSColor.labelColor]
        let detailAttributes: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 10.5),
                                                               .foregroundColor: Theme.muted]
        drawText(node.name, in: CGRect(x: left, y: frame.minY + 8, width: width, height: 16), attributes: nameAttributes)
        let summary = document.summary(of: node)
        let detail = summary.isEmpty ? document.label(of: node.type) : "\(document.label(of: node.type)) · \(summary)"
        drawText(detail, in: CGRect(x: left, y: frame.minY + 25, width: width, height: 14), attributes: detailAttributes)

        // Shape badge and parameter count.
        let badgeY = frame.minY + 43
        if let error {
            drawText("⚠︎ " + error, in: CGRect(x: left, y: badgeY, width: width, height: 14),
                     attributes: [.font: NSFont.systemFont(ofSize: 10, weight: .medium), .foregroundColor: Theme.danger])
        } else if let shape = info[node.id]?.shapeText {
            let text = "→ " + shape as NSString
            let attributes: [NSAttributedString.Key: Any] = [.font: NSFont.monospacedDigitSystemFont(ofSize: 9.5, weight: .semibold),
                                                             .foregroundColor: tint]
            let size = text.size(withAttributes: attributes)
            let pill = CGRect(x: left, y: badgeY, width: min(size.width + 10, width * 0.62), height: 14)
            tint.withAlphaComponent(0.13).setFill()
            NSBezierPath(roundedRect: pill, xRadius: 4, yRadius: 4).fill()
            drawText(text as String, in: pill.insetBy(dx: 5, dy: 0.5), attributes: attributes)
            if let params = info[node.id]?.params, params > 0 {
                let count = NetworkNodeInfo.paramsText(params) + " p" as NSString
                let countAttributes: [NSAttributedString.Key: Any] = [.font: NSFont.monospacedDigitSystemFont(ofSize: 9.5, weight: .regular),
                                                                      .foregroundColor: Theme.muted]
                let countSize = count.size(withAttributes: countAttributes)
                count.draw(at: CGPoint(x: frame.maxX - 10 - countSize.width, y: badgeY + 0.5), withAttributes: countAttributes)
            }
        }

        // Ports.
        let ports = catalog.ports(node.type)
        if ports.inputs != 0 { drawPort(inputPoint(node), tint: tint, filled: !document.incoming(node.id).isEmpty) }
        if ports.outputs != 0 { drawPort(outputPoint(node), tint: tint, filled: !document.outgoing(node.id).isEmpty) }
    }

    private func drawPort(_ point: CGPoint, tint: NSColor, filled: Bool) {
        let rect = CGRect(x: point.x - 4.5, y: point.y - 4.5, width: 9, height: 9)
        Theme.blockFill.setFill()
        NSBezierPath(ovalIn: rect).fill()
        let ring = NSBezierPath(ovalIn: rect)
        ring.lineWidth = 1.5
        tint.setStroke()
        ring.stroke()
        if filled {
            tint.setFill()
            NSBezierPath(ovalIn: rect.insetBy(dx: 2.2, dy: 2.2)).fill()
        }
    }

    private func drawText(_ text: String, in rect: CGRect, attributes: [NSAttributedString.Key: Any]) {
        let style = NSMutableParagraphStyle()
        style.lineBreakMode = .byTruncatingTail
        var all = attributes
        all[.paragraphStyle] = style
        (text as NSString).draw(with: rect, options: [.usesLineFragmentOrigin, .truncatesLastVisibleLine], attributes: all)
    }
}

extension NetworkCanvasView: NSMenuItemValidation {
    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        switch menuItem.action {
        case #selector(copy(_:)), #selector(cut(_:)), #selector(duplicate(_:)): return !selection.isEmpty
        case #selector(delete(_:)): return !selection.isEmpty || selectedEdge != nil
        case #selector(paste(_:)): return canPaste && isEditable
        default: return true
        }
    }
}
