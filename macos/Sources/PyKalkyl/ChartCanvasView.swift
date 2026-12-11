import AppKit

protocol ChartCanvasDelegate: AnyObject {
    /// Applies an undoable change to the chart (one step in the model document's undo history).
    func chartEdit(_ actionName: String, _ body: (ChartModel) -> Void)
    func chartEditState(_ id: String)
    func chartEditTransition(_ index: Int)
    func chartSelectionChanged()
}

/// Draws and edits a state chart (MODELING.md M31, section 6): states as rounded rectangles with their
/// actions, nested states, dashed children of parallel states, default transitions (dot and arrow) and
/// curved transition arrows with labels. Coordinates are flipped and match the XML layout attributes.
final class ChartCanvasView: NSView {
    enum Selection: Equatable {
        case none
        case state(String)
        case transition(Int)
    }

    weak var delegate: ChartCanvasDelegate?
    var chart = ChartModel() {
        didSet {
            switch selection {
            case let .state(id) where chart.state(id) == nil: selection = .none
            case let .transition(index) where !chart.transitions.indices.contains(index): selection = .none
            default: break
            }
            updateSize()
            needsDisplay = true
        }
    }
    private(set) var selection = Selection.none

    private enum Drag {
        case none
        case move(id: String, start: CGPoint, origins: [String: CGPoint], moved: Bool)
        case resize(id: String, start: CGPoint, origin: CGRect)
        case transition(from: String, start: CGPoint, current: CGPoint)
    }
    private var drag = Drag.none
    private let grid: CGFloat = 10
    private let border: CGFloat = 6

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override init(frame: NSRect) {
        super.init(frame: frame)
        setAccessibilityRole(.group)
        setAccessibilityLabel("State chart")
    }

    required init?(coder: NSCoder) { nil }

    // MARK: Selection

    func select(_ selection: Selection) {
        self.selection = selection
        needsDisplay = true
        delegate?.chartSelectionChanged()
    }

    var selectedState: ChartState? {
        if case let .state(id) = selection { return chart.state(id) }
        return nil
    }

    // MARK: Geometry

    var contentBounds: CGRect {
        chart.states.reduce(CGRect.null) { $0.union($1.frame) }
    }

    func updateSize() {
        let content = contentBounds.isNull ? .zero : contentBounds
        let visible = enclosingScrollView?.contentView.bounds.size ?? .zero
        let size = NSSize(width: max(content.maxX + 300, visible.width, 1200),
                          height: max(content.maxY + 300, visible.height, 900))
        if frame.size != size { setFrameSize(size) }
    }

    /// Innermost state containing the point (children are drawn above their parents).
    func state(at point: CGPoint, excluding excluded: Set<String> = []) -> ChartState? {
        func search(_ list: [ChartState]) -> ChartState? {
            for state in list.reversed() where !excluded.contains(state.id) && state.frame.contains(point) {
                return search(state.children) ?? state
            }
            return nil
        }
        return search(chart.states)
    }

    private func onBorder(_ state: ChartState, _ point: CGPoint) -> Bool {
        state.frame.contains(point) && !state.frame.insetBy(dx: border, dy: border).contains(point)
    }

    private func onResizeHandle(_ state: ChartState, _ point: CGPoint) -> Bool {
        let rect = state.frame
        return point.x >= rect.maxX - 10 && point.x <= rect.maxX + 2 && point.y >= rect.maxY - 10 && point.y <= rect.maxY + 2
    }

    /// Point where the ray from the rectangle's center toward `target` leaves the rectangle.
    private func borderPoint(_ rect: CGRect, toward target: CGPoint) -> CGPoint {
        let center = CGPoint(x: rect.midX, y: rect.midY)
        let dx = target.x - center.x, dy = target.y - center.y
        guard dx != 0 || dy != 0 else { return CGPoint(x: rect.maxX, y: rect.midY) }
        let scale = min(dx == 0 ? .infinity : rect.width / 2 / abs(dx), dy == 0 ? .infinity : rect.height / 2 / abs(dy))
        return CGPoint(x: center.x + dx * scale, y: center.y + dy * scale)
    }

    /// Point on the rectangle's border closest to a point inside it.
    private func nearestBorderPoint(_ rect: CGRect, to point: CGPoint) -> CGPoint {
        let distances = [(point.x - rect.minX, 0), (rect.maxX - point.x, 1), (point.y - rect.minY, 2), (rect.maxY - point.y, 3)]
        switch distances.min(by: { $0.0 < $1.0 })?.1 ?? 0 {
        case 0: return CGPoint(x: rect.minX, y: point.y)
        case 1: return CGPoint(x: rect.maxX, y: point.y)
        case 2: return CGPoint(x: point.x, y: rect.minY)
        default: return CGPoint(x: point.x, y: rect.maxY)
        }
    }

    /// Drawing geometry of a transition: the path, the label anchor and the arrow direction.
    struct TransitionShape {
        let path: NSBezierPath
        let samples: [CGPoint]
        let label: CGPoint
        let end: CGPoint
        let angle: CGFloat
        let dot: CGPoint?
    }

    func shape(of transition: ChartTransition) -> TransitionShape? {
        guard let target = chart.state(transition.to) else { return nil }
        let t = target.frame
        let waypoints = transition.waypoints
        if transition.isDefault {
            let end = CGPoint(x: t.minX + min(18, t.width / 3), y: t.minY)
            let start = CGPoint(x: end.x - 16, y: end.y - 24)
            let control = CGPoint(x: start.x, y: end.y - 6)
            return curve(start, control, end, dot: start)
        }
        guard let fromID = transition.from, let source = chart.state(fromID) else { return nil }
        let s = source.frame
        if source === target {
            // Self transition: a loop over the top right corner.
            let start = CGPoint(x: s.maxX - min(22, s.width / 4), y: s.minY)
            let end = CGPoint(x: s.maxX, y: s.minY + min(18, s.height / 3))
            let path = NSBezierPath()
            path.move(to: start)
            let c1 = CGPoint(x: start.x, y: start.y - 30), c2 = CGPoint(x: end.x + 30, y: end.y)
            path.curve(to: end, controlPoint1: c1, controlPoint2: c2)
            let samples = (0...16).map { bezier(start, c1, c2, end, CGFloat($0) / 16) }
            return TransitionShape(path: path, samples: samples, label: bezier(start, c1, c2, end, 0.5), end: end,
                                   angle: atan2(end.y - c2.y, end.x - c2.x), dot: nil)
        }
        let start: CGPoint, end: CGPoint
        let firstAim = waypoints.first ?? CGPoint(x: t.midX, y: t.midY)
        let lastAim = waypoints.last ?? CGPoint(x: s.midX, y: s.midY)
        if s.contains(t) {
            start = waypoints.isEmpty ? nearestBorderPoint(s, to: CGPoint(x: t.midX, y: t.midY)) : borderPoint(s, toward: firstAim)
            end = borderPoint(t, toward: waypoints.last ?? start)
        } else if t.contains(s) {
            end = waypoints.isEmpty ? nearestBorderPoint(t, to: CGPoint(x: s.midX, y: s.midY)) : borderPoint(t, toward: lastAim)
            start = borderPoint(s, toward: waypoints.first ?? end)
        } else {
            start = borderPoint(s, toward: firstAim)
            end = borderPoint(t, toward: lastAim)
        }
        if !waypoints.isEmpty {
            // Editor waypoints (`points`): a polyline through them.
            let all = [start] + waypoints + [end]
            let path = NSBezierPath()
            path.move(to: start)
            all.dropFirst().forEach { path.line(to: $0) }
            let previous = all[all.count - 2]
            return TransitionShape(path: path, samples: all, label: polylineMidpoint(all), end: end,
                                   angle: atan2(end.y - previous.y, end.x - previous.x), dot: nil)
        }
        let length = hypot(end.x - start.x, end.y - start.y)
        let bend = min(40, max(8, length * 0.15))
        let normal = length == 0 ? CGVector(dx: 0, dy: -1) : CGVector(dx: (end.y - start.y) / length, dy: -(end.x - start.x) / length)
        let control = CGPoint(x: (start.x + end.x) / 2 + normal.dx * bend, y: (start.y + end.y) / 2 + normal.dy * bend)
        return curve(start, control, end, dot: nil)
    }

    private func curve(_ start: CGPoint, _ control: CGPoint, _ end: CGPoint, dot: CGPoint?) -> TransitionShape {
        let c1 = CGPoint(x: start.x + 2 / 3 * (control.x - start.x), y: start.y + 2 / 3 * (control.y - start.y))
        let c2 = CGPoint(x: end.x + 2 / 3 * (control.x - end.x), y: end.y + 2 / 3 * (control.y - end.y))
        let path = NSBezierPath()
        path.move(to: start)
        path.curve(to: end, controlPoint1: c1, controlPoint2: c2)
        let samples = (0...16).map { bezier(start, c1, c2, end, CGFloat($0) / 16) }
        return TransitionShape(path: path, samples: samples, label: bezier(start, c1, c2, end, 0.5), end: end,
                               angle: atan2(end.y - control.y, end.x - control.x), dot: dot)
    }

    private func bezier(_ p0: CGPoint, _ p1: CGPoint, _ p2: CGPoint, _ p3: CGPoint, _ t: CGFloat) -> CGPoint {
        let u = 1 - t
        let a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t
        return CGPoint(x: a * p0.x + b * p1.x + c * p2.x + d * p3.x, y: a * p0.y + b * p1.y + c * p2.y + d * p3.y)
    }

    private func polylineMidpoint(_ points: [CGPoint]) -> CGPoint {
        let lengths = zip(points, points.dropFirst()).map { hypot($1.x - $0.x, $1.y - $0.y) }
        var remaining = lengths.reduce(0, +) / 2
        for (index, length) in lengths.enumerated() {
            if remaining <= length, length > 0 {
                let a = points[index], b = points[index + 1], f = remaining / length
                return CGPoint(x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f)
            }
            remaining -= length
        }
        return points.first ?? .zero
    }

    private static let labelAttributes: [NSAttributedString.Key: Any] = [
        .font: NSFont.monospacedSystemFont(ofSize: 10, weight: .regular), .foregroundColor: NSColor.labelColor,
    ]

    private func labelFrame(_ transition: ChartTransition, _ shape: TransitionShape) -> CGRect? {
        guard let label = transition.label, !label.isEmpty else { return nil }
        let size = (label as NSString).size(withAttributes: Self.labelAttributes)
        return CGRect(x: shape.label.x + 4, y: shape.label.y - size.height - 2, width: size.width + 4, height: size.height + 2)
    }

    func transition(at point: CGPoint) -> Int? {
        for index in chart.transitions.indices.reversed() {
            let transition = chart.transitions[index]
            guard let shape = shape(of: transition) else { continue }
            if labelFrame(transition, shape)?.contains(point) == true { return index }
            for (a, b) in zip(shape.samples, shape.samples.dropFirst()) where distance(point, a, b) <= 5 { return index }
        }
        return nil
    }

    private func distance(_ p: CGPoint, _ a: CGPoint, _ b: CGPoint) -> CGFloat {
        let dx = b.x - a.x, dy = b.y - a.y
        let length = dx * dx + dy * dy
        let t = length == 0 ? 0 : max(0, min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / length))
        return hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy))
    }

    /// Canvas point of a state's border (left edge middle), used by the smoke test to start a transition drag.
    func borderGrip(of id: String) -> CGPoint? {
        chart.state(id).map { CGPoint(x: $0.x + 2, y: $0.y + $0.height / 2) }
    }

    // MARK: Editing

    /// Adds a state inside `parent` (nil: top level) at `point` (nil: a free spot) and selects it.
    @discardableResult
    func addState(parent parentID: String?, at point: CGPoint? = nil) -> String? {
        var newID: String?
        delegate?.chartEdit("Add State") { chart in
            let id = chart.uniqueName("State")
            let parent = parentID.flatMap { chart.state($0) }
            let siblings = parent?.children ?? chart.states
            let size = CGSize(width: 90, height: 60)
            var origin: CGPoint
            if let point {
                origin = CGPoint(x: point.x - size.width / 2, y: point.y - size.height / 2)
            } else if let parent {
                let right = siblings.map { $0.x + $0.width }.max() ?? parent.x
                origin = CGPoint(x: siblings.isEmpty ? parent.x + 20 : right + 30, y: parent.y + 40)
            } else {
                let right = siblings.map { $0.x + $0.width }.max() ?? 0
                origin = CGPoint(x: siblings.isEmpty ? 40 : right + 40, y: 40)
            }
            origin = CGPoint(x: max(0, (origin.x / grid).rounded() * grid), y: max(0, (origin.y / grid).rounded() * grid))
            let state = ChartState(id: id, x: origin.x, y: origin.y, width: size.width, height: size.height)
            if let parent {
                parent.children.append(state)
                // Grow the parent so the new child fits.
                parent.width = max(parent.width, state.x + state.width + 20 - parent.x)
                parent.height = max(parent.height, state.y + state.height + 20 - parent.y)
            } else {
                chart.states.append(state)
            }
            newID = id
        }
        if let newID { select(.state(newID)) }
        updateSize()
        return newID
    }

    @discardableResult
    func addTransition(from: String, to: String, label: String? = nil) -> Int? {
        guard chart.state(from) != nil, chart.state(to) != nil else { return nil }
        delegate?.chartEdit("Add Transition") { chart in
            chart.transitions.append(ChartTransition(from: from, to: to, label: label, points: nil))
        }
        let index = chart.transitions.count - 1
        select(.transition(index))
        return index
    }

    /// Makes `id` the default state of its level, replacing an existing default transition there.
    func setDefault(_ id: String) {
        guard chart.state(id) != nil else { return }
        delegate?.chartEdit("Set Default Transition") { chart in
            let level = chart.parent(of: id)?.id
            let existing = chart.transitions.firstIndex { $0.isDefault && chart.parent(of: $0.to)?.id == level
                && chart.state($0.to) != nil }
            if let existing { chart.transitions[existing].to = id } else {
                chart.transitions.append(ChartTransition(from: nil, to: id, label: nil, points: nil))
            }
        }
        if let index = chart.transitions.firstIndex(where: { $0.isDefault && $0.to == id }) { select(.transition(index)) }
    }

    func setLabel(_ index: Int, _ label: String) {
        guard chart.transitions.indices.contains(index) else { return }
        let trimmed = label.trimmingCharacters(in: .whitespacesAndNewlines)
        let value: String? = trimmed.isEmpty ? nil : trimmed
        guard chart.transitions[index].label != value else { return }
        delegate?.chartEdit("Edit Transition Label") { $0.transitions[index].label = value }
        select(.transition(index))
    }

    func deleteSelection() {
        switch selection {
        case let .state(id):
            delegate?.chartEdit("Delete State") { $0.removeState(id) }
        case let .transition(index):
            guard chart.transitions.indices.contains(index) else { return }
            delegate?.chartEdit("Delete Transition") { $0.transitions.remove(at: index) }
        case .none:
            NSSound.beep()
            return
        }
        select(.none)
    }

    @objc func delete(_ sender: Any?) { deleteSelection() }

    // MARK: Events

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let point = convert(event.locationInWindow, from: nil)
        let hitState = state(at: point)
        if event.clickCount == 2 {
            drag = .none
            if let index = transition(at: point) {
                select(.transition(index))
                delegate?.chartEditTransition(index)
            } else if let hitState {
                select(.state(hitState.id))
                delegate?.chartEditState(hitState.id)
            } else {
                addState(parent: nil, at: point)
            }
            return
        }
        if let state = selectedState, onResizeHandle(state, point) {
            drag = .resize(id: state.id, start: point, origin: state.frame)
            return
        }
        if let index = transition(at: point), hitState.map({ !$0.frame.insetBy(dx: border, dy: border).contains(point) }) ?? true {
            select(.transition(index))
            drag = .none
            return
        }
        guard let hitState else {
            select(.none)
            drag = .none
            return
        }
        if onBorder(hitState, point) {
            // Dragging from a state's border draws a new transition.
            select(.state(hitState.id))
            drag = .transition(from: hitState.id, start: point, current: point)
            return
        }
        select(.state(hitState.id))
        var origins: [String: CGPoint] = [:]
        for item in hitState.allStates { origins[item.id] = item.frame.origin }
        drag = .move(id: hitState.id, start: point, origins: origins, moved: false)
    }

    override func mouseDragged(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        switch drag {
        case .none:
            return
        case let .move(id, start, origins, _):
            let dx = ((point.x - start.x) / grid).rounded() * grid
            let dy = ((point.y - start.y) / grid).rounded() * grid
            for state in chart.allStates {
                guard let origin = origins[state.id] else { continue }
                state.x = origin.x + dx
                state.y = origin.y + dy
            }
            drag = .move(id: id, start: start, origins: origins, moved: dx != 0 || dy != 0)
        case let .resize(id, start, origin):
            guard let state = chart.state(id) else { return }
            state.width = max(40, ((origin.width + point.x - start.x) / grid).rounded() * grid)
            state.height = max(30, ((origin.height + point.y - start.y) / grid).rounded() * grid)
        case let .transition(from, start, _):
            drag = .transition(from: from, start: start, current: point)
        }
        autoscroll(with: event)
        needsDisplay = true
    }

    override func mouseUp(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        let finished = drag
        drag = .none
        switch finished {
        case let .move(id, _, origins, moved):
            guard moved, let state = chart.state(id), let origin = origins[id] else { break }
            let dx = state.x - origin.x, dy = state.y - origin.y
            // Put the states back and apply the move as one undoable change (with reparenting).
            for item in chart.allStates { if let start = origins[item.id] { item.x = start.x; item.y = start.y } }
            moveState(id, dx: dx, dy: dy)
        case let .resize(id, _, origin):
            guard let state = chart.state(id), state.frame != origin else { break }
            let final = state.frame
            state.frame = origin
            delegate?.chartEdit("Resize State") { $0.state(id)?.frame = final }
        case let .transition(from, start, _):
            guard hypot(point.x - start.x, point.y - start.y) > 4 || state(at: point)?.id != from else { break }
            if let target = state(at: point) { addTransition(from: from, to: target.id) }
        case .none:
            break
        }
        updateSize()
        needsDisplay = true
    }

    /// Moves a state with its descendants; dropping it completely inside another state makes it a child there,
    /// dropping it outside its parent moves it up.
    func moveState(_ id: String, dx: CGFloat, dy: CGFloat) {
        delegate?.chartEdit("Move State") { chart in
            guard let state = chart.state(id) else { return }
            state.offset(dx: dx, dy: dy)
            let excluded = Set(state.allStates.map(\.id))
            let container = chart.allStates.filter { !excluded.contains($0.id) && $0.frame.contains(state.frame) }
                .min { $0.width * $0.height < $1.width * $1.height }
            if container?.id != chart.parent(of: id)?.id, let moved = chart.detach(id) {
                if let container { container.children.append(moved) } else { chart.states.append(moved) }
            }
        }
    }

    override func keyDown(with event: NSEvent) {
        switch event.keyCode {
        case 51, 117: deleteSelection()
        case 53: select(.none)
        case 36, 76:
            switch selection {
            case let .state(id): delegate?.chartEditState(id)
            case let .transition(index): delegate?.chartEditTransition(index)
            case .none: break
            }
        default: super.keyDown(with: event)
        }
    }

    // MARK: Context menu

    private var menuPoint = CGPoint.zero

    override func menu(for event: NSEvent) -> NSMenu? {
        let point = convert(event.locationInWindow, from: nil)
        menuPoint = point
        let menu = NSMenu()
        menu.autoenablesItems = false
        func add(_ title: String, _ action: Selector, on: Bool = false) {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
            item.target = self
            item.state = on ? .on : .off
            menu.addItem(item)
        }
        if let index = transition(at: point) {
            select(.transition(index))
            add("Edit Label…", #selector(menuEdit))
            menu.addItem(.separator())
            add("Delete Transition", #selector(delete(_:)))
        } else if let state = state(at: point) {
            select(.state(state.id))
            add("Edit State…", #selector(menuEdit))
            add("Add Child State", #selector(menuAddChild))
            add("Set as Default State", #selector(menuSetDefault))
            menu.addItem(.separator())
            add("Parallel Decomposition", #selector(menuToggleParallel), on: state.isParallel)
            add("History", #selector(menuToggleHistory), on: state.hasHistory)
            menu.addItem(.separator())
            add("Delete State", #selector(delete(_:)))
        } else {
            select(.none)
            add("Add State", #selector(menuAddState))
        }
        return menu
    }

    @objc private func menuEdit() {
        switch selection {
        case let .state(id): delegate?.chartEditState(id)
        case let .transition(index): delegate?.chartEditTransition(index)
        case .none: break
        }
    }

    @objc private func menuAddState() { addState(parent: nil, at: menuPoint) }
    @objc func menuAddChild() { if let state = selectedState { addState(parent: state.id) } }
    @objc private func menuSetDefault() { if let state = selectedState { setDefault(state.id) } }

    @objc func menuToggleParallel() {
        guard let id = selectedState?.id else { return }
        delegate?.chartEdit("Change Decomposition") { chart in
            guard let state = chart.state(id) else { return }
            state.decomposition = state.isParallel ? "exclusive" : "parallel"
        }
        needsDisplay = true
    }

    @objc private func menuToggleHistory() {
        guard let id = selectedState?.id else { return }
        delegate?.chartEdit("Change History") { chart in
            guard let state = chart.state(id) else { return }
            state.history = state.hasHistory ? "false" : "true"
        }
        needsDisplay = true
    }

    // MARK: Drawing

    override func draw(_ dirtyRect: NSRect) {
        NSColor.textBackgroundColor.setFill()
        dirtyRect.fill()
        for (index, state) in chart.states.enumerated() {
            drawState(state, depth: 0, dashed: false, order: index + 1, showOrder: false)
        }
        for (index, transition) in chart.transitions.enumerated() {
            guard let shape = shape(of: transition) else { continue }
            let selected = selection == .transition(index)
            let color: NSColor = selected ? .controlAccentColor : .labelColor.withAlphaComponent(0.8)
            color.setStroke()
            shape.path.lineWidth = selected ? 2 : 1.2
            shape.path.stroke()
            let arrow = NSBezierPath()
            arrow.move(to: shape.end)
            arrow.line(to: CGPoint(x: shape.end.x - 9 * cos(shape.angle - 0.4), y: shape.end.y - 9 * sin(shape.angle - 0.4)))
            arrow.line(to: CGPoint(x: shape.end.x - 9 * cos(shape.angle + 0.4), y: shape.end.y - 9 * sin(shape.angle + 0.4)))
            arrow.close()
            color.setFill()
            arrow.fill()
            if let dot = shape.dot {
                NSBezierPath(ovalIn: CGRect(x: dot.x - 3.5, y: dot.y - 3.5, width: 7, height: 7)).fill()
            }
            if let label = transition.label, let frame = labelFrame(transition, shape) {
                NSColor.textBackgroundColor.withAlphaComponent(0.85).setFill()
                frame.fill()
                var attributes = Self.labelAttributes
                attributes[.foregroundColor] = selected ? NSColor.controlAccentColor : NSColor.labelColor
                (label as NSString).draw(at: CGPoint(x: frame.minX + 2, y: frame.minY + 1), withAttributes: attributes)
            }
        }
        if case let .transition(from, _, current) = drag, let source = chart.state(from) {
            let start = borderPoint(source.frame, toward: current)
            let path = NSBezierPath()
            path.move(to: start)
            path.line(to: current)
            path.setLineDash([4, 3], count: 2, phase: 0)
            path.lineWidth = 1.2
            NSColor.controlAccentColor.setStroke()
            path.stroke()
        }
        if chart.states.isEmpty {
            let text = "Double-click to add a state, or use Add State." as NSString
            let attributes: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 13), .foregroundColor: NSColor.tertiaryLabelColor,
            ]
            let size = text.size(withAttributes: attributes)
            text.draw(at: CGPoint(x: visibleRect.midX - size.width / 2, y: visibleRect.midY - size.height / 2),
                      withAttributes: attributes)
        }
    }

    private func drawState(_ state: ChartState, depth: Int, dashed: Bool, order: Int, showOrder: Bool) {
        let rect = state.frame
        let selected = selection == .state(state.id)
        let path = NSBezierPath(roundedRect: rect, xRadius: 9, yRadius: 9)
        NSColor.controlBackgroundColor.setFill()
        path.fill()
        NSColor.controlAccentColor.withAlphaComponent(0.04 * CGFloat(min(depth + 1, 4))).setFill()
        path.fill()
        path.lineWidth = selected ? 2.2 : 1.2
        if dashed { path.setLineDash([6, 4], count: 2, phase: 0) }
        (selected ? NSColor.controlAccentColor : NSColor.labelColor).setStroke()
        path.stroke()

        var y = rect.minY + 4
        let name = showOrder ? "\(state.id)  \(order)" : state.id
        let nameAttributes: [NSAttributedString.Key: Any] = [
            .font: NSFont.boldSystemFont(ofSize: 11), .foregroundColor: NSColor.labelColor,
        ]
        drawLine(name, x: rect.minX + 8, y: &y, maxWidth: rect.width - 16, attributes: nameAttributes)
        let actionAttributes: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 9.5, weight: .regular), .foregroundColor: NSColor.secondaryLabelColor,
        ]
        let limit = state.children.map(\.y).min() ?? rect.maxY - 4
        for (title, text) in [("entry", state.entry), ("during", state.during), ("exit", state.exit)] {
            guard let text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { continue }
            for (number, row) in text.split(whereSeparator: \.isNewline).enumerated() {
                guard y + 12 <= limit else { break }
                let shown = (number == 0 ? "\(title): " : "  ") + row.trimmingCharacters(in: .whitespaces)
                drawLine(shown, x: rect.minX + 8, y: &y, maxWidth: rect.width - 16, attributes: actionAttributes)
            }
        }
        if state.hasHistory {
            let circle = CGRect(x: rect.minX + 6, y: rect.maxY - 20, width: 14, height: 14)
            NSColor.labelColor.setStroke()
            NSBezierPath(ovalIn: circle).stroke()
            ("H" as NSString).draw(at: CGPoint(x: circle.minX + 3.5, y: circle.minY + 0.5), withAttributes: [
                .font: NSFont.systemFont(ofSize: 9, weight: .semibold), .foregroundColor: NSColor.labelColor,
            ])
        }
        if selected {
            NSColor.controlAccentColor.setFill()
            CGRect(x: rect.maxX - 7, y: rect.maxY - 7, width: 7, height: 7).fill()
        }
        for (index, child) in state.children.enumerated() {
            drawState(child, depth: depth + 1, dashed: state.isParallel, order: index + 1, showOrder: state.isParallel)
        }
    }

    private func drawLine(_ text: String, x: CGFloat, y: inout CGFloat, maxWidth: CGFloat,
                          attributes: [NSAttributedString.Key: Any]) {
        var shown = text
        var size = (shown as NSString).size(withAttributes: attributes)
        while size.width > maxWidth && shown.count > 2 {
            shown = String(shown.dropLast(2)) + "…"
            size = (shown as NSString).size(withAttributes: attributes)
        }
        (shown as NSString).draw(at: CGPoint(x: x, y: y), withAttributes: attributes)
        y += size.height
    }
}

extension ChartCanvasView: NSMenuItemValidation {
    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        if menuItem.action == #selector(delete(_:)) { return selection != .none }
        return true
    }
}
