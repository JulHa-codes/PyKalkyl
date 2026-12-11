import AppKit

extension NSPasteboard.PasteboardType {
    /// Block type dragged from the library sidebar onto the canvas.
    static let modelBlockType = NSPasteboard.PasteboardType("org.pykalkyl.model-block-type")
    /// Copied blocks with their inner lines, as a version 2 model XML fragment.
    static let modelFragment = NSPasteboard.PasteboardType("org.pykalkyl.model-fragment")
}

protocol ModelCanvasDelegate: AnyObject {
    var library: ModelLibrary { get }
    /// XML snapshot of the whole document, taken before a change.
    func canvasSnapshot() -> String
    /// Registers an undoable change that started from `before`.
    func canvasDidChange(_ actionName: String, before: String)
    func canvasOpen(_ block: ModelBlock)
    /// Shows the parameter dialog (also for submodels, unlike `canvasOpen`).
    func canvasShowParameters(_ block: ModelBlock)
    func canvasInsert(type: String, at point: CGPoint)
    func canvasSelectionChanged()
}

/// Draws and edits one system of a block diagram. Coordinates are flipped
/// (origin top left) and match the XML layout attributes.
final class ModelCanvasView: NSView {
    weak var delegate: ModelCanvasDelegate?
    var system = ModelSystem() {
        didSet {
            selection.removeAll()
            selectedLine = nil
            updateSize()
            needsDisplay = true
        }
    }
    private(set) var selection: Set<String> = []
    private(set) var selectedLine: Int?
    /// Blocks of this system named by validation or simulation errors.
    var errorIDs: Set<String> = [] { didSet { needsDisplay = true } }
    /// Signal widths of this system from `model_validate`, keyed by "block:output".
    var signalWidths: [String: Int] = [:] { didSet { needsDisplay = true } }
    /// Pasteboard used by copy and paste (the general one unless a test sets another).
    var pasteboard = NSPasteboard.general
    private var pasteCount = 0
    private var pasteChangeCount = -1

    private struct SegmentGrab {
        let index: Int
        let segment: Int
        let path: [CGPoint]
    }

    private enum Drag {
        case none
        case move(start: CGPoint, origins: [String: CGPoint], routes: [Int: [Double]], before: String, moved: Bool)
        /// Sideways drag of a segment; branch lines running along it move together.
        case segment(lines: [SegmentGrab], start: CGPoint, before: String, moved: Bool)
        /// New line from an output port, or from a point on an existing line (`origin`, a branch).
        case line(from: String, output: Int, current: CGPoint, origin: CGPoint?)
        case reverseLine(to: String, input: Int, current: CGPoint)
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
        registerForDraggedTypes([.modelBlockType])
        setAccessibilityRole(.group)
        setAccessibilityLabel("Block diagram")
    }

    required init?(coder: NSCoder) { nil }

    private var library: ModelLibrary { delegate?.library ?? .builtin }

    // MARK: Geometry

    func ports(_ block: ModelBlock) -> (inputs: Int, outputs: Int) { library.ports(of: block) }

    /// Port position on the block edge: inputs on the edge the signal enters, outputs on the opposite edge.
    /// Ports run top to bottom on vertical edges and left to right on horizontal edges.
    private func portPoint(_ block: ModelBlock, _ index: Int, count: Int, input: Bool) -> CGPoint {
        let fraction = (CGFloat(index) - 0.5) / CGFloat(max(count, 1))
        switch (block.direction, input) {
        case (.right, true), (.left, false): return CGPoint(x: block.x, y: block.y + block.height * fraction)
        case (.right, false), (.left, true): return CGPoint(x: block.x + block.width, y: block.y + block.height * fraction)
        case (.down, true), (.up, false): return CGPoint(x: block.x + block.width * fraction, y: block.y)
        case (.down, false), (.up, true): return CGPoint(x: block.x + block.width * fraction, y: block.y + block.height)
        }
    }

    func inputPoint(_ block: ModelBlock, _ index: Int) -> CGPoint {
        portPoint(block, index, count: ports(block).inputs, input: true)
    }

    func outputPoint(_ block: ModelBlock, _ index: Int) -> CGPoint {
        portPoint(block, index, count: ports(block).outputs, input: false)
    }

    /// Orthogonal route between two ports leaving along `exit` and entering along `entry` (any orientation).
    private func route(_ start: CGPoint, exit: CGVector, _ end: CGPoint, entry: CGVector) -> [CGPoint] {
        let stub: CGFloat = 14
        let a = CGPoint(x: start.x + exit.dx * stub, y: start.y + exit.dy * stub)
        let b = CGPoint(x: end.x - entry.dx * stub, y: end.y - entry.dy * stub)
        var points = [start, a]
        let exitHorizontal = exit.dx != 0, entryHorizontal = entry.dx != 0
        switch (exitHorizontal, entryHorizontal) {
        case (true, true):
            let middle = ((a.x + b.x) / 2).rounded()
            points += [CGPoint(x: middle, y: a.y), CGPoint(x: middle, y: b.y)]
        case (false, false):
            let middle = ((a.y + b.y) / 2).rounded()
            points += [CGPoint(x: a.x, y: middle), CGPoint(x: b.x, y: middle)]
        case (true, false):
            points.append(CGPoint(x: b.x, y: a.y))
        case (false, true):
            points.append(CGPoint(x: a.x, y: b.y))
        }
        points += [b, end]
        // Drop repeated and collinear points.
        var result: [CGPoint] = []
        for point in points {
            if let last = result.last, last == point { continue }
            if result.count >= 2 {
                let p = result[result.count - 2], q = result[result.count - 1]
                if (p.x == q.x && q.x == point.x) || (p.y == q.y && q.y == point.y) { result.removeLast() }
            }
            result.append(point)
        }
        return result
    }

    /// Route of a line between two blocks; rotated or flipped blocks use the general router.
    private func route(_ start: CGPoint, _ end: CGPoint, source: ModelBlock?, target: ModelBlock?) -> [CGPoint] {
        let exit = source?.direction ?? target?.direction ?? .right
        let entry = target?.direction ?? exit
        if exit != .right || entry != .right {
            return route(start, exit: exit.vector, end, entry: entry.vector)
        }
        if end.x >= start.x + 20 {
            let middle = ((start.x + end.x) / 2).rounded()
            return [start, CGPoint(x: middle, y: start.y), CGPoint(x: middle, y: end.y), end]
        }
        // Feedback: leave to the right, run below both blocks and enter from the left.
        let bottom = max(source.map { $0.y + $0.height } ?? start.y, target.map { $0.y + $0.height } ?? end.y) + 24
        return [start, CGPoint(x: start.x + 14, y: start.y), CGPoint(x: start.x + 14, y: bottom),
                CGPoint(x: end.x - 14, y: bottom), CGPoint(x: end.x - 14, y: end.y), end]
    }

    /// Routes of all lines. Lines leaving the same output share a trunk and one vertical
    /// branch line, so a fan-out is drawn as a tree of branch lines.
    func routes() -> [Int: [CGPoint]] {
        var groups: [String: [Int]] = [:]
        var order: [String] = []
        for (index, line) in system.connections.enumerated() {
            let key = "\(line.from):\(line.output)"
            if groups[key] == nil { order.append(key) }
            groups[key, default: []].append(index)
        }
        var result: [Int: [CGPoint]] = [:]
        for key in order {
            let indices = groups[key] ?? []
            guard let first = indices.first, let source = system.block(system.connections[first].from) else { continue }
            let start = outputPoint(source, system.connections[first].output)
            let rotated = source.direction != .right || indices.contains {
                system.block(system.connections[$0].to).map { $0.direction != .right } ?? false
            }
            if indices.count == 1 || rotated {
                for index in indices {
                    let line = system.connections[index]
                    guard let target = system.block(line.to) else { continue }
                    result[index] = route(start, inputPoint(target, line.input), source: source, target: target)
                }
                continue
            }
            let targets = indices.compactMap { index -> (Int, ModelBlock, CGPoint)? in
                let line = system.connections[index]
                guard let target = system.block(line.to) else { return nil }
                return (index, target, inputPoint(target, line.input))
            }
            let forward = targets.filter { $0.2.x >= start.x + 20 }
            let branchX = (start.x + (forward.isEmpty ? 14 : max(10, (forward.map { $0.2.x - start.x }.min() ?? 20) / 2)))
                .rounded()
            for (index, target, end) in targets {
                if end.x >= start.x + 20 {
                    result[index] = [start, CGPoint(x: branchX, y: start.y), CGPoint(x: branchX, y: end.y), end]
                } else {
                    let bottom = max(source.y + source.height, target.y + target.height) + 24
                    result[index] = [start, CGPoint(x: branchX, y: start.y), CGPoint(x: branchX, y: bottom),
                                     CGPoint(x: end.x - 14, y: bottom), CGPoint(x: end.x - 14, y: end.y), end]
                }
            }
        }
        // Lines the user has pulled into shape.
        for (index, line) in system.connections.enumerated() where !line.route.isEmpty {
            guard let source = system.block(line.from), let target = system.block(line.to),
                  let points = ModelLineRoute.points(
                    line.route, start: outputPoint(source, line.output), end: inputPoint(target, line.input),
                    exitHorizontal: !source.direction.isVertical, entryHorizontal: !target.direction.isVertical)
            else { continue }
            result[index] = ModelLineRoute.clean(points)
        }
        return result
    }

    /// Branch points: where three or more line arms of one fan-out meet.
    func branchPoints(_ routes: [Int: [CGPoint]]) -> [CGPoint] {
        var groups: [String: [[CGPoint]]] = [:]
        for (index, points) in routes {
            let line = system.connections[index]
            groups["\(line.from):\(line.output)", default: []].append(points)
        }
        var dots: [CGPoint] = []
        for paths in groups.values where paths.count > 1 {
            let segments = paths.flatMap { zip($0, $0.dropFirst()).map { ($0, $1) } }
            var candidates: [CGPoint] = []
            for path in paths { for point in path where !candidates.contains(point) { candidates.append(point) } }
            for point in candidates {
                var arms = Set<Int>()  // 0 left, 1 right, 2 up, 3 down
                for (a, b) in segments {
                    if a.y == b.y, a.y == point.y, min(a.x, b.x) <= point.x, point.x <= max(a.x, b.x), a.x != b.x {
                        if min(a.x, b.x) < point.x { arms.insert(0) }
                        if max(a.x, b.x) > point.x { arms.insert(1) }
                    } else if a.x == b.x, a.x == point.x, min(a.y, b.y) <= point.y, point.y <= max(a.y, b.y), a.y != b.y {
                        if min(a.y, b.y) < point.y { arms.insert(2) }
                        if max(a.y, b.y) > point.y { arms.insert(3) }
                    }
                }
                if arms.count >= 3 { dots.append(point) }
            }
        }
        return dots
    }

    private func block(at point: CGPoint) -> ModelBlock? {
        system.blocks.last { $0.frame.insetBy(dx: -2, dy: -2).contains(point) }
    }

    private func outputPort(at point: CGPoint) -> (ModelBlock, Int)? {
        for block in system.blocks.reversed() {
            let count = ports(block).outputs
            guard count > 0 else { continue }
            for index in 1...count where hypot(outputPoint(block, index).x - point.x,
                                               outputPoint(block, index).y - point.y) <= 8 {
                return (block, index)
            }
        }
        return nil
    }

    private func inputPort(at point: CGPoint) -> (ModelBlock, Int)? {
        for block in system.blocks.reversed() {
            let count = ports(block).inputs
            guard count > 0 else { continue }
            for index in 1...count where hypot(inputPoint(block, index).x - point.x,
                                               inputPoint(block, index).y - point.y) <= 8 {
                return (block, index)
            }
        }
        return nil
    }

    private func line(at point: CGPoint) -> Int? {
        let all = routes()
        for index in system.connections.indices.reversed() {
            guard let points = all[index] else { continue }
            for (a, b) in zip(points, points.dropFirst()) where distance(point, a, b) <= 4 { return index }
        }
        return nil
    }

    /// The segment of line `index` under `point` in the cleaned path of that line.
    private func segment(of index: Int, at point: CGPoint) -> (segment: Int, path: [CGPoint])? {
        guard let points = routes()[index] else { return nil }
        let path = ModelLineRoute.clean(points)
        let hits = zip(path, path.dropFirst()).enumerated().map { ($0.offset, distance(point, $0.element.0, $0.element.1)) }
        guard let best = hits.min(by: { $0.1 < $1.1 }), best.1 <= 5 else { return nil }
        return (best.0, path)
    }

    /// The grabbed segment of line `index` and of every line from the same output that runs along it.
    private func grabs(of index: Int, at point: CGPoint) -> [SegmentGrab] {
        guard let hit = segment(of: index, at: point) else { return [] }
        let line = system.connections[index]
        let horizontal = abs(hit.path[hit.segment].y - hit.path[hit.segment + 1].y) < 0.01
        let level = horizontal ? hit.path[hit.segment].y : hit.path[hit.segment].x
        return system.connections.indices.compactMap { other in
            let candidate = system.connections[other]
            guard candidate.from == line.from, candidate.output == line.output,
                  let found = segment(of: other, at: point) else { return nil }
            let a = found.path[found.segment], b = found.path[found.segment + 1]
            guard horizontal ? abs(a.y - level) < 0.01 && abs(b.y - level) < 0.01
                             : abs(a.x - level) < 0.01 && abs(b.x - level) < 0.01 else { return nil }
            return SegmentGrab(index: other, segment: found.segment, path: found.path)
        }
    }

    private func dragSegments(_ grabbed: [SegmentGrab], delta: CGPoint) {
        guard let first = grabbed.first else { return }
        let a = first.path[first.segment], b = first.path[first.segment + 1]
        let horizontal = abs(a.y - b.y) < 0.01
        var value = ((horizontal ? a.y + delta.y : a.x + delta.x) / 5).rounded() * 5
        // Snap to the ports, so a line can be pulled straight again.
        let ports = grabbed.flatMap { [$0.path.first, $0.path.last].compactMap { $0 } }
        if let port = ports.map({ horizontal ? $0.y : $0.x }).first(where: { abs($0 - value) <= 5 }) { value = port }
        for grab in grabbed where system.connections.indices.contains(grab.index) {
            let line = system.connections[grab.index]
            guard let source = system.block(line.from), let target = system.block(line.to) else { continue }
            system.connections[grab.index].route = ModelLineRoute.route(
                ModelLineRoute.moving(grab.path, segment: grab.segment, to: max(0, value)),
                exitHorizontal: !source.direction.isVertical, entryHorizontal: !target.direction.isVertical)
        }
    }

    /// Lines from the same output as line `index` that have a hand-adjusted route.
    private func adjustedBranches(_ index: Int) -> [Int] {
        guard system.connections.indices.contains(index) else { return [] }
        let line = system.connections[index]
        return system.connections.indices.filter {
            let other = system.connections[$0]
            return other.from == line.from && other.output == line.output && !other.route.isEmpty
        }
    }

    func resetLineRoute(_ index: Int) {
        let branches = adjustedBranches(index)
        guard !branches.isEmpty else { return }
        change("Reset Line Route") { for branch in branches { system.connections[branch].route = [] } }
    }

    @objc private func menuResetRoute() { if let selectedLine { resetLineRoute(selectedLine) } }

    /// Stored routes of the lines that move along with `ids` (both ends selected).
    private func routes(inside ids: Set<String>) -> [Int: [Double]] {
        var result: [Int: [Double]] = [:]
        for (index, line) in system.connections.enumerated()
        where !line.route.isEmpty && ids.contains(line.from) && ids.contains(line.to) {
            result[index] = line.route
        }
        return result
    }

    private func moveRoutes(_ originals: [Int: [Double]], by delta: CGPoint) {
        for (index, route) in originals where system.connections.indices.contains(index) {
            let vertical = system.block(system.connections[index].from)?.direction.isVertical ?? false
            system.connections[index].route = ModelLineRoute.offset(route, by: delta, exitHorizontal: !vertical)
        }
    }

    /// Nearest point on a line's route, used as the start of a branch.
    private func nearestPoint(on index: Int, to point: CGPoint) -> CGPoint {
        guard let points = routes()[index] else { return point }
        var best = point, bestDistance = CGFloat.infinity
        for (a, b) in zip(points, points.dropFirst()) {
            let dx = b.x - a.x, dy = b.y - a.y
            let length = dx * dx + dy * dy
            let t = length == 0 ? 0 : max(0, min(1, ((point.x - a.x) * dx + (point.y - a.y) * dy) / length))
            let candidate = CGPoint(x: a.x + t * dx, y: a.y + t * dy)
            let d = hypot(candidate.x - point.x, candidate.y - point.y)
            if d < bestDistance { bestDistance = d; best = candidate }
        }
        return best
    }

    private func distance(_ p: CGPoint, _ a: CGPoint, _ b: CGPoint) -> CGFloat {
        let dx = b.x - a.x, dy = b.y - a.y
        let length = dx * dx + dy * dy
        let t = length == 0 ? 0 : max(0, min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / length))
        return hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy))
    }

    /// Bounding box of all blocks.
    var contentBounds: CGRect {
        system.blocks.reduce(CGRect.null) { $0.union($1.frame) }
    }

    func updateSize() {
        let content = contentBounds.isNull ? .zero : contentBounds
        let visible = enclosingScrollView?.contentView.bounds.size ?? .zero
        let size = NSSize(width: max(content.maxX + 400, visible.width, 1600),
                          height: max(content.maxY + 400, visible.height, 1200))
        if frame.size != size { setFrameSize(size) }
    }

    // MARK: Selection

    func select(_ ids: Set<String>, line: Int? = nil) {
        selection = ids
        selectedLine = line
        needsDisplay = true
        delegate?.canvasSelectionChanged()
    }

    override func selectAll(_ sender: Any?) { select(Set(system.blocks.map(\.id))) }

    // MARK: Editing

    private func change(_ name: String, _ body: () -> Void) {
        guard let delegate else { return }
        let before = delegate.canvasSnapshot()
        body()
        delegate.canvasDidChange(name, before: before)
        updateSize()
        needsDisplay = true
    }

    func deleteSelection() {
        guard !selection.isEmpty || selectedLine != nil else { NSSound.beep(); return }
        let name = selection.isEmpty ? "Delete Line" : "Delete"
        change(name) {
            if let selectedLine, system.connections.indices.contains(selectedLine) {
                system.connections.remove(at: selectedLine)
            }
            system.remove(ids: selection)
        }
        select([])
    }

    @objc func delete(_ sender: Any?) { deleteSelection() }

    // MARK: Clipboard

    /// Writes the selected blocks and the lines between them to the pasteboard.
    @discardableResult
    func copySelection() -> Bool {
        guard !selection.isEmpty else { return false }
        let xml = ModelDocument.fragmentXML(system.fragment(ids: selection))
        pasteboard.clearContents()
        pasteboard.declareTypes([.modelFragment, .string], owner: nil)
        pasteboard.setString(xml, forType: .modelFragment)
        pasteboard.setString(xml, forType: .string)
        pasteCount = 0
        pasteChangeCount = pasteboard.changeCount
        return true
    }

    var canPaste: Bool { pasteboard.availableType(from: [.modelFragment]) != nil }

    /// Inserts the pasteboard fragment with new IDs; repeated pastes are staggered.
    @discardableResult
    func pasteFragment() -> [String] {
        guard let xml = pasteboard.string(forType: .modelFragment),
              let fragment = ModelDocument.fragment(fromXML: xml), !fragment.blocks.isEmpty else {
            NSSound.beep()
            return []
        }
        if pasteboard.changeCount != pasteChangeCount {
            pasteChangeCount = pasteboard.changeCount
            pasteCount = 0
        }
        pasteCount += 1
        let shift = CGFloat(pasteCount) * 20
        var added: [String] = []
        change(fragment.blocks.count == 1 ? "Paste Block" : "Paste Blocks") {
            added = system.paste(fragment, offset: CGPoint(x: shift, y: shift))
        }
        select(Set(added))
        return added
    }

    @objc func copy(_ sender: Any?) {
        if !copySelection() { NSSound.beep() }
    }

    @objc func cut(_ sender: Any?) {
        guard copySelection() else { NSSound.beep(); return }
        change(selection.count == 1 ? "Cut Block" : "Cut Blocks") { system.remove(ids: selection) }
        select([])
    }

    @objc func paste(_ sender: Any?) { pasteFragment() }

    /// Copies and pastes the selection in one step without touching the pasteboard.
    @objc func duplicate(_ sender: Any?) { duplicateSelection() }

    @discardableResult
    func duplicateSelection() -> [String] {
        guard !selection.isEmpty else { NSSound.beep(); return [] }
        let fragment = system.fragment(ids: selection)
        var added: [String] = []
        change("Duplicate") { added = system.paste(fragment, offset: CGPoint(x: 20, y: 20)) }
        select(Set(added))
        return added
    }

    func connect(from source: String, output: Int, to target: String, input: Int) {
        change("Connect") {
            system.connections.removeAll { $0.to == target && $0.input == input }
            system.connections.append(ModelConnection(from: source, output: output, to: target, input: input))
        }
        select([], line: system.connections.count - 1)
    }

    // MARK: Orientation (M31, section 6)

    @objc func rotateBlocks(_ sender: Any?) { reorient("Rotate") { $0.rotated } }
    @objc func flipBlocks(_ sender: Any?) { reorient("Flip") { $0.flipped } }

    /// Rotates or flips the selected blocks around their centers; a quarter turn swaps width and height.
    func reorient(_ name: String, _ transform: (ModelOrientation) -> ModelOrientation) {
        guard !selection.isEmpty else { NSSound.beep(); return }
        change(selection.count == 1 ? "\(name) Block" : "\(name) Blocks") {
            for block in system.blocks where selection.contains(block.id) {
                let old = block.direction, new = transform(old)
                if old.isVertical != new.isVertical {
                    let center = CGPoint(x: block.x + block.width / 2, y: block.y + block.height / 2)
                    let width = block.height, height = block.width
                    block.frame = CGRect(x: max(0, (center.x - width / 2).rounded()),
                                         y: max(0, (center.y - height / 2).rounded()), width: width, height: height)
                }
                block.orientation = new == .right ? nil : new.rawValue
            }
            for index in system.connections.indices
            where selection.contains(system.connections[index].from) || selection.contains(system.connections[index].to) {
                system.connections[index].route = []
            }
        }
    }

    // MARK: Line labels (M31, section 5)

    /// Sets or clears (`nil` or blank) the name of a line.
    func setLineName(_ index: Int, _ name: String?) {
        guard system.connections.indices.contains(index) else { return }
        let trimmed = name?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let value: String? = trimmed.isEmpty ? nil : trimmed
        guard system.connections[index].name != value else { return }
        change(value == nil ? "Remove Line Name" : "Name Line") { system.connections[index].name = value }
        select([], line: index)
    }

    /// The open line-name sheet (read by the GUI smoke test).
    private(set) var activePrompt: TextPrompt?

    @objc func nameLine(_ sender: Any?) {
        guard let selectedLine else { NSSound.beep(); return }
        editLineName(selectedLine)
    }

    /// Asks for a line name in a sheet ("Name Line…" and double-clicking a line).
    func editLineName(_ index: Int) {
        guard let window, system.connections.indices.contains(index), activePrompt == nil else { return }
        select([], line: index)
        let line = system.connections[index]
        let prompt = TextPrompt(title: "Name Line",
                                message: "Signal name of the line from \(line.from) to \(line.to). Leave empty to remove it.",
                                fields: [("Name:", line.name ?? "")])
        activePrompt = prompt
        prompt.begin(for: window) { [weak self] values in
            guard let self else { return }
            self.activePrompt = nil
            if let values { self.setLineName(index, values[0]) }
        }
    }

    /// Point at half the length of a route (where the line label is drawn).
    func midpoint(_ points: [CGPoint]) -> CGPoint {
        let segments = zip(points, points.dropFirst()).map { ($0, $1, hypot($1.x - $0.x, $1.y - $0.y)) }
        var remaining = segments.reduce(0) { $0 + $1.2 } / 2
        for (a, b, length) in segments {
            if remaining <= length, length > 0 {
                let t = remaining / length
                return CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t)
            }
            remaining -= length
        }
        return points.first ?? .zero
    }

    private static let lineLabelAttributes: [NSAttributedString.Key: Any] = [
        .font: NSFont.systemFont(ofSize: 10), .foregroundColor: NSColor.labelColor,
    ]

    /// Frame of a line's name label (above its midpoint), nil for unnamed lines.
    func lineLabelFrame(_ index: Int, routes all: [Int: [CGPoint]]) -> CGRect? {
        guard system.connections.indices.contains(index), let name = system.connections[index].name,
              let points = all[index], points.count > 1 else { return nil }
        let size = (name as NSString).size(withAttributes: Self.lineLabelAttributes)
        let middle = midpoint(points)
        return CGRect(x: middle.x - size.width / 2 - 3, y: middle.y - size.height - 3,
                      width: size.width + 6, height: size.height + 2)
    }

    private func lineLabel(at point: CGPoint) -> Int? {
        let all = routes()
        return system.connections.indices.reversed().first { lineLabelFrame($0, routes: all)?.contains(point) ?? false }
    }

    private func nudge(dx: CGFloat, dy: CGFloat) {
        guard !selection.isEmpty else { return }
        change("Move") {
            moveRoutes(routes(inside: selection), by: CGPoint(x: dx, y: dy))
            for block in system.blocks where selection.contains(block.id) {
                block.x = max(0, block.x + dx)
                block.y = max(0, block.y + dy)
            }
        }
    }

    // MARK: Events

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let point = convert(event.locationInWindow, from: nil)
        let extend = event.modifierFlags.contains(.shift) || event.modifierFlags.contains(.command)
        if event.clickCount == 2, let block = block(at: point) {
            drag = .none
            delegate?.canvasOpen(block)
            return
        }
        if event.clickCount == 2, let index = lineLabel(at: point) ?? line(at: point) {
            drag = .none
            editLineName(index)
            return
        }
        if let (block, output) = outputPort(at: point) {
            drag = .line(from: block.id, output: output, current: point, origin: nil)
            return
        }
        if let (block, input) = inputPort(at: point) {
            drag = .reverseLine(to: block.id, input: input, current: point)
            return
        }
        if let block = block(at: point) {
            if extend {
                var ids = selection
                if ids.contains(block.id) { ids.remove(block.id) } else { ids.insert(block.id) }
                select(ids)
            } else if !selection.contains(block.id) {
                select([block.id])
            }
            guard let delegate, selection.contains(block.id) else { drag = .none; return }
            var origins: [String: CGPoint] = [:]
            for item in system.blocks where selection.contains(item.id) { origins[item.id] = item.frame.origin }
            drag = .move(start: point, origins: origins, routes: routes(inside: selection),
                         before: delegate.canvasSnapshot(), moved: false)
            return
        }
        if let index = line(at: point) ?? lineLabel(at: point) {
            if event.modifierFlags.contains(.option) {
                // Option-drag from a line starts a branch from the same output.
                beginBranch(from: index, at: point)
                return
            }
            select([], line: index)
            let grabbed = grabs(of: index, at: point)
            if let delegate, !grabbed.isEmpty {
                drag = .segment(lines: grabbed, start: point, before: delegate.canvasSnapshot(), moved: false)
            } else {
                drag = .none
            }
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
        case let .move(start, origins, lines, before, _):
            let dx = ((point.x - start.x) / grid).rounded() * grid
            let dy = ((point.y - start.y) / grid).rounded() * grid
            for block in system.blocks {
                guard let origin = origins[block.id] else { continue }
                block.x = max(0, origin.x + dx)
                block.y = max(0, origin.y + dy)
            }
            moveRoutes(lines, by: CGPoint(x: dx, y: dy))
            drag = .move(start: start, origins: origins, routes: lines, before: before, moved: dx != 0 || dy != 0)
            autoscroll(with: event)
        case let .segment(grabbed, start, before, moved):
            let delta = CGPoint(x: point.x - start.x, y: point.y - start.y)
            guard moved || hypot(delta.x, delta.y) > 3 else { return }
            dragSegments(grabbed, delta: delta)
            drag = .segment(lines: grabbed, start: start, before: before, moved: true)
            autoscroll(with: event)
        case let .line(from, output, _, origin):
            drag = .line(from: from, output: output, current: point, origin: origin)
            autoscroll(with: event)
        case let .reverseLine(to, input, _):
            drag = .reverseLine(to: to, input: input, current: point)
            autoscroll(with: event)
        case let .band(start, _, base):
            drag = .band(start: start, current: point, base: base)
            let rect = CGRect(x: min(start.x, point.x), y: min(start.y, point.y),
                              width: abs(point.x - start.x), height: abs(point.y - start.y))
            selection = base.union(system.blocks.filter { rect.intersects($0.frame) }.map(\.id))
            selectedLine = nil
            autoscroll(with: event)
        case let .pan(start, origin):
            guard let scroll = enclosingScrollView else { return }
            // Measured in window coordinates, which do not move while scrolling.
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
        case let .segment(_, _, before, moved):
            if moved {
                delegate?.canvasDidChange("Move Line", before: before)
                updateSize()
            }
        case let .move(_, _, _, before, moved):
            if moved {
                delegate?.canvasDidChange(selection.count == 1 ? "Move Block" : "Move Blocks", before: before)
                updateSize()
            }
        case let .line(from, output, _, _):
            finishLine(from: from, output: output, at: point)
        case let .reverseLine(to, input, _):
            if let (block, output) = outputPort(at: point) ?? outputPortInside(point) {
                connect(from: block.id, output: output, to: to, input: input)
            }
        case .band:
            delegate?.canvasSelectionChanged()
        case .pan:
            NSCursor.pop()
        case .none:
            break
        }
        needsDisplay = true
    }

    private func finishLine(from: String, output: Int, at point: CGPoint) {
        if let (block, input) = inputPort(at: point) ?? inputPortInside(point) {
            connect(from: from, output: output, to: block.id, input: input)
        }
    }

    private func beginBranch(from index: Int, at point: CGPoint) {
        let line = system.connections[index]
        let origin = nearestPoint(on: index, to: point)
        select([], line: index)
        drag = .line(from: line.from, output: line.output, current: point, origin: origin)
    }

    // MARK: Pointer shape over draggable line segments

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseMoved, .activeInKeyWindow, .inVisibleRect],
                                       owner: self))
    }

    override func mouseMoved(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        if outputPort(at: point) == nil, inputPort(at: point) == nil, block(at: point) == nil,
           let index = line(at: point), let hit = segment(of: index, at: point) {
            let horizontal = abs(hit.path[hit.segment].y - hit.path[hit.segment + 1].y) < 0.01
            (horizontal ? NSCursor.resizeUpDown : NSCursor.resizeLeftRight).set()
        } else {
            NSCursor.arrow.set()
        }
    }

    // MARK: Right mouse: branch drag on lines, context menus

    private var rightDragMoved = false

    override func rightMouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let point = convert(event.locationInWindow, from: nil)
        if block(at: point) == nil, let index = line(at: point) {
            rightDragMoved = false
            beginBranch(from: index, at: point)
            needsDisplay = true
            return
        }
        super.rightMouseDown(with: event)
    }

    override func rightMouseDragged(with event: NSEvent) {
        guard case let .line(from, output, _, origin) = drag else { return super.rightMouseDragged(with: event) }
        let point = convert(event.locationInWindow, from: nil)
        if let origin, hypot(point.x - origin.x, point.y - origin.y) > 4 { rightDragMoved = true }
        drag = .line(from: from, output: output, current: point, origin: origin)
        autoscroll(with: event)
        needsDisplay = true
    }

    override func rightMouseUp(with event: NSEvent) {
        guard case let .line(from, output, _, _) = drag else { return super.rightMouseUp(with: event) }
        drag = .none
        let point = convert(event.locationInWindow, from: nil)
        if rightDragMoved {
            finishLine(from: from, output: output, at: point)
        } else if let index = selectedLine {
            let menu = lineMenu(index)
            NSMenu.popUpContextMenu(menu, with: event, for: self)
        }
        needsDisplay = true
    }

    override func menu(for event: NSEvent) -> NSMenu? {
        let point = convert(event.locationInWindow, from: nil)
        if block(at: point) == nil, let index = line(at: point) ?? lineLabel(at: point) {
            select([], line: index)
            return lineMenu(index)
        }
        guard let block = block(at: point) else {
            let menu = NSMenu()
            let paste = NSMenuItem(title: "Paste", action: #selector(paste(_:)), keyEquivalent: "")
            paste.target = self
            paste.isEnabled = canPaste
            menu.autoenablesItems = false
            menu.addItem(paste)
            let all = NSMenuItem(title: "Select All", action: #selector(selectAll(_:)), keyEquivalent: "")
            all.target = self
            menu.addItem(all)
            return menu
        }
        if !selection.contains(block.id) { select([block.id]) }
        return blockMenu(block)
    }

    private var menuBlock: ModelBlock?

    private func blockMenu(_ block: ModelBlock) -> NSMenu {
        menuBlock = block
        let menu = NSMenu()
        func add(_ title: String, _ action: Selector, key: String = "", modifiers: NSEvent.ModifierFlags = [.command]) {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
            item.keyEquivalentModifierMask = modifiers
            item.target = self
            menu.addItem(item)
        }
        if block.type == "Submodel" { add("Open Submodel", #selector(menuOpen)) }
        if block.type == "StateMachine" { add("Open Chart", #selector(menuOpen)) }
        add("Block Parameters…", #selector(menuParameters))
        menu.addItem(.separator())
        add("Rotate", #selector(rotateBlocks(_:)), key: "r")
        add("Flip", #selector(flipBlocks(_:)), key: "i", modifiers: [.command, .shift])
        menu.addItem(.separator())
        add("Cut", #selector(cut(_:)))
        add("Copy", #selector(copy(_:)))
        add("Duplicate", #selector(duplicate(_:)))
        menu.addItem(.separator())
        add("Delete", #selector(delete(_:)))
        return menu
    }

    func lineMenu(_ index: Int) -> NSMenu {
        let menu = NSMenu()
        let name = NSMenuItem(title: "Name Line…", action: #selector(nameLine(_:)), keyEquivalent: "")
        name.target = self
        menu.addItem(name)
        if !adjustedBranches(index).isEmpty {
            let reset = NSMenuItem(title: "Reset Line Route", action: #selector(menuResetRoute), keyEquivalent: "")
            reset.target = self
            menu.addItem(reset)
        }
        menu.addItem(.separator())
        let item = NSMenuItem(title: "Delete Line", action: #selector(delete(_:)), keyEquivalent: "")
        item.target = self
        menu.addItem(item)
        return menu
    }

    @objc private func menuOpen() { if let menuBlock { delegate?.canvasOpen(menuBlock) } }
    @objc private func menuParameters() { if let menuBlock { delegate?.canvasShowParameters(menuBlock) } }

    /// Dropping a line on a block body picks its first free (else nearest) input.
    private func inputPortInside(_ point: CGPoint) -> (ModelBlock, Int)? {
        guard let block = block(at: point) else { return nil }
        let count = ports(block).inputs
        guard count > 0 else { return nil }
        let used = Set(system.connections.filter { $0.to == block.id }.map(\.input))
        if let free = (1...count).first(where: { !used.contains($0) }) { return (block, free) }
        func gap(_ index: Int) -> CGFloat { hypot(inputPoint(block, index).x - point.x, inputPoint(block, index).y - point.y) }
        let nearest = (1...count).min { gap($0) < gap($1) }
        return nearest.map { (block, $0) }
    }

    private func outputPortInside(_ point: CGPoint) -> (ModelBlock, Int)? {
        guard let block = block(at: point) else { return nil }
        let count = ports(block).outputs
        guard count > 0 else { return nil }
        func gap(_ index: Int) -> CGFloat { hypot(outputPoint(block, index).x - point.x, outputPoint(block, index).y - point.y) }
        let nearest = (1...count).min { gap($0) < gap($1) }
        return nearest.map { (block, $0) }
    }

    override func keyDown(with event: NSEvent) {
        let step: CGFloat = event.modifierFlags.contains(.shift) ? grid : 1
        switch event.keyCode {
        case 51, 117: deleteSelection()
        case 123: nudge(dx: -step, dy: 0)
        case 124: nudge(dx: step, dy: 0)
        case 125: nudge(dx: 0, dy: step)
        case 126: nudge(dx: 0, dy: -step)
        case 36, 76:
            if selection.count == 1, let id = selection.first, let block = system.block(id) {
                delegate?.canvasOpen(block)
            }
        case 53: select([])
        default: super.keyDown(with: event)
        }
    }

    // MARK: Drag and drop from the library

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        sender.draggingPasteboard.string(forType: .modelBlockType) == nil ? [] : .copy
    }

    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation { draggingEntered(sender) }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let type = sender.draggingPasteboard.string(forType: .modelBlockType) else { return false }
        let point = convert(sender.draggingLocation, from: nil)
        delegate?.canvasInsert(type: type, at: point)
        window?.makeFirstResponder(self)
        return true
    }

    // MARK: Drawing

    override func draw(_ dirtyRect: NSRect) {
        Theme.modelBackground.setFill()
        dirtyRect.fill()
        drawGrid(dirtyRect)
        let all = routes()
        var labelled = Set<String>()
        for (index, line) in system.connections.enumerated() {
            guard let points = all[index] else { continue }
            let key = "\(line.from):\(line.output)"
            let width = signalWidths[key] ?? 1
            let base: CGFloat = width > 1 ? 3 : 1.4
            if selectedLine == index {
                drawLine(points, color: Theme.accent.withAlphaComponent(0.22), width: base + 6, arrow: false)
            }
            let color: NSColor = selectedLine == index ? Theme.accent : Theme.wire
            drawLine(points, color: color, width: selectedLine == index ? base + 0.6 : base)
            let fromSubsystem = system.block(line.from)?.type == "Submodel"  // labelled at the port instead
            if width > 1, !fromSubsystem, !labelled.contains(key), let start = points.first {
                labelled.insert(key)
                drawWidthBadge(String(width), at: CGPoint(x: start.x + 14, y: start.y - 9))
            }
        }
        for dot in branchPoints(all) {
            Theme.modelBackground.setFill()
            NSBezierPath(ovalIn: CGRect(x: dot.x - 4.5, y: dot.y - 4.5, width: 9, height: 9)).fill()
            Theme.wire.setFill()
            NSBezierPath(ovalIn: CGRect(x: dot.x - 3, y: dot.y - 3, width: 6, height: 6)).fill()
        }
        for block in system.blocks { drawBlock(block) }
        // Line names last, so blocks never hide them.
        for (index, line) in system.connections.enumerated() {
            guard let name = line.name, let frame = lineLabelFrame(index, routes: all) else { continue }
            Theme.blockFill.setFill()
            let pill = NSBezierPath(roundedRect: frame.insetBy(dx: -1, dy: 0), xRadius: frame.height / 2,
                                    yRadius: frame.height / 2)
            pill.fill()
            pill.lineWidth = 1
            (selectedLine == index ? Theme.accent : Theme.blockStroke.withAlphaComponent(0.3)).setStroke()
            pill.stroke()
            var attributes = Self.lineLabelAttributes
            attributes[.foregroundColor] = selectedLine == index ? Theme.accent : NSColor.labelColor
            (name as NSString).draw(at: CGPoint(x: frame.minX + 3, y: frame.minY + 1), withAttributes: attributes)
        }
        switch drag {
        case let .line(from, output, current, origin):
            if let origin {
                drawLine(route(origin, current, source: nil, target: nil), color: Theme.accent,
                         width: 1.4, dashed: true)
                Theme.accent.setFill()
                NSBezierPath(ovalIn: CGRect(x: origin.x - 3, y: origin.y - 3, width: 6, height: 6)).fill()
            } else if let source = system.block(from) {
                let start = outputPoint(source, output)
                drawLine(route(start, current, source: source, target: nil), color: Theme.accent,
                         width: 1.4, dashed: true)
            }
        case let .reverseLine(to, input, current):
            if let target = system.block(to) {
                let end = inputPoint(target, input)
                drawLine(route(current, end, source: nil, target: target), color: Theme.accent,
                         width: 1.4, dashed: true)
            }
        case let .band(start, current, _):
            let rect = CGRect(x: min(start.x, current.x), y: min(start.y, current.y),
                              width: abs(current.x - start.x), height: abs(current.y - start.y))
            let band = NSBezierPath(roundedRect: rect, xRadius: 4, yRadius: 4)
            Theme.accentSoft.setFill()
            band.fill()
            Theme.accent.setStroke()
            band.setLineDash([5, 3], count: 2, phase: 0)
            band.stroke()
        default:
            break
        }
        if system.blocks.isEmpty {
            let text = "Drag blocks from the library, or double-click a library entry." as NSString
            let attributes: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 13), .foregroundColor: NSColor.tertiaryLabelColor,
            ]
            let visible = visibleRect
            let size = text.size(withAttributes: attributes)
            text.draw(at: CGPoint(x: visible.midX - size.width / 2, y: visible.midY - size.height / 2),
                      withAttributes: attributes)
        }
    }

    /// Dot grid with a stronger dot every fifth step.
    private func drawGrid(_ rect: NSRect) {
        let spacing: CGFloat = 20
        var x = (rect.minX / spacing).rounded(.down) * spacing
        while x <= rect.maxX {
            var y = (rect.minY / spacing).rounded(.down) * spacing
            while y <= rect.maxY {
                let major = Int((x / spacing).rounded()) % 5 == 0 && Int((y / spacing).rounded()) % 5 == 0
                let size: CGFloat = major ? 2.6 : 1.5
                (major ? Theme.modelGrid : Theme.modelGrid.withAlphaComponent(0.55)).setFill()
                NSBezierPath(ovalIn: CGRect(x: x - size / 2, y: y - size / 2, width: size, height: size)).fill()
                y += spacing
            }
            x += spacing
        }
    }

    /// Signal line with rounded bends and an open chevron at the end.
    private func drawLine(_ points: [CGPoint], color: NSColor, width: CGFloat, dashed: Bool = false, arrow: Bool = true) {
        guard let first = points.first, let last = points.last, points.count > 1 else { return }
        let path = NSBezierPath()
        path.move(to: first)
        for index in 1..<points.count {
            let point = points[index]
            if index < points.count - 1 {
                let previous = points[index - 1], next = points[index + 1]
                let room = min(hypot(point.x - previous.x, point.y - previous.y),
                               hypot(next.x - point.x, next.y - point.y)) / 2
                let radius = min(7, room)
                if radius > 0.5 { path.appendArc(from: point, to: next, radius: radius) } else { path.line(to: point) }
            } else {
                path.line(to: point)
            }
        }
        path.lineWidth = width
        path.lineJoinStyle = .round
        path.lineCapStyle = .round
        if dashed { path.setLineDash([5, 4], count: 2, phase: 0) }
        color.setStroke()
        path.stroke()
        guard arrow else { return }
        let previous = points[points.count - 2]
        let angle = atan2(last.y - previous.y, last.x - previous.x)
        let head = NSBezierPath()
        let size: CGFloat = 7 + width
        head.move(to: CGPoint(x: last.x - size * cos(angle - 0.5), y: last.y - size * sin(angle - 0.5)))
        head.line(to: last)
        head.line(to: CGPoint(x: last.x - size * cos(angle + 0.5), y: last.y - size * sin(angle + 0.5)))
        head.curve(to: CGPoint(x: last.x - size * cos(angle - 0.5), y: last.y - size * sin(angle - 0.5)),
                   controlPoint1: CGPoint(x: last.x - size * 0.6 * cos(angle), y: last.y - size * 0.6 * sin(angle)),
                   controlPoint2: CGPoint(x: last.x - size * 0.6 * cos(angle), y: last.y - size * 0.6 * sin(angle)))
        head.close()
        color.setFill()
        head.fill()
    }

    /// Vector width as a small rounded badge on the line.
    private func drawWidthBadge(_ text: String, at center: CGPoint) {
        let attributes: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedDigitSystemFont(ofSize: 9, weight: .bold), .foregroundColor: NSColor.white,
        ]
        let size = (text as NSString).size(withAttributes: attributes)
        let rect = CGRect(x: center.x - size.width / 2 - 4, y: center.y - size.height / 2 - 1,
                          width: size.width + 8, height: size.height + 2)
        Theme.wire.setFill()
        NSBezierPath(roundedRect: rect, xRadius: rect.height / 2, yRadius: rect.height / 2).fill()
        (text as NSString).draw(at: CGPoint(x: rect.minX + 4, y: rect.minY + 1), withAttributes: attributes)
    }

    private func categoryColor(_ block: ModelBlock) -> NSColor {
        Theme.category(library.spec(block.type)?.category ?? block.type)
    }

    private func shape(_ block: ModelBlock) -> NSBezierPath {
        let rect = block.frame
        switch block.type {
        case "Gain":
            // Arrow tag pointing along the signal flow.
            let tip = min(rect.width, rect.height) * 0.42
            let path = NSBezierPath()
            let corners: [CGPoint]
            switch block.direction {
            case .right:
                corners = [CGPoint(x: rect.minX, y: rect.minY), CGPoint(x: rect.maxX - tip, y: rect.minY),
                           CGPoint(x: rect.maxX, y: rect.midY), CGPoint(x: rect.maxX - tip, y: rect.maxY),
                           CGPoint(x: rect.minX, y: rect.maxY)]
            case .left:
                corners = [CGPoint(x: rect.maxX, y: rect.minY), CGPoint(x: rect.minX + tip, y: rect.minY),
                           CGPoint(x: rect.minX, y: rect.midY), CGPoint(x: rect.minX + tip, y: rect.maxY),
                           CGPoint(x: rect.maxX, y: rect.maxY)]
            case .down:
                corners = [CGPoint(x: rect.minX, y: rect.minY), CGPoint(x: rect.minX, y: rect.maxY - tip),
                           CGPoint(x: rect.midX, y: rect.maxY), CGPoint(x: rect.maxX, y: rect.maxY - tip),
                           CGPoint(x: rect.maxX, y: rect.minY)]
            case .up:
                corners = [CGPoint(x: rect.minX, y: rect.maxY), CGPoint(x: rect.minX, y: rect.minY + tip),
                           CGPoint(x: rect.midX, y: rect.minY), CGPoint(x: rect.maxX, y: rect.minY + tip),
                           CGPoint(x: rect.maxX, y: rect.maxY)]
            }
            // Rounded corners: start between the first two corners and arc through each one.
            let start = CGPoint(x: (corners[0].x + corners[1].x) / 2, y: (corners[0].y + corners[1].y) / 2)
            path.move(to: start)
            for index in 1...corners.count {
                path.appendArc(from: corners[index % corners.count], to: corners[(index + 1) % corners.count], radius: 5)
            }
            path.close()
            return path
        case "Sum" where rect.width >= rect.height * 0.8 && rect.height <= rect.width * 1.25:
            return NSBezierPath(ovalIn: rect)
        case "Input", "Output":
            return NSBezierPath(roundedRect: rect, xRadius: rect.height / 2, yRadius: rect.height / 2)
        case "VectorJoin", "VectorSplit":
            return NSBezierPath(roundedRect: rect, xRadius: 2.5, yRadius: 2.5)
        default:
            return NSBezierPath(roundedRect: rect, xRadius: 8, yRadius: 8)
        }
    }

    private func drawBlock(_ block: ModelBlock) {
        let selected = selection.contains(block.id)
        let failed = errorIDs.contains(block.id)
        let tint = categoryColor(block)
        let path = shape(block)
        let bar = block.type == "VectorJoin" || block.type == "VectorSplit"
        let rect = block.frame
        if block.type == "Submodel" || block.type == "StateMachine" {
            // A second card peeking out behind marks a block that opens with a double-click.
            let behind = NSBezierPath(roundedRect: rect.offsetBy(dx: 4, dy: 4), xRadius: 8, yRadius: 8)
            Theme.blockFill.setFill()
            behind.fill()
            behind.lineWidth = 1
            tint.withAlphaComponent(0.55).setStroke()
            behind.stroke()
        }
        if selected || failed {
            let halo = shape(block)
            halo.lineWidth = 7
            (failed ? Theme.danger : Theme.accent).withAlphaComponent(0.2).setStroke()
            halo.stroke()
        }
        NSGraphicsContext.saveGraphicsState()
        let shadow = NSShadow()
        shadow.shadowColor = NSColor.black.withAlphaComponent(0.12)
        shadow.shadowBlurRadius = 5
        shadow.shadowOffset = NSSize(width: 0, height: -2)  // shadow offsets ignore flipping
        shadow.set()
        (bar ? Theme.wire : Theme.blockFill).setFill()
        path.fill()
        NSGraphicsContext.restoreGraphicsState()
        if failed {
            Theme.danger.withAlphaComponent(0.1).setFill()
            path.fill()
        } else if !bar {
            // Category tint: a soft wash plus an accent band along the input side.
            tint.withAlphaComponent(0.07).setFill()
            path.fill()
            NSGraphicsContext.saveGraphicsState()
            path.addClip()
            tint.setFill()
            let flow = block.direction.vector
            let band: CGRect
            if flow.dx > 0 { band = CGRect(x: rect.minX, y: rect.minY, width: 4, height: rect.height) }
            else if flow.dx < 0 { band = CGRect(x: rect.maxX - 4, y: rect.minY, width: 4, height: rect.height) }
            else if (flow.dy > 0) == isFlipped { band = CGRect(x: rect.minX, y: rect.minY, width: rect.width, height: 4) }
            else { band = CGRect(x: rect.minX, y: rect.maxY - 4, width: rect.width, height: 4) }
            if !["Sum", "Gain", "Input", "Output"].contains(block.type) { band.fill() }
            NSGraphicsContext.restoreGraphicsState()
        }
        path.lineWidth = selected || failed ? 2 : 1.1
        (failed ? Theme.danger : selected ? Theme.accent
            : ["Sum", "Gain", "Input", "Output"].contains(block.type) ? tint : Theme.blockStroke).setStroke()
        if !bar || selected || failed { path.stroke() }

        let (inputs, outputs) = ports(block)
        let flow = block.direction.vector
        if inputs > 0 {
            for index in 1...inputs { drawPort(inputPoint(block, index), input: true, flow: flow, tint: tint) }
        }
        if outputs > 0 {
            for index in 1...outputs { drawPort(outputPoint(block, index), input: false, flow: flow, tint: tint) }
        }
        if block.type == "Sum", let signs = block.param("signs") ?? library.spec("Sum")?.params.first?.value {
            let marks = signs.filter { $0 == "+" || $0 == "-" }
            for (offset, sign) in marks.enumerated() where offset < inputs {
                let point = inputPoint(block, offset + 1)
                drawText(sign == "-" ? "−" : "+", at: CGPoint(x: point.x + 9 * flow.dx, y: point.y + 9 * flow.dy),
                         size: 10, color: sign == "-" ? Theme.danger : tint, weight: .bold)
            }
        }
        if block.type == "StateMachine", let chart = block.chart {
            // Data names next to the ports they belong to.
            func names(_ scope: String) -> [String] {
                chart.data.filter { $0.scope == scope }.sorted { (Int($0.port ?? "") ?? 0) < (Int($1.port ?? "") ?? 0) }
                    .map(\.name)
            }
            for (offset, name) in names("input").enumerated() where offset < inputs {
                drawPortLabel(name, at: inputPoint(block, offset + 1), inward: flow)
            }
            var outputNames = names("output")
            if outputNames.count < outputs { outputNames.append("state") }
            for (offset, name) in outputNames.enumerated() where offset < outputs {
                drawPortLabel(name, at: outputPoint(block, offset + 1), inward: CGVector(dx: -flow.dx, dy: -flow.dy))
            }
        }
        if block.type == "Submodel", outputs > 0 {
            // Width labels at submodel outputs from the submodel's own `signals` entries (M31, section 6).
            for index in 1...outputs {
                guard let width = signalWidths["\(block.id):\(index)"], width > 1 else { continue }
                let point = outputPoint(block, index)
                drawWidthBadge(String(width), at: CGPoint(x: point.x + 16 * flow.dx + 6 * abs(flow.dy),
                                                          y: point.y + 16 * flow.dy - 9 * abs(flow.dx)))
            }
        }

        let glyph = label(block)
        let gainShift: CGFloat = block.type == "Gain" ? -0.1 : 0
        let center = CGPoint(x: rect.midX + gainShift * rect.width * flow.dx,
                             y: rect.midY + gainShift * rect.height * flow.dy)
        if block.type == "StateMachine" {
            // Title at the top, clear of the data names at the ports.
            drawText(glyph, at: CGPoint(x: rect.midX, y: rect.minY + 10), size: 10, color: .labelColor,
                     maxWidth: rect.width - 30, weight: .semibold)
        } else if !bar {
            drawText(glyph, at: center, size: 11.5, color: .labelColor, maxWidth: rect.width - 12, weight: .medium)
        }
        let stacked: CGFloat = block.type == "Submodel" || block.type == "StateMachine" ? 4 : 0
        drawText(block.id, at: CGPoint(x: rect.midX, y: rect.maxY + 10 + stacked), size: 10,
                 color: failed ? Theme.danger : Theme.muted, maxWidth: max(rect.width + 60, 80), weight: .medium)
    }

    /// Ports as dots on the block outline: hollow rings for inputs, filled dots for outputs.
    private func drawPort(_ point: CGPoint, input: Bool, flow: CGVector, tint: NSColor) {
        let r: CGFloat = 3.6
        let dot = NSBezierPath(ovalIn: CGRect(x: point.x - r, y: point.y - r, width: 2 * r, height: 2 * r))
        (input ? Theme.blockFill : tint).setFill()
        dot.fill()
        dot.lineWidth = 1.4
        tint.setStroke()
        dot.stroke()
    }

    /// Small port label inside the block, starting next to `point` and running along `inward`.
    private func drawPortLabel(_ text: String, at point: CGPoint, inward: CGVector) {
        let attributes: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 9), .foregroundColor: Theme.muted,
        ]
        let size = (text as NSString).size(withAttributes: attributes)
        let reach = inward.dx != 0 ? size.width / 2 + 7 : size.height / 2 + 6
        drawText(text, at: CGPoint(x: point.x + inward.dx * reach, y: point.y + inward.dy * reach), size: 9,
                 color: .secondaryLabelColor)
    }

    private func label(_ block: ModelBlock) -> String {
        func value(_ name: String) -> String {
            block.param(name) ?? library.spec(block.type)?.params.first { $0.name == name }?.value ?? ""
        }
        switch block.type {
        case "Constant": return value("value")
        case "Gain": return value("gain")
        case "Sum": return "Σ"
        case "Product": return "×"
        case "Bias": return "u+" + value("bias")
        case "Integrator": return "1/s"
        case "Derivative": return "du/dt"
        case "SampleDelay": return "1/z"
        case "Memory": return "Mem"
        case "TransferFunction", "DiscreteTransferFunction", "DiscreteFilter":
            return value("numerator") + "/" + value("denominator")
        case "ElementaryFunction", "TrigFunction", "Extremum": return value("function")
        case "Compare", "LogicGate": return value("operator")
        case "VariableSink": return value("name")
        case "TagSend": return "[" + value("tag") + "]"
        case "TagReceive": return "[" + value("tag") + "]"
        case "Selector": return "sel " + value("indices")
        case "Zero": return "0"
        case "Input", "Output":
            if let port = block.param("port"), !port.isEmpty { return port }
            let index = system.blocks.filter { $0.type == block.type }.firstIndex { $0 === block } ?? 0
            return String(index + 1)
        case "Submodel": return "Submodel"
        case "StateMachine":
            return "State Machine"
        default: return block.type
        }
    }

    private func drawText(_ text: String, at center: CGPoint, size: CGFloat, color: NSColor, maxWidth: CGFloat = 400,
                          weight: NSFont.Weight = .regular) {
        let attributes: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: size, weight: weight), .foregroundColor: color,
        ]
        var shown = text
        var measured = (shown as NSString).size(withAttributes: attributes)
        while measured.width > maxWidth && shown.count > 2 {
            shown = String(shown.dropLast(2)) + "…"
            measured = (shown as NSString).size(withAttributes: attributes)
        }
        (shown as NSString).draw(at: CGPoint(x: center.x - measured.width / 2, y: center.y - measured.height / 2),
                                 withAttributes: attributes)
    }
}

extension ModelCanvasView: NSMenuItemValidation {
    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        switch menuItem.action {
        case #selector(copy(_:)), #selector(cut(_:)), #selector(duplicate(_:)), #selector(rotateBlocks(_:)),
             #selector(flipBlocks(_:)): return !selection.isEmpty
        case #selector(nameLine(_:)): return selectedLine != nil
        case #selector(delete(_:)): return !selection.isEmpty || selectedLine != nil
        case #selector(paste(_:)): return canPaste
        case #selector(selectAll(_:)): return !system.blocks.isEmpty
        default: return true
        }
    }
}

/// Sheet with labelled text fields (line names, chart labels). `values` is nil when cancelled.
final class TextPrompt {
    let alert = NSAlert()
    private(set) var fields: [NSTextField] = []

    init(title: String, message: String, fields specs: [(String, String)], width: CGFloat = 280) {
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        var rows: [[NSView]] = []
        for (label, value) in specs {
            let field = NSTextField(string: value)
            field.widthAnchor.constraint(equalToConstant: width).isActive = true
            field.setAccessibilityLabel(label)
            fields.append(field)
            rows.append([NSTextField(labelWithString: label), field])
        }
        let grid = NSGridView(views: rows)
        grid.column(at: 0).xPlacement = .trailing
        grid.rowSpacing = 6
        grid.frame.size = grid.fittingSize
        alert.accessoryView = grid
        alert.window.initialFirstResponder = fields.first
    }

    func begin(for window: NSWindow, completion: @escaping ([String]?) -> Void) {
        alert.beginSheetModal(for: window) { [fields] response in
            completion(response == .alertFirstButtonReturn ? fields.map(\.stringValue) : nil)
        }
    }

    /// Fills the fields and presses OK (GUI smoke test).
    func confirm(_ values: [String]) {
        for (field, value) in zip(fields, values) { field.stringValue = value }
        alert.buttons.first?.performClick(nil)
    }
}
