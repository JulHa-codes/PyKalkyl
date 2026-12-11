import CoreGraphics
import Foundation

/// One `<param name value>` entry of a block, in document order.
struct ModelParam: Equatable {
    var name: String
    var value: String
}

/// A block of a block diagram (`<block>` in XML version 2). Layout uses canvas
/// coordinates with the origin at the top left.
final class ModelBlock {
    var id: String
    var type: String
    var x: Double
    var y: Double
    var width: Double
    var height: Double
    var params: [ModelParam]
    var sampleTime: String?
    /// Inner system, only for `Submodel` blocks.
    var system: ModelSystem?
    /// Whether the document carried layout attributes for this block.
    var hasLayout: Bool
    /// `orientation` attribute: nil (= right), "right", "left", "up" or "down" (layout only).
    var orientation: String?
    /// State chart, only for `StateMachine` blocks (MODELING.md M31, section 1).
    var chart: ChartModel?
    /// Other child elements of `<block>` this editor does not know, kept as XML text.
    var extras: [String] = []

    init(id: String, type: String, x: Double = 0, y: Double = 0, width: Double = 0, height: Double = 0,
         params: [ModelParam] = [], sampleTime: String? = nil, system: ModelSystem? = nil, hasLayout: Bool = true,
         orientation: String? = nil, chart: ChartModel? = nil, extras: [String] = []) {
        self.id = id
        self.type = type
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.params = params
        self.sampleTime = sampleTime
        self.system = system
        self.hasLayout = hasLayout
        self.orientation = orientation
        self.chart = chart
        self.extras = extras
    }

    /// Effective orientation (`right` when unset or unknown).
    var direction: ModelOrientation { ModelOrientation(rawValue: orientation ?? "right") ?? .right }

    var frame: CGRect {
        get { CGRect(x: x, y: y, width: width, height: height) }
        set {
            x = newValue.origin.x
            y = newValue.origin.y
            width = newValue.width
            height = newValue.height
        }
    }

    func param(_ name: String) -> String? { params.first { $0.name == name }?.value }

    /// Deep copy including an inner system.
    func copy() -> ModelBlock {
        ModelBlock(id: id, type: type, x: x, y: y, width: width, height: height, params: params,
                   sampleTime: sampleTime, system: system?.copy(), hasLayout: hasLayout, orientation: orientation,
                   chart: chart?.copy(), extras: extras)
    }

    func setParam(_ name: String, _ value: String?) {
        if let index = params.firstIndex(where: { $0.name == name }) {
            if let value { params[index].value = value } else { params.remove(at: index) }
        } else if let value {
            params.append(ModelParam(name: name, value: value))
        }
    }
}

/// A `<connect from output to input [name]>` line. Ports are 1-based; `name` labels the line (M31, section 5).
struct ModelConnection: Equatable {
    var from: String
    var output: Int
    var to: String
    var input: Int
    var name: String? = nil
    /// Hand-adjusted course of the line (see `ModelLineRoute`); empty = automatic.
    var route: [Double] = []
}

/// A hand-adjusted orthogonal line stores one coordinate per inner segment. The segments alternate between
/// horizontal and vertical, starting along the source port, so the line stays orthogonal when blocks move.
/// A horizontal segment stores its y, a vertical one its x; the first and last segment follow the ports.
enum ModelLineRoute {
    private static func horizontal(_ segment: Int, _ exitHorizontal: Bool) -> Bool {
        segment % 2 == 0 ? exitHorizontal : !exitHorizontal
    }

    /// Vertices of the stored route, nil when it does not fit the port directions (after rotating a block).
    static func points(_ route: [Double], start: CGPoint, end: CGPoint,
                       exitHorizontal: Bool, entryHorizontal: Bool) -> [CGPoint]? {
        let count = route.count
        guard count > 0, horizontal(count + 1, exitHorizontal) == entryHorizontal else { return nil }
        func fixed(_ segment: Int) -> CGFloat {
            if segment == 0 { return horizontal(0, exitHorizontal) ? start.y : start.x }
            if segment == count + 1 { return horizontal(segment, exitHorizontal) ? end.y : end.x }
            return CGFloat(route[segment - 1])
        }
        var result = [start]
        for segment in 0...count {
            result.append(horizontal(segment, exitHorizontal)
                ? CGPoint(x: fixed(segment + 1), y: fixed(segment))
                : CGPoint(x: fixed(segment), y: fixed(segment + 1)))
        }
        result.append(end)
        return result
    }

    /// Removes repeated and collinear vertices.
    static func clean(_ points: [CGPoint]) -> [CGPoint] {
        var result: [CGPoint] = []
        for point in points {
            if let last = result.last, abs(last.x - point.x) < 0.01, abs(last.y - point.y) < 0.01 { continue }
            while result.count >= 2 {
                let p = result[result.count - 2], q = result[result.count - 1]
                guard (abs(p.x - q.x) < 0.01 && abs(q.x - point.x) < 0.01)
                        || (abs(p.y - q.y) < 0.01 && abs(q.y - point.y) < 0.01) else { break }
                result.removeLast()
            }
            if let last = result.last, abs(last.x - point.x) < 0.01, abs(last.y - point.y) < 0.01 { continue }
            result.append(point)
        }
        return result
    }

    /// Stored form of an orthogonal path; empty for a straight line.
    static func route(_ points: [CGPoint], exitHorizontal: Bool, entryHorizontal: Bool) -> [Double] {
        var path = clean(points)
        guard path.count > 2 else { return [] }
        if (abs(path[0].y - path[1].y) < 0.01) != exitHorizontal { path.insert(path[0], at: 0) }
        let last = path.count - 1
        if (abs(path[last - 1].y - path[last].y) < 0.01) != entryHorizontal { path.append(path[last]) }
        return (1..<(path.count - 2)).map {
            Double(horizontal($0, exitHorizontal) ? path[$0].y : path[$0].x)
        }
    }

    /// The path with segment `index` moved sideways to `value`. Moving a segment at a port adds a jog.
    static func moving(_ path: [CGPoint], segment index: Int, to value: CGFloat) -> [CGPoint] {
        let a = path[index], b = path[index + 1]
        let isHorizontal = abs(a.y - b.y) < 0.01
        func moved(_ point: CGPoint) -> CGPoint {
            isHorizontal ? CGPoint(x: point.x, y: value) : CGPoint(x: value, y: point.y)
        }
        let first = index == 0, last = index == path.count - 2
        let length = max(hypot(b.x - a.x, b.y - a.y), 0.01)
        let stub = min(14, length / (first && last ? 3 : 2))
        let step = CGVector(dx: (b.x - a.x) / length * stub, dy: (b.y - a.y) / length * stub)
        var result: [CGPoint]
        if first {
            let point = CGPoint(x: a.x + step.dx, y: a.y + step.dy)
            result = [a, point, moved(point)]
        } else {
            result = Array(path[0..<index]) + [moved(a)]
        }
        if last {
            let point = CGPoint(x: b.x - step.dx, y: b.y - step.dy)
            result += [moved(point), point, b]
        } else {
            result += [moved(b)] + path[(index + 2)...]
        }
        return result
    }

    /// The stored route moved together with its blocks.
    static func offset(_ route: [Double], by delta: CGPoint, exitHorizontal: Bool) -> [Double] {
        route.enumerated().map { index, value in
            value + Double(horizontal(index + 1, exitHorizontal) ? delta.y : delta.x)
        }
    }
}

/// Block orientation (direction of signal flow through the block).
enum ModelOrientation: String, CaseIterable {
    case right, down, left, up

    /// Rotate (⌘R): right -> down -> left -> up -> right.
    var rotated: ModelOrientation {
        switch self {
        case .right: return .down
        case .down: return .left
        case .left: return .up
        case .up: return .right
        }
    }

    /// Flip (⇧⌘I): right <-> left, up <-> down.
    var flipped: ModelOrientation {
        switch self {
        case .right: return .left
        case .left: return .right
        case .up: return .down
        case .down: return .up
        }
    }

    var isVertical: Bool { self == .up || self == .down }

    /// Unit vector of the signal flow (canvas coordinates, y down).
    var vector: CGVector {
        switch self {
        case .right: return CGVector(dx: 1, dy: 0)
        case .left: return CGVector(dx: -1, dy: 0)
        case .down: return CGVector(dx: 0, dy: 1)
        case .up: return CGVector(dx: 0, dy: -1)
        }
    }
}

/// Blocks and lines of one level (the model root or a submodel).
final class ModelSystem {
    var blocks: [ModelBlock]
    var connections: [ModelConnection]

    init(blocks: [ModelBlock] = [], connections: [ModelConnection] = []) {
        self.blocks = blocks
        self.connections = connections
    }

    func block(_ id: String) -> ModelBlock? { blocks.first { $0.id == id } }

    func copy() -> ModelSystem {
        ModelSystem(blocks: blocks.map { $0.copy() }, connections: connections)
    }

    /// Copies the given blocks and the lines between them (a copy keeps inner lines only).
    func fragment(ids: Set<String>) -> ModelSystem {
        ModelSystem(blocks: blocks.filter { ids.contains($0.id) }.map { $0.copy() },
                    connections: connections.filter { ids.contains($0.from) && ids.contains($0.to) })
    }

    /// Inserts a copied fragment with fresh unique IDs, shifted by `offset`.
    /// Returns the new IDs. Input/Output blocks get the next free port number.
    @discardableResult
    func paste(_ fragment: ModelSystem, offset: CGPoint) -> [String] {
        var renamed: [String: String] = [:]
        var added: [String] = []
        for original in fragment.blocks {
            let block = original.copy()
            var id = block.id
            if self.block(id) != nil || renamed.values.contains(id) {
                var stem = String(id.reversed().drop { $0.isNumber }.reversed())
                if stem.isEmpty { stem = block.type }
                id = uniqueID(base: stem, excluding: Set(renamed.values))
            }
            renamed[block.id] = id
            block.id = id
            block.x = max(0, block.x + offset.x)
            block.y = max(0, block.y + offset.y)
            block.hasLayout = true
            if block.type == "Input" || block.type == "Output", block.param("port") != nil {
                let used = blocks.filter { $0.type == block.type }.compactMap { Int($0.param("port") ?? "") }
                block.setParam("port", String((used.max() ?? 0) + 1))
            }
            blocks.append(block)
            added.append(id)
        }
        for line in fragment.connections {
            guard let from = renamed[line.from], let to = renamed[line.to] else { continue }
            let vertical = fragment.block(line.from)?.direction.isVertical ?? false
            connections.append(ModelConnection(
                from: from, output: line.output, to: to, input: line.input, name: line.name,
                route: ModelLineRoute.offset(line.route, by: offset, exitHorizontal: !vertical)))
        }
        return added
    }

    /// Removes blocks and every line attached to them.
    func remove(ids: Set<String>) {
        blocks.removeAll { ids.contains($0.id) }
        connections.removeAll { ids.contains($0.from) || ids.contains($0.to) }
    }

    func rename(_ old: String, to new: String) {
        block(old)?.id = new
        for index in connections.indices {
            if connections[index].from == old { connections[index].from = new }
            if connections[index].to == old { connections[index].to = new }
        }
    }

    func uniqueID(base: String, excluding: Set<String> = []) -> String {
        var stem = base.filter { $0.isLetter || $0.isNumber || $0 == "_" }
        if stem.isEmpty || stem.first!.isNumber { stem = "b" + stem }
        stem = stem.prefix(1).lowercased() + stem.dropFirst()
        var counter = 1
        while block("\(stem)\(counter)") != nil || excluding.contains("\(stem)\(counter)") { counter += 1 }
        return "\(stem)\(counter)"
    }
}

struct ModelFormatError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

/// The model document: configuration plus the root system. Reads version 1
/// and 2 XML and always writes version 2 (MODELING.md).
final class ModelDocument {
    static let solvers = ["ode4", "ode2", "ode1", "discrete"]

    /// A workspace variable name such as `u`, `data.input` (empty is allowed and means "none").
    static func isWorkspaceName(_ text: String) -> Bool {
        text.isEmpty || text.range(of: "^[A-Za-z_][A-Za-z0-9_]*(\\.[A-Za-z_][A-Za-z0-9_]*)*$",
                                   options: .regularExpression) != nil
    }

    var name: String
    var solver = "ode4"
    var fixedStep = "0.01"
    var startTime = "0"
    var stopTime = "10"
    /// Workspace variable ([t, u1, ..., un] or a struct with time and values) that drives the top-level Input blocks.
    var externalInput = ""
    var root: ModelSystem

    init(name: String = "untitled", root: ModelSystem = ModelSystem()) {
        self.name = name
        self.root = root
    }

    static func isIdentifier(_ text: String) -> Bool {
        guard let first = text.unicodeScalars.first, first.isASCII,
              CharacterSet.letters.contains(first) || first == "_" else { return false }
        return text.unicodeScalars.allSatisfy {
            $0.isASCII && (CharacterSet.alphanumerics.contains($0) || $0 == "_")
        }
    }

    // MARK: Reading

    convenience init(data: Data) throws {
        let xml: XMLDocument
        do {
            xml = try XMLDocument(data: data, options: [])
        } catch {
            throw ModelFormatError(message: "The file is not well-formed XML: \(error.localizedDescription)")
        }
        guard let element = xml.rootElement(), element.name == "model" else {
            throw ModelFormatError(message: "The file is not a PyKalkyl model (missing <model> root).")
        }
        self.init()
        let source = String(decoding: data, as: UTF8.self)
        let chartElements = (try? xml.nodes(forXPath: "//chart"))?.compactMap { $0 as? XMLElement } ?? []
        if let raws = ChartModel.rawElements(in: source), raws.count == chartElements.count {
            for (element, raw) in zip(chartElements, raws) { Self.rawCharts[ObjectIdentifier(element)] = raw }
        }
        defer { Self.rawCharts.removeAll() }
        let version = element.attribute(forName: "version")?.stringValue ?? "1"
        if let name = element.attribute(forName: "name")?.stringValue, !name.isEmpty { self.name = name }
        if version == "1" {
            solver = "discrete"
            fixedStep = "1"
            stopTime = "10"
        } else if version != "2" {
            throw ModelFormatError(message: "Unsupported model version \(version).")
        }
        if let config = element.elements(forName: "config").first {
            solver = config.attribute(forName: "solver")?.stringValue ?? solver
            fixedStep = config.attribute(forName: "fixed_step")?.stringValue ?? fixedStep
            startTime = config.attribute(forName: "start_time")?.stringValue ?? startTime
            stopTime = config.attribute(forName: "stop_time")?.stringValue ?? stopTime
            externalInput = config.attribute(forName: "external_input")?.stringValue ?? externalInput
        }
        root = try Self.readSystem(element, legacy: version == "1")
    }

    /// Original text of the `<chart>` elements of the document being read (keyed by element identity).
    private static var rawCharts: [ObjectIdentifier: String] = [:]

    private static func readSystem(_ element: XMLElement, legacy: Bool) throws -> ModelSystem {
        let system = ModelSystem()
        for blockElement in element.elements(forName: "blocks").first?.elements(forName: "block") ?? [] {
            guard let id = blockElement.attribute(forName: "id")?.stringValue,
                  let type = blockElement.attribute(forName: "type")?.stringValue else {
                throw ModelFormatError(message: "A <block> is missing its id or type.")
            }
            func number(_ name: String) -> Double? {
                blockElement.attribute(forName: name)?.stringValue.flatMap { Double($0) }.flatMap { $0.isFinite ? $0 : nil }
            }
            let x = number("x"), y = number("y")
            let block = ModelBlock(id: id, type: type, x: x ?? 0, y: y ?? 0, width: number("width") ?? 0,
                                   height: number("height") ?? 0, hasLayout: x != nil && y != nil)
            block.sampleTime = blockElement.attribute(forName: "sample_time")?.stringValue
            block.orientation = blockElement.attribute(forName: "orientation")?.stringValue
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            for child in blockElement.children ?? [] {
                guard let item = child as? XMLElement, let name = item.name else { continue }
                if name == "chart" && block.chart == nil {
                    block.chart = ChartModel.parse(item, raw: rawCharts[ObjectIdentifier(item)] ?? item.xmlString)
                } else if !["param", "system", "chart"].contains(name) {
                    block.extras.append(item.xmlString)
                }
            }
            if type == "StateMachine" && block.chart == nil { block.chart = ChartModel() }
            for param in blockElement.elements(forName: "param") {
                guard let name = param.attribute(forName: "name")?.stringValue else { continue }
                block.params.append(ModelParam(name: name, value: param.attribute(forName: "value")?.stringValue ?? ""))
            }
            if legacy {
                // Version 1 stores the single parameter as an attribute.
                for name in ["value", "gain", "initial"] {
                    if let value = blockElement.attribute(forName: name)?.stringValue {
                        block.params.append(ModelParam(name: name, value: value))
                    }
                }
            }
            if let inner = blockElement.elements(forName: "system").first {
                block.system = try readSystem(inner, legacy: legacy)
            }
            system.blocks.append(block)
        }
        for connect in element.elements(forName: "connections").first?.elements(forName: "connect") ?? [] {
            guard let from = connect.attribute(forName: "from")?.stringValue,
                  let to = connect.attribute(forName: "to")?.stringValue else {
                throw ModelFormatError(message: "A <connect> is missing from or to.")
            }
            let output = connect.attribute(forName: "output")?.stringValue.flatMap { Int($0) } ?? 1
            let input = connect.attribute(forName: "input")?.stringValue.flatMap { Int($0) } ?? 1
            let name = connect.attribute(forName: "name")?.stringValue
            let route = connect.attribute(forName: "route")?.stringValue?
                .split(separator: " ").compactMap { Double($0) }.filter(\.isFinite) ?? []
            system.connections.append(ModelConnection(from: from, output: output, to: to, input: input,
                                                      name: name, route: route))
        }
        if legacy {
            // Version 1 Sum blocks add every connected input.
            for block in system.blocks where block.type == "Sum" && block.param("signs") == nil {
                let count = system.connections.filter { $0.to == block.id }.map(\.input).max() ?? 2
                block.setParam("signs", String(repeating: "+", count: max(count, 1)))
            }
        }
        return system
    }

    // MARK: Clipboard

    /// XML fragment for the pasteboard: a version 2 model holding only the copied blocks.
    static func fragmentXML(_ fragment: ModelSystem) -> String {
        let document = ModelDocument(name: "clipboard", root: fragment)
        return document.xmlString()
    }

    static func fragment(fromXML text: String) -> ModelSystem? {
        guard let document = try? ModelDocument(data: Data(text.utf8)) else { return nil }
        return document.root
    }

    // MARK: Writing

    func xmlString() -> String {
        var lines = ["<?xml version=\"1.0\" encoding=\"UTF-8\"?>"]
        let nameAttribute = Self.isIdentifier(name) ? " name=\"\(Self.escape(name))\"" : ""
        lines.append("<model version=\"2\"\(nameAttribute)>")
        let external = externalInput.isEmpty ? "" : " external_input=\"\(Self.escape(externalInput))\""
        lines.append("  <config solver=\"\(Self.escape(solver))\" fixed_step=\"\(Self.escape(fixedStep))\" "
                     + "start_time=\"\(Self.escape(startTime))\" stop_time=\"\(Self.escape(stopTime))\"\(external)/>")
        Self.write(root, indent: "  ", into: &lines)
        lines.append("</model>")
        return lines.joined(separator: "\n") + "\n"
    }

    private static func write(_ system: ModelSystem, indent: String, into lines: inout [String]) {
        lines.append("\(indent)<blocks>")
        for block in system.blocks {
            var head = "\(indent)  <block id=\"\(escape(block.id))\" type=\"\(escape(block.type))\""
            head += " x=\"\(number(block.x))\" y=\"\(number(block.y))\""
            head += " width=\"\(number(block.width))\" height=\"\(number(block.height))\""
            if let sample = block.sampleTime, !sample.isEmpty { head += " sample_time=\"\(escape(sample))\"" }
            if let orientation = block.orientation, !orientation.isEmpty, orientation != "right" {
                head += " orientation=\"\(escape(orientation))\""
            }
            if block.params.isEmpty && block.system == nil && block.chart == nil && block.extras.isEmpty {
                lines.append(head + "/>")
                continue
            }
            lines.append(head + ">")
            for param in block.params {
                lines.append("\(indent)    <param name=\"\(escape(param.name))\" value=\"\(escape(param.value))\"/>")
            }
            if let inner = block.system {
                lines.append("\(indent)    <system>")
                write(inner, indent: indent + "      ", into: &lines)
                lines.append("\(indent)    </system>")
            }
            if let chart = block.chart { lines.append(contentsOf: chart.xmlLines(indent: indent + "    ")) }
            for extra in block.extras { lines.append("\(indent)    \(extra)") }
            lines.append("\(indent)  </block>")
        }
        lines.append("\(indent)</blocks>")
        if system.connections.isEmpty {
            lines.append("\(indent)<connections/>")
            return
        }
        lines.append("\(indent)<connections>")
        for line in system.connections {
            var text = "\(indent)  <connect from=\"\(escape(line.from))\""
            if line.output != 1 { text += " output=\"\(line.output)\"" }
            text += " to=\"\(escape(line.to))\" input=\"\(line.input)\""
            if let name = line.name { text += " name=\"\(escape(name))\"" }
            if !line.route.isEmpty { text += " route=\"\(line.route.map { number($0) }.joined(separator: " "))\"" }
            text += "/>"
            lines.append(text)
        }
        lines.append("\(indent)</connections>")
    }

    static func number(_ value: Double) -> String {
        guard value.isFinite else { return "0" }
        let rounded = (value * 100).rounded() / 100
        if rounded == rounded.rounded(), abs(rounded) < 1e15 { return String(Int(rounded)) }
        return String(rounded)
    }

    static func escape(_ text: String) -> String {
        var result = ""
        for character in text {
            switch character {
            case "&": result += "&amp;"
            case "<": result += "&lt;"
            case ">": result += "&gt;"
            case "\"": result += "&quot;"
            case "\n": result += "&#10;"
            case "\t": result += "&#9;"
            default: result.append(character)
            }
        }
        return result
    }

    // MARK: Layout

    /// Gives sizes to blocks without one and places blocks that had no layout
    /// in columns by signal depth.
    func prepareLayout(library: ModelLibrary) {
        Self.prepare(root, library: library)
    }

    private static func prepare(_ system: ModelSystem, library: ModelLibrary) {
        for block in system.blocks {
            if let inner = block.system { prepare(inner, library: library) }
            let size = library.defaultSize(for: block, in: system)
            if block.width <= 0 { block.width = size.width }
            if block.height <= 0 { block.height = size.height }
        }
        let unplaced = system.blocks.filter { !$0.hasLayout }
        guard !unplaced.isEmpty else { return }
        // Breadth-first depth from blocks without inputs; feedback edges do not push blocks further right.
        var depth: [String: Int] = [:]
        let targets = Set(system.connections.map(\.to))
        var queue = system.blocks.map(\.id).filter { !targets.contains($0) }
        if queue.isEmpty, let first = system.blocks.first { queue = [first.id] }
        queue.forEach { depth[$0] = 0 }
        var head = 0
        while head < queue.count {
            let id = queue[head]
            head += 1
            for line in system.connections where line.from == id && depth[line.to] == nil {
                depth[line.to] = (depth[id] ?? 0) + 1
                queue.append(line.to)
            }
        }
        let placedBottom = system.blocks.filter(\.hasLayout).map { $0.y + $0.height }.max() ?? 0
        var rows: [Int: Double] = [:]
        for block in unplaced {
            let column = depth[block.id] ?? 0
            let top = rows[column] ?? (placedBottom > 0 ? placedBottom + 40 : 40)
            block.x = 40 + Double(column) * 140
            block.y = top
            rows[column] = top + block.height + 40
            block.hasLayout = true
        }
    }
}

/// Condition of a declarative port rule (`model_api` port rule grammar).
struct ModelPortCondition {
    enum Test {
        case isIn([String])
        case notIn([String])
        case empty
    }

    let param: String
    let test: Test

    init?(json: Any) {
        guard let fields = json as? [String: Any], let param = fields["param"] as? String else { return nil }
        self.param = param
        if let values = fields["in"] as? [String] {
            test = .isIn(values)
        } else if let values = fields["not_in"] as? [String] {
            test = .notIn(values)
        } else if fields["empty"] != nil {
            test = .empty
        } else {
            return nil
        }
    }

    func holds(_ value: (String) -> String) -> Bool {
        let text = value(param)
        switch test {
        case .isIn(let values): return values.contains(text)
        case .notIn(let values): return !values.contains(text)
        case .empty: return ModelPortExpr.vectorLength(text) == 0
        }
    }
}

/// Port count expression of a declarative port rule, as sent by the worker in `model_library` (`port_rule`).
/// Mirrors `model_api.evaluate_port_rule`: integer, {param}, {length}, {sum}, {if, then, else}, {blocks}.
indirect enum ModelPortExpr {
    case constant(Int)
    case param(String)
    case length(String)
    case sum([ModelPortExpr])
    case choice(ModelPortCondition, ModelPortExpr, ModelPortExpr)
    case blocks([String])

    init?(json: Any) {
        if let number = json as? NSNumber {
            self = .constant(number.intValue)
            return
        }
        guard let fields = json as? [String: Any] else { return nil }
        if let name = fields["param"] as? String {
            self = .param(name)
        } else if let name = fields["length"] as? String {
            self = .length(name)
        } else if let items = fields["sum"] as? [Any] {
            let terms = items.compactMap(ModelPortExpr.init(json:))
            guard terms.count == items.count else { return nil }
            self = .sum(terms)
        } else if let condition = fields["if"].flatMap(ModelPortCondition.init(json:)),
                  let then = fields["then"].flatMap(ModelPortExpr.init(json:)),
                  let otherwise = fields["else"].flatMap(ModelPortExpr.init(json:)) {
            self = .choice(condition, then, otherwise)
        } else if let kinds = fields["blocks"] as? [String] {
            self = .blocks(kinds)
        } else {
            return nil
        }
    }

    /// `value` returns the trimmed parameter text (library default when unset); `inner` the inner block types.
    func evaluate(_ value: (String) -> String, inner: [String]) -> Int {
        switch self {
        case .constant(let number): return number
        case .param(let name): return Int(Double(value(name)) ?? 0)
        case .length(let name):
            let text = value(name)
            if text.hasPrefix("[") { return Self.vectorLength(text) }
            return text.allSatisfy { "+-*/".contains($0) } ? text.count : 1
        case .sum(let terms): return terms.reduce(0) { $0 + $1.evaluate(value, inner: inner) }
        case .choice(let condition, let then, let otherwise):
            return (condition.holds(value) ? then : otherwise).evaluate(value, inner: inner)
        case .blocks(let kinds): return inner.filter { kinds.contains($0) }.count
        }
    }

    /// Element count of a vector literal (`[]` -> 0, `[1 2 3]` -> 3, a scalar -> 1, blank -> 0).
    static func vectorLength(_ text: String) -> Int {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("["), trimmed.hasSuffix("]") else { return trimmed.isEmpty ? 0 : 1 }
        return trimmed.dropFirst().dropLast().split { $0 == " " || $0 == "," || $0 == ";" || $0 == "\n" || $0 == "\t" }
            .count
    }
}

struct ModelPortRule {
    let inputs: ModelPortExpr
    let outputs: ModelPortExpr

    init(inputs: ModelPortExpr, outputs: ModelPortExpr) {
        self.inputs = inputs
        self.outputs = outputs
    }

    init?(json: Any) {
        guard let fields = json as? [String: Any],
              let inputs = fields["inputs"].flatMap(ModelPortExpr.init(json:)),
              let outputs = fields["outputs"].flatMap(ModelPortExpr.init(json:)) else { return nil }
        self.init(inputs: inputs, outputs: outputs)
    }
}

/// Block library entry, as returned by the worker method `model_library`.
struct ModelBlockSpec {
    let type: String
    let category: String
    let params: [(name: String, value: String)]
    let inputs: Int
    let outputs: Int
    var description: String = ""
    /// Port counts as a function of the parameters (worker `port_rule`); nil for fixed counts.
    var portRule: ModelPortRule?
}

/// Block library. Port counts come from the worker's declarative `port_rule` of each block, so new blocks
/// need no editor code; `fallbackRules` only covers the core blocks until the worker has answered.
struct ModelLibrary {
    var blocks: [ModelBlockSpec]
    var fromWorker: Bool

    var categories: [String] {
        var seen: [String] = []
        for block in blocks where !seen.contains(block.category) { seen.append(block.category) }
        return seen
    }

    func spec(_ type: String) -> ModelBlockSpec? { blocks.first { $0.type == type } }

    init(blocks: [ModelBlockSpec], fromWorker: Bool) {
        self.blocks = blocks
        self.fromWorker = fromWorker
    }

    init?(result: [String: Any]) {
        guard let entries = result["blocks"] as? [[String: Any]] else { return nil }
        blocks = entries.compactMap { entry in
            guard let type = entry["type"] as? String else { return nil }
            let params = (entry["params"] as? [Any] ?? []).compactMap { item -> (String, String)? in
                if let fields = item as? [String: Any], let name = fields["name"] as? String {
                    return (name, fields["default"] as? String ?? "")
                }
                if let pair = item as? [Any], let name = pair.first as? String {
                    return (name, pair.count > 1 ? (pair[1] as? String ?? "") : "")
                }
                return nil
            }
            return ModelBlockSpec(type: type, category: entry["category"] as? String ?? "Other",
                                  params: params.map { (name: $0.0, value: $0.1) },
                                  inputs: entry["inputs"] as? Int ?? 1, outputs: entry["outputs"] as? Int ?? 1,
                                  description: entry["description"] as? String ?? "",
                                  portRule: entry["port_rule"].flatMap(ModelPortRule.init(json:)))
        }
        fromWorker = true
    }

    /// Port counts for a block: the library's port rule, else the fallback rule, else the declared counts.
    func ports(of block: ModelBlock) -> (inputs: Int, outputs: Int) {
        let spec = spec(block.type)
        func value(_ name: String) -> String {
            (block.param(name) ?? spec?.params.first { $0.name == name }?.value ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if block.type == "StateMachine" {
            // Ports come from the chart's input and output data (M31, section 2); the worker sends no rule.
            return (block.chart ?? ChartModel()).ports(stateOutput: value("state_output") == "on")
        }
        let inner = block.system?.blocks.map(\.type) ?? []
        if let rule = spec?.portRule ?? Self.fallbackRules[block.type] {
            return (max(0, rule.inputs.evaluate(value, inner: inner)), max(0, rule.outputs.evaluate(value, inner: inner)))
        }
        if let system = block.system { return Self.subsystemPorts(system) }
        let inputs = spec?.inputs ?? 1, outputs = spec?.outputs ?? 1
        return (inputs < 0 ? 1 : inputs, outputs < 0 ? 1 : outputs)
    }

    /// Element count of a vector literal such as `[1 2 3]`, nil for an empty or scalar text.
    static func vectorCount(_ text: String) -> Int? {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        guard trimmed.hasPrefix("["), trimmed.hasSuffix("]") else { return nil }
        let count = ModelPortExpr.vectorLength(trimmed)
        return count == 0 ? nil : count
    }

    /// Ports of a submodel: data inputs, then enable and trigger inputs (MODELING.md M30, section 4).
    static func subsystemPorts(_ inner: ModelSystem) -> (inputs: Int, outputs: Int) {
        let data = inner.blocks.filter { $0.type == "Input" }.count
        let enable = inner.blocks.contains { $0.type == "EnableInput" } ? 1 : 0
        let trigger = inner.blocks.contains { $0.type == "TriggerInput" } ? 1 : 0
        return (data + enable + trigger, inner.blocks.filter { $0.type == "Output" }.count)
    }

    /// Port rules of the core variable-port blocks in the worker's JSON form, used until `model_library`
    /// arrives (or for an old worker without `port_rule`). New blocks need no entry here.
    static let fallbackRules: [String: ModelPortRule] = {
        let json = """
        {"Sum": {"inputs": {"length": "signs"}, "outputs": 1},
         "Product": {"inputs": {"length": "ops"}, "outputs": 1},
         "Extremum": {"inputs": {"param": "inputs"}, "outputs": 1},
         "VectorJoin": {"inputs": {"param": "inputs"}, "outputs": 1},
         "SignalPlot": {"inputs": {"param": "inputs"}, "outputs": 0},
         "LogicGate": {"inputs": {"if": {"param": "operator", "in": ["NOT"]}, "then": 1,
                                        "else": {"param": "inputs"}}, "outputs": 1},
         "Integrator": {"inputs": {"sum": [1, {"if": {"param": "reset", "not_in": ["none", ""]}, "then": 1, "else": 0},
                                           {"if": {"param": "initial_source", "in": ["external"]}, "then": 1, "else": 0}]},
                        "outputs": 1},
         "DiscreteIntegrator": {"inputs": {"sum": [1, {"if": {"param": "reset", "not_in": ["none", ""]}, "then": 1,
                                                   "else": 0},
                                                   {"if": {"param": "initial_source", "in": ["external"]}, "then": 1,
                                                    "else": 0}]}, "outputs": 1},
         "VectorSplit": {"inputs": 1, "outputs": {"if": {"param": "widths", "empty": true}, "then": {"param": "outputs"},
                                            "else": {"length": "widths"}}},
         "Submodel": {"inputs": {"blocks": ["Input", "EnableInput", "TriggerInput"]}, "outputs": {"blocks": ["Output"]}}}
        """
        guard let object = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any] else { return [:] }
        return object.compactMapValues { ModelPortRule(json: $0) }
    }()

    /// Default size; for up/down orientation the port axis is horizontal, so width and height swap.
    func defaultSize(for block: ModelBlock, in system: ModelSystem) -> CGSize {
        let size = horizontalSize(for: block)
        return block.direction.isVertical ? CGSize(width: size.height, height: size.width) : size
    }

    private func horizontalSize(for block: ModelBlock) -> CGSize {
        let (inputs, outputs) = ports(of: block)
        let ports = CGFloat(max(inputs, outputs))
        switch block.type {
        case "Input", "Output": return CGSize(width: 44, height: 28)
        case "VectorJoin", "VectorSplit": return CGSize(width: 10, height: max(60, ports * 20 + 10))
        case "Sum": return CGSize(width: 40, height: max(40, ports * 18 + 4))
        case "Submodel": return CGSize(width: 100, height: max(60, ports * 20 + 10))
        case "StateMachine": return CGSize(width: 120, height: max(80, ports * 20 + 10))
        default: return CGSize(width: 70, height: max(44, ports * 18 + 8))
        }
    }

    /// Initial parameter values for a newly inserted block.
    func initialParams(for type: String, in system: ModelSystem) -> [ModelParam] {
        let fallbacks: [String: String] = [
            "value": "1", "gain": "1", "bias": "0", "A": "-1", "B": "1", "C": "1", "D": "0",
            "numerator": "[1]", "denominator": "[1 -0.5]", "name": "simout",
        ]
        var result: [ModelParam] = []
        for (name, defaultValue) in spec(type)?.params ?? [] {
            if name == "port", type == "Input" || type == "Output" {
                let count = system.blocks.filter { $0.type == type }.count
                result.append(ModelParam(name: name, value: String(count + 1)))
                continue
            }
            let value = defaultValue.isEmpty ? (fallbacks[name] ?? "") : defaultValue
            if !value.isEmpty { result.append(ModelParam(name: name, value: value)) }
        }
        return result
    }

    /// Minimal startup library, used only until the worker answers `model_library` (the worker library is
    /// authoritative and complete; this table is not extended for new blocks).
    static let builtin: ModelLibrary = {
        let table: [(String, String, String, Int, Int)] = [
            ("Generators", "Constant", "value", 0, 1),
            ("Generators", "Step", "time=1,before=0,after=1", 0, 1),
            ("Generators", "Ramp", "slope=1,start=0,initial=0", 0, 1),
            ("Generators", "Sine", "amplitude=1,bias=0,frequency=1,phase=0", 0, 1),
            ("Generators", "Pulse", "amplitude=1,period=1,width=50,delay=0", 0, 1),
            ("Generators", "Clock", "", 0, 1),
            ("Generators", "Input", "port", 0, 1),
            ("Arithmetic", "Gain", "gain", 1, 1),
            ("Arithmetic", "Sum", "signs=++", -1, 1),
            ("Arithmetic", "Product", "ops=**", -1, 1),
            ("Arithmetic", "Abs", "", 1, 1),
            ("Arithmetic", "Sign", "", 1, 1),
            ("Arithmetic", "Bias", "bias", 1, 1),
            ("Arithmetic", "ElementaryFunction", "function=exp", 1, 1),
            ("Arithmetic", "TrigFunction", "function=sin", 1, 1),
            ("Arithmetic", "Extremum", "function=min,inputs=2", -1, 1),
            ("Nonlinearities", "Saturation", "upper=0.5,lower=-0.5", 1, 1),
            ("Nonlinearities", "DeadZone", "start=-0.5,end=0.5", 1, 1),
            ("Nonlinearities", "RateLimiter", "rising=1,falling=-1", 1, 1),
            ("Nonlinearities", "Relay", "on_point=eps,off_point=eps,on_value=1,off_value=0", 1, 1),
            ("Comparisons", "Compare", "operator=>=", 2, 1),
            ("Comparisons", "LogicGate", "operator=AND,inputs=2", -1, 1),
            ("Comparisons", "Switch", "threshold=0,criteria=u2>=Threshold", 3, 1),
            ("Continuous-Time", "Integrator", "initial=0,upper=inf,lower=-inf", 1, 1),
            ("Continuous-Time", "Derivative", "", 1, 1),
            ("Continuous-Time", "TransferFunction", "numerator=[1],denominator=[1 1]", 1, 1),
            ("Continuous-Time", "StateSpace", "A,B,C,D,initial=0", 1, 1),
            ("Continuous-Time", "TransportDelay", "delay=1,initial=0", 1, 1),
            ("Discrete-Time", "SampleDelay", "initial=0", 1, 1),
            ("Discrete-Time", "SampleHold", "", 1, 1),
            ("Discrete-Time", "DiscreteIntegrator", "gain=1,initial=0,method=ForwardEuler", 1, 1),
            ("Discrete-Time", "DiscreteTransferFunction", "numerator,denominator", 1, 1),
            ("Discrete-Time", "DiscreteFilter", "numerator,denominator", 1, 1),
            ("Discrete-Time", "DiscreteStateSpace", "A,B,C,D,initial=0", 1, 1),
            ("Discrete-Time", "Memory", "initial=0", 1, 1),
            ("Wiring", "VectorJoin", "inputs=2", -1, 1),
            ("Wiring", "VectorSplit", "outputs=2,widths=", 1, -1),
            ("Wiring", "Selector", "indices=[1]", 1, 1),
            ("Wiring", "TagSend", "tag=A,visibility=local", 1, 0),
            ("Wiring", "TagReceive", "tag=A", 0, 1),
            ("Generators", "Zero", "", 0, 1),
            ("Outputs", "Output", "port", 1, 0),
            ("Outputs", "VariableSink", "name", 1, 0),
            ("Outputs", "SignalPlot", "inputs=1", -1, 0),
            ("Outputs", "Discard", "", 1, 0),
            ("Hierarchy", "Submodel", "", 0, 0),
        ]
        return ModelLibrary(blocks: table.map { category, type, params, inputs, outputs in
            let fields = params.isEmpty ? [] : params.split(separator: ",").map { field -> (name: String, value: String) in
                let parts = field.split(separator: "=", maxSplits: 1).map(String.init)
                return (name: parts[0], value: parts.count > 1 ? parts[1] : "")
            }
            return ModelBlockSpec(type: type, category: category, params: fields, inputs: inputs, outputs: outputs)
        }, fromWorker: false)
    }()
}
