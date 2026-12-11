import CoreGraphics
import Foundation

/// `<data name scope [port] [initial] [value]>` of a chart (MODELING.md M31, section 1).
final class ChartVariable {
    static let scopes = ["input", "output", "local", "parameter"]

    var name: String
    var scope: String
    var port: String?
    var initial: String?
    var value: String?

    init(name: String, scope: String, port: String? = nil, initial: String? = nil, value: String? = nil) {
        self.name = name
        self.scope = scope
        self.port = port
        self.initial = initial
        self.value = value
    }

    func copy() -> ChartVariable { ChartVariable(name: name, scope: scope, port: port, initial: initial, value: value) }

    /// The value shown in the editor's "initial/value" column (`value` for parameters, else `initial`).
    var shownValue: String { (scope == "parameter" ? value : initial) ?? "" }
}

/// `<state>`: a (possibly composite) state. Layout is in absolute chart coordinates (origin top left).
final class ChartState {
    var id: String
    var x: Double
    var y: Double
    var width: Double
    var height: Double
    var hasLayout: Bool
    /// `exclusive` (default) or `parallel`; nil when the attribute was absent.
    var decomposition: String?
    /// `true` or `false`; nil when the attribute was absent.
    var history: String?
    var entry: String?
    var during: String?
    var exit: String?
    var children: [ChartState]

    init(id: String, x: Double = 0, y: Double = 0, width: Double = 90, height: Double = 60, hasLayout: Bool = true,
         decomposition: String? = nil, history: String? = nil, entry: String? = nil, during: String? = nil,
         exit: String? = nil, children: [ChartState] = []) {
        self.id = id
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.hasLayout = hasLayout
        self.decomposition = decomposition
        self.history = history
        self.entry = entry
        self.during = during
        self.exit = exit
        self.children = children
    }

    var frame: CGRect {
        get { CGRect(x: x, y: y, width: width, height: height) }
        set {
            x = newValue.origin.x
            y = newValue.origin.y
            width = newValue.width
            height = newValue.height
        }
    }

    var isParallel: Bool { decomposition == "parallel" }
    var hasHistory: Bool { history == "true" }

    func copy() -> ChartState {
        ChartState(id: id, x: x, y: y, width: width, height: height, hasLayout: hasLayout, decomposition: decomposition,
                   history: history, entry: entry, during: during, exit: exit, children: children.map { $0.copy() })
    }

    /// This state and all descendants, in document order.
    var allStates: [ChartState] { [self] + children.flatMap(\.allStates) }

    /// Moves this state and every descendant.
    func offset(dx: Double, dy: Double) {
        for state in allStates {
            state.x += dx
            state.y += dy
        }
    }
}

/// `<transition [from] to [label] [points]>`; without `from` it is a default transition.
struct ChartTransition: Equatable {
    var from: String?
    var to: String
    var label: String?
    var points: String?

    var isDefault: Bool { from == nil || from?.isEmpty == true }

    /// Editor waypoints parsed from `points` (`"x,y x,y"`); invalid pairs are skipped.
    var waypoints: [CGPoint] {
        (points ?? "").split(whereSeparator: { $0 == " " || $0 == "\n" || $0 == "\t" }).compactMap { pair in
            let parts = pair.split(separator: ",")
            guard parts.count == 2, let x = Double(parts[0]), let y = Double(parts[1]) else { return nil }
            return CGPoint(x: x, y: y)
        }
    }
}

/// The `<chart>` element of a `StateMachine` block. `raw` keeps the element's original text so an unedited chart is
/// written back byte for byte; every edit clears it and the canonical form of section 1 is written instead.
final class ChartModel {
    var data: [ChartVariable]
    var states: [ChartState]
    var transitions: [ChartTransition]
    var raw: String?

    init(data: [ChartVariable] = [], states: [ChartState] = [], transitions: [ChartTransition] = [], raw: String? = nil) {
        self.data = data
        self.states = states
        self.transitions = transitions
        self.raw = raw
    }

    func copy() -> ChartModel {
        ChartModel(data: data.map { $0.copy() }, states: states.map { $0.copy() }, transitions: transitions, raw: raw)
    }

    // MARK: Queries

    var allStates: [ChartState] { states.flatMap(\.allStates) }

    func state(_ id: String) -> ChartState? { allStates.first { $0.id == id } }

    /// Parent of a state (nil for top-level states and unknown IDs).
    func parent(of id: String) -> ChartState? {
        allStates.first { state in state.children.contains { $0.id == id } }
    }

    /// Siblings list containing `id` (the top-level list for top-level states).
    func siblings(of id: String) -> [ChartState] { parent(of: id)?.children ?? states }

    /// Port counts: input data, output data and the extra active-state output (section 2).
    func ports(stateOutput: Bool) -> (inputs: Int, outputs: Int) {
        (data.filter { $0.scope == "input" }.count,
         data.filter { $0.scope == "output" }.count + (stateOutput ? 1 : 0))
    }

    func isUsedName(_ name: String) -> Bool {
        data.contains { $0.name == name } || state(name) != nil
    }

    func uniqueName(_ stem: String) -> String {
        var counter = 1
        while isUsedName("\(stem)\(counter)") { counter += 1 }
        return "\(stem)\(counter)"
    }

    /// Next free port number of a scope (`input` or `output`).
    func nextPort(_ scope: String) -> String {
        let used = data.filter { $0.scope == scope }.compactMap { Int($0.port ?? "") }
        return String((used.max() ?? 0) + 1)
    }

    // MARK: Editing

    /// Detaches a state from the tree (with its descendants) and returns it.
    @discardableResult
    func detach(_ id: String) -> ChartState? {
        if let index = states.firstIndex(where: { $0.id == id }) { return states.remove(at: index) }
        for state in allStates {
            if let index = state.children.firstIndex(where: { $0.id == id }) { return state.children.remove(at: index) }
        }
        return nil
    }

    /// Removes a state, its descendants and every transition touching them.
    func removeState(_ id: String) {
        guard let removed = detach(id) else { return }
        let ids = Set(removed.allStates.map(\.id))
        transitions.removeAll { ids.contains($0.to) || ($0.from.map { ids.contains($0) } ?? false) }
    }

    func renameState(_ old: String, to new: String) {
        state(old)?.id = new
        for index in transitions.indices {
            if transitions[index].from == old { transitions[index].from = new }
            if transitions[index].to == old { transitions[index].to = new }
        }
    }

    /// Places states without layout: children in rows inside their parent, top-level states in a row.
    func prepareLayout() {
        func place(_ list: [ChartState], inside parent: ChartState?) {
            var cursorX = (parent?.x ?? 0) + 20
            var cursorY = (parent?.y ?? 0) + (parent == nil ? 20 : 34)
            var rowHeight = 0.0
            for state in list where state.hasLayout {
                cursorY = max(cursorY, state.y + state.height + 20)
            }
            for state in list where !state.hasLayout {
                if !state.children.isEmpty {
                    state.width = max(state.width, 200)
                    state.height = max(state.height, 140)
                }
                state.x = cursorX
                state.y = cursorY
                state.hasLayout = true
                cursorX += state.width + 30
                rowHeight = max(rowHeight, state.height)
                if let parent, cursorX > parent.x + parent.width - 20 {
                    cursorX = parent.x + 20
                    cursorY += rowHeight + 20
                    rowHeight = 0
                }
            }
            for state in list { place(state.children, inside: state) }
            if let parent {
                // Grow the parent so its children fit.
                let bounds = list.reduce(CGRect.null) { $0.union($1.frame) }
                if !bounds.isNull {
                    parent.width = max(parent.width, bounds.maxX - parent.x + 20)
                    parent.height = max(parent.height, bounds.maxY - parent.y + 20)
                }
            }
        }
        place(states, inside: nil)
    }

    // MARK: Reading

    /// Parses a `<chart>` element; `raw` is its original text when known.
    static func parse(_ element: XMLElement, raw: String?) -> ChartModel {
        let chart = ChartModel(raw: raw)
        for child in element.children ?? [] {
            guard let item = child as? XMLElement else { continue }
            switch item.name {
            case "data":
                chart.data.append(ChartVariable(name: attribute(item, "name") ?? "", scope: attribute(item, "scope") ?? "local",
                                            port: attribute(item, "port"), initial: attribute(item, "initial"),
                                            value: attribute(item, "value")))
            case "state":
                chart.states.append(parseState(item))
            case "transition":
                chart.transitions.append(ChartTransition(from: attribute(item, "from"), to: attribute(item, "to") ?? "",
                                                         label: attribute(item, "label"),
                                                         points: attribute(item, "points")))
            default:
                break
            }
        }
        return chart
    }

    private static func attribute(_ element: XMLElement, _ name: String) -> String? {
        element.attribute(forName: name)?.stringValue
    }

    private static func parseState(_ element: XMLElement) -> ChartState {
        func number(_ name: String) -> Double? {
            attribute(element, name).flatMap { Double($0.trimmingCharacters(in: .whitespaces)) }.flatMap { $0.isFinite ? $0 : nil }
        }
        let x = number("x"), y = number("y")
        let state = ChartState(id: attribute(element, "id") ?? "", x: x ?? 0, y: y ?? 0,
                               width: number("width") ?? 90, height: number("height") ?? 60,
                               hasLayout: x != nil && y != nil, decomposition: attribute(element, "decomposition"),
                               history: attribute(element, "history"))
        for child in element.children ?? [] {
            guard let item = child as? XMLElement else { continue }
            switch item.name {
            case "entry": state.entry = item.stringValue ?? ""
            case "during": state.during = item.stringValue ?? ""
            case "exit": state.exit = item.stringValue ?? ""
            case "state": state.children.append(parseState(item))
            default: break
            }
        }
        return state
    }

    /// Original text of every `<chart>` element of `source`, in document order. Used to keep unedited charts
    /// byte-exact. Returns nil when the scan is ambiguous (for example `<chart` inside a comment).
    static func rawElements(in source: String) -> [String]? {
        var result: [String] = []
        var cursor = source.startIndex
        while let start = source.range(of: "<chart", range: cursor..<source.endIndex) {
            guard start.upperBound < source.endIndex else { return nil }
            let next = source[start.upperBound]
            guard next == ">" || next == "/" || next.isWhitespace else {
                cursor = start.upperBound
                continue
            }
            guard let close = source.range(of: ">", range: start.upperBound..<source.endIndex) else { return nil }
            if source[source.index(before: close.lowerBound)] == "/" {
                result.append(String(source[start.lowerBound..<close.upperBound]))
                cursor = close.upperBound
                continue
            }
            guard let end = source.range(of: "</chart", range: close.upperBound..<source.endIndex),
                  let endClose = source.range(of: ">", range: end.upperBound..<source.endIndex) else { return nil }
            result.append(String(source[start.lowerBound..<endClose.upperBound]))
            cursor = endClose.upperBound
        }
        return result
    }

    // MARK: Writing

    /// Lines of the `<chart>` element at `indent`: the original text when unedited, else the canonical form
    /// (data, then states nested in document order, then transitions).
    func xmlLines(indent: String) -> [String] {
        if let raw { return [indent + raw] }
        if data.isEmpty && states.isEmpty && transitions.isEmpty { return ["\(indent)<chart/>"] }
        var lines = ["\(indent)<chart>"]
        let inner = indent + "  "
        for item in data {
            var text = "\(inner)<data name=\"\(ModelDocument.escape(item.name))\" scope=\"\(ModelDocument.escape(item.scope))\""
            if let port = item.port, !port.isEmpty { text += " port=\"\(ModelDocument.escape(port))\"" }
            if let initial = item.initial, !initial.isEmpty { text += " initial=\"\(ModelDocument.escape(initial))\"" }
            if let value = item.value, !value.isEmpty { text += " value=\"\(ModelDocument.escape(value))\"" }
            lines.append(text + "/>")
        }
        for state in states { Self.write(state, indent: inner, into: &lines) }
        for transition in transitions {
            var text = "\(inner)<transition"
            if let from = transition.from, !from.isEmpty { text += " from=\"\(ModelDocument.escape(from))\"" }
            text += " to=\"\(ModelDocument.escape(transition.to))\""
            if let label = transition.label, !label.isEmpty { text += " label=\"\(ModelDocument.escape(label))\"" }
            if let points = transition.points, !points.isEmpty { text += " points=\"\(ModelDocument.escape(points))\"" }
            lines.append(text + "/>")
        }
        lines.append("\(indent)</chart>")
        return lines
    }

    private static func write(_ state: ChartState, indent: String, into lines: inout [String]) {
        var head = "\(indent)<state id=\"\(ModelDocument.escape(state.id))\""
        head += " x=\"\(ModelDocument.number(state.x))\" y=\"\(ModelDocument.number(state.y))\""
        head += " width=\"\(ModelDocument.number(state.width))\" height=\"\(ModelDocument.number(state.height))\""
        if let decomposition = state.decomposition, !decomposition.isEmpty {
            head += " decomposition=\"\(ModelDocument.escape(decomposition))\""
        }
        if let history = state.history, !history.isEmpty { head += " history=\"\(ModelDocument.escape(history))\"" }
        let actions = [("entry", state.entry), ("during", state.during), ("exit", state.exit)]
            .compactMap { name, text in text.flatMap { $0.isEmpty ? nil : (name, $0) } }
        if actions.isEmpty && state.children.isEmpty {
            lines.append(head + "/>")
            return
        }
        lines.append(head + ">")
        for (name, text) in actions { lines.append("\(indent)  <\(name)>\(escapeText(text))</\(name)>") }
        for child in state.children { write(child, indent: indent + "  ", into: &lines) }
        lines.append("\(indent)</state>")
    }

    /// Escapes element text; line breaks stay literal so multi-line actions remain readable.
    static func escapeText(_ text: String) -> String {
        var result = ""
        for character in text {
            switch character {
            case "&": result += "&amp;"
            case "<": result += "&lt;"
            case ">": result += "&gt;"
            default: result.append(character)
            }
        }
        return result
    }
}
