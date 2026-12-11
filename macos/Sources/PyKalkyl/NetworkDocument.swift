import AppKit

// Network Lab document model (STUDIO.md, "Network spec"): the spec dictionary with a typed graph, JSON snapshots
// for undo and redo, unique node ids and names, graph edits with validation and the automatic layout.

extension NSPasteboard.PasteboardType {
    /// Layer type dragged from the Network Lab library onto the canvas.
    static let networkLayer = NSPasteboard.PasteboardType("com.pykalkyl.nnlayer")
    /// Copied network nodes with the edges between them (JSON).
    static let networkFragment = NSPasteboard.PasteboardType("com.pykalkyl.nnfragment")
}

// MARK: - Layer catalog

/// One layer type of `nn_library` (`nn_layers.catalog()`).
struct NetworkLayerSpec {
    /// `inputs` value meaning "several incoming edges" (merge layers).
    static let many = -1

    let type: String
    let label: String
    let category: String
    let symbol: String
    /// 0, 1 or `many`.
    let inputs: Int
    /// 0 or 1.
    let outputs: Int
    let props: [[String: Any]]
    let help: String

    init(type: String, label: String, category: String, symbol: String, inputs: Int, outputs: Int,
         props: [[String: Any]] = [], help: String = "") {
        self.type = type
        self.label = label
        self.category = category
        self.symbol = symbol
        self.inputs = inputs
        self.outputs = outputs
        self.props = props
        self.help = help
    }

    init?(_ entry: [String: Any]) {
        guard let type = entry["type"] as? String else { return nil }
        self.type = type
        label = entry["label"] as? String ?? type
        category = entry["category"] as? String ?? "Other"
        symbol = entry["symbol"] as? String ?? "square"
        if entry["inputs"] as? String == "many" { inputs = Self.many } else { inputs = entry["inputs"] as? Int ?? 1 }
        outputs = entry["outputs"] as? Int ?? 1
        props = entry["props"] as? [[String: Any]] ?? []
        help = entry["help"] as? String ?? ""
    }

    var acceptsMany: Bool { inputs == Self.many }
    var hasInput: Bool { inputs != 0 }
    var hasOutput: Bool { outputs != 0 }
    var isInput: Bool { inputs == 0 }
    var isHead: Bool { outputs == 0 }

    /// Default property values from the schema.
    var defaults: [String: Any] {
        var values: [String: Any] = [:]
        for prop in props {
            guard let name = prop["name"] as? String else { continue }
            values[name] = NetworkDocument.normalizedValue(prop["default"] ?? NSNull(), kind: prop["kind"] as? String)
        }
        return values
    }

    func prop(_ name: String) -> [String: Any]? { props.first { $0["name"] as? String == name } }
}

/// The layer library: catalog entries in category order, plus the optimizer, schedule and activation names.
struct NetworkLayerCatalog {
    private(set) var layers: [NetworkLayerSpec]
    private(set) var optimizers: [String]
    private(set) var schedules: [String]
    private(set) var activations: [String]
    /// Whether the catalog came from the worker (`nn_library`), not the built-in fallback.
    private(set) var loaded: Bool

    init(layers: [NetworkLayerSpec], optimizers: [String], schedules: [String], activations: [String], loaded: Bool) {
        self.layers = layers
        self.optimizers = optimizers
        self.schedules = schedules
        self.activations = activations
        self.loaded = loaded
    }

    /// Reads an `nn_library` result.
    init?(result: [String: Any]) {
        let layers = (result["layers"] as? [[String: Any]] ?? []).compactMap(NetworkLayerSpec.init)
        guard !layers.isEmpty else { return nil }
        func names(_ key: String, _ fallback: [String]) -> [String] {
            let raw = result[key] as? [Any] ?? []
            let values = raw.compactMap { ($0 as? String) ?? (($0 as? [String: Any])?["id"] as? String)
                ?? (($0 as? [String: Any])?["name"] as? String) }
            return values.isEmpty ? fallback : values
        }
        self.init(layers: layers, optimizers: names("optimizers", Self.builtin.optimizers),
                  schedules: names("schedules", Self.builtin.schedules),
                  activations: names("activations", Self.builtin.activations), loaded: true)
    }

    var categories: [String] {
        var seen: [String] = []
        for layer in layers where !seen.contains(layer.category) { seen.append(layer.category) }
        return seen
    }

    func spec(_ type: String) -> NetworkLayerSpec? {
        layers.first { $0.type == type } ?? Self.builtin.layers.first { $0.type == type }
    }

    /// Ports of a type; unknown types have one input and one output.
    func ports(_ type: String) -> (inputs: Int, outputs: Int) {
        guard let spec = spec(type) else { return (1, 1) }
        return (spec.inputs, spec.outputs)
    }

    /// Structure of the catalog without property schemas, used until `nn_library` answers.
    static let builtin: NetworkLayerCatalog = {
        let table: [(String, String, String, String, Int, Int)] = [
            ("FeatureInput", "Feature input", "Inputs", "tablecells", 0, 1),
            ("SequenceInput", "Sequence input", "Inputs", "waveform.path", 0, 1),
            ("TokenInput", "Token input", "Inputs", "textformat.abc", 0, 1),
            ("Dense", "Dense", "Core", "circle.grid.3x3", 1, 1),
            ("Dropout", "Dropout", "Core", "circle.dotted", 1, 1),
            ("Activation", "Activation", "Core", "function", 1, 1),
            ("Flatten", "Flatten", "Core", "rectangle.compress.vertical", 1, 1),
            ("Reshape", "Reshape", "Core", "square.resize", 1, 1),
            ("BatchNorm", "Batch normalization", "Normalization", "slider.horizontal.3", 1, 1),
            ("LayerNorm", "Layer normalization", "Normalization", "slider.vertical.3", 1, 1),
            ("Conv1D", "Convolution 1-D", "Convolution", "square.stack.3d.up", 1, 1),
            ("MaxPool1D", "Max pooling 1-D", "Convolution", "arrow.down.to.line.compact", 1, 1),
            ("AvgPool1D", "Average pooling 1-D", "Convolution", "equal.square", 1, 1),
            ("GlobalAvgPool1D", "Global average pooling", "Convolution", "sum", 1, 1),
            ("GlobalMaxPool1D", "Global max pooling", "Convolution", "chart.bar.xaxis", 1, 1),
            ("LSTM", "LSTM", "Recurrent", "memorychip", 1, 1),
            ("GRU", "GRU", "Recurrent", "cpu", 1, 1),
            ("SimpleRNN", "Simple recurrent", "Recurrent", "arrow.triangle.2.circlepath", 1, 1),
            ("Embedding", "Embedding", "Sequence", "character.book.closed", 1, 1),
            ("PositionalEncoding", "Positional encoding", "Sequence", "waveform", 1, 1),
            ("MultiHeadAttention", "Multi-head attention", "Sequence", "eye", 1, 1),
            ("LastStep", "Last step", "Sequence", "forward.end", 1, 1),
            ("Add", "Add", "Merge", "plus.circle", NetworkLayerSpec.many, 1),
            ("Multiply", "Multiply", "Merge", "multiply.circle", NetworkLayerSpec.many, 1),
            ("Concatenate", "Concatenate", "Merge", "arrow.triangle.merge", NetworkLayerSpec.many, 1),
            ("RegressionHead", "Regression output", "Outputs", "chart.xyaxis.line", 1, 0),
            ("ClassificationHead", "Classification output", "Outputs", "square.grid.3x3.topleft.filled", 1, 0),
        ]
        return NetworkLayerCatalog(
            layers: table.map { NetworkLayerSpec(type: $0.0, label: $0.1, category: $0.2, symbol: $0.3, inputs: $0.4,
                                                 outputs: $0.5) },
            optimizers: ["adam", "adamw", "sgd", "rmsprop", "lbfgs"],
            schedules: ["constant", "step", "exponential", "cosine", "plateau"],
            activations: ["linear", "relu", "leaky_relu", "elu", "gelu", "silu", "tanh", "sigmoid", "softplus", "softmax"],
            loaded: false)
    }()
}

// MARK: - Graph

struct NetworkNode {
    var id: String
    var type: String
    var name: String
    var props: [String: Any]
    var x: CGFloat
    var y: CGFloat

    static let size = CGSize(width: 196, height: 64)

    init(id: String, type: String, name: String, props: [String: Any] = [:], x: CGFloat, y: CGFloat) {
        self.id = id
        self.type = type
        self.name = name
        self.props = props
        self.x = x
        self.y = y
    }

    init?(_ entry: [String: Any]) {
        guard let id = entry["id"] as? String, let type = entry["type"] as? String else { return nil }
        self.id = id
        self.type = type
        name = entry["name"] as? String ?? id
        props = entry["props"] as? [String: Any] ?? [:]
        x = CGFloat(StudioFormatting.double(entry["x"]) ?? 0)
        y = CGFloat(StudioFormatting.double(entry["y"]) ?? 0)
    }

    var frame: CGRect {
        get { CGRect(origin: CGPoint(x: x, y: y), size: Self.size) }
        set { x = newValue.minX; y = newValue.minY }
    }

    var dictionary: [String: Any] {
        ["id": id, "type": type, "name": name, "props": props, "x": Double(x.rounded()), "y": Double(y.rounded())]
    }
}

struct NetworkEdge: Equatable {
    var from: String
    var to: String
    var port: Int

    init(from: String, to: String, port: Int = 0) {
        self.from = from
        self.to = to
        self.port = port
    }

    init?(_ entry: [String: Any]) {
        guard let from = entry["from"] as? String, let to = entry["to"] as? String else { return nil }
        self.init(from: from, to: to, port: entry["port"] as? Int ?? 0)
    }

    var dictionary: [String: Any] { ["from": from, "to": to, "port": port] }
}

// MARK: - Document

/// The network being edited. Everything except the graph stays in `spec` as JSON values, so keys the window
/// does not know survive a round trip.
final class NetworkDocument {
    static let tasks = ["regression", "classification", "sequence"]

    /// The spec without `graph`.
    private(set) var spec: [String: Any]
    var nodes: [NetworkNode]
    var edges: [NetworkEdge]
    var catalog: NetworkLayerCatalog

    init(spec: [String: Any], catalog: NetworkLayerCatalog = .builtin) {
        self.catalog = catalog
        let completed = Self.completed(spec)
        let graph = completed["graph"] as? [String: Any] ?? [:]
        nodes = (graph["nodes"] as? [[String: Any]] ?? []).compactMap(NetworkNode.init)
        edges = (graph["edges"] as? [[String: Any]] ?? []).compactMap(NetworkEdge.init)
        var rest = completed
        rest["graph"] = nil
        self.spec = rest
        if nodes.isEmpty, completed["graph"] == nil { installDefaultGraph() }
        normalizeProps()
    }

    // MARK: Spec sections

    var name: String {
        get { spec["name"] as? String ?? "net1" }
        set { spec["name"] = newValue }
    }

    var task: String {
        get { spec["task"] as? String ?? "regression" }
        set { spec["task"] = newValue }
    }

    var data: [String: Any] {
        get { spec["data"] as? [String: Any] ?? [:] }
        set { spec["data"] = newValue }
    }

    var training: [String: Any] {
        get { spec["training"] as? [String: Any] ?? [:] }
        set { spec["training"] = newValue }
    }

    /// Value of a nested key path such as "data.split.method".
    func value(_ path: String) -> Any? {
        var current: Any? = spec
        for key in path.split(separator: ".") { current = (current as? [String: Any])?[String(key)] }
        return current
    }

    func setValue(_ value: Any, at path: String) {
        let keys = path.split(separator: ".").map(String.init)
        func set(_ dict: [String: Any], _ keys: ArraySlice<String>) -> [String: Any] {
            var copy = dict
            guard let first = keys.first else { return copy }
            if keys.count == 1 {
                copy[first] = value
            } else {
                copy[first] = set(dict[first] as? [String: Any] ?? [:], keys.dropFirst())
            }
            return copy
        }
        spec = set(spec, keys[...])
    }

    /// The full spec for the worker (`nn_check`, `nn_generate`).
    var specDictionary: [String: Any] {
        var full = spec
        full["graph"] = ["nodes": nodes.map(\.dictionary), "edges": edges.map(\.dictionary)]
        return full
    }

    // MARK: Snapshots

    /// Canonical JSON of the whole spec (undo, dirty tracking).
    func snapshot() -> Data {
        (try? JSONSerialization.data(withJSONObject: specDictionary, options: [.sortedKeys])) ?? Data()
    }

    func restore(_ snapshot: Data) {
        guard let object = try? JSONSerialization.jsonObject(with: snapshot) as? [String: Any] else { return }
        let graph = object["graph"] as? [String: Any] ?? [:]
        nodes = (graph["nodes"] as? [[String: Any]] ?? []).compactMap(NetworkNode.init)
        edges = (graph["edges"] as? [[String: Any]] ?? []).compactMap(NetworkEdge.init)
        var rest = object
        rest["graph"] = nil
        spec = rest
    }

    /// Replaces the whole spec (e.g. after `nn_parse`).
    func replace(with spec: [String: Any]) {
        let other = NetworkDocument(spec: spec, catalog: catalog)
        self.spec = other.spec
        nodes = other.nodes
        edges = other.edges
    }

    // MARK: Defaults

    /// Fills missing sections with the STUDIO.md defaults (a draft spec stays a draft).
    static func completed(_ spec: [String: Any]) -> [String: Any] {
        var result = spec
        result["kind"] = result["kind"] ?? "pykalkyl-network"
        result["version"] = result["version"] ?? 1
        result["name"] = result["name"] ?? "net1"
        result["task"] = result["task"] ?? "regression"
        let defaults = defaultSpec(name: result["name"] as? String ?? "net1", task: result["task"] as? String ?? "regression")
        func merge(_ base: [String: Any], _ given: [String: Any]) -> [String: Any] {
            var out = base
            for (key, value) in given {
                if let inner = value as? [String: Any], let baseInner = base[key] as? [String: Any] {
                    out[key] = merge(baseInner, inner)
                } else {
                    out[key] = value
                }
            }
            return out
        }
        result["data"] = merge(defaults["data"] as? [String: Any] ?? [:], result["data"] as? [String: Any] ?? [:])
        result["training"] = merge(defaults["training"] as? [String: Any] ?? [:],
                                   result["training"] as? [String: Any] ?? [:])
        return result
    }

    static func defaultSpec(name: String, task: String) -> [String: Any] {
        [
            "kind": "pykalkyl-network", "version": 1, "name": name, "task": task,
            "data": [
                "source": "file", "inputs": [String](), "targets": [String](),
                "layout": task == "sequence" ? "windows" : "table",
                "window": ["length": 20, "horizon": 1, "stride": 1, "mode": "many_to_one"],
                "split": ["method": NSNull(), "validation": 0.15, "test": 0.15, "seed": 0],
                "normalize": ["inputs": "standard", "targets": "standard"],
            ] as [String: Any],
            "training": [
                "optimizer": "adam", "learning_rate": 0.001, "epochs": 200, "batch_size": 32,
                "schedule": ["type": "constant", "step": 50, "factor": 0.5, "patience": 5, "min_lr": 1e-6],
                "early_stopping": ["enabled": true, "monitor": "val_loss", "patience": 20, "min_delta": 0.0,
                                   "restore_best": true],
                "clip_norm": NSNull(), "weight_decay": 0.0, "momentum": 0.9, "seed": 0, "dtype": "float32",
            ] as [String: Any],
        ]
    }

    /// Node types and props of the default network for a task (top to bottom).
    static func defaultChain(task: String) -> [(String, String, [String: Any])] {
        switch task {
        case "sequence":
            return [("SequenceInput", "input", [:]),
                    ("LSTM", "lstm_1", ["units": 32, "return_sequences": false]),
                    ("RegressionHead", "output", [:])]
        case "classification":
            return [("FeatureInput", "input", [:]),
                    ("Dense", "dense_1", ["units": 32, "activation": "relu"]),
                    ("Dense", "dense_2", ["units": 16, "activation": "relu"]),
                    ("ClassificationHead", "output", [:])]
        default:
            return [("FeatureInput", "input", [:]),
                    ("Dense", "dense_1", ["units": 32, "activation": "relu"]),
                    ("Dense", "dense_2", ["units": 16, "activation": "relu"]),
                    ("RegressionHead", "output", [:])]
        }
    }

    /// Replaces the graph with the default network of the current task.
    func installDefaultGraph() {
        nodes = []
        edges = []
        var previous: String?
        for (index, entry) in Self.defaultChain(task: task).enumerated() {
            let id = "n\(index + 1)"
            var props = catalog.spec(entry.0)?.defaults ?? [:]
            props.merge(entry.2) { $1 }
            nodes.append(NetworkNode(id: id, type: entry.0, name: entry.1, props: props, x: 240,
                                     y: 40 + CGFloat(index) * 110))
            if let previous { edges.append(NetworkEdge(from: previous, to: id)) }
            previous = id
        }
    }

    /// Whether the graph is (structurally) the default network of `task`, so replacing it loses nothing.
    func isDefaultGraph(for task: String) -> Bool {
        let chain = Self.defaultChain(task: task)
        guard nodes.count == chain.count, edges.count == chain.count - 1 else { return false }
        let ordered = topologicalOrder()
        guard ordered.count == nodes.count else { return false }
        for (node, entry) in zip(ordered, chain) {
            guard node.type == entry.0 else { return false }
            for (key, value) in entry.2 where "\(node.props[key] ?? "")" != "\(value)" { return false }
        }
        return zip(ordered, ordered.dropFirst()).allSatisfy { pair in
            edges.contains { $0.from == pair.0.id && $0.to == pair.1.id }
        }
    }

    /// Fills missing props from the catalog defaults and turns text shapes ("-1,1") into arrays.
    func normalizeProps() {
        for index in nodes.indices {
            guard let spec = catalog.spec(nodes[index].type), !spec.props.isEmpty else { continue }
            var props = spec.defaults
            for (key, value) in nodes[index].props {
                props[key] = Self.normalizedValue(value, kind: spec.prop(key)?["kind"] as? String)
            }
            nodes[index].props = props
        }
    }

    static func normalizedValue(_ value: Any, kind: String?) -> Any {
        if kind == "shape", let text = value as? String {
            return text.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        }
        return value
    }

    // MARK: Names

    static func isIdentifierName(_ text: String) -> Bool {
        guard let first = text.unicodeScalars.first,
              CharacterSet.letters.contains(first) || first == "_" else { return false }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "_"))
        let keywords: Set<String> = ["False", "None", "True", "and", "as", "assert", "async", "await", "break",
                                     "class", "continue", "def", "del", "elif", "else", "except", "finally", "for",
                                     "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not",
                                     "or", "pass", "raise", "return", "try", "while", "with", "yield"]
        return text.unicodeScalars.allSatisfy { allowed.contains($0) && $0.isASCII } && !keywords.contains(text)
    }

    func uniqueID() -> String {
        let used = Set(nodes.map(\.id))
        var index = nodes.count + 1
        while used.contains("n\(index)") { index += 1 }
        return "n\(index)"
    }

    /// Base of the automatic node name: "input", "output", "dense", "lstm", "conv1d", …
    static func baseName(for type: String, catalog: NetworkLayerCatalog) -> String {
        if let spec = catalog.spec(type) {
            if spec.isInput { return "input" }
            if spec.isHead { return "output" }
        }
        switch type {
        case "BatchNorm": return "batch_norm"
        case "LayerNorm": return "layer_norm"
        case "MultiHeadAttention": return "attention"
        case "PositionalEncoding": return "positions"
        case "SimpleRNN": return "rnn"
        case "GlobalAvgPool1D": return "global_avg_pool"
        case "GlobalMaxPool1D": return "global_max_pool"
        case "MaxPool1D": return "max_pool"
        case "AvgPool1D": return "avg_pool"
        case "LastStep": return "last_step"
        default: return type.lowercased()
        }
    }

    func uniqueName(for type: String, excluding id: String? = nil) -> String {
        let used = Set(nodes.filter { $0.id != id }.map(\.name))
        let base = Self.baseName(for: type, catalog: catalog)
        if (base == "input" || base == "output"), !used.contains(base) { return base }
        var index = 1
        while used.contains("\(base)_\(index)") { index += 1 }
        return "\(base)_\(index)"
    }

    func isNameTaken(_ name: String, except id: String) -> Bool { nodes.contains { $0.name == name && $0.id != id } }

    // MARK: Graph queries

    func node(_ id: String) -> NetworkNode? { nodes.first { $0.id == id } }
    func index(of id: String) -> Int? { nodes.firstIndex { $0.id == id } }

    /// Incoming edges of a node in port order.
    func incoming(_ id: String) -> [NetworkEdge] { edges.filter { $0.to == id }.sorted { $0.port < $1.port } }
    func outgoing(_ id: String) -> [NetworkEdge] { edges.filter { $0.from == id } }

    /// Whether `target` can be reached from `source` along the edges.
    func reaches(_ source: String, _ target: String) -> Bool {
        var stack = [source], seen = Set<String>()
        while let current = stack.popLast() {
            if current == target { return true }
            guard seen.insert(current).inserted else { continue }
            stack += edges.filter { $0.from == current }.map(\.to)
        }
        return false
    }

    /// Nodes upstream and downstream of `id` (inclusive).
    func lineage(of id: String) -> Set<String> {
        var result: Set<String> = [id]
        var stack = [id]
        while let current = stack.popLast() {
            for edge in edges where edge.to == current && result.insert(edge.from).inserted { stack.append(edge.from) }
        }
        stack = [id]
        while let current = stack.popLast() {
            for edge in edges where edge.from == current && result.insert(edge.to).inserted { stack.append(edge.to) }
        }
        return result
    }

    /// Nodes in topological order (Kahn; ties by y then x). Nodes on cycles are left out.
    func topologicalOrder() -> [NetworkNode] {
        var indegree: [String: Int] = [:]
        for node in nodes { indegree[node.id] = 0 }
        for edge in edges where indegree[edge.to] != nil && indegree[edge.from] != nil { indegree[edge.to, default: 0] += 1 }
        var ready = nodes.filter { indegree[$0.id] == 0 }
        var result: [NetworkNode] = []
        while !ready.isEmpty {
            ready.sort { ($0.y, $0.x) < ($1.y, $1.x) }
            let node = ready.removeFirst()
            result.append(node)
            for edge in edges where edge.from == node.id {
                guard let count = indegree[edge.to] else { continue }
                indegree[edge.to] = count - 1
                if count - 1 == 0, let next = self.node(edge.to) { ready.append(next) }
            }
        }
        return result
    }

    // MARK: Graph edits

    /// Adds a node of `type` with its frame centred at `center`; returns its id.
    @discardableResult
    func addNode(type: String, center: CGPoint, props: [String: Any]? = nil) -> String {
        let id = uniqueID()
        var values = catalog.spec(type)?.defaults ?? [:]
        if let props { values.merge(props) { $1 } }
        let size = NetworkNode.size
        let x = max(0, ((center.x - size.width / 2) / 10).rounded() * 10)
        let y = max(0, ((center.y - size.height / 2) / 10).rounded() * 10)
        nodes.append(NetworkNode(id: id, type: type, name: uniqueName(for: type), props: values, x: x, y: y))
        return id
    }

    func remove(ids: Set<String>) {
        nodes.removeAll { ids.contains($0.id) }
        let affected = Set(edges.filter { ids.contains($0.from) }.map(\.to))
        edges.removeAll { ids.contains($0.from) || ids.contains($0.to) }
        affected.forEach(renumberPorts)
    }

    func removeEdge(_ edge: NetworkEdge) {
        edges.removeAll { $0 == edge }
        renumberPorts(edge.to)
    }

    /// Ports of a node's incoming edges become 0, 1, 2, … in their current order.
    func renumberPorts(_ id: String) {
        let ordered = incoming(id)
        for (port, edge) in ordered.enumerated() {
            if let index = edges.firstIndex(of: edge) { edges[index].port = port }
        }
    }

    /// Why an edge from `source` to `target` is not allowed, or nil.
    func connectionProblem(from source: String, to target: String) -> String? {
        guard let from = node(source), let to = node(target) else { return "Unknown layer" }
        if source == target { return "A layer cannot feed itself" }
        if catalog.ports(from.type).outputs == 0 { return "\(from.name) is an output layer and has no output" }
        if catalog.ports(to.type).inputs == 0 { return "\(to.name) is an input layer and takes no input" }
        if edges.contains(where: { $0.from == source && $0.to == target }) {
            return "\(from.name) already feeds \(to.name)"
        }
        if reaches(target, source) { return "Connecting \(from.name) to \(to.name) would create a cycle" }
        return nil
    }

    /// Connects `source` to `target`. Single-input layers replace their incoming edge; merge layers append a
    /// new port. Returns a problem description instead when the edge is not allowed.
    @discardableResult
    func connect(from source: String, to target: String) -> String? {
        if let problem = connectionProblem(from: source, to: target) { return problem }
        guard let to = node(target) else { return "Unknown layer" }
        if catalog.ports(to.type).inputs == NetworkLayerSpec.many {
            let port = (incoming(target).map(\.port).max() ?? -1) + 1
            edges.append(NetworkEdge(from: source, to: target, port: port))
        } else {
            edges.removeAll { $0.to == target }
            edges.append(NetworkEdge(from: source, to: target, port: 0))
        }
        return nil
    }

    // MARK: Fragments (copy, paste, duplicate)

    func fragment(ids: Set<String>) -> [String: Any] {
        ["nodes": nodes.filter { ids.contains($0.id) }.map(\.dictionary),
         "edges": edges.filter { ids.contains($0.from) && ids.contains($0.to) }.map(\.dictionary)]
    }

    /// Inserts a fragment with new ids and names, shifted by `offset`; returns the new ids.
    func paste(_ fragment: [String: Any], offset: CGPoint) -> [String] {
        let pasted = (fragment["nodes"] as? [[String: Any]] ?? []).compactMap(NetworkNode.init)
        var mapping: [String: String] = [:]
        var added: [String] = []
        for var node in pasted {
            let id = uniqueID()
            mapping[node.id] = id
            node.id = id
            node.name = isNameTaken(node.name, except: id) ? uniqueName(for: node.type) : node.name
            node.x = max(0, node.x + offset.x)
            node.y = max(0, node.y + offset.y)
            nodes.append(node)
            added.append(id)
        }
        for edge in (fragment["edges"] as? [[String: Any]] ?? []).compactMap(NetworkEdge.init) {
            guard let from = mapping[edge.from], let to = mapping[edge.to] else { continue }
            edges.append(NetworkEdge(from: from, to: to, port: edge.port))
        }
        return added
    }

    // MARK: Layout

    /// Layered layout: longest-path layers from the inputs, each layer centred, ordered by the mean position
    /// of its predecessors (one sweep).
    func arrange(origin: CGPoint = CGPoint(x: 60, y: 40), columnGap: CGFloat = 36, rowGap: CGFloat = 46) {
        guard !nodes.isEmpty else { return }
        var layer: [String: Int] = [:]
        let order = topologicalOrder()
        for node in order {
            let parents = edges.filter { $0.to == node.id }.compactMap { layer[$0.from] }
            layer[node.id] = (parents.max() ?? -1) + 1
        }
        // Nodes on cycles (not reachable in the order) go to a last layer.
        let deepest = layer.values.max() ?? 0
        for node in nodes where layer[node.id] == nil { layer[node.id] = deepest + 1 }
        let count = (layer.values.max() ?? 0) + 1
        var rows: [[String]] = Array(repeating: [], count: count)
        for node in nodes.sorted(by: { ($0.x, $0.y) < ($1.x, $1.y) }) { rows[layer[node.id] ?? 0].append(node.id) }
        var column: [String: CGFloat] = [:]
        for (depth, row) in rows.enumerated() {
            if depth > 0 {
                func key(_ id: String) -> CGFloat {
                    let parents = incoming(id).compactMap { column[$0.from] }
                    return parents.isEmpty ? CGFloat.greatestFiniteMagnitude / 2 : parents.reduce(0, +) / CGFloat(parents.count)
                }
                rows[depth] = row.sorted { key($0) < key($1) }
            }
            for (index, id) in rows[depth].enumerated() { column[id] = CGFloat(index) - CGFloat(rows[depth].count - 1) / 2 }
        }
        let widest = CGFloat(rows.map(\.count).max() ?? 1)
        let size = NetworkNode.size
        let centerX = origin.x + (widest * size.width + (widest - 1) * columnGap) / 2
        for (depth, row) in rows.enumerated() {
            for id in row {
                guard let index = index(of: id), let offset = column[id] else { continue }
                nodes[index].x = (centerX + offset * (size.width + columnGap) - size.width / 2).rounded()
                nodes[index].y = origin.y + CGFloat(depth) * (size.height + rowGap)
            }
        }
    }

    /// Replaces a head's type when the task changes (keeps id, name and edges).
    func matchHead(to task: String) {
        let wanted = task == "classification" ? "ClassificationHead" : "RegressionHead"
        for index in nodes.indices where catalog.spec(nodes[index].type)?.isHead == true && nodes[index].type != wanted {
            nodes[index].type = wanted
            nodes[index].props = catalog.spec(wanted)?.defaults ?? [:]
        }
    }

    // MARK: Display helpers

    /// Short summary of the key props ("32 · relu").
    func summary(of node: NetworkNode) -> String {
        let props = node.props
        func text(_ key: String) -> String? {
            guard let value = props[key], !(value is NSNull) else { return nil }
            if let array = value as? [Any] { return array.map { "\($0)" }.joined(separator: "×") }
            if let bool = value as? Bool { return bool ? key.replacingOccurrences(of: "_", with: " ") : nil }
            return StudioFormatting.number(value, digits: 4) == StudioFormatting.missing ? "\(value)"
                : StudioFormatting.number(value, digits: 4)
        }
        var parts: [String] = []
        switch node.type {
        case "Dense": parts = [text("units"), text("activation")].compactMap { $0 }
        case "Dropout": parts = [text("rate").map { "rate \($0)" }].compactMap { $0 }
        case "Activation": parts = [text("function")].compactMap { $0 }
        case "Reshape": parts = [text("shape")].compactMap { $0 }
        case "Conv1D":
            parts = [text("filters"), text("kernel").map { "k\($0)" }, text("activation")].compactMap { $0 }
        case "MaxPool1D", "AvgPool1D": parts = [text("pool").map { "pool \($0)" }].compactMap { $0 }
        case "LSTM", "GRU", "SimpleRNN":
            parts = [text("units")].compactMap { $0 }
            if props["direction"] as? String == "both" { parts.append("bidirectional") }
            if props["return_sequences"] as? Bool == true { parts.append("sequences") }
        case "Embedding": parts = [text("dim").map { "dim \($0)" }].compactMap { $0 }
        case "TokenInput": parts = [text("vocabulary").map { "vocab \($0)" }].compactMap { $0 }
        case "MultiHeadAttention":
            parts = [text("heads").map { "\($0) heads" }, props["causal"] as? Bool == true ? "causal" : nil].compactMap { $0 }
        case "RegressionHead": parts = [text("loss")].compactMap { $0 }
        case "ClassificationHead": parts = [text("mode")].compactMap { $0 }
        default: break
        }
        return parts.joined(separator: " · ")
    }

    func label(of type: String) -> String { catalog.spec(type)?.label ?? type }
}
