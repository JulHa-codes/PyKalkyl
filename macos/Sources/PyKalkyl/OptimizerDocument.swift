import AppKit

// Optimizer Studio document (STUDIO.md, "Optimizer spec"): the spec dictionary as a typed Swift model,
// JSON snapshot undo/redo, dirty tracking, defaults for a new problem and the file names of a problem.

// MARK: - JSON values

/// A JSON value that can be compared (solver options, keys the typed model does not know).
enum JSONValue: Equatable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    init(_ value: Any?) {
        switch value {
        case nil, is NSNull:
            self = .null
        case let number as NSNumber:
            if CFGetTypeID(number) == CFBooleanGetTypeID() {
                self = .bool(number.boolValue)
            } else if CFNumberIsFloatType(number) {
                self = .double(number.doubleValue)
            } else {
                self = .int(number.intValue)
            }
        case let text as String:
            self = .string(text)
        case let list as [Any]:
            self = .array(list.map { JSONValue($0) })
        case let object as [String: Any]:
            self = .object(object.mapValues { JSONValue($0) })
        default:
            self = .null
        }
    }

    /// The value for JSONSerialization.
    var any: Any {
        switch self {
        case .null: return NSNull()
        case let .bool(value): return value
        case let .int(value): return value
        case let .double(value): return value.isFinite ? value : NSNull()
        case let .string(value): return value
        case let .array(values): return values.map(\.any)
        case let .object(values): return values.mapValues(\.any)
        }
    }

    var string: String? { if case let .string(value) = self { return value } else { return nil } }

    var double: Double? {
        switch self {
        case let .int(value): return Double(value)
        case let .double(value): return value
        default: return nil
        }
    }
}

private func objectValues(_ value: Any?) -> [String: JSONValue] {
    (value as? [String: Any] ?? [:]).mapValues { JSONValue($0) }
}

private func number(_ value: Any?, _ fallback: Double) -> Double {
    StudioFormatting.double(value) ?? fallback
}

private func integer(_ value: Any?, _ fallback: Int) -> Int {
    StudioFormatting.double(value).flatMap { $0.isFinite ? Int($0) : nil } ?? fallback
}

private func names(_ value: Any?) -> [String] {
    if let text = value as? String { return text.isEmpty ? [] : [text] }
    return (value as? [Any] ?? []).compactMap { $0 as? String }
}

// MARK: - Typed spec

/// Model `y = f(x, p)` or objective `f(p)`: one expression or a code block with a function.
struct OptimizerFunction: Equatable {
    var form = "expression"
    var expression = ""
    var code = ""
    var extra: [String: JSONValue] = [:]

    init() {}

    init(_ dictionary: [String: Any]?) {
        let dictionary = dictionary ?? [:]
        form = dictionary["form"] as? String == "code" ? "code" : "expression"
        expression = dictionary["expression"] as? String ?? ""
        code = dictionary["code"] as? String ?? ""
        extra = objectValues(dictionary).filter { !["form", "expression", "code"].contains($0.key) }
    }

    var dictionary: [String: Any] {
        var out = extra.mapValues(\.any)
        out["form"] = form
        out["expression"] = expression
        out["code"] = code
        return out
    }

    /// The text of the active form.
    var text: String { form == "code" ? code : expression }
}

struct OptimizerParameter: Equatable {
    var name: String
    var initial = 1.0
    var lower: Double?
    var upper: Double?
    var fixed = false
    var scale = 1.0
    var extra: [String: JSONValue] = [:]

    init(name: String, initial: Double = 1.0, lower: Double? = nil, upper: Double? = nil, fixed: Bool = false,
         scale: Double = 1.0) {
        self.name = name
        self.initial = initial
        self.lower = lower
        self.upper = upper
        self.fixed = fixed
        self.scale = scale
    }

    init(_ dictionary: [String: Any]) {
        name = dictionary["name"] as? String ?? "p"
        initial = number(dictionary["initial"], 1.0)
        lower = StudioFormatting.double(dictionary["lower"])
        upper = StudioFormatting.double(dictionary["upper"])
        fixed = dictionary["fixed"] as? Bool ?? false
        scale = number(dictionary["scale"], 1.0)
        extra = objectValues(dictionary).filter { !["name", "initial", "lower", "upper", "fixed", "scale"].contains($0.key) }
    }

    var dictionary: [String: Any] {
        var out = extra.mapValues(\.any)
        out["name"] = name
        out["initial"] = initial
        out["lower"] = lower ?? NSNull()
        out["upper"] = upper ?? NSNull()
        out["fixed"] = fixed
        out["scale"] = scale
        return out
    }

    var bounded: Bool { lower != nil || upper != nil }
}

/// `Σ coefficient·parameter  sense  rhs`; terms keep the user's order.
struct OptimizerLinearConstraint: Equatable {
    struct Term: Equatable {
        var name: String
        var value: Double
    }

    var terms: [Term] = []
    var sense = "<="
    var rhs = 0.0

    init(terms: [Term] = [], sense: String = "<=", rhs: Double = 0) {
        self.terms = terms
        self.sense = sense
        self.rhs = rhs
    }

    init(_ dictionary: [String: Any]) {
        // JSON objects lose their order; sort by name for a stable display.
        let coefficients = dictionary["coefficients"] as? [String: Any] ?? [:]
        terms = coefficients.keys.sorted().compactMap { key in
            StudioFormatting.double(coefficients[key]).map { Term(name: key, value: $0) }
        }
        sense = dictionary["sense"] as? String ?? "<="
        rhs = number(dictionary["rhs"], 0)
    }

    var dictionary: [String: Any] {
        var coefficients: [String: Any] = [:]
        for term in terms { coefficients[term.name] = term.value }
        return ["coefficients": coefficients, "sense": sense, "rhs": rhs]
    }

    /// "a + 2*k - 0.5*c".
    var text: String { Self.format(terms) }

    static func format(_ terms: [Term]) -> String {
        var out = ""
        for (index, term) in terms.enumerated() {
            let magnitude = abs(term.value)
            let body = magnitude == 1 ? term.name : "\(StudioFormatting.number(magnitude, digits: 10))*\(term.name)"
            if index == 0 {
                out = (term.value < 0 ? "-" : "") + body
            } else {
                out += (term.value < 0 ? " - " : " + ") + body
            }
        }
        return out
    }

    /// Parses "a + 2*k - c/2"-like sums of `[number*]name` or `name[*number]` terms; repeated names add up.
    static func parse(_ text: String) -> Result<[Term], OptimizerTextError> {
        let source = text.replacingOccurrences(of: "−", with: "-").replacingOccurrences(of: "·", with: "*")
            .replacingOccurrences(of: "×", with: "*").filter { !$0.isWhitespace }
        guard !source.isEmpty else { return .failure(OptimizerTextError("Enter a sum like a + 2*k")) }
        // Split into signed terms; a sign right after a number's exponent ("1e-3") belongs to the number.
        var pieces: [String] = []
        var current = ""
        let characters = Array(source)
        for (index, character) in characters.enumerated() {
            if (character == "+" || character == "-") && !current.isEmpty {
                let previous = characters[index - 1]
                let exponent = (previous == "e" || previous == "E") && index >= 2 && characters[index - 2].isNumber
                    && current.dropLast().allSatisfy({ $0.isNumber || $0 == "." || $0 == "+" || $0 == "-" })
                if !exponent && previous != "*" && previous != "/" {
                    pieces.append(current)
                    current = ""
                }
            }
            current.append(character)
        }
        pieces.append(current)
        var terms: [Term] = []
        for piece in pieces {
            var body = Substring(piece)
            var sign = 1.0
            while let first = body.first, first == "+" || first == "-" {
                if first == "-" { sign = -sign }
                body = body.dropFirst()
            }
            guard !body.isEmpty else { return .failure(OptimizerTextError("A term is missing after a sign")) }
            var coefficient = 1.0
            var name: String?
            for factor in body.split(separator: "*", omittingEmptySubsequences: false) {
                var factor = factor
                var divisor: Double?
                if let slash = factor.firstIndex(of: "/") {
                    guard let value = Double(factor[factor.index(after: slash)...]), value != 0 else {
                        return .failure(OptimizerTextError("Divide by a nonzero number only"))
                    }
                    divisor = value
                    factor = factor[..<slash]
                }
                if let value = Double(factor) {
                    coefficient *= value
                } else if isIdentifier(String(factor)) {
                    guard name == nil else {
                        return .failure(OptimizerTextError("\(piece) multiplies two parameters; linear constraints "
                                                           + "need one parameter per term"))
                    }
                    name = String(factor)
                } else {
                    return .failure(OptimizerTextError("Cannot read \(factor.isEmpty ? piece : String(factor))"))
                }
                if let divisor { coefficient /= divisor }
            }
            guard let name else {
                return .failure(OptimizerTextError("Move the constant \(piece) to the right-hand side"))
            }
            if let index = terms.firstIndex(where: { $0.name == name }) {
                terms[index].value += sign * coefficient
            } else {
                terms.append(Term(name: name, value: sign * coefficient))
            }
        }
        return .success(terms)
    }
}

struct OptimizerNonlinearConstraint: Equatable {
    var expression = ""
    var sense = "<="
    var rhs = 0.0

    init(expression: String = "", sense: String = "<=", rhs: Double = 0) {
        self.expression = expression
        self.sense = sense
        self.rhs = rhs
    }

    init(_ dictionary: [String: Any]) {
        expression = dictionary["expression"] as? String ?? ""
        sense = dictionary["sense"] as? String ?? "<="
        rhs = number(dictionary["rhs"], 0)
    }

    var dictionary: [String: Any] { ["expression": expression, "sense": sense, "rhs": rhs] }
}

struct OptimizerTextError: Error, Equatable {
    let message: String
    init(_ message: String) { self.message = message }
}

/// Whether `text` is a Python identifier (ASCII letters, digits, `_`; not a keyword).
func isIdentifier(_ text: String) -> Bool {
    guard let first = text.unicodeScalars.first, first == "_" || CharacterSet.letters.contains(first),
          text.unicodeScalars.allSatisfy({ $0 == "_" || ($0.isASCII && CharacterSet.alphanumerics.contains($0)) })
    else { return false }
    return !OptimizerSpec.keywords.contains(text)
}

/// The optimizer spec (`kind: "pykalkyl-optimizer"`, version 1).
struct OptimizerSpec: Equatable {
    static let keywords: Set<String> = [
        "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
        "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda",
        "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
    ]
    static let losses = ["linear", "soft_l1", "huber", "cauchy", "arctan"]
    static let senses = ["<=", "==", ">="]

    var name = "fit1"
    var mode = "fit"
    var source = "file"
    var inputs: [String] = []
    var outputs: [String] = []
    /// null, a variable name, a number or one number per output.
    var weights = JSONValue.null
    var splitMethod = "none"
    var splitValidation = 0.2
    var splitSeed = 0
    var model = OptimizerFunction()
    var objective = OptimizerFunction()
    var parameters: [OptimizerParameter] = []
    var linear: [OptimizerLinearConstraint] = []
    var nonlinear: [OptimizerNonlinearConstraint] = []
    var solver = "least_squares"
    var options: [String: JSONValue] = [:]
    var loss = "linear"
    var multistartCount = 0
    var multistartSeed = 0
    var confidence = 0.95
    /// Keys the typed model does not know, by section ("" = top level); written back unchanged.
    var extras: [String: [String: JSONValue]] = [:]

    init() {}

    init(_ dictionary: [String: Any]) {
        let known: [String: Set<String>] = [
            "": ["kind", "version", "checksum", "name", "mode", "data", "model", "objective", "parameters",
                 "constraints", "solver", "validation"],
            "data": ["source", "inputs", "outputs", "weights", "split"],
            "constraints": ["linear", "nonlinear"],
            "solver": ["id", "options", "loss", "multistart"],
            "validation": ["confidence"],
        ]
        for (section, keys) in known {
            let values = section.isEmpty ? objectValues(dictionary) : objectValues(dictionary[section])
            let unknown = values.filter { !keys.contains($0.key) }
            if !unknown.isEmpty { extras[section] = unknown }
        }
        name = dictionary["name"] as? String ?? "problem"
        mode = dictionary["mode"] as? String == "minimize" ? "minimize" : "fit"
        let data = dictionary["data"] as? [String: Any] ?? [:]
        source = data["source"] as? String == "workspace" ? "workspace" : "file"
        inputs = names(data["inputs"])
        outputs = names(data["outputs"])
        weights = JSONValue(data["weights"])
        let split = data["split"] as? [String: Any] ?? [:]
        splitMethod = split["method"] as? String ?? "none"
        splitValidation = number(split["validation"], 0.2)
        splitSeed = integer(split["seed"], 0)
        model = OptimizerFunction(dictionary["model"] as? [String: Any])
        objective = OptimizerFunction(dictionary["objective"] as? [String: Any])
        parameters = (dictionary["parameters"] as? [[String: Any]] ?? []).map(OptimizerParameter.init)
        let constraints = dictionary["constraints"] as? [String: Any] ?? [:]
        linear = (constraints["linear"] as? [[String: Any]] ?? []).map(OptimizerLinearConstraint.init)
        nonlinear = (constraints["nonlinear"] as? [[String: Any]] ?? []).map(OptimizerNonlinearConstraint.init)
        let solver = dictionary["solver"] as? [String: Any] ?? [:]
        self.solver = solver["id"] as? String ?? (mode == "fit" ? "least_squares" : "slsqp")
        options = objectValues(solver["options"])
        loss = solver["loss"] as? String ?? "linear"
        let multistart = solver["multistart"] as? [String: Any] ?? [:]
        multistartCount = integer(multistart["count"] ?? solver["multistart"], 0)
        multistartSeed = integer(multistart["seed"], 0)
        confidence = number((dictionary["validation"] as? [String: Any])?["confidence"], 0.95)
    }

    /// The spec as a JSON object for the worker.
    var dictionary: [String: Any] {
        func section(_ name: String) -> [String: Any] { (extras[name] ?? [:]).mapValues(\.any) }
        var out = section("")
        out["kind"] = "pykalkyl-optimizer"
        out["version"] = 1
        out["name"] = name
        out["mode"] = mode
        var data = section("data")
        data["source"] = source
        data["inputs"] = inputs
        data["outputs"] = outputs
        data["weights"] = weights.any
        data["split"] = ["method": splitMethod, "validation": splitValidation, "seed": splitSeed]
        out["data"] = data
        out["model"] = model.dictionary
        out["objective"] = objective.dictionary
        out["parameters"] = parameters.map(\.dictionary)
        var constraints = section("constraints")
        constraints["linear"] = linear.map(\.dictionary)
        constraints["nonlinear"] = nonlinear.map(\.dictionary)
        out["constraints"] = constraints
        var solver = section("solver")
        solver["id"] = self.solver
        solver["options"] = options.mapValues(\.any)
        solver["loss"] = loss
        solver["multistart"] = ["count": multistartCount, "seed": multistartSeed]
        out["solver"] = solver
        var validation = section("validation")
        validation["confidence"] = confidence
        out["validation"] = validation
        return out
    }

    /// Canonical JSON (sorted keys), used for undo snapshots.
    var snapshot: Data {
        (try? JSONSerialization.data(withJSONObject: dictionary, options: [.sortedKeys])) ?? Data()
    }

    var isFit: Bool { mode == "fit" }

    /// The model (fit) or the objective (minimize).
    var function: OptimizerFunction {
        get { isFit ? model : objective }
        set { if isFit { model = newValue } else { objective = newValue } }
    }

    var functionKey: String { isFit ? "model" : "objective" }

    /// Weights as a variable name, if they are one.
    var weightsName: String? { weights.string }

    var parameterNames: [String] { parameters.map(\.name) }
    var freeCount: Int { parameters.filter { !$0.fixed }.count }
    var hasBounds: Bool { parameters.contains { !$0.fixed && $0.bounded } }
    var hasLinear: Bool { !linear.isEmpty }
    var hasNonlinear: Bool { !nonlinear.isEmpty }

    /// Names the model or objective receives as data: inputs (fit), or all data variables (minimize).
    var dataNames: [String] {
        var out = inputs
        if !isFit { out += outputs.filter { !out.contains($0) } }
        return out
    }

    /// `def model(t, a, k, c):` template for the code form, returning `body`.
    func codeTemplate(body: String? = nil) -> String {
        let arguments = (isFit ? inputs : []) + parameterNames
        let header = "def \(functionKey)(\(arguments.joined(separator: ", "))):"
        let doc = isFit
            ? "    \"\"\"Return the model output for the inputs and parameters (shape (N,) or (N, outputs)).\"\"\""
            : "    \"\"\"Return the objective value to minimize (a number).\"\"\""
        var expression = body?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if expression.isEmpty {
            expression = isFit ? (inputs.first.map { "0.0 * \($0)" } ?? "0.0") : "0.0"
        }
        return "\(header)\n\(doc)\n    return \(expression)\n"
    }

    // MARK: Defaults

    /// A new problem: least squares fit (or a constrained minimization) with no data yet.
    static func newProblem(name: String, mode: String = "fit") -> OptimizerSpec {
        var spec = OptimizerSpec()
        spec.name = name
        spec.mode = mode
        spec.solver = mode == "fit" ? "least_squares" : "nelder_mead"
        return spec
    }
}

// MARK: - Document

/// The edited spec with undo/redo (JSON snapshots), dirty tracking and file locations.
final class OptimizerDocument {
    private(set) var spec: OptimizerSpec
    /// The definition script (`<name>_problem.py`), nil until saved or opened.
    var path: URL?
    /// Where the tool writes its files (the definition script's folder, or the session folder).
    var directory: URL
    let undoManager = UndoManager()
    /// Called after every change (edit, undo, redo, load) with the previous spec.
    var onChange: ((OptimizerSpec) -> Void)?
    private var savedSnapshot: Data?
    private var coalesceKey: String?
    private var coalesceTime = Date.distantPast

    init(spec: OptimizerSpec, path: URL?, directory: URL) {
        self.spec = spec
        self.path = path
        self.directory = path?.deletingLastPathComponent() ?? directory
        undoManager.levelsOfUndo = 200
        undoManager.groupsByEvent = false
        if path != nil { savedSnapshot = spec.snapshot }
    }

    var isDirty: Bool { savedSnapshot != spec.snapshot }

    /// Changes the spec as one undoable step named `action`. Edits with the same `coalescing` key within
    /// 1.5 s (typing in a field) form one undo step.
    func edit(_ action: String, coalescing key: String? = nil, _ change: (inout OptimizerSpec) -> Void) {
        var next = spec
        change(&next)
        guard next != spec else { return }
        let now = Date()
        let merge = key != nil && key == coalesceKey && now.timeIntervalSince(coalesceTime) < 1.5
            && !undoManager.isUndoing && !undoManager.isRedoing && undoManager.canUndo
        if !merge { registerUndo(of: spec, action: action) }
        coalesceKey = key
        coalesceTime = now
        apply(next)
    }

    /// Replaces the spec (e.g. after parsing a script) as an undoable step.
    func replace(with spec: OptimizerSpec, action: String) {
        edit(action) { $0 = spec }
    }

    /// Loads a spec without undo (opening a script); `saved` marks it as the saved state.
    func load(_ spec: OptimizerSpec, saved: Bool) {
        undoManager.removeAllActions()
        coalesceKey = nil
        if saved { savedSnapshot = spec.snapshot }
        apply(spec, force: true)
    }

    func markSaved() {
        savedSnapshot = spec.snapshot
        coalesceKey = nil
    }

    /// Ends the current coalescing run, so the next edit is a new undo step.
    func breakCoalescing() { coalesceKey = nil }

    private func registerUndo(of previous: OptimizerSpec, action: String) {
        // Every edit is its own undo group (not one group per event), so programmatic edits undo one by one.
        let explicit = !undoManager.isUndoing && !undoManager.isRedoing
        if explicit { undoManager.beginUndoGrouping() }
        undoManager.registerUndo(withTarget: self) { document in
            let current = document.spec
            document.registerUndo(of: current, action: action)
            document.coalesceKey = nil
            document.apply(previous)
        }
        undoManager.setActionName(action)
        if explicit { undoManager.endUndoGrouping() }
    }

    private func apply(_ next: OptimizerSpec, force: Bool = false) {
        let previous = spec
        spec = next
        if force || previous != next { onChange?(previous) }
    }

    // MARK: Files

    func url(_ suffix: String) -> URL { directory.appendingPathComponent("\(spec.name)\(suffix)") }
    var problemURL: URL { url("_problem.py") }
    var runURL: URL { url("_run.py") }
    var validateURL: URL { url("_validate.py") }
    var dataURL: URL { url("_data.npz") }
    /// The session variable the run script assigns.
    var resultName: String { "\(spec.name)_result" }

    /// "decay_problem.py" → "decay".
    static func name(of path: URL) -> String {
        let stem = path.deletingPathExtension().lastPathComponent
        return stem.hasSuffix("_problem") ? String(stem.dropLast(8)) : stem
    }

    /// `base1`, `base2`, … : the first name without a definition script in `directory` and not in `taken`.
    static func uniqueName(base: String, directory: URL, taken: Set<String> = []) -> String {
        for index in 1...999 {
            let name = "\(base)\(index)"
            let file = directory.appendingPathComponent("\(name)_problem.py")
            if !taken.contains(name) && !FileManager.default.fileExists(atPath: file.path) { return name }
        }
        return base + String(Int(Date().timeIntervalSince1970) % 100_000)
    }
}

// MARK: - Worker results

/// One `optim_check` diagnostic.
struct OptimizerDiagnostic: Equatable {
    enum Severity { case error, warning }

    let path: String
    let message: String
    let severity: Severity

    init(_ entry: [String: Any]) {
        path = entry["path"] as? String ?? ""
        message = entry["message"] as? String ?? ""
        if let text = entry["severity"] as? String {
            severity = text == "warning" || text == "info" ? .warning : .error
        } else {
            severity = Self.looksLikeWarning(message) ? .warning : .error
        }
    }

    init(path: String, message: String, severity: Severity = .error) {
        self.path = path
        self.message = message
        self.severity = severity
    }

    /// Messages that describe a possible problem but do not stop a run (Problem.warnings and unused
    /// parameters in optim_studio.py).
    private static func looksLikeWarning(_ message: String) -> Bool {
        let patterns = ["row(s) with missing", "observations for", "does not appear in the", "NaN or inf at the initial",
                        "involves only fixed"]
        return patterns.contains { message.contains($0) }
    }

    /// The step the diagnostic belongs to: data, model, parameters or nil (general).
    func step(mode: String) -> String? {
        let head = path.split(whereSeparator: { $0 == "." || $0 == "[" }).first.map(String.init) ?? ""
        switch head {
        case "data": return "data"
        case "model", "objective": return "model"
        case "parameters", "constraints", "solver", "validation": return "parameters"
        default: return nil
        }
    }
}

/// Result of `optim_check`.
struct OptimizerCheck {
    let diagnostics: [OptimizerDiagnostic]
    let inputs: [String]
    let parameters: [String]
    let functions: [String]
    let unknown: [String]
    /// Variable name → shape.
    let shapes: [String: [Int]]
    let preview: [String: Any]
    /// The spec that was checked.
    let checked: OptimizerSpec

    init(_ result: [String: Any], checked: OptimizerSpec) {
        diagnostics = (result["diagnostics"] as? [[String: Any]] ?? []).map(OptimizerDiagnostic.init)
        let names = result["names"] as? [String: Any] ?? [:]
        inputs = names["inputs"] as? [String] ?? []
        parameters = names["parameters"] as? [String] ?? []
        functions = names["functions"] as? [String] ?? []
        unknown = names["unknown"] as? [String] ?? []
        var shapes: [String: [Int]] = [:]
        for (key, value) in result["data"] as? [String: Any] ?? [:] {
            shapes[key] = (value as? [Any] ?? []).compactMap { StudioFormatting.double($0).map { Int($0) } }
        }
        self.shapes = shapes
        preview = result["preview"] as? [String: Any] ?? [:]
        self.checked = checked
    }

    var errors: [OptimizerDiagnostic] { diagnostics.filter { $0.severity == .error } }
    var warnings: [OptimizerDiagnostic] { diagnostics.filter { $0.severity == .warning } }
    var hasErrors: Bool { !errors.isEmpty }

    func diagnostics(for step: String, mode: String) -> [OptimizerDiagnostic] {
        diagnostics.filter { $0.step(mode: mode) == step }
    }
}

/// One solver of `optim_library`.
struct OptimizerSolver {
    let id: String
    let label: String
    let family: String
    let supports: [String: Bool]
    let options: [[String: Any]]
    let help: String
    let maxFree: Int?

    init?(_ entry: [String: Any]) {
        guard let id = entry["id"] as? String else { return nil }
        self.id = id
        label = entry["label"] as? String ?? id
        family = entry["family"] as? String ?? "local"
        supports = (entry["supports"] as? [String: Any] ?? [:]).compactMapValues { $0 as? Bool }
        options = entry["options"] as? [[String: Any]] ?? []
        help = entry["help"] as? String ?? ""
        maxFree = (entry["max_free"] as? NSNumber)?.intValue
    }

    func supports(_ key: String) -> Bool { supports[key] ?? false }

    /// Why this solver cannot handle `spec`, or nil when it can.
    func incompatibility(with spec: OptimizerSpec) -> String? {
        if !supports(spec.mode) {
            return spec.isFit ? "Minimizes an objective only; it cannot fit a model to data"
                : "Fits a model to data only; it cannot minimize an objective"
        }
        if spec.hasBounds && !supports("bounds") { return "Does not support bounds" }
        if spec.hasLinear && !supports("linear") { return "Does not support linear constraints" }
        if spec.hasNonlinear && !supports("nonlinear") { return "Does not support nonlinear constraints" }
        if let maxFree, spec.freeCount > maxFree { return "Needs exactly \(maxFree) free parameter" }
        return nil
    }
}

/// Result of `optim_library`.
struct OptimizerLibrary {
    let solvers: [OptimizerSolver]
    let functions: [String]

    static let empty = OptimizerLibrary(solvers: [], functions: [])

    init(solvers: [OptimizerSolver], functions: [String]) {
        self.solvers = solvers
        self.functions = functions
    }

    init(_ result: [String: Any]) {
        solvers = (result["solvers"] as? [[String: Any]] ?? []).compactMap(OptimizerSolver.init)
        functions = result["functions"] as? [String] ?? []
    }

    func solver(_ id: String) -> OptimizerSolver? { solvers.first { $0.id == id } }

    static let families: [(id: String, title: String)] = [
        ("least_squares", "Least squares"), ("local", "Local"), ("global", "Global"),
    ]
}
