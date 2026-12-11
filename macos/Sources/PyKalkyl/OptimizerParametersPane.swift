import AppKit

/// Optimizer Studio "Parameters" step: parameter table, linear and nonlinear constraints, solver and options.
final class OptimizerParametersPane: OptimizerPane, NSTextFieldDelegate {
    let parameters = OptimizerGrid(columns: [
        .init(id: "name", title: "Name", width: 110, kind: .text, placeholder: "name"),
        .init(id: "initial", title: "Start", width: 90, kind: .number, placeholder: "1",
              tip: "Start value of the solver"),
        .init(id: "lower", title: "Lower", width: 90, kind: .number, placeholder: "−∞", tip: "Empty: unbounded"),
        .init(id: "upper", title: "Upper", width: 90, kind: .number, placeholder: "+∞", tip: "Empty: unbounded"),
        .init(id: "fixed", title: "Fixed", width: 48, kind: .check, tip: "Keeps the start value"),
        .init(id: "scale", title: "Scale", width: 80, kind: .number, placeholder: "1",
              tip: "Typical magnitude; the solver works with value / scale"),
    ], accessibilityName: "Parameters")
    let linear = OptimizerGrid(columns: [
        .init(id: "terms", title: "Linear combination", width: 260, kind: .text, placeholder: "a + 2*k",
              tip: "A sum of parameters with numeric factors, for example a + 2*k - 0.5*c"),
        .init(id: "sense", title: "Sense", width: 64, kind: .choice(OptimizerSpec.senses)),
        .init(id: "rhs", title: "Right side", width: 90, kind: .number, placeholder: "0"),
    ], accessibilityName: "Linear constraints")
    let nonlinear = OptimizerGrid(columns: [
        .init(id: "expression", title: "Expression", width: 260, kind: .text, placeholder: "a*k",
              tip: "Any expression of the parameters (and data constants)"),
        .init(id: "sense", title: "Sense", width: 64, kind: .choice(OptimizerSpec.senses)),
        .init(id: "rhs", title: "Right side", width: 90, kind: .number, placeholder: "0"),
    ], accessibilityName: "Nonlinear constraints")
    let solverPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    let options = PropertyForm()
    let loss = OptimizerUI.popup(["Linear (plain least squares)", "Soft L1", "Huber", "Cauchy", "Arctan"],
                                 target: nil, action: nil)
    let multistart = OptimizerUI.field("0", width: 70)
    let multistartSeed = OptimizerUI.field("0", width: 70)
    let confidence = OptimizerUI.field("0.95", width: 70)
    private let solverHelp = OptimizerUI.note("")
    private let solverWarning = OptimizerUI.note("")
    private let removeParameter = Theme.iconButton("minus", tip: "Remove the selected parameter", target: nil, action: nil)
    private let removeLinear = Theme.iconButton("minus", tip: "Remove the selected linear constraint", target: nil, action: nil)
    private let removeNonlinear = Theme.iconButton("minus", tip: "Remove the selected nonlinear constraint",
                                                   target: nil, action: nil)
    private var spec = OptimizerSpec()
    private var library = OptimizerLibrary.empty
    private var menuSignature = ""
    private var shownSolver: String?

    override init(frame: NSRect) {
        super.init(frame: frame)
        let addParameter = Theme.iconButton("plus", tip: "Add a parameter", target: self, action: #selector(addParameterClicked))
        removeParameter.target = self
        removeParameter.action = #selector(removeParameterClicked)
        let addLinear = Theme.iconButton("plus", tip: "Add a linear constraint", target: self, action: #selector(addLinearClicked))
        removeLinear.target = self
        removeLinear.action = #selector(removeLinearClicked)
        let addNonlinear = Theme.iconButton("plus", tip: "Add a nonlinear constraint", target: self,
                                            action: #selector(addNonlinearClicked))
        removeNonlinear.target = self
        removeNonlinear.action = #selector(removeNonlinearClicked)

        parameters.validate = { [weak self] row, column, text in self?.validateParameter(row, column, text) }
        parameters.onCommit = { [weak self] row, column, text in self?.commitParameter(row, column, text) }
        parameters.onSelectionChange = { [weak self] row in self?.removeParameter.isEnabled = row != nil }
        parameters.cellTint = { [weak self] row, _ in
            guard let self, self.spec.parameters.indices.contains(row) else { return nil }
            return self.spec.parameters[row].fixed ? Theme.muted : nil
        }
        linear.validate = { [weak self] row, column, text in self?.validateConstraint(row, column, text, linear: true) }
        linear.onCommit = { [weak self] row, column, text in self?.commitLinear(row, column, text) }
        linear.onSelectionChange = { [weak self] row in self?.removeLinear.isEnabled = row != nil }
        nonlinear.validate = { [weak self] row, column, text in self?.validateConstraint(row, column, text, linear: false) }
        nonlinear.onCommit = { [weak self] row, column, text in self?.commitNonlinear(row, column, text) }
        nonlinear.onSelectionChange = { [weak self] row in self?.removeNonlinear.isEnabled = row != nil }
        linear.minRows = 2
        nonlinear.minRows = 2
        [removeParameter, removeLinear, removeNonlinear].forEach { $0.isEnabled = false }

        let parameterNote = OptimizerUI.note("Empty bounds mean unbounded. Fixed parameters keep their start value. "
                                             + "Rename a parameter and the expressions follow.")
        let parameterBody = OptimizerUI.column([parameters, parameterNote], spacing: 6)
        parameterBody.arrangedSubviews.forEach { $0.widthAnchor.constraint(equalTo: parameterBody.widthAnchor).isActive = true }

        let linearTitle = OptimizerUI.row([OptimizerUI.label("Linear", size: 12, weight: .semibold),
                                           StudioToolbarRow.spacer(), addLinear, removeLinear], spacing: 2)
        let nonlinearTitle = OptimizerUI.row([OptimizerUI.label("Nonlinear", size: 12, weight: .semibold),
                                              StudioToolbarRow.spacer(), addNonlinear, removeNonlinear], spacing: 2)
        let constraintNote = OptimizerUI.note("Constraints need a solver that supports them (marked in the solver list).")
        let constraintBody = OptimizerUI.column([linearTitle, linear, nonlinearTitle, nonlinear, constraintNote], spacing: 6)
        constraintBody.arrangedSubviews.forEach { $0.widthAnchor.constraint(equalTo: constraintBody.widthAnchor).isActive = true }

        solverPopup.target = self
        solverPopup.action = #selector(solverChanged)
        solverPopup.autoenablesItems = false
        solverPopup.font = .systemFont(ofSize: 12)
        solverPopup.setAccessibilityLabel("Solver")
        solverPopup.widthAnchor.constraint(greaterThanOrEqualToConstant: 300).isActive = true
        solverWarning.textColor = Theme.amber
        options.labelWidth = 150
        options.onChange = { [weak self] name, value in
            self?.edit("Change \(name.replacingOccurrences(of: "_", with: " "))", coalescing: "option.\(name)") {
                $0.options[name] = JSONValue(value)
            }
        }
        loss.target = self
        loss.action = #selector(lossChanged)
        loss.toolTip = "Robust losses reduce the influence of outliers (least-squares solvers only)"
        [multistart, multistartSeed, confidence].forEach { $0.delegate = self }
        multistart.toolTip = "Number of starts (0 or 1: only the start values). Further starts are seeded "
            + "Latin-hypercube points inside the bounds (unbounded: start ± 10·scale)."
        confidence.toolTip = "Confidence level of the parameter intervals (for example 0.95)"
        let solverForm = OptimizerUI.form([
            ("Solver", solverPopup),
            ("", solverHelp),
            ("", solverWarning),
        ], labelWidth: 150)
        let startForm = OptimizerUI.form([
            ("Robust loss", loss),
            ("Multi-start", OptimizerUI.row([multistart,
                                             OptimizerUI.label("Seed", size: 11.5, color: .secondaryLabelColor),
                                             multistartSeed])),
            ("Confidence level", confidence),
        ], labelWidth: 150)
        solverHelp.preferredMaxLayoutWidth = 480
        solverWarning.preferredMaxLayoutWidth = 480
        let optionsTitle = OptimizerUI.label("Solver options", size: 12, weight: .semibold)
        let solverBody = OptimizerUI.column([solverForm, optionsTitle, options, startForm], spacing: 10)

        let (scroll, stack) = OptimizerUI.scrollingColumn()
        OptimizerUI.add(diagnosticsView, to: stack)
        OptimizerUI.add(OptimizerUI.section("Parameters", symbol: "slider.horizontal.3",
                                            accessories: [addParameter, removeParameter], content: parameterBody), to: stack)
        OptimizerUI.add(OptimizerUI.section("Constraints", symbol: "lessthan.circle", content: constraintBody), to: stack)
        OptimizerUI.add(OptimizerUI.section("Solver", symbol: "gearshape.2", content: solverBody), to: stack)
        pin(scroll, in: self)
        self.startForm = startForm
    }

    private var startForm: NSGridView?

    required init?(coder: NSCoder) { nil }

    override func update(_ state: OptimizerPaneState) {
        spec = state.spec
        library = state.library
        parameters.setRows(spec.parameters.map { parameter in
            [parameter.name, OptimizerUI.numberText(parameter.initial), OptimizerUI.numberText(parameter.lower),
             OptimizerUI.numberText(parameter.upper), parameter.fixed ? "1" : "0", OptimizerUI.numberText(parameter.scale)]
        })
        linear.setRows(spec.linear.map { [$0.text, $0.sense, OptimizerUI.numberText($0.rhs)] })
        nonlinear.setRows(spec.nonlinear.map { [$0.expression, $0.sense, OptimizerUI.numberText($0.rhs)] })
        updateSolver()
        diagnosticsView.show(state.check?.diagnostics(for: "parameters", mode: spec.mode) ?? [])
    }

    // MARK: Solver

    private func updateSolver() {
        let signature = "\(spec.mode)|\(spec.hasBounds)|\(spec.hasLinear)|\(spec.hasNonlinear)|\(spec.freeCount)|"
            + "\(library.solvers.count)|\(spec.solver)"
        if signature != menuSignature {
            menuSignature = signature
            rebuildSolverMenu()
        }
        let solver = library.solver(spec.solver)
        solverHelp.stringValue = solver?.help ?? (library.solvers.isEmpty ? "Loading the solver library…" : "")
        if let solver, let reason = solver.incompatibility(with: spec) {
            solverWarning.stringValue = "\(reason). Choose another solver."
            solverWarning.isHidden = false
        } else {
            solverWarning.isHidden = true
        }
        if shownSolver != spec.solver || options.schema.count != (solver?.options.count ?? 0) {
            shownSolver = spec.solver
            options.rebuild(schema: solver?.options ?? [], values: spec.options.mapValues(\.any))
        } else {
            let current = spec.options.mapValues(\.any)
            let changed = current.filter { key, value in JSONValue(options.values[key]) != JSONValue(value) }
            if !changed.isEmpty { options.setValues(changed) }
        }
        let leastSquares = solver?.family == "least_squares"
        startForm?.row(at: 0).isHidden = !(spec.isFit && leastSquares)
        loss.selectItem(at: OptimizerSpec.losses.firstIndex(of: spec.loss) ?? 0)
        if multistart.currentEditor() == nil { multistart.stringValue = String(spec.multistartCount) }
        if multistartSeed.currentEditor() == nil { multistartSeed.stringValue = String(spec.multistartSeed) }
        if confidence.currentEditor() == nil { confidence.stringValue = StudioFormatting.number(spec.confidence, digits: 6) }
    }

    private func rebuildSolverMenu() {
        let menu = NSMenu()
        menu.autoenablesItems = false
        for family in OptimizerLibrary.families {
            let solvers = library.solvers.filter { $0.family == family.id }
            guard !solvers.isEmpty else { continue }
            if !menu.items.isEmpty { menu.addItem(.separator()) }
            menu.addItem(NSMenuItem.sectionHeader(title: family.title))
            for solver in solvers {
                let reason = solver.incompatibility(with: spec)
                let item = NSMenuItem(title: solver.label, action: nil, keyEquivalent: "")
                item.representedObject = solver.id
                item.indentationLevel = 1
                item.isEnabled = reason == nil || solver.id == spec.solver
                item.toolTip = reason.map { "\($0)." } ?? solver.help
                if reason != nil {
                    item.attributedTitle = NSAttributedString(string: solver.label, attributes: [
                        .foregroundColor: NSColor.disabledControlTextColor, .font: NSFont.systemFont(ofSize: 12)])
                }
                menu.addItem(item)
            }
        }
        if library.solver(spec.solver) == nil {
            let item = NSMenuItem(title: spec.solver, action: nil, keyEquivalent: "")
            item.representedObject = spec.solver
            menu.addItem(item)
        }
        solverPopup.menu = menu
        if let item = menu.items.first(where: { $0.representedObject as? String == spec.solver }) {
            solverPopup.select(item)
        }
    }

    @objc private func solverChanged() {
        guard let id = solverPopup.selectedItem?.representedObject as? String, id != spec.solver else { return }
        edit("Change Solver") { spec in
            spec.solver = id
            spec.options = [:]
        }
    }

    @objc private func lossChanged() {
        let value = OptimizerSpec.losses[max(0, loss.indexOfSelectedItem)]
        edit("Change Robust Loss") { $0.loss = value }
    }

    func controlTextDidEndEditing(_ notification: Notification) {
        guard let field = notification.object as? NSTextField else { return }
        let text = field.stringValue.trimmingCharacters(in: .whitespaces)
        var valid = true
        if field === multistart || field === multistartSeed {
            if let value = Int(text), value >= 0 {
                if field === multistart {
                    edit("Change Multi-start") { $0.multistartCount = value }
                } else {
                    edit("Change Multi-start Seed") { $0.multistartSeed = value }
                }
            } else {
                valid = false
                field.toolTip = "Enter a whole number ≥ 0"
            }
        } else if field === confidence {
            if let value = OptimizerUI.parseNumber(text), value > 0, value < 1 {
                edit("Change Confidence Level") { $0.confidence = value }
            } else {
                valid = false
                field.toolTip = "Enter a level between 0 and 1, for example 0.95"
            }
        }
        field.textColor = valid ? .controlTextColor : Theme.danger
    }

    // MARK: Parameters

    private func validateParameter(_ row: Int, _ column: String, _ text: String) -> String? {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        switch column {
        case "name":
            guard isIdentifier(trimmed) else { return "Use letters, digits and _ (not starting with a digit)" }
            if spec.parameters.enumerated().contains(where: { $0.offset != row && $0.element.name == trimmed }) {
                return "\(trimmed) is already a parameter"
            }
            if spec.inputs.contains(trimmed) || spec.outputs.contains(trimmed) {
                return "\(trimmed) is a data variable"
            }
            return nil
        case "initial":
            guard let value = OptimizerUI.parseNumber(trimmed), value.isFinite else { return "Enter a finite start value" }
            return nil
        case "lower", "upper":
            if trimmed.isEmpty { return nil }
            guard OptimizerUI.parseNumber(trimmed) != nil else { return "Enter a number or leave empty (unbounded)" }
            return nil
        case "scale":
            if trimmed.isEmpty { return nil }
            guard let value = OptimizerUI.parseNumber(trimmed), value > 0, value.isFinite else {
                return "Enter a positive scale"
            }
            return nil
        default:
            return nil
        }
    }

    private func commitParameter(_ row: Int, _ column: String, _ text: String) {
        guard spec.parameters.indices.contains(row) else { return }
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        let bound: Double? = OptimizerUI.parseNumber(trimmed).flatMap { $0.isFinite ? $0 : nil }
        switch column {
        case "name":
            let old = spec.parameters[row].name
            guard old != trimmed else { return }
            edit("Rename Parameter") { spec in Self.rename(old, to: trimmed, in: &spec) }
        case "initial":
            guard let value = OptimizerUI.parseNumber(trimmed) else { return }
            edit("Change Start Value", coalescing: "parameter.\(row).initial") { $0.parameters[row].initial = value }
        case "lower":
            edit("Change Lower Bound") { $0.parameters[row].lower = bound }
        case "upper":
            edit("Change Upper Bound") { $0.parameters[row].upper = bound }
        case "fixed":
            edit(text == "1" ? "Fix Parameter" : "Free Parameter") { $0.parameters[row].fixed = text == "1" }
        case "scale":
            edit("Change Scale") { $0.parameters[row].scale = bound ?? 1.0 }
        default:
            break
        }
    }

    /// Renames a parameter in the table, the expressions and the constraints.
    static func rename(_ old: String, to new: String, in spec: inout OptimizerSpec) {
        guard let index = spec.parameters.firstIndex(where: { $0.name == old }) else { return }
        spec.parameters[index].name = new
        func replace(_ text: String) -> String {
            let pattern = "(?<![A-Za-z0-9_.])\(NSRegularExpression.escapedPattern(for: old))(?![A-Za-z0-9_])"
            guard let regex = try? NSRegularExpression(pattern: pattern) else { return text }
            return regex.stringByReplacingMatches(in: text, range: NSRange(text.startIndex..., in: text),
                                                  withTemplate: NSRegularExpression.escapedTemplate(for: new))
        }
        spec.model.expression = replace(spec.model.expression)
        spec.objective.expression = replace(spec.objective.expression)
        for item in spec.nonlinear.indices { spec.nonlinear[item].expression = replace(spec.nonlinear[item].expression) }
        for item in spec.linear.indices {
            for term in spec.linear[item].terms.indices where spec.linear[item].terms[term].name == old {
                spec.linear[item].terms[term].name = new
            }
        }
    }

    @objc private func addParameterClicked() {
        var index = spec.parameters.count + 1
        while spec.parameterNames.contains("p\(index)") { index += 1 }
        let name = "p\(index)"
        edit("Add Parameter") { $0.parameters.append(OptimizerParameter(name: name)) }
        let row = spec.parameters.count - 1
        DispatchQueue.main.async { [weak self] in self?.parameters.edit(row: row, column: "name") }
    }

    @objc private func removeParameterClicked() {
        guard let row = parameters.selectedRow, spec.parameters.indices.contains(row) else { return }
        edit("Remove Parameter") { spec in
            let name = spec.parameters[row].name
            spec.parameters.remove(at: row)
            for item in spec.linear.indices { spec.linear[item].terms.removeAll { $0.name == name } }
        }
    }

    // MARK: Constraints

    private func validateConstraint(_ row: Int, _ column: String, _ text: String, linear isLinear: Bool) -> String? {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        switch column {
        case "terms":
            switch OptimizerLinearConstraint.parse(trimmed) {
            case let .failure(error): return error.message
            case let .success(terms):
                if let unknown = terms.first(where: { !spec.parameterNames.contains($0.name) }) {
                    return "\(unknown.name) is not a parameter"
                }
                return nil
            }
        case "expression":
            return trimmed.isEmpty ? "Enter an expression of the parameters" : nil
        case "rhs":
            guard let value = OptimizerUI.parseNumber(trimmed), value.isFinite else { return "Enter a finite number" }
            return nil
        default:
            return nil
        }
    }

    private func commitLinear(_ row: Int, _ column: String, _ text: String) {
        guard spec.linear.indices.contains(row) else { return }
        switch column {
        case "terms":
            guard case let .success(terms) = OptimizerLinearConstraint.parse(text) else { return }
            edit("Change Linear Constraint") { $0.linear[row].terms = terms }
        case "sense":
            edit("Change Constraint Sense") { $0.linear[row].sense = text }
        case "rhs":
            guard let value = OptimizerUI.parseNumber(text) else { return }
            edit("Change Right Side") { $0.linear[row].rhs = value }
        default:
            break
        }
    }

    private func commitNonlinear(_ row: Int, _ column: String, _ text: String) {
        guard spec.nonlinear.indices.contains(row) else { return }
        switch column {
        case "expression":
            edit("Change Nonlinear Constraint") { $0.nonlinear[row].expression = text.trimmingCharacters(in: .whitespaces) }
        case "sense":
            edit("Change Constraint Sense") { $0.nonlinear[row].sense = text }
        case "rhs":
            guard let value = OptimizerUI.parseNumber(text) else { return }
            edit("Change Right Side") { $0.nonlinear[row].rhs = value }
        default:
            break
        }
    }

    @objc private func addLinearClicked() {
        let terms = spec.parameters.prefix(2).map { OptimizerLinearConstraint.Term(name: $0.name, value: 1) }
        edit("Add Linear Constraint") { $0.linear.append(OptimizerLinearConstraint(terms: terms, sense: "<=", rhs: 1)) }
        let row = spec.linear.count - 1
        DispatchQueue.main.async { [weak self] in self?.linear.edit(row: row, column: "terms") }
    }

    @objc private func removeLinearClicked() {
        guard let row = linear.selectedRow, spec.linear.indices.contains(row) else { return }
        edit("Remove Linear Constraint") { $0.linear.remove(at: row) }
    }

    @objc private func addNonlinearClicked() {
        let expression = spec.parameterNames.prefix(2).joined(separator: "*")
        edit("Add Nonlinear Constraint") {
            $0.nonlinear.append(OptimizerNonlinearConstraint(expression: expression.isEmpty ? "p1**2" : expression,
                                                             sense: "<=", rhs: 1))
        }
        let row = spec.nonlinear.count - 1
        DispatchQueue.main.async { [weak self] in self?.nonlinear.edit(row: row, column: "expression") }
    }

    @objc private func removeNonlinearClicked() {
        guard let row = nonlinear.selectedRow, spec.nonlinear.indices.contains(row) else { return }
        edit("Remove Nonlinear Constraint") { $0.nonlinear.remove(at: row) }
    }
}
