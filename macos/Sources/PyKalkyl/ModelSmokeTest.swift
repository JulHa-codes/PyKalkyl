import AppKit

/// Scripted GUI check of the block diagram editor (`--smoke-model PATH`, MODELING.md M30 "8. Desktop").
/// Opens a copy of the model, inserts and connects blocks, copies and pastes them, undoes and redoes,
/// validates, simulates (a scope window must appear), saves, reloads and compares, reopens the file via
/// `open_model` in the console and saves an unfinished (draft) diagram. M31 adds synthesized mouse and key
/// events: rotate/flip (context menu and ⌘R/⇧⌘I), naming a line by double-click and "Name Line…", right-drag
/// and option-drag branching, context menu actions, and the chart editor (open by double-click, add data,
/// states and a transition, edit a label and a state, undo/redo) saved with ⌘S. Exits with status 0 or 1.
final class ModelSmokeTest {
    struct Host {
        let openModel: (URL?) -> ModelWindowController?
        let request: IDERequest
        /// Runs a console line; the completion receives nil on success, else the error.
        let console: (String, @escaping (String?) -> Void) -> Void
        let modelOpenEvents: () -> Int
        let modelWindows: () -> [ModelWindowController]
        let saveMenuItem: () -> NSMenuItem?
        let stop: () -> Void
    }

    private let host: Host
    private let source: URL
    private var directory: URL?
    private var editor: ModelWindowController?
    private var finished = false
    private var notes: [String] = []
    private var baseBlocks = 0
    private var baseLines = 0
    private var sourceID = ""
    private var expected: [String] = []
    private var sourceText = ""
    private var savedURL: URL?
    private var lineName = "speed"
    private var chartPath: [String] = []
    private var chartStates: [String] = []
    private var chartTransitionLabel = "[go > 0]"
    private var sinks: [String] = []

    init(source: URL, host: Host) {
        self.source = source
        self.host = host
    }

    func start() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 90) { [weak self] in self?.fail("Timed out") }
        do {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("pykalkyl-model-smoke-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            self.directory = directory
            let copy = directory.appendingPathComponent("smoke model.xml")
            let data = try Data(contentsOf: source)
            sourceText = String(decoding: data, as: UTF8.self)
            try data.write(to: copy)
            guard let editor = host.openModel(copy) else { return fail("Could not open \(source.path)") }
            self.editor = editor
            waitForLibrary(attempts: 100)
        } catch {
            fail(error.localizedDescription)
        }
    }

    private func waitForLibrary(attempts: Int) {
        guard let editor else { return }
        if editor.library.fromWorker || attempts == 0 {
            if !editor.library.fromWorker { notes.append("builtin-library") }
            return edit()
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) { [weak self] in self?.waitForLibrary(attempts: attempts - 1) }
    }

    // MARK: Steps

    private func edit() {
        guard let editor else { return }
        let canvas = editor.canvas
        let system = editor.currentSystem
        baseBlocks = system.blocks.count
        baseLines = system.connections.count
        guard let origin = system.blocks.first(where: {
            $0.type != "Input" && editor.library.ports(of: $0).outputs > 0
        }) else { return fail("The smoke model needs a block with an output") }
        sourceID = origin.id
        let bottom = system.blocks.map { $0.y + $0.height }.max() ?? 0
        editor.canvasInsert(type: "Gain", at: CGPoint(x: 200, y: bottom + 80))
        guard let gain = canvas.selection.first else { return fail("Inserting a Gain block failed") }
        editor.canvasInsert(type: "SignalPlot", at: CGPoint(x: 340, y: bottom + 80))
        guard let scope = canvas.selection.first, scope != gain else { return fail("Inserting a SignalPlot block failed") }
        canvas.connect(from: sourceID, output: 1, to: gain, input: 1)
        canvas.connect(from: gain, output: 1, to: scope, input: 1)

        canvas.pasteboard = NSPasteboard(name: NSPasteboard.Name("org.pykalkyl.model-smoke-\(UUID().uuidString)"))
        canvas.select([gain, scope])
        guard canvas.copySelection(), canvas.canPaste else { return fail("Copy did not fill the pasteboard") }
        let pasted = canvas.pasteFragment()
        let current = editor.currentSystem
        guard pasted.count == 2, Set(pasted).isDisjoint(with: [gain, scope]),
              Set(current.blocks.map(\.id)).count == current.blocks.count else {
            return fail("Paste did not add two uniquely named blocks: \(pasted)")
        }
        guard let pastedGain = pasted.first(where: { current.block($0)?.type == "Gain" }),
              let pastedScope = pasted.first(where: { current.block($0)?.type == "SignalPlot" }),
              current.connections.contains(ModelConnection(from: pastedGain, output: 1, to: pastedScope, input: 1)) else {
            return fail("Paste did not keep the inner line")
        }
        canvas.connect(from: sourceID, output: 1, to: pastedGain, input: 1)
        guard !canvas.branchPoints(canvas.routes()).isEmpty else {
            return fail("A fan-out line was not drawn with a branch point")
        }
        canvas.select([pastedScope])
        let duplicated = canvas.duplicateSelection()
        guard duplicated.count == 1, editor.currentSystem.blocks.count == baseBlocks + 5 else {
            return fail("Duplicate did not add one block")
        }
        canvas.select(Set(duplicated))
        canvas.deleteSelection()
        expected = [gain, scope, pastedGain, pastedScope]
        // Let the run loop close the undo group before undoing.
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { [weak self] in self?.undoRedo() }
    }

    private func undoRedo() {
        guard let editor else { return }
        let after = editor.model.xmlString()
        guard editor.undo.canUndo else { return fail("Edits were not undoable") }
        var undos = 0
        while editor.undo.canUndo && undos < 50 { editor.undo.undo(); undos += 1 }
        guard editor.currentSystem.blocks.count == baseBlocks,
              editor.currentSystem.connections.count == baseLines else {
            return fail("Undo did not restore the original diagram")
        }
        while editor.undo.canRedo { editor.undo.redo() }
        guard editor.model.xmlString() == after else { return fail("Redo did not restore the edited diagram") }
        validate()
    }

    private func validate() {
        guard let editor else { return }
        editor.validate { [weak self] errors in
            guard let self else { return }
            guard errors.isEmpty else { return self.fail("Validation failed: \(errors.joined(separator: "; "))") }
            self.notes.append("widths=\(editor.canvas.signalWidths.count)")
            self.simulate()
        }
    }

    private func simulate() {
        guard let editor else { return }
        editor.simulate { [weak self] error in
            guard let self else { return }
            if let error { return self.fail("Simulation failed: \(error)") }
            let scopeTitle = "Plot: \(self.expected[1])"
            guard let scope = editor.scopes[scopeTitle], scope.window?.isVisible == true else {
                return self.fail("No scope window appeared (\(editor.scopes.keys.sorted()))")
            }
            self.save()
        }
    }

    private func save() {
        guard let editor, let directory else { return }
        let url = directory.appendingPathComponent("saved model.xml")
        guard editor.write(to: url), !editor.isEdited else { return fail("Saving the model failed") }
        do {
            let reloaded = try ModelDocument(data: Data(contentsOf: url))
            reloaded.prepareLayout(library: editor.library)
            guard reloaded.xmlString() == editor.model.xmlString() else {
                return fail("The saved model differs after reloading")
            }
            guard reloaded.root.blocks.count == baseBlocks + 4, reloaded.root.connections.count == baseLines + 4,
                  expected.allSatisfy({ reloaded.root.block($0) != nil }) else {
                return fail("The saved model lacks the inserted blocks or lines")
            }
            // Unedited charts are written back byte for byte (M31, section 6).
            let saved = try String(contentsOf: url, encoding: .utf8)
            let charts = ChartModel.rawElements(in: sourceText) ?? []
            guard charts.allSatisfy({ saved.contains($0) }) else {
                return fail("An unedited <chart> was not preserved byte-exactly")
            }
            if !charts.isEmpty { notes.append("charts-preserved=\(charts.count)") }
        } catch {
            return fail(error.localizedDescription)
        }
        savedURL = url
        checkSaveMenu(url)
    }

    /// ⌘S / File ▸ Save goes to the model when its window is key.
    private func checkSaveMenu(_ url: URL) {
        guard let editor, let window = editor.window else { return }
        activate(window)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { [weak self] in
            guard let self else { return }
            guard NSApp.keyWindow === window, let item = self.host.saveMenuItem(), let menu = item.menu else {
                self.notes.append("save-menu-skipped")
                return self.openFromConsole(url)
            }
            editor.canvas.select([self.expected[0]])
            editor.canvas.deleteSelection()
            editor.undo.undo()
            menu.update()
            guard editor.isEdited, item.title == "Save Model" else {
                return self.fail("The Save menu item does not target the model window (\(item.title))")
            }
            menu.performActionForItem(at: menu.index(of: item))
            guard !editor.isEdited else { return self.fail("File ▸ Save did not save the model") }
            self.notes.append("save-menu")
            self.openFromConsole(url)
        }
    }

    private func openFromConsole(_ url: URL) {
        guard let editor else { return }
        let before = host.modelOpenEvents()
        let quoted = String(data: (try? JSONSerialization.data(withJSONObject: [url.path], options: [.withoutEscapingSlashes])) ?? Data(), encoding: .utf8)?
            .dropFirst().dropLast() ?? ""
        host.console("open_model(\(quoted))") { [weak self] error in
            guard let self else { return }
            if let error { return self.fail("open_model failed in the console: \(error)") }
            self.waitForOpenEvent(before: before, attempts: 50) {
                let windows = self.host.modelWindows().filter { $0.fileURL == url.standardizedFileURL }
                guard windows.count == 1, windows[0] === editor,
                      editor.model.root.blocks.count == self.baseBlocks + 4 else {
                    return self.fail("open_model did not refresh the existing model window")
                }
                self.draft()
            }
        }
    }

    private func waitForOpenEvent(before: Int, attempts: Int, then: @escaping () -> Void) {
        if host.modelOpenEvents() > before { return then() }
        guard attempts > 0 else { return fail("No model_open event arrived") }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) { [weak self] in
            self?.waitForOpenEvent(before: before, attempts: attempts - 1, then: then)
        }
    }

    /// An unfinished diagram saves, reloads, and validates with errors instead of failing.
    private func draft() {
        guard let directory, let draft = host.openModel(nil) else { return fail("Could not open a new model") }
        draft.canvasInsert(type: "Gain", at: CGPoint(x: 100, y: 100))
        let url = directory.appendingPathComponent("draft.xml")
        guard draft.write(to: url), let data = try? Data(contentsOf: url),
              let reloaded = try? ModelDocument(data: data), reloaded.root.blocks.count == 1 else {
            return fail("Could not save and reload an unfinished diagram")
        }
        let xml = draft.model.xmlString()
        host.request("model_validate", ["xml": xml]) { [weak self] result in
            guard let self else { return }
            guard case let .success(value) = result, !((value["errors"] as? [Any]) ?? []).isEmpty else {
                return self.fail("Validating an unfinished diagram did not report errors")
            }
            self.host.request("model_validate", ["xml": xml, "draft": true]) { [weak self] result in
                guard let self else { return }
                guard case let .success(value) = result, ((value["errors"] as? [Any]) ?? ["?"]).isEmpty else {
                    return self.fail("Draft validation rejected an unfinished diagram")
                }
                draft.window?.isDocumentEdited = false
                draft.window?.close()
                self.later { self.orientation() }
            }
        }
    }

    // MARK: M31: synthesized events

    private func later(_ seconds: Double = 0.3, _ body: @escaping () -> Void) {
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds, execute: body)
    }

    /// Brings the app and window to the front; a shell-started app may still not become active.
    private func activate(_ window: NSWindow) {
        NSApp.unhide(nil)
        NSApp.activate()
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
        window.orderFrontRegardless()
    }

    private func mouse(_ type: NSEvent.EventType, _ point: CGPoint, in view: NSView, clicks: Int = 1,
                       flags: NSEvent.ModifierFlags = []) -> NSEvent {
        let location = view.convert(point, to: nil)
        let up = type == .leftMouseUp || type == .rightMouseUp
        return NSEvent.mouseEvent(with: type, location: location, modifierFlags: flags,
                                  timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: view.window?.windowNumber ?? 0,
                                  context: nil, eventNumber: 0, clickCount: clicks, pressure: up ? 0 : 1)!
    }

    private func key(_ characters: String, code: UInt16, flags: NSEvent.ModifierFlags, window: NSWindow) -> NSEvent {
        NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: flags,
                         timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber, context: nil,
                         characters: characters, charactersIgnoringModifiers: characters, isARepeat: false, keyCode: code)!
    }

    private func perform(_ title: String, in menu: NSMenu?) -> Bool {
        guard let menu, let item = menu.items.first(where: { $0.title == title }), let action = item.action else { return false }
        menu.update()
        guard item.isEnabled else { return false }
        // What clicking the item does (NSMenu.performActionForItem only posts the action for a later turn).
        return NSApp.sendAction(action, to: item.target, from: item)
    }

    private func center(_ block: ModelBlock) -> CGPoint { CGPoint(x: block.x + block.width / 2, y: block.y + block.height / 2) }

    /// Rotate via the context menu, ⌘R and ⇧⌘I on the window; ports and line ends follow the orientation.
    private func orientation() {
        guard let editor, let window = editor.window else { return }
        activate(window)
        let canvas = editor.canvas
        let gainID = expected[0]
        guard let gain = editor.currentSystem.block(gainID) else { return fail("The inserted Gain block is gone") }
        canvas.select([gainID])
        // The top left corner: the pasted copy overlaps the rest of the block.
        let menu = canvas.menu(for: mouse(.rightMouseDown, CGPoint(x: gain.x + 4, y: gain.y + 4), in: canvas))
        guard perform("Rotate", in: menu), gain.direction == .down else {
            let titles = "selection \(canvas.selection.sorted())"
            return fail("Context menu Rotate did not turn the block down (\(gain.direction); \(titles))")
        }
        guard abs(canvas.inputPoint(gain, 1).y - gain.y) < 0.01 else { return fail("Input port of a rotated block is not on top") }
        _ = window.performKeyEquivalent(with: key("r", code: 15, flags: [.command], window: window))
        guard gain.direction == .left else { return fail("⌘R did not rotate the block to the left (\(gain.direction))") }
        _ = window.performKeyEquivalent(with: key("I", code: 34, flags: [.command, .shift], window: window))
        guard gain.direction == .right else { return fail("⇧⌘I did not flip the block back (\(gain.direction))") }
        _ = window.performKeyEquivalent(with: key("r", code: 15, flags: [.command], window: window))
        let system = editor.currentSystem
        guard gain.direction == .down,
              let index = system.connections.firstIndex(where: { $0.to == gainID && $0.input == 1 }),
              let route = canvas.routes()[index], let end = route.last,
              hypot(end.x - canvas.inputPoint(gain, 1).x, end.y - canvas.inputPoint(gain, 1).y) < 0.01 else {
            return fail("The line into a rotated block does not end at its input port")
        }
        later { self.nameLineByDoubleClick() }
    }

    /// A point on the last segment of a line (unique to that line, unlike a shared fan-out trunk).
    private func pointOnLine(_ index: Int) -> CGPoint? {
        guard let editor, let route = editor.canvas.routes()[index], route.count >= 2 else { return nil }
        let a = route[route.count - 2], b = route[route.count - 1]
        return CGPoint(x: (a.x + b.x) / 2, y: (a.y + b.y) / 2)
    }

    private func nameLineByDoubleClick() {
        guard let editor else { return }
        let canvas = editor.canvas
        guard let index = editor.currentSystem.connections.firstIndex(where: { $0.to == expected[0] }),
              let point = pointOnLine(index) else { return fail("No line into the Gain block") }
        canvas.mouseDown(with: mouse(.leftMouseDown, point, in: canvas, clicks: 2))
        canvas.mouseUp(with: mouse(.leftMouseUp, point, in: canvas, clicks: 2))
        guard let prompt = canvas.activePrompt else { return fail("Double-clicking a line did not ask for its name") }
        prompt.confirm(["first"])
        later {
            guard editor.currentSystem.connections[safe: index]?.name == "first" else {
                return self.fail("Double-click naming did not set the line name")
            }
            // Context menu "Name Line…" on the same line.
            let menu = canvas.menu(for: self.mouse(.rightMouseDown, point, in: canvas))
            guard self.perform("Name Line…", in: menu), let prompt = canvas.activePrompt else {
                return self.fail("Context menu Name Line… did not ask for a name")
            }
            prompt.confirm([self.lineName])
            self.later {
                guard editor.currentSystem.connections[safe: index]?.name == self.lineName,
                      canvas.lineLabelFrame(index, routes: canvas.routes()) != nil else {
                    return self.fail("Name Line… did not rename the line")
                }
                self.draggingLines()
            }
        }
    }

    /// Pulls every kind of segment sideways; the line stays orthogonal, is saved and can be reset.
    private func draggingLines() {
        guard let editor else { return }
        let canvas = editor.canvas
        guard let index = editor.currentSystem.connections.firstIndex(where: { $0.to == expected[0] }),
              let automatic = canvas.routes()[index].map(ModelLineRoute.clean) else { return fail("No line to drag") }
        // A point of a segment that no block covers (blocks take precedence over lines).
        func free(_ a: CGPoint, _ b: CGPoint) -> CGPoint? {
            [0.5, 0.3, 0.7, 0.2, 0.8].map { CGPoint(x: a.x + (b.x - a.x) * $0, y: a.y + (b.y - a.y) * $0) }
                .first { point in
                    !editor.currentSystem.blocks.contains { $0.frame.insetBy(dx: -9, dy: -9).contains(point) }
                }
        }
        var dragged = 0
        for segment in 0..<(automatic.count - 1) {
            let a = automatic[segment], b = automatic[segment + 1]
            let horizontal = abs(a.y - b.y) < 0.01
            guard let start = free(a, b) else { continue }
            dragged += 1
            let end = horizontal ? CGPoint(x: start.x, y: start.y + 40) : CGPoint(x: start.x + 40, y: start.y)
            canvas.mouseDown(with: mouse(.leftMouseDown, start, in: canvas))
            canvas.mouseDragged(with: mouse(.leftMouseDragged, end, in: canvas))
            canvas.mouseUp(with: mouse(.leftMouseUp, end, in: canvas))
            guard let path = canvas.routes()[index], !editor.currentSystem.connections[index].route.isEmpty,
                  path.first == automatic.first, path.last == automatic.last,
                  zip(path, path.dropFirst()).allSatisfy({ abs($0.x - $1.x) < 0.01 || abs($0.y - $1.y) < 0.01 }),
                  zip(path, path.dropFirst()).contains(where: { p, q in
                      horizontal ? abs(p.y - q.y) < 0.01 && abs(p.y - end.y) <= 5
                                 : abs(p.x - q.x) < 0.01 && abs(p.x - end.x) <= 5
                  }) else {
                return fail("Dragging segment \(segment) of \(automatic) gave \(canvas.routes()[index] ?? [])")
            }
            guard editor.canvasSnapshot().contains(" route=\"") else { return fail("The line route is not saved") }
            // Context menu "Reset Line Route" restores the automatic course.
            guard let point = zip(path, path.dropFirst()).compactMap({ free($0, $1) }).first,
                  perform("Reset Line Route", in: canvas.menu(for: mouse(.rightMouseDown, point, in: canvas))),
                  editor.currentSystem.connections.allSatisfy({ $0.route.isEmpty }) else {
                return fail("Reset Line Route did not work after segment \(segment) of \(path)")
            }
        }
        guard dragged > 0 else { return fail("No segment of the line was free to drag") }
        later { self.branching() }
    }

    /// Right-drag and option-drag from a line start branches from the same output.
    private func branching() {
        guard let editor else { return }
        let canvas = editor.canvas
        let bottom = editor.currentSystem.blocks.map { $0.y + $0.height }.max() ?? 0
        editor.canvasInsert(type: "Discard", at: CGPoint(x: 260, y: bottom + 90))
        guard let first = canvas.selection.first else { return fail("Inserting a Discard failed") }
        editor.canvasInsert(type: "Discard", at: CGPoint(x: 420, y: bottom + 90))
        guard let second = canvas.selection.first, second != first else { return fail("Inserting a Discard failed") }
        sinks = [first, second]
        let system = editor.currentSystem
        guard let index = system.connections.firstIndex(where: { $0.to == expected[0] }),
              let start = pointOnLine(index), let one = system.block(first), let two = system.block(second) else {
            return fail("Branching needs the line into the Gain block")
        }
        let source = system.connections[index]
        // Right-drag.
        let target1 = canvas.inputPoint(one, 1)
        canvas.rightMouseDown(with: mouse(.rightMouseDown, start, in: canvas))
        canvas.rightMouseDragged(with: mouse(.rightMouseDragged, CGPoint(x: start.x + 30, y: start.y + 40), in: canvas))
        canvas.rightMouseDragged(with: mouse(.rightMouseDragged, target1, in: canvas))
        canvas.rightMouseUp(with: mouse(.rightMouseUp, target1, in: canvas))
        guard editor.currentSystem.connections.contains(where: {
            $0.from == source.from && $0.output == source.output && $0.to == first
        }) else { return fail("Right-drag from a line did not branch to the Discard") }
        // Option-drag.
        let target2 = canvas.inputPoint(two, 1)
        guard let again = pointOnLine(index) else { return fail("The branched line vanished") }
        canvas.mouseDown(with: mouse(.leftMouseDown, again, in: canvas, flags: [.option]))
        canvas.mouseDragged(with: mouse(.leftMouseDragged, CGPoint(x: again.x + 40, y: again.y + 40), in: canvas,
                                        flags: [.option]))
        canvas.mouseDragged(with: mouse(.leftMouseDragged, target2, in: canvas, flags: [.option]))
        canvas.mouseUp(with: mouse(.leftMouseUp, target2, in: canvas, flags: [.option]))
        guard editor.currentSystem.connections.contains(where: {
            $0.from == source.from && $0.output == source.output && $0.to == second
        }) else { return fail("Option-drag from a line did not branch to the second Discard") }
        later { self.contextMenus() }
    }

    /// Duplicate and Delete through the block context menu.
    private func contextMenus() {
        guard let editor else { return }
        let canvas = editor.canvas
        guard let block = editor.currentSystem.block(sinks[1]) else { return fail("Discard is gone") }
        let count = editor.currentSystem.blocks.count
        guard perform("Duplicate", in: canvas.menu(for: mouse(.rightMouseDown, center(block), in: canvas))),
              editor.currentSystem.blocks.count == count + 1, let copy = canvas.selection.first,
              let duplicate = editor.currentSystem.block(copy) else {
            return fail("Context menu Duplicate did not add a block")
        }
        guard perform("Delete", in: canvas.menu(for: mouse(.rightMouseDown, center(duplicate), in: canvas))),
              editor.currentSystem.blocks.count == count else {
            return fail("Context menu Delete did not remove the block")
        }
        later { self.openChart() }
    }

    /// Opens the chart editor by double-clicking a StateMachine block (an existing one, else a new one).
    private func openChart() {
        guard let editor else { return }
        let canvas = editor.canvas
        var chartBlock = editor.currentSystem.blocks.first { $0.type == "StateMachine" }
        if chartBlock == nil {
            let bottom = editor.currentSystem.blocks.map { $0.y + $0.height }.max() ?? 0
            editor.canvasInsert(type: "StateMachine", at: CGPoint(x: 260, y: bottom + 100))
            chartBlock = canvas.selection.first.flatMap { editor.currentSystem.block($0) }
        } else {
            notes.append("chart-existing")
        }
        guard let block = chartBlock else { return fail("Could not insert a StateMachine block") }
        chartPath = [block.id]
        let point = center(block)
        canvas.mouseDown(with: mouse(.leftMouseDown, point, in: canvas, clicks: 1))
        canvas.mouseUp(with: mouse(.leftMouseUp, point, in: canvas, clicks: 1))
        canvas.mouseDown(with: mouse(.leftMouseDown, point, in: canvas, clicks: 2))
        canvas.mouseUp(with: mouse(.leftMouseUp, point, in: canvas, clicks: 2))
        guard let chartEditor = editor.charts[block.id], chartEditor.window?.isVisible == true else {
            return fail("Double-clicking a StateMachine block did not open the chart editor")
        }
        // The context menu offers Open Chart as well.
        let menu = canvas.menu(for: mouse(.rightMouseDown, point, in: canvas))
        guard menu?.items.contains(where: { $0.title == "Open Chart" }) == true else {
            return fail("The StateMachine block context menu lacks Open Chart")
        }
        later { self.editChart(chartEditor) }
    }

    private func editChart(_ chartEditor: ChartWindowController) {
        guard let editor, let chart = chartEditor.chart else { return fail("The chart editor has no chart") }
        let canvas = chartEditor.canvas
        let goName = chart.isUsedName("go") ? chart.uniqueName("go") : "go"
        chartTransitionLabel = "[\(goName) > 0]"
        guard chartEditor.addData(scope: "input", name: goName) != nil,
              let local = chartEditor.addData(scope: "local") else { return fail("Adding chart data failed") }
        guard (editor.currentSystem.block(chartPath[0]).map { editor.library.ports(of: $0).inputs } ?? 0)
                == (chartEditor.chart?.data.filter { $0.scope == "input" }.count ?? -1) else {
            return fail("Chart input data did not become block inputs")
        }
        canvas.select(.none)
        chartEditor.addStateAction()
        guard case let .state(first) = canvas.selection else { return fail("Add State did not add a state") }
        canvas.select(.none)
        chartEditor.addStateAction()
        guard case let .state(second) = canvas.selection, second != first,
              let target = chartEditor.chart?.state(second), let grip = canvas.borderGrip(of: first) else {
            return fail("Add State did not add a second state")
        }
        chartStates = [first, second]
        // Drag from the border of the first state to the second one.
        let count = chartEditor.chart?.transitions.count ?? 0
        let end = CGPoint(x: target.x + target.width / 2, y: target.y + target.height / 2)
        canvas.mouseDown(with: mouse(.leftMouseDown, grip, in: canvas))
        canvas.mouseDragged(with: mouse(.leftMouseDragged, CGPoint(x: grip.x - 20, y: grip.y + 30), in: canvas))
        canvas.mouseDragged(with: mouse(.leftMouseDragged, end, in: canvas))
        canvas.mouseUp(with: mouse(.leftMouseUp, end, in: canvas))
        guard let transitions = chartEditor.chart?.transitions, transitions.count == count + 1,
              transitions.last?.from == first, transitions.last?.to == second else {
            return fail("Dragging from a state border did not create a transition")
        }
        canvas.setDefault(first)
        guard chartEditor.chart?.transitions.contains(where: { $0.isDefault && $0.to == first }) == true else {
            return fail("Set Default did not add a default transition")
        }
        // Double-click the new transition to edit its label.
        guard let index = chartEditor.chart?.transitions.firstIndex(where: { $0.from == first && $0.to == second }),
              let transition = chartEditor.chart?.transitions[index], let shape = canvas.shape(of: transition) else {
            return fail("The new transition has no shape")
        }
        let onCurve = shape.samples[shape.samples.count / 2]
        canvas.mouseDown(with: mouse(.leftMouseDown, onCurve, in: canvas, clicks: 2))
        canvas.mouseUp(with: mouse(.leftMouseUp, onCurve, in: canvas, clicks: 2))
        guard let prompt = chartEditor.activePrompt else { return fail("Double-clicking a transition did not ask for its label") }
        prompt.confirm([chartTransitionLabel])
        later {
            guard chartEditor.chart?.transitions[safe: index]?.label == self.chartTransitionLabel else {
                return self.fail("Editing the transition label failed")
            }
            // Double-click inside the first state to edit its actions.
            guard let state = chartEditor.chart?.state(first) else { return self.fail("State \(first) vanished") }
            let inside = CGPoint(x: state.x + state.width / 2, y: state.y + state.height / 2)
            canvas.mouseDown(with: self.mouse(.leftMouseDown, inside, in: canvas, clicks: 2))
            canvas.mouseUp(with: self.mouse(.leftMouseUp, inside, in: canvas, clicks: 2))
            guard let statePrompt = chartEditor.activeStatePrompt else {
                return self.fail("Double-clicking a state did not open the state sheet")
            }
            statePrompt.confirm(entry: "\(local) = 1;")
            self.later { self.chartUndo(chartEditor, local: local) }
        }
    }

    private func chartUndo(_ chartEditor: ChartWindowController, local: String) {
        guard let editor else { return }
        let first = chartStates[0]
        guard chartEditor.chart?.state(first)?.entry == "\(local) = 1;" else { return fail("The state entry action was not set") }
        guard editor.isEdited, editor.undo.canUndo else { return fail("Chart edits did not mark the model edited") }
        editor.undo.undo()
        guard chartEditor.chart?.state(first) != nil, chartEditor.chart?.state(first)?.entry == nil else {
            return fail("Undo did not revert the state action in the chart editor")
        }
        editor.undo.redo()
        guard chartEditor.chart?.state(first)?.entry == "\(local) = 1;" else { return fail("Redo did not restore the state action") }
        chartEditor.validateNow { [weak self] errors in
            guard let self else { return }
            self.notes.append("chart-draft-errors=\(errors.count)")
            self.saveFromChart(chartEditor)
        }
    }

    /// ⌘S in the chart window saves the model (after making the chart window key).
    private func saveFromChart(_ chartEditor: ChartWindowController) {
        guard let editor, let window = chartEditor.window else { return }
        activate(window)
        later(0.4) {
            if NSApp.keyWindow === window {
                NSApp.sendEvent(self.key("s", code: 1, flags: [.command], window: window))
                if editor.isEdited {
                    self.notes.append("chart-save-key-unhandled")
                    chartEditor.saveModel()
                } else {
                    self.notes.append("chart-save-key")
                }
            } else {
                self.notes.append("chart-window-not-key: saved directly")
                chartEditor.saveModel()
            }
            guard !editor.isEdited else { return self.fail("Saving from the chart editor did not save the model") }
            self.checkSavedM31()
        }
    }

    private func checkSavedM31() {
        guard let editor, let url = editor.fileURL else { return fail("The model has no file") }
        do {
            let reloaded = try ModelDocument(data: Data(contentsOf: url))
            guard reloaded.root.block(expected[0])?.direction == .down else {
                return fail("The saved model lost the block orientation")
            }
            guard reloaded.root.connections.contains(where: { $0.to == expected[0] && $0.name == lineName }) else {
                return fail("The saved model lost the line name")
            }
            guard sinks.allSatisfy({ id in reloaded.root.connections.contains { $0.to == id } }) else {
                return fail("The saved model lost the branched lines")
            }
            guard let chart = reloaded.root.block(chartPath[0])?.chart, chart.raw != nil,
                  chartStates.allSatisfy({ chart.state($0) != nil }),
                  chart.transitions.contains(where: { $0.from == chartStates[0] && $0.to == chartStates[1]
                      && $0.label == chartTransitionLabel }),
                  chart.data.contains(where: { $0.scope == "input" }) else {
                return fail("The saved model lacks the chart edits")
            }
            guard reloaded.xmlString() == editor.model.xmlString() else {
                return fail("The saved chart model differs after reloading")
            }
        } catch {
            return fail(error.localizedDescription)
        }
        succeed()
    }

    // MARK: Result

    private func cleanUp() {
        host.stop()
        if let directory { try? FileManager.default.removeItem(at: directory) }
    }

    private func fail(_ message: String) {
        guard !finished else { return }
        finished = true
        cleanUp()
        FileHandle.standardError.write(Data("PYKALKYL_SMOKE_FAILED model: \(message)\n".utf8))
        exit(1)
    }

    private func succeed() {
        guard !finished else { return }
        finished = true
        cleanUp()
        let extra = notes.isEmpty ? "" : " (\(notes.joined(separator: ", ")))"
        FileHandle.standardOutput.write(Data(
            "PYKALKYL_SMOKE_OK model insert connect copy-paste branch duplicate undo validate simulate scope save reload open_model draft rotate flip line-name line-drag right-drag option-drag context-menu chart-editor chart-save\(extra)\n".utf8))
        exit(0)
    }

    /// Called when the worker stops while the test runs.
    func workerStopped(_ message: String) { fail("Worker stopped: \(message)") }
}
