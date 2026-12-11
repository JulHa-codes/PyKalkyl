import AppKit

/// Scripted check of the GUI builder (`--smoke-gui`): creates a window class, inserts elements (one inside
/// a Tabs page), connects a callback by double-click, edits the user code in the editor, renames the button
/// (the user code and the callback follow), undoes and redoes, saves, runs the window in the session (the
/// console is used while it is open, the callback changes the workspace) and reopens the saved script in a
/// new builder. Prints PYKALKYL_SMOKE_OK gui … and exits with status 0, or 1 on failure.
final class GuiSmokeTest {
    struct Host {
        let newBuilder: (String) -> GuiBuilderWindowController
        let openBuilder: (EditorTab) -> GuiBuilderWindowController?
        let request: IDERequest
        let run: (EditorTab) -> Void
        let save: (EditorTab, URL) -> Void
        /// Sends a console line through the IDE's console path; the completion receives nil on success.
        let console: (String, @escaping (String?) -> Void) -> Void
        let appRunning: () -> Bool
        let busy: () -> Bool
    }

    private let host: Host
    private var builder: GuiBuilderWindowController?
    private var directory: URL?
    private var finished = false
    private var button = 0

    init(host: Host) {
        self.host = host
    }

    func start() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 90) { [weak self] in self?.fail("Timed out") }
        do {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("pykalkyl-gui-smoke-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            self.directory = directory
        } catch {
            return fail(error.localizedDescription)
        }
        builder = host.newBuilder("SmokeApp")
        wait("library and first script", until: { [weak self] in self?.builder?.editor != nil }) { [weak self] in
            self?.insert()
        }
    }

    private func wait(_ what: String, attempts: Int = 200, until condition: @escaping () -> Bool,
                      then next: @escaping () -> Void) {
        if condition() { return next() }
        guard attempts > 0 else { return fail("Waiting for \(what) timed out") }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { [weak self] in
            self?.wait(what, attempts: attempts - 1, until: condition, then: next)
        }
    }

    private func text() -> String { builder?.editor?.textView.string ?? "" }

    // MARK: Steps

    private func insert() {
        guard let builder else { return }
        let canvas = builder.canvas
        let origin = canvas.contentOrigin
        builder.canvasInsert(type: "Button", at: CGPoint(x: origin.x + 80, y: origin.y + 30))
        button = builder.form.widgets.last?.uid ?? 0
        builder.canvasInsert(type: "Entry", at: CGPoint(x: origin.x + 260, y: origin.y + 30))
        builder.canvasInsert(type: "Tabs", at: CGPoint(x: origin.x + 200, y: origin.y + 180))
        guard let tabs = builder.form.widgets.last, tabs.type == "Tabs" else { return fail("Tabs not inserted") }
        let inside = canvas.contentRect(of: tabs.uid)
        builder.canvasInsert(type: "Label", at: CGPoint(x: inside.midX, y: inside.midY))
        guard builder.form.widgets.count == 4, builder.form.widgets.last?.parent == tabs.uid else {
            return fail("Label was not placed inside the Tabs page: \(builder.form.layout)")
        }
        builder.canvasOpen(button)  // double-click: connect the click callback and show it
        builder.whenSynced { [weak self] in self?.editUserCode() }
    }

    private func editUserCode() {
        guard let builder, let editor = builder.editor else { return }
        var source = text()
        for expected in ["class SmokeApp(tk.Tk):", "self.btn1 = ttk.Button(", "def on_btn1_click(self):",
                         "self.lbl1 = ttk.Label(self.tabs1_page1", "# >>> pykalkyl-gui-layout"] {
            guard source.contains(expected) else { return fail("Script lacks \(expected)") }
        }
        let selected = (source as NSString).substring(with: editor.textView.selectedRange())
        guard selected.contains("btn1: clicked") || selected.contains("pass") else {
            return fail("The callback was not revealed (selection: \(selected))")
        }
        // The user writes the callbacks: click the button after start, count in the workspace, close later.
        source = source.replacingOccurrences(
            of: "    def setup(self):\n        \"\"\"Window: window built.\"\"\"\n        pass\n",
            with: "    def setup(self):\n        \"\"\"Window: window built.\"\"\"\n        self.after(300, self.btn1.invoke)\n")
        source = source.replacingOccurrences(
            of: "    def on_btn1_click(self):\n        \"\"\"btn1: clicked.\"\"\"\n        pass\n",
            with: "    def on_btn1_click(self):\n        \"\"\"btn1: clicked.\"\"\"\n        global smoke_clicks\n"
                + "        smoke_clicks = smoke_clicks + 1 if 'smoke_clicks' in globals() else 1\n"
                + "        print('smoke click', self.btn1['text'])\n        self.after(2500, self.destroy)\n")
        guard source.contains("self.after(300, self.btn1.invoke)"), source.contains("smoke_clicks = ") else {
            return fail("Could not edit the generated stubs")
        }
        editor.replaceText(with: source)
        rename()
    }

    private func rename() {
        guard let builder else { return }
        builder.renameWidget(button, to: "btn_go")
        builder.whenSynced { [weak self] in
            guard let self else { return }
            let source = self.text()
            for expected in ["def on_btn_go_click(self):", "self.after(300, self.btn_go.invoke)",
                             "print('smoke click', self.btn_go['text'])", "command=self.on_btn_go_click"] {
                guard source.contains(expected) else { return self.fail("After the rename the script lacks \(expected)") }
            }
            // Docstrings belong to the user and keep their text; code references must follow the rename.
            guard !source.contains("self.btn1"), !source.contains("on_btn1_click") else {
                return self.fail("A code reference to btn1 is still in the script")
            }
            self.undoRedo()
        }
    }

    private func undoRedo() {
        guard let builder else { return }
        builder.undo.undo()
        builder.whenSynced { [weak self] in
            guard let self, let builder = self.builder else { return }
            guard builder.form.widget(self.button)?.name == "btn1", self.text().contains("self.btn1.invoke"),
                  self.text().contains("def on_btn1_click(self):") else {
                let name = builder.form.widget(self.button)?.name ?? "-"
                return self.fail("Undo did not restore btn1 (name \(name), undo '\(builder.undo.redoActionName)'):\n\(self.text())")
            }
            builder.undo.redo()
            builder.whenSynced { [weak self] in
                guard let self else { return }
                guard self.text().contains("self.btn_go.invoke") else { return self.fail("Redo did not rename again") }
                self.saveAndRun()
            }
        }
    }

    private func saveAndRun() {
        guard let builder, let editor = builder.editor, let directory else { return }
        let url = directory.appendingPathComponent("smoke_app.py")
        host.save(editor, url)
        guard editor.url == url, (try? String(contentsOf: url, encoding: .utf8)) == text() else {
            return fail("The script was not saved")
        }
        host.run(editor)
        wait("the app window", until: { [weak self] in self?.host.appRunning() == true }) { [weak self] in
            guard let self else { return }
            self.host.console("smoke_during = 7") { [weak self] error in
                guard let self else { return }
                if let error { return self.fail("Console while the app runs: \(error)") }
                self.wait("the app to close", attempts: 300,
                          until: { [weak self] in self?.host.appRunning() == false && self?.host.busy() == false }) {
                    [weak self] in self?.checkWorkspace()
                }
            }
        }
    }

    private func checkWorkspace() {
        host.request("console", ["source": "assert smoke_clicks == 1 and smoke_during == 7, (smoke_clicks, smoke_during)"]) {
            [weak self] result in
            guard let self else { return }
            if case let .failure(error) = result { return self.fail("Workspace after the run: \(error.localizedDescription)") }
            self.reopen()
        }
    }

    private func reopen() {
        guard let old = builder, let editor = old.editor else { return }
        old.close()
        guard let reopened = host.openBuilder(editor), reopened !== old else { return fail("Could not reopen the builder") }
        builder = reopened
        wait("the parsed layout", until: { reopened.form.widgets.count == 4 }) { [weak self] in
            guard let self else { return }
            let names = Set(reopened.form.widgets.map(\.name))
            guard names == ["btn_go", "txt1", "tabs1", "lbl1"], reopened.form.className == "SmokeApp" else {
                return self.fail("Reopened layout differs: \(names)")
            }
            self.succeed()
        }
    }

    // MARK: Result

    private func cleanUp() {
        if let directory { try? FileManager.default.removeItem(at: directory) }
    }

    private func fail(_ message: String) {
        guard !finished else { return }
        finished = true
        cleanUp()
        FileHandle.standardError.write(Data("PYKALKYL_SMOKE_FAILED gui: \(message)\n".utf8))
        exit(1)
    }

    private func succeed() {
        guard !finished else { return }
        finished = true
        cleanUp()
        FileHandle.standardOutput.write(Data(
            "PYKALKYL_SMOKE_OK gui insert tabs-page callback user-code rename undo redo save run console workspace reopen\n".utf8))
        exit(0)
    }
}
