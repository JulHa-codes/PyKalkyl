import AppKit

/// Scripted checks of Optimizer Studio (`--smoke-optim`) and Network Lab (`--smoke-nn`).
///
/// They start once Python is ready, print `PYKALKYL_SMOKE_OK optim …` / `PYKALKYL_SMOKE_OK nn …` and exit
/// with status 0, or print `PYKALKYL_SMOKE_FAILED …` to stderr and exit with status 1.
///
/// SKELETON (WP6): both checks open the tool window, verify it appears and run `foundation`, which checks
/// the shared StudioHost path (script tab, Run of a saved file, job events, busy state, Stop). WP7 (optimizer)
/// and WP8 (network) add their real steps to `runOptimizer` / `runNetwork` (data in the console, edit, save,
/// run with job events, report) using `Host`, `wait(_:until:then:)`, `pass(_:)` and `fail(_:)`.
enum StudioSmokeTest {
    enum Tool: String {
        case optimizer = "optim"
        case network = "nn"
    }

    struct Host {
        let studio: StudioHost
        /// Opens (or shows) a tool window like File ▸ New Optimization… / studio_open does.
        let openOptimizer: (URL?, [String: Any]?) -> OptimizerWindowController
        let openNetwork: (URL?, [String: Any]?) -> NetworkDesignerWindowController
        /// Sends a console line through the IDE's console path; the completion receives nil on success.
        let console: (String, @escaping (String?) -> Void) -> Void
        let busy: () -> Bool
        /// Shuts the worker down before exiting.
        let stop: () -> Void
    }

    /// The tool requested on the command line (set by main.swift).
    static var requested: Tool?
    private static var host: Host?
    private static var tool = Tool.optimizer
    private static var finished = false
    /// A fresh temporary directory for files written by the check.
    private(set) static var directory: URL?

    static func tool(from arguments: [String]) -> Tool? {
        if arguments.contains("--smoke-optim") { return .optimizer }
        if arguments.contains("--smoke-nn") { return .network }
        return nil
    }

    static func start(_ tool: Tool, host: Host) {
        self.tool = tool
        self.host = host
        DispatchQueue.main.asyncAfter(deadline: .now() + 180) { fail("Timed out") }
        do {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("pykalkyl-\(tool.rawValue)-smoke-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            self.directory = directory
        } catch {
            return fail(error.localizedDescription)
        }
        switch tool {
        case .optimizer: runOptimizer(host: host)
        case .network: runNetwork(host: host)
        }
    }

    // MARK: Checks

    static func runOptimizer(host: Host) {
        let controller = host.openOptimizer(nil, nil)
        wait("optimizer window", until: { controller.window?.isVisible == true }) {
            guard let title = controller.window?.title, title.hasPrefix("Optimizer Studio — ") else {
                return fail("Unexpected window title: \(controller.window?.title ?? "none")")
            }
            foundation(host: host, tag: controller.studioTag) { steps in
                optimizerFit(host: host, controller: controller, steps: ["window"] + steps)
            }
        }
    }

    /// Data in the console, model with "Add as Parameters", undo/redo, Save, Run with validation, profile and
    /// figures (STUDIO.md, Optimizer Studio).
    private static func optimizerFit(host: Host, controller: OptimizerWindowController, steps: [String]) {
        guard let directory else { return fail("No temporary directory") }
        var steps = steps
        controller.testUse(directory: directory)
        let data = "import numpy as np; t = np.linspace(0, 4, 60); "
            + "y = 2.0*np.exp(-1.3*t) + 0.5 + 0.01*np.random.default_rng(3).standard_normal(60)"
        host.console(data) { error in
            if let error { return fail("Console: \(error)") }
            wait("workspace data", until: {
                let names = Set(host.studio.studioVariables.map(\.name))
                return names.contains("t") && names.contains("y") && !host.busy()
            }) {
                steps.append("data")
                controller.testEdit("Smoke Data") { spec in
                    spec.inputs = ["t"]
                    spec.outputs = ["y"]
                    spec.model.expression = "a*exp(-k*t) + c"
                    spec.parameters = []
                }
                controller.checkNow()
                wait("check of the model", attempts: 300, until: { controller.checkIsCurrent }) {
                    guard let check = controller.check, Set(check.unknown) == ["a", "k", "c"], check.inputs == ["t"] else {
                        return fail("Unexpected check names: \(String(describing: controller.check?.unknown)) "
                                    + "\(String(describing: controller.check?.diagnostics.map(\.message)))")
                    }
                    steps.append("check")
                    let added = controller.testAddUnknownParameters()
                    guard added == ["a", "k", "c"], controller.problem.spec.parameterNames == ["a", "k", "c"] else {
                        return fail("Add as Parameters gave \(added) / \(controller.problem.spec.parameterNames)")
                    }
                    steps.append("add-parameters")
                    let undo = controller.problem.undoManager
                    controller.testEdit("Smoke Start") { $0.parameters[0].initial = 1.5 }
                    undo.undo()
                    let undone = controller.problem.spec.parameters[0].initial
                    undo.redo()
                    guard undone == 1.0, controller.problem.spec.parameters[0].initial == 1.5 else {
                        return fail("Undo/redo of a start value: \(undone) / \(controller.problem.spec.parameters[0].initial)")
                    }
                    steps.append("undo")
                    controller.checkNow()
                    wait("check without errors", attempts: 300, until: { controller.checkIsCurrent }) {
                        if let errors = controller.check?.errors, !errors.isEmpty {
                            return fail("Check errors: \(errors.map(\.message))")
                        }
                        optimizerSave(host: host, controller: controller, steps: steps)
                    }
                }
            }
        }
    }

    private static func optimizerSave(host: Host, controller: OptimizerWindowController, steps: [String]) {
        var steps = steps
        controller.testSave { saved in
            let problem = controller.problem
            let files = [problem.problemURL, problem.runURL, problem.validateURL, problem.dataURL]
            let missing = files.filter { !FileManager.default.fileExists(atPath: $0.path) }
            guard saved, missing.isEmpty, !problem.isDirty, controller.path == problem.problemURL else {
                return fail("Save: saved=\(saved) missing=\(missing.map(\.lastPathComponent)) dirty=\(problem.isDirty)")
            }
            steps.append("save")
            shoot(controller, "data")
            shoot(controller, "model")
            shoot(controller, "parameters")
            controller.run()
            wait("fit run and report", attempts: 1200, until: {
                controller.isIdle && controller.lastJobStatus != nil && controller.report != nil && !host.busy()
            }) {
                guard let report = controller.report, let job = controller.lastJobStatus,
                      ["finished", "converged"].contains(job), report["status"] as? String == "converged" else {
                    return fail("Run ended with job \(controller.lastJobStatus ?? "none"), report "
                                + "\(controller.report?["status"] ?? "none"): \(controller.report?["message"] ?? "")")
                }
                steps.append("run-fit")
                let train = (report["metrics"] as? [String: Any])?["train"] as? [String: Any]
                let r2 = StudioFormatting.double(train?["r2"]) ?? 0
                var estimates: [String: Double] = [:]
                for row in report["params"] as? [[String: Any]] ?? [] {
                    if let name = row["name"] as? String { estimates[name] = StudioFormatting.double(row["estimate"]) }
                }
                let truth = ["a": 2.0, "k": 1.3, "c": 0.5]
                let close = truth.allSatisfy { name, value in abs((estimates[name] ?? .nan) - value) < 0.05 }
                guard r2 > 0.99, close, controller.validationPane.parameters.rows.count == 3,
                      controller.selectedStep == "validation", controller.validationPane.parity.xs.count == 60 else {
                    return fail("Validation: R²=\(r2) estimates=\(estimates) rows="
                                + "\(controller.validationPane.parameters.rows.count) step=\(controller.selectedStep ?? "")")
                }
                steps.append("validation")
                shoot(controller, "run")
                shoot(controller, "validation")
                optimizerProfile(host: host, controller: controller, steps: steps)
            }
        }
    }

    private static func optimizerProfile(host: Host, controller: OptimizerWindowController, steps: [String]) {
        var steps = steps
        controller.profile("k")
        wait("profile of k", attempts: 1200, until: { controller.isIdle && controller.lastProfile != nil && !host.busy() }) {
            let values = controller.lastProfile?["values"] as? [Any] ?? []
            guard values.count >= 5, controller.lastProfile?["threshold"] != nil,
                  controller.validationPane.profileResult != nil else {
                return fail("Profile: \(String(describing: controller.lastProfile))")
            }
            steps.append("profile")
            controller.openFigures(["parity"])
            wait("figures", attempts: 400, until: { controller.isIdle && !controller.lastFigures.isEmpty && !host.busy() }) {
                steps.append("figures")
                optimizerStop(host: host, controller: controller, steps: steps)
            }
        }
    }

    private static func optimizerStop(host: Host, controller: OptimizerWindowController, steps: [String]) {
        var steps = steps
        controller.testEdit("Smoke Long Run") { spec in
            spec.solver = "ga"
            spec.options = ["population": .int(400), "generations": .int(100_000), "seed": .int(0)]
        }
        controller.checkNow()
        wait("check of the long run", attempts: 300, until: { controller.checkIsCurrent }) {
            if let errors = controller.check?.errors, !errors.isEmpty { return fail("Check errors: \(errors.map(\.message))") }
            controller.run()
            wait("long run progress", attempts: 600, until: { controller.runProgress.step > 0 && controller.lastJobStatus == nil }) {
                controller.stop()
                wait("stopped run", attempts: 1200, until: {
                    controller.isIdle && controller.lastJobStatus != nil && !host.busy()
                        && controller.report?["solver"] as? String == "ga"
                }) {
                    guard controller.lastJobStatus == "stopped", controller.report?["status"] as? String == "stopped" else {
                        return fail("Long run ended with job \(controller.lastJobStatus ?? "none"), "
                                    + "report \(controller.report?["status"] ?? "none")")
                    }
                    steps.append("stop-run")
                    optimizerParse(host: host, controller: controller, steps: steps)
                }
            }
        }
    }

    /// Closes the window and opens the saved definition script like Open in Studio (optim_parse).
    private static func optimizerParse(host: Host, controller: OptimizerWindowController, steps: [String]) {
        guard let url = controller.path, !controller.problem.isDirty else { return fail("The problem is not saved") }
        let expected = controller.problem.spec
        controller.close()
        let reopened = host.openOptimizer(url, nil)
        guard reopened !== controller else { return fail("Open in Studio reused the closed window") }
        reopened.testing = true
        wait("parsed definition script", attempts: 300, until: { reopened.isLoaded && reopened.isIdle }) {
            let spec = reopened.problem.spec
            guard spec.name == expected.name, spec.model.expression == expected.model.expression,
                  spec.parameterNames == expected.parameterNames, spec.solver == "ga", spec.inputs == ["t"],
                  !reopened.problem.isDirty, reopened.edits(url) else {
                return fail("Parsed spec differs: \(spec.dictionary)")
            }
            reopened.close()
            pass(steps + ["parse"])
        }
    }

    /// Renders a pane in light and dark to PYKALKYL_SMOKE_SHOTS (when set).
    private static func shoot(_ controller: OptimizerWindowController, _ step: String) {
        guard let folder = ProcessInfo.processInfo.environment["PYKALKYL_SMOKE_SHOTS"], !folder.isEmpty else { return }
        let directory = URL(fileURLWithPath: folder, isDirectory: true)
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let previous = controller.selectedStep ?? "data"
        controller.testRender(step: step, dark: false, to: directory.appendingPathComponent("optim-\(step)-light.png"))
        controller.testRender(step: step, dark: true, to: directory.appendingPathComponent("optim-\(step)-dark.png"))
        controller.showPane(previous)
    }

    static func runNetwork(host: Host) {
        runNetworkLab(host: host)  // StudioSmokeTest+Network.swift
    }

    /// Shows a job script in an editor tab, runs it through `studioRunScript`, follows the job in the session
    /// state, stops it with `studioStop` and checks the workspace afterwards. Calls `next` with the step names.
    static func foundation(host: Host, tag: String, then next: @escaping ([String]) -> Void) {
        guard let directory else { return fail("No temporary directory") }
        let url = directory.appendingPathComponent("smoke_job.py")
        let script = """
            import time
            from pykalkyl import jobs
            smoke_job_status = "running"
            try:
                with jobs.begin("optimizer", "Smoke job", total=2000, tag=\(String(reflecting: tag))) as job:
                    for step in range(1, 2001):
                        time.sleep(0.005)
                        job.report(step, fun=1.0 / step, best=1.0 / step, violation=0.0, params={}, start=0)
                smoke_job_status = "finished"
            except jobs.JobStopped:
                smoke_job_status = "stopped"

            """
        guard let editor = host.studio.studioShowScript(url, text: script, reveal: false),
              editor.textView.string == script, !editor.isDirty, editor.url != nil else {
            return fail("The job script did not open as a saved editor tab")
        }
        // A second show with new text replaces the open tab's text and keeps it saved.
        let updated = script + "smoke_job_marker = 1\n"
        guard host.studio.studioShowScript(url, text: updated, reveal: false) === editor,
              editor.textView.string == updated, !editor.isDirty else {
            return fail("Showing new text did not refresh the open tab")
        }
        var sawJob = false
        var sawProgress = false
        let observation = host.studio.studioObserve { change in
            if case let .session(state) = change, state.jobRunning, state.jobTag == tag { sawJob = true }
        }
        var outcome: Result<[String: Any], Error>?
        guard host.studio.studioRunScript(url, completion: { outcome = $0 }) else {
            return fail("studioRunScript refused to run")
        }
        wait("job progress", until: { (host.studio.studioJob?.step ?? 0) > 0 }) {
            sawProgress = true
            guard host.busy(), !host.studio.studioSession.canRun else { return fail("The IDE is not busy during the job") }
            host.studio.studioStop(completion: nil)
            wait("run to return", attempts: 400, until: { outcome != nil }) {
                observation.invalidate()
                if case let .failure(error)? = outcome { return fail("Run failed: \(error.localizedDescription)") }
                let names = Set(host.studio.studioVariables.map(\.name))
                guard sawJob, sawProgress, host.studio.studioJob == nil, !host.busy(),
                      names.contains("smoke_job_status"), names.contains("smoke_job_marker") else {
                    return fail("Job state after the run: job=\(sawJob) progress=\(sawProgress) "
                                + "variables=\(names.sorted())")
                }
                host.studio.studioRequest("job_status", [:]) { result in
                    guard case let .success(status) = result, status["status"] as? String == "stopped",
                          status["tag"] as? String == tag else { return fail("job_status after Stop: \(result)") }
                    next(["script-tab", "run", "job-events", "busy", "stop", "job-status"])
                }
            }
        }
    }

    // MARK: Helpers

    /// Polls `condition` every 50 ms (default up to 10 s) and then runs `next`, or fails.
    static func wait(_ what: String, attempts: Int = 200, until condition: @escaping () -> Bool,
                     then next: @escaping () -> Void) {
        guard !finished else { return }
        if condition() { return next() }
        guard attempts > 0 else { return fail("Waiting for \(what) timed out") }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) {
            wait(what, attempts: attempts - 1, until: condition, then: next)
        }
    }

    static func fail(_ message: String) {
        guard !finished else { return }
        finished = true
        FileHandle.standardError.write(Data("PYKALKYL_SMOKE_FAILED \(tool.rawValue): \(message)\n".utf8))
        host?.stop()
        exit(1)
    }

    /// Prints the success line with the names of the passed steps and exits with status 0.
    static func pass(_ steps: [String]) {
        guard !finished else { return }
        finished = true
        if let directory { try? FileManager.default.removeItem(at: directory) }
        FileHandle.standardOutput.write(Data("PYKALKYL_SMOKE_OK \(tool.rawValue) \(steps.joined(separator: " "))\n".utf8))
        host?.stop()
        exit(0)
    }
}
