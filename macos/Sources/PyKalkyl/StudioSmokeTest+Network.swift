import AppKit

/// Network Lab part of `--smoke-nn`: data from the console, a graph built through the drag and drop path,
/// live shapes from `nn_check`, Save, a short training with job events and validation, a long training stopped
/// by the user. With `PYKALKYL_NN_SNAPSHOTS=<folder>` it also renders every step to PNG (light and dark).
extension StudioSmokeTest {
    static func runNetworkLab(host: Host) {
        let controller = host.openNetwork(nil, nil)
        wait("network window", until: { controller.window?.isVisible == true }) {
            guard let title = controller.window?.title, title.hasPrefix("Network Lab — ") else {
                return fail("Unexpected window title: \(controller.window?.title ?? "none")")
            }
            controller.directoryOverride = directory
            foundation(host: host, tag: controller.studioTag) { names in
                networkData(host: host, controller: controller, steps: ["window"] + names)
            }
        }
    }

    private static func networkData(host: Host, controller: NetworkDesignerWindowController, steps: [String]) {
        let source = "import numpy as np; _g = np.random.default_rng(0); _t = _g.uniform(0, np.pi, 300); "
            + "nn_X = np.vstack([np.c_[np.cos(_t), np.sin(_t)], np.c_[1 - np.cos(_t), 0.5 - np.sin(_t)]]) "
            + "+ _g.normal(0, 0.1, (600, 2)); nn_labels = np.array(['upper'] * 300 + ['lower'] * 300)"
        host.console(source) { error in
            if let error { return fail("Console: \(error)") }
            let names = { Set(host.studio.studioVariables.map(\.name)) }
            wait("workspace data", until: { names().isSuperset(of: ["nn_X", "nn_labels"]) && !host.busy() }) {
                networkGraph(host: host, controller: controller, steps: steps + ["data"])
            }
        }
    }

    private static func networkGraph(host: Host, controller: NetworkDesignerWindowController, steps: [String]) {
        let network = controller.network
        controller.testSetData(inputs: ["nn_X"], targets: ["nn_labels"], task: "classification")
        guard network.task == "classification", network.nodes.contains(where: { $0.type == "ClassificationHead" }),
              !network.nodes.contains(where: { $0.type == "RegressionHead" }) else {
            return fail("The task change did not install a classification network: \(network.nodes.map(\.type))")
        }
        controller.testShowStep("architecture")
        controller.testClearGraph()
        guard network.nodes.isEmpty, network.edges.isEmpty else { return fail("Clearing the graph left \(network.nodes.count) layers") }
        let types = ["FeatureInput", "Dense", "Dense", "ClassificationHead"]
        var ids: [String] = []
        for (index, type) in types.enumerated() {
            guard let id = controller.testDropLayer(type, at: CGPoint(x: 340, y: 72 + CGFloat(index) * 120)) else {
                return fail("Dropping \(type) inserted nothing")
            }
            ids.append(id)
        }
        guard network.nodes.map(\.type) == types,
              network.nodes.map(\.name) == ["input", "dense_1", "dense_2", "output"] else {
            return fail("Dropped layers: \(network.nodes.map { "\($0.type):\($0.name)" })")
        }
        controller.testSetProp(ids[1], "units", 32)
        controller.testSetProp(ids[2], "units", 16)
        let canvas = controller.architecture.canvas
        for (from, to) in zip(ids, ids.dropFirst()) where !canvas.connect(from: from, to: to) {
            return fail("Could not connect \(from) to \(to)")
        }
        // Invalid edges are refused: into an input layer, out of a head, a cycle, a duplicate.
        if canvas.connect(from: ids[1], to: ids[0]) || canvas.connect(from: ids[3], to: ids[1])
            || canvas.connect(from: ids[2], to: ids[1]) || canvas.connect(from: ids[0], to: ids[1]) {
            return fail("An invalid connection was accepted")
        }
        guard network.edges.count == 3 else { return fail("Expected 3 connections, found \(network.edges.count)") }
        controller.undo.undo()
        guard network.edges.count == 2 else { return fail("Undo left \(network.edges.count) connections") }
        controller.undo.redo()
        guard network.edges.count == 3, network.node(ids[1])?.props["units"] as? Int == 32 else {
            return fail("Redo did not restore the network")
        }
        // Copy and paste through a private pasteboard, then undo it.
        let pasteboard = NSPasteboard(name: NSPasteboard.Name("com.pykalkyl.nn-smoke-copy"))
        canvas.pasteboard = pasteboard
        canvas.select([ids[1], ids[2]])
        guard canvas.copySelection(), canvas.pasteFragment().count == 2, network.nodes.count == 6,
              network.edges.count == 4 else {
            return fail("Copy and paste: \(network.nodes.count) layers, \(network.edges.count) connections")
        }
        controller.undo.undo()
        pasteboard.releaseGlobally()
        canvas.pasteboard = .general
        guard network.nodes.count == 4 else { return fail("Undo of paste left \(network.nodes.count) layers") }
        controller.arrange()
        let next = steps + ["task", "drop", "connect", "edge-rules", "undo", "paste", "arrange"]
        wait("layer shapes", attempts: 400, until: {
            guard let check = controller.check, !check.hasErrors else { return false }
            return ids.allSatisfy { check.nodes[$0]?.shape != nil }
        }) {
            guard controller.check?.nodes[ids[1]]?.shape == [32], controller.check?.nodes[ids[3]]?.shape == [2],
                  (controller.check?.totalParams ?? 0) > 0 else {
                return fail("Unexpected shapes: \(String(describing: controller.check?.nodes.mapValues { $0.shape }))")
            }
            networkSave(host: host, controller: controller, steps: next + ["shapes"])
        }
    }

    private static func networkSave(host: Host, controller: NetworkDesignerWindowController, steps: [String]) {
        controller.testSetTraining(["epochs": 150, "learning_rate": 0.01, "batch_size": 32, "early_stopping.patience": 40])
        controller.save { ok in
            guard ok else { return fail("Save failed") }
            let name = controller.network.name
            let expected = ["\(name)_net.py", "\(name)_train.py", "\(name)_validate.py", "\(name)_data.npz"]
            let written = controller.savedFiles.map(\.lastPathComponent)
            guard expected.allSatisfy(written.contains),
                  controller.savedFiles.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }),
                  controller.path?.lastPathComponent == "\(name)_net.py", controller.window?.isDocumentEdited == false else {
                return fail("Saved files: \(written)")
            }
            wait("check after save", attempts: 200, until: { controller.canTrain }) {
                networkTrain(host: host, controller: controller, steps: steps + ["save"])
            }
        }
    }

    private static func networkTrain(host: Host, controller: NetworkDesignerWindowController, steps: [String]) {
        controller.train()
        guard controller.trainingRun else { return fail("Train did not start") }
        wait("training to finish", attempts: 2400, until: { !controller.trainingRun && controller.report != nil }) {
            let events = controller.jobEvents
            guard events.contains("job_started"), events.contains("job_progress"), events.contains("job_finished") else {
                return fail("Job events: \(events)")
            }
            let status = controller.progressPane.status
            guard status == .finished || status == .earlyStopped else { return fail("Training status: \(status.rawValue)") }
            guard !controller.progressPane.lossChart.points(of: "loss").x.isEmpty else { return fail("No loss curve") }
            let metrics = controller.report?["metrics"] as? [String: Any]
            let split = (metrics?["test"] as? [String: Any]) ?? (metrics?["validation"] as? [String: Any])
            guard let accuracy = StudioFormatting.double(split?["accuracy"]), accuracy > 0.85 else {
                return fail("Accuracy too low: \(String(describing: split))")
            }
            guard controller.validationPane.hasConfusionMatrix, controller.validationPane.confusion.matrix.count == 2 else {
                return fail("No confusion matrix")
            }
            guard controller.steps.selectedStep?.id == "validation" else { return fail("Validation step not shown") }
            let next = steps + ["train", "job-events", "progress", "report", String(format: "accuracy=%.3f", accuracy), "confusion"]
            snapshots(controller) {
                networkStop(host: host, controller: controller, steps: next)
            }
        }
    }

    private static func networkStop(host: Host, controller: NetworkDesignerWindowController, steps: [String]) {
        controller.testSetTraining(["epochs": 100_000, "early_stopping.enabled": false])
        wait("session for the long run", attempts: 200, until: { controller.canTrain }) {
            let before = controller.jobEvents.count
            controller.train()
            guard controller.trainingRun else { return fail("Long training did not start") }
            wait("long training progress", attempts: 800, until: {
                controller.progressPane.status == .running && controller.jobEvents.dropFirst(before).contains("job_progress")
                    && (host.studio.studioJob?.step ?? 0) >= 2
            }) {
                controller.stopTraining()
                wait("training to stop", attempts: 800, until: { !controller.trainingRun && controller.report != nil }) {
                    guard controller.progressPane.status == .stopped,
                          controller.report?["status"] as? String == "stopped" else {
                        return fail("After Stop: \(controller.progressPane.status.rawValue), report \(controller.report?["status"] ?? "none")")
                    }
                    networkReopen(host: host, controller: controller, steps: steps + ["stop"])
                }
            }
        }
    }

    /// Opens the saved definition script in a second window (file → `nn_parse`) and compares the network.
    private static func networkReopen(host: Host, controller: NetworkDesignerWindowController, steps: [String]) {
        guard let path = controller.path else { return fail("No definition script") }
        let original = controller.network
        let reopened = NetworkDesignerWindowController(host: host.studio, path: path, spec: nil)
        wait("reopened network", attempts: 400, until: {
            reopened.network.nodes.count == original.nodes.count && reopened.check != nil
        }) {
            let same = reopened.network.name == original.name && reopened.network.task == "classification"
                && reopened.network.edges.count == original.edges.count
                && reopened.network.nodes.map(\.name) == original.nodes.map(\.name)
                && reopened.network.data["targets"] as? [String] == ["nn_labels"]
            guard same, reopened.window?.isDocumentEdited == false, reopened.edits(path) else {
                return fail("Reopened network differs: \(reopened.network.nodes.map(\.name)) edited=\(reopened.window?.isDocumentEdited ?? true)")
            }
            reopened.close()
            pass(steps + ["reopen"])
        }
    }

    /// Renders each step to PNG in light and dark appearance when PYKALKYL_NN_SNAPSHOTS names a folder.
    private static func snapshots(_ controller: NetworkDesignerWindowController, then next: @escaping () -> Void) {
        guard let folder = ProcessInfo.processInfo.environment["PYKALKYL_NN_SNAPSHOTS"], let window = controller.window,
              let view = window.contentView else { return next() }
        let url = URL(fileURLWithPath: folder, isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        var jobs: [(String, NSAppearance.Name)] = []
        for appearance in [NSAppearance.Name.aqua, .darkAqua] {
            for step in ["data", "architecture", "training", "progress", "validation"] { jobs.append((step, appearance)) }
        }
        func render(_ index: Int) {
            guard index < jobs.count else {
                window.appearance = nil
                controller.testShowStep("validation")
                return next()
            }
            let (step, appearance) = jobs[index]
            window.appearance = NSAppearance(named: appearance)
            controller.testShowStep(step)
            if step == "architecture" { controller.architecture.zoomToFit() }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) {
                view.layoutSubtreeIfNeeded()
                view.display()
                if let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) {
                    view.cacheDisplay(in: view.bounds, to: rep)
                    let name = "nn_\(step)_\(appearance == .aqua ? "light" : "dark").png"
                    try? rep.representation(using: .png, properties: [:])?.write(to: url.appendingPathComponent(name))
                }
                render(index + 1)
            }
        }
        render(0)
    }
}
