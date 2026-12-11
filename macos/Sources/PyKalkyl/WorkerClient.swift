import Darwin
import Foundation
import Network

enum WorkerState {
    case starting
    case ready
    case stopped(String)
}

struct DebugLocation {
    let filename: String
    let line: Int
    let function: String

    init?(_ value: Any?) {
        guard let fields = value as? [String: Any], let filename = fields["filename"] as? String,
              let line = fields["line"] as? Int, line > 0,
              let function = fields["function"] as? String else { return nil }
        self.filename = filename
        self.line = line
        self.function = function
    }
}

/// `model_open` event: `open_model` in the console asks the desktop to show a model.
struct ModelOpenRequest {
    let name: String
    let xml: String
    let path: String?

    init?(_ message: [String: Any]) {
        guard let name = message["name"] as? String, let xml = message["xml"] as? String else { return nil }
        let path = message["path"]
        guard path == nil || path is NSNull || path is String else { return nil }
        self.name = name
        self.xml = xml
        self.path = (path as? String).flatMap { $0.isEmpty ? nil : $0 }
    }
}

struct WorkerError: LocalizedError {
    let message: String
    /// Structured details of a failed request, e.g. the location and the missing functions of an .m import.
    var diagnostic: [String: Any]?
    var errorDescription: String? { message }

    init(_ message: String, diagnostic: [String: Any]? = nil) {
        self.message = message
        self.diagnostic = diagnostic
    }
}

final class WorkerClient {
    typealias Reply = (Result<[String: Any], Error>) -> Void

    private let queue = DispatchQueue(label: "org.pykalkyl.worker", qos: .userInitiated)
    private let cwd: URL
    private let onOutput: (String, Bool) -> Void
    private let onState: (WorkerState) -> Void
    private let onDebugPause: (DebugLocation) -> Void
    private let onModelOpen: (ModelOpenRequest) -> Void
    private let onAppEvent: (String, [String: Any]) -> Void
    private let onStudioEvent: (String, [String: Any]) -> Void
    private var generation = UUID()
    private var token = ""
    private var listener: NWListener?
    private var connection: NWConnection?
    private var process: Process?
    private var pipes: [Pipe] = []
    private var outputTails = [Data(), Data()]
    private var authenticated = false
    private var buffer = Data()
    private var nextID = 0
    private var pending: [Int: Reply] = [:]
    private let frameLimit = 32 * 1024 * 1024

    init(cwd: URL, onOutput: @escaping (String, Bool) -> Void, onState: @escaping (WorkerState) -> Void,
         onDebugPause: @escaping (DebugLocation) -> Void,
         onModelOpen: @escaping (ModelOpenRequest) -> Void = { _ in },
         onAppEvent: @escaping (String, [String: Any]) -> Void = { _, _ in },
         onStudioEvent: @escaping (String, [String: Any]) -> Void = { _, _ in }) {
        self.cwd = cwd
        self.onOutput = onOutput
        self.onState = onState
        self.onDebugPause = onDebugPause
        self.onModelOpen = onModelOpen
        self.onAppEvent = onAppEvent
        self.onStudioEvent = onStudioEvent
    }

    func start() {
        queue.async {
            guard self.listener == nil, self.process == nil else { return }
            self.startListening()
        }
    }

    func stop() {
        queue.async { self.finish("Rechenprozess beendet.") }
    }

    func shutdown() {
        queue.sync {
            if let process, process.isRunning {
                Darwin.kill(process.processIdentifier, SIGKILL)
            }
            finish("Rechenprozess beendet.")
        }
    }

    func request(_ method: String, _ params: [String: Any] = [:], completion: @escaping Reply) {
        queue.async {
            guard self.authenticated, let connection = self.connection else {
                self.deliver(completion, .failure(WorkerError("Der Rechenprozess ist nicht bereit.")))
                return
            }
            self.nextID += 1
            let id = self.nextID
            do {
                var frame = try JSONSerialization.data(withJSONObject: [
                    "v": 1, "id": id, "method": method, "params": params
                ])
                guard frame.count < self.frameLimit else {
                    throw WorkerError("Die Anfrage überschreitet das Größenlimit des Rechenprozesses.")
                }
                frame.append(10)
                self.pending[id] = completion
                let generation = self.generation
                connection.send(content: frame, completion: .contentProcessed { [weak self] error in
                    guard let self, self.generation == generation, let error else { return }
                    self.finish("Senden fehlgeschlagen: \(error.localizedDescription)")
                })
            } catch {
                self.deliver(completion, .failure(error))
            }
        }
    }

    private func startListening() {
        notify(.starting)
        token = UUID().uuidString + UUID().uuidString
        let generation = self.generation
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        do {
            let listener = try NWListener(using: parameters)
            self.listener = listener
            listener.stateUpdateHandler = { [weak self, weak listener] state in
                guard let self, let listener, self.generation == generation else { return }
                switch state {
                case .ready:
                    guard self.process == nil, let port = listener.port else { return }
                    do {
                        try self.launch(port: port, generation: generation)
                    } catch {
                        self.finish(error.localizedDescription)
                    }
                case let .failed(error):
                    self.finish("Lokale Verbindung fehlgeschlagen: \(error.localizedDescription)")
                default:
                    break
                }
            }
            listener.newConnectionHandler = { [weak self] connection in
                guard let self, self.generation == generation, self.connection == nil else {
                    connection.cancel()
                    return
                }
                self.connection = connection
                connection.start(queue: self.queue)
                self.read(connection, generation: generation)
                self.queue.asyncAfter(deadline: .now() + 2) { [weak self, weak connection] in
                    guard let self, let connection, self.generation == generation,
                          self.connection === connection, !self.authenticated else { return }
                    self.rejectConnection()
                }
            }
            listener.start(queue: queue)
            queue.asyncAfter(deadline: .now() + 10) { [weak self] in
                guard let self, self.generation == generation, !self.authenticated else { return }
                self.finish("Der Rechenprozess hat sich beim Start nicht verbunden.")
            }
        } catch {
            finish(error.localizedDescription)
        }
    }

    private func launch(port: NWEndpoint.Port, generation: UUID) throws {
        let environment = ProcessInfo.processInfo.environment
        let bundled = Bundle.main.resourceURL?.appendingPathComponent("python/bin/python3")
        let developmentRoot = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        let localPython = developmentRoot.appendingPathComponent(".venv/bin/python")
        let python: URL
        let isBundled: Bool
        if let override = environment["PYKALKYL_PYTHON"], !override.isEmpty {
            python = URL(fileURLWithPath: override)
            isBundled = false
        } else if let bundled, FileManager.default.isExecutableFile(atPath: bundled.path) {
            python = bundled
            isBundled = true
        } else {
            python = localPython
            isBundled = false
        }
        guard FileManager.default.isExecutableFile(atPath: python.path) else {
            throw WorkerError("Python-Laufzeit fehlt. Starte das App-Bundle oder setze PYKALKYL_PYTHON.")
        }

        let child = Process()
        child.executableURL = python
        child.currentDirectoryURL = cwd
        child.arguments = (isBundled ? ["-I"] : []) + [
            "-B", "-u", "-X", "utf8", "-m", "pykalkyl", "worker", "--port", String(port.rawValue)
        ]
        var childEnvironment = environment
        childEnvironment["PYKALKYL_TOKEN"] = token
        if !isBundled, childEnvironment["PYTHONPATH"] == nil {
            let source = developmentRoot.appendingPathComponent("src")
            if FileManager.default.fileExists(atPath: source.appendingPathComponent("pykalkyl").path) {
                childEnvironment["PYTHONPATH"] = source.path
            }
        }
        child.environment = childEnvironment
        child.standardInput = FileHandle.nullDevice
        pipes = [Pipe(), Pipe()]
        child.standardOutput = pipes[0]
        child.standardError = pipes[1]
        for (index, pipe) in pipes.enumerated() {
            pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let data = handle.availableData
                if data.isEmpty { handle.readabilityHandler = nil }
                self?.queue.async { [weak self] in
                    guard let self, self.generation == generation else { return }
                    self.emit(data, index: index, flush: data.isEmpty)
                }
            }
        }
        child.terminationHandler = { [weak self] process in
            self?.queue.async { [weak self] in
                guard let self, self.generation == generation else { return }
                self.finish("Rechenprozess beendet (Status \(process.terminationStatus)).")
            }
        }
        process = child
        try child.run()
    }

    private func read(_ connection: NWConnection, generation: UUID) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 64 * 1024) {
            [weak self, weak connection] data, _, complete, error in
            guard let self, let connection, self.generation == generation,
                  self.connection === connection else { return }
            if let data, !data.isEmpty {
                self.buffer.append(data)
                self.consumeFrames()
            }
            guard self.connection === connection else { return }
            if complete || error != nil {
                if self.authenticated {
                    self.finish("Die Verbindung zum Rechenprozess wurde getrennt.")
                } else {
                    self.rejectConnection()
                }
                return
            }
            self.read(connection, generation: generation)
        }
    }

    private func consumeFrames() {
        while let end = buffer.firstIndex(of: 10) {
            let frame = buffer.prefix(upTo: end)
            buffer.removeSubrange(...end)
            guard frame.count <= frameLimit,
                  let message = (try? JSONSerialization.jsonObject(with: frame)) as? [String: Any],
                  message["v"] as? Int == 1 else {
                if authenticated { finish("Ungültige Nachricht vom Rechenprozess.") }
                else { rejectConnection() }
                return
            }
            if !authenticated {
                guard message["token"] as? String == token else {
                    rejectConnection()
                    return
                }
                authenticated = true
                listener?.cancel()
                listener = nil
                notify(.ready)
                continue
            }
            if message["event"] as? String == "debug_paused" {
                guard let location = DebugLocation(message["location"]) else {
                    finish("Ungültige Debugger-Position vom Rechenprozess.")
                    return
                }
                DispatchQueue.main.async { self.onDebugPause(location) }
                continue
            }
            if message["event"] as? String == "model_open" {
                // A malformed editor request is ignored; it never ends the session.
                if let request = ModelOpenRequest(message) {
                    DispatchQueue.main.async { self.onModelOpen(request) }
                }
                continue
            }
            // A GUI builder window opened, changed the workspace or closed (gui_host.py).
            if let event = message["event"] as? String, ["app_running", "workspace_changed", "app_closed"].contains(event) {
                DispatchQueue.main.async { self.onAppEvent(event, message) }
                continue
            }
            // Optimizer Studio / Network Lab: job progress (jobs.py) and studio_open (STUDIO.md).
            if let event = message["event"] as? String,
               ["job_started", "job_progress", "job_finished", "studio_open"].contains(event) {
                DispatchQueue.main.async { self.onStudioEvent(event, message) }
                continue
            }
            guard let id = message["id"] as? Int, let completion = pending.removeValue(forKey: id) else {
                continue
            }
            if message["ok"] as? Bool == true, let result = message["result"] as? [String: Any] {
                deliver(completion, .success(result))
            } else {
                let error = message["error"] as? String ?? "Ungültige Antwort vom Rechenprozess."
                deliver(completion, .failure(WorkerError(error, diagnostic: message["diagnostic"] as? [String: Any])))
            }
        }
        if buffer.count > frameLimit {
            if authenticated { finish("Die Antwort des Rechenprozesses ist zu groß.") }
            else { rejectConnection() }
        }
    }

    private func rejectConnection() {
        connection?.cancel()
        connection = nil
        buffer.removeAll()
    }

    private func emit(_ data: Data, index: Int, flush: Bool) {
        var bytes = outputTails[index]
        bytes.append(data)
        var trailing = 0
        if !flush {
            for byte in bytes.suffix(4).reversed() {
                if byte & 0xC0 == 0x80 {
                    trailing += 1
                    continue
                }
                let expected = byte >= 0xF0 && byte <= 0xF4 ? 4 :
                    byte >= 0xE0 && byte <= 0xEF ? 3 :
                    byte >= 0xC2 && byte <= 0xDF ? 2 : 1
                trailing = trailing + 1 < expected ? trailing + 1 : 0
                break
            }
            if trailing == 4 { trailing = 0 }
        }
        outputTails[index] = Data(bytes.suffix(trailing))
        let text = String(decoding: bytes.dropLast(trailing), as: UTF8.self)
        guard !text.isEmpty else { return }
        DispatchQueue.main.async { self.onOutput(text, index == 1) }
    }

    private func finish(_ reason: String) {
        generation = UUID()
        authenticated = false
        listener?.cancel()
        listener = nil
        rejectConnection()
        if let process, process.isRunning {
            process.terminate()
            queue.asyncAfter(deadline: .now() + 2) {
                if process.isRunning { Darwin.kill(process.processIdentifier, SIGKILL) }
            }
        }
        process = nil
        for pipe in pipes { pipe.fileHandleForReading.readabilityHandler = nil }
        pipes.removeAll()
        outputTails = [Data(), Data()]
        let replies = pending.values
        pending.removeAll()
        notify(.stopped(reason))
        for completion in replies { deliver(completion, .failure(WorkerError(reason))) }
    }

    private func notify(_ state: WorkerState) {
        DispatchQueue.main.async { self.onState(state) }
    }

    private func deliver(_ completion: @escaping Reply, _ result: Result<[String: Any], Error>) {
        DispatchQueue.main.async { completion(result) }
    }
}
