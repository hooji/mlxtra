import Combine
import Foundation

/// Runs mlx-audio's built-in OpenAI-compatible HTTP server (`mlx_audio.server`)
/// from MLXtra's bundled runtime, exposing the downloaded speech models for
/// text-to-speech (`/v1/audio/speech`) and transcription (`/v1/audio/transcriptions`).
///
/// The FastAPI/uvicorn stack the server needs already ships in the runtime as a
/// dependency of `mlx-vlm`. The one missing piece is `webrtcvad`, which
/// `mlx_audio/server.py` imports at module load time, so it must be present
/// before the server can start; it is installed on demand into the runtime venv.
@MainActor
final class LocalAudioServerManager: ObservableObject {
    static let shared = LocalAudioServerManager()

    static let host = "127.0.0.1"
    static let defaultPort = 8000
    static let portKey = "MLXtra.localAudioServer.port"

    enum ServerState: Equatable {
        case stopped
        case preparing(String)
        case starting
        case running(URL)
        case failed(String)

        /// Server is preparing, starting, or already running.
        var isActive: Bool {
            switch self {
            case .preparing, .starting, .running:
                return true
            case .stopped, .failed:
                return false
            }
        }

        /// Server is mid-transition and should not be toggled again yet.
        var isBusy: Bool {
            switch self {
            case .preparing, .starting:
                return true
            case .stopped, .running, .failed:
                return false
            }
        }

        var runningURL: URL? {
            if case .running(let url) = self {
                return url
            }
            return nil
        }
    }

    @Published private(set) var state: ServerState = .stopped
    @Published private(set) var recentOutput: String = ""
    @Published var port: Int {
        didSet {
            UserDefaults.standard.set(port, forKey: Self.portKey)
        }
    }

    private let runtime = RuntimeManager()
    private var controller: ServerProcessController?
    private var launchTask: Task<Void, Never>?
    private var isStopping = false
    private var launchGeneration = 0

    private init() {
        let stored = UserDefaults.standard.integer(forKey: Self.portKey)
        port = (1...65_535).contains(stored) ? stored : Self.defaultPort
    }

    // MARK: - Control

    func toggle() {
        if state.isActive {
            stop()
        } else {
            start()
        }
    }

    func start() {
        guard !state.isActive else { return }

        isStopping = false
        recentOutput = ""
        state = .starting
        let port = self.port

        launchTask?.cancel()
        launchTask = Task { @MainActor [weak self] in
            await self?.prepareAndLaunch(port: port)
        }
    }

    func stop() {
        guard state.isActive else { return }

        isStopping = true
        DiagnosticsLogStore.log("Stopping local speech server", category: .runtime, level: .info)

        if let controller {
            controller.terminate()
        } else {
            // Still preparing (e.g. installing a dependency) — cancel before launch.
            launchTask?.cancel()
            state = .stopped
        }
    }

    /// Synchronous best-effort shutdown for app termination.
    func terminateForAppExit() {
        isStopping = true
        launchTask?.cancel()
        controller?.terminate()
    }

    // MARK: - Launch pipeline

    private func prepareAndLaunch(port: Int) async {
        do {
            try await runtime.initialize()
        } catch {
            state = .failed("The local runtime isn't ready yet. Install it from Settings → Updates, then try again.")
            return
        }

        let python = runtime.pythonExecutablePath()
        guard FileManager.default.isExecutableFile(atPath: python.path) else {
            state = .failed("Couldn't find the bundled Python runtime. Install the runtime from Settings → Updates and try again.")
            return
        }

        let environment = VLMBridgeEnvironment.make(
            pythonHomePath: runtime.pythonHomePath(),
            checkpointsPath: runtime.checkpointsPath,
            acestepPythonPath: runtime.acestepPythonExecutablePath(),
            magentaPythonPath: runtime.magentaPythonExecutablePath(),
            bridgeDebugEnabled: false
        )

        if await moduleImportable("webrtcvad", python: python, environment: environment) == false {
            guard !isStopping else {
                state = .stopped
                return
            }
            state = .preparing("Installing speech-server dependency (webrtcvad)…")
            let installed = await installServerDependencies(python: python, environment: environment)
            guard installed else {
                state = .failed(
                    "Couldn't install the 'webrtcvad' dependency the speech server needs. "
                    + "Check your internet connection and try again, or install it manually into the bundled runtime."
                )
                return
            }
        }

        guard !isStopping else {
            state = .stopped
            return
        }

        state = .starting
        launchServerProcess(python: python, environment: environment, port: port)
    }

    private func moduleImportable(
        _ module: String,
        python: URL,
        environment: [String: String]
    ) async -> Bool {
        do {
            let result = try await DownloadHelperProcessRunner.run(
                executableURL: python,
                arguments: ["-c", "import \(module)"],
                environment: environment,
                onProcessStarted: { _ in }
            )
            return result.terminationStatus == 0
        } catch {
            return false
        }
    }

    private func installServerDependencies(
        python: URL,
        environment: [String: String]
    ) async -> Bool {
        // webrtcvad's own sdist needs a C compiler; the wheel fork installs the
        // same `webrtcvad` module without requiring Xcode command line tools.
        let arguments = [
            "-m", "pip", "install", "--disable-pip-version-check",
            "webrtcvad-wheels>=2.0.10"
        ]

        do {
            let result = try await DownloadHelperProcessRunner.run(
                executableURL: python,
                arguments: arguments,
                environment: environment,
                onProcessStarted: { _ in }
            )
            if result.terminationStatus != 0 {
                DiagnosticsLogStore.log(
                    "Speech server dependency install failed",
                    category: .runtime,
                    level: .error,
                    details: result.output + "\n" + result.errorOutput
                )
                return false
            }
        } catch {
            DiagnosticsLogStore.log(
                "Speech server dependency install error",
                category: .runtime,
                level: .error,
                details: error.localizedDescription
            )
            return false
        }

        return await moduleImportable("webrtcvad", python: python, environment: environment)
    }

    private func launchServerProcess(python: URL, environment: [String: String], port: Int) {
        launchGeneration += 1
        let generation = launchGeneration

        let controller = ServerProcessController()
        self.controller = controller

        DiagnosticsLogStore.log(
            "Starting local speech server on \(Self.host):\(port)",
            category: .runtime,
            level: .info
        )

        controller.start(
            executableURL: python,
            arguments: ["-m", "mlx_audio.server", "--host", Self.host, "--port", String(port)],
            environment: environment
        ) { [weak self] event in
            Task { @MainActor in
                self?.handleServerEvent(event, port: port, generation: generation)
            }
        }
    }

    private func handleServerEvent(
        _ event: ServerProcessController.Event,
        port: Int,
        generation: Int
    ) {
        // Ignore events from a controller that has since been replaced.
        guard generation == launchGeneration else { return }

        switch event {
        case .output(let text):
            appendOutput(text)
            if case .running = state {
                return
            }
            if text.contains("Application startup complete") || text.contains("Uvicorn running on") {
                if let url = URL(string: "http://\(Self.host):\(port)") {
                    state = .running(url)
                    DiagnosticsLogStore.log(
                        "Local speech server ready at \(url.absoluteString)",
                        category: .runtime,
                        level: .info
                    )
                }
            }

        case .terminated(let status):
            controller = nil
            if isStopping {
                state = .stopped
            } else {
                state = .failed("The speech server stopped unexpectedly (exit code \(status)). See details below.")
                DiagnosticsLogStore.log(
                    "Local speech server exited unexpectedly (status \(status))",
                    category: .runtime,
                    level: .error,
                    details: recentOutput
                )
            }
            isStopping = false

        case .launchFailed(let message):
            controller = nil
            state = .failed("Couldn't start the speech server: \(message)")
            isStopping = false
        }
    }

    private func appendOutput(_ text: String) {
        recentOutput += text
        if recentOutput.count > 8_000 {
            recentOutput = String(recentOutput.suffix(8_000))
        }
    }
}

/// Owns a long-running child process and forwards its combined output until it
/// exits. The `@unchecked Sendable` boxing mirrors `DownloadHelperProcessRunner`
/// so the process I/O handlers stay off the main actor.
final class ServerProcessController: @unchecked Sendable {
    enum Event: Sendable {
        case output(String)
        case terminated(status: Int32)
        case launchFailed(String)
    }

    private let lock = NSLock()
    private var process: Process?

    func start(
        executableURL: URL,
        arguments: [String],
        environment: [String: String],
        onEvent: @escaping @Sendable (Event) -> Void
    ) {
        let process = Process()
        let outputPipe = Pipe()
        let errorPipe = Pipe()
        let outputDecoder = DownloadUTF8Buffer()
        let errorDecoder = DownloadUTF8Buffer()

        process.executableURL = executableURL
        process.arguments = arguments
        process.environment = environment
        process.standardOutput = outputPipe
        process.standardError = errorPipe

        outputPipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            guard !data.isEmpty, let output = outputDecoder.append(data) else { return }
            onEvent(.output(output))
        }

        errorPipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            guard !data.isEmpty, let output = errorDecoder.append(data) else { return }
            onEvent(.output(output))
        }

        process.terminationHandler = { process in
            outputPipe.fileHandleForReading.readabilityHandler = nil
            errorPipe.fileHandleForReading.readabilityHandler = nil

            let trailing = outputPipe.fileHandleForReading.readDataToEndOfFile()
            if !trailing.isEmpty, let output = outputDecoder.append(trailing) {
                onEvent(.output(output))
            }
            let errorTrailing = errorPipe.fileHandleForReading.readDataToEndOfFile()
            if !errorTrailing.isEmpty, let output = errorDecoder.append(errorTrailing) {
                onEvent(.output(output))
            }

            onEvent(.terminated(status: process.terminationStatus))
        }

        do {
            try process.run()
            lock.lock()
            self.process = process
            lock.unlock()
        } catch {
            outputPipe.fileHandleForReading.readabilityHandler = nil
            errorPipe.fileHandleForReading.readabilityHandler = nil
            process.terminationHandler = nil
            onEvent(.launchFailed(error.localizedDescription))
        }
    }

    func terminate() {
        lock.lock()
        let process = self.process
        lock.unlock()
        if process?.isRunning == true {
            process?.terminate()
        }
    }
}
