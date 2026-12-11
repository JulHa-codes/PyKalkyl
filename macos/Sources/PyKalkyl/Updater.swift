import AppKit
import os.log

/// Update checks of the direct-download edition, provided by the Sparkle framework.
///
/// The framework is not linked. the release build copies it to `Contents/Frameworks` and writes the
/// feed URL (`SUFeedURL`) and the public EdDSA key (`SUPublicEDKey`) into Info.plist; the App Store package removes
/// all three again. Without them, inside the sandbox, or in smoke and benchmark runs the app has no update menu item.
final class SoftwareUpdater {
    static let shared = SoftwareUpdater()

    private static let log = Logger(subsystem: "org.pykalkyl.desktop", category: "updates")
    private var controller: NSObject?

    /// The framework location inside the application bundle.
    static var frameworkURL: URL? {
        Bundle.main.privateFrameworksURL?.appendingPathComponent("Sparkle.framework", isDirectory: true)
    }

    /// Whether this build ships the update framework (shown in the license summary).
    static var isBundled: Bool {
        frameworkURL.map { FileManager.default.fileExists(atPath: $0.path) } ?? false
    }

    var isRunning: Bool { controller != nil }

    /// Loads the framework and starts the scheduled checks. Sparkle asks the user before the first automatic check.
    func start() {
        guard controller == nil, !FolderAccess.shared.isSandboxed, let url = Self.frameworkURL else { return }
        let info = Bundle.main.infoDictionary ?? [:]
        guard let feed = info["SUFeedURL"] as? String, URL(string: feed)?.scheme == "https",
              let key = info["SUPublicEDKey"] as? String, !key.isEmpty else {
            if Self.isBundled { Self.log.error("Update framework present but SUFeedURL or SUPublicEDKey is missing") }
            return
        }
        guard let bundle = Bundle(url: url) else { return }
        do {
            try bundle.loadAndReturnError()
        } catch {
            Self.log.error("Could not load the update framework: \(error.localizedDescription, privacy: .public)")
            return
        }
        let initializer = NSSelectorFromString("initWithUpdaterDelegate:userDriverDelegate:")
        guard let type = NSClassFromString("SPUStandardUpdaterController") as? NSObject.Type,
              type.instancesRespond(to: initializer),
              type.instancesRespond(to: Self.checkAction),
              let allocated = (type as AnyObject).perform(NSSelectorFromString("alloc"))?
                .takeRetainedValue() as? NSObject else {
            Self.log.error("The update framework lacks the expected controller class")
            return
        }
        // An init method consumes its receiver and returns a retained object; `perform` knows neither.
        _ = Unmanaged.passRetained(allocated)
        guard let created = allocated.perform(initializer, with: nil, with: nil)?.takeRetainedValue() as? NSObject
        else { return }
        created.perform(NSSelectorFromString("startUpdater"))
        controller = created
    }

    private static let checkAction = NSSelectorFromString("checkForUpdates:")

    /// "Check for Updates…" for the application menu, or nil when updates come from elsewhere (App Store).
    func menuItem() -> NSMenuItem? {
        guard let controller else { return nil }
        let item = NSMenuItem(title: "Check for Updates…", action: Self.checkAction, keyEquivalent: "")
        // The controller validates the item itself and disables it while a check is running.
        item.target = controller
        return item
    }
}
