import AppKit
import Foundation

/// Folder access for the App Sandbox (Mac App Store build).
///
/// Inside the sandbox only folders the user picked in an open panel are readable. This store keeps a
/// security-scoped bookmark for every granted folder, reopens them at launch and remembers the last
/// working folder. Outside the sandbox it does nothing, so development builds behave as before.
/// The Python worker inherits the sandbox and therefore the granted folders of the app.
final class FolderAccess {
    static let shared = FolderAccess()

    private let bookmarksKey = "FolderBookmarks"
    private let lastFolderKey = "LastWorkingFolder"
    private var open: [String: URL] = [:]

    let isSandboxed = ProcessInfo.processInfo.environment["APP_SANDBOX_CONTAINER_ID"] != nil

    /// The user's real home folder. `homeDirectoryForCurrentUser` is the container inside the sandbox.
    var realHome: URL {
        if let entry = getpwuid(getuid()), let directory = entry.pointee.pw_dir {
            return URL(fileURLWithPath: String(cString: directory), isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
    }

    /// Reopens every stored bookmark and returns the last working folder if it is still reachable.
    func restore() -> URL? {
        guard isSandboxed else { return nil }
        var stored = UserDefaults.standard.dictionary(forKey: bookmarksKey) as? [String: Data] ?? [:]
        for (path, data) in stored {
            var stale = false
            guard let url = try? URL(resolvingBookmarkData: data, options: [.withSecurityScope, .withoutUI],
                                     relativeTo: nil, bookmarkDataIsStale: &stale),
                  url.startAccessingSecurityScopedResource() else {
                stored[path] = nil
                continue
            }
            open[url.standardizedFileURL.path] = url
            if stale, let fresh = try? url.bookmarkData(options: .withSecurityScope) { stored[path] = fresh }
        }
        UserDefaults.standard.set(stored, forKey: bookmarksKey)
        guard let last = UserDefaults.standard.string(forKey: lastFolderKey), covers(URL(fileURLWithPath: last)),
              FileManager.default.fileExists(atPath: last) else { return nil }
        return URL(fileURLWithPath: last, isDirectory: true)
    }

    /// Stores a bookmark for a folder returned by an open panel and keeps it open for this session.
    func grant(_ url: URL) {
        guard isSandboxed else { return }
        let folder = url.standardizedFileURL
        if open[folder.path] == nil, folder.startAccessingSecurityScopedResource() { open[folder.path] = folder }
        guard let data = try? folder.bookmarkData(options: .withSecurityScope) else { return }
        var stored = UserDefaults.standard.dictionary(forKey: bookmarksKey) as? [String: Data] ?? [:]
        stored[folder.path] = data
        UserDefaults.standard.set(stored, forKey: bookmarksKey)
    }

    /// True when `url` lies inside a granted folder. Always true outside the sandbox.
    func covers(_ url: URL) -> Bool {
        guard isSandboxed else { return true }
        let path = url.standardizedFileURL.path
        return open.keys.contains { path == $0 || path.hasPrefix($0.hasSuffix("/") ? $0 : $0 + "/") }
    }

    func remember(lastFolder url: URL) {
        guard isSandboxed, covers(url) else { return }
        UserDefaults.standard.set(url.standardizedFileURL.path, forKey: lastFolderKey)
    }

    /// Asks for a working folder when none was granted yet. Returns nil if the user cancels.
    func requestFolder(message: String, start: URL? = nil) -> URL? {
        let picker = NSOpenPanel()
        picker.canChooseDirectories = true
        picker.canChooseFiles = false
        picker.canCreateDirectories = true
        picker.prompt = "Auswählen"
        picker.message = message
        picker.directoryURL = start ?? realHome
        NSApp.activate(ignoringOtherApps: true)
        guard picker.runModal() == .OK, let url = picker.url else { return nil }
        grant(url)
        return url
    }
}
