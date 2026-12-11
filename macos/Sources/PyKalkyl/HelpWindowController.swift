import AppKit

final class HelpWindowController: NSWindowController, NSWindowDelegate, NSSearchFieldDelegate {
    private let request: IDERequest
    private let onClose: () -> Void
    private let field = NSSearchField()
    private let contentText = NSTextView(usingTextLayoutManager: true)
    private var searchWork: DispatchWorkItem?
    private var generation = 0

    init(request: @escaping IDERequest, onClose: @escaping () -> Void) {
        self.request = request
        self.onClose = onClose
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 660, height: 530),
            styleMask: [.titled, .closable, .resizable, .miniaturizable],
            backing: .buffered, defer: false
        )
        window.title = "Function Reference"
        window.minSize = NSSize(width: 365, height: 230)
        super.init(window: window)
        window.delegate = self
        window.center()
        guard let content = window.contentView else { return }
        field.placeholderString = "Search functions"
        field.target = self
        field.action = #selector(search)
        field.delegate = self
        field.setAccessibilityLabel("Search functions")
        contentText.isEditable = false
        contentText.usesFindBar = true
        contentText.setAccessibilityLabel("Function reference results")
        let scroll = textScroll(contentText)
        [field, scroll].forEach {
            content.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            field.topAnchor.constraint(equalTo: content.topAnchor, constant: 12),
            field.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 12),
            field.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -12),
            scroll.topAnchor.constraint(equalTo: field.bottomAnchor, constant: 8),
            scroll.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            scroll.bottomAnchor.constraint(equalTo: content.bottomAnchor)
        ])
        window.initialFirstResponder = field
    }

    required init?(coder: NSCoder) { nil }

    func controlTextDidChange(_ obj: Notification) {
        searchWork?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.search() }
        searchWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.12, execute: work)
    }

    @objc func search() {
        searchWork?.cancel()
        generation += 1
        let generation = generation
        request("help", ["query": field.stringValue]) { [weak self] result in
            guard let self, self.generation == generation else { return }
            switch result {
            case let .success(values):
                self.display(values["entries"] as? [[String: Any]] ?? [])
            case let .failure(error):
                self.contentText.string = error.localizedDescription
            }
        }
    }

    private func display(_ entries: [[String: Any]]) {
        guard !entries.isEmpty else {
            contentText.string = "No matching functions."
            return
        }
        let result = NSMutableAttributedString()
        func append(_ text: String, font: NSFont, color: NSColor = .textColor) {
            result.append(NSAttributedString(string: text, attributes: [.font: font, .foregroundColor: color]))
        }
        for entry in entries {
            guard let name = entry["name"] as? String else { continue }
            let signature = entry["signature"] as? String ?? name
            append(signature + "\n", font: .monospacedSystemFont(ofSize: 13, weight: .semibold))
            if let description = entry["description"] as? String, !description.isEmpty {
                append(description + "\n", font: .systemFont(ofSize: 13))
            }
            if let example = entry["example"] as? String, !example.isEmpty {
                append(example + "\n", font: .monospacedSystemFont(ofSize: 12, weight: .regular), color: .secondaryLabelColor)
            }
            append("\n", font: .systemFont(ofSize: 13))
        }
        if let storage = contentText.textLayoutManager?.textContentManager as? NSTextContentStorage {
            storage.performEditingTransaction { storage.textStorage?.setAttributedString(result) }
        }
        contentText.scrollRangeToVisible(NSRange(location: 0, length: 0))
    }

    func windowWillClose(_ notification: Notification) {
        searchWork?.cancel()
        onClose()
    }
}

/// License notices shown in the About panel and the third-party license window.
enum LegalNotices {
    static let summary = "PyKalkyl is licensed under the BSD 3-Clause License. It bundles CPython 3.13 (PSF License "
        + "2.0) with OpenSSL (Apache License 2.0), bzip2, liblzma, libffi, mpdecimal, SQLite, expat and Tcl/Tk, as well "
        + "as NumPy, SciPy, SymPy, mpmath, Matplotlib, Pillow and their dependencies under BSD, MIT, PSF, Apache 2.0 "
        + "and similar licenses. SciPy includes libgfortran and libgcc_s (GPL-3.0 with GCC Runtime Library Exception) "
        + "and libquadmath (LGPL-2.1); its source code is available from gcc.gnu.org or from the PyKalkyl maintainers "
        + "on request. Portions of this software are copyright © The FreeType Project (freetype.org). This software "
        + "is based in part on the work of the Independent JPEG Group."

    static let pointer = "Full license texts: PyKalkyl → Third-Party Licenses…"

    /// Only the direct-download edition contains the update framework.
    static let updaterNotice = "Update checks use the Sparkle framework (MIT License) with bsdiff, sais-lite and "
        + "an Ed25519 implementation under BSD 2-Clause, MIT and zlib licenses."

    /// Credits for `NSApplication.orderFrontStandardAboutPanel(options:)`.
    static func credits() -> NSAttributedString {
        let paragraph = NSMutableParagraphStyle()
        paragraph.alignment = .center
        paragraph.paragraphSpacing = 6
        let attributes: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 10), .foregroundColor: NSColor.secondaryLabelColor,
            .paragraphStyle: paragraph,
        ]
        let parts = [summary] + (SoftwareUpdater.isBundled ? [updaterNotice] : []) + [pointer]
        return NSAttributedString(string: parts.joined(separator: "\n"), attributes: attributes)
    }
}

/// Shows PyKalkyl's license, the third-party notices and every license text bundled in `Resources/Third-Party`.
final class LicensesWindowController: NSWindowController, NSWindowDelegate {
    private let onClose: () -> Void
    private let contentText = NSTextView(usingTextLayoutManager: true)

    init(onClose: @escaping () -> Void) {
        self.onClose = onClose
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 720, height: 600),
            styleMask: [.titled, .closable, .resizable, .miniaturizable],
            backing: .buffered, defer: false
        )
        window.title = "Third-Party Licenses"
        window.minSize = NSSize(width: 420, height: 260)
        super.init(window: window)
        window.delegate = self
        window.center()
        contentText.isEditable = false
        contentText.usesFindBar = true
        contentText.isIncrementalSearchingEnabled = true
        contentText.setAccessibilityLabel("License texts")
        let scroll = textScroll(contentText)
        window.contentView = scroll
        contentText.string = "Loading license texts…"
        let resources = Bundle.main.resourceURL
        DispatchQueue.global(qos: .userInitiated).async {
            let text = Self.collect(resources)
            DispatchQueue.main.async { [weak self] in self?.display(text) }
        }
    }

    required init?(coder: NSCoder) { nil }

    /// Ordered (title, text) sections: LICENSE, THIRD-PARTY-NOTICES.md, then the files below Third-Party.
    private static func collect(_ resources: URL?) -> [(String, String)] {
        var sections: [(String, String)] = []
        guard let resources else { return sections }
        for name in ["LICENSE", "THIRD-PARTY-NOTICES.md"] {
            if let text = try? String(contentsOf: resources.appendingPathComponent(name), encoding: .utf8) {
                sections.append((name == "LICENSE" ? "PyKalkyl (BSD 3-Clause License)" : "Third-party notices", text))
            }
        }
        let root = resources.appendingPathComponent("Third-Party")
        let files = (FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.isRegularFileKey])?
            .compactMap { $0 as? URL } ?? [])
            .filter { (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true }
            .sorted { $0.path.localizedStandardCompare($1.path) == .orderedAscending }
        for file in files {
            guard let data = try? Data(contentsOf: file) else { continue }
            let text = String(decoding: data, as: UTF8.self)
            let relative = file.path.replacingOccurrences(of: root.path + "/", with: "")
            sections.append((relative, text))
        }
        if files.isEmpty {
            sections.append(("Third-Party", "The license files are added to the app bundle by the release build. "
                             + "See THIRD-PARTY-NOTICES.md in the source tree."))
        }
        return sections
    }

    private func display(_ sections: [(String, String)]) {
        let result = NSMutableAttributedString()
        for (title, text) in sections {
            result.append(NSAttributedString(string: title + "\n", attributes: [
                .font: NSFont.systemFont(ofSize: 14, weight: .semibold), .foregroundColor: NSColor.textColor,
            ]))
            result.append(NSAttributedString(string: text.trimmingCharacters(in: .whitespacesAndNewlines) + "\n\n", attributes: [
                .font: NSFont.monospacedSystemFont(ofSize: 11, weight: .regular), .foregroundColor: NSColor.textColor,
            ]))
        }
        if let storage = contentText.textLayoutManager?.textContentManager as? NSTextContentStorage {
            storage.performEditingTransaction { storage.textStorage?.setAttributedString(result) }
        } else {
            contentText.textStorage?.setAttributedString(result)
        }
        contentText.scrollRangeToVisible(NSRange(location: 0, length: 0))
    }

    func windowWillClose(_ notification: Notification) {
        onClose()
    }
}
