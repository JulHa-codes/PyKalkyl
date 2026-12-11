import AppKit
import os.log

let performanceLog = OSLog(subsystem: "org.pykalkyl.app", category: "Performance")

func panelTitle(_ title: String) -> NSTextField {
    let label = NSTextField(labelWithString: title)
    label.font = .systemFont(ofSize: 12, weight: .semibold)
    label.textColor = .secondaryLabelColor
    return label
}

func pin(_ child: NSView, in parent: NSView, inset: CGFloat = 0) {
    parent.addSubview(child)
    child.translatesAutoresizingMaskIntoConstraints = false
    NSLayoutConstraint.activate([
        child.leadingAnchor.constraint(equalTo: parent.leadingAnchor, constant: inset),
        child.trailingAnchor.constraint(equalTo: parent.trailingAnchor, constant: -inset),
        child.topAnchor.constraint(equalTo: parent.topAnchor, constant: inset),
        child.bottomAnchor.constraint(equalTo: parent.bottomAnchor, constant: -inset)
    ])
}

func scrolling(_ content: NSView, horizontal: Bool = false) -> NSScrollView {
    let scroll = NSScrollView()
    scroll.borderType = .noBorder
    scroll.hasVerticalScroller = true
    scroll.hasHorizontalScroller = horizontal
    scroll.autohidesScrollers = true
    scroll.documentView = content
    return scroll
}

func titledPane(_ title: String, content: NSView) -> NSView {
    let container = NSView()
    let header = panelTitle(title)
    let separator = NSBox()
    separator.boxType = .separator
    [header, separator, content].forEach {
        container.addSubview($0)
        $0.translatesAutoresizingMaskIntoConstraints = false
    }
    NSLayoutConstraint.activate([
        header.leadingAnchor.constraint(equalTo: container.leadingAnchor, constant: 10),
        header.topAnchor.constraint(equalTo: container.topAnchor, constant: 8),
        separator.topAnchor.constraint(equalTo: header.bottomAnchor, constant: 7),
        separator.leadingAnchor.constraint(equalTo: container.leadingAnchor),
        separator.trailingAnchor.constraint(equalTo: container.trailingAnchor),
        content.topAnchor.constraint(equalTo: separator.bottomAnchor),
        content.leadingAnchor.constraint(equalTo: container.leadingAnchor),
        content.trailingAnchor.constraint(equalTo: container.trailingAnchor),
        content.bottomAnchor.constraint(equalTo: container.bottomAnchor)
    ])
    return container
}

func textScroll(_ text: NSTextView, wrap: Bool = true) -> NSScrollView {
    text.isVerticallyResizable = true
    text.isHorizontallyResizable = !wrap
    text.autoresizingMask = wrap ? [.width] : []
    text.minSize = .zero
    text.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
    text.textContainer?.widthTracksTextView = wrap
    text.textContainer?.containerSize = NSSize(
        width: wrap ? 640 : CGFloat.greatestFiniteMagnitude,
        height: CGFloat.greatestFiniteMagnitude
    )
    text.textContainerInset = NSSize(width: 8, height: 8)
    return scrolling(text, horizontal: !wrap)
}

final class EditorTab: NSObject, NSTextViewDelegate {
    let item = NSTabViewItem(identifier: UUID())
    let textView = NSTextView(usingTextLayoutManager: true)
    private(set) var url: URL?
    private(set) var isDirty: Bool
    let name: String
    private(set) var breakpoints: Set<Int> = []
    private(set) var executionLine: Int?
    var allowsBreakpointChanges = true
    /// Called after the user toggles a breakpoint.
    var onBreakpointsChange: (() -> Void)?
    private var cachedLineStarts: [Int]?
    private var pendingBreakpointOffsets: [Int]?
    private var gutter: BreakpointGutter?
    private var hover: HoverInspector?
    /// Describes the variable under the pointer; the reply is nil when there is nothing to show.
    var onHover: ((String, @escaping (String?) -> Void) -> Void)?
    /// Called when the tab title or the unsaved marker changes (tab strip).
    var onLabelChange: (() -> Void)?

    init(url: URL?, name: String, source: String, isDirty: Bool = false) {
        self.url = url
        self.name = name
        self.isDirty = isDirty
        super.init()
        let font = NSFont.monospacedSystemFont(ofSize: 13, weight: .regular)
        textView.isRichText = false
        textView.isAutomaticQuoteSubstitutionEnabled = false
        textView.isAutomaticDashSubstitutionEnabled = false
        textView.isAutomaticTextReplacementEnabled = false
        textView.isAutomaticSpellingCorrectionEnabled = false
        textView.isAutomaticLinkDetectionEnabled = false
        textView.isContinuousSpellCheckingEnabled = false
        textView.allowsUndo = true
        textView.font = font
        textView.textColor = .textColor
        textView.drawsBackground = true
        textView.backgroundColor = Theme.card
        textView.insertionPointColor = Theme.accent
        textView.selectedTextAttributes = [.backgroundColor: Theme.accentSoft]
        textView.usesFindBar = true
        textView.string = source
        textView.delegate = self
        textView.setAccessibilityLabel("Python editor")
        textView.textLayoutManager?.renderingAttributesValidator = PythonHighlighting.apply
        let scroll = textScroll(textView)
        scroll.drawsBackground = false
        textView.textContainerInset = NSSize(width: 6, height: 8)
        let gutter = BreakpointGutter(editor: self, scroll: scroll)
        scroll.verticalRulerView = gutter
        scroll.hasVerticalRuler = true
        scroll.rulersVisible = true
        self.gutter = gutter
        item.view = scroll
        hover = HoverInspector(textView: textView, clip: scroll.contentView) { [weak self] name, reply in
            if let onHover = self?.onHover { onHover(name, reply) } else { reply(nil) }
        }
        updateLabel()
    }

    func closeHover() { hover?.close() }

    /// Tab title without the unsaved marker.
    var displayName: String { url?.lastPathComponent ?? name }

    var filename: String { url?.path ?? "<\(name)>" }
    var debugFilename: String { url?.resolvingSymlinksInPath().path ?? filename }

    var selectedLine: Int { line(at: textView.selectedRange().location) }

    private var lineStarts: [Int] {
        if let cachedLineStarts { return cachedLineStarts }
        let source = textView.string as NSString
        var starts = [0]
        var offset = 0
        while offset < source.length {
            var end = 0
            var contentEnd = 0
            source.getLineStart(nil, end: &end, contentsEnd: &contentEnd, for: NSRange(location: offset, length: 0))
            if contentEnd < end { starts.append(end) }
            offset = end
        }
        cachedLineStarts = starts
        return starts
    }

    func line(at offset: Int) -> Int {
        let starts = lineStarts
        var lower = 0
        var upper = starts.count
        while lower + 1 < upper {
            let middle = (lower + upper) / 2
            if starts[middle] <= offset { lower = middle }
            else { upper = middle }
        }
        return lower + 1
    }

    func toggleBreakpoint(on line: Int) {
        guard allowsBreakpointChanges, lineStarts.indices.contains(line - 1) else { return }
        if breakpoints.remove(line) == nil { breakpoints.insert(line) }
        gutter?.needsDisplay = true
        onBreakpointsChange?()
    }

    func revealExecutionLine(_ line: Int?) {
        executionLine = line
        gutter?.needsDisplay = true
        if let line, lineStarts.indices.contains(line - 1) {
            let range = NSRange(location: lineStarts[line - 1], length: 0)
            textView.scrollRangeToVisible(range)
        }
    }

    func fragment(forLine line: Int) -> NSTextLayoutFragment? {
        guard lineStarts.indices.contains(line - 1),
              let manager = textView.textLayoutManager,
              let content = manager.textContentManager,
              let location = content.location(content.documentRange.location, offsetBy: lineStarts[line - 1]) else {
            return nil
        }
        return manager.textLayoutFragment(for: location)
    }

    func save(to destination: URL) throws {
        try textView.string.write(to: destination, atomically: true, encoding: .utf8)
        url = destination.standardizedFileURL
        isDirty = false
        updateLabel()
    }

    func textView(_ textView: NSTextView, shouldChangeTextInRanges ranges: [NSValue],
                  replacementStrings: [String]?) -> Bool {
        guard !breakpoints.isEmpty, let replacementStrings else { return true }
        let starts = lineStarts
        var offsets = breakpoints.map { starts[$0 - 1] }
        let edits = zip(ranges, replacementStrings).sorted { $0.0.rangeValue.location > $1.0.rangeValue.location }
        for (value, replacement) in edits {
            let range = value.rangeValue
            let newLength = (replacement as NSString).length
            offsets = offsets.compactMap { offset in
                if offset < range.location { return offset }
                if offset >= NSMaxRange(range) { return offset + newLength - range.length }
                if newLength > 0 { return range.location }
                return nil
            }
        }
        pendingBreakpointOffsets = offsets
        return true
    }

    func textDidChange(_ notification: Notification) {
        os_signpost(.event, log: performanceLog, name: "Editor Edit")
        hover?.close()
        cachedLineStarts = nil
        if let offsets = pendingBreakpointOffsets {
            breakpoints = Set(offsets.map { line(at: $0) })
            pendingBreakpointOffsets = nil
        } else if !breakpoints.isEmpty {
            breakpoints = breakpoints.filter { lineStarts.indices.contains($0 - 1) }
        }
        gutter?.needsDisplay = true
        if !isDirty {
            isDirty = true
            updateLabel()
        }
    }

    private func updateLabel() {
        item.label = (url?.lastPathComponent ?? name) + (isDirty ? " •" : "")
        item.toolTip = url?.path
        onLabelChange?()
    }
}

/// Shows the value of the variable under the pointer in a small popover.
private final class HoverInspector: NSResponder {
    typealias Lookup = (String, @escaping (String?) -> Void) -> Void

    private weak var textView: NSTextView?
    private let lookup: Lookup
    private let popover = NSPopover()
    private var word: NSRange?
    private var pending: DispatchWorkItem?

    init(textView: NSTextView, clip: NSClipView, lookup: @escaping Lookup) {
        self.textView = textView
        self.lookup = lookup
        super.init()
        popover.behavior = .applicationDefined
        popover.animates = false
        textView.addTrackingArea(NSTrackingArea(
            rect: .zero, options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow, .inVisibleRect],
            owner: self))
        NotificationCenter.default.addObserver(self, selector: #selector(close),
                                               name: NSView.boundsDidChangeNotification, object: clip)
    }

    required init?(coder: NSCoder) { nil }

    override func mouseMoved(with event: NSEvent) {
        guard let textView else { return }
        let found = identifier(at: textView.convert(event.locationInWindow, from: nil))
        if let found, found.range == word { return }
        close()
        guard let found else { return }
        word = found.range
        let work = DispatchWorkItem { [weak self] in
            self?.lookup(found.name) { text in
                guard let self, let text, self.word == found.range, let view = self.textView,
                      view.window != nil else { return }
                self.show(text, at: found.rect, in: view)
            }
        }
        pending = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35, execute: work)
    }

    override func mouseExited(with event: NSEvent) { close() }

    @objc func close() {
        pending?.cancel()
        pending = nil
        word = nil
        if popover.isShown { popover.close() }
    }

    private func rect(of range: NSRange, in view: NSTextView) -> NSRect? {
        guard let window = view.window else { return nil }
        let screen = view.firstRect(forCharacterRange: range, actualRange: nil)
        guard screen.height > 0 else { return nil }
        return view.convert(window.convertFromScreen(screen), from: nil)
    }

    /// The identifier under `point`; attribute names (after a dot) are not variables.
    private func identifier(at point: NSPoint) -> (name: String, range: NSRange, rect: NSRect)? {
        guard let textView else { return nil }
        let text = textView.string as NSString
        let near = textView.characterIndexForInsertion(at: point)
        func isWord(_ index: Int) -> Bool {
            let unit = text.character(at: index)
            guard let scalar = Unicode.Scalar(unit) else { return false }
            return unit == 95 || CharacterSet.alphanumerics.contains(scalar)
        }
        guard let hit = [near, near - 1].first(where: { index in
            index >= 0 && index < text.length && isWord(index)
                && rect(of: NSRange(location: index, length: 1), in: textView)?.contains(point) == true
        }) else { return nil }
        var start = hit, end = hit + 1
        while start > 0 && isWord(start - 1) { start -= 1 }
        while end < text.length && isWord(end) { end += 1 }
        let range = NSRange(location: start, length: end - start)
        let name = text.substring(with: range)
        guard name.first?.isNumber == false, start == 0 || text.character(at: start - 1) != 46,
              let frame = rect(of: range, in: textView) else { return nil }
        return (name, range, frame)
    }

    private func show(_ text: String, at rect: NSRect, in view: NSTextView) {
        let label = NSTextField(wrappingLabelWithString: text)
        label.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        label.isSelectable = false
        label.preferredMaxLayoutWidth = 560
        let size = label.sizeThatFits(NSSize(width: 560, height: 400))
        let content = NSView(frame: NSRect(x: 0, y: 0, width: size.width + 20, height: size.height + 14))
        label.frame = NSRect(x: 10, y: 7, width: size.width, height: size.height)
        content.addSubview(label)
        let controller = NSViewController()
        controller.view = content
        popover.contentViewController = controller
        popover.contentSize = content.frame.size
        popover.show(relativeTo: rect, of: view, preferredEdge: .maxY)
    }
}

/// Line numbers with breakpoint tags: click a line number to toggle its breakpoint.
private final class BreakpointGutter: NSRulerView {
    private weak var editor: EditorTab?

    init(editor: EditorTab, scroll: NSScrollView) {
        self.editor = editor
        super.init(scrollView: scroll, orientation: .verticalRuler)
        ruleThickness = 46
        clipsToBounds = true
        reservedThicknessForMarkers = 0
        clientView = editor.textView
        toolTip = "Click a line number to toggle a breakpoint"
        setAccessibilityLabel("Breakpoints")
        scroll.contentView.postsBoundsChangedNotifications = true
        NotificationCenter.default.addObserver(self, selector: #selector(scrolled),
                                               name: NSView.boundsDidChangeNotification, object: scroll.contentView)
    }

    required init(coder: NSCoder) { fatalError("init(coder:) is unavailable") }

    @objc private func scrolled() { needsDisplay = true }

    override func mouseDown(with event: NSEvent) {
        guard let editor, editor.allowsBreakpointChanges else { return }
        let text = editor.textView
        var point = text.convert(event.locationInWindow, from: nil)
        point.x = text.textContainerOrigin.x + 5
        let line = editor.line(at: text.characterIndexForInsertion(at: point))
        let contentY = point.y - text.textContainerOrigin.y
        guard let fragment = editor.fragment(forLine: line),
              fragment.layoutFragmentFrame.minY <= contentY,
              contentY < fragment.layoutFragmentFrame.maxY else { return }
        editor.toggleBreakpoint(on: line)
    }

    override func draw(_ dirtyRect: NSRect) {
        // Views no longer clip to their bounds by default (macOS 14), so stay inside the gutter.
        let rect = dirtyRect.intersection(bounds)
        guard !rect.isEmpty else { return }
        Theme.gutter.setFill()
        rect.fill()
        Theme.cardBorder.setFill()
        NSRect(x: bounds.maxX - 1, y: rect.minY, width: 1, height: rect.height).fill()
        drawHashMarksAndLabels(in: rect)
    }

    /// Arrow-shaped tag behind a line number (breakpoint or execution line).
    private func tag(at y: CGFloat, height: CGFloat) -> NSBezierPath {
        let rect = NSRect(x: 3, y: y - height / 2, width: bounds.width - 11, height: height)
        let path = NSBezierPath()
        let r: CGFloat = 3
        path.move(to: NSPoint(x: rect.minX + r, y: rect.minY))
        path.line(to: NSPoint(x: rect.maxX, y: rect.minY))
        path.line(to: NSPoint(x: rect.maxX + 5, y: rect.midY))
        path.line(to: NSPoint(x: rect.maxX, y: rect.maxY))
        path.line(to: NSPoint(x: rect.minX + r, y: rect.maxY))
        path.appendArc(withCenter: NSPoint(x: rect.minX + r, y: rect.maxY - r), radius: r, startAngle: 90, endAngle: 180)
        path.line(to: NSPoint(x: rect.minX, y: rect.minY + r))
        path.appendArc(withCenter: NSPoint(x: rect.minX + r, y: rect.minY + r), radius: r, startAngle: 180, endAngle: 270)
        path.close()
        return path
    }

    override func drawHashMarksAndLabels(in rect: NSRect) {
        guard let editor, let manager = editor.textView.textLayoutManager,
              let content = manager.textContentManager else { return }
        let text = editor.textView
        let visible = text.visibleRect
        let font = NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .regular)
        let start = manager.textViewportLayoutController.viewportRange?.location ?? content.documentRange.location
        manager.enumerateTextLayoutFragments(from: start, options: [.ensuresLayout]) { fragment in
            let frame = fragment.layoutFragmentFrame
            let top = text.textContainerOrigin.y + frame.minY
            if top > visible.maxY + 20 { return false }
            guard top + frame.height >= visible.minY - 20, let first = fragment.textLineFragments.first else { return true }
            let offset = content.offset(from: content.documentRange.location, to: fragment.rangeInElement.location)
            let line = editor.line(at: offset)
            let y = self.convert(NSPoint(x: 0, y: top + first.typographicBounds.midY), from: text).y
            guard rect.minY - 12 <= y, y <= rect.maxY + 12 else { return true }
            let height = max(14, min(first.typographicBounds.height, 18))
            let breakpoint = editor.breakpoints.contains(line)
            let current = editor.executionLine == line
            var color = Theme.gutterText
            if breakpoint || current {
                let path = self.tag(at: y, height: height)
                (breakpoint ? Theme.danger : Theme.amber).setFill()
                path.fill()
                if breakpoint && current {
                    path.lineWidth = 2
                    Theme.amber.setStroke()
                    path.stroke()
                }
                color = .white
            }
            let number = String(line) as NSString
            let attributes: [NSAttributedString.Key: Any] = [
                .font: breakpoint || current ? NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .bold) : font,
                .foregroundColor: color,
            ]
            let size = number.size(withAttributes: attributes)
            number.draw(at: NSPoint(x: self.bounds.width - 12 - size.width, y: y - size.height / 2),
                        withAttributes: attributes)
            return true
        }
    }
}

private enum PythonHighlighting {
    // TextKit calls the validator for individual laid-out paragraphs, so edits do
    // not rescan the document and offscreen paragraphs are styled when displayed.
    private static let tokens = try! NSRegularExpression(
        pattern: #"#[^\r\n]*|"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|\b(?:and|as|assert|async|await|break|case|class|continue|def|del|elif|else|except|False|finally|for|from|global|if|import|in|is|lambda|match|None|nonlocal|not|or|pass|raise|return|True|try|type|while|with|yield)\b|\b(?:\d+(?:\.\d*)?(?:[eE][+-]?\d+)?j?)\b"#
    )

    static func apply(_ manager: NSTextLayoutManager, _ fragment: NSTextLayoutFragment) {
        guard let paragraph = fragment.textElement as? NSTextParagraph,
              let content = manager.textContentManager,
              let start = paragraph.elementRange?.location else { return }
        let text = paragraph.attributedString.string as NSString
        // Extremely long generated lines should remain editable.
        let scanned = NSRange(location: 0, length: min(text.length, 16_384))
        manager.setRenderingAttributes([:], for: fragment.rangeInElement)
        tokens.enumerateMatches(in: text as String, range: scanned) { match, _, _ in
            guard let range = match?.range,
                  let first = content.location(start, offsetBy: range.location),
                  let last = content.location(start, offsetBy: NSMaxRange(range)),
                  let tokenRange = NSTextRange(location: first, end: last) else { return }
            let color: NSColor
            switch text.character(at: range.location) {
            case 35: color = Theme.comment
            case 34, 39: color = Theme.string
            case 48...57: color = Theme.number
            default: color = Theme.keyword
            }
            manager.setRenderingAttributes([.foregroundColor: color], for: tokenRange)
        }
    }
}
