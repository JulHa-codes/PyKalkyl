import AppKit

/// PyKalkyl's own visual language ("Kalkyl Studio"): floating rounded cards on a tinted
/// window surface, a petrol accent, and category colours shared by the model editor.
enum Theme {
    /// Colour that follows the light/dark appearance.
    static func dynamic(light: NSColor, dark: NSColor) -> NSColor {
        NSColor(name: nil) { appearance in
            appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? dark : light
        }
    }

    static func rgb(_ hex: UInt32, alpha: CGFloat = 1) -> NSColor {
        NSColor(srgbRed: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
                blue: CGFloat(hex & 0xFF) / 255, alpha: alpha)
    }

    // MARK: Palette

    static let accent = dynamic(light: rgb(0x0B8A7E), dark: rgb(0x3FD2BE))
    static let accentSoft = dynamic(light: rgb(0x0B8A7E, alpha: 0.12), dark: rgb(0x3FD2BE, alpha: 0.16))
    static let amber = dynamic(light: rgb(0xD97A06), dark: rgb(0xFFB547))
    static let danger = dynamic(light: rgb(0xD63B4B), dark: rgb(0xFF6B78))
    static let success = dynamic(light: rgb(0x1E9E5A), dark: rgb(0x52D48A))

    /// Window surface behind the cards.
    static let canvas = dynamic(light: rgb(0xE9EDF1), dark: rgb(0x16191D))
    /// Card surface.
    static let card = dynamic(light: rgb(0xFFFFFF), dark: rgb(0x22262B))
    static let cardBorder = dynamic(light: rgb(0x000000, alpha: 0.07), dark: rgb(0xFFFFFF, alpha: 0.08))
    static let cardHeader = dynamic(light: rgb(0xF6F8FA), dark: rgb(0x272C32))
    /// Console ("terminal") surface.
    static let console = dynamic(light: rgb(0xF3F6F8), dark: rgb(0x111417))
    static let field = dynamic(light: rgb(0xFFFFFF), dark: rgb(0x1B1F23))
    static let gutter = dynamic(light: rgb(0xF6F8FA), dark: rgb(0x1E2226))
    static let gutterText = dynamic(light: rgb(0x8B96A3), dark: rgb(0x5E6873))
    static let muted = dynamic(light: rgb(0x5B6672), dark: rgb(0x9AA5B1))

    // MARK: Syntax

    static let keyword = dynamic(light: rgb(0xB0328F), dark: rgb(0xF27AD0))
    static let string = dynamic(light: rgb(0x2D8A4E), dark: rgb(0x8FD99E))
    static let number = dynamic(light: rgb(0xC0610B), dark: rgb(0xF5B26B))
    static let comment = dynamic(light: rgb(0x8A96A3), dark: rgb(0x6C7884))

    // MARK: Model editor

    static let modelBackground = dynamic(light: rgb(0xF4F6F9), dark: rgb(0x171A1E))
    static let modelGrid = dynamic(light: rgb(0x9AA7B5, alpha: 0.45), dark: rgb(0x5A6573, alpha: 0.45))
    static let blockFill = dynamic(light: rgb(0xFFFFFF), dark: rgb(0x262B31))
    static let blockStroke = dynamic(light: rgb(0x3A4450, alpha: 0.55), dark: rgb(0xC7D0DA, alpha: 0.45))
    static let wire = dynamic(light: rgb(0x3E4A57), dark: rgb(0xAEB9C5))

    /// Colour of a block library category; unknown categories get a stable colour from their name.
    static func category(_ name: String) -> NSColor {
        let key = name.lowercased()
        let table: [(String, UInt32, UInt32)] = [
            ("generator", 0x1E9E5A, 0x52D48A), ("source", 0x1E9E5A, 0x52D48A),
            ("sink", 0x7B4FD6, 0xA98BFF), ("scope", 0x7B4FD6, 0xA98BFF), ("output", 0x7B4FD6, 0xA98BFF),
            ("continuous", 0x2B6FD6, 0x6EA8FF), ("discrete", 0xD97A06, 0xFFB547),
            ("math", 0x0B8A7E, 0x3FD2BE), ("logic", 0xC2410C, 0xFF8A5B), ("bit", 0xC2410C, 0xFF8A5B),
            ("routing", 0x5B6672, 0xA3AFBB), ("signal", 0x5B6672, 0xA3AFBB), ("port", 0x5B6672, 0xA3AFBB),
            ("nonlinear", 0xD63B4B, 0xFF6B78), ("discontinu", 0xD63B4B, 0xFF6B78),
            ("lookup", 0xA16207, 0xF2C14E), ("table", 0xA16207, 0xF2C14E),
            ("chart", 0xB0328F, 0xF27AD0), ("state", 0xB0328F, 0xF27AD0),
            ("submodel", 0x2B6FD6, 0x6EA8FF), ("subsystem", 0x2B6FD6, 0x6EA8FF), ("structure", 0x2B6FD6, 0x6EA8FF),
            ("fmu", 0x0E7490, 0x5CC8E0), ("code", 0x0E7490, 0x5CC8E0), ("user", 0x0E7490, 0x5CC8E0),
            ("arithmetic", 0x0B8A7E, 0x3FD2BE), ("comparison", 0xC2410C, 0xFF8A5B), ("wiring", 0x5B6672, 0xA3AFBB),
            ("hierarchy", 0x2B6FD6, 0x6EA8FF), ("utilit", 0x0E7490, 0x5CC8E0),
        ]
        if let match = table.first(where: { key.contains($0.0) }) {
            return dynamic(light: rgb(match.1), dark: rgb(match.2))
        }
        let fallback: [(UInt32, UInt32)] = [(0x2B6FD6, 0x6EA8FF), (0x0B8A7E, 0x3FD2BE), (0x7B4FD6, 0xA98BFF),
                                            (0xD97A06, 0xFFB547), (0xB0328F, 0xF27AD0), (0x0E7490, 0x5CC8E0)]
        let hash = key.unicodeScalars.reduce(0) { ($0 &* 31 &+ Int($1.value)) & 0xFFFF }
        let pick = fallback[hash % fallback.count]
        return dynamic(light: rgb(pick.0), dark: rgb(pick.1))
    }

    /// SF Symbol for a block library category.
    static func categorySymbol(_ name: String) -> String {
        let key = name.lowercased()
        let table: [(String, String)] = [
            ("generator", "waveform.path"), ("source", "waveform.path"), ("sink", "scope"), ("scope", "scope"),
            ("output", "tray.and.arrow.down"), ("continuous", "function"), ("discrete", "square.stack.3d.down.right"),
            ("math", "plus.forwardslash.minus"), ("logic", "switch.2"), ("bit", "switch.2"),
            ("routing", "arrow.triangle.branch"), ("signal", "arrow.triangle.branch"), ("port", "arrow.left.arrow.right"),
            ("nonlinear", "chart.line.flattrend.xyaxis"), ("discontinu", "chart.line.flattrend.xyaxis"),
            ("lookup", "tablecells"), ("table", "tablecells"), ("chart", "point.3.connected.trianglepath.dotted"),
            ("state", "point.3.connected.trianglepath.dotted"), ("submodel", "square.on.square"),
            ("subsystem", "square.on.square"), ("structure", "square.on.square"), ("fmu", "shippingbox"),
            ("code", "curlybraces"), ("user", "curlybraces"), ("arithmetic", "plus.forwardslash.minus"),
            ("comparison", "lessthan.circle"), ("wiring", "arrow.triangle.branch"), ("hierarchy", "square.on.square"),
            ("utilit", "wrench.and.screwdriver"),
        ]
        return table.first { key.contains($0.0) }?.1 ?? "square.grid.2x2"
    }

    // MARK: Building blocks

    /// Small uppercase pane caption with an icon.
    static func caption(_ title: String, symbol: String? = nil) -> NSStackView {
        let label = NSTextField(labelWithString: title.uppercased())
        label.font = .systemFont(ofSize: 10.5, weight: .bold)
        label.textColor = muted
        label.attributedStringValue = NSAttributedString(string: title.uppercased(), attributes: [
            .kern: 0.9, .font: NSFont.systemFont(ofSize: 10.5, weight: .bold), .foregroundColor: muted,
        ])
        var views: [NSView] = [label]
        if let symbol, let image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil) {
            let icon = NSImageView(image: image)
            icon.symbolConfiguration = .init(pointSize: 11, weight: .semibold)
            icon.contentTintColor = accent
            views.insert(icon, at: 0)
        }
        let stack = NSStackView(views: views)
        stack.orientation = .horizontal
        stack.spacing = 6
        stack.alignment = .centerY
        return stack
    }

    /// Borderless, tinted icon button used in card headers.
    static func iconButton(_ symbol: String, tip: String, target: AnyObject?, action: Selector?) -> NSButton {
        let image = NSImage(systemSymbolName: symbol, accessibilityDescription: tip) ?? NSImage()
        let button = NSButton(image: image, target: target, action: action)
        button.isBordered = false
        button.bezelStyle = .accessoryBarAction
        button.symbolConfiguration = .init(pointSize: 12, weight: .medium)
        button.contentTintColor = muted
        button.toolTip = tip
        button.setAccessibilityLabel(tip)
        return button
    }
}

/// View with a dynamic background colour (layer colours do not follow appearance changes by themselves).
class SurfaceView: NSView {
    var fill: NSColor? { didSet { needsDisplay = true } }
    var border: NSColor? { didSet { needsDisplay = true } }
    var radius: CGFloat = 0 { didSet { needsDisplay = true } }

    convenience init(fill: NSColor?, border: NSColor? = nil, radius: CGFloat = 0) {
        self.init(frame: .zero)
        self.fill = fill
        self.border = border
        self.radius = radius
    }

    override var wantsUpdateLayer: Bool { true }

    override func updateLayer() {
        wantsLayer = true
        guard let layer else { return }
        effectiveAppearance.performAsCurrentDrawingAppearance {
            layer.backgroundColor = fill?.cgColor
            layer.borderColor = border?.cgColor
        }
        layer.borderWidth = border == nil ? 0 : 1
        layer.cornerRadius = radius
        layer.cornerCurve = .continuous
        layer.masksToBounds = radius > 0
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        needsDisplay = true
    }
}

/// A rounded card with a caption header, optional trailing accessories and content.
final class CardView: NSView {
    let header = SurfaceView(fill: Theme.cardHeader)
    let body = NSView()
    private let surface = SurfaceView(fill: Theme.card, border: Theme.cardBorder, radius: 10)

    init(title: String, symbol: String?, accessories: [NSView] = [], content: NSView, inset: CGFloat = 0) {
        super.init(frame: .zero)
        let caption = Theme.caption(title, symbol: symbol)
        let buttons = NSStackView(views: accessories)
        buttons.spacing = 2
        let line = SurfaceView(fill: Theme.cardBorder)
        pin(surface, in: self, inset: inset)
        [header, line, body].forEach {
            surface.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        [caption, buttons].forEach {
            header.addSubview($0)
            $0.translatesAutoresizingMaskIntoConstraints = false
        }
        pin(content, in: body)
        NSLayoutConstraint.activate([
            header.topAnchor.constraint(equalTo: surface.topAnchor),
            header.leadingAnchor.constraint(equalTo: surface.leadingAnchor),
            header.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
            header.heightAnchor.constraint(equalToConstant: 30),
            caption.leadingAnchor.constraint(equalTo: header.leadingAnchor, constant: 12),
            caption.centerYAnchor.constraint(equalTo: header.centerYAnchor),
            buttons.trailingAnchor.constraint(equalTo: header.trailingAnchor, constant: -8),
            buttons.centerYAnchor.constraint(equalTo: header.centerYAnchor),
            buttons.leadingAnchor.constraint(greaterThanOrEqualTo: caption.trailingAnchor, constant: 8),
            line.topAnchor.constraint(equalTo: header.bottomAnchor),
            line.leadingAnchor.constraint(equalTo: surface.leadingAnchor),
            line.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
            line.heightAnchor.constraint(equalToConstant: 1),
            body.topAnchor.constraint(equalTo: line.bottomAnchor),
            body.leadingAnchor.constraint(equalTo: surface.leadingAnchor),
            body.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
            body.bottomAnchor.constraint(equalTo: surface.bottomAnchor),
        ])
    }

    required init?(coder: NSCoder) { nil }
}

/// Small rounded label ("badge") with a tinted background.
final class BadgeView: SurfaceView {
    let label = NSTextField(labelWithString: "")

    init(_ text: String, tint: NSColor) {
        super.init(frame: .zero)
        radius = 4
        fill = tint.withAlphaComponent(0.14)
        label.stringValue = text
        label.font = .monospacedSystemFont(ofSize: 9.5, weight: .semibold)
        label.textColor = tint
        label.lineBreakMode = .byTruncatingTail
        addSubview(label)
        label.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            label.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 5),
            label.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -5),
            label.topAnchor.constraint(equalTo: topAnchor, constant: 1.5),
            label.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -1.5),
        ])
        setContentHuggingPriority(.required, for: .horizontal)
    }

    required init?(coder: NSCoder) { nil }
}

/// Coloured status dot (Python ready, busy, stopped).
final class StatusDot: NSView {
    var color: NSColor = Theme.amber { didSet { needsDisplay = true } }
    var pulsing = false {
        didSet {
            guard pulsing != oldValue else { return }
            wantsLayer = true
            if pulsing {
                let pulse = CABasicAnimation(keyPath: "opacity")
                pulse.fromValue = 1
                pulse.toValue = 0.35
                pulse.duration = 0.7
                pulse.autoreverses = true
                pulse.repeatCount = .infinity
                layer?.add(pulse, forKey: "pulse")
            } else {
                layer?.removeAnimation(forKey: "pulse")
            }
        }
    }

    override var intrinsicContentSize: NSSize { NSSize(width: 8, height: 8) }

    override func draw(_ dirtyRect: NSRect) {
        let rect = bounds.insetBy(dx: (bounds.width - 8) / 2, dy: (bounds.height - 8) / 2)
        color.withAlphaComponent(0.25).setFill()
        NSBezierPath(ovalIn: rect.insetBy(dx: -2, dy: -2)).fill()
        color.setFill()
        NSBezierPath(ovalIn: rect).fill()
    }
}

/// Pill-shaped editor tabs (replaces the bezel tab view header).
final class EditorTabStrip: SurfaceView {
    struct Entry {
        let title: String
        let dirty: Bool
        let selected: Bool
        let tooltip: String
    }

    var onSelect: ((Int) -> Void)?
    var onClose: ((Int) -> Void)?
    private let stack = NSStackView()
    private let scroll = NSScrollView()

    override init(frame: NSRect) {
        super.init(frame: frame)
        fill = Theme.cardHeader
        stack.orientation = .horizontal
        stack.spacing = 4
        stack.edgeInsets = NSEdgeInsets(top: 4, left: 8, bottom: 4, right: 8)
        let document = FlippedView()
        document.addSubview(stack)
        stack.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: document.leadingAnchor),
            stack.topAnchor.constraint(equalTo: document.topAnchor),
            stack.bottomAnchor.constraint(equalTo: document.bottomAnchor),
            stack.trailingAnchor.constraint(equalTo: document.trailingAnchor),
        ])
        scroll.documentView = document
        scroll.drawsBackground = false
        scroll.hasHorizontalScroller = false
        scroll.hasVerticalScroller = false
        scroll.horizontalScrollElasticity = .allowed
        scroll.verticalScrollElasticity = .none
        pin(scroll, in: self)
        document.translatesAutoresizingMaskIntoConstraints = false
        document.topAnchor.constraint(equalTo: scroll.contentView.topAnchor).isActive = true
        document.leadingAnchor.constraint(equalTo: scroll.contentView.leadingAnchor).isActive = true
        document.heightAnchor.constraint(equalTo: scroll.contentView.heightAnchor).isActive = true
        heightAnchor.constraint(equalToConstant: 34).isActive = true
        setAccessibilityRole(.tabGroup)
        setAccessibilityLabel("Open scripts")
    }

    required init?(coder: NSCoder) { nil }

    func reload(_ entries: [Entry], closable: Bool) {
        stack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        for (index, entry) in entries.enumerated() {
            let pill = TabPill(entry: entry, closable: closable)
            pill.onSelect = { [weak self] in self?.onSelect?(index) }
            pill.onClose = { [weak self] in self?.onClose?(index) }
            stack.addArrangedSubview(pill)
        }
        layoutSubtreeIfNeeded()
        if let selected = stack.arrangedSubviews.first(where: { ($0 as? TabPill)?.selected == true }) {
            selected.scrollToVisible(selected.bounds)
        }
    }
}

private final class FlippedView: NSView {
    override var isFlipped: Bool { true }
}

private final class TabPill: SurfaceView {
    var onSelect: (() -> Void)?
    var onClose: (() -> Void)?
    let selected: Bool
    private let close: NSButton
    private let dot = NSTextField(labelWithString: "●")
    private let dirty: Bool
    private var hovering = false { didSet { updateAccessory() } }

    init(entry: EditorTabStrip.Entry, closable: Bool) {
        selected = entry.selected
        dirty = entry.dirty
        close = Theme.iconButton("xmark", tip: "Close tab", target: nil, action: nil)
        super.init(frame: .zero)
        radius = 7
        fill = selected ? Theme.card : .clear
        border = selected ? Theme.cardBorder : nil
        let icon = NSImageView(image: NSImage(systemSymbolName: "doc.plaintext", accessibilityDescription: nil)!)
        icon.symbolConfiguration = .init(pointSize: 10.5, weight: .medium)
        icon.contentTintColor = selected ? Theme.accent : Theme.muted
        let title = NSTextField(labelWithString: entry.title)
        title.font = .systemFont(ofSize: 11.5, weight: selected ? .semibold : .regular)
        title.textColor = selected ? .labelColor : Theme.muted
        title.lineBreakMode = .byTruncatingMiddle
        title.widthAnchor.constraint(lessThanOrEqualToConstant: 200).isActive = true
        dot.font = .systemFont(ofSize: 8)
        dot.textColor = Theme.amber
        close.symbolConfiguration = .init(pointSize: 8.5, weight: .bold)
        close.target = self
        close.action = #selector(closeClicked)
        close.isEnabled = closable
        let row = NSStackView(views: [icon, title, dot, close])
        row.orientation = .horizontal
        row.spacing = 5
        row.alignment = .centerY
        row.detachesHiddenViews = false
        addSubview(row)
        row.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            row.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 9),
            row.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -5),
            row.centerYAnchor.constraint(equalTo: centerYAnchor),
            heightAnchor.constraint(equalToConstant: 26),
            close.widthAnchor.constraint(equalToConstant: 14),
        ])
        toolTip = entry.tooltip
        setAccessibilityElement(true)
        setAccessibilityRole(.radioButton)
        setAccessibilityLabel(entry.title + (dirty ? ", edited" : ""))
        setAccessibilityValue(selected)
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseEnteredAndExited, .activeInActiveApp, .inVisibleRect],
                                       owner: self, userInfo: nil))
        updateAccessory()
    }

    required init?(coder: NSCoder) { nil }

    /// The unsaved dot gives way to the close button on hover and on the selected tab.
    private func updateAccessory() {
        let showClose = hovering || (selected && !dirty)
        close.isHidden = !showClose
        dot.isHidden = !dirty || showClose
        if !selected && hovering { fill = Theme.accentSoft }
        else if !selected { fill = .clear }
    }

    override func mouseEntered(with event: NSEvent) { hovering = true }
    override func mouseExited(with event: NSEvent) { hovering = false }

    override func mouseDown(with event: NSEvent) {
        onSelect?()
    }

    override func otherMouseUp(with event: NSEvent) { onClose?() }

    override func accessibilityPerformPress() -> Bool { onSelect?(); return true }

    @objc private func closeClicked() { onClose?() }
}

extension NSLayoutConstraint {
    func withPriority(_ priority: NSLayoutConstraint.Priority) -> NSLayoutConstraint {
        self.priority = priority
        return self
    }
}
