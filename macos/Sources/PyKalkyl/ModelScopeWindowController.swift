import AppKit

/// Shows simulated signals over time in a scope view.
final class ModelScopeWindowController: NSWindowController, NSWindowDelegate {
    private let chart = ModelScopeView()
    private let onClose: () -> Void

    init(title: String, onClose: @escaping () -> Void) {
        self.onClose = onClose
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 640, height: 400),
            styleMask: [.titled, .closable, .resizable, .miniaturizable],
            backing: .buffered, defer: false
        )
        window.title = title
        window.minSize = NSSize(width: 320, height: 200)
        window.tabbingMode = .disallowed
        window.contentView = chart
        super.init(window: window)
        window.delegate = self
        window.center()
        window.setFrameOrigin(NSPoint(x: window.frame.minX + .random(in: -60...60),
                                      y: window.frame.minY + .random(in: -60...60)))
    }

    required init?(coder: NSCoder) { nil }

    func show(time: [Double?], series: [(name: String, values: [Double?])]) {
        chart.time = time
        chart.series = series
        chart.needsDisplay = true
        showWindow(nil)
    }

    func windowWillClose(_ notification: Notification) { onClose() }
}

final class ModelScopeView: NSView {
    var time: [Double?] = []
    var series: [(name: String, values: [Double?])] = []
    private var hover: CGPoint?
    private static let colors: [NSColor] = KalkylPalette.colors

    override var isFlipped: Bool { false }

    override func updateTrackingAreas() {
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: bounds, options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow,
                                                              .inVisibleRect], owner: self))
        super.updateTrackingAreas()
    }

    override func mouseMoved(with event: NSEvent) {
        hover = convert(event.locationInWindow, from: nil)
        needsDisplay = true
    }

    override func mouseExited(with event: NSEvent) {
        hover = nil
        needsDisplay = true
    }

    private func ticks(_ low: Double, _ high: Double, count: Int) -> [Double] {
        let span = high - low
        guard span > 0, span.isFinite else { return [low] }
        let raw = span / Double(max(count, 1))
        let magnitude = pow(10, floor(log10(raw)))
        let step = [1, 2, 5, 10].map { $0 * magnitude }.first { $0 >= raw } ?? raw
        var values: [Double] = []
        var value = ceil(low / step) * step
        while value <= high + step * 1e-9 {
            values.append(abs(value) < step * 1e-9 ? 0 : value)
            value += step
        }
        return values
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.textBackgroundColor.setFill()
        bounds.fill()
        let font = NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .regular)
        let labelAttributes: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: NSColor.secondaryLabelColor]
        let times = time.compactMap { $0 }
        guard let t0 = times.first, let t1 = times.last, !series.isEmpty else {
            ("No logged signals" as NSString).draw(at: CGPoint(x: 20, y: bounds.midY), withAttributes: labelAttributes)
            return
        }
        var low = Double.infinity, high = -Double.infinity
        for item in series {
            for case let value? in item.values where value.isFinite {
                low = min(low, value)
                high = max(high, value)
            }
        }
        if !low.isFinite { low = -1; high = 1 }
        if high - low < 1e-12 { low -= 1; high += 1 }
        let pad = (high - low) * 0.06
        low -= pad
        high += pad
        let x0 = t0, x1 = t1 > t0 ? t1 : t0 + 1
        let plot = CGRect(x: 58, y: 34, width: max(bounds.width - 58 - 16, 10), height: max(bounds.height - 34 - 16, 10))
        func px(_ t: Double) -> CGFloat { plot.minX + CGFloat((t - x0) / (x1 - x0)) * plot.width }
        func py(_ v: Double) -> CGFloat { plot.minY + CGFloat((v - low) / (high - low)) * plot.height }

        NSColor.controlBackgroundColor.setFill()
        plot.fill()
        NSColor.separatorColor.setStroke()
        for tick in ticks(x0, x1, count: max(Int(plot.width / 90), 2)) {
            let x = px(tick)
            let line = NSBezierPath()
            line.move(to: CGPoint(x: x, y: plot.minY))
            line.line(to: CGPoint(x: x, y: plot.maxY))
            line.lineWidth = 0.5
            line.stroke()
            let text = format(tick) as NSString
            let size = text.size(withAttributes: labelAttributes)
            text.draw(at: CGPoint(x: x - size.width / 2, y: plot.minY - size.height - 4), withAttributes: labelAttributes)
        }
        for tick in ticks(low, high, count: max(Int(plot.height / 50), 2)) {
            let y = py(tick)
            let line = NSBezierPath()
            line.move(to: CGPoint(x: plot.minX, y: y))
            line.line(to: CGPoint(x: plot.maxX, y: y))
            line.lineWidth = 0.5
            line.stroke()
            let text = format(tick) as NSString
            let size = text.size(withAttributes: labelAttributes)
            text.draw(at: CGPoint(x: plot.minX - size.width - 5, y: y - size.height / 2), withAttributes: labelAttributes)
        }
        NSColor.labelColor.withAlphaComponent(0.6).setStroke()
        NSBezierPath(rect: plot).stroke()

        NSGraphicsContext.saveGraphicsState()
        NSBezierPath(rect: plot).addClip()
        for (index, item) in series.enumerated() {
            let path = NSBezierPath()
            var drawing = false
            for (t, value) in zip(time, item.values) {
                guard let t, let value, value.isFinite else { drawing = false; continue }
                let point = CGPoint(x: px(t), y: py(value))
                if drawing { path.line(to: point) } else { path.move(to: point) }
                drawing = true
            }
            path.lineWidth = 1.5
            path.lineJoinStyle = .round
            Self.colors[index % Self.colors.count].setStroke()
            path.stroke()
        }
        NSGraphicsContext.restoreGraphicsState()

        // Legend.
        var legendY = plot.maxY - 16
        for (index, item) in series.enumerated() {
            let attributes: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 11),
                                                             .foregroundColor: NSColor.labelColor]
            let text = item.name as NSString
            let size = text.size(withAttributes: attributes)
            let x = plot.maxX - size.width - 30
            Self.colors[index % Self.colors.count].setFill()
            CGRect(x: x, y: legendY + size.height / 2 - 1, width: 16, height: 2.5).fill()
            text.draw(at: CGPoint(x: x + 20, y: legendY), withAttributes: attributes)
            legendY -= size.height + 2
        }

        // Readout at the pointer.
        if let hover, plot.contains(hover) {
            let t = x0 + Double((hover.x - plot.minX) / plot.width) * (x1 - x0)
            var nearest = 0
            var best = Double.infinity
            for (index, value) in time.enumerated() {
                guard let value else { continue }
                if abs(value - t) < best { best = abs(value - t); nearest = index }
            }
            guard let tn = time[nearest] else { return }
            let cursor = NSBezierPath()
            cursor.move(to: CGPoint(x: px(tn), y: plot.minY))
            cursor.line(to: CGPoint(x: px(tn), y: plot.maxY))
            cursor.setLineDash([3, 3], count: 2, phase: 0)
            NSColor.secondaryLabelColor.setStroke()
            cursor.stroke()
            var lines = ["t = \(format(tn))"]
            for item in series where item.values.indices.contains(nearest) {
                lines.append("\(item.name) = " + (item.values[nearest].map { format($0) } ?? "–"))
            }
            let text = lines.joined(separator: "\n") as NSString
            let attributes: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: NSColor.labelColor]
            let size = text.boundingRect(with: CGSize(width: 400, height: 400), options: [.usesLineFragmentOrigin],
                                         attributes: attributes).size
            var origin = CGPoint(x: hover.x + 10, y: plot.minY + 8)
            if origin.x + size.width + 8 > plot.maxX { origin.x = hover.x - size.width - 18 }
            let box = CGRect(origin: origin, size: CGSize(width: size.width + 8, height: size.height + 6))
            NSColor.windowBackgroundColor.withAlphaComponent(0.92).setFill()
            NSBezierPath(roundedRect: box, xRadius: 4, yRadius: 4).fill()
            text.draw(with: box.insetBy(dx: 4, dy: 3), options: [.usesLineFragmentOrigin], attributes: attributes)
        }
    }
}
