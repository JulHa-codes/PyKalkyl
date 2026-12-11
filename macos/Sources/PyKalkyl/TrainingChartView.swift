import AppKit

/// Live line chart for optimizer convergence and training curves (Optimizer Studio, Network Lab).
///
/// Several named series with PyKalkyl line colours, autoscaled axes with nice ticks, optional logarithmic
/// y axis, legend (click an entry to hide or show the series), axis labels, a best-point marker for one
/// series and a hover readout. Series with many more points than pixels are drawn min/max-decimated per
/// pixel column, so tens of thousands of points stay fast. Non-finite values and nil leave gaps.
final class TrainingChartView: NSView {
    enum BestMode { case minimum, maximum }

    private struct Series {
        let name: String
        var color: NSColor
        var dashed: Bool
        var width: CGFloat
        var hidden = false
        var xs: [Double] = []
        var ys: [Double] = []
        /// x never decreases (enables binary search for the readout).
        var sorted = true
    }

    private struct Extent {
        var x0 = Double.infinity, x1 = -Double.infinity
        var y0 = Double.infinity, y1 = -Double.infinity
        /// Smallest positive y (logarithmic axis).
        var positive = Double.infinity
    }

    var title = "" { didSet { needsDisplay = true } }
    var xLabel = "" { didSet { needsDisplay = true } }
    var yLabel = "" { didSet { needsDisplay = true } }
    var logY = false { didSet { extent = nil; needsDisplay = true } }
    /// Series whose best point is marked (minimum by default, e.g. validation loss).
    var bestSeries: String? { didSet { needsDisplay = true } }
    var bestMode = BestMode.minimum { didSet { needsDisplay = true } }
    var showsLegend = true { didSet { needsDisplay = true } }
    var emptyMessage = "Waiting for data…" { didSet { needsDisplay = true } }
    /// The x axis covers at least this range (e.g. 1…max epochs, so it does not rescale every epoch).
    var xRangeHint: ClosedRange<Double>? { didSet { needsDisplay = true } }
    /// Significant digits of tick labels and the readout.
    var valueDigits = 4 { didSet { needsDisplay = true } }

    private var series: [Series] = []
    private var extent: Extent?
    private var hover: CGPoint?
    private var legendHits: [(CGRect, Int)] = []
    private static let palette = KalkylPalette.colors

    override init(frame: NSRect) {
        super.init(frame: frame)
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
        setAccessibilityLabel("Chart")
    }

    required init?(coder: NSCoder) { nil }

    override var isFlipped: Bool { false }
    override var isOpaque: Bool { false }

    // MARK: Data

    var seriesNames: [String] { series.map(\.name) }

    /// Adds an empty series (no change when it exists, except colour and style).
    func addSeries(_ name: String, color: NSColor? = nil, dashed: Bool = false, width: CGFloat = 1.6) {
        if let index = series.firstIndex(where: { $0.name == name }) {
            if let color { series[index].color = color }
            series[index].dashed = dashed
            series[index].width = width
        } else {
            series.append(Series(name: name, color: color ?? Self.palette[series.count % Self.palette.count],
                                 dashed: dashed, width: width))
        }
        needsDisplay = true
    }

    /// Appends one point; the series is created on first use. nil or a non-finite y leaves a gap.
    func append(series name: String, x: Double, y: Double?) {
        if !series.contains(where: { $0.name == name }) { addSeries(name) }
        guard let index = series.firstIndex(where: { $0.name == name }), x.isFinite else { return }
        let value = y.flatMap { $0.isFinite ? $0 : nil } ?? .nan
        if let last = series[index].xs.last, x < last { series[index].sorted = false }
        series[index].xs.append(x)
        series[index].ys.append(value)
        if var current = extent, !series[index].hidden {
            include(x, value, in: &current)
            extent = current
        }
        updateAccessibility()
        needsDisplay = true
    }

    /// Appends one point to several series at the same x (one progress event).
    func append(_ values: [String: Double?], x: Double) {
        for (name, value) in values { append(series: name, x: x, y: value) }
    }

    /// Replaces the data of a series (created when missing).
    func setSeries(_ name: String, x: [Double], y: [Double?], color: NSColor? = nil, dashed: Bool = false) {
        addSeries(name, color: color, dashed: dashed)
        guard let index = series.firstIndex(where: { $0.name == name }) else { return }
        let count = min(x.count, y.count)
        series[index].xs = Array(x.prefix(count))
        series[index].ys = y.prefix(count).map { $0.flatMap { $0.isFinite ? $0 : nil } ?? .nan }
        series[index].sorted = zip(series[index].xs, series[index].xs.dropFirst()).allSatisfy { $0 <= $1 }
        extent = nil
        updateAccessibility()
        needsDisplay = true
    }

    func removeSeries(_ name: String) {
        series.removeAll { $0.name == name }
        extent = nil
        needsDisplay = true
    }

    /// Clears the chart; `keepSeries` keeps the series (names, colours) and removes only their points.
    func reset(keepSeries: Bool = false) {
        if keepSeries {
            for index in series.indices {
                series[index].xs.removeAll(keepingCapacity: true)
                series[index].ys.removeAll(keepingCapacity: true)
                series[index].sorted = true
            }
        } else {
            series.removeAll()
        }
        extent = nil
        hover = nil
        updateAccessibility()
        needsDisplay = true
    }

    func setHidden(_ hidden: Bool, series name: String) {
        guard let index = series.firstIndex(where: { $0.name == name }) else { return }
        series[index].hidden = hidden
        extent = nil
        needsDisplay = true
    }

    /// The stored points of a series (gaps as NaN).
    func points(of name: String) -> (x: [Double], y: [Double]) {
        guard let item = series.first(where: { $0.name == name }) else { return ([], []) }
        return (item.xs, item.ys)
    }

    /// Best point of a series by `bestMode`.
    func best(of name: String) -> (x: Double, y: Double)? {
        guard let item = series.first(where: { $0.name == name }) else { return nil }
        var result: (Double, Double)?
        for (x, y) in zip(item.xs, item.ys) where y.isFinite && (!logY || y > 0) {
            if let current = result, bestMode == .minimum ? y >= current.1 : y <= current.1 { continue }
            result = (x, y)
        }
        return result.map { (x: $0.0, y: $0.1) }
    }

    private func include(_ x: Double, _ y: Double, in extent: inout Extent) {
        extent.x0 = min(extent.x0, x)
        extent.x1 = max(extent.x1, x)
        guard y.isFinite else { return }
        extent.y0 = min(extent.y0, y)
        extent.y1 = max(extent.y1, y)
        if y > 0 { extent.positive = min(extent.positive, y) }
    }

    private func currentExtent() -> Extent {
        if let extent { return extent }
        var value = Extent()
        for item in series where !item.hidden {
            for (x, y) in zip(item.xs, item.ys) { include(x, y, in: &value) }
        }
        extent = value
        return value
    }

    private func updateAccessibility() {
        let parts = series.compactMap { item -> String? in
            guard let last = item.ys.last(where: { $0.isFinite }) else { return nil }
            return "\(item.name) \(StudioFormatting.number(last, digits: valueDigits))"
        }
        setAccessibilityLabel((title.isEmpty ? "Chart" : title) + (parts.isEmpty ? ", no data" : ": " + parts.joined(separator: ", ")))
    }

    // MARK: Interaction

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

    override func mouseDown(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        if let hit = legendHits.first(where: { $0.0.contains(point) }), series.indices.contains(hit.1) {
            series[hit.1].hidden.toggle()
            extent = nil
            needsDisplay = true
        } else {
            super.mouseDown(with: event)
        }
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        needsDisplay = true
    }

    // MARK: Scales

    private static func niceTicks(_ low: Double, _ high: Double, count: Int) -> [Double] {
        let span = high - low
        guard span > 0, span.isFinite else { return [low] }
        let raw = span / Double(max(count, 1))
        let magnitude = pow(10, floor(log10(raw)))
        let step = [1, 2, 2.5, 5, 10].map { $0 * magnitude }.first { $0 >= raw } ?? raw
        var values: [Double] = []
        var value = ceil(low / step - 1e-9) * step
        while value <= high + step * 1e-9 && values.count < 50 {
            values.append(abs(value) < step * 1e-9 ? 0 : value)
            value += step
        }
        return values
    }

    private static func logTicks(_ low: Double, _ high: Double) -> [Double] {
        let first = Int(floor(log10(low))), last = Int(ceil(log10(high)))
        let multipliers: [Double] = last - first <= 1 ? [1, 2, 5] : last - first <= 3 ? [1, 3] : [1]
        var values: [Double] = []
        for exponent in first...max(first, last) {
            for multiplier in multipliers {
                let value = multiplier * pow(10, Double(exponent))
                if value >= low * (1 - 1e-9) && value <= high * (1 + 1e-9) { values.append(value) }
            }
        }
        return values
    }

    // MARK: Drawing

    override func draw(_ dirtyRect: NSRect) {
        legendHits = []
        let font = NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .regular)
        let muted: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: Theme.muted]
        let titleAttributes: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 11.5, weight: .semibold),
                                                              .foregroundColor: NSColor.labelColor]
        let labelAttributes: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 10.5, weight: .medium),
                                                              .foregroundColor: Theme.muted]
        let left: CGFloat = yLabel.isEmpty ? 54 : 68
        let bottom: CGFloat = xLabel.isEmpty ? 26 : 40
        let top: CGFloat = title.isEmpty && !showsLegend ? 12 : 28
        let plot = CGRect(x: left, y: bottom, width: max(bounds.width - left - 14, 10),
                          height: max(bounds.height - bottom - top, 10))

        Theme.card.setFill()
        NSBezierPath(roundedRect: bounds, xRadius: 6, yRadius: 6).fill()
        if !title.isEmpty {
            (title as NSString).draw(at: CGPoint(x: plot.minX, y: plot.maxY + 7), withAttributes: titleAttributes)
        }
        drawAxisLabels(plot, attributes: labelAttributes)

        var range = currentExtent()
        let hasData = range.x0 <= range.x1 && (logY ? range.positive.isFinite : range.y0 <= range.y1)
        if let hint = xRangeHint {
            range.x0 = min(range.x0, hint.lowerBound)
            range.x1 = max(range.x1, hint.upperBound)
        }
        guard hasData else {
            Theme.cardBorder.setStroke()
            NSBezierPath(rect: plot).stroke()
            let text = emptyMessage as NSString
            let size = text.size(withAttributes: muted)
            text.draw(at: CGPoint(x: plot.midX - size.width / 2, y: plot.midY - size.height / 2), withAttributes: muted)
            drawLegend(plot)
            return
        }
        var x0 = range.x0, x1 = range.x1
        if x1 - x0 < 1e-12 { x0 -= 0.5; x1 += 0.5 }
        var low: Double, high: Double
        if logY {
            low = log10(range.positive)
            high = log10(max(range.y1, range.positive))
            if high - low < 1e-9 { low -= 0.5; high += 0.5 }
            let pad = (high - low) * 0.05
            low -= pad; high += pad
        } else {
            low = range.y0; high = range.y1
            if high - low < 1e-12 * max(abs(high), 1) { low -= max(abs(low) * 0.1, 0.5); high += max(abs(high) * 0.1, 0.5) }
            let pad = (high - low) * 0.06
            low -= pad; high += pad
        }
        func px(_ x: Double) -> CGFloat { plot.minX + CGFloat((x - x0) / (x1 - x0)) * plot.width }
        func py(_ y: Double) -> CGFloat? {
            let value = logY ? (y > 0 ? log10(y) : Double.nan) : y
            guard value.isFinite else { return nil }
            return plot.minY + CGFloat((value - low) / (high - low)) * plot.height
        }

        // Grid and ticks.
        let grid = NSBezierPath()
        grid.lineWidth = 0.5
        for tick in Self.niceTicks(x0, x1, count: max(Int(plot.width / 80), 2)) {
            let x = px(tick)
            grid.move(to: CGPoint(x: x, y: plot.minY))
            grid.line(to: CGPoint(x: x, y: plot.maxY))
            let text = StudioFormatting.number(tick, digits: valueDigits) as NSString
            let size = text.size(withAttributes: muted)
            text.draw(at: CGPoint(x: x - size.width / 2, y: plot.minY - size.height - 3), withAttributes: muted)
        }
        let yTicks = logY ? Self.logTicks(pow(10, low), pow(10, high))
            : Self.niceTicks(low, high, count: max(Int(plot.height / 42), 2))
        for tick in yTicks {
            guard let y = py(tick) else { continue }
            grid.move(to: CGPoint(x: plot.minX, y: y))
            grid.line(to: CGPoint(x: plot.maxX, y: y))
            let text = StudioFormatting.number(tick, digits: 3) as NSString
            let size = text.size(withAttributes: muted)
            text.draw(at: CGPoint(x: plot.minX - size.width - 5, y: y - size.height / 2), withAttributes: muted)
        }
        Theme.cardBorder.setStroke()
        grid.stroke()
        Theme.muted.withAlphaComponent(0.5).setStroke()
        NSBezierPath(rect: plot).stroke()

        // Series.
        NSGraphicsContext.saveGraphicsState()
        NSBezierPath(rect: plot.insetBy(dx: -1, dy: -1)).addClip()
        for item in series where !item.hidden && !item.xs.isEmpty {
            let path = linePath(item, plot: plot, px: px, py: py)
            path.lineWidth = item.width
            path.lineJoinStyle = .round
            path.lineCapStyle = .round
            if item.dashed { path.setLineDash([5, 3], count: 2, phase: 0) }
            item.color.setStroke()
            path.stroke()
            if item.xs.count == 1, let y = py(item.ys[0]) {
                item.color.setFill()
                NSBezierPath(ovalIn: CGRect(x: px(item.xs[0]) - 2.5, y: y - 2.5, width: 5, height: 5)).fill()
            }
        }
        drawBest(px: px, py: py, plot: plot, attributes: muted)
        NSGraphicsContext.restoreGraphicsState()

        drawLegend(plot)
        if let hover, plot.contains(hover) {
            drawReadout(at: hover, plot: plot, x: x0 + Double((hover.x - plot.minX) / plot.width) * (x1 - x0), px: px, py: py)
        }
    }

    /// Polyline of a series; min/max per pixel column when there are many more points than pixels.
    private func linePath(_ item: Series, plot: CGRect, px: (Double) -> CGFloat, py: (Double) -> CGFloat?) -> NSBezierPath {
        let path = NSBezierPath()
        var pen = false
        if item.xs.count <= Int(plot.width * 2) {
            for (x, y) in zip(item.xs, item.ys) {
                guard let yp = py(y) else { pen = false; continue }
                let point = CGPoint(x: px(x), y: yp)
                if pen { path.line(to: point) } else { path.move(to: point) }
                pen = true
            }
            return path
        }
        var column = Int.min
        var first = CGFloat(0), last = CGFloat(0), lowest = CGFloat(0), highest = CGFloat(0)
        var count = 0, lowAt = 0, highAt = 0
        func flush() {
            guard count > 0 else { return }
            let x = CGFloat(column) + 0.5
            let points = lowAt <= highAt ? [first, lowest, highest, last] : [first, highest, lowest, last]
            for y in points {
                let point = CGPoint(x: x, y: y)
                if pen { path.line(to: point) } else { path.move(to: point) }
                pen = true
            }
            count = 0
        }
        for (x, y) in zip(item.xs, item.ys) {
            guard let yp = py(y) else { flush(); pen = false; continue }
            let current = Int(floor(px(x)))
            if current != column { flush(); column = current }
            if count == 0 {
                first = yp; lowest = yp; highest = yp
                lowAt = 0; highAt = 0
            } else {
                if yp < lowest { lowest = yp; lowAt = count }
                if yp > highest { highest = yp; highAt = count }
            }
            last = yp
            count += 1
        }
        flush()
        return path
    }

    private func drawAxisLabels(_ plot: CGRect, attributes: [NSAttributedString.Key: Any]) {
        if !xLabel.isEmpty {
            let text = xLabel as NSString
            let size = text.size(withAttributes: attributes)
            text.draw(at: CGPoint(x: plot.midX - size.width / 2, y: 6), withAttributes: attributes)
        }
        if !yLabel.isEmpty {
            let text = (logY ? yLabel + " (log)" : yLabel) as NSString
            let size = text.size(withAttributes: attributes)
            NSGraphicsContext.saveGraphicsState()
            let transform = NSAffineTransform()
            transform.translateX(by: 14, yBy: plot.midY - size.width / 2)
            transform.rotate(byDegrees: 90)
            transform.concat()
            // Rotated by +90°, so the text runs upwards from the bottom; draw it below the baseline.
            text.draw(at: CGPoint(x: 0, y: -size.height + 2), withAttributes: attributes)
            NSGraphicsContext.restoreGraphicsState()
        }
    }

    private func drawLegend(_ plot: CGRect) {
        guard showsLegend, series.count > 0 else { return }
        let font = NSFont.systemFont(ofSize: 10.5)
        var x = plot.maxX
        for (index, item) in series.enumerated().reversed() {
            let attributes: [NSAttributedString.Key: Any] = [
                .font: font, .foregroundColor: item.hidden ? NSColor.tertiaryLabelColor : NSColor.secondaryLabelColor,
            ]
            let text = item.name as NSString
            let size = text.size(withAttributes: attributes)
            let entryWidth = size.width + 22
            x -= entryWidth
            guard x > plot.minX + 80 || index == series.count - 1 else { break }
            let y = plot.maxY + 7
            let swatch = NSBezierPath()
            swatch.move(to: CGPoint(x: x, y: y + size.height / 2))
            swatch.line(to: CGPoint(x: x + 14, y: y + size.height / 2))
            swatch.lineWidth = 2.5
            if item.dashed { swatch.setLineDash([4, 2], count: 2, phase: 0) }
            (item.hidden ? item.color.withAlphaComponent(0.3) : item.color).setStroke()
            swatch.stroke()
            text.draw(at: CGPoint(x: x + 18, y: y), withAttributes: attributes)
            legendHits.append((CGRect(x: x - 2, y: y - 2, width: entryWidth, height: size.height + 4), index))
            x -= 10
        }
    }

    private func drawBest(px: (Double) -> CGFloat, py: (Double) -> CGFloat?, plot: CGRect,
                          attributes: [NSAttributedString.Key: Any]) {
        guard let name = bestSeries, let item = series.first(where: { $0.name == name }), !item.hidden,
              let best = best(of: name), let y = py(best.y) else { return }
        let center = CGPoint(x: px(best.x), y: y)
        let ring = NSBezierPath(ovalIn: CGRect(x: center.x - 5, y: center.y - 5, width: 10, height: 10))
        Theme.card.setFill()
        ring.fill()
        ring.lineWidth = 2
        item.color.setStroke()
        ring.stroke()
        let text = "best \(StudioFormatting.number(best.y, digits: valueDigits)) @ \(StudioFormatting.number(best.x, digits: 6))"
            as NSString
        let size = text.size(withAttributes: attributes)
        var origin = CGPoint(x: center.x + 8, y: center.y + 6)
        if origin.x + size.width > plot.maxX - 4 { origin.x = center.x - size.width - 8 }
        if origin.y + size.height > plot.maxY - 2 { origin.y = center.y - size.height - 6 }
        text.draw(at: origin, withAttributes: attributes)
    }

    private func nearestIndex(_ item: Series, to x: Double) -> Int? {
        guard !item.xs.isEmpty else { return nil }
        if item.sorted {
            var lower = 0, upper = item.xs.count - 1
            while upper - lower > 1 {
                let middle = (lower + upper) / 2
                if item.xs[middle] < x { lower = middle } else { upper = middle }
            }
            return abs(item.xs[lower] - x) <= abs(item.xs[upper] - x) ? lower : upper
        }
        return item.xs.indices.min { abs(item.xs[$0] - x) < abs(item.xs[$1] - x) }
    }

    private func drawReadout(at hover: CGPoint, plot: CGRect, x: Double, px: (Double) -> CGFloat, py: (Double) -> CGFloat?) {
        var lines: [(String, NSColor)] = []
        var cursorX: Double?
        for item in series where !item.hidden {
            guard let index = nearestIndex(item, to: x) else { continue }
            if cursorX == nil { cursorX = item.xs[index] }
            lines.append(("\(item.name)  \(StudioFormatting.number(item.ys[index], digits: valueDigits))", item.color))
            if let y = py(item.ys[index]) {
                item.color.setFill()
                NSBezierPath(ovalIn: CGRect(x: px(item.xs[index]) - 3, y: y - 3, width: 6, height: 6)).fill()
            }
        }
        guard let cursorX else { return }
        let cursor = NSBezierPath()
        cursor.move(to: CGPoint(x: px(cursorX), y: plot.minY))
        cursor.line(to: CGPoint(x: px(cursorX), y: plot.maxY))
        cursor.setLineDash([3, 3], count: 2, phase: 0)
        Theme.muted.setStroke()
        cursor.stroke()
        let font = NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .regular)
        let header = (xLabel.isEmpty ? "x" : xLabel) + "  " + StudioFormatting.number(cursorX, digits: 6)
        let text = NSMutableAttributedString(string: header, attributes: [
            .font: NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .semibold), .foregroundColor: NSColor.labelColor,
        ])
        for (line, color) in lines {
            text.append(NSAttributedString(string: "\n● ", attributes: [.font: font, .foregroundColor: color]))
            text.append(NSAttributedString(string: line, attributes: [.font: font, .foregroundColor: NSColor.labelColor]))
        }
        let size = text.boundingRect(with: CGSize(width: 320, height: 400), options: [.usesLineFragmentOrigin]).size
        var origin = CGPoint(x: hover.x + 12, y: plot.maxY - size.height - 14)
        if origin.x + size.width + 12 > plot.maxX { origin.x = hover.x - size.width - 22 }
        let box = CGRect(origin: origin, size: CGSize(width: ceil(size.width) + 12, height: ceil(size.height) + 8))
        Theme.card.withAlphaComponent(0.95).setFill()
        let shape = NSBezierPath(roundedRect: box, xRadius: 5, yRadius: 5)
        shape.fill()
        Theme.cardBorder.setStroke()
        shape.stroke()
        text.draw(with: box.insetBy(dx: 6, dy: 4), options: [.usesLineFragmentOrigin])
    }
}
