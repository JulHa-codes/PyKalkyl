import AppKit

/// Heat map for confusion and correlation matrices (Network Lab, Optimizer Studio).
///
/// Row and column labels, value annotations with automatic text contrast, the sequential "kalkyl" colormap
/// (the same stops as `plot_types.py`) or a diverging blue–neutral–orange map for −1…1, optional
/// row normalisation (confusion matrices: share of each true class), a colour bar and a hover readout.
final class MatrixHeatView: NSView {
    enum Scale {
        /// "kalkyl" plum-to-cream map from the minimum (or 0) to the maximum.
        case sequential
        /// Blue (−1) – neutral (0) – orange (+1), symmetric around zero; for correlations.
        case diverging
    }

    /// Values by row; NaN cells stay empty.
    private(set) var matrix: [[Double]] = []
    private(set) var rowLabels: [String] = []
    private(set) var columnLabels: [String] = []
    var rowTitle = "" { didSet { needsDisplay = true } }
    var columnTitle = "" { didSet { needsDisplay = true } }
    var scale = Scale.sequential { didSet { needsDisplay = true } }
    /// Shows each row divided by its sum (values and colours); the readout still gives the raw value.
    var normalizeRows = false { didSet { needsDisplay = true } }
    var showsValues = true { didSet { needsDisplay = true } }
    var showsColorBar = true { didSet { needsDisplay = true } }
    /// Significant digits of the annotations.
    var valueDigits = 3 { didSet { needsDisplay = true } }
    /// Fixed colour range; default: 0…max (sequential) or −max|v|…max|v| capped to −1…1 (diverging).
    var range: ClosedRange<Double>? { didSet { needsDisplay = true } }
    var emptyMessage = "No matrix yet" { didSet { needsDisplay = true } }
    /// Called with (row, column) under the pointer, or nil.
    var onHover: ((Int, Int)?) -> Void = { _ in }

    private var hoverCell: (Int, Int)?
    private var grid = CGRect.zero
    private var cellSize = CGSize.zero

    /// "kalkyl" colormap stops (plot_types._COLORMAP_STOPS).
    static let kalkylStops: [UInt32] = [0x1d1135, 0x4b1d5e, 0x8a2a6b, 0xc9476a, 0xec7f5f, 0xf9b97c, 0xfdf0c4]

    override init(frame: NSRect) {
        super.init(frame: frame)
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
        setAccessibilityLabel("Matrix")
    }

    required init?(coder: NSCoder) { nil }

    override var isFlipped: Bool { true }

    /// Sets the matrix; labels default to 1…n.
    func set(matrix: [[Double]], rowLabels: [String]? = nil, columnLabels: [String]? = nil) {
        let columns = matrix.map(\.count).max() ?? 0
        self.matrix = matrix.map { $0 + Array(repeating: .nan, count: columns - $0.count) }
        self.rowLabels = rowLabels ?? (0..<matrix.count).map { String($0 + 1) }
        self.columnLabels = columnLabels ?? (0..<columns).map { String($0 + 1) }
        hoverCell = nil
        setAccessibilityLabel("Matrix \(matrix.count) × \(columns)")
        needsDisplay = true
    }

    /// Sets a matrix from a JSON array of arrays (numbers or null).
    func set(json: Any?, rowLabels: [String]? = nil, columnLabels: [String]? = nil) {
        let rows = (json as? [Any] ?? []).map { row in (row as? [Any] ?? []).map { StudioFormatting.double($0) ?? .nan } }
        set(matrix: rows, rowLabels: rowLabels, columnLabels: columnLabels)
    }

    /// The displayed value of a cell (row-normalised when `normalizeRows`).
    func displayValue(row: Int, column: Int) -> Double {
        guard matrix.indices.contains(row), matrix[row].indices.contains(column) else { return .nan }
        let value = matrix[row][column]
        guard normalizeRows else { return value }
        let sum = matrix[row].filter(\.isFinite).reduce(0, +)
        return sum != 0 ? value / sum : .nan
    }

    // MARK: Colours

    private static func components(_ hex: UInt32) -> (CGFloat, CGFloat, CGFloat) {
        (CGFloat((hex >> 16) & 0xFF) / 255, CGFloat((hex >> 8) & 0xFF) / 255, CGFloat(hex & 0xFF) / 255)
    }

    private static func interpolate(_ stops: [UInt32], _ t: Double) -> (CGFloat, CGFloat, CGFloat) {
        let clamped = min(max(t.isFinite ? t : 0, 0), 1)
        let position = clamped * Double(stops.count - 1)
        let index = min(Int(position), stops.count - 2)
        let fraction = CGFloat(position - Double(index))
        let a = components(stops[index]), b = components(stops[index + 1])
        return (a.0 + (b.0 - a.0) * fraction, a.1 + (b.1 - a.1) * fraction, a.2 + (b.2 - a.2) * fraction)
    }

    /// Colour of the "kalkyl" map at t ∈ [0, 1].
    static func kalkylColor(_ t: Double) -> NSColor {
        let (r, g, b) = interpolate(kalkylStops, t)
        return NSColor(srgbRed: r, green: g, blue: b, alpha: 1)
    }

    /// Diverging colour at t ∈ [−1, 1]; the neutral middle follows the appearance.
    static func divergingColor(_ t: Double, dark: Bool) -> NSColor {
        let stops: [UInt32] = dark ? [0x6EA8FF, 0x2A2F35, 0xFF8A5B] : [0x2B6FD6, 0xF4F6F8, 0xE4572E]
        let (r, g, b) = interpolate(stops, (t + 1) / 2)
        return NSColor(srgbRed: r, green: g, blue: b, alpha: 1)
    }

    private var isDark: Bool { effectiveAppearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua }

    private func colorRange() -> ClosedRange<Double> {
        if let range { return range }
        let values = matrix.indices.flatMap { row in matrix[row].indices.map { displayValue(row: row, column: $0) } }
            .filter(\.isFinite)
        switch scale {
        case .diverging:
            let limit = values.map(abs).max() ?? 1
            let bound = limit <= 1 ? 1 : limit
            return -bound...bound
        case .sequential:
            let low = min(values.min() ?? 0, 0), high = values.max() ?? 1
            return low...(high > low ? high : low + 1)
        }
    }

    private func color(for value: Double, in range: ClosedRange<Double>) -> NSColor? {
        guard value.isFinite else { return nil }
        let span = range.upperBound - range.lowerBound
        switch scale {
        case .sequential:
            return Self.kalkylColor(span > 0 ? (value - range.lowerBound) / span : 0)
        case .diverging:
            let limit = max(abs(range.lowerBound), abs(range.upperBound))
            return Self.divergingColor(limit > 0 ? value / limit : 0, dark: isDark)
        }
    }

    private static func textColor(on fill: NSColor) -> NSColor {
        guard let rgb = fill.usingColorSpace(.sRGB) else { return .labelColor }
        func linear(_ c: CGFloat) -> CGFloat { c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4) }
        let luminance = 0.2126 * linear(rgb.redComponent) + 0.7152 * linear(rgb.greenComponent)
            + 0.0722 * linear(rgb.blueComponent)
        return luminance > 0.33 ? NSColor(white: 0.08, alpha: 1) : NSColor(white: 1, alpha: 0.96)
    }

    // MARK: Interaction

    override func updateTrackingAreas() {
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: bounds, options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow,
                                                              .inVisibleRect], owner: self))
        super.updateTrackingAreas()
    }

    override func mouseMoved(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        var cell: (Int, Int)?
        if grid.contains(point), cellSize.width > 0, cellSize.height > 0 {
            let row = Int((point.y - grid.minY) / cellSize.height), column = Int((point.x - grid.minX) / cellSize.width)
            if matrix.indices.contains(row), matrix[row].indices.contains(column) { cell = (row, column) }
        }
        if cell?.0 != hoverCell?.0 || cell?.1 != hoverCell?.1 {
            hoverCell = cell
            onHover(cell)
            needsDisplay = true
        }
    }

    override func mouseExited(with event: NSEvent) {
        hoverCell = nil
        onHover(nil)
        needsDisplay = true
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        needsDisplay = true
    }

    // MARK: Drawing

    override func draw(_ dirtyRect: NSRect) {
        Theme.card.setFill()
        NSBezierPath(roundedRect: bounds, xRadius: 6, yRadius: 6).fill()
        let labelFont = NSFont.systemFont(ofSize: 10.5)
        let labelAttributes: [NSAttributedString.Key: Any] = [.font: labelFont, .foregroundColor: NSColor.secondaryLabelColor]
        let titleAttributes: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 10.5, weight: .semibold),
                                                              .foregroundColor: Theme.muted]
        let rows = matrix.count, columns = matrix.first?.count ?? 0
        guard rows > 0, columns > 0 else {
            let text = emptyMessage as NSString
            let size = text.size(withAttributes: labelAttributes)
            text.draw(at: CGPoint(x: bounds.midX - size.width / 2, y: bounds.midY - size.height / 2),
                      withAttributes: labelAttributes)
            grid = .zero
            return
        }
        let rowLabelWidth = min(rowLabels.map { ($0 as NSString).size(withAttributes: labelAttributes).width }.max() ?? 0,
                                bounds.width * 0.3)
        let maxColumnLabel = columnLabels.map { ($0 as NSString).size(withAttributes: labelAttributes).width }.max() ?? 0
        let colorBarWidth: CGFloat = showsColorBar ? 58 : 0
        let leading = 10 + (rowTitle.isEmpty ? 0 : 18) + rowLabelWidth + 6
        let available = bounds.width - leading - 12 - colorBarWidth
        let estimatedCell = available / CGFloat(columns)
        let rotate = maxColumnLabel > estimatedCell - 4
        let columnLabelHeight = rotate ? min(maxColumnLabel, 90) * 0.75 + 8 : 16
        let top = 10 + (columnTitle.isEmpty ? 0 : 18) + columnLabelHeight
        let height = bounds.height - top - 12
        let side = max(min(available / CGFloat(columns), height / CGFloat(rows)), 4)
        cellSize = CGSize(width: side, height: side)
        grid = CGRect(x: leading, y: top, width: side * CGFloat(columns), height: side * CGFloat(rows))

        let range = colorRange()
        let valueFont = NSFont.monospacedDigitSystemFont(ofSize: min(max(side * 0.26, 8), 12), weight: .medium)
        for row in 0..<rows {
            for column in 0..<columns {
                let cell = CGRect(x: grid.minX + CGFloat(column) * side, y: grid.minY + CGFloat(row) * side,
                                  width: side, height: side)
                let value = displayValue(row: row, column: column)
                guard let fill = color(for: value, in: range) else {
                    Theme.cardBorder.setFill()
                    cell.insetBy(dx: 0.5, dy: 0.5).fill()
                    continue
                }
                fill.setFill()
                cell.insetBy(dx: 0.5, dy: 0.5).fill()
                if showsValues && side >= 22 {
                    let text = annotation(value) as NSString
                    let attributes: [NSAttributedString.Key: Any] = [.font: valueFont, .foregroundColor: Self.textColor(on: fill)]
                    let size = text.size(withAttributes: attributes)
                    if size.width < side - 2 {
                        text.draw(at: CGPoint(x: cell.midX - size.width / 2, y: cell.midY - size.height / 2),
                                  withAttributes: attributes)
                    }
                }
            }
        }
        // Frame around the cell under the pointer.
        if let (row, column) = hoverCell {
            let cell = CGRect(x: grid.minX + CGFloat(column) * side, y: grid.minY + CGFloat(row) * side, width: side, height: side)
            NSColor.labelColor.setStroke()
            let frame = NSBezierPath(rect: cell.insetBy(dx: 1, dy: 1))
            frame.lineWidth = 2
            frame.stroke()
        }

        // Labels.
        for (row, label) in rowLabels.enumerated() where row < rows {
            let text = label as NSString
            let size = text.size(withAttributes: labelAttributes)
            let rect = CGRect(x: grid.minX - 6 - min(size.width, rowLabelWidth), y: grid.minY + CGFloat(row) * side + (side - size.height) / 2,
                              width: min(size.width, rowLabelWidth), height: size.height)
            text.draw(with: rect, options: [.truncatesLastVisibleLine, .usesLineFragmentOrigin], attributes: labelAttributes)
        }
        for (column, label) in columnLabels.enumerated() where column < columns {
            let text = label as NSString
            let size = text.size(withAttributes: labelAttributes)
            let x = grid.minX + CGFloat(column) * side + side / 2
            if rotate {
                NSGraphicsContext.saveGraphicsState()
                let transform = NSAffineTransform()
                transform.translateX(by: x, yBy: grid.minY - 4)
                transform.rotate(byDegrees: -45)
                transform.concat()
                text.draw(at: CGPoint(x: 0, y: -size.height / 2), withAttributes: labelAttributes)
                NSGraphicsContext.restoreGraphicsState()
            } else {
                text.draw(at: CGPoint(x: x - size.width / 2, y: grid.minY - size.height - 3), withAttributes: labelAttributes)
            }
        }
        if !columnTitle.isEmpty {
            let text = columnTitle as NSString
            let size = text.size(withAttributes: titleAttributes)
            text.draw(at: CGPoint(x: grid.midX - size.width / 2, y: 8), withAttributes: titleAttributes)
        }
        if !rowTitle.isEmpty {
            let text = rowTitle as NSString
            let size = text.size(withAttributes: titleAttributes)
            NSGraphicsContext.saveGraphicsState()
            let transform = NSAffineTransform()
            transform.translateX(by: 10, yBy: grid.midY + size.width / 2)
            transform.rotate(byDegrees: -90)
            transform.concat()
            text.draw(at: .zero, withAttributes: titleAttributes)
            NSGraphicsContext.restoreGraphicsState()
        }
        if showsColorBar { drawColorBar(range: range, attributes: labelAttributes) }
        if let (row, column) = hoverCell { drawReadout(row: row, column: column) }
    }

    private func annotation(_ value: Double) -> String {
        if normalizeRows && scale == .sequential { return String(format: "%.0f%%", value * 100) }
        return StudioFormatting.number(value, digits: valueDigits)
    }

    private func drawColorBar(range: ClosedRange<Double>, attributes: [NSAttributedString.Key: Any]) {
        let bar = CGRect(x: grid.maxX + 14, y: grid.minY, width: 10, height: grid.height)
        let steps = max(Int(bar.height / 2), 2)
        for index in 0..<steps {
            let t = 1 - Double(index) / Double(steps - 1)
            let value = range.lowerBound + t * (range.upperBound - range.lowerBound)
            color(for: value, in: range)?.setFill()
            CGRect(x: bar.minX, y: bar.minY + CGFloat(index) * bar.height / CGFloat(steps), width: bar.width,
                   height: bar.height / CGFloat(steps) + 0.5).fill()
        }
        Theme.cardBorder.setStroke()
        NSBezierPath(rect: bar).stroke()
        let middle = (range.lowerBound + range.upperBound) / 2
        for (value, y) in [(range.upperBound, bar.minY), (middle, bar.midY), (range.lowerBound, bar.maxY)] {
            let text = (normalizeRows && scale == .sequential ? String(format: "%.0f%%", value * 100)
                        : StudioFormatting.number(value, digits: 3)) as NSString
            let size = text.size(withAttributes: attributes)
            text.draw(at: CGPoint(x: bar.maxX + 4, y: min(max(y - size.height / 2, bar.minY - 2), bar.maxY - size.height + 2)),
                      withAttributes: attributes)
        }
    }

    private func drawReadout(row: Int, column: Int) {
        let raw = matrix[row][column]
        var text = "\(rowTitle.isEmpty ? "row" : rowTitle) \(rowLabels[safe: row] ?? "") · "
            + "\(columnTitle.isEmpty ? "column" : columnTitle) \(columnLabels[safe: column] ?? "")\n"
            + StudioFormatting.number(raw, digits: 6)
        if normalizeRows { text += "  (" + StudioFormatting.percent(displayValue(row: row, column: column)) + " of row)" }
        let attributes: [NSAttributedString.Key: Any] = [.font: NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .regular),
                                                         .foregroundColor: NSColor.labelColor]
        let string = text as NSString
        let size = string.boundingRect(with: CGSize(width: 360, height: 200), options: [.usesLineFragmentOrigin],
                                       attributes: attributes).size
        let cell = CGRect(x: grid.minX + CGFloat(column) * cellSize.width, y: grid.minY + CGFloat(row) * cellSize.height,
                          width: cellSize.width, height: cellSize.height)
        var origin = CGPoint(x: cell.maxX + 6, y: cell.maxY + 4)
        if origin.x + size.width + 12 > bounds.maxX { origin.x = cell.minX - size.width - 18 }
        if origin.y + size.height + 8 > bounds.maxY { origin.y = cell.minY - size.height - 12 }
        origin.x = max(origin.x, 4)
        origin.y = max(origin.y, 4)
        let box = CGRect(origin: origin, size: CGSize(width: ceil(size.width) + 12, height: ceil(size.height) + 8))
        Theme.card.withAlphaComponent(0.96).setFill()
        let shape = NSBezierPath(roundedRect: box, xRadius: 5, yRadius: 5)
        shape.fill()
        Theme.cardBorder.setStroke()
        shape.stroke()
        string.draw(with: box.insetBy(dx: 6, dy: 4), options: [.usesLineFragmentOrigin], attributes: attributes)
    }
}
