"""Numeric data and artist descriptions for standard graphics commands."""

import re
from dataclasses import dataclass, field

import numpy as np

from .catalog import _integer


# PyKalkyl's own look: the line color order and the default colormap are deliberately distinct from other
# products. LINE_COLORS cycles through lines and markers; DEFAULT_COLORMAP is a perceptually ordered
# plum-to-cream map registered with Matplotlib under the name "kalkyl".
LINE_COLORS = ("#2a6fdb", "#e4572e", "#17a398", "#f3a712", "#7a4fbf", "#c6427a", "#4a5568")
DEFAULT_COLORMAP = "kalkyl"
_COLORMAP_STOPS = ("#1d1135", "#4b1d5e", "#8a2a6b", "#c9476a", "#ec7f5f", "#f9b97c", "#fdf0c4")


def ensure_colormap():
    """Register the default "kalkyl" colormap with Matplotlib once and return the colormap registry."""
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    if DEFAULT_COLORMAP not in colormaps:
        colormaps.register(LinearSegmentedColormap.from_list(DEFAULT_COLORMAP, _COLORMAP_STOPS, N=256))
    return colormaps


@dataclass
class Artist:
    method: str
    args: tuple
    options: dict = field(default_factory=dict)
    colormapped: bool = False
    visible: bool = True


def numeric(value, label="Plot data", *, complex_ok=False):
    data = np.asarray(value)
    if data.dtype.kind not in ("buifc" if complex_ok else "buif"):
        raise ValueError(f"{label} must be numeric" if complex_ok else f"{label} must be real")
    return data


def vector(value, label="Plot coordinates"):
    data = numeric(value, label)
    if data.ndim > 2 or data.ndim == 2 and 1 not in data.shape and data.shape != (0, 0):
        raise ValueError(f"{label} must be a scalar or vector")
    return data.astype(float, copy=True).reshape(-1)


def scalar(value, label, *, minimum=None, strict=False):
    data = numeric(value, label)
    if data.size != 1 or not np.isfinite(data.item()):
        raise ValueError(f"{label} must be a finite scalar")
    number = float(data.item())
    if minimum is not None and (number < minimum or strict and number == minimum):
        raise ValueError(f"{label} must be {'greater than' if strict else 'at least'} {minimum}")
    return number


def equal_vectors(*values):
    arrays = tuple(vector(value) for value in values)
    if any(a.size != arrays[0].size for a in arrays):
        raise ValueError("Plot vectors must have equal lengths")
    return arrays


def _columns(value):
    array = numeric(value, complex_ok=True)
    if array.ndim > 2:
        raise ValueError("Use real or complex vectors or matrices for line data")
    if array.ndim < 2 or 1 in array.shape or array.shape == (0, 0):
        return array.reshape(-1, 1)
    return array


def line_pairs(x_or_y, y=None):
    if y is None:
        for column in _columns(x_or_y).T:
            if np.iscomplexobj(column):
                yield vector(column.real), vector(column.imag)
            else:
                yield np.arange(1, column.size + 1, dtype=float), vector(column)
        return
    horizontal, vertical = _columns(x_or_y).real, _columns(y).real
    if horizontal.shape[1] == 1 and horizontal.shape[0] != vertical.shape[0]:
        if vertical.shape[1] == horizontal.shape[0] and vertical.shape[1] != 1:
            vertical = vertical.T
    if vertical.shape[1] == 1 and vertical.shape[0] != horizontal.shape[0]:
        if horizontal.shape[1] == vertical.shape[0] and horizontal.shape[1] != 1:
            horizontal = horizontal.T
    if (horizontal.shape[0] != vertical.shape[0]
            or horizontal.shape[1] != vertical.shape[1] and min(horizontal.shape[1], vertical.shape[1]) != 1):
        raise ValueError("Plot vectors must have equal lengths or compatible matrix dimensions")
    horizontal, vertical = np.broadcast_arrays(horizontal, vertical)
    for x, v in zip(horizontal.T, vertical.T):
        yield vector(x), vector(v)


_LINESTYLES = ("-", "--", ":", "-.", "none")
_MARKERS = "o+*.x_|sd^v><ph"
_COLOR_CODES = {
    "b": "#0000ff", "r": "#ff0000", "g": "#00ff00", "c": "#00ffff",
    "m": "#ff00ff", "y": "#ffff00", "k": "#000000", "w": "#ffffff",
}
_COLOR_NAMES = {"blue": "b", "red": "r", "green": "g", "cyan": "c",
                  "magenta": "m", "yellow": "y", "black": "k", "white": "w"}
_LINE_SPEC = re.compile(r"-\.|--|[-:]|[o+*.x_|sd\^v><phbgrcmykw]")


def color(value):
    """Resolve color names and validate RGB or standard color text."""
    from matplotlib.colors import to_rgba

    if isinstance(value, str):
        key = value.casefold()
        value = _COLOR_CODES.get(_COLOR_NAMES.get(key, key), value)
    return to_rgba(value)


def line_style(spec=None, **properties):
    result = {}
    if spec is not None:
        if not isinstance(spec, str):
            raise ValueError("LineSpec must be a string")
        tokens = _LINE_SPEC.findall(spec)
        if "".join(tokens) != spec:
            raise ValueError(f"Invalid LineSpec {spec!r}")
        for token in tokens:
            if token in _COLOR_CODES:
                key, value = "color", _COLOR_CODES[token]
            elif token in _LINESTYLES:
                key, value = "linestyle", token
            else:
                key, value = "marker", token
            if key in result:
                raise ValueError(f"LineSpec repeats {key}")
            result[key] = value
        if "marker" in result and "linestyle" not in result:
            result["linestyle"] = "none"
    for key, value in properties.items():
        if key == "Color":
            result["color"] = color(value)
        elif key == "LineWidth":
            result["linewidth"] = scalar(value, key, minimum=0, strict=True)
        elif key == "MarkerSize":
            result["markersize"] = scalar(value, key, minimum=0)
        elif key == "LineStyle" and value in _LINESTYLES:
            result["linestyle"] = value
        elif key == "Marker" and isinstance(value, str) and (value in tuple(_MARKERS) or value == "none"):
            result["marker"] = value
        elif key == "DisplayName" and isinstance(value, str):
            result["label"] = value
        else:
            raise ValueError(f"Unsupported line property or value: {key}")
    return result


def line_groups(x_or_y, y, extra, properties):
    args = [x_or_y, *(() if y is None else (y,)), *extra]
    if len(args) == 1 or len(args) == 2 and isinstance(args[1], str):
        style = line_style(args[1] if len(args) == 2 else None, **properties)
        return [(x, y, style) for x, y in line_pairs(args[0])]
    groups = []
    while args:
        if len(args) < 2 or isinstance(args[0], str) or isinstance(args[1], str):
            raise ValueError("Supply X, Y pairs with an optional LineSpec after each pair")
        x, v, *args = args
        spec = args.pop(0) if args and isinstance(args[0], str) else None
        style = line_style(spec, **properties)
        groups.extend((a, b, style) for a, b in line_pairs(x, v))
    return groups


def switched(state, current=False):
    if state is None:
        return not current
    if isinstance(state, str) and state.casefold() in ("on", "off"):
        return state.casefold() == "on"
    if isinstance(state, (bool, np.bool_)):
        return bool(state)
    raise ValueError("Use 'on', 'off' or a boolean")


def _scatter_style(size, c, filled, length, name):
    sizes = vector(size, "Marker size")
    if sizes.size not in (1, length) or np.any(~np.isfinite(sizes) | (sizes < 0)):
        raise ValueError("Marker sizes must be finite, nonnegative and scalar or one per point")
    if filled == "filled":
        filled = True
    if not isinstance(filled, (bool, np.bool_)):
        raise ValueError("filled must be true, false or 'filled'")
    if not isinstance(name, str):
        raise ValueError("DisplayName must be text")
    options = {"s": sizes[0] if sizes.size == 1 else sizes, "label": name or None}
    mapped = False
    if c is None or isinstance(c, str):
        if c is not None:
            options["color"] = color(c)
        if not filled:
            options["facecolors"] = "none"
            options["edgecolors"] = options.pop("color", LINE_COLORS[0])
    else:
        data = numeric(c, "Marker colors").astype(float, copy=True)
        if not np.isfinite(data).all():
            raise ValueError("Marker colors must be finite")
        if data.shape in ((1, 3), (length, 3)) or data.shape == (3,) and length != 3:
            if np.any((data < 0) | (data > 1)):
                raise ValueError("RGB colors must lie between zero and one")
            if filled:
                options["color"] = data.reshape(-1, 3)
            else:
                options.update(facecolors="none", edgecolors=data.reshape(-1, 3))
        elif data.size == length and (data.ndim == 1 or data.ndim == 2 and 1 in data.shape):
            options["c"] = data.ravel()
            mapped = True
        else:
            raise ValueError("Supply one RGB color, RGB rows or one color value per point")
    return options, mapped


def _surface_data(arguments):
    if len(arguments) not in (1, 3):
        raise ValueError("Supply Z or X, Y, Z")
    z = numeric(arguments[-1], "Z").astype(float, copy=True)
    if z.ndim != 2 or min(z.shape) < 2:
        raise ValueError("Z must be a matrix with at least two rows and two columns")
    if len(arguments) == 1:
        x, y = np.meshgrid(np.arange(1, z.shape[1] + 1), np.arange(1, z.shape[0] + 1))
    else:
        x, y = (numeric(a, name).astype(float, copy=True) for a, name in zip(arguments, ("X", "Y")))
        if x.shape != z.shape or y.shape != z.shape:
            if x.ndim > 2 or y.ndim > 2 or x.size != z.shape[1] or y.size != z.shape[0]:
                raise ValueError("X and Y must match Z or define its column and row coordinates")
            x, y = np.meshgrid(vector(x), vector(y))
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("X and Y coordinates must be finite")
    return x, y, z


def _grid_centers(value, length):
    centers = vector(value, "Image coordinates")
    if centers.size not in (2, length) or not centers.size or not np.isfinite(centers).all():
        raise ValueError("Use image coordinate endpoints or one center per pixel")
    if length == 1:
        if centers[0] != centers[-1]:
            raise ValueError("A single pixel requires a single coordinate")
        return centers[0] - 0.5, centers[0] + 0.5
    step = (centers[-1] - centers[0]) / (length - 1)
    if not step:
        raise ValueError("Image endpoints must be distinct")
    return centers[0] - step / 2, centers[-1] + step / 2


class PlotTypes:
    """Chart constructors bound by PlotStore to the current axes."""

    def scatter(self, x, y, s=36, c=None, filled=False, *, DisplayName=""):
        """Plot paired vectors with optional marker areas and colors.

        Example: scatter([1, 2, 3], [4, 2, 5], 48, 'blue', 'filled')
        """
        points = equal_vectors(x, y)
        options, mapped = _scatter_style(s, c, filled, points[0].size, DisplayName)
        self._add([Artist("scatter", points, options, mapped)])

    def scatter3(self, x, y, z, s=36, c=None, filled=False, *, DisplayName=""):
        """Plot spatial points with optional marker areas and colors.

        Example: scatter3([1, 2, 3], [0, 2, 0], [2, 5, 1], 48, 'blue', 'filled')
        """
        points = equal_vectors(x, y, z)
        options, mapped = _scatter_style(s, c, filled, points[0].size, DisplayName)
        self._add([Artist("scatter", points, options, mapped)], spatial=True)

    def plot3(self, x, y, z, LineSpec=None, **properties):
        """Plot three real vectors as a spatial line, with optional line styling.

        Example: t = linspace(0, 8, 120); plot3(cos(t), sin(t), t, '--b')
        """
        self._add([Artist("plot", equal_vectors(x, y, z), line_style(LineSpec, **properties))], spatial=True)

    def _bars(self, x_or_y, y, width, horizontal):
        pairs = list(line_pairs(x_or_y, y))
        proportion = scalar(width, "Bar width", minimum=0, strict=True)
        items = []
        for i, (x, data) in enumerate(pairs):
            ordered = np.sort(x)
            if not np.isfinite(x).all() or np.any(np.diff(ordered) == 0):
                raise ValueError("Bar positions must be finite and distinct")
            spacing = float(np.min(np.diff(ordered))) if x.size > 1 else 1.
            step = spacing * proportion / len(pairs)
            centered = x + step * (i - (len(pairs) - 1) / 2)
            name, dimension = ("barh", "height") if horizontal else ("bar", "width")
            items.append(Artist(name, (centered, data), {dimension: step}))
        self._add(items)

    def bar(self, x_or_y, y=None, *, width=0.8):
        """Draw vertical bars, grouping matrix columns at each position.

        Example: bar([1, 2, 3], [[3, 4], [2, 1], [5, 6]])
        """
        self._bars(x_or_y, y, width, False)

    def barh(self, x_or_y, y=None, *, width=0.8):
        """Draw horizontal bars, grouping matrix columns at each position.

        Example: barh([4, 2, 5])
        """
        self._bars(x_or_y, y, width, True)

    def histogram(self, data, bins="auto", *, Normalization="count"):
        """Plot a histogram with a bin count, explicit edges or automatic bins.

        Use count, probability, percentage, pdf, countdensity, cumcount or cdf.

        Example: histogram([1, 1, 2, 3, 5, 5], 4, Normalization='probability')
        """
        values = numeric(data).astype(float, copy=False).ravel()
        total = values.size
        values = values[np.isfinite(values)]
        if not isinstance(bins, str):
            given = numeric(bins, "Bins")
            bins = _integer(scalar(given, "Bin count"), 1, "Bin count") if given.size == 1 else vector(given)
            if isinstance(bins, np.ndarray) and (bins.size < 2 or not np.isfinite(bins).all()
                                                 or np.any(np.diff(bins) <= 0)):
                raise ValueError("Bin edges must be finite and strictly increasing")
        counts, edges = np.histogram(values, bins)
        if Normalization not in ("count", "probability", "percentage", "pdf", "countdensity", "cumcount", "cdf"):
            raise ValueError("Unsupported histogram normalization")
        if Normalization in ("cumcount", "cdf"):
            counts = counts.cumsum()
        if total and Normalization in ("probability", "percentage", "pdf", "cdf"):
            counts = counts / total
            if Normalization == "percentage":
                counts *= 100
        if Normalization in ("pdf", "countdensity"):
            counts = counts / np.diff(edges)
        self._add([Artist("stairs", (counts, edges), {"fill": True, "alpha": 0.8})])

    def stairs(self, x_or_y, y=None, LineSpec=None, **properties):
        """Draw a right-continuous stairstep plot from vectors or matrix columns.

        Example: stairs([0, 1, 3], [0, 2, 1], '--r')
        """
        if isinstance(y, str) and LineSpec is None:
            y, LineSpec = None, y
        style = line_style(LineSpec, **properties)
        self._add([Artist("step", (x, v), {"where": "post", **style}) for x, v in line_pairs(x_or_y, y)])

    def stem(self, x_or_y, y=None, *, filled=False):
        """Draw discrete samples as stems from zero, with optional filled markers.

        Example: stem([1, 2, 4], [0, 3, 2], filled=True)
        """
        if not isinstance(filled, (bool, np.bool_)):
            raise ValueError("filled must be a boolean")
        self._add([Artist("stem", (x, v), {"markerfmt": "C0o", "basefmt": "gray",
                                           "_filled": bool(filled)}) for x, v in line_pairs(x_or_y, y)])

    def errorbar(self, x_or_y, y_or_error, error=None, positive=None, LineSpec=None, **properties):
        """Plot symmetric or asymmetric vertical errors around data points.

        Use errorbar(y, e), errorbar(x, y, e), or errorbar(x, y, lo, hi).

        Example: errorbar([1, 2, 3], [4, 5, 3], [0.3, 0.4, 0.2], LineSpec='o-')
        """
        if error is None:
            v, lower = vector(x_or_y), vector(y_or_error, "Error sizes")
            x = np.arange(1, v.size + 1)
        else:
            x, v = equal_vectors(x_or_y, y_or_error)
            lower = vector(error, "Error sizes")
        upper = lower if positive is None else vector(positive, "Positive error sizes")
        if any(e.size not in (1, v.size) or np.any(e < 0) for e in (lower, upper)):
            raise ValueError("Supply nonnegative scalar or per-point error sizes")
        extent = np.broadcast_to(lower, v.shape) if positive is None else np.vstack(
            (np.broadcast_to(lower, v.shape), np.broadcast_to(upper, v.shape)))
        options = line_style(LineSpec, **properties)
        self._add([Artist("errorbar", (x, v), {"yerr": extent, "capsize": 3, **options})])

    def area(self, x_or_y, y=None, *, BaseValue=0):
        """Fill to a baseline for vectors or stack the columns of a matrix.

        Example: area([1, 2, 4], [[1, 2], [3, 1], [2, 1]])
        """
        base = scalar(BaseValue, "BaseValue")
        pairs = list(line_pairs(x_or_y, y))
        if pairs and any(not np.array_equal(pairs[0][0], x, equal_nan=True) for x, _ in pairs):
            raise ValueError("Stacked areas require common x coordinates")
        items = []
        for x, v in pairs:
            upper = base + v
            items.append(Artist("fill_between", (x, base, upper)))
            base = upper
        self._add(items)

    def surf(self, *coordinates):
        """Draw a colored 3-D surface from Z or from X, Y, Z.

        Example: surf(peaks(25))
        """
        self._add([Artist("plot_surface", _surface_data(coordinates), colormapped=True)], spatial=True)

    def mesh(self, *coordinates):
        """Draw a wireframe surface from Z or from X, Y, Z.

        Example: mesh(peaks(20))
        """
        self._add([Artist("plot_wireframe", _surface_data(coordinates), {"linewidth": 0.65})], spatial=True)

    def _contours(self, arguments, levels, filled):
        if len(arguments) in (2, 4) and levels is None:
            *arguments, levels = arguments
        opts = {}
        if levels is not None:
            if np.ndim(levels) == 0 or np.shape(levels) == (1, 1):
                opts["levels"] = _integer(scalar(levels, "Level count"), 1, "Level count")
            else:
                values = vector(levels, "Contour levels")
                if values.size == 2 and values[0] == values[1] and not filled:
                    values = values[:1]
                if (values.size < (2 if filled else 1) or not np.isfinite(values).all()
                        or np.any(np.diff(values) <= 0)):
                    raise ValueError("Contour levels must be finite and strictly increasing")
                opts["levels"] = values
        kind = "contourf" if filled else "contour"
        self._add([Artist(kind, _surface_data(arguments), opts, True)])

    def contour(self, *coordinates, levels=None):
        """Draw contour lines for Z or X, Y, Z with optional levels.

        Example: contour(peaks(25), levels=[-2, 0, 2])
        """
        self._contours(coordinates, levels, False)

    def contourf(self, *coordinates, levels=None):
        """Fill the bands between contour levels in a gridded surface.

        Example: contourf(peaks(25), 10)
        """
        self._contours(coordinates, levels, True)

    def imagesc(self, *coordinates, limits=None):
        """Display a matrix with scaled colors and optional pixel coordinates.

        Use imagesc(C), imagesc(C, limits), or imagesc(x, y, C).

        Example: imagesc([[0, 1], [2, 3]]); colorbar()
        """
        if len(coordinates) == 2 and limits is None:
            coordinates, limits = coordinates[:1], coordinates[1]
        if len(coordinates) not in (1, 3):
            raise ValueError("Supply C or x, y, C")
        data = numeric(coordinates[-1], "Image data").astype(float, copy=True)
        if data.ndim != 2 or not data.size:
            raise ValueError("Image data must be a nonempty matrix")
        rows, columns = data.shape
        x = (0.5, columns + 0.5) if len(coordinates) == 1 else _grid_centers(coordinates[0], columns)
        y = (0.5, rows + 0.5) if len(coordinates) == 1 else _grid_centers(coordinates[1], rows)
        options = {"origin": "upper", "extent": (*x, y[1], y[0]), "aspect": "auto", "interpolation": "nearest"}
        if limits is not None:
            bounds = vector(limits, "Color limits")
            if bounds.size != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                raise ValueError("Color limits must be two finite increasing values")
            options.update(vmin=bounds[0], vmax=bounds[1])
        self._add([Artist("imshow", (data,), options, True)])
