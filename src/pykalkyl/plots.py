"""Figure state, screen-sized previews, and headless PNG rendering."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

import numpy as np

from .catalog import _integer
from .plot_edit import PlotEditing
from .plot_layout import PlotLayout
from .plot_types import PlotTypes, line_groups, scalar, switched


@dataclass
class _Series:
    x: np.ndarray
    y: np.ndarray
    finite: np.ndarray
    bounds: tuple[float, float, float, float] | None
    direction: int
    style: dict
    visible: bool = True


@dataclass
class _Axes:
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    zlabel: str = ""
    holding: bool = False
    items: list = field(default_factory=list)
    spatial: bool = False
    scales: tuple[str, str] = ("linear", "linear")
    limits: dict = field(default_factory=dict)
    grid: bool | None = None
    minor_grid: bool = False
    visible: bool = True
    tight: bool = False
    aspect: str | None = None
    legend: tuple | None = None
    legend_location: str = "best"
    colorbar: bool = False
    cmap: str | np.ndarray | None = None
    view: tuple | None = None
    ticks: dict = field(default_factory=dict)
    ticklabels: dict = field(default_factory=dict)
    tickangle: dict = field(default_factory=dict)
    box: bool = True


@dataclass
class _Figure:
    revision: int
    layout: tuple[int, int] = (1, 1)
    tiled: bool = False
    panel: int | None = 1
    panels: dict = field(default_factory=lambda: {1: _Axes()})
    heading: str = ""


def _series(x, y, style):
    finite = np.isfinite(x) & np.isfinite(y)
    bounds = None
    if finite.any():
        bounds = (
            float(np.min(x, where=finite, initial=np.inf)),
            float(np.max(x, where=finite, initial=-np.inf)),
            float(np.min(y, where=finite, initial=np.inf)),
            float(np.max(y, where=finite, initial=-np.inf)),
        )
    direction = 0
    if np.all(x[:-1] <= x[1:]):
        direction = 1
    elif np.all(x[:-1] >= x[1:]):
        direction = -1
    return _Series(x, y, finite, bounds, direction, style)


def _axis_limits(lo, hi):
    if lo != hi:
        return lo, hi
    padding = max(0.5, abs(lo) * 0.05)
    lower, upper = lo - padding, hi + padding
    return lower if isfinite(lower) else lo, upper if isfinite(upper) else hi


def _bounds(series):
    available = [line.bounds for line in series if line.bounds is not None]
    if not available:
        return 0.0, 1.0, 0.0, 1.0
    xmin, xmax, ymin, ymax = zip(*available)
    return (*_axis_limits(min(xmin), max(xmax)), *_axis_limits(min(ymin), max(ymax)))


def _visible(series, lo, hi):
    """Include adjacent endpoints so the renderer can clip intersecting segments."""
    x, y, finite = series.x, series.y, series.finite
    if series.bounds is None or hi < series.bounds[0] or lo > series.bounds[1]:
        return x[:0], y[:0], finite[:0]
    if lo <= series.bounds[0] and hi >= series.bounds[1]:
        return x, y, finite
    if series.direction:
        ascending = x[::series.direction]
        left = max(0, int(np.searchsorted(ascending, lo, side="left")) - 1)
        right = min(x.size, int(np.searchsorted(ascending, hi, side="right")) + 1)
        if series.direction == -1:
            left, right = x.size - right, x.size - left
        return x[left:right], y[left:right], finite[left:right]

    visible = finite & (x >= lo) & (x <= hi)
    intersects = finite[:-1] & finite[1:] & (
        ((x[:-1] <= hi) & (x[1:] >= lo)) | ((x[1:] <= hi) & (x[:-1] >= lo))
    )
    visible[:-1] |= intersects
    visible[1:] |= intersects
    return x, y, visible


def _extrema_offsets(x, y, width, lo, hi, direction):
    """Retain endpoints and extrema in drawing order within each bucket."""
    if direction:
        bounded = np.clip(x, lo, hi)
        span = hi - lo
        if not isfinite(span):
            bounded, lo, span = bounded * 0.5, lo * 0.5, hi * 0.5 - lo * 0.5
        pixels = np.minimum((((bounded - lo) / span) * width).astype(np.intp), width - 1)
        starts = np.r_[0, np.flatnonzero(pixels[1:] != pixels[:-1]) + 1]
    else:
        # Partition the traversal of a non-monotonic line, preserving its point order.
        starts = np.arange(width, dtype=np.intp) * len(x) // width
    ends = np.r_[starts[1:], len(x)]
    offsets = []
    for start, end in zip(starts, ends):
        values = y[start:end]
        offsets.extend(sorted({start, end - 1, start + int(values.argmin()), start + int(values.argmax())}))
    return np.asarray(offsets, dtype=np.intp)


def _preview(series, width, lo, hi):
    x, y, visible = _visible(series, lo, hi)
    indices = np.flatnonzero(visible)
    if not indices.size:
        return []
    if indices.size <= width * 4:
        offsets = np.arange(indices.size, dtype=np.intp)
    else:
        offsets = _extrema_offsets(x[indices], y[indices], width, lo, hi, series.direction)
        spare = (width * 4 - offsets.size) // 2
        if spare:
            distances = np.diff(indices)
            breaks = np.flatnonzero(distances > 1)
            if breaks.size > spare:
                longest = np.argpartition(distances[breaks], -spare)[-spare:]
                breaks = breaks[longest]
            offsets = np.unique(np.concatenate((offsets, breaks, breaks + 1)))
    selected = indices[offsets]
    gaps = np.diff(selected) > np.diff(offsets)
    points = np.column_stack((x[selected], y[selected])).tolist()
    output = [points[0]]
    for has_gap, point in zip(gaps, points[1:]):
        if has_gap:
            output.append(None)
        output.append(point)
    return output


def _views(views):
    """Validate per-panel view limits sent by the desktop."""
    if views is None:
        return {}
    if not isinstance(views, dict):
        raise ValueError("Views must map panel numbers to limits")
    result = {}
    for key, limits in views.items():
        panel = _integer(int(key), 1, "Panel")
        if not isinstance(limits, (list, tuple)) or len(limits) != 4:
            raise ValueError("Each view needs [xmin, xmax, ymin, ymax]")
        pairs = []
        for lo, hi in (limits[:2], limits[2:]):
            if lo is None or hi is None:
                pairs.append(None)
                continue
            lo, hi = scalar(lo, "View limit"), scalar(hi, "View limit")
            if lo >= hi:
                raise ValueError("View limits must increase")
            pairs.append((lo, hi))
        result[panel] = tuple(pairs)
    return result


class PlotStore(PlotTypes, PlotLayout, PlotEditing):
    """A session's independent collection of figures."""

    def __init__(self):
        self._figures = {}
        self._active = None
        self._next_id = 1
        self._revision = 0

    def commands(self):
        """Return commands bound to this session's figure collection."""
        functions = (
            self.figure, self.plot, self.hold, self.xlabel, self.ylabel, self.title, self.close, self.savefig,
            self.scatter, self.bar, self.barh, self.histogram, self.stairs, self.stem, self.errorbar, self.area,
            self.semilogx, self.semilogy, self.loglog, self.subplot, self.tiledlayout, self.nexttile,
            self.grid, self.legend, self.xlim, self.ylim, self.zlim, self.axis, self.clf, self.sgtitle,
            self.plot3, self.scatter3, self.surf, self.mesh, self.contour, self.contourf, self.imagesc,
            self.colorbar, self.colormap, self.zlabel, self.view, self.xline, self.yline, self.exportgraphics,
            self.xticks, self.yticks, self.xticklabels, self.yticklabels, self.xtickangle, self.ytickangle,
            self.box,
        )
        return {function.__name__: function for function in functions}

    def list_figures(self):
        """List open figures and their current revisions."""
        return [{"id": number, "revision": figure.revision} for number, figure in self._figures.items()]

    def figure(self, number=None):
        """Create a new figure or select a figure by its positive integer number.

        Example: figure(2)
        """
        number = self._next_id if number is None else _integer(number, 1, "Figure number")
        if number not in self._figures:
            self._revision += 1
            self._figures[number] = _Figure(self._revision)
            self._next_id = max(self._next_id, number + 1)
        self._active = number
        return number

    def _current(self):
        if self._active is None:
            self.figure()
        return self._figures[self._active]

    def _lookup(self, number):
        try:
            return self._figures[number]
        except KeyError:
            raise ValueError(f"Figure {number} is not open") from None

    def _changed(self, figure):
        self._revision += 1
        figure.revision = self._revision

    def _axes(self):
        figure = self._current()
        if figure.panel is None:
            self._select_panel(1)
        return figure.panels[figure.panel]

    def _select_panel(self, index, *, replace=False):
        figure = self._current()
        if index not in figure.panels or replace:
            figure.panels[index] = _Axes()
            self._changed(figure)
        figure.panel = index

    def _change_layout(self, dimensions, tiled):
        figure = self._current()
        if tiled or figure.tiled or figure.layout != dimensions:
            figure.panels.clear()
            figure.panel = None
            figure.layout = dimensions
            figure.tiled = tiled
            self._changed(figure)

    def _clear_figure(self, number):
        figure = _Figure(0)
        self._figures[number] = figure
        self._changed(figure)

    def _add(self, items, *, spatial=False, scales=None, overlay=False):
        figure = self._current()
        axes = self._axes()
        append = axes.holding or overlay
        if append and axes.items and axes.spatial != spatial:
            raise ValueError("Use separate axes for 2-D and 3-D graphics")
        if not append:
            axes.items.clear()
        axes.items.extend(items)
        axes.spatial = spatial
        if scales is not None or not append:
            axes.scales = scales or ("linear", "linear")
            for i, scale in enumerate(axes.scales):
                if scale == "log" and i in axes.limits and axes.limits[i][0] <= 0:
                    del axes.limits[i]
        self._changed(figure)

    def _plot(self, x_or_y, y, series, properties, scales=None):
        lines = [_series(x, v, style) for x, v, style in line_groups(x_or_y, y, series, properties)]
        if scales is not None and any(line.x.size for line in lines):
            if not any(np.any(line.finite & ((line.x > 0) if scales[0] == "log" else True)
                              & ((line.y > 0) if scales[1] == "log" else True)) for line in lines):
                raise ValueError("Logarithmic plots require a positive coordinate on each log axis")
        self._add(lines, scales=scales)

    def plot(self, x_or_y, y=None, *series, **properties):
        """Plot lines with one series per matrix column, optional LineSpec and styling.

        Use plot(y), plot(x, y), or repeated x/y pairs. Implicit indices begin
        at one. A complex y alone plots imaginary parts against real parts.

        Example: plot([1, 2, 3], [2, 5, 4], '--or', LineWidth=1.5)
        """
        self._plot(x_or_y, y, series, properties)

    def semilogx(self, x_or_y, y=None, *series, **properties):
        """Plot lines with a base-10 logarithmic horizontal axis.

        Example: semilogx([1, 10, 100], [0, 1, 2])
        """
        self._plot(x_or_y, y, series, properties, ("log", "linear"))

    def semilogy(self, x_or_y, y=None, *series, **properties):
        """Plot lines with a base-10 logarithmic vertical axis.

        Example: semilogy([0, 1, 2], [1, 10, 100])
        """
        self._plot(x_or_y, y, series, properties, ("linear", "log"))

    def loglog(self, x_or_y, y=None, *series, **properties):
        """Plot lines with two base-10 logarithmic axes.

        Example: loglog([1, 10, 100], [1, 100, 10000])
        """
        self._plot(x_or_y, y, series, properties, ("log", "log"))

    def hold(self, state=None):
        """Control whether the next plot adds a line. Call without arguments to toggle.

        Example: hold('on')
        """
        if state is None:
            axes = self._axes()
            axes.holding = not axes.holding
        else:
            value = switched(state)
            self._axes().holding = value

    def _label(self, attribute, label):
        text = str(label)
        axes = self._axes()
        if getattr(axes, attribute) != text:
            setattr(axes, attribute, text)
            self._changed(self._current())

    def xlabel(self, label):
        """Set the current figure's horizontal axis label.

        Example: xlabel('Time (s)')
        """
        self._label("xlabel", label)

    def ylabel(self, label):
        """Set the current figure's vertical axis label.

        Example: ylabel('Amplitude')
        """
        self._label("ylabel", label)

    def title(self, label):
        """Set the current figure's title.

        Example: title('Signal')
        """
        self._label("title", label)

    def zlabel(self, label):
        """Set the current spatial axes' depth label.

        Example: surf(peaks(20)); zlabel('Height')
        """
        self._label("zlabel", label)

    def close(self, figure=None):
        """Close the current figure, a numbered figure, or all figures with 'all'.

        Example: close(2)
        """
        if isinstance(figure, str) and figure.casefold() == "all":
            self._figures.clear()
            self._active = None
            return
        number = self._active if figure is None else _integer(figure, 1, "Figure number")
        self._figures.pop(number, None)
        if number == self._active:
            self._active = next(reversed(self._figures), None)

    @staticmethod
    def _native(figure):
        axes = figure.panels.get(1)
        return (axes is not None and figure.layout == (1, 1) and not figure.tiled and not figure.heading
                and axes.visible and not axes.spatial and axes.scales == ("linear", "linear")
                and not axes.minor_grid and not axes.tight and axes.aspect is None and axes.legend is None
                and not axes.colorbar and axes.cmap is None and axes.box and not axes.ticks
                and not axes.ticklabels and not axes.tickangle
                and all(isinstance(line, _Series) and not line.style and line.visible for line in axes.items))

    @staticmethod
    def _native_limits(axes):
        lo, hi, ymin, ymax = _bounds(axes.items)
        return tuple(axes.limits.get(i, pair) for i, pair in enumerate(((lo, hi), (ymin, ymax), (0., 1.))))

    def _current_limits(self):
        canvas = self._current()
        panel = self._axes()
        if self._native(canvas):
            return self._native_limits(panel)
        from .plot_render import render

        fig, axes = render(canvas, dpi=96)
        fig.canvas.draw()
        current = axes[canvas.panel]
        return (current.get_xlim(), current.get_ylim(),
                current.get_zlim() if panel.spatial else panel.limits.get(2, (0., 1.)))

    def preview(self, figure, width, xmin=None, xmax=None, height=None, views=None):
        """Return a JSON-safe, pixel-bounded view of a figure.

        views maps panel numbers to [xmin, xmax, ymin, ymax]; null entries keep
        the automatic limit. The result lists each axes' normalized position
        and limits so the desktop can map pointer positions to data values.
        """
        figure = _integer(figure, 1, "Figure number")
        canvas = self._lookup(figure)
        width = min(_integer(width, 1, "Pixel width"), 4096)
        views = _views(views)
        if not self._native(canvas):
            from .plot_render import raster_preview

            height = max(1, int(width * 0.63)) if height is None else _integer(height, 1, "Pixel height")
            return raster_preview(canvas, figure, width, height, xmin, xmax, views)
        panel = canvas.panels[1]
        (lo, hi), (ymin, ymax), _ = self._native_limits(panel)
        view = views.get(1, (None, None))
        if view[0] is not None:
            lo, hi = view[0]
        if view[1] is not None:
            ymin, ymax = view[1]
        lo = lo if xmin is None else scalar(xmin, "xmin")
        hi = hi if xmax is None else scalar(xmax, "xmax")
        if not isfinite(lo) or not isfinite(hi) or lo >= hi:
            raise ValueError("Plot limits must be finite with xmin below xmax")
        return {"figure": figure, "title": panel.title, "xlabel": panel.xlabel,
                "ylabel": panel.ylabel, "xmin": lo, "xmax": hi, "ymin": ymin, "ymax": ymax,
                "grid": True if panel.grid is None else panel.grid,
                "series": [_preview(line, width, lo, hi) for line in panel.items]}

    def savefig(self, filename, figure=None):
        """Save a figure as a PNG using the original plot data.

        Example: plot([1, 3, 2]); savefig('signal.png')
        """
        self._export(filename, figure, 150, None, {"png"})

    def exportgraphics(self, figure, filename, *, Resolution=150, BackgroundColor=None):
        """Export a numbered figure to PNG, PDF or SVG using the original data.

        Example: exportgraphics(figure(1), 'figure.svg')
        """
        return self._export(filename, figure, Resolution, BackgroundColor, {"png", "pdf", "svg"})

    def _export(self, filename, figure, resolution, background, formats):
        from matplotlib import rc_context
        from .plot_render import render
        from .plot_types import color

        number = self._active if figure is None else _integer(scalar(figure, "Figure"), 1, "Figure")
        canvas = self._lookup(number)
        dpi = scalar(resolution, "Resolution", minimum=0, strict=True)
        destination = Path(filename)
        if not destination.suffix:
            destination = destination.with_suffix(".png")
        suffix = destination.suffix[1:].casefold()
        if suffix not in formats:
            raise ValueError(f"Choose a supported output format: {', '.join(sorted(formats))}")
        transparent = isinstance(background, str) and background.casefold() == "none"
        face = "white" if background is None or transparent else color(background)
        with rc_context({"path.simplify": False, "axes.formatter.use_locale": False}):
            image, _ = render(canvas, dpi=dpi, background=face)
            image.savefig(destination, format=suffix, dpi=dpi, transparent=transparent, facecolor="none" if transparent else face)
