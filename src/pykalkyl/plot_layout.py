"""Axes configuration and subplot layout for session graphics."""

import numpy as np

from .catalog import _integer
from .plot_types import Artist, line_style, scalar, switched, vector


def _index(value, label):
    return _integer(scalar(value, label), 1, label)


def _limits(values, count):
    points = vector(values, "Axis limits")
    if points.size != count or not np.isfinite(points).all() or np.any(points[::2] >= points[1::2]):
        raise ValueError(f"Supply {count} finite axis limits in increasing pairs")
    return [tuple(pair) for pair in points.reshape(-1, 2)]


_LOCATIONS = {
    "north": "upper center", "south": "lower center", "east": "center right", "west": "center left",
    "northeast": "upper right", "northwest": "upper left", "southeast": "lower right",
    "southwest": "lower left", "best": "best",
}


class PlotLayout:
    """Subplot arrangement, labels, axes limits, and guide commands."""

    def subplot(self, rows, columns, position, option=None):
        """Select one numbered subplot in a fixed grid, counting across rows.

        Use 'replace' to clear the selected axes.

        Example: subplot(2, 1, 2); plot([3, 1, 2])
        """
        layout = _index(rows, "Rows"), _index(columns, "Columns")
        index = _index(position, "Subplot position")
        if index > layout[0] * layout[1] or option not in (None, "replace", "align"):
            raise ValueError("Choose a position within the subplot grid and optional 'replace' or 'align'")
        self._change_layout(layout, tiled=False)
        self._select_panel(index, replace=option == "replace")
        return index

    def tiledlayout(self, rows, columns):
        """Start a fresh fixed-size tiled layout in the current figure.

        Example: tiledlayout(1, 2); nexttile(); plot([1, 3, 2])
        """
        self._change_layout((_index(rows, "Rows"), _index(columns, "Columns")), tiled=True)

    def nexttile(self, position=None):
        """Select a numbered tile or the next unused tile in the current layout.

        Example: tiledlayout(1, 2); nexttile(2); scatter([1, 2], [2, 1])
        """
        figure = self._current()
        if not figure.tiled:
            raise ValueError("Create a tiledlayout before calling nexttile")
        count = figure.layout[0] * figure.layout[1]
        index = (next((i for i in range(1, count + 1) if i not in figure.panels), count + 1)
                 if position is None else _index(position, "Tile"))
        if index > count:
            raise ValueError("Tile lies outside the current layout or the layout is full")
        self._select_panel(index)
        return index

    def sgtitle(self, label):
        """Set a title across all axes in the current figure.

        Example: sgtitle('Comparison of two signals')
        """
        figure = self._current()
        value = str(label)
        if figure.heading != value:
            figure.heading = value
            self._changed(figure)

    def clf(self, figure=None):
        """Clear a figure while keeping its number and window.

        Example: figure(1); plot([1, 3]); clf(1)
        """
        number = self._active if figure is None else _index(figure, "Figure number")
        if number is not None:
            self._lookup(number)
            self._clear_figure(number)

    def grid(self, state=None):
        """Toggle axes grid lines or set them with 'on', 'off', or 'minor'.

        Example: grid('on')
        """
        axes = self._axes()
        if isinstance(state, str) and state.casefold() == "minor":
            axes.minor_grid = not axes.minor_grid
        else:
            axes.grid = switched(state, axes.grid)
            if not axes.grid:
                axes.minor_grid = False
        self._changed(self._current())

    def legend(self, *labels, Location="best"):
        """Show labels for the current axes, or use 'off' to hide the legend.

        Use literal labels or DisplayName set on chart series.

        Example: plot([3, 2, 4], DisplayName='Sample'); legend(Location='northeast')
        """
        if not isinstance(Location, str) or Location.casefold() not in _LOCATIONS:
            raise ValueError("Use 'best' or a cardinal legend Location")
        if len(labels) == 1 and isinstance(labels[0], (list, tuple, np.ndarray)):
            labels = tuple(labels[0])
        if any(not isinstance(item, str) for item in labels):
            raise ValueError("Legend labels must be text")
        axes = self._axes()
        axes.legend = None if labels == ("off",) else (() if labels == ("show",) else labels)
        axes.legend_location = _LOCATIONS[Location.casefold()]
        self._changed(self._current())

    def _dimension_limit(self, dim, limits):
        canvas = self._axes()
        if limits is None:
            return list(self._current_limits()[dim])
        if isinstance(limits, str):
            if limits == "auto":
                canvas.limits.pop(dim, None)
            elif limits == "manual":
                canvas.limits[dim] = self._current_limits()[dim]
            else:
                raise ValueError("Use 'auto', 'manual', or a pair of numeric limits")
        else:
            pair, = _limits(limits, 2)
            if dim < 2 and canvas.scales[dim] == "log" and pair[0] <= 0:
                raise ValueError("Logarithmic limits must be positive")
            canvas.limits[dim] = pair
        self._changed(self._current())

    def xlim(self, limits=None):
        """Set or query horizontal limits, with 'auto' and 'manual' modes.

        Example: xlim([0, 5])
        """
        return self._dimension_limit(0, limits)

    def ylim(self, limits=None):
        """Set or query vertical limits, with 'auto' and 'manual' modes.

        Example: ylim([-1, 1])
        """
        return self._dimension_limit(1, limits)

    def zlim(self, limits=None):
        """Set or query the depth-axis limits of a spatial plot.

        Example: surf(peaks(20)); zlim([-8, 10])
        """
        return self._dimension_limit(2, limits)

    def axis(self, mode=None):
        """Set limits, visibility or aspect ratio, or query current limits.

        Modes include auto, manual, tight, equal, square, image, normal, on and off.

        Example: plot([0, 1], [0, 1]); axis('equal')
        """
        canvas = self._axes()
        count = 3 if canvas.spatial else 2
        if mode is None:
            return [bound for pair in self._current_limits()[:count] for bound in pair]
        if not isinstance(mode, str):
            pairs = _limits(mode, count * 2)
            if any(scale == "log" and pair[0] <= 0 for scale, pair in zip(canvas.scales, pairs)):
                raise ValueError("Logarithmic limits must be positive")
            canvas.limits.update(enumerate(pairs))
        elif mode in ("on", "off"):
            canvas.visible = mode == "on"
        elif mode in ("equal", "image", "square", "normal"):
            canvas.aspect = None if mode == "normal" else mode
            if mode == "image":
                canvas.tight = True
                canvas.limits.clear()
        elif mode in ("auto", "tight"):
            canvas.limits.clear()
            canvas.tight = mode == "tight"
        elif mode == "manual":
            canvas.limits.update(enumerate(self._current_limits()[:count]))
        else:
            raise ValueError("Unknown axis mode")
        self._changed(self._current())

    def view(self, azimuth=None, elevation=None):
        """Set the spatial viewing angles in degrees, or use view(2) / view(3).

        Example: surf(peaks(20)); view(45, 30)
        """
        if azimuth is None and elevation is None:
            return list(self._axes().view or (-37.5, 30.))
        if elevation is None:
            value = scalar(azimuth, "View")
            if value not in (2, 3):
                raise ValueError("Supply view(2), view(3), or both angles")
            angles = (0., 90.) if value == 2 else (-37.5, 30.)
        else:
            angles = scalar(azimuth, "Azimuth"), scalar(elevation, "Elevation")
        self._axes().view = angles
        self._changed(self._current())

    def colormap(self, colors=None):
        """Set a named colormap or an N-by-3 RGB table, or query RGB samples.

        The default map is PyKalkyl's own plum-to-cream 'kalkyl'; colormap('default') restores it.

        Example: imagesc([[0, 1], [2, 3]]); colormap('turbo')
        """
        from .plot_types import DEFAULT_COLORMAP, ensure_colormap

        colormaps = ensure_colormap()
        canvas = self._axes()
        if colors is None:
            if isinstance(canvas.cmap, np.ndarray):
                return canvas.cmap.copy()
            return colormaps[canvas.cmap or DEFAULT_COLORMAP](np.linspace(0, 1, 256))[:, :3]
        if isinstance(colors, str) and colors.casefold() == "default":
            colors = None
        elif isinstance(colors, str):
            if colors not in colormaps:
                raise ValueError(f"Unknown colormap {colors!r}")
        else:
            from .plot_types import numeric

            colors = numeric(colors, "Colormap").astype(float, copy=True)
            if (colors.ndim != 2 or colors.shape[1] != 3 or not colors.shape[0]
                    or not np.all(np.isfinite(colors) & (colors >= 0) & (colors <= 1))):
                raise ValueError("Colormap must contain RGB rows between zero and one")
        canvas.cmap = colors
        self._changed(self._current())

    def colorbar(self, state="on"):
        """Show or hide the color scale for the last color-mapped artist.

        Example: imagesc([[1, 2], [3, 4]]); colorbar()
        """
        self._axes().colorbar = switched(state, False)
        self._changed(self._current())

    def _constant_lines(self, dim, value, spec, label, props):
        values = vector(value, "Reference positions")
        if not np.isfinite(values).all() or label is not None and not isinstance(label, str):
            raise ValueError("Reference positions must be finite and the optional label must be text")
        style = line_style(spec, **props)
        self._add([Artist(dim, (v,), {**style, "_text": label}) for v in values], overlay=True)

    def xline(self, x, LineSpec=None, label=None, **properties):
        """Add vertical reference lines to the active 2-D axes.

        Example: plot([1, 3, 2]); xline(2, '--r', 'Event')
        """
        self._constant_lines("axvline", x, LineSpec, label, properties)

    def yline(self, y, LineSpec=None, label=None, **properties):
        """Add horizontal reference lines to the active 2-D axes.

        Example: plot([1, 3, 2]); yline(2, ':k', 'Limit')
        """
        self._constant_lines("axhline", y, LineSpec, label, properties)
