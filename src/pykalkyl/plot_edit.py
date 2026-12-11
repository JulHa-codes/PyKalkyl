"""Tick commands and the figure inspection and editing used by the desktop plot tools."""

from math import isfinite, log10

import numpy as np

from .catalog import _integer
from .plot_types import Artist, color, scalar, switched, vector

_LOCATION_NAMES = {
    "upper center": "north", "lower center": "south", "center right": "east", "center left": "west",
    "upper right": "northeast", "upper left": "northwest", "lower right": "southeast",
    "lower left": "southwest", "best": "best",
}
_MATPLOTLIB_LINESTYLES = {"-": "-", "--": "--", ":": ":", "-.": "-.", "None": "none", "none": "none",
                          "": "none", " ": "none", "solid": "-", "dashed": "--", "dotted": ":", "dashdot": "-."}
_LINESTYLES = ("-", "--", ":", "-.", "none")
_MARKERS = ("none", "o", "+", "*", ".", "x", "_", "|", "s", "d", "^", "v", ">", "<", "p", "h")
_LINE_METHODS = {"plot", "step", "errorbar", "axvline", "axhline"}
_COLOR_METHODS = _LINE_METHODS | {"bar", "barh", "stairs", "fill_between", "scatter"}
_KIND = {"plot": "Line", "step": "Stair", "errorbar": "ErrorBar", "axvline": "ConstantLine",
         "axhline": "ConstantLine", "bar": "Bar", "barh": "Bar", "stairs": "Histogram",
         "fill_between": "Area", "scatter": "Scatter", "stem": "Stem", "plot_surface": "Surface",
         "plot_wireframe": "Surface", "contour": "Contour", "contourf": "Contour", "imshow": "Image"}


def _hex(value):
    from matplotlib.colors import to_hex

    try:
        return to_hex(value)
    except (TypeError, ValueError):
        return None


def _ticks(values, label):
    if isinstance(values, str):
        if values.casefold() != "auto":
            raise ValueError(f"{label} must be increasing numbers or 'auto'")
        return None
    points = vector(values, label)
    if not np.isfinite(points).all() or np.any(np.diff(points) <= 0):
        raise ValueError(f"{label} must be finite and strictly increasing")
    return tuple(float(v) for v in points)


def _labels(values, label):
    if isinstance(values, str):
        if values.casefold() == "auto":
            return None
        values = [values]
    labels = [str(v) for v in (values.tolist() if isinstance(values, np.ndarray) else values)]
    return tuple(labels)


class PlotEditing:
    """Tick commands plus inspection, editing and data tips for the plot tools."""

    # ------------------------------------------------------------------ tick commands

    def _tick_command(self, store, dim, value, label, parse):
        axes = self._axes()
        mapping = getattr(axes, store)
        if value is None:
            return list(mapping[dim]) if mapping.get(dim) is not None else self._tick_query(store, dim)
        parsed = parse(value, label)
        if parsed is None:
            mapping.pop(dim, None)
        else:
            mapping[dim] = parsed
        self._changed(self._current())

    def _tick_query(self, store, dim):
        from .plot_render import render

        canvas = self._current()
        fig, panels = render(canvas, dpi=72)
        fig.canvas.draw()
        axis = (panels[canvas.panel].xaxis, panels[canvas.panel].yaxis)[dim]
        if store == "ticks":
            low, high = sorted(axis.get_view_interval())
            return [float(v) for v in axis.get_ticklocs() if low - 1e-12 <= v <= high + 1e-12]
        if store == "ticklabels":
            return [label.get_text() for label in axis.get_ticklabels()]
        return 0.0

    def xticks(self, ticks=None):
        """Set or query x-axis tick positions; 'auto' restores automatic ticks.

        Example: plot([0, 1, 2, 3], [1, 3, 2, 4]); xticks([0, 1.5, 3])
        """
        return self._tick_command("ticks", 0, ticks, "X ticks", _ticks)

    def yticks(self, ticks=None):
        """Set or query y-axis tick positions; 'auto' restores automatic ticks.

        Example: plot([1, 3, 2]); yticks([1, 2, 3])
        """
        return self._tick_command("ticks", 1, ticks, "Y ticks", _ticks)

    def xticklabels(self, labels=None):
        """Set or query the text of the x-axis tick labels; 'auto' restores numbers.

        Example: bar([3, 5, 2]); xticks([1, 2, 3]); xticklabels(['A', 'B', 'C'])
        """
        return self._tick_command("ticklabels", 0, labels, "X tick labels", _labels)

    def yticklabels(self, labels=None):
        """Set or query the text of the y-axis tick labels; 'auto' restores numbers.

        Example: plot([1, 2, 3]); yticks([1, 2, 3]); yticklabels(['low', 'mid', 'high'])
        """
        return self._tick_command("ticklabels", 1, labels, "Y tick labels", _labels)

    def xtickangle(self, angle=None):
        """Set or query the rotation of the x-axis tick labels in degrees.

        Example: plot([1, 3, 2]); xtickangle(45)
        """
        return self._angle(0, angle)

    def ytickangle(self, angle=None):
        """Set or query the rotation of the y-axis tick labels in degrees.

        Example: plot([1, 3, 2]); ytickangle(90)
        """
        return self._angle(1, angle)

    def _angle(self, dim, angle):
        axes = self._axes()
        if angle is None:
            return axes.tickangle.get(dim, 0.0)
        axes.tickangle[dim] = scalar(angle, "Tick angle")
        self._changed(self._current())

    def box(self, state=None):
        """Show or hide the top and right axes outline with 'on', 'off' or toggle.

        Example: plot([1, 3, 2]); box('off')
        """
        axes = self._axes()
        axes.box = switched(state, axes.box)
        self._changed(self._current())

    # ------------------------------------------------------------------ inspection

    def figure_info(self, number):
        """Describe the axes and graphics objects of a figure for the Layers panel."""
        from .plot_render import render

        number = _integer(number, 1, "Figure number")
        canvas = self._lookup(number)
        fig, panels = render(canvas, dpi=72)
        fig.canvas.draw()
        result = {"figure": number, "heading": canvas.heading, "layout": list(canvas.layout),
                  "current": canvas.panel, "panels": []}
        for key, source in sorted(canvas.panels.items()):
            axes = panels[key]
            entry = {
                "panel": key, "title": source.title, "xlabel": source.xlabel, "ylabel": source.ylabel,
                "zlabel": source.zlabel, "spatial": source.spatial,
                "xscale": source.scales[0], "yscale": source.scales[1],
                "xlim": [float(v) for v in axes.get_xlim()], "ylim": [float(v) for v in axes.get_ylim()],
                "xlim_auto": 0 not in source.limits, "ylim_auto": 1 not in source.limits,
                "grid": bool(source.grid) if source.grid is not None else False,
                "minor_grid": source.minor_grid, "box": source.box, "visible": source.visible,
                "legend": source.legend is not None,
                "legend_location": _LOCATION_NAMES.get(source.legend_location, "best"),
                "colorbar": source.colorbar, "aspect": source.aspect or "normal",
                "xticks": list(source.ticks[0]) if 0 in source.ticks else None,
                "yticks": list(source.ticks[1]) if 1 in source.ticks else None,
                "xticklabels": list(source.ticklabels[0]) if 0 in source.ticklabels else None,
                "yticklabels": list(source.ticklabels[1]) if 1 in source.ticklabels else None,
                "xtickangle": source.tickangle.get(0, 0.0), "ytickangle": source.tickangle.get(1, 0.0),
                "view": list(source.view or (-37.5, 30.)) if source.spatial else None,
                "items": [],
            }
            if source.spatial:
                entry["zlim"] = [float(v) for v in axes.get_zlim()]
            handles = getattr(axes, "_pykalkyl_handles", [None] * len(source.items))
            for index, (item, handle) in enumerate(zip(source.items, handles)):
                entry["items"].append(self._item_info(index, item, handle, source.legend))
            result["panels"].append(entry)
        return result

    @staticmethod
    def _item_info(index, item, handle, legend):
        method = item.method if isinstance(item, Artist) else "plot"
        style = item.options if isinstance(item, Artist) else item.style
        name = style.get("label") or ""
        if legend and index < len(legend):
            name = name or legend[index]
        info = {"index": index, "kind": _KIND.get(method, method), "name": name, "visible": item.visible,
                "line": method in _LINE_METHODS, "colorable": method in _COLOR_METHODS and not getattr(item, "colormapped", False),
                "color": None, "linestyle": "-", "linewidth": 0.5, "marker": "none", "markersize": 6.0}
        if handle is None:
            explicit = style.get("color")
            info["color"] = _hex(explicit) if explicit is not None else None
            return info
        if isinstance(handle, list):
            handle = handle[0] if handle else None
            if handle is None:
                return info
        line = handle
        if hasattr(handle, "lines") and method == "errorbar":
            line = handle.lines[0]
        elif hasattr(handle, "markerline"):
            line = handle.markerline
        if hasattr(line, "get_linestyle") and hasattr(line, "get_marker"):
            info.update(color=_hex(line.get_color()), linestyle=_MATPLOTLIB_LINESTYLES.get(line.get_linestyle(), "-"),
                        linewidth=float(line.get_linewidth()), markersize=float(line.get_markersize()))
            marker = line.get_marker()
            info["marker"] = marker if marker in _MARKERS else "none"
        elif hasattr(handle, "patches") and handle.patches:
            info["color"] = _hex(handle.patches[0].get_facecolor())
        elif hasattr(handle, "get_facecolor"):
            colors = handle.get_facecolor()
            if len(colors) and not getattr(item, "colormapped", False):
                info["color"] = _hex(colors[0])
            if hasattr(handle, "get_edgecolor") and info["color"] in (None, "#000000"):
                edges = handle.get_edgecolor()
                if len(edges):
                    info["color"] = _hex(edges[0])
        return info

    # ------------------------------------------------------------------ editing

    def edit_figure(self, number, changes, panel=None, item=None):
        """Apply property changes from the plot tools to a figure, axes or graphics object."""
        number = _integer(number, 1, "Figure number")
        canvas = self._lookup(number)
        if not isinstance(changes, dict):
            raise ValueError("Changes must be an object of property values")
        changes = dict(changes)
        if "heading" in changes:
            canvas.heading = str(changes.pop("heading"))
        if changes:
            key = canvas.panel if panel is None else _integer(panel, 1, "Panel")
            if key not in canvas.panels:
                raise ValueError(f"Figure {number} has no axes {key}")
            axes = canvas.panels[key]
            if item is None:
                self._edit_axes(axes, changes)
            else:
                index = _integer(item, 0, "Item")
                if index >= len(axes.items):
                    raise ValueError(f"Axes {key} has no graphics object {index}")
                self._edit_item(axes.items[index], changes)
        self._changed(canvas)

    def _edit_axes(self, axes, changes):
        from .plot_layout import _LOCATIONS

        for key, value in changes.items():
            if key in ("title", "xlabel", "ylabel", "zlabel"):
                setattr(axes, key, str(value))
            elif key in ("xlim", "ylim", "zlim"):
                dim = "xyz".index(key[0])
                if value is None or value == "auto":
                    axes.limits.pop(dim, None)
                else:
                    lo, hi = (scalar(v, "Axis limit") for v in value)
                    if lo >= hi:
                        raise ValueError("Axis limits must increase")
                    if dim < 2 and axes.scales[dim] == "log" and lo <= 0:
                        raise ValueError("Logarithmic limits must be positive")
                    axes.limits[dim] = (lo, hi)
            elif key in ("xscale", "yscale"):
                if value not in ("linear", "log"):
                    raise ValueError("Axis scale must be 'linear' or 'log'")
                dim = "xy".index(key[0])
                scales = list(axes.scales)
                scales[dim] = value
                axes.scales = tuple(scales)
                if value == "log" and dim in axes.limits and axes.limits[dim][0] <= 0:
                    del axes.limits[dim]
            elif key in ("grid", "minor_grid", "box", "colorbar", "visible"):
                setattr(axes, key, bool(value))
                if key == "grid" and not value:
                    axes.minor_grid = False
            elif key == "legend":
                if value:
                    axes.legend = axes.legend if axes.legend is not None else ()
                else:
                    axes.legend = None
            elif key == "legend_location":
                if not isinstance(value, str) or value.casefold() not in _LOCATIONS:
                    raise ValueError("Unknown legend location")
                axes.legend_location = _LOCATIONS[value.casefold()]
            elif key in ("xticks", "yticks"):
                dim = "xy".index(key[0])
                parsed = _ticks("auto" if value is None else value, "Ticks")
                if parsed is None:
                    axes.ticks.pop(dim, None)
                else:
                    axes.ticks[dim] = parsed
            elif key in ("xticklabels", "yticklabels"):
                dim = "xy".index(key[0])
                parsed = _labels("auto" if value is None else value, "Tick labels")
                if parsed is None:
                    axes.ticklabels.pop(dim, None)
                else:
                    axes.ticklabels[dim] = parsed
            elif key in ("xtickangle", "ytickangle"):
                axes.tickangle["xy".index(key[0])] = scalar(value, "Tick angle")
            elif key == "aspect":
                if value not in ("normal", "equal", "square"):
                    raise ValueError("Aspect must be 'normal', 'equal' or 'square'")
                axes.aspect = None if value == "normal" else value
            elif key == "view":
                azimuth, elevation = (scalar(v, "View angle") for v in value)
                axes.view = (azimuth, max(-90., min(90., elevation)))
            elif key == "legend_labels":
                axes.legend = tuple(str(v) for v in value)
            else:
                raise ValueError(f"Unsupported axes property {key!r}")

    def _edit_item(self, item, changes):
        method = item.method if isinstance(item, Artist) else "plot"
        style = item.options if isinstance(item, Artist) else item.style
        for key, value in changes.items():
            if key == "Visible":
                item.visible = bool(value)
            elif key == "DisplayName":
                if value:
                    style["label"] = str(value)
                else:
                    style.pop("label", None)
            elif key == "Color":
                if getattr(item, "colormapped", False) or method not in _COLOR_METHODS:
                    raise ValueError("This graphics object takes its colors from the colormap")
                if value in (None, "auto"):
                    for name in ("color", "edgecolors", "facecolors"):
                        style.pop(name, None)
                    continue
                rgba = color(value)
                if method == "scatter":
                    if style.get("facecolors") == "none":
                        style["edgecolors"] = rgba
                    else:
                        style["color"] = rgba
                else:
                    style["color"] = rgba
            elif key in ("LineStyle", "LineWidth", "Marker", "MarkerSize"):
                if method not in _LINE_METHODS:
                    raise ValueError(f"{key} applies to line objects only")
                if key == "LineStyle":
                    if value not in _LINESTYLES:
                        raise ValueError("Unknown line style")
                    style["linestyle"] = value
                elif key == "Marker":
                    if value not in _MARKERS:
                        raise ValueError("Unknown marker")
                    style["marker"] = value
                elif key == "LineWidth":
                    style["linewidth"] = scalar(value, key, minimum=0, strict=True)
                else:
                    style["markersize"] = scalar(value, key, minimum=0, strict=True)
            else:
                raise ValueError(f"Unsupported object property {key!r}")

    # ------------------------------------------------------------------ data tips

    def datatip(self, number, panel, x, y, xscale, yscale, views=None):
        """Find the data point nearest to a pointer position in data coordinates.

        xscale and yscale give the size of one screen point in data units (in
        decades for logarithmic axes). Points farther than 24 screen points away
        are ignored.
        """
        number = _integer(number, 1, "Figure number")
        canvas = self._lookup(number)
        key = _integer(panel, 1, "Panel")
        axes = canvas.panels.get(key)
        if axes is None or axes.spatial:
            return {"found": False}
        x, y = scalar(x, "x"), scalar(y, "y")
        xscale, yscale = abs(scalar(xscale, "xscale")), abs(scalar(yscale, "yscale"))
        if not xscale or not yscale:
            return {"found": False}
        xlog, ylog = (scale == "log" for scale in axes.scales)

        def transform(values, logarithmic):
            values = np.asarray(values, dtype=float)
            if not logarithmic:
                return values
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(values > 0, np.log10(np.where(values > 0, values, 1)), np.nan)

        px = log10(x) if xlog and x > 0 else x
        py = log10(y) if ylog and y > 0 else y
        best = None
        for index, item in enumerate(axes.items):
            if not item.visible:
                continue
            if isinstance(item, Artist) and item.method == "imshow":
                value = self._image_value(item, x, y)
                if value is not None:
                    return {"found": True, "item": index, "kind": "Image", "name": "", **value}
                continue
            points = self._points(item)
            if points is None:
                continue
            xs, ys = points
            if not xs.size:
                continue
            dx = (transform(xs, xlog) - px) / xscale
            dy = (transform(ys, ylog) - py) / yscale
            distance = np.hypot(dx, dy)
            distance[~np.isfinite(distance)] = np.inf
            nearest = int(np.argmin(distance))
            if isfinite(distance[nearest]) and (best is None or distance[nearest] < best[0]):
                best = (float(distance[nearest]), index, nearest, float(xs[nearest]), float(ys[nearest]))
        if best is None or best[0] > 24:
            return {"found": False}
        _, index, nearest, px, py = best
        item = axes.items[index]
        style = item.options if isinstance(item, Artist) else item.style
        method = item.method if isinstance(item, Artist) else "plot"
        return {"found": True, "item": index, "index": nearest + 1, "x": px, "y": py,
                "name": style.get("label") or (axes.legend[index] if axes.legend and index < len(axes.legend) else ""),
                "kind": _KIND.get(method, method)}

    @staticmethod
    def _points(item):
        if not isinstance(item, Artist):
            return item.x, item.y
        method, args = item.method, item.args
        if method in ("plot", "step", "errorbar", "stem", "bar"):
            if len(args) >= 2 and np.ndim(args[0]) == 1 and len(args) == 2:
                return np.asarray(args[0], float), np.asarray(args[1], float)
            return None
        if method == "scatter" and len(args) == 2:
            return np.asarray(args[0], float), np.asarray(args[1], float)
        if method == "barh":
            return np.asarray(args[1], float), np.asarray(args[0], float)
        if method == "fill_between":
            x, _, upper = args
            return np.asarray(x, float), np.broadcast_to(np.asarray(upper, float), np.shape(x))
        if method == "stairs":
            counts, edges = (np.asarray(a, float) for a in args)
            return (edges[:-1] + edges[1:]) / 2, counts
        return None

    @staticmethod
    def _image_value(item, x, y):
        data = item.args[0]
        left, right, bottom, top = item.options["extent"]
        rows, columns = data.shape
        if not (min(left, right) <= x <= max(left, right) and min(top, bottom) <= y <= max(top, bottom)):
            return None
        column = min(columns - 1, int((x - left) / (right - left) * columns))
        row = min(rows - 1, int((y - top) / (bottom - top) * rows))
        return {"x": x, "y": y, "row": row + 1, "column": column + 1, "value": float(data[row, column])}
