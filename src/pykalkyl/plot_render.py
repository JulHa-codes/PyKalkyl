"""Matplotlib backend shared by rich desktop previews and file exports."""

import base64
from io import BytesIO
from math import isfinite

import numpy as np

from .plot_types import DEFAULT_COLORMAP, LINE_COLORS, Artist, ensure_colormap, scalar


def _draw(axes, item, cmap, preview):
    if not item.visible:
        return None, False
    if not isinstance(item, Artist):
        x, y = item.x, item.y
        valid = item.finite.copy()
        if axes.get_xscale() == "log":
            valid &= x > 0
        if axes.get_yscale() == "log":
            valid &= y > 0
        sy = y if valid.all() else np.where(valid, y, np.nan)
        options = {"marker": "." if x.size == 1 else None, **item.style}
        return axes.plot(x, sy, **options)[0], False
    options = item.options.copy()
    text = options.pop("_text", None)
    filled = options.pop("_filled", False)
    if item.colormapped:
        options["cmap"] = cmap
    if item.method in ("plot_surface", "plot_wireframe"):
        rows, columns = item.args[-1].shape
        options.update(rcount=min(rows, 150) if preview else rows,
                       ccount=min(columns, 150) if preview else columns)
    result = getattr(axes, item.method)(*item.args, **options)
    if item.method == "stem" and not filled:
        result.markerline.set_markerfacecolor("none")
    if text:
        vertical = item.method == "axvline"
        coordinate = (item.args[0], 0.97) if vertical else (0.03, item.args[0])
        transform = axes.get_xaxis_transform() if vertical else axes.get_yaxis_transform()
        axes.annotate(text, coordinate, xycoords=transform, xytext=(4, -2 if vertical else 3),
                      textcoords="offset points", va="top" if vertical else "bottom", clip_on=True)
    if item.method == "plot" and isinstance(result, list):
        result = result[0]
    return result, item.colormapped


def _arrange(figure, axes, panel, preview, xlimits, ylimits=None):
    from matplotlib.colors import ListedColormap

    ensure_colormap()
    axes.set_prop_cycle(color=LINE_COLORS)
    axes.set(xscale=panel.scales[0], yscale=panel.scales[1])
    cmap = ListedColormap(panel.cmap) if isinstance(panel.cmap, np.ndarray) else panel.cmap or DEFAULT_COLORMAP
    handles = []
    drawn = []
    mappable = None
    for item in panel.items:
        handle, use_colors = _draw(axes, item, cmap, preview)
        drawn.append(handle)
        if handle is None:
            continue
        if use_colors:
            mappable = handle
        if not isinstance(item, Artist) or item.method not in (
            "contour", "contourf", "imshow", "plot_surface", "plot_wireframe"
        ):
            name = handle.get_label() if hasattr(handle, "get_label") else None
            label = name if name and not name.startswith("_") else f"data{len(handles) + 1}"
            handles.append((handle, label))
    axes.set(title=panel.title, xlabel=panel.xlabel, ylabel=panel.ylabel)
    if panel.spatial:
        azimuth, elevation = panel.view or (-37.5, 30.)
        axes.view_init(azim=azimuth, elev=elevation)
        axes.set_zlabel(panel.zlabel)
    if panel.tight:
        axes.margins(0)
    if xlimits is None and 0 in panel.limits:
        xlimits = panel.limits[0]
    if xlimits is not None:
        if panel.scales[0] == "log" and xlimits[0] <= 0:
            raise ValueError("Logarithmic plot limits must be positive")
        axes.set_xlim(*(sorted(xlimits, reverse=axes.xaxis_inverted())))
    if ylimits is None and 1 in panel.limits:
        ylimits = panel.limits[1]
    if ylimits is not None:
        if panel.scales[1] == "log" and ylimits[0] <= 0:
            raise ValueError("Logarithmic plot limits must be positive")
        axes.set_ylim(*(sorted(ylimits, reverse=axes.yaxis_inverted())))
    if panel.spatial and 2 in panel.limits:
        axes.set_zlim(*panel.limits[2])
    if panel.spatial:
        if panel.aspect in ("equal", "image"):
            axes.set_aspect("equal")
        elif panel.aspect == "square":
            axes.set_box_aspect((1, 1, 1))
    elif panel.aspect in ("equal", "image"):
        axes.set_aspect("equal", adjustable="box")
    elif panel.aspect == "square":
        axes.set_box_aspect(1)
    axes.grid(bool(panel.grid))
    if panel.minor_grid and not panel.spatial:
        axes.minorticks_on()
        axes.grid(True, which="minor", alpha=0.35)
    _ticks(axes, panel)
    if not panel.box and not panel.spatial:
        axes.spines["top"].set_visible(False)
        axes.spines["right"].set_visible(False)
    if not panel.visible:
        axes.set_axis_off()
    if panel.legend is not None and handles:
        labels = panel.legend or tuple(label for _, label in handles)
        axes.legend([h for h, _ in handles[:len(labels)]], labels, loc=panel.legend_location)
    if panel.colorbar and mappable is not None:
        figure.colorbar(mappable, ax=axes)
    axes._pykalkyl_handles = drawn


def _ticks(axes, panel):
    from matplotlib.ticker import FixedLocator

    for dim, axis in enumerate((axes.xaxis, axes.yaxis)):
        values = panel.ticks.get(dim)
        labels = panel.ticklabels.get(dim)
        if values is not None:
            axis.set_major_locator(FixedLocator(values))
        if labels is not None:
            positions = values if values is not None else axis.get_ticklocs()
            count = min(len(positions), len(labels))
            axis.set_major_locator(FixedLocator(list(positions)[:count]))
            axis.set_ticklabels(list(labels)[:count])
        angle = panel.tickangle.get(dim)
        if angle is not None:
            for label in axis.get_ticklabels():
                label.set_rotation(angle)
                if dim == 0 and angle % 180:
                    label.set_horizontalalignment("right")


def render(canvas, *, size=(8, 5), dpi=150, background="white", preview=False, xlimits=None, views=None):
    """Build a figure with the same configuration for GUI previews and exports."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=size, dpi=dpi, facecolor=background, layout="constrained")
    FigureCanvasAgg(figure)
    panels = {}
    for number, panel in sorted(canvas.panels.items()):
        axes = figure.add_subplot(*canvas.layout, number, projection="3d" if panel.spatial else "rectilinear")
        view = (views or {}).get(number, (None, None))
        xlim = view[0] if view[0] is not None else (xlimits if number == 1 else None)
        _arrange(figure, axes, panel, preview, xlim, view[1])
        panels[number] = axes
    if canvas.heading:
        figure.suptitle(canvas.heading)
    return figure, panels


def raster_preview(canvas, number, width, height, xmin, xmax, views=None):
    """Rasterize one viewport and report the position and limits of every axes."""
    max_scale = min(1., 1440 / width, 1080 / height)
    width = max(160, round(width * max_scale))
    height = max(140, round(height * max_scale))
    panel = canvas.panels.get(1)
    zoomable = (canvas.layout == (1, 1) and panel is not None and not panel.spatial and panel.visible)
    limits = None
    if xmin is not None or xmax is not None:
        if not zoomable:
            raise ValueError("Horizontal zoom requires a single visible 2-D axes")
        limits = scalar(xmin, "xmin"), scalar(xmax, "xmax")
        if limits[0] >= limits[1]:
            raise ValueError("Plot limits must be finite with xmin below xmax")
    for key, (xlim, ylim) in (views or {}).items():
        target = canvas.panels.get(key)
        if target is None or target.spatial:
            raise ValueError(f"Panel {key} is not a 2-D axes")
        for scale, pair in zip(target.scales, (xlim, ylim)):
            if pair is not None and scale == "log" and pair[0] <= 0:
                raise ValueError("Logarithmic plot limits must be positive")
    dpi = max(80., width / 7.2)
    figure, panels = render(canvas, size=(width / dpi, height / dpi), dpi=dpi, preview=True,
                            xlimits=limits, views=views)
    target = BytesIO()
    figure.canvas.print_png(target)
    active = canvas.panels.get(canvas.panel)
    title = canvas.heading or (active.title if active is not None else "")
    result = {"figure": number, "title": title, "png": base64.b64encode(target.getvalue()).decode("ascii")}
    geometry = []
    for key, axes in panels.items():
        source = canvas.panels[key]
        if not source.visible:
            continue
        entry = {"panel": key, "rect": [float(v) for v in axes.get_position().bounds],
                 "spatial": source.spatial}
        if not source.spatial:
            lo, hi = axes.get_xlim()
            bottom, top = axes.get_ylim()
            if not all(isfinite(v) for v in (lo, hi, bottom, top)):
                continue
            entry.update(xlim=[float(lo), float(hi)], ylim=[float(bottom), float(top)],
                         xlog=source.scales[0] == "log", ylog=source.scales[1] == "log")
        geometry.append(entry)
    result["axes"] = geometry
    if zoomable:
        axes = panels[1]
        lo, hi = axes.get_xlim()
        if isfinite(lo) and isfinite(hi) and lo < hi:
            result["zoom"] = {
                "xmin": float(lo), "xmax": float(hi), "log": panel.scales[0] == "log",
                "rect": list(axes.get_position().bounds),
            }
    return result
