"""Numeric colormap generators and RGB color conversions."""

import re

import numpy as np

from .catalog import _integer
from .image_color import _rgb_output, _rgb_values
from .text_values_m25 import _text_array


_FLAG = [[1, 0, 0], [1, 1, 1], [0, 0, 1], [0, 0, 0]]
_PRISM = [[1, 0, 0], [1, .5, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [2 / 3, 0, 1]]
_HEX = re.compile(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?\Z")


def _ramp(m):
    return np.linspace(0.0, 1.0, _integer(m, 0, "Color count"))


def _repeat(colors, m):
    m = _integer(m, 0, "Color count")
    return np.asarray(colors, dtype=float)[np.arange(m) % len(colors)]


def _sample(name, m):
    from matplotlib import colormaps

    return colormaps[name](_ramp(m))[:, :3]


def viridis(m=256):
    """Sample the perceptually uniform, freely licensed viridis blue-green-yellow colormap.

    Example: viridis(12)
    """
    return _sample("viridis", m)


def turbo(m=256):
    """Sample the Turbo blue-green-yellow-red colormap.

    Example: turbo(10)
    """
    from matplotlib import colormaps

    colors = np.asarray(colormaps["turbo"].colors)
    t = _ramp(len(colors))
    x = _ramp(m)
    return np.column_stack([np.interp(x, t, channel) for channel in colors.T])


def jet(m=256):
    """Sample Matplotlib's jet blue-cyan-yellow-red colormap at evenly spaced positions.

    Example: jet(16)
    """
    return _sample("jet", m)


def hsv(m=256):
    """Generate a circular full-saturation hue colormap.

    Example: hsv(6)
    """
    from matplotlib.colors import hsv_to_rgb

    m = _integer(m, 0, "Color count")
    return hsv_to_rgb(np.column_stack((np.arange(m) / max(m, 1), np.ones((m, 2)))))


def hot(m=256):
    """Generate a black-red-yellow-white colormap using three channel ramps.

    Example: hot(16)
    """
    m = _integer(m, 0, "Color count")
    n = 3 * m // 8
    q = np.arange(1, m + 1)
    return np.column_stack((np.minimum(q / max(n, 1), 1),
                            np.clip((q - n) / max(n, 1), 0, 1),
                            np.clip((q - 2*n) / max(m - 2*n, 1), 0, 1)))


def cool(m=256):
    """Generate a cyan-to-magenta colormap.

    Example: cool(8)
    """
    t = _ramp(m)
    return np.column_stack((t, 1 - t, np.ones_like(t)))


def spring(m=256):
    """Generate a magenta-to-yellow colormap.

    Example: spring(8)
    """
    t = _ramp(m)
    return np.column_stack((np.ones_like(t), t, 1 - t))


def summer(m=256):
    """Generate a green-to-yellow colormap.

    Example: summer(8)
    """
    t = _ramp(m)
    return np.column_stack((t, .5 + .5*t, np.full_like(t, .4)))


def autumn(m=256):
    """Generate a red-to-yellow colormap.

    Example: autumn(8)
    """
    t = _ramp(m)
    return np.column_stack((np.ones_like(t), t, np.zeros_like(t)))


def winter(m=256):
    """Generate a blue-to-green colormap.

    Example: winter(8)
    """
    t = _ramp(m)
    return np.column_stack((np.zeros_like(t), t, 1 - .5*t))


def gray(m=256):
    """Generate a linear black-to-white colormap.

    Example: gray(5)
    """
    return np.repeat(_ramp(m)[:, None], 3, axis=1)


def bone(m=256):
    """Generate a blue-tinged grayscale colormap.

    Example: bone(9)
    """
    return (7 * gray(m) + hot(m)[:, ::-1]) / 8


def copper(m=256):
    """Generate a black-to-copper colormap.

    Example: copper(9)
    """
    return np.minimum(1, _ramp(m)[:, None] * [1.25, .7812, .4975])


def pink(m=256):
    """Generate a warm pastel colormap by blending gray and hot.

    Example: pink(9)
    """
    return np.sqrt((2 * gray(m) + hot(m)) / 3)


def colorcube(m=256):
    """Generate colors sampled on an RGB grid, with a neutral ramp.

    Example: colorcube(32)
    """
    m = _integer(m, 0, "Color count")
    if m < 9:
        return gray(m)
    n = int(round(m ** (1/3)))
    while n**3 < m:
        n += 1
    ramp = _ramp(n)
    grid = np.stack(np.meshgrid(ramp, ramp, ramp, indexing="ij"), axis=-1).reshape(-1, 3)
    colors = grid[np.any(grid != grid[:, :1], axis=1)]
    count = min(len(colors), m - n)
    rows = np.linspace(0, len(colors) - 1, count).round().astype(int)
    return np.vstack((colors[rows], gray(m - count)))


def prism(m=256):
    """Repeat the six-color prism sequence.

    Example: prism(12)
    """
    return _repeat(_PRISM, m)


def flag(m=256):
    """Repeat the red-white-blue-black flag color sequence.

    Example: flag(8)
    """
    return _repeat(_FLAG, m)


def _kalkyl_rows():
    from .plot_types import LINE_COLORS

    return [[int(code[i:i + 2], 16) / 255 for i in (1, 3, 5)] for code in LINE_COLORS]


def lines(m=256):
    """Repeat PyKalkyl's line color order, the colors plot() cycles through.

    Example: lines(9)
    """
    return _repeat(_kalkyl_rows(), m)


def orderedcolors(palettename="kalkyl"):
    """Return a named data-series palette; 'kalkyl' is PyKalkyl's plot color order.

    Example: orderedcolors('kalkyl')
    """
    if palettename != "kalkyl":
        raise ValueError("The supported named palette is 'kalkyl'")
    return np.asarray(_kalkyl_rows(), dtype=float)


def brighten(map, beta):
    """Brighten or darken a numeric colormap by applying a gamma adjustment.

    Supply beta in [-1,1]. Positive values brighten, and negative values darken.

    Example: brighten(gray(5), 0.35)
    """
    _, values = _rgb_values(map)
    if values.ndim != 2:
        raise ValueError("Supply an m-by-3 colormap")
    beta = float(beta)
    if not -1 <= beta <= 1:
        raise ValueError("Beta must lie between -1 and 1")
    scale = max(1 - abs(beta), np.finfo(float).eps)
    return values ** (scale if beta >= 0 else 1/scale)


def rgb2hex(rgb, *, Shorthand=False):
    """Convert unit RGB or unsigned image triplets to hexadecimal color text.

    Set Shorthand=True for one hexadecimal digit per channel.

    Example: rgb2hex([[1.0, .5, 0.0], [0.0, 1.0, 1.0]])
    """
    if Shorthand not in (True, False):
        raise ValueError("Shorthand must be true or false")
    _, values = _rgb_values(rgb)
    scale, digits = (15, 1) if Shorthand else (255, 2)
    raw = np.floor(values * scale + .5).astype(int)
    result = np.asarray(["#" + "".join(f"{c:0{digits}X}" for c in row)
                         for row in raw.reshape(-1, 3)], dtype=str)
    return result.reshape(raw.shape[:-1])[()]


def hex2rgb(hex_str, *, OutputType="double"):
    """Decode three- or six-digit hexadecimal colors to numeric RGB triplets.

    OutputType can be double, single, uint8, or uint16.

    Example: hex2rgb(['#FF8000', '#0FF'], OutputType='uint8')
    """
    array = _text_array(hex_str)
    rows = []
    for item in array.flat:
        if not _HEX.fullmatch(item):
            raise ValueError("Colors require a hash followed by three or six hexadecimal digits")
        if len(item) == 4:
            rows.append([int(channel, 16) * 17 for channel in item[1:]])
        else:
            rows.append([int(item[i:i + 2], 16) for i in (1, 3, 5)])
    values = np.asarray(rows, dtype=float).reshape(array.shape + (3,)) / 255
    return _rgb_output(values, np.float64, OutputType)


def cmap2gray(map):
    """Convert an RGB colormap to three equal luminance channels.

    Example: cmap2gray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    """
    _, values = _rgb_values(map)
    if values.ndim != 2:
        raise ValueError("Supply an m-by-3 colormap")
    intensity = values @ [.298936021293775, .587043074451121, .114020904255103]
    return np.repeat(intensity[:, None], 3, axis=1)
