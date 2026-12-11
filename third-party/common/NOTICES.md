# Third-party notices

PyKalkyl is licensed under the BSD 3-Clause License (see `LICENSE`). Its
distributions also contain the third-party software listed below. Each
component keeps its own license. The full license texts are in the
`Third-Party` folder of every distribution, and the desktop app shows them
under **Third-Party Licenses…**.

This part lists the components that every distribution contains, whatever the
operating system. The part that follows lists the components of one platform.

## Python packages

The versions are pinned in `uv.lock` and are the same on every platform.

| Package | Version | License | License text |
| --- | --- | --- | --- |
| NumPy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | platform part |
| SciPy | 1.18.1 | BSD-3-Clause; bundled native libraries under their own licenses | platform part |
| Matplotlib | 3.11.2 | Matplotlib License (PSF-based); bundled fonts under their own licenses | `Third-Party/matplotlib-3.11.2/` |
| SymPy | 1.14.0 | BSD-3-Clause | `Third-Party/sympy-1.14.0/` |
| mpmath | 1.3.0 | BSD-3-Clause | `Third-Party/mpmath-1.3.0/` |
| Pillow | 13.0.0 | MIT-CMU; bundled native libraries under their own licenses | platform part |
| contourpy | 1.4.0 | BSD-3-Clause | `Third-Party/contourpy-1.4.0/` |
| cycler | 0.12.1 | BSD-3-Clause | `Third-Party/cycler-0.12.1/` |
| fontTools | 4.68.0 | MIT | `Third-Party/fonttools-4.68.0/` |
| kiwisolver | 1.5.1 | BSD-3-Clause | `Third-Party/kiwisolver-1.5.1/` |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | `Third-Party/packaging-26.3/` |
| pyparsing | 3.3.3 | MIT | `Third-Party/pyparsing-3.3.3/` |
| python-dateutil | 4.0.0 | BSD-3-Clause | `Third-Party/python_dateutil-4.0.0/` |
| tzdata | 2026.6 | Apache-2.0 | `Third-Party/tzdata-2026.6/` |

NumPy, SciPy and Pillow ship native libraries inside their wheels. Those
libraries differ between platforms, and so do the license files of these
wheels. They are listed in the platform part.

Matplotlib's license file covers the fonts and the code it bundles (among them
FreeType, HarfBuzz and the ColorBrewer color schemes).

## Windows built with the GUI Builder

Windows built with the GUI Builder use tkinter (part of the Python runtime)
with Tcl/Tk and, for plots, Matplotlib's Tk backend. These components are
listed in this file. The builder adds no further third-party software. Scripts
it generates belong to their authors.
