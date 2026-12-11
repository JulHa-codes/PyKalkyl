# Third-party notices

PyKalkyl's own code is licensed under the BSD 3-Clause License (see
[`LICENSE`](LICENSE)). The source tree contains no third-party code. The
distributions built from it (the desktop app and the headless package) also
contain the Python runtime and the Python packages pinned in `uv.lock`. Each of
these components keeps its own license.

The notices and the license texts are kept per platform:

| Folder | Contents |
| --- | --- |
| [`third-party/common/`](third-party/common/) | Python packages whose license texts are the same on every platform. [`NOTICES.md`](third-party/common/NOTICES.md) lists all pinned packages. |
| [`third-party/macos/`](third-party/macos/) | The macOS Python runtime (CPython and the libraries linked into it) and the packages whose macOS wheels ship native libraries (NumPy, SciPy, Pillow). See [`NOTICES.md`](third-party/macos/NOTICES.md). |
| [`third-party/macos/app/`](third-party/macos/app/) | Components that only the directly distributed macOS app contains: the Sparkle update framework. The Mac App Store edition and the headless package do not include them. |

A build merges `common` with its platform folder. It writes
`THIRD-PARTY-NOTICES.md` from both `NOTICES.md` files and copies the license
texts into the `Third-Party` folder of the distribution. The macOS build also
compares the license files of the installed wheels with these folders and
stops when a package is missing or its text changed. Further platforms get a
folder of their own next to `macos`.
