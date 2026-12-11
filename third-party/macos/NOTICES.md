## macOS

The macOS app (`PyKalkyl.app`) and the headless macOS package contain the
following platform-specific components. The license texts are in
`PyKalkyl.app/Contents/Resources/Third-Party` or in `Third-Party` next to the
headless launcher.

### Python runtime

| Component | Version | License | License text |
| --- | --- | --- | --- |
| CPython (python-build-standalone distribution) | 3.13.18 | PSF License 2.0 | `Third-Party/CPython.txt` |
| Software incorporated in CPython (Mersenne Twister, expat 2.10.0, libmpdec, cfuhash, SipHash, mimalloc, HACL* and others) | – | BSD, MIT and similar | `Third-Party/runtime/CPython-incorporated-software.txt` |
| OpenSSL, statically linked into `libpython3.13` | 3.5.9 | Apache License 2.0 | `Third-Party/runtime/OpenSSL.txt` |
| bzip2 / libbzip2, statically linked | 1.0.8 | bzip2 license (BSD-style) | `Third-Party/runtime/bzip2.txt` |
| liblzma (XZ Utils), statically linked | 5.8.4 | 0BSD | `Third-Party/runtime/xz-liblzma.txt` |
| libffi, statically linked | 3.x | MIT | `Third-Party/runtime/libffi.txt` |
| mpdecimal / libmpdec, statically linked | 4.0.0 | BSD 2-Clause | `Third-Party/runtime/mpdecimal.txt` |
| SQLite, statically linked | 3.53.1 | Public domain | `Third-Party/runtime/SQLite.txt` |
| Tcl/Tk, itcl, thread | 9.0.4, 4.3.8, 3.0.6 | Tcl/Tk license (BSD-style) | `Third-Party/runtime/Tcl-Tk.txt` |

The runtime links the macOS system libraries `libz`, `libedit` and `libncurses`.
They are part of macOS and are not redistributed.

The `dbm.ndbm` module uses the ndbm interface of the macOS system library
`libSystem`. The runtime contains no GDBM (GPL) code and no Zstandard library.
The text "GNU gdbm" in the module is only a label.

### Native libraries inside the macOS wheels

- **SciPy** ships `libgfortran` and `libgcc_s` (GPL-3.0-or-later with the GCC
  Runtime Library Exception 3.1) and `libquadmath` (LGPL-2.1-or-later) in
  `site-packages/scipy/.dylibs`. On macOS, NumPy and SciPy use the BLAS and
  LAPACK of Apple's Accelerate framework, which is part of macOS. The license
  files of both wheels also contain the OpenBLAS and LAPACK texts of their
  builds. The texts are in `Third-Party/numpy-2.5.4/` and
  `Third-Party/scipy-1.18.1/LICENSE.txt`.
- **Pillow** ships libjpeg-turbo, libpng, libtiff, libwebp, OpenJPEG, Little
  CMS, FreeType, HarfBuzz, Brotli, libavif, libxcb, libXau, zlib-ng and
  liblzma. The texts are in `Third-Party/pillow-13.0.0/LICENSE`.

Required acknowledgements:

- Portions of this software are copyright © The FreeType Project
  (https://freetype.org). All rights reserved. FreeType is used under the
  FreeType License (FTL).
- This software is based in part on the work of the Independent JPEG Group.

### Source code for LGPL components

`libquadmath` is licensed under the GNU Lesser General Public License 2.1 or
later. It is loaded as a separate dynamic library
(`site-packages/scipy/.dylibs/libquadmath.0.dylib`), so you can replace it with
a compatible build of your own. Its source code is part of GCC and is
available at https://gcc.gnu.org/git/?p=gcc.git;a=tree;f=libquadmath. For
three years after we distribute a release, the PyKalkyl maintainers will also
send you a copy of the corresponding source code on request, for no more than
the cost of the transfer. Ask through the project's issue tracker.

### Update checks (application outside the Mac App Store)

The directly distributed `PyKalkyl.app` contains the Sparkle framework in
`Contents/Frameworks/Sparkle.framework` for update checks. The headless
package and the Mac App Store edition do not contain it. The license text is
in `Third-Party/Sparkle-2.10.1/LICENSE`.

| Component | Version | License |
| --- | --- | --- |
| Sparkle | 2.10.1 | MIT |
| bsdiff / bspatch (in Sparkle) | 4.3 | BSD 2-Clause |
| sais-lite (in Sparkle) | 2010-08-07 | MIT |
| Ed25519 portable C implementation (in Sparkle) | – | zlib |
| SUSignatureVerifier (in Sparkle) | – | BSD 2-Clause |
