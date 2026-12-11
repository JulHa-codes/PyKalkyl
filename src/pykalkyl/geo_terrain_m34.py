"""Gridded terrain commands: slope, sight lines, profiles, sampling, cropping and elevation colours (M34).

Rasters are described by a reference vector R = [cells per degree, north latitude, west longitude]; Z[0, 0] is
the north-west cell and cell centres lie half a cell inside the edges.
"""

import numpy as np

from .finance_map_m28 import _authalic_q, _ellipsoid
from .geo_common_m34 import (EARTH_RADIUS, flat_floats, great_circle_points, grid2d, grid_axes, positive_count,
                             real, refvec, scalar, shaped, unit_vector, vector_to_latlon)
from .image_intensity import ind2rgb


def _fractional_index(R, lat, lon):
    cpd, north, west = R
    row = (north - lat) * cpd - 0.5
    col = np.mod(lon - west, 360.0) * cpd - 0.5
    return row, col


def _sample(Z, R, lat, lon, method="linear"):
    """Sample a raster at points; NaN outside the raster extent."""
    rows, cols = Z.shape
    row, col = _fractional_index(R, np.asarray(lat, float), np.asarray(lon, float))
    outside = (row < -0.5) | (row > rows - 0.5) | (col < -0.5) | (col > cols - 0.5)
    row, col = np.clip(row, 0, rows - 1), np.clip(col, 0, cols - 1)
    if method == "nearest":
        value = Z[np.rint(row).astype(int), np.rint(col).astype(int)]
    else:
        r0 = np.minimum(np.floor(row).astype(int), max(rows - 2, 0))
        c0 = np.minimum(np.floor(col).astype(int), max(cols - 2, 0))
        r1, c1 = np.minimum(r0 + 1, rows - 1), np.minimum(c0 + 1, cols - 1)
        fr, fc = row - r0, col - c0
        value = (Z[r0, c0] * (1 - fr) * (1 - fc) + Z[r0, c1] * (1 - fr) * fc
                 + Z[r1, c0] * fr * (1 - fc) + Z[r1, c1] * fr * fc)
    return np.where(outside, np.nan, value)


def _method(method, allowed, name="method"):
    if not isinstance(method, str) or method.lower() not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}")
    return method.lower()


def geointerp(Z, R, lat, lon, method="linear"):
    """Sample a latitude/longitude raster at points, by bilinear or nearest-cell lookup.

    R is the reference vector [cells per degree, north latitude, west longitude]; points outside the raster
    give NaN. Longitudes may be given in any 360-degree window. method is 'linear' or 'nearest'.

    Example: geointerp([[1, 2], [3, 4]], [1, 2, 0], 1.5, 0.5)
    """
    grid, ref = grid2d(Z), refvec(R)
    kind = _method(method, ("linear", "nearest"))
    la, lo = np.broadcast_arrays(real(lat, "lat"), real(lon, "lon"))
    return shaped(_sample(grid, ref, la, lo, kind))


def _dimensions(ellipsoid):
    if ellipsoid is None:
        return EARTH_RADIUS, 0.0
    return _ellipsoid(ellipsoid)


def gradientm(Z, R, ellipsoid=None):
    """Terrain gradient of an elevation raster: returns (aspect, slope, gradN, gradE).

    Z is in the same length unit as the ellipsoid (default: spherical Earth in metres). gradN and gradE are
    the northward and eastward rises per length unit (central differences, one-sided at the edges), slope is
    the steepest incline in degrees and aspect the downhill direction in degrees clockwise from north (NaN
    on flat cells). R is [cells per degree, north latitude, west longitude].

    Example: aspect, slope, gn, ge = gradientm([[0, 1, 2], [0, 1, 2], [0, 1, 2]], [1, 1, 0], [6371000, 0])
    """
    grid, ref = grid2d(Z), refvec(R)
    if min(grid.shape) < 2:
        raise ValueError("Z needs at least two rows and two columns")
    a, e = _dimensions(ellipsoid)
    lats, _ = grid_axes(grid.shape, ref)
    phi = np.deg2rad(lats)
    if np.any(np.abs(phi) >= np.pi / 2):
        raise ValueError("The raster must not contain a pole cell centre")
    step = np.deg2rad(1.0 / ref[0])
    w = np.sqrt(1 - (e * np.sin(phi)) ** 2)
    dy = a * (1 - e * e) / w ** 3 * step
    dx = a / w * np.cos(phi) * step
    grad_n = -np.gradient(grid, axis=0) / dy[:, None]
    grad_e = np.gradient(grid, axis=1) / dx[:, None]
    magnitude = np.hypot(grad_n, grad_e)
    slope = np.degrees(np.arctan(magnitude))
    with np.errstate(invalid="ignore"):
        aspect = np.where(magnitude > 0, np.mod(np.degrees(np.arctan2(-grad_e, -grad_n)), 360.0), np.nan)
    return aspect, slope, grad_n, grad_e


def _heights(Z, R, lat, lon, alt, option, name):
    base = float(_sample(Z, R, np.asarray(lat), np.asarray(lon), "linear"))
    if np.isnan(base):
        raise ValueError(f"The {name} point lies outside the raster")
    return base + alt if option == "agl" else alt, base


def _altitude_options(opt1, opt2):
    return _method(opt1, ("agl", "msl"), "alt1opt"), _method(opt2, ("agl", "msl"), "alt2opt")


def _radii(actualRadius, effectiveRadius):
    actual = scalar(actualRadius, "actualRadius")
    effective = 4.0 / 3.0 * actual if effectiveRadius is None else scalar(effectiveRadius, "effectiveRadius")
    if actual <= 0 or effective <= 0:
        raise ValueError("Radii must be positive")
    return actual, effective


def los2(Z, R, lat1, lon1, lat2, lon2, alt1=0, alt2=0, alt1opt="agl", alt2opt="agl",
         actualRadius=EARTH_RADIUS, effectiveRadius=None):
    """Line of sight between two points over a terrain raster.

    Heights are metres above ground ('agl') or above sea level ('msl'). The terrain is sampled along the
    great circle every half cell and an effective Earth radius (default 4/3 of actualRadius) adds the
    curvature bulge. Returns (vis, visprofile, dist, h, lattrk, lontrk): whether the second point (with its
    height) is seen from the first, a flag per sample for the ground being seen, distances in the radius
    unit, terrain heights and the sample coordinates.

    Example: vis, profile, dist, h, lat, lon = los2([[0, 0, 50, 0, 0]], [1200, 0.001, 0], 0.0004, 0.0001, 0.0004, 0.0039, 2, 0)
    """
    grid, ref = grid2d(Z), refvec(R)
    option1, option2 = _altitude_options(alt1opt, alt2opt)
    actual, effective = _radii(actualRadius, effectiveRadius)
    p1, l1, p2, l2 = (np.deg2rad(scalar(v, n)) for v, n in
                      ((lat1, "lat1"), (lon1, "lon1"), (lat2, "lat2"), (lon2, "lon2")))
    a, b = unit_vector(p1, l1), unit_vector(p2, l2)
    omega = np.arccos(np.clip(a @ b, -1, 1))
    n = max(int(np.ceil(np.degrees(omega) * ref[0] * 2)) + 1, 2)
    t = np.linspace(0, 1, n)
    if omega < 1e-12:
        pts = np.tile(a, (n, 1))
    elif np.pi - omega < 1e-9:
        raise ValueError("The two points are antipodal")
    else:
        pts = (np.sin((1 - t) * omega)[:, None] * a + np.sin(t * omega)[:, None] * b) / np.sin(omega)
    plat, plon = vector_to_latlon(pts)
    lat_deg, lon_deg = np.degrees(plat), np.degrees(plon)
    h = _sample(grid, ref, lat_deg, lon_deg, "linear")
    if np.any(np.isnan(h)):
        raise ValueError("The line of sight leaves the raster")
    dist = t * omega * actual
    eye = h[0] + scalar(alt1, "alt1") if option1 == "agl" else scalar(alt1, "alt1")
    top = h[-1] + scalar(alt2, "alt2") if option2 == "agl" else scalar(alt2, "alt2")
    apparent = h - dist ** 2 / (2 * effective)
    with np.errstate(invalid="ignore", divide="ignore"):
        angle = (apparent - eye) / dist
        top_angle = (top - eye - dist[-1] ** 2 / (2 * effective)) / dist[-1] if dist[-1] > 0 else -np.inf
    running = np.maximum.accumulate(np.concatenate([[-np.inf], np.nan_to_num(angle[1:], nan=-np.inf)]))
    visprofile = np.ones(n, dtype=bool)
    visprofile[1:] = angle[1:] >= running[:-1]
    vis = True if n <= 2 else bool(top_angle >= np.max(angle[1:-1]))
    return vis, visprofile, dist, h, lat_deg, lon_deg


def viewshed(Z, R, lat0, lon0, obsAlt=0, tgtAlt=0, obsAltOpt="agl", tgtAltOpt="agl",
             actualRadius=EARTH_RADIUS, effectiveRadius=None):
    """Which raster cells can be seen from an observer point.

    The sight line to every cell is sampled in the raster plane (twice per cell on the longest side, straight
    in latitude/longitude) and tested against the terrain with Earth-curvature correction (effective radius,
    default 4/3 of actualRadius). obsAlt and tgtAlt are heights above ground ('agl') or sea level ('msl').
    Returns a boolean raster of the same shape. Memory and time grow with the cell count; use moderate grids.

    Example: viewshed([[0, 0, 0], [0, 50, 0], [0, 0, 0]], [1200, 0.0025, 0], 0.00125, 0.0004, 2)
    """
    grid, ref = grid2d(Z), refvec(R)
    if np.any(np.isnan(grid)):
        raise ValueError("Z must not contain NaN")
    o1, o2 = _altitude_options(obsAltOpt, tgtAltOpt)
    actual, effective = _radii(actualRadius, effectiveRadius)
    rows, cols = grid.shape
    lats, lons = grid_axes(grid.shape, ref)
    la0, lo0 = scalar(lat0, "lat0"), scalar(lon0, "lon0")
    row0, col0 = _fractional_index(ref, la0, lo0)
    if not (-0.5 <= row0 <= rows - 0.5 and -0.5 <= col0 <= cols - 0.5):
        raise ValueError("The observer lies outside the raster")
    eye, _ = _heights(grid, ref, la0, lo0, scalar(obsAlt, "obsAlt"), o1, "observer")
    tgt = scalar(tgtAlt, "tgtAlt")
    samples = 2 * max(rows, cols)
    fractions = (np.arange(1, samples + 1) / (samples + 1))[None, None, :]
    p0 = np.deg2rad(la0)
    visible = np.zeros(grid.shape, dtype=bool)
    all_cols = np.arange(cols)
    for i in range(rows):
        la_t, lo_t = np.deg2rad(lats[i]), np.deg2rad(lons)
        cos_d = np.sin(p0) * np.sin(la_t) + np.cos(p0) * np.cos(la_t) * np.cos(lo_t - np.deg2rad(lo0))
        sin_half = np.sqrt(np.clip((1 - cos_d) / 2, 0, 1))
        full = 2 * actual * np.arcsin(sin_half)
        r_line = row0 + fractions * (i - row0)
        c_line = col0 + fractions * (all_cols[None, :, None] - col0)
        r_c = np.clip(r_line, 0, rows - 1)
        c_c = np.clip(c_line, 0, cols - 1)
        ra = np.minimum(np.floor(r_c).astype(int), max(rows - 2, 0))
        ca = np.minimum(np.floor(c_c).astype(int), max(cols - 2, 0))
        rb, cb = np.minimum(ra + 1, rows - 1), np.minimum(ca + 1, cols - 1)
        fr, fc = r_c - ra, c_c - ca
        z = (grid[ra, ca] * (1 - fr) * (1 - fc) + grid[ra, cb] * (1 - fr) * fc
             + grid[rb, ca] * fr * (1 - fc) + grid[rb, cb] * fr * fc)
        d_line = fractions[0] * full[:, None]
        bulge = d_line * (full[:, None] - d_line) / (2 * effective)
        ground = grid[i]
        top = ground + tgt if o2 == "agl" else np.full(cols, tgt)
        height = eye + fractions[0] * (top[:, None] - eye)
        blocked = np.any(z + bulge > height + 1e-9, axis=-1)
        visible[i] = ~blocked
    return visible


def mapprofile(Z, R, lat, lon, ellipsoid=None, method="bilinear"):
    """Terrain profile along great-circle legs through waypoints.

    lat and lon list at least two waypoints. The legs are sampled every half cell; distances use a sphere of
    the ellipsoid's mean radius (default Earth in metres). method is 'bilinear' or 'nearest'. Returns
    (zi, ri, lattrk, lontrk): heights, distance along the path, and sample coordinates (NaN heights outside).

    Example: zi, ri, lat, lon = mapprofile([[1, 2, 3], [4, 5, 6]], [1, 2, 0], [1.5, 1.5], [0.5, 2.5], None)
    """
    grid, ref = grid2d(Z), refvec(R)
    kind = "nearest" if _method(method, ("bilinear", "linear", "nearest")) == "nearest" else "linear"
    la, lo = flat_floats(lat, "lat"), flat_floats(lon, "lon")
    if la.size != lo.size or la.size < 2:
        raise ValueError("lat and lon need the same number of elements and at least two waypoints")
    a, e = _dimensions(ellipsoid)
    radius = (2 * a + a * np.sqrt(1 - e * e)) / 3
    lats, lons, dists = [], [], []
    total = 0.0
    for (p1, l1), (p2, l2) in zip(zip(la[:-1], lo[:-1]), zip(la[1:], lo[1:])):
        va, vb = unit_vector(np.deg2rad(p1), np.deg2rad(l1)), unit_vector(np.deg2rad(p2), np.deg2rad(l2))
        omega = np.arccos(np.clip(va @ vb, -1, 1))
        if np.pi - omega < 1e-9:
            raise ValueError("Consecutive waypoints must not be antipodal")
        n = max(int(np.ceil(np.degrees(omega) * ref[0] * 2)) + 1, 2)
        t = np.linspace(0, 1, n)
        if omega < 1e-12:
            pts = np.tile(va, (n, 1))
        else:
            pts = (np.sin((1 - t) * omega)[:, None] * va + np.sin(t * omega)[:, None] * vb) / np.sin(omega)
        plat, plon = vector_to_latlon(pts)
        skip = 1 if lats else 0
        lats.append(np.degrees(plat)[skip:])
        lons.append(np.degrees(plon)[skip:])
        dists.append(total + (t * omega * radius)[skip:])
        total += omega * radius
    lat_t, lon_t, dist = np.concatenate(lats), np.concatenate(lons), np.concatenate(dists)
    return _sample(grid, ref, lat_t, lon_t, kind), dist, lat_t, lon_t


def geocrop(Z, R, latlim, lonlim):
    """Cut a raster to the cells that overlap a latitude/longitude window.

    latlim and lonlim are [min, max] in degrees (longitudes may be given in any 360-degree window). Returns
    (Zc, Rc) with the new reference vector; an empty overlap is an error.

    Example: Zc, Rc = geocrop([[1, 2, 3], [4, 5, 6], [7, 8, 9]], [1, 3, 0], [0.5, 2], [0, 1.5])
    """
    grid, ref = grid2d(Z), refvec(R)
    la, lo = flat_floats(latlim, "latlim", 2), flat_floats(lonlim, "lonlim", 2)
    if la[0] > la[1] or lo[0] > lo[1]:
        raise ValueError("Limits must be given as [min, max]")
    cpd, north, west = ref
    rows, cols = grid.shape
    r0 = max(int(np.floor((north - la[1]) * cpd + 1e-9)), 0)
    r1 = min(int(np.ceil((north - la[0]) * cpd - 1e-9)), rows)
    shift = np.floor((lo[0] - west) / 360.0) * 360.0
    c0 = max(int(np.floor((lo[0] - shift - west) * cpd + 1e-9)), 0)
    c1 = min(int(np.ceil((lo[1] - shift - west) * cpd - 1e-9)), cols)
    if r1 <= r0 or c1 <= c0:
        raise ValueError("The window does not overlap the raster")
    return grid[r0:r1, c0:c1], np.array([cpd, north - r0 / cpd, west + c0 / cpd])


def findm(Z, R, n=None):
    """Latitudes and longitudes of the cell centres that are nonzero (or equal to n) in a raster.

    Cells are listed row by row from the north-west. Returns (lat, lon) vectors.

    Example: lat, lon = findm([[0, 1], [1, 0]], [1, 2, 0])
    """
    grid, ref = grid2d(Z), refvec(R)
    mask = (grid != 0) & ~np.isnan(grid) if n is None else grid == scalar(n, "n")
    lats, lons = grid_axes(grid.shape, ref)
    rows, cols = np.nonzero(mask)
    return lats[rows], lons[cols]


def filterm(lat, lon, Z, R, allowed):
    """Keep the points whose enclosing raster cell holds one of the allowed values.

    allowed is a scalar or list of cell values; points outside the raster are dropped.
    Returns the surviving (lat, lon) vectors.

    Example: lat, lon = filterm([1.5, 0.5], [0.5, 1.5], [[1, 2], [3, 4]], [1, 2, 0], [1, 4])
    """
    grid, ref = grid2d(Z), refvec(R)
    la, lo = np.broadcast_arrays(real(lat, "lat").ravel(), real(lon, "lon").ravel())
    values = _sample(grid, ref, la, lo, "nearest")
    keep = np.isin(values, real(allowed, "allowed").ravel())
    return la[keep], lo[keep]


def areamat(BW, R, ellipsoid=None):
    """Total surface area of the raster cells that are nonzero in BW.

    The area of each latitude band is exact for the sphere or ellipsoid (authalic formula); the default is
    the unit sphere, otherwise the area is in squared length units of the ellipsoid.

    Example: areamat([[1, 1], [0, 1]], [1, 2, 0])
    """
    mask = grid2d(BW, "BW") != 0
    ref = refvec(R)
    a, e = (1.0, 0.0) if ellipsoid is None else _ellipsoid(ellipsoid)
    rows = mask.shape[0]
    edges = np.deg2rad(ref[1] - np.arange(rows + 1) / ref[0])
    if np.any(np.abs(edges) > np.pi / 2 + 1e-12):
        raise ValueError("The raster extends beyond the poles")
    q = _authalic_q(np.sin(np.clip(edges, -np.pi / 2, np.pi / 2)), e)
    band = a * a * np.deg2rad(1.0 / ref[0]) * np.abs(q[:-1] - q[1:]) / 2
    return float(np.sum(mask.sum(axis=1) * band))


_SEA = np.array([[0.04, 0.10, 0.32], [0.16, 0.36, 0.66], [0.55, 0.80, 0.93]])
_LAND = np.array([[0.20, 0.55, 0.25], [0.72, 0.80, 0.42], [0.82, 0.68, 0.38], [0.56, 0.40, 0.27],
                  [0.66, 0.63, 0.61], [0.97, 0.97, 0.97]])


def _ramp(stops, count):
    positions = np.linspace(0, 1, len(stops))
    grid = np.linspace(0, 1, count)
    return np.column_stack([np.interp(grid, positions, stops[:, k]) for k in range(3)])


def demcmap(Z, ncolors=64):
    """Elevation colour map that puts sea level exactly at a colour boundary.

    Z is a raster or a [min, max] pair of elevations. The colours are split between water (blues, deepest
    first) and land (green through brown to white) in proportion to the elevation range, and every colour spans
    the same height. Returns (cmap, clim) with cmap as ncolors-by-3 RGB values in [0, 1] and clim the
    matching colour limits.

    Example: cmap, clim = demcmap([-500, 1500], 8)
    """
    values = np.asarray(Z)
    if values.dtype.kind not in "biuf" or not np.any(np.isfinite(values.astype(float))):
        raise ValueError("Z must contain finite elevations")
    values = values.astype(float)[np.isfinite(values.astype(float))]
    count = positive_count(ncolors, "ncolors")
    zmin, zmax = float(values.min()), float(values.max())
    if zmax == zmin:
        zmin, zmax = (zmin - 1, zmax) if zmin > 0 else (zmin, zmax + 1)
    if zmin >= 0:
        sea, land = 0, count
    elif zmax <= 0:
        sea, land = count, 0
    else:
        sea = int(np.clip(round(count * -zmin / (zmax - zmin)), 1, count - 1))
        land = count - sea
    step = max(-zmin / sea if sea else 0.0, zmax / land if land else 0.0)
    parts = []
    if sea:
        parts.append(_ramp(_SEA, sea))
    if land:
        parts.append(_ramp(_LAND, land))
    return np.vstack(parts), np.array([-sea * step, land * step])


def ind2rgb8(X, cmap):
    """Turn an indexed image and a colour map into an 8-bit RGB image.

    cmap is c-by-3 with values in [0, 1]. Unsigned integer indices count from zero, floating-point and signed
    indices from one; indices beyond the map use its end colours. Returns an unsigned 8-bit array.

    Example: ind2rgb8([[1, 2]], [[1, 0, 0], [0, 1, 0]])
    """
    rgb = np.asarray(ind2rgb(X, cmap), dtype=float)
    return np.rint(rgb * 255).astype(np.uint8)


def numeric_terrain_m34():
    return (geointerp, gradientm, los2, viewshed, mapprofile, geocrop, findm, filterm, areamat, demcmap, ind2rgb8)
