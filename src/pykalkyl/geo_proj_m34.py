"""Map projections with ellipsoidal formulas, coordinate reference descriptions, latitude converters (M34).

The forward and inverse equations are implemented from the published closed forms: Kruger n-series for the
transverse Mercator projection, and the standard Snyder/EPSG formulas for the other methods.
"""

import re

import numpy as np
from scipy import special

from .geo_common_m34 import angle_factor, flat_floats, real, scalar, shaped, wrap_pi, unit_vector, tangent_vector

# ---- ellipsoids ---------------------------------------------------------------------------------

_ELLIPSOID_TABLE = {
    "WGS 84": (6378137.0, 298.257223563),
    "GRS 1980": (6378137.0, 298.257222101),
    "Bessel 1841": (6377397.155, 299.1528128),
    "Airy 1830": (6377563.396, 299.3249646),
    "Clarke 1866": (6378206.4, 294.9786982138982),
    "International 1924": (6378388.0, 297.0),
    "Sphere 6378137": (6378137.0, float("inf")),
}


def _flat(invf):
    return 0.0 if not np.isfinite(invf) else 1.0 / invf


def _eccentricity(invf):
    f = _flat(invf)
    return float(np.sqrt(f * (2 - f)))


# ---- core latitude functions ---------------------------------------------------------------------

def _psi(phi, e):
    """Isometric latitude (radians)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return np.arcsinh(np.tan(phi)) - e * np.arctanh(e * np.sin(phi))


def _phi_from_psi(psi, e):
    s = np.tanh(psi)
    for _ in range(14):
        s = np.tanh(psi + e * np.arctanh(e * s))
    return np.arcsin(np.clip(s, -1.0, 1.0))


def _chi(phi, e):
    """Conformal latitude."""
    return np.arctan(np.sinh(_psi(phi, e)))


def _phi_from_chi(chi, e):
    with np.errstate(over="ignore"):
        return _phi_from_psi(np.arcsinh(np.tan(chi)), e)


def _q(phi, e):
    s = np.sin(phi)
    if e == 0:
        return 2 * s
    es = e * s
    return (1 - e * e) * (s / (1 - es * es) + np.arctanh(es) / e)


def _phi_from_q(q, e):
    qp = _q(np.pi / 2, e)
    q = np.clip(q, -qp * (1 - 1e-15), qp * (1 - 1e-15))
    phi = np.arcsin(q / qp)
    if e == 0:
        return phi
    for _ in range(12):
        s = np.sin(phi)
        es = e * s
        step = (1 - es * es) ** 2 / (2 * np.cos(phi)) * (q / (1 - e * e) - s / (1 - es * es)
                                                          - np.arctanh(es) / e)
        phi = np.clip(phi + step, -np.pi / 2, np.pi / 2)
    return phi


def _m(phi, e):
    return np.cos(phi) / np.sqrt(1 - (e * np.sin(phi)) ** 2)


# ---- transverse Mercator (Kruger series, sixth order) -------------------------------------------

def _kruger(e):
    b_over_a = np.sqrt(1 - e * e)
    n = (1 - b_over_a) / (1 + b_over_a)
    n2, n3, n4, n5, n6 = n ** 2, n ** 3, n ** 4, n ** 5, n ** 6
    rect = (1 + n2 / 4 + n4 / 64 + n6 / 256) / (1 + n)
    alpha = [
        n / 2 - 2 * n2 / 3 + 5 * n3 / 16 + 41 * n4 / 180 - 127 * n5 / 288 + 7891 * n6 / 37800,
        13 * n2 / 48 - 3 * n3 / 5 + 557 * n4 / 1440 + 281 * n5 / 630 - 1983433 * n6 / 1935360,
        61 * n3 / 240 - 103 * n4 / 140 + 15061 * n5 / 26880 + 167603 * n6 / 181440,
        49561 * n4 / 161280 - 179 * n5 / 168 + 6601661 * n6 / 7257600,
        34729 * n5 / 80640 - 3418889 * n6 / 1995840,
        212378941 * n6 / 319334400,
    ]
    beta = [
        n / 2 - 2 * n2 / 3 + 37 * n3 / 96 - n4 / 360 - 81 * n5 / 512 + 96199 * n6 / 604800,
        n2 / 48 + n3 / 15 - 437 * n4 / 1440 + 46 * n5 / 105 - 1118711 * n6 / 3870720,
        17 * n3 / 480 - 37 * n4 / 840 - 209 * n5 / 4480 + 5569 * n6 / 90720,
        4397 * n4 / 161280 - 11 * n5 / 504 - 830251 * n6 / 7257600,
        4583 * n5 / 161280 - 108847 * n6 / 3991680,
        20648693 * n6 / 638668800,
    ]
    return rect, alpha, beta


def _tm_forward(P, lat, lon):
    e = P["e"]
    rect, alpha, _ = _kruger(e)
    big_a = P["a"] * rect
    chi = _chi(lat, e)
    dl = wrap_pi(lon - P["lon0"])
    xi_p = np.arctan2(np.sin(chi), np.cos(chi) * np.cos(dl))
    eta_p = np.arctanh(np.clip(np.cos(chi) * np.sin(dl), -1 + 1e-16, 1 - 1e-16))
    xi, eta = xi_p.copy(), eta_p.copy()
    for j, a_j in enumerate(alpha, start=1):
        xi = xi + a_j * np.sin(2 * j * xi_p) * np.cosh(2 * j * eta_p)
        eta = eta + a_j * np.cos(2 * j * xi_p) * np.sinh(2 * j * eta_p)
    chi0 = _chi(P["lat0"], e)
    xi0 = chi0 + sum(a_j * np.sin(2 * j * chi0) for j, a_j in enumerate(alpha, start=1))
    return P["fe"] + P["k0"] * big_a * eta, P["fn"] + P["k0"] * big_a * (xi - xi0)


def _tm_inverse(P, x, y):
    e = P["e"]
    rect, alpha, beta = _kruger(e)
    big_a = P["a"] * rect
    chi0 = _chi(P["lat0"], e)
    xi0 = chi0 + sum(a_j * np.sin(2 * j * chi0) for j, a_j in enumerate(alpha, start=1))
    xi = (y - P["fn"]) / (P["k0"] * big_a) + xi0
    eta = (x - P["fe"]) / (P["k0"] * big_a)
    xi_p, eta_p = xi.copy(), eta.copy()
    for j, b_j in enumerate(beta, start=1):
        xi_p = xi_p - b_j * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        eta_p = eta_p - b_j * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xi_p) / np.cosh(eta_p))
    lon = P["lon0"] + np.arctan2(np.sinh(eta_p), np.cos(xi_p))
    return _phi_from_chi(chi, e), lon


# ---- Mercator ---------------------------------------------------------------------------------------

def _mercator_k0(P):
    if P.get("sp1") is not None:
        return float(_m(P["sp1"], P["e"]))
    return P["k0"]


def _mercator_forward(P, lat, lon):
    k0 = _mercator_k0(P)
    return (P["fe"] + P["a"] * k0 * (lon - P["lon0"]), P["fn"] + P["a"] * k0 * _psi(lat, P["e"]))


def _mercator_inverse(P, x, y):
    k0 = _mercator_k0(P)
    return (_phi_from_psi((y - P["fn"]) / (P["a"] * k0), P["e"]),
            P["lon0"] + (x - P["fe"]) / (P["a"] * k0))


# ---- Lambert conformal conic ------------------------------------------------------------------------

def _lcc_constants(P):
    e = P["e"]
    phi1 = P["sp1"] if P.get("sp1") is not None else P["lat0"]
    phi2 = P.get("sp2")
    if phi2 is None or abs(phi2 - phi1) < 1e-12:
        n = np.sin(phi1)
    else:
        n = (np.log(_m(phi1, e)) - np.log(_m(phi2, e))) / (-_psi(phi1, e) + _psi(phi2, e))
    big_f = _m(phi1, e) / (n * np.exp(-n * _psi(phi1, e)))
    scale = P["a"] * big_f * (P["k0"] if P.get("sp1") is None else 1.0)
    rho0 = scale * np.exp(-n * _psi(P["lat0"], e))
    return n, scale, rho0


def _lcc_forward(P, lat, lon):
    n, scale, rho0 = _lcc_constants(P)
    with np.errstate(over="ignore"):
        rho = scale * np.exp(-n * _psi(lat, P["e"]))
    theta = n * wrap_pi(lon - P["lon0"])
    return P["fe"] + rho * np.sin(theta), P["fn"] + rho0 - rho * np.cos(theta)


def _lcc_inverse(P, x, y):
    n, scale, rho0 = _lcc_constants(P)
    sign = np.sign(n)
    xp, yp = x - P["fe"], rho0 - (y - P["fn"])
    rho = sign * np.hypot(xp, yp)
    theta = np.arctan2(sign * xp, sign * yp)
    with np.errstate(divide="ignore"):
        psi = -np.log(rho / scale) / n
    return _phi_from_psi(psi, P["e"]), P["lon0"] + theta / n


# ---- Albers equal area ---------------------------------------------------------------------------

def _albers_constants(P):
    e = P["e"]
    phi1, phi2 = P["sp1"], P.get("sp2")
    if phi2 is None or abs(phi2 - phi1) < 1e-12:
        n = np.sin(phi1)
    else:
        n = (_m(phi1, e) ** 2 - _m(phi2, e) ** 2) / (_q(phi2, e) - _q(phi1, e))
    big_c = _m(phi1, e) ** 2 + n * _q(phi1, e)
    rho0 = P["a"] * np.sqrt(big_c - n * _q(P["lat0"], e)) / n
    return n, big_c, rho0


def _albers_forward(P, lat, lon):
    n, big_c, rho0 = _albers_constants(P)
    rho = P["a"] * np.sqrt(np.maximum(big_c - n * _q(lat, P["e"]), 0)) / n
    theta = n * wrap_pi(lon - P["lon0"])
    return P["fe"] + rho * np.sin(theta), P["fn"] + rho0 - rho * np.cos(theta)


def _albers_inverse(P, x, y):
    n, big_c, rho0 = _albers_constants(P)
    sign = np.sign(n)
    xp, yp = x - P["fe"], rho0 - (y - P["fn"])
    rho = np.hypot(xp, yp)
    q = (big_c - (rho * n / P["a"]) ** 2) / n
    theta = np.arctan2(sign * xp, sign * yp)
    return _phi_from_q(q, P["e"]), P["lon0"] + theta / n


# ---- polar stereographic ----------------------------------------------------------------------------

def _polar_factor(P):
    e = P["e"]
    if P.get("sp1") is not None:
        phi_f = abs(P["sp1"])
        return P["a"] * _m(phi_f, e) / np.exp(-_psi(phi_f, e))
    return 2 * P["a"] * P["k0"] / np.sqrt((1 + e) ** (1 + e) * (1 - e) ** (1 - e))


def _polar_forward(P, lat, lon):
    sign = 1.0 if P["lat0"] > 0 else -1.0
    with np.errstate(over="ignore"):
        rho = _polar_factor(P) * np.exp(-_psi(sign * lat, P["e"]))
    dl = wrap_pi(lon - P["lon0"])
    return P["fe"] + rho * np.sin(dl), P["fn"] - sign * rho * np.cos(dl)


def _polar_inverse(P, x, y):
    sign = 1.0 if P["lat0"] > 0 else -1.0
    xp, yp = x - P["fe"], y - P["fn"]
    rho = np.hypot(xp, yp)
    with np.errstate(divide="ignore"):
        psi = -np.log(rho / _polar_factor(P))
    return sign * _phi_from_psi(psi, P["e"]), P["lon0"] + np.arctan2(xp, -sign * yp)


# ---- Lambert azimuthal equal area -----------------------------------------------------------------

def _laea_constants(P):
    e = P["e"]
    qp = _q(np.pi / 2, e)
    beta0 = np.arcsin(_q(P["lat0"], e) / qp)
    rq = P["a"] * np.sqrt(qp / 2)
    d = P["a"] * _m(P["lat0"], e) / (rq * np.cos(beta0))
    return qp, beta0, rq, d


def _laea_forward(P, lat, lon):
    qp, beta0, rq, d = _laea_constants(P)
    beta = np.arcsin(np.clip(_q(lat, P["e"]) / qp, -1, 1))
    dl = wrap_pi(lon - P["lon0"])
    b = rq * np.sqrt(2 / np.maximum(1 + np.sin(beta0) * np.sin(beta) + np.cos(beta0) * np.cos(beta) * np.cos(dl),
                                    1e-300))
    return (P["fe"] + b * d * np.cos(beta) * np.sin(dl),
            P["fn"] + b / d * (np.cos(beta0) * np.sin(beta) - np.sin(beta0) * np.cos(beta) * np.cos(dl)))


def _laea_inverse(P, x, y):
    qp, beta0, rq, d = _laea_constants(P)
    xp, yp = x - P["fe"], y - P["fn"]
    rho = np.hypot(xp / d, d * yp)
    c = 2 * np.arcsin(np.clip(rho / (2 * rq), -1, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.arcsin(np.clip(np.cos(c) * np.sin(beta0) + np.where(
            rho > 0, d * yp * np.sin(c) * np.cos(beta0) / np.where(rho > 0, rho, 1), 0.0), -1, 1))
        lon = P["lon0"] + np.arctan2(xp * np.sin(c), d * rho * np.cos(beta0) * np.cos(c)
                                     - d * d * yp * np.sin(beta0) * np.sin(c))
    return _phi_from_q(qp * np.sin(beta), P["e"]), np.where(rho > 0, lon, P["lon0"])


_METHODS = {
    "TransverseMercator": (_tm_forward, _tm_inverse),
    "Mercator": (_mercator_forward, _mercator_inverse),
    "LambertConformalConic": (_lcc_forward, _lcc_inverse),
    "AlbersEqualArea": (_albers_forward, _albers_inverse),
    "PolarStereographic": (_polar_forward, _polar_inverse),
    "LambertAzimuthalEqualArea": (_laea_forward, _laea_inverse),
}

# ---- reference system table ---------------------------------------------------------------------------

_GEODETIC = {
    4326: ("WGS 84", "WGS 84", "WGS 84"),
    4269: ("NAD83", "North American Datum 1983", "GRS 1980"),
    4258: ("ETRS89", "European Terrestrial Reference System 1989", "GRS 1980"),
    4267: ("NAD27", "North American Datum 1927", "Clarke 1866"),
    4230: ("ED50", "European Datum 1950", "International 1924"),
    4314: ("DHDN", "Deutsches Hauptdreiecksnetz", "Bessel 1841"),
    4283: ("GDA94", "Geocentric Datum of Australia 1994", "GRS 1980"),
    7844: ("GDA2020", "Geocentric Datum of Australia 2020", "GRS 1980"),
    4619: ("SWEREF99", "SWEREF99", "GRS 1980"),
    4171: ("RGF93", "Reseau Geodesique Francais 1993", "GRS 1980"),
    4277: ("OSGB36", "Ordnance Survey of Great Britain 1936", "Airy 1830"),
    4312: ("MGI", "Militar-Geographische Institut", "Bessel 1841"),
}

_FIELDS = ("LatitudeOfOrigin", "CentralMeridian", "ScaleFactor", "StandardParallel1", "StandardParallel2",
           "FalseEasting", "FalseNorthing")


def _tm(name, ell, lon0, fe, fn=0.0, k0=0.9996, lat0=0.0):
    return (name, ell, "TransverseMercator", dict(LatitudeOfOrigin=lat0, CentralMeridian=lon0, ScaleFactor=k0,
                                                  FalseEasting=fe, FalseNorthing=fn))


def _lcc(name, ell, lat0, lon0, sp1, sp2, fe, fn):
    return (name, ell, "LambertConformalConic", dict(LatitudeOfOrigin=lat0, CentralMeridian=lon0,
                                                     StandardParallel1=sp1, StandardParallel2=sp2,
                                                     FalseEasting=fe, FalseNorthing=fn, ScaleFactor=1.0))


def _albers(name, ell, lat0, lon0, sp1, sp2, fe=0.0, fn=0.0):
    return (name, ell, "AlbersEqualArea", dict(LatitudeOfOrigin=lat0, CentralMeridian=lon0, StandardParallel1=sp1,
                                               StandardParallel2=sp2, FalseEasting=fe, FalseNorthing=fn,
                                               ScaleFactor=1.0))


_PROJECTED = {
    3857: ("WGS 84 / Pseudo-Mercator", "Sphere 6378137", "Mercator",
           dict(LatitudeOfOrigin=0.0, CentralMeridian=0.0, ScaleFactor=1.0, FalseEasting=0.0, FalseNorthing=0.0)),
    3395: ("WGS 84 / World Mercator", "WGS 84", "Mercator",
           dict(LatitudeOfOrigin=0.0, CentralMeridian=0.0, ScaleFactor=1.0, FalseEasting=0.0, FalseNorthing=0.0)),
    3035: ("ETRS89-extended / LAEA Europe", "GRS 1980", "LambertAzimuthalEqualArea",
           dict(LatitudeOfOrigin=52.0, CentralMeridian=10.0, FalseEasting=4321000.0, FalseNorthing=3210000.0,
                ScaleFactor=1.0)),
    3034: _lcc("ETRS89-extended / LCC Europe", "GRS 1980", 52.0, 10.0, 35.0, 65.0, 4000000.0, 2800000.0),
    3413: ("WGS 84 / NSIDC Sea Ice Polar Stereographic North", "WGS 84", "PolarStereographic",
           dict(LatitudeOfOrigin=90.0, CentralMeridian=-45.0, StandardParallel1=70.0, FalseEasting=0.0,
                FalseNorthing=0.0, ScaleFactor=1.0)),
    3031: ("WGS 84 / Antarctic Polar Stereographic", "WGS 84", "PolarStereographic",
           dict(LatitudeOfOrigin=-90.0, CentralMeridian=0.0, StandardParallel1=-71.0, FalseEasting=0.0,
                FalseNorthing=0.0, ScaleFactor=1.0)),
    32661: ("WGS 84 / UPS North (N,E)", "WGS 84", "PolarStereographic",
            dict(LatitudeOfOrigin=90.0, CentralMeridian=0.0, ScaleFactor=0.994, FalseEasting=2000000.0,
                 FalseNorthing=2000000.0)),
    32761: ("WGS 84 / UPS South (N,E)", "WGS 84", "PolarStereographic",
            dict(LatitudeOfOrigin=-90.0, CentralMeridian=0.0, ScaleFactor=0.994, FalseEasting=2000000.0,
                 FalseNorthing=2000000.0)),
    2154: _lcc("RGF93 v1 / Lambert-93", "GRS 1980", 46.5, 3.0, 49.0, 44.0, 700000.0, 6600000.0),
    5070: _albers("NAD83 / Conus Albers", "GRS 1980", 23.0, -96.0, 29.5, 45.5),
    3338: _albers("NAD83 / Alaska Albers", "GRS 1980", 50.0, -154.0, 55.0, 65.0),
    3577: _albers("GDA94 / Australian Albers", "GRS 1980", 0.0, 132.0, -18.0, -36.0),
    3112: _lcc("GDA94 / Geoscience Australia Lambert", "GRS 1980", 0.0, 134.0, -18.0, -36.0, 0.0, 0.0),
    3416: _lcc("ETRS89 / Austria Lambert", "GRS 1980", 47.5, 13.0 + 1 / 3, 49.0, 46.0, 400000.0, 400000.0),
    3006: _tm("SWEREF99 TM", "GRS 1980", 15.0, 500000.0),
    3067: _tm("ETRS89 / TM35FIN(E,N)", "GRS 1980", 27.0, 500000.0),
    2193: _tm("NZGD2000 / New Zealand Transverse Mercator 2000", "GRS 1980", 173.0, 1600000.0, 10000000.0),
    3003: _tm("Monte Mario / Italy zone 1", "International 1924", 9.0, 1500000.0),
}
for _zone, _lon in ((2, 6.0), (3, 9.0), (4, 12.0), (5, 15.0)):
    _PROJECTED[31464 + _zone] = _tm(f"DHDN / 3-degree Gauss-Kruger zone {_zone}", "Bessel 1841", _lon,
                                    _zone * 1e6 + 500000.0, 0.0, 1.0)


def _utm_entry(code):
    if 32601 <= code <= 32660 or 32701 <= code <= 32760:
        north = code < 32700
        zone = code - (32600 if north else 32700)
        return _tm(f"WGS 84 / UTM zone {zone}{'N' if north else 'S'}", "WGS 84", zone * 6.0 - 183.0, 500000.0,
                   0.0 if north else 10000000.0)
    if 25828 <= code <= 25838:
        zone = code - 25800
        return _tm(f"ETRS89 / UTM zone {zone}N", "GRS 1980", zone * 6.0 - 183.0, 500000.0)
    if 26901 <= code <= 26923:
        zone = code - 26900
        return _tm(f"NAD83 / UTM zone {zone}N", "GRS 1980", zone * 6.0 - 183.0, 500000.0)
    return None


def _code_of(code):
    if isinstance(code, str):
        match = re.fullmatch(r"\s*(?:EPSG\s*:\s*)?(\d+)\s*", code, flags=re.IGNORECASE)
        if not match:
            raise ValueError("Use an EPSG code such as 32633 or 'EPSG:32633'")
        return int(match.group(1))
    if isinstance(code, (bool, np.bool_)) or not isinstance(code, (int, float, np.integer, np.floating)) \
            or code != int(code):
        raise ValueError("Use an EPSG code such as 32633 or 'EPSG:32633'")
    return int(code)


def _projected_entry(code):
    return _PROJECTED.get(code) or _utm_entry(code)


def _ellipsoid_fields(ell):
    a, invf = _ELLIPSOID_TABLE[ell]
    return {"Ellipsoid": ell, "SemimajorAxis": a, "InverseFlattening": invf, "Eccentricity": _eccentricity(invf)}


def geocrs(code):
    """Describe a geographic coordinate reference system from a supported EPSG code.

    Supported codes include 4326, 4269, 4258, 4267, 4230, 4314, 4283, 7844, 4619, 4171, 4277 and 4312 (the
    ellipsoid of each datum, in metres). Returns a dictionary with the name, datum, ellipsoid and axes.

    Example: geocrs("EPSG:4258")
    """
    number = _code_of(code)
    if number not in _GEODETIC:
        raise ValueError(f"EPSG:{number} is not a supported geographic reference system")
    name, datum, ell = _GEODETIC[number]
    result = {"Type": "geographic", "Name": name, "Code": number, "Datum": datum}
    result.update(_ellipsoid_fields(ell))
    return result


def projcrs(code):
    """Describe a projected coordinate reference system by EPSG code or by a parameter dictionary.

    Supported codes cover the UTM zones of WGS 84 (326xx, 327xx), ETRS89 (25828-25838) and NAD83
    (26901-26923), plus 3857, 3395, 3035, 3034, 3413, 3031, 32661, 32761, 2154, 5070, 3338, 3577, 3112,
    3416, 3006, 3067, 2193, 3003 and 31466-31469. A dictionary with Projection (TransverseMercator, Mercator,
    LambertConformalConic, AlbersEqualArea, PolarStereographic or LambertAzimuthalEqualArea), an Ellipsoid name
    or SemimajorAxis with InverseFlattening, and the usual parameters in degrees and metres is checked and
    completed. Returns the dictionary used by projfwd and projinv.

    Example: projcrs(32633)
    """
    if isinstance(code, dict):
        return _custom_crs(code)
    number = _code_of(code)
    entry = _projected_entry(number)
    if entry is None:
        raise ValueError(f"EPSG:{number} is not a supported projected reference system")
    name, ell, method, params = entry
    result = {"Type": "projected", "Name": name, "Code": number, "Projection": method}
    result.update(_ellipsoid_fields(ell))
    result.update({key: float(value) for key, value in params.items()})
    result.setdefault("ScaleFactor", 1.0)
    return result


def _custom_crs(spec):
    method = spec.get("Projection")
    if method not in _METHODS:
        raise ValueError("Projection must be one of " + ", ".join(sorted(_METHODS)))
    if "Ellipsoid" in spec and spec["Ellipsoid"] in _ELLIPSOID_TABLE:
        fields = _ellipsoid_fields(spec["Ellipsoid"])
    else:
        a = scalar(spec.get("SemimajorAxis", np.nan), "SemimajorAxis")
        invf = float(np.asarray(spec.get("InverseFlattening", np.inf), dtype=float))
        if a <= 0 or not invf >= 1:
            raise ValueError("Give a known Ellipsoid name or SemimajorAxis > 0 with InverseFlattening >= 1")
        fields = {"Ellipsoid": "custom", "SemimajorAxis": a, "InverseFlattening": invf,
                  "Eccentricity": _eccentricity(invf)}
    defaults = dict(LatitudeOfOrigin=0.0, CentralMeridian=0.0, ScaleFactor=1.0, FalseEasting=0.0, FalseNorthing=0.0)
    result = {"Type": "projected", "Name": str(spec.get("Name", "custom")), "Code": None, "Projection": method}
    result.update(fields)
    for key in _FIELDS:
        if key in spec and spec[key] is not None:
            result[key] = scalar(spec[key], key)
        elif key in defaults:
            result[key] = defaults[key]
    _validate(result)
    return result


def _validate(crs):
    method = crs["Projection"]
    if abs(crs["LatitudeOfOrigin"]) > 90:
        raise ValueError("LatitudeOfOrigin must lie within +-90 degrees")
    if crs["ScaleFactor"] <= 0:
        raise ValueError("ScaleFactor must be positive")
    if method in ("LambertConformalConic", "AlbersEqualArea"):
        sp1 = crs.get("StandardParallel1")
        if method == "AlbersEqualArea" and sp1 is None:
            raise ValueError("AlbersEqualArea needs StandardParallel1")
        phi1 = sp1 if sp1 is not None else crs["LatitudeOfOrigin"]
        if abs(phi1) >= 90 or abs(phi1) < 1e-9 and crs.get("StandardParallel2") is None:
            raise ValueError("Standard parallels must lie strictly between the poles and the equator is not allowed "
                             "as the only standard parallel")
        sp2 = crs.get("StandardParallel2")
        if sp2 is not None and (abs(sp2) >= 90 or abs(phi1 + sp2) < 1e-9):
            raise ValueError("The standard parallels must not be symmetric about the equator")
    if method == "PolarStereographic" and abs(crs["LatitudeOfOrigin"]) != 90:
        raise ValueError("PolarStereographic needs LatitudeOfOrigin = +90 or -90")


def _engine(proj):
    crs = proj if isinstance(proj, dict) and "Projection" in proj else None
    if crs is None:
        crs = projcrs(proj)
    if crs.get("Type") != "projected" or crs["Projection"] not in _METHODS:
        raise ValueError("proj must come from projcrs (a projected reference system)")
    _validate(crs)
    rad = np.pi / 180.0
    params = {
        "a": float(crs["SemimajorAxis"]), "e": _eccentricity(float(crs["InverseFlattening"])),
        "lat0": crs["LatitudeOfOrigin"] * rad, "lon0": crs["CentralMeridian"] * rad,
        "k0": float(crs.get("ScaleFactor", 1.0)),
        "sp1": None if crs.get("StandardParallel1") is None else crs["StandardParallel1"] * rad,
        "sp2": None if crs.get("StandardParallel2") is None else crs["StandardParallel2"] * rad,
        "fe": float(crs.get("FalseEasting", 0.0)), "fn": float(crs.get("FalseNorthing", 0.0)),
    }
    return _METHODS[crs["Projection"]], params


def projfwd(proj, lat, lon):
    """Project geodetic latitude and longitude (degrees) to plane x (easting) and y (northing) in metres.

    proj is a dictionary from projcrs or an EPSG code. Coordinates refer to the geodetic datum of the
    projected system; no datum shift is applied. Returns (x, y).

    Example: x, y = projfwd(32633, 48.2, 16.37)
    """
    (forward, _), params = _engine(proj)
    la, lo = np.broadcast_arrays(real(lat, "lat"), real(lon, "lon"))
    if np.any(np.abs(la) > 90):
        raise ValueError("Latitudes must lie within +-90 degrees")
    x, y = forward(params, np.deg2rad(la), np.deg2rad(lo))
    return shaped(x), shaped(y)


def projinv(proj, x, y):
    """Convert plane x (easting) and y (northing) in metres back to geodetic latitude and longitude (degrees).

    Inverse of projfwd for the same system. Returns (lat, lon) with longitude in [-180, 180).

    Example: lat, lon = projinv(32633, 600000, 5340000)
    """
    (_, inverse), params = _engine(proj)
    xx, yy = np.broadcast_arrays(real(x, "x"), real(y, "y"))
    lat, lon = inverse(params, xx, yy)
    return shaped(np.rad2deg(lat)), shaped(np.rad2deg(wrap_pi(lon)))


def projlist(kind="projections"):
    """List what the projection engine offers: 'projections' (method names) or 'codes' (EPSG systems).

    Example: projlist("projections")
    """
    if not isinstance(kind, str) or kind.lower() not in ("projections", "codes"):
        raise ValueError("kind must be 'projections' or 'codes'")
    if kind.lower() == "projections":
        return sorted(_METHODS)
    codes = sorted(_PROJECTED) + [32601, 32660, 32701, 32760, 25828, 25838, 26901, 26923]
    labels = []
    for number in sorted(set(codes)):
        labels.append(f"EPSG:{number} {_projected_entry(number)[0]}")
    return labels


# ---- latitude converters -------------------------------------------------------------------------------

def _meridian_length(phi, e):
    """Meridian arc length from the equator divided by the semimajor axis."""
    if e == 0:
        return phi
    s = np.sin(phi)
    return special.ellipeinc(phi, e * e) - e * e * s * np.cos(phi) / np.sqrt(1 - (e * s) ** 2)


def _phi_from_meridian(m, e):
    quarter = _meridian_length(np.pi / 2, e)
    target = m
    phi = np.clip(m / quarter * np.pi / 2, -np.pi / 2, np.pi / 2)
    if e == 0:
        return target
    for _ in range(12):
        s = np.sin(phi)
        phi = np.clip(phi - (_meridian_length(phi, e) - target) * (1 - (e * s) ** 2) ** 1.5 / (1 - e * e),
                      -np.pi / 2, np.pi / 2)
    return phi


def _converter_inputs(ellipsoid, lat, direction, angleUnit):
    k = angle_factor(angleUnit)
    if ellipsoid is None:
        e = _eccentricity(_ELLIPSOID_TABLE["WGS 84"][1])
        a = _ELLIPSOID_TABLE["WGS 84"][0]
    elif isinstance(ellipsoid, dict):
        if "SemimajorAxis" not in ellipsoid or "Eccentricity" not in ellipsoid:
            raise ValueError("The ellipsoid dictionary needs SemimajorAxis and Eccentricity")
        a, e = float(ellipsoid["SemimajorAxis"]), float(ellipsoid["Eccentricity"])
    else:
        pair = flat_floats(ellipsoid, "ellipsoid")
        if pair.size != 2:
            raise ValueError("ellipsoid must be [semimajor, eccentricity] or a spheroid dictionary")
        a, e = float(pair[0]), float(pair[1])
    if a <= 0 or not 0 <= e < 1:
        raise ValueError("The ellipsoid needs a positive semimajor axis and an eccentricity in [0, 1)")
    if not isinstance(direction, str) or direction.lower() not in ("forward", "inverse"):
        raise ValueError("direction must be 'forward' or 'inverse'")
    return a, e, k, direction.lower() == "forward", (None if lat is None else real(lat, "lat") * k)


def _converter(name, forward_fn, inverse_fn):
    def convert(ellipsoid=None, lat=None, direction="forward", angleUnit="degrees"):
        a, e, k, forward, phi = _converter_inputs(ellipsoid, lat, direction, angleUnit)
        if phi is None:
            return {"Type": name, "SemimajorAxis": a, "Eccentricity": e}
        angular = name != "IsometricLatitudeConverter" or forward
        if angular and np.any(np.abs(phi) > np.pi / 2 + 1e-12):
            raise ValueError("Latitudes must lie within +-90 degrees")
        if angular:
            phi = np.clip(phi, -np.pi / 2, np.pi / 2)
        return shaped((forward_fn(phi, e) if forward else inverse_fn(phi, e)) / k)

    convert.__name__ = name
    return convert


def _isometric_inverse(psi_deg_rad, e):
    return _phi_from_psi(psi_deg_rad, e)


AuthalicLatitudeConverter = _converter(
    "AuthalicLatitudeConverter",
    lambda phi, e: np.arcsin(np.clip(_q(phi, e) / _q(np.pi / 2, e), -1, 1)),
    lambda beta, e: _phi_from_q(_q(np.pi / 2, e) * np.sin(beta), e))
AuthalicLatitudeConverter.__doc__ = """Convert between geodetic and authalic latitude on an ellipsoid.

The ellipsoid is [semimajor, eccentricity] or a spheroid dictionary (default WGS 84). Called with only the
ellipsoid it returns a description of the converter; with lat it converts the angles (degrees, or radians via
angleUnit). direction 'forward' maps geodetic to authalic latitude, 'inverse' the other way.

Example: AuthalicLatitudeConverter([6378137, 0.0818191908426], 45)
"""

ConformalLatitudeConverter = _converter(
    "ConformalLatitudeConverter", lambda phi, e: _chi(phi, e), lambda chi, e: _phi_from_chi(chi, e))
ConformalLatitudeConverter.__doc__ = """Convert between geodetic and conformal latitude on an ellipsoid.

The ellipsoid is [semimajor, eccentricity] or a spheroid dictionary (default WGS 84). Called with only the
ellipsoid it returns a description of the converter; with lat it converts the angles (degrees, or radians via
angleUnit). direction 'forward' maps geodetic to conformal latitude, 'inverse' the other way.

Example: ConformalLatitudeConverter([6378137, 0.0818191908426], 45)
"""

IsometricLatitudeConverter = _converter(
    "IsometricLatitudeConverter", lambda phi, e: _psi(phi, e), lambda psi, e: _phi_from_psi(psi, e))
IsometricLatitudeConverter.__doc__ = """Convert between geodetic and isometric latitude on an ellipsoid.

The isometric latitude is the northing of the unit Mercator projection, returned as an angle-like value (in
the angle unit, growing without bound towards the poles). The ellipsoid is [semimajor, eccentricity] or a
spheroid dictionary (default WGS 84); with only the ellipsoid a description is returned. direction 'forward'
maps geodetic to isometric latitude, 'inverse' the other way.

Example: IsometricLatitudeConverter([6378137, 0.0818191908426], 45)
"""

RectifyingLatitudeConverter = _converter(
    "RectifyingLatitudeConverter",
    lambda phi, e: np.pi / 2 * _meridian_length(phi, e) / _meridian_length(np.pi / 2, e),
    lambda mu, e: _phi_from_meridian(mu / (np.pi / 2) * _meridian_length(np.pi / 2, e), e))
RectifyingLatitudeConverter.__doc__ = """Convert between geodetic and rectifying latitude on an ellipsoid.

The rectifying latitude is proportional to the meridian arc length from the equator. The ellipsoid is
[semimajor, eccentricity] or a spheroid dictionary (default WGS 84); with only the ellipsoid a description is
returned, otherwise the angles in lat (degrees, or radians via angleUnit) are converted. direction 'forward'
maps geodetic to rectifying latitude, 'inverse' the other way.

Example: RectifyingLatitudeConverter([6378137, 0.0818191908426], 45)
"""


# ---- rotated coordinate frames ----------------------------------------------------------------------

def _frame(origin, k):
    o = flat_floats(origin, "origin", 3) * k
    x_axis = unit_vector(o[0], o[1])
    z_axis = tangent_vector(np.asarray(o[0]), np.asarray(o[1]), np.asarray(o[2]))
    y_axis = np.cross(z_axis, x_axis)
    return np.vstack([x_axis, y_axis, z_axis])


def rotatem(lat, lon, origin, direction="forward", units="degrees"):
    """Rotate geographic coordinates into a frame centered on a new origin with a chosen orientation.

    origin is [lat, lon, orientation]: it becomes the point (0, 0) of the new frame, and the new north pole
    lies 90 degrees away from it along the heading 'orientation' (0 keeps north to the north). direction
    'forward' converts to the new frame, 'inverse' converts back. Returns (lat, lon).

    Example: lat, lon = rotatem(10, 20, [10, 20, 0])
    """
    k = angle_factor(units)
    if not isinstance(direction, str) or direction.lower() not in ("forward", "inverse"):
        raise ValueError("direction must be 'forward' or 'inverse'")
    matrix = _frame(origin, k)
    la, lo = np.broadcast_arrays(real(lat, "lat") * k, real(lon, "lon") * k)
    vec = unit_vector(la, lo)
    moved = vec @ matrix.T if direction.lower() == "forward" else vec @ matrix
    new_lat = np.arcsin(np.clip(moved[..., 2], -1, 1))
    new_lon = np.arctan2(moved[..., 1], moved[..., 0])
    return shaped(new_lat / k), shaped(new_lon / k)


def numeric_proj_m34():
    return (projcrs, geocrs, projfwd, projinv, projlist, AuthalicLatitudeConverter, ConformalLatitudeConverter,
            IsometricLatitudeConverter, RectifyingLatitudeConverter, rotatem)
