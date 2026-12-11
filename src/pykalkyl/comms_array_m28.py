"""Phased-array, radar and sensor-geometry helpers plus robotics and navigation transform utilities."""

import numpy as np

from .comms_aero_m28 import _A, _E2, _origin, _radii, ecef2lla, lla2ecef
from .comms_util_m28 import positive, real, ret, rows3, scalar
from .robotics_transforms import _layout
from .statistical_learning import _outputs

_C, _K, _RE = 299792458.0, 1.380649e-23, 6371000.0


def physconst(name):
    """Return a physical constant in SI units: 'LightSpeed', 'Boltzmann' or 'EarthRadius'.

    Example: physconst('LightSpeed')
    """
    table = {"lightspeed": _C, "boltzmann": _K, "earthradius": _RE}
    key = str(name).replace(" ", "").lower()
    if key not in table:
        raise ValueError("Name must be 'LightSpeed', 'Boltzmann' or 'EarthRadius'")
    return table[key]


def _speed(c):
    return _C if c is None else scalar(positive(c, "Propagation speed"))


def freq2wavelen(freq, c=None):
    """Convert frequency in hertz to wavelength in metres (default propagation speed is the speed of light).

    Example: freq2wavelen(1e9)
    """
    return ret(_speed(c) / positive(freq, "Frequency"))


def wavelen2freq(lam, c=None):
    """Convert wavelength in metres to frequency in hertz.

    Example: wavelen2freq(0.3)
    """
    return ret(_speed(c) / positive(lam, "Wavelength"))


def dop2speed(Doppler_shift, wavelength):
    """Convert two-way Doppler shift in hertz to radial speed in m/s.

    Example: dop2speed(1000, 0.03)
    """
    return ret(real(Doppler_shift, "Doppler shift") * positive(wavelength, "Wavelength") / 2)


def speed2dop(radial_speed, wavelength):
    """Convert radial speed in m/s to two-way Doppler shift in hertz.

    Example: speed2dop(15, 0.03)
    """
    return ret(2 * real(radial_speed, "Radial speed") / positive(wavelength, "Wavelength"))


def noisepow(bw, nf, reftemp):
    """Return receiver noise power in watts: k * reftemp * bw * 10^(nf/10).

    bw is the noise bandwidth in hertz, nf the noise figure in dB and reftemp the reference temperature in kelvin.

    Example: noisepow(1e6, 3, 290)
    """
    return ret(_K * positive(reftemp, "Reference temperature") * positive(bw, "Bandwidth")
               * 10 ** (real(nf, "Noise figure") / 10))


def systemp(nf, reftemp=290):
    """Return the effective noise temperature in kelvin for a noise figure in dB: reftemp * (10^(nf/10) - 1).

    Example: systemp(3)
    """
    return ret(scalar(positive(reftemp, "Reference temperature")) * (10 ** (real(nf, "Noise figure") / 10) - 1))


def fspl(R, lambda_):
    """Return free-space path loss in dB: 20*log10(4*pi*R/lambda).

    Example: fspl(1000, 0.3)
    """
    return ret(20 * np.log10(4 * np.pi * positive(R, "Range") / positive(lambda_, "Wavelength")))


def range2time(r, c=None):
    """Convert one-way target range in metres to round-trip delay in seconds.

    Example: range2time(1500)
    """
    return ret(2 * real(r, "Range") / _speed(c))


def time2range(t, c=None):
    """Convert round-trip delay in seconds to one-way range in metres.

    Example: time2range(1e-5)
    """
    return ret(real(t, "Time") * _speed(c) / 2)


def bw2rangeres(bw, c=None):
    """Convert signal bandwidth in hertz to range resolution c/(2*bw) in metres.

    Example: bw2rangeres(1e6)
    """
    return ret(_speed(c) / (2 * positive(bw, "Bandwidth")))


def rangeres2bw(rangeres, c=None):
    """Convert range resolution in metres to the required bandwidth c/(2*res) in hertz.

    Example: rangeres2bw(150)
    """
    return ret(_speed(c) / (2 * positive(rangeres, "Range resolution")))


def range2beat(r, slope, c=None):
    """Return the FMCW beat frequency 2*slope*r/c in hertz for a sweep slope in Hz/s.

    Example: range2beat(100, 1e12)
    """
    return ret(2 * real(slope, "Sweep slope") * real(r, "Range") / _speed(c))


def beat2range(fb, slope, c=None):
    """Return the range c*fb/(2*slope) in metres for a beat frequency in hertz and sweep slope in Hz/s.

    Example: beat2range(666.7, 1e9)
    """
    return ret(_speed(c) * real(fb, "Beat frequency") / (2 * positive(slope, "Sweep slope")))


def fraunhoferdist(d, lambda_):
    """Return the far-field (Fraunhofer) distance 2*d^2/lambda in metres for aperture size d.

    Example: fraunhoferdist(1, 0.03)
    """
    return ret(2 * positive(d, "Aperture size") ** 2 / positive(lambda_, "Wavelength"))


def aperture2gain(A, lambda_):
    """Return the antenna gain in dB for effective aperture A (m^2): 10*log10(4*pi*A/lambda^2).

    Example: aperture2gain(1, 0.03)
    """
    return ret(10 * np.log10(4 * np.pi * positive(A, "Aperture") / positive(lambda_, "Wavelength") ** 2))


def gain2aperture(G, lambda_):
    """Return the effective aperture in m^2 for antenna gain in dB: lambda^2 * 10^(G/10) / (4*pi).

    Example: gain2aperture(40, 0.03)
    """
    return ret(positive(lambda_, "Wavelength") ** 2 * 10 ** (real(G, "Gain") / 10) / (4 * np.pi))


def albersheim(prob_det, prob_fa, N=1):
    """Return the required single-pulse-equivalent SNR in dB from Albersheim's equation.

    N is the number of noncoherently integrated pulses.

    Example: albersheim(0.9, 1e-6)
    """
    pd, pfa, n = real(prob_det, "Pd"), real(prob_fa, "Pfa"), positive(N, "N")
    if np.any((pd <= 0) | (pd >= 1)) or np.any((pfa <= 0) | (pfa >= 1)):
        raise ValueError("Probabilities must be strictly between 0 and 1")
    a, b = np.log(0.62 / pfa), np.log(pd / (1 - pd))
    return ret(-5 * np.log10(n) + (6.2 + 4.54 / np.sqrt(n + 0.44)) * np.log10(a + 0.12 * a * b + 1.7 * b))


def val2ind(val, delta, x0=0):
    """Return one-based indices of the uniform grid x0 + (k-1)*delta nearest to val.

    Example: val2ind(0.32, 0.1)
    """
    d = scalar(positive(delta, "delta"))
    return ret(np.floor((real(val, "Value") - scalar(x0, "x0")) / d + 0.5) + 1)


def unigrid(start, step, stop, interval="[)"):
    """Return the uniform grid start:step:stop; interval '[)' (default) excludes stop, '[]' includes it.

    Example: unigrid(0, 0.25, 1)
    """
    a, s, b = scalar(start, "start"), scalar(step, "step"), scalar(stop, "stop")
    if s <= 0 or b <= a:
        raise ValueError("Require step > 0 and stop > start")
    if interval not in ("[)", "[]"):
        raise ValueError("interval must be '[)' or '[]'")
    count = int(np.floor((b - a) / s + 1e-9)) + 1 if interval == "[]" else int(np.ceil((b - a) / s - 1e-9))
    return a + s * np.arange(count)


def _pairs(x, label):
    a = real(x, label)
    if a.ndim == 1 and a.size == 2:
        return a.reshape(2, 1), True
    if a.ndim != 2 or a.shape[0] != 2:
        raise ValueError(f"{label} must be a 2-by-N matrix of angle pairs")
    return a, False


def _pair_out(a, b, flat):
    out = np.vstack((a, b))
    return out.reshape(2) if flat else out


def azel2uv(azel):
    """Convert 2-by-N azimuth/elevation pairs (degrees) to u/v direction cosines.

    Example: azel2uv([30, 20])
    """
    a, flat = _pairs(azel, "azel")
    az, el = np.radians(a)
    return _pair_out(np.cos(el) * np.sin(az), np.sin(el), flat)


def uv2azel(uv):
    """Convert 2-by-N u/v direction cosines (u^2 + v^2 <= 1) to azimuth/elevation pairs in degrees.

    Example: uv2azel([0.3, 0.2])
    """
    a, flat = _pairs(uv, "uv")
    u, v = a
    if np.any(u ** 2 + v ** 2 > 1 + 1e-12):
        raise ValueError("u^2 + v^2 must not exceed 1")
    el = np.arcsin(np.clip(v, -1, 1))
    return _pair_out(np.degrees(np.arcsin(np.clip(u / np.cos(el), -1, 1))), np.degrees(el), flat)


def phitheta2uv(phitheta):
    """Convert 2-by-N [phi; theta] pairs (degrees) to u/v: u = sin(theta)cos(phi), v = sin(theta)sin(phi).

    Example: phitheta2uv([45, 30])
    """
    a, flat = _pairs(phitheta, "phitheta")
    phi, theta = np.radians(a)
    return _pair_out(np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), flat)


def uv2phitheta(uv):
    """Convert 2-by-N u/v direction cosines to [phi; theta] pairs in degrees.

    Example: uv2phitheta([0.3, 0.2])
    """
    a, flat = _pairs(uv, "uv")
    u, v = a
    if np.any(u ** 2 + v ** 2 > 1 + 1e-12):
        raise ValueError("u^2 + v^2 must not exceed 1")
    return _pair_out(np.degrees(np.arctan2(v, u)), np.degrees(np.arcsin(np.sqrt(np.clip(u ** 2 + v ** 2, 0, 1)))), flat)


def azel2phitheta(azel):
    """Convert 2-by-N azimuth/elevation pairs to [phi; theta] pairs in degrees (phi = atan2(tan(el), sin(az))).

    Example: azel2phitheta([30, 20])
    """
    a, flat = _pairs(azel, "azel")
    az, el = np.radians(a)
    w = np.cos(el) * np.cos(az)
    return _pair_out(np.degrees(np.arctan2(np.sin(el), np.cos(el) * np.sin(az))),
                     np.degrees(np.arccos(np.clip(w, -1, 1))), flat)


def phitheta2azel(phitheta):
    """Convert 2-by-N [phi; theta] pairs (degrees) to azimuth/elevation pairs in degrees.

    Example: phitheta2azel([45, 30])
    """
    a, flat = _pairs(phitheta, "phitheta")
    phi, theta = np.radians(a)
    el = np.arcsin(np.sin(theta) * np.sin(phi))
    az = np.arctan2(np.sin(theta) * np.cos(phi), np.cos(theta))
    return _pair_out(np.degrees(az), np.degrees(el), flat)


def steervec(pos, ang):
    """Return the N-by-M narrowband steering matrix exp(j*2*pi*pos'*u) for element positions in wavelengths.

    pos is 1-by-N (elements along the y axis) or 3-by-N; ang is 1-by-M azimuths or 2-by-M azimuth/elevation
    pairs in degrees; u is the unit direction (cos el cos az, cos el sin az, sin el).

    Example: steervec([0, 0.5, 1, 1.5], [0, 30])
    """
    p = real(pos, "Element positions")
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.ndim != 2 or p.shape[0] not in (1, 3):
        raise ValueError("Element positions must be 1-by-N or 3-by-N")
    if p.shape[0] == 1:
        p = np.vstack((np.zeros_like(p), p, np.zeros_like(p)))
    a = real(ang, "Angles")
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.ndim != 2 or a.shape[0] not in (1, 2):
        raise ValueError("Angles must be 1-by-M or 2-by-M")
    az = np.radians(a[0])
    el = np.radians(a[1]) if a.shape[0] == 2 else np.zeros_like(az)
    u = np.vstack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)))
    return np.exp(2j * np.pi * (p.T @ u))


def _basis(az, el, n):
    az, el = np.broadcast_to(np.radians(real(az, "az")).ravel(), (n,)), np.broadcast_to(np.radians(real(el, "el")).ravel(), (n,))
    r = np.vstack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)))
    a = np.vstack((-np.sin(az), np.cos(az), np.zeros(n)))
    e = np.vstack((-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)))
    return a, e, r


def _vectors(v):
    a = real(v, "Vectors")
    if a.ndim == 1 and a.size == 3:
        return a.reshape(3, 1), True
    if a.ndim != 2 or a.shape[0] != 3:
        raise ValueError("Vectors must be 3-by-N")
    return a, False


def cart2sphvec(vr, az, el):
    """Return [V_az; V_el; V_r] components of 3-by-N Cartesian vectors in the spherical basis at az/el (degrees).

    Example: cart2sphvec([1, 0, 0], 0, 0)
    """
    v, flat = _vectors(vr)
    a, e, r = _basis(az, el, v.shape[1])
    out = np.vstack((np.sum(v * a, 0), np.sum(v * e, 0), np.sum(v * r, 0)))
    return out.ravel() if flat else out


def sph2cartvec(vs, az, el):
    """Return Cartesian components of 3-by-N spherical-basis vectors [V_az; V_el; V_r] at az/el (degrees).

    Example: sph2cartvec([0, 0, 1], 90, 0)
    """
    v, flat = _vectors(vs)
    a, e, r = _basis(az, el, v.shape[1])
    out = v[0] * a + v[1] * e + v[2] * r
    return out.ravel() if flat else out


def rotx(a):
    """Return the 3-by-3 right-handed rotation matrix about the x axis for an angle in degrees.

    Example: rotx(90)
    """
    t = np.radians(scalar(a, "angle"))
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty(a):
    """Return the 3-by-3 right-handed rotation matrix about the y axis for an angle in degrees.

    Example: roty(90)
    """
    t = np.radians(scalar(a, "angle"))
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotz(a):
    """Return the 3-by-3 right-handed rotation matrix about the z axis for an angle in degrees.

    Example: rotz(90)
    """
    t = np.radians(scalar(a, "angle"))
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def angdiff(x, y=None):
    """Return the angle y - x wrapped to [-pi, pi]; with one input, the differences of successive elements.

    Example: angdiff(3.0, -3.0)
    """
    if y is None:
        a = real(x, "Angles")
        return ret(np.angle(np.exp(1j * np.diff(a, axis=0 if a.ndim > 1 and a.shape[0] > 1 else -1))))
    return ret(np.angle(np.exp(1j * (real(y, "y") - real(x, "x")))))


def _tfrm(fun_name, value, *args):
    from . import robotics_transforms as rt

    return rt.rotm2tform(getattr(rt, fun_name)(value, *args))


def axang2tform(axang):
    """Convert axis-angle rows [x y z radians] to 4-by-4 homogeneous rotation transforms.

    Example: axang2tform([0, 0, 1, 1.5707963267948966])
    """
    return _tfrm("axang2rotm", axang)


def eul2tform(eul, sequence="ZYX"):
    """Convert rows of intrinsic Euler angles (radians) to 4-by-4 homogeneous rotation transforms.

    Example: eul2tform([0.5, 0.1, -0.2])
    """
    return _tfrm("eul2rotm", eul, sequence)


def quat2tform(quat):
    """Convert scalar-first quaternion rows to 4-by-4 homogeneous rotation transforms.

    Example: quat2tform([0.7071, 0, 0, 0.7071])
    """
    return _tfrm("quat2rotm", quat)


def _rot_of(tform):
    from . import robotics_transforms as rt

    return rt.tform2rotm(tform)


def tform2axang(tform):
    """Extract axis-angle rows [x y z radians] from homogeneous transforms.

    Example: tform2axang(axang2tform([0, 0, 1, 0.5]))
    """
    from . import robotics_transforms as rt

    return rt.rotm2axang(_rot_of(tform))


def tform2eul(tform, sequence="ZYX"):
    """Extract intrinsic Euler-angle rows (radians) from homogeneous transforms.

    Example: tform2eul(eul2tform([0.5, 0.1, -0.2]))
    """
    from . import robotics_transforms as rt

    return rt.rotm2eul(_rot_of(tform), sequence)


def tform2quat(tform):
    """Extract scalar-first quaternion rows from homogeneous transforms.

    Example: tform2quat(axang2tform([0, 0, 1, 0.5]))
    """
    from . import robotics_transforms as rt

    return rt.rotm2quat(_rot_of(tform))


def cart2hom(cart):
    """Append a column of ones to Cartesian coordinate rows to form homogeneous coordinates.

    Example: cart2hom([[1, 2, 3], [4, 5, 6]])
    """
    a = np.atleast_2d(real(cart, "Coordinates"))
    return np.hstack((a, np.ones((a.shape[0], 1))))


def hom2cart(hom):
    """Divide homogeneous coordinate rows by their last column and drop it.

    Example: hom2cart([[2, 4, 6, 2]])
    """
    a = np.atleast_2d(real(hom, "Coordinates"))
    if a.shape[1] < 2 or np.any(a[:, -1] == 0):
        raise ValueError("Homogeneous coordinates need at least two columns and nonzero scale")
    return a[:, :-1] / a[:, -1:]


def _lla0(lla0):
    a = real(lla0, "Reference location").ravel()
    if a.size != 3:
        raise ValueError("Reference location must be [latitude longitude altitude]")
    return a


def _method(method):
    if str(method).lower() not in ("flat", "ellipsoid"):
        raise ValueError("method must be 'flat' or 'ellipsoid'")
    return str(method).lower()


def _enu_matrix(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([[-np.sin(lo), np.cos(lo), 0],
                     [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                     [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])


def lla2enu(lla, lla0, method="flat"):
    """Convert [lat lon alt] rows to local east-north-up rows about lla0 using the 'flat' or 'ellipsoid' method.

    Example: lla2enu([46.017, 7.750, 1673], [46.017, 7.750, 1673])
    """
    a, o = rows3(lla, "Geodetic positions"), _lla0(lla0)
    if _method(method) == "ellipsoid":
        return (lla2ecef(a) - lla2ecef(o)) @ _enu_matrix(o[0], o[1]).T
    mu0, l0 = _origin(o[:2])
    rn, rm = _radii(mu0)
    north = (np.radians(a[:, 0]) - mu0) / np.arctan2(1, rm)
    east = (np.radians(a[:, 1]) - l0) / np.arctan2(1, rn * np.cos(mu0))
    return np.column_stack((east, north, a[:, 2] - o[2]))


def enu2lla(xyz_enu, lla0, method="flat"):
    """Convert local east-north-up rows to [lat lon alt] rows about lla0 using the 'flat' or 'ellipsoid' method.

    Example: enu2lla([100, 200, 10], [46.017, 7.750, 1673])
    """
    a, o = rows3(xyz_enu, "ENU positions"), _lla0(lla0)
    if _method(method) == "ellipsoid":
        return ecef2lla(lla2ecef(o) + a @ _enu_matrix(o[0], o[1]))
    mu0, l0 = _origin(o[:2])
    rn, rm = _radii(mu0)
    return np.column_stack((np.degrees(mu0 + np.arctan2(1, rm) * a[:, 1]),
                            np.degrees(l0 + np.arctan2(1, rn * np.cos(mu0)) * a[:, 0]), a[:, 2] + o[2]))


def lla2ned(lla, lla0, method="flat"):
    """Convert [lat lon alt] rows to local north-east-down rows about lla0 using the 'flat' or 'ellipsoid' method.

    Example: lla2ned([46.02, 7.76, 1700], [46.017, 7.750, 1673])
    """
    enu = lla2enu(lla, lla0, method)
    return np.column_stack((enu[:, 1], enu[:, 0], -enu[:, 2]))


def ned2lla(xyz_ned, lla0, method="flat"):
    """Convert local north-east-down rows to [lat lon alt] rows about lla0 using the 'flat' or 'ellipsoid' method.

    Example: ned2lla([200, 100, -10], [46.017, 7.750, 1673])
    """
    a = rows3(xyz_ned, "NED positions")
    return enu2lla(np.column_stack((a[:, 1], a[:, 0], -a[:, 2])), lla0, method)
