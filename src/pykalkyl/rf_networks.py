"""Numerical conversions and analysis for sampled RF network parameters."""

import numpy as np

from .catalog import _integer


def _numeric(value, label):
    data = np.asarray(value)
    if data.dtype.kind not in "iufc" or not np.all(np.isfinite(data)):
        raise ValueError(f"{label} must contain finite numbers")
    return data.astype(np.result_type(data, np.float64), copy=False)


def _network(parameters):
    values = _numeric(parameters, "Network parameters")
    if values.ndim not in (2, 3) or values.shape[0] == 0 or values.shape[0] != values.shape[1]:
        raise ValueError("Supply a square matrix or a stack on the third axis")
    return values if values.ndim == 2 else np.moveaxis(values, 2, 0)


def _reference(z0, ports=1):
    values = _numeric(z0, "Reference impedance").ravel()
    if np.iscomplexobj(values) or np.any(values <= 0) or values.size not in (1, ports):
        raise ValueError("Supply a positive real impedance or one impedance per port")
    return np.broadcast_to(values, (ports,))


def _basis(kind, ports, z0):
    # Rows express the dependent and independent variables in terms of [V; I].
    voltage, current = np.split(np.eye(2 * ports), 2)
    if kind in ("s", "t"):
        scale = np.sqrt(_reference(z0, ports))[:, None]
        incident = (voltage / scale + current * scale) / 2
        reflected = (voltage / scale - current * scale) / 2
        if kind == "s":
            return reflected, incident
        if ports % 2:
            raise ValueError("Chain scattering parameters require an even number of ports")
        first, second = slice(None, ports // 2), slice(ports // 2, None)
        return (np.vstack((incident[first], reflected[first])),
                np.vstack((reflected[second], incident[second])))
    if kind == "y":
        return current, voltage
    if kind == "z":
        return voltage, current
    if ports != 2:
        raise ValueError("Hybrid and ABCD parameters require two ports")
    if kind == "abcd":
        return np.vstack((voltage[0], current[0])), np.vstack((voltage[1], -current[1]))
    hybrid = np.vstack((voltage[0], current[1])), np.vstack((current[0], voltage[1]))
    return hybrid if kind == "h" else hybrid[::-1]


def _convert(parameters, source, target, z0=50, z0_new=None):
    values = _network(parameters)
    ports = values.shape[-1]
    source_out, source_in = _basis(source, ports, z0)
    target_out, target_in = _basis(target, ports, z0 if z0_new is None else z0_new)
    # Substitute the target wave/port variables into the source equations.
    # Using the target basis directly avoids requiring an intermediate Z or Y matrix.
    basis = np.vstack((target_out, target_in))
    transformed = (source_out - values @ source_in) @ np.linalg.inv(basis)
    left, right = np.split(transformed, 2, axis=-1)
    try:
        result = np.linalg.solve(left, -right)
    except np.linalg.LinAlgError as error:
        raise ValueError("The target parameters are undefined for a singular network sample") from error
    return result if result.ndim == 2 else np.moveaxis(result, 0, 2)


def s2s(s_params, z0=50, z0_new=50):
    """Renormalize N-port scattering parameters to new real reference impedances.

    Example: s2s([[0, .2], [.7, 0]], 50, 75)
    """
    return _convert(s_params, "s", "s", z0, z0_new)


def z2gamma(z, z0=50):
    """Convert complex impedance to reflection coefficient at a real reference impedance.

    Example: z2gamma(100, 50)
    """
    reference = _reference(z0)[0]
    data = _numeric(z, "Load impedance")
    with np.errstate(divide="ignore", invalid="ignore"):
        return (data - reference) / (data + reference)


def gamma2z(gamma, z0=50):
    """Convert reflection coefficient to impedance at a real reference impedance.

    Example: gamma2z(1/3, 50)
    """
    reference = _reference(z0)[0]
    data = _numeric(gamma, "Reflection coefficient")
    with np.errstate(divide="ignore", invalid="ignore"):
        return reference * (1 + data) / (1 - data)


def vswr(gamma):
    """Return the voltage standing-wave ratio for a reflection coefficient.

    Example: vswr(1/3)
    """
    magnitude = abs(_numeric(gamma, "Reflection coefficient"))
    with np.errstate(divide="ignore"):
        return (1 + magnitude) / (1 - magnitude)


def _scattering2(parameters):
    data = _network(parameters)
    if data.shape[-1] != 2:
        raise ValueError("Supply two-port scattering parameters")
    return data[..., 0, 0], data[..., 0, 1], data[..., 1, 0], data[..., 1, 1]


def stabilityk(s_params):
    """Calculate Rollet's stability factor for each two-port network sample.

    Example: stabilityk([[.1, .2], [.4, .1]])
    """
    a, b, c, d = _scattering2(s_params)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1 - abs(a)**2 - abs(d)**2 + abs(a * d - b * c)**2) / (2 * abs(b * c))


def stabilitymu(s_params, *, nargout=1):
    """Calculate the source-side stability factor and optionally its dual.

    Example: stabilitymu([[.1, .2], [.4, .1]], nargout=2)
    """
    count = _integer(nargout, 1, "Output count")
    if count > 2:
        raise ValueError("Request one or two outputs")
    a, b, c, d = _scattering2(s_params)
    determinant = a * d - b * c
    product = abs(b * c)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = (1 - abs(a)**2) / (abs(d - determinant * a.conj()) + product)
        if count == 1:
            return first
        return first, (1 - abs(d)**2) / (abs(a - determinant * d.conj()) + product)


def powergain(s_params, *args):
    """Calculate Gt, Ga, Gp, Gmag or Gmsg as linear two-port power ratios.

    Gt takes reference, source and load impedance. Ga and Gp take the
    reference and source or load impedance respectively. Gmag and Gmsg
    take only the gain type. Impedances are in ohms.

    Example: powergain([[.1, .2], [.4, .1]], 50, 50, 50, 'Gt')
    """
    a, b, c, d = _scattering2(s_params)
    if not args or not isinstance(args[-1], str):
        raise ValueError("Specify Gt, Ga, Gp, Gmag or Gmsg")
    kind = args[-1].casefold()
    expected = {"gt": 4, "ga": 3, "gp": 3, "gmag": 1, "gmsg": 1}
    if expected.get(kind) != len(args):
        raise ValueError("Supply the impedance arguments required for the gain type")
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "gmsg":
            return abs(c) / abs(b)
        if kind == "gmag":
            k = stabilityk(s_params)
            numerator = 1 - abs(a)**2 - abs(d)**2 + abs(a * d - b * c)**2
            root = np.sqrt((1 - 1 / k) * (1 + 1 / k))
            gain = 2 * abs(c)**2 / (numerator * (1 + root))
            return np.where((k >= 1) & (abs(a*d-b*c) < 1), gain, np.inf)
        reflection = z2gamma(args[1], args[0])
        if kind == "gt":
            load = z2gamma(args[2], args[0])
            return ((1 - abs(reflection)**2) * abs(c)**2 * (1 - abs(load)**2)
                    / abs((1 - a * reflection) * (1 - d * load) - b * c * reflection * load)**2)
        if kind == "ga":
            output = d + b * c * reflection / (1 - a * reflection)
            return ((1 - abs(reflection)**2) * abs(c)**2
                    / (abs(1 - a * reflection)**2 * (1 - abs(output)**2)))
        input_reflection = a + b * c * reflection / (1 - d * reflection)
        return (abs(c)**2 * (1 - abs(reflection)**2)
                / ((1 - abs(input_reflection)**2) * abs(1 - d * reflection)**2))


def ispassive(s_params, *, nargout=1):
    """Test equal-real-reference N-port S-parameters for passivity at every sample.

    Request nargout=2 to obtain 1-based indices of nonpassive samples.

    Example: ispassive([[0, .5], [.5, 0]], nargout=2)
    """
    data = _network(s_params)
    count = _integer(nargout, 1, "Output count")
    if count > 2:
        raise ValueError("Request one or two outputs")
    singular = np.linalg.svdvals(data)[..., 0]
    invalid = np.flatnonzero(np.atleast_1d(singular > 1 + 8 * np.finfo(float).eps))
    result = invalid.size == 0
    return result if count == 1 else (result, (invalid + 1)[:, None])


def abcd2h(abcd_params):
    """Convert ABCD parameters to hybrid h parameters.

    Example: abcd2h([[1, 15], [.01, 1.15]])
    """
    return _convert(abcd_params, "abcd", "h")


def abcd2s(abcd_params, z0=50):
    """Convert ABCD parameters to scattering S parameters.

    Example: abcd2s([[1, 15], [.01, 1.15]])
    """
    return _convert(abcd_params, "abcd", "s", z0)


def abcd2y(abcd_params):
    """Convert ABCD parameters to admittance Y parameters.

    Example: abcd2y([[1, 15], [.01, 1.15]])
    """
    return _convert(abcd_params, "abcd", "y")


def abcd2z(abcd_params):
    """Convert ABCD parameters to impedance Z parameters.

    Example: abcd2z([[1, 15], [.01, 1.15]])
    """
    return _convert(abcd_params, "abcd", "z")


def h2abcd(h_params):
    """Convert hybrid h parameters to ABCD parameters.

    Example: h2abcd([[60, .2], [-.2, .025]])
    """
    return _convert(h_params, "h", "abcd")


def h2g(h_params):
    """Convert hybrid h parameters to inverse hybrid g parameters.

    Example: h2g([[60, .2], [-.2, .025]])
    """
    return _convert(h_params, "h", "g")


def h2s(h_params, z0=50):
    """Convert hybrid h parameters to scattering S parameters.

    Example: h2s([[60, .2], [-.2, .025]])
    """
    return _convert(h_params, "h", "s", z0)


def h2y(h_params):
    """Convert hybrid h parameters to admittance Y parameters.

    Example: h2y([[60, .2], [-.2, .025]])
    """
    return _convert(h_params, "h", "y")


def h2z(h_params):
    """Convert hybrid h parameters to impedance Z parameters.

    Example: h2z([[60, .2], [-.2, .025]])
    """
    return _convert(h_params, "h", "z")


def g2h(g_params):
    """Convert inverse hybrid g parameters to hybrid h parameters.

    Example: g2h([[.02, -.2], [.2, 50]])
    """
    return _convert(g_params, "g", "h")


def s2abcd(s_params, z0=50):
    """Convert scattering S parameters to ABCD parameters.

    Example: s2abcd([[.1, .2], [.4, .1]])
    """
    return _convert(s_params, "s", "abcd", z0)


def s2h(s_params, z0=50):
    """Convert scattering S parameters to hybrid h parameters.

    Example: s2h([[.1, .2], [.4, .1]])
    """
    return _convert(s_params, "s", "h", z0)


def s2t(s_params):
    """Convert scattering S parameters to chain scattering T parameters.

    Example: s2t([[.1, .2], [.4, .1]])
    """
    return _convert(s_params, "s", "t")


def s2y(s_params, z0=50):
    """Convert scattering S parameters to admittance Y parameters.

    Example: s2y([[.1, .2], [.4, .1]])
    """
    return _convert(s_params, "s", "y", z0)


def s2z(s_params, z0=50):
    """Convert scattering S parameters to impedance Z parameters.

    Example: s2z([[.1, .2], [.4, .1]])
    """
    return _convert(s_params, "s", "z", z0)


def t2s(t_params):
    """Convert chain scattering T parameters to scattering S parameters.

    Example: t2s([[2, .1], [.2, .25]])
    """
    return _convert(t_params, "t", "s")


def y2abcd(y_params):
    """Convert admittance Y parameters to ABCD parameters.

    Example: y2abcd([[.04, -.01], [-.01, .03]])
    """
    return _convert(y_params, "y", "abcd")


def y2h(y_params):
    """Convert admittance Y parameters to hybrid h parameters.

    Example: y2h([[.04, -.01], [-.01, .03]])
    """
    return _convert(y_params, "y", "h")


def y2s(y_params, z0=50):
    """Convert admittance Y parameters to scattering S parameters.

    Example: y2s([[.04, -.01], [-.01, .03]])
    """
    return _convert(y_params, "y", "s", z0)


def y2z(y_params):
    """Convert admittance Y parameters to impedance Z parameters.

    Example: y2z([[.04, -.01], [-.01, .03]])
    """
    return _convert(y_params, "y", "z")


def z2abcd(z_params):
    """Convert impedance Z parameters to ABCD parameters.

    Example: z2abcd([[60, 10], [10, 40]])
    """
    return _convert(z_params, "z", "abcd")


def z2h(z_params):
    """Convert impedance Z parameters to hybrid h parameters.

    Example: z2h([[60, 10], [10, 40]])
    """
    return _convert(z_params, "z", "h")


def z2s(z_params, z0=50):
    """Convert impedance Z parameters to scattering S parameters.

    Example: z2s([[60, 10], [10, 40]])
    """
    return _convert(z_params, "z", "s", z0)


def z2y(z_params):
    """Convert impedance Z parameters to admittance Y parameters.

    Example: z2y([[60, 10], [10, 40]])
    """
    return _convert(z_params, "z", "y")
