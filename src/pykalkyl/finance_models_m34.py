"""Option values from characteristic functions (stochastic volatility, jumps) and smile approximations (M34).

All routines value European options on an asset with continuous dividend yield; maturities are year fractions.
Numerical integration uses the Lewis formula on the centred log-return characteristic function; the FFT variants
use damped Fourier inversion of the call value over a strike grid.
"""

import numpy as np
from scipy.special import ndtr, roots_legendre

from .finance_util_m34 import black_scholes, each, option_sign, positive, real, shaped

_NODES, _WEIGHTS = roots_legendre(6000)
_UPPER = 600.0
_U = 0.5 * _UPPER * (_NODES + 1)
_UW = 0.5 * _UPPER * _WEIGHTS


def _heston_psi(u, T, v0, theta, kappa, sigma, rho):
    iu = 1j * u
    beta = kappa - rho * sigma * iu
    d = np.sqrt(beta * beta + sigma * sigma * (iu + u * u))
    g = (beta - d) / (beta + d)
    edt = np.exp(-d * T)
    c = kappa * theta / sigma ** 2 * ((beta - d) * T - 2 * np.log((1 - g * edt) / (1 - g)))
    dd = (beta - d) / sigma ** 2 * (1 - edt) / (1 - g * edt)
    return np.exp(c + v0 * dd)


def _jump_psi(u, T, mean_j, jump_vol, freq):
    m = np.log1p(mean_j) - 0.5 * jump_vol ** 2
    return np.exp(freq * T * (np.exp(1j * u * m - 0.5 * jump_vol ** 2 * u * u) - 1 - 1j * u * mean_j))


def _lewis(S, K, r, q, T, psi, sign):
    fwd = S * np.exp((r - q) * T)
    u = _U - 0.5j
    integrand = np.real(np.exp(1j * _U * np.log(fwd / K)) * psi(u)) / (_U * _U + 0.25)
    call = np.exp(-r * T) * (fwd - np.sqrt(fwd * K) / np.pi * np.sum(_UW * integrand))
    return float(call if sign > 0 else call - (S * np.exp(-q * T) - K * np.exp(-r * T)))


def _carr_madan(S, K, r, q, T, psi, sign, alpha=1.5, size=4096, step=0.25):
    lam = 2 * np.pi / (size * step)
    j = np.arange(size)
    v = j * step
    k0 = np.log(K) - size * lam / 2
    shifted = v - (alpha + 1) * 1j
    char = np.exp(1j * shifted * (np.log(S) + (r - q) * T)) * psi(shifted)
    cm = np.exp(-r * T) * char / (alpha ** 2 + alpha - v * v + 1j * (2 * alpha + 1) * v)
    simpson = (3 + (-1) ** (j + 1) - (j == 0)) / 3
    grid = np.fft.fft(np.exp(-1j * v * k0) * cm * step * simpson)
    call = float(np.real(np.exp(-alpha * np.log(K)) / np.pi * grid[size // 2]))
    return call if sign > 0 else call - (S * np.exp(-q * T) - K * np.exp(-r * T))


def _inputs(Rate, AssetPrice, Time, OptSpec, Strike, DividendYield, extra):
    base = [real(Rate, "Rate"), real(AssetPrice, "AssetPrice"), real(Time, "Time"), real(Strike, "Strike"),
            real(DividendYield, "DividendYield")] + [real(v, n) for v, n in extra] + [option_sign(OptSpec)]
    arrays = np.broadcast_arrays(*base)
    positive(arrays[1], "AssetPrice")
    positive(arrays[2], "Time")
    positive(arrays[3], "Strike")
    return arrays


def _heston_args(V0, ThetaV, Kappa, SigmaV, RhoSV):
    return [(V0, "V0"), (ThetaV, "ThetaV"), (Kappa, "Kappa"), (SigmaV, "SigmaV"), (RhoSV, "RhoSV")]


def _check_heston(a):
    v0, theta, kappa, sigma, rho = a
    if np.any(v0 <= 0) or np.any(theta <= 0) or np.any(kappa <= 0) or np.any(sigma <= 0):
        raise ValueError("V0, ThetaV, Kappa and SigmaV must be positive")
    if np.any(np.abs(rho) >= 1):
        raise ValueError("RhoSV must lie strictly between -1 and 1")


def _check_jump(mean_j, jump_vol, freq):
    if np.any(mean_j <= -1):
        raise ValueError("MeanJ must exceed -1")
    if np.any(jump_vol < 0) or np.any(freq < 0):
        raise ValueError("JumpVol and JumpFreq must be nonnegative")


def optByHestonNI(Rate, AssetPrice, Time, OptSpec, Strike, V0, ThetaV, Kappa, SigmaV, RhoSV, DividendYield=0):
    """European option under Heston stochastic volatility by numerical integration of the characteristic function.

    V0 is the initial variance, ThetaV the long-run variance, Kappa the mean-reversion speed, SigmaV the volatility
    of variance and RhoSV the spot/variance correlation. Time is in years. Avoid maturities below about 0.02.

    Example: optByHestonNI(0.03, 100, 1, "call", 100, 0.04, 0.04, 2, 0.4, -0.6, 0.01)
    """
    arrays = _inputs(Rate, AssetPrice, Time, OptSpec, Strike, DividendYield, _heston_args(V0, ThetaV, Kappa, SigmaV, RhoSV))
    _check_heston(arrays[5:10])
    return each(lambda r, s, t, k, q, v0, th, ka, si, rh, sg: _lewis(
        s, k, r, q, t, lambda u: _heston_psi(u, t, v0, th, ka, si, rh), sg), *arrays)


def optByHestonFFT(Rate, AssetPrice, Time, OptSpec, Strike, V0, ThetaV, Kappa, SigmaV, RhoSV, DividendYield=0):
    """European option under Heston stochastic volatility by damped Fourier inversion with the FFT.

    Same model and arguments as optByHestonNI; a 4096-point FFT with damping 1.5 and spacing 0.25 is used and the
    value at the strike is read from the grid.

    Example: optByHestonFFT(0.03, 100, 1, "put", 100, 0.04, 0.04, 2, 0.4, -0.6, 0.01)
    """
    arrays = _inputs(Rate, AssetPrice, Time, OptSpec, Strike, DividendYield, _heston_args(V0, ThetaV, Kappa, SigmaV, RhoSV))
    _check_heston(arrays[5:10])
    return each(lambda r, s, t, k, q, v0, th, ka, si, rh, sg: _carr_madan(
        s, k, r, q, t, lambda u: _heston_psi(u, t, v0, th, ka, si, rh), sg), *arrays)


def optByBatesNI(Rate, AssetPrice, Time, OptSpec, Strike, V0, ThetaV, Kappa, SigmaV, RhoSV, MeanJ, JumpVol,
                 JumpFreq, DividendYield=0):
    """European option under Heston dynamics plus lognormal jumps (numerical integration).

    The jump terms follow optByMertonNI: the relative jump size J has mean MeanJ and ln(1+J) has standard deviation
    JumpVol; JumpFreq is the Poisson intensity per year. The drift is compensated so the forward is unchanged.

    Example: optByBatesNI(0.03, 100, 1, "call", 105, 0.04, 0.04, 2, 0.4, -0.6, -0.1, 0.15, 0.5, 0.0)
    """
    arrays = _inputs(Rate, AssetPrice, Time, OptSpec, Strike, DividendYield,
                     _heston_args(V0, ThetaV, Kappa, SigmaV, RhoSV) + [(MeanJ, "MeanJ"), (JumpVol, "JumpVol"),
                                                                       (JumpFreq, "JumpFreq")])
    _check_heston(arrays[5:10])
    _check_jump(*arrays[10:13])
    return each(lambda r, s, t, k, q, v0, th, ka, si, rh, mj, jv, jf, sg: _lewis(
        s, k, r, q, t, lambda u: _heston_psi(u, t, v0, th, ka, si, rh) * _jump_psi(u, t, mj, jv, jf), sg), *arrays)


def optByMertonNI(Rate, AssetPrice, Time, OptSpec, Strike, Volatility, MeanJ, JumpVol, JumpFreq, DividendYield=0):
    """European option under Merton jump diffusion by numerical integration of the characteristic function.

    The relative jump size J has mean MeanJ (> -1) and ln(1+J) is normal with standard deviation JumpVol;
    JumpFreq is the jump intensity per year; Volatility is the diffusive volatility.

    Example: optByMertonNI(0.03, 100, 0.5, "call", 100, 0.2, -0.1, 0.25, 1.0, 0.0)
    """
    extra = [(Volatility, "Volatility"), (MeanJ, "MeanJ"), (JumpVol, "JumpVol"), (JumpFreq, "JumpFreq")]
    arrays = _inputs(Rate, AssetPrice, Time, OptSpec, Strike, DividendYield, extra)
    positive(arrays[5], "Volatility")
    _check_jump(*arrays[6:9])
    return each(lambda r, s, t, k, q, vol, mj, jv, jf, sg: _lewis(
        s, k, r, q, t, lambda u: np.exp(-0.5 * vol * vol * t * (1j * u + u * u)) * _jump_psi(u, t, mj, jv, jf), sg),
        *arrays)


def optByMertonFFT(Rate, AssetPrice, Time, OptSpec, Strike, Volatility, MeanJ, JumpVol, JumpFreq, DividendYield=0):
    """European option under Merton jump diffusion by damped Fourier inversion with the FFT.

    Same model and arguments as optByMertonNI.

    Example: optByMertonFFT(0.03, 100, 0.5, "put", 100, 0.2, -0.1, 0.25, 1.0, 0.0)
    """
    extra = [(Volatility, "Volatility"), (MeanJ, "MeanJ"), (JumpVol, "JumpVol"), (JumpFreq, "JumpFreq")]
    arrays = _inputs(Rate, AssetPrice, Time, OptSpec, Strike, DividendYield, extra)
    positive(arrays[5], "Volatility")
    _check_jump(*arrays[6:9])
    return each(lambda r, s, t, k, q, vol, mj, jv, jf, sg: _carr_madan(
        s, k, r, q, t, lambda u: np.exp(-0.5 * vol * vol * t * (1j * u + u * u)) * _jump_psi(u, t, mj, jv, jf), sg),
        *arrays)


# ---- SABR -----------------------------------------------------------------------------------------------
def _sabr_inputs(Alpha, Beta, Rho, Nu, Forward, Strike, Time):
    names = (("Alpha", Alpha), ("Beta", Beta), ("Rho", Rho), ("Nu", Nu), ("Forward", Forward), ("Strike", Strike),
             ("Time", Time))
    a, b, rho, nu, f, k, t = np.broadcast_arrays(*[real(x, n) for n, x in names])
    positive(a, "Alpha")
    positive(f, "Forward")
    positive(k, "Strike")
    positive(t, "Time")
    if np.any(nu < 0):
        raise ValueError("Nu must be nonnegative")
    if np.any((b < 0) | (b > 1)):
        raise ValueError("Beta must lie in [0, 1]")
    if np.any(np.abs(rho) >= 1):
        raise ValueError("Rho must lie strictly between -1 and 1")
    return a, b, rho, nu, f, k, t


def _sabr_z_over_x(a, b, rho, nu, f, k):
    log_fk = np.log(f / k)
    mid = (f * k) ** ((1 - b) / 2)
    z = nu / a * mid * log_fk
    small = np.abs(z) < 1e-8
    zs = np.where(small, 1.0, z)
    x = np.log((np.sqrt(1 - 2 * rho * zs + zs * zs) + zs - rho) / (1 - rho))
    return np.where(small, 1.0, zs / x), log_fk, mid


def blackvolbysabr(Alpha, Beta, Rho, Nu, Forward, Strike, Time):
    """Lognormal (Black) implied volatility from the SABR expansion of Hagan and coauthors.

    Alpha is the initial volatility level, Beta the backbone exponent in [0, 1], Rho the correlation and Nu the
    vol-of-vol. Valid for moderate maturities and strikes; uses the first-order time correction.

    Example: blackvolbysabr(0.035, 0.5, -0.25, 0.4, 0.04, 0.045, 2)
    """
    a, b, rho, nu, f, k, t = _sabr_inputs(Alpha, Beta, Rho, Nu, Forward, Strike, Time)
    zx, lg, mid = _sabr_z_over_x(a, b, rho, nu, f, k)
    omb = 1 - b
    lead = a / (mid * (1 + omb ** 2 / 24 * lg ** 2 + omb ** 4 / 1920 * lg ** 4))
    corr = 1 + (omb ** 2 / 24 * a * a / mid ** 2 + rho * b * nu * a / (4 * mid) + (2 - 3 * rho ** 2) * nu * nu / 24) * t
    return shaped(lead * zx * corr)


def normalvolbysabr(Alpha, Beta, Rho, Nu, Forward, Strike, Time):
    """Normal (absolute, Bachelier) implied volatility from the SABR expansion.

    Arguments as for blackvolbysabr; the result is in rate units per square-root year.

    Example: normalvolbysabr(0.035, 0.5, -0.25, 0.4, 0.04, 0.045, 2)
    """
    a, b, rho, nu, f, k, t = _sabr_inputs(Alpha, Beta, Rho, Nu, Forward, Strike, Time)
    zx, lg, mid = _sabr_z_over_x(a, b, rho, nu, f, k)
    omb = 1 - b
    num = 1 + lg ** 2 / 24 + lg ** 4 / 1920
    den = 1 + omb ** 2 / 24 * lg ** 2 + omb ** 4 / 1920 * lg ** 4
    corr = 1 + (-b * (2 - b) * a * a / (24 * mid ** 2) + rho * a * nu * b / (4 * mid) + (2 - 3 * rho ** 2) * nu * nu / 24) * t
    return shaped(a * (f * k) ** (b / 2) * num / den * zx * corr)


def numeric_models_m34():
    return (optByHestonNI, optByHestonFFT, optByBatesNI, optByMertonNI, optByMertonFFT, blackvolbysabr,
            normalvolbysabr)
