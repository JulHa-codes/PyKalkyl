"""Numerical commands introduced in M23."""

from . import (
    array_binning_m23 as binning,
    array_cumulative_m23 as cumulative,
    array_ordering_m23 as ordering,
    calculus_m23 as calculus,
    convolution_m23 as convolution,
    fourier_m23 as fourier,
    matrix_functions_m23 as matrices,
    matrix_generators_m23 as generators,
    matrix_pages_m23 as pages,
    numeric_values_m23 as values,
    polynomial_m23 as polynomial,
    special_combinatorics_m23 as combinatorics,
    special_functions_m23 as special,
)


def numeric_m23_groups():
    return {
        "Arrays": (
            ordering.transpose, ordering.ctranspose, ordering.cat, ordering.horzcat, ordering.vertcat,
            ordering.issorted, ordering.issortedrows, ordering.sortrows, ordering.unique,
            ordering.union, ordering.intersect, ordering.setdiff, ordering.setxor,
            ordering.ismember, ordering.ismembertol, binning.accumarray, binning.discretize,
            binning.histcounts, binning.histcounts2, cumulative.cumsum, cumulative.cumprod,
            cumulative.cummin, cumulative.cummax, cumulative.diff,
        ),
        "Linear algebra": (
            matrices.balance, matrices.hess, matrices.schur, matrices.qz, matrices.ordeig,
            matrices.expm, matrices.logm, matrices.sqrtm, matrices.sylvester,
            generators.pascal, generators.hilb, generators.invhilb, generators.hadamard,
            generators.compan, generators.wilkinson, generators.toeplitz, generators.hankel,
            generators.vander, pages.pagemtimes, pages.pagetranspose, pages.pagectranspose,
        ),
        "Polynomials": (
            polynomial.polyvalm, polynomial.polyfit, polynomial.polyval, polynomial.roots,
            polynomial.poly, polynomial.polyder, polynomial.polyint,
        ),
        "Special functions": (
            special.gammainc, special.gammaincinv, special.beta, special.betaln,
            special.betainc, special.betaincinv, special.erf, special.erfc, special.erfcx,
            special.erfinv, special.erfcinv, special.airy, special.besselj, special.bessely,
            special.besseli, special.besselk, special.besselh, special.legendre,
            special.ellipj, special.ellipke, special.expint,
        ),
        "Elementary math": (
            combinatorics.factor, combinatorics.primes, combinatorics.isprime, combinatorics.nchoosek,
            values.angle, values.real, values.imag, values.conj, values.isnumeric,
            values.isreal, values.isfinite, values.isnan, values.isinf,
        ),
        "Numerical calculus": (calculus.gradient, calculus.del2, calculus.trapz, calculus.cumtrapz),
        "Signal processing": (
            cumulative.unwrap, fourier.fftshift, fourier.ifftshift, fourier.fft2, fourier.ifft2,
            fourier.fftn, fourier.ifftn, convolution.deconv, convolution.conv2, convolution.convn,
        ),
    }
