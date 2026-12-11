"""Fixed annuities, periodic financing and asset depreciation."""

import numpy as np

from .catalog import _integer
from .financial_cashflows import _cash_flows, fvvar, pvvar
from .robotics_transforms import _real


def _scalar(value, name):
    values = _real(value, name)
    if values.size != 1:
        raise ValueError(f"{name} must be scalar")
    return float(values.item())


def _rate(value):
    rate = _scalar(value, "Rate")
    if rate <= -1:
        raise ValueError("The rate must be greater than -1")
    return rate


def _payment_terms(payment, additional, due):
    flag = _integer(due, 0, "Payment timing")
    if flag > 1:
        raise ValueError("Payment timing must be 0 (end) or 1 (beginning)")
    return _scalar(payment, "Payment"), _scalar(additional, "Additional value"), flag


def _annuity(rate, periods, payment, additional, due, future):
    growth = np.log1p(rate) * periods
    exponent = growth if future else -growth
    fees = periods if rate == 0 else np.expm1(exponent) / (rate if future else -rate)
    return payment * (1 + rate * due) * fees + additional * np.exp(exponent)


def pvfix(Rate, NumPeriods, Payment, ExtraPayment=0, Due=0):
    """Discount fixed payments and any final extra payment to period zero.

    Example: pvfix(.06/12, 60, 200)
    """
    return _annuity(_rate(Rate), _integer(NumPeriods, 0, "Number of periods"),
                    *_payment_terms(Payment, ExtraPayment, Due), False)


def fvfix(Rate, NumPeriods, Payment, PresentVal=0, Due=0):
    """Accumulate fixed payments and any initial balance to the final period.

    Example: fvfix(.09/12, 120, 200, 1500)
    """
    periods = _scalar(NumPeriods, "Number of periods")
    if periods < 0:
        raise ValueError("The number of periods must be nonnegative")
    return _annuity(_rate(Rate), periods, *_payment_terms(Payment, PresentVal, Due), True)


def annurate(NumPeriods, Payment, PresentValue, FutureValue=0, Due=0):
    """Solve for the periodic rate of a fixed-payment loan or annuity.

    PresentValue is the initial loan balance and FutureValue the amount
    remaining at maturity. Positive payments reduce the balance.

    Example: annurate(48, 130, 5000)
    """
    from scipy.optimize import brentq

    periods = _scalar(NumPeriods, "Number of periods")
    if periods <= 0:
        raise ValueError("Supply a positive term")
    payment, salvage, due = _payment_terms(Payment, FutureValue, Due)
    principal = _scalar(PresentValue, "Present value")
    if payment == 0 and salvage == 0:
        raise ValueError("A periodic rate requires a payment or a final balance")

    def residual(rate):
        with np.errstate(over="ignore", invalid="ignore"):
            if rate < 0:
                return _annuity(rate, periods, -payment, principal, due, True) - salvage
            return principal - _annuity(rate, periods, payment, salvage, due, False)

    if residual(0) == 0:
        return 0.
    upper = 1.
    lower = np.nextafter(-1., 0.)
    while np.signbit(residual(lower)) == np.signbit(residual(upper)) and upper < 1e12:
        upper *= 8
    if np.signbit(residual(lower)) == np.signbit(residual(upper)):
        raise ValueError("No bracketed periodic rate exists for the given cash flows")
    return brentq(residual, lower, upper, xtol=1e-14)


def annuterm(Rate, Payment, PresentValue, FutureValue=0, Due=0):
    """Return the fractional number of periods to reach a target balance.

    Use a negative payment to represent withdrawals or loan repayments.

    Example: annuterm(.09/12, 200, 1500, 5000)
    """
    rate = _rate(Rate)
    payment, balance, due = _payment_terms(Payment, PresentValue, Due)
    target = _scalar(FutureValue, "Future value")
    if target == balance:
        return 0.
    if rate == 0:
        periods = (target - balance) / payment if payment else np.nan
    else:
        slope = rate * balance + payment * (1 + rate * due)
        relative = rate * (target - balance) / slope if slope else np.nan
        periods = np.log1p(relative) / np.log1p(rate) if relative > -1 else np.nan
    if not np.isfinite(periods) or periods < 0:
        raise ValueError("The target balance cannot be reached with the given payment")
    return float(periods)


def effrr(NominalRate, NumPeriods):
    """Convert a nominal annual rate to its effective annual rate.

    Example: effrr(.06, 12)
    """
    periods = _integer(NumPeriods, 1, "Compounding periods")
    return float(np.expm1(periods * np.log1p(_rate(_scalar(NominalRate, "Nominal rate") / periods))))


def nomrr(EffectiveRate, NumPeriods):
    """Convert an effective annual rate to a nominal annual rate.

    Example: nomrr(.0616778118645, 12)
    """
    periods = _integer(NumPeriods, 1, "Compounding periods")
    return float(periods * np.expm1(np.log1p(_rate(EffectiveRate)) / periods))


def mirr(CashFlow, FinRate, Reinvest):
    """Return the nonnegative modified internal rate of return per column.

    Discount negative cash flows at FinRate and compound positive flows
    at Reinvest. A nonpositive or undefined return is reported as zero.

    Example: mirr([-100000, 20000, -10000, 30000, 38000, 50000], .09, .12)
    """
    flows = _cash_flows(CashFlow)
    if len(flows) < 2:
        raise ValueError("Supply at least two cash-flow periods")
    outlay = np.atleast_1d(-pvvar(np.minimum(flows, 0), _rate(FinRate)))
    terminal = np.atleast_1d(fvvar(np.maximum(flows, 0), _rate(Reinvest)))
    valid = (outlay > 0) & (terminal > outlay)
    ratio = np.divide(terminal, outlay, out=np.ones_like(outlay), where=valid)
    result = np.expm1(np.log(ratio) / (len(flows) - 1))
    return result.item() if result.size == 1 else result[None, :]


def _depreciation_terms(cost, salvage):
    cost = _scalar(cost, "Initial cost")
    salvage = _scalar(salvage, "Salvage value")
    if not 0 <= salvage <= cost:
        raise ValueError("Salvage value must be between zero and cost")
    return cost, salvage


def depstln(Cost, Salvage, Life):
    """Compute the straight-line annual depreciation of an asset.

    Example: depstln(13000, 1000, 10)
    """
    cost, salvage = _depreciation_terms(Cost, Salvage)
    years = _scalar(Life, "Life")
    if years <= 0:
        raise ValueError("The asset life must be positive")
    return (cost - salvage) / years


def depsoyd(Cost, Salvage, Life):
    """Compute a row of yearly depreciation by the sum-of-years method.

    Example: depsoyd(13000, 1000, 10)
    """
    cost, salvage = _depreciation_terms(Cost, Salvage)
    years = _integer(Life, 1, "Life")
    return ((2 * (cost - salvage) / (years * (years + 1))) * np.arange(years, 0, -1))[None, :]


def deprdv(Cost, Salvage, Accum):
    """Return the remaining depreciable value after accumulated charges.

    Example: deprdv(13000, 1000, 7200)
    """
    cost, salvage = _depreciation_terms(Cost, Salvage)
    accumulated = _scalar(Accum, "Accumulated depreciation")
    if accumulated < 0:
        raise ValueError("Accumulated depreciation must be nonnegative")
    return max(0., cost - salvage - accumulated)


def depfixdb(Cost, Salvage, Life, Period, Month=12):
    """Compute a fixed declining-balance schedule for the first Period years.

    Month gives the number of operating months in the first year.

    Example: depfixdb(11000, 1500, 8, 5)
    """
    cost, salvage = _depreciation_terms(Cost, Salvage)
    life = _integer(Life, 1, "Life")
    periods = _integer(Period, 1, "Period")
    months = _integer(Month, 1, "First-year months")
    if months > 12 or periods > life + (months < 12):
        raise ValueError("The requested periods exceed the asset life")
    rate = 1 - (salvage / cost)**(1 / life) if cost else 0.
    fractions = np.ones(periods)
    fractions[0] = months / 12
    if periods > life:
        fractions[-1] = 1 - fractions[0]
    book = cost * np.r_[1., np.cumprod(1 - rate * fractions)]
    book = np.maximum(book, salvage)
    return (-np.diff(book))[None, :]


def depgendb(Cost, Salvage, Life, Factor):
    """Compute a declining-balance schedule with a target salvage value.

    Apply Factor/Life to the book value each year, then depreciate the
    final remainder up to the salvage value in the last year.

    Example: depgendb(10000, 1000, 5, 2)
    """
    cost, salvage = _depreciation_terms(Cost, Salvage)
    periods = _integer(Life, 1, "Life")
    factor = _scalar(Factor, "Depreciation factor")
    if factor <= 0:
        raise ValueError("The depreciation factor must be positive")
    book = np.maximum(salvage, cost * max(0., 1 - factor / periods)**np.arange(periods + 1))
    book[-1] = salvage
    return (-np.diff(book))[None, :]
