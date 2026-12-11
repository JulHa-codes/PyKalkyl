"""Corporate and personal finance (M39): loans, capital budgeting, valuation, savings, currency parity, statements.

Rates are per period unless a command says otherwise (decimals, 0.05 = 5 percent). Cash-flow vectors start at time 0.
"""

import numpy as np
from scipy.optimize import brentq

from .financial_cashflows import _date_number
from .finance_util_m34 import choice, nonnegative, positive, scalar, shaped, vector


# ---- helpers -------------------------------------------------------------------------------------
def _rate(value, name="Rate"):
    r = scalar(value, name)
    if r <= -1:
        raise ValueError(f"{name} must exceed -1")
    return r


def _int(value, name, minimum=1):
    x = scalar(value, name)
    if x != int(x) or x < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(x)


def _due(value):
    d = scalar(value, "Due")
    if d not in (0, 1):
        raise ValueError("Due must be 0 or 1")
    return int(d)


def _pay(r, n, pv, fv=0.0, due=0):
    """Level payment that takes balance pv to fv after n payments."""
    if r == 0:
        level = (pv - fv) / n
    else:
        growth = (1 + r) ** (-n)
        level = (pv - fv * growth) * r / (1 - growth)
    return level / (1 + r * due)


def _annuity_factor(r, n, due=0):
    f = n if r == 0 else (1 - (1 + r) ** (-n)) / r
    return f * (1 + r * due)


def _growing_factor(r, g, n):
    """Sum over k=1..n of (1+g)^(k-1) / (1+r)^k."""
    if abs(r - g) < 1e-12:
        return n / (1 + r)
    return (1 - ((1 + g) / (1 + r)) ** n) / (r - g)


def _flows(value, name="CashFlows", minimum=2):
    return vector(value, name, minimum)


def _npv(r, flows):
    return float(np.sum(flows / (1 + r) ** np.arange(flows.size)))


def _irr(flows):
    if not (np.any(flows > 0) and np.any(flows < 0)):
        raise ValueError("Cash flows must contain both positive and negative values")
    f = lambda r: _npv(r, flows)
    lo, hi = -0.999999, 1.0
    while f(lo) * f(hi) > 0 and hi < 1e9:
        hi *= 4
    if f(lo) * f(hi) > 0:
        raise ValueError("No rate of return could be found")
    return brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=500)


def _sim(r, n, pv, pay, due):
    """Interest, principal and end balance per payment for a level payment (ordinary or due)."""
    interest, principal, balance = np.zeros(n), np.zeros(n), np.zeros(n)
    bal = pv
    for k in range(n):
        if due:
            i = 0.0 if k == 0 else bal * r
            bal = bal - (pay - i) if k else bal - pay
            interest[k], principal[k] = i, pay - i
            balance[k] = bal
        else:
            i = bal * r
            interest[k], principal[k] = i, pay - i
            bal = bal - principal[k]
            balance[k] = bal
    return interest, principal, balance


def _loan_args(Rate, NumPeriods, PresentValue, FutureValue, Due):
    r, n = _rate(Rate), _int(NumPeriods, "NumPeriods")
    return r, n, scalar(PresentValue, "PresentValue"), scalar(FutureValue, "FutureValue"), _due(Due)


def _split(r, n, pv, fv, due):
    pay = _pay(r, n, pv, fv, due)
    return _sim(r, n, pv, pay, due)


def _periods(per, n, name="Per"):
    p = vector(per, name)
    if np.any(p != np.round(p)) or np.any(p < 1) or np.any(p > n):
        raise ValueError(f"{name} must be integers between 1 and NumPeriods")
    return p.astype(int)


# ---- loans and amortization ----------------------------------------------------------------------
def ipmt(Rate, Per, NumPeriods, PresentValue, FutureValue=0, Due=0):
    """Interest part of the level loan payment in period Per (1-based; Per may be a vector).

    With Due=1 the first payment is made at once and carries no interest.

    Example: ipmt(0.01, [1, 2, 3], 360, 200000)
    """
    r, n, pv, fv, due = _loan_args(Rate, NumPeriods, PresentValue, FutureValue, Due)
    interest, _, _ = _split(r, n, pv, fv, due)
    return shaped(interest[_periods(Per, n) - 1] if np.ndim(Per) else interest[_periods(Per, n)[0] - 1])


def ppmt(Rate, Per, NumPeriods, PresentValue, FutureValue=0, Due=0):
    """Principal part of the level loan payment in period Per (1-based; Per may be a vector).

    Example: ppmt(0.01, [1, 2, 3], 360, 200000)
    """
    r, n, pv, fv, due = _loan_args(Rate, NumPeriods, PresentValue, FutureValue, Due)
    _, principal, _ = _split(r, n, pv, fv, due)
    return shaped(principal[_periods(Per, n) - 1] if np.ndim(Per) else principal[_periods(Per, n)[0] - 1])


def _cum(Rate, NumPeriods, PresentValue, StartPer, EndPer, Due, which):
    r, n, pv, fv, due = _loan_args(Rate, NumPeriods, PresentValue, 0, Due)
    a, b = _int(StartPer, "StartPer"), _int(EndPer, "EndPer")
    if a > b or b > n:
        raise ValueError("Need 1 <= StartPer <= EndPer <= NumPeriods")
    interest, principal, _ = _split(r, n, pv, fv, due)
    return float((interest if which == "i" else principal)[a - 1:b].sum())


def cumipmt(Rate, NumPeriods, PresentValue, StartPer, EndPer, Due=0):
    """Cumulative interest paid between payments StartPer and EndPer (inclusive) of a level loan.

    Example: cumipmt(0.01, 360, 200000, 1, 12)
    """
    return _cum(Rate, NumPeriods, PresentValue, StartPer, EndPer, Due, "i")


def cumprinc(Rate, NumPeriods, PresentValue, StartPer, EndPer, Due=0):
    """Cumulative principal repaid between payments StartPer and EndPer (inclusive) of a level loan.

    Example: cumprinc(0.01, 360, 200000, 1, 12)
    """
    return _cum(Rate, NumPeriods, PresentValue, StartPer, EndPer, Due, "p")


def _finish(rows, total_principal):
    k = np.array(rows, dtype=float)
    out = {"Period": np.arange(1, len(rows) + 1, dtype=float), "Payment": k[:, 0], "Interest": k[:, 1],
           "Principal": k[:, 2], "Balance": k[:, 3]}
    out["TotalInterest"] = float(k[:, 1].sum())
    out["TotalPaid"] = float(k[:, 0].sum())
    out["NumPayments"] = len(rows)
    return out


def loanschedule(Principal, Rate, NumPeriods, Type="annuity", Balloon=0, ExtraPayment=0, GracePeriods=0):
    """Full repayment schedule of a loan as a struct of columns plus total interest and payoff count.

    Type is 'annuity' (level payment), 'linear' (constant principal) or 'interestonly'. Balloon is the balance
    left for the last payment, ExtraPayment is added to the principal after the grace periods (shortening the
    loan), GracePeriods are interest-only periods at the start. Rate is per period.

    Example: loanschedule(10000, 0.01, 12, 'annuity', 0, 100)
    """
    p0, r, n = scalar(Principal, "Principal"), _rate(Rate), _int(NumPeriods, "NumPeriods")
    positive(p0, "Principal")
    kind = choice(Type, ("annuity", "linear", "interestonly"), "Type")
    balloon, extra = scalar(Balloon, "Balloon"), scalar(ExtraPayment, "ExtraPayment")
    grace = _int(GracePeriods, "GracePeriods", 0)
    nonnegative(extra, "ExtraPayment")
    if grace >= n or not 0 <= balloon <= p0:
        raise ValueError("Need GracePeriods < NumPeriods and 0 <= Balloon <= Principal")
    m = n - grace
    pay0 = _pay(r, m, p0, balloon) if kind == "annuity" else 0.0
    bal, rows = p0, []
    for k in range(1, n + 1):
        i = bal * r
        if k <= grace or kind == "interestonly":
            sched = 0.0
        elif kind == "annuity":
            sched = pay0 - i
        else:
            sched = (p0 - balloon) / m
        sched += extra if k > grace else 0.0
        princ = bal if (k == n or sched >= bal) else sched
        bal = 0.0 if abs(bal - princ) < 1e-9 * p0 else bal - princ
        rows.append((i + princ, i, princ, bal))
        if bal == 0.0:
            break
    return _finish(rows, p0)


def varrateloan(Principal, Rates, NumPeriods=None):
    """Schedule of an adjustable-rate loan whose level payment is reset each period for the remaining term.

    Rates holds the rate of each period (the last value is repeated up to NumPeriods when it is longer).

    Example: varrateloan(100000, [0.004, 0.004, 0.005, 0.006], 4)
    """
    p0 = positive(scalar(Principal, "Principal"), "Principal")
    rates = vector(Rates, "Rates")
    n = rates.size if NumPeriods is None else _int(NumPeriods, "NumPeriods")
    if n < rates.size:
        raise ValueError("NumPeriods must not be smaller than the number of Rates")
    if np.any(rates <= -1):
        raise ValueError("Rates must exceed -1")
    rates = np.concatenate((rates, np.full(n - rates.size, rates[-1])))
    bal, rows = p0, []
    for k in range(n):
        i = bal * rates[k]
        pay = _pay(rates[k], n - k, bal)
        princ = pay - i
        bal = 0.0 if k == n - 1 else bal - princ
        rows.append((pay, i, princ, bal))
    return _finish(rows, p0)


def extrapayoff(Principal, Rate, NumPeriods, ExtraPayment):
    """Effect of a fixed extra payment per period on payoff time and total interest of a level loan.

    Example: extrapayoff(200000, 0.005, 360, 200)
    """
    base = loanschedule(Principal, Rate, NumPeriods)
    fast = loanschedule(Principal, Rate, NumPeriods, "annuity", 0, ExtraPayment)
    return {"NumPayments": fast["NumPayments"], "PeriodsSaved": base["NumPayments"] - fast["NumPayments"],
            "TotalInterest": fast["TotalInterest"], "InterestSaved": base["TotalInterest"] - fast["TotalInterest"]}


def loanbalance(Rate, NumPeriods, PresentValue, Paid, FutureValue=0):
    """Remaining balance of a level ordinary loan after Paid payments (closed form).

    Example: loanbalance(0.005, 360, 200000, 120)
    """
    r, n, pv, fv, _ = _loan_args(Rate, NumPeriods, PresentValue, FutureValue, 0)
    k = _int(Paid, "Paid", 0)
    if k > n:
        raise ValueError("Paid must not exceed NumPeriods")
    pay = _pay(r, n, pv, fv)
    return float(pv - k * pay if r == 0 else pv * (1 + r) ** k - pay * ((1 + r) ** k - 1) / r)


def aprfees(Principal, Rate, NumPeriods, Fees=0, PerYear=12):
    """Annual percentage rate of a level loan once up-front fees are included.

    Rate is the nominal annual rate; the APR is the nominal annual rate that equates the payments with
    Principal - Fees.

    Example: aprfees(200000, 0.06, 360, 3000, 12)
    """
    p0, n, fees = positive(scalar(Principal, "Principal"), "Principal"), _int(NumPeriods, "NumPeriods"), \
        nonnegative(scalar(Fees, "Fees"), "Fees")
    m = _int(PerYear, "PerYear")
    r = _rate(scalar(Rate, "Rate") / m)
    if fees >= p0:
        raise ValueError("Fees must be smaller than Principal")
    pay = _pay(r, n, p0)
    f = lambda i: pay * _annuity_factor(i, n) - (p0 - fees)
    if fees == 0:
        return float(r * m)
    hi = max(abs(r), 1e-4) * 2
    while f(hi) > 0 and hi < 10:
        hi *= 2
    if f(hi) > 0:
        raise ValueError("No APR could be found")
    return float(brentq(f, r, hi, xtol=1e-15, rtol=1e-14) * m)


def refinancebreakeven(Balance, OldRate, NewRate, NumPeriods, Costs):
    """Payments saved by refinancing a loan over the remaining term and the periods needed to recoup the costs.

    Rates are per period.

    Example: refinancebreakeven(200000, 0.006, 0.0045, 300, 3000)
    """
    bal, n, costs = positive(scalar(Balance, "Balance"), "Balance"), _int(NumPeriods, "NumPeriods"), \
        nonnegative(scalar(Costs, "Costs"), "Costs")
    old, new = _pay(_rate(OldRate, "OldRate"), n, bal), _pay(_rate(NewRate, "NewRate"), n, bal)
    saving = old - new
    if saving <= 0:
        raise ValueError("The new rate does not lower the payment")
    return {"OldPayment": old, "NewPayment": new, "PaymentSaving": saving, "BreakEvenPeriods": costs / saving,
            "TotalSaving": saving * n - costs}


def leasevsbuy(Price, LeasePayment, NumPeriods, Rate, Residual=0, Due=1, TaxRate=0):
    """Present cost of leasing against buying an asset (lower is better).

    Buying costs the price less the discounted residual value and the tax shield of straight-line depreciation;
    leasing costs the after-tax lease payments. Rate is the per-period discount rate.

    Example: leasevsbuy(30000, 480, 48, 0.004, 12000, 1, 0.25)
    """
    price, lease, n = scalar(Price, "Price"), scalar(LeasePayment, "LeasePayment"), _int(NumPeriods, "NumPeriods")
    r, residual, due, tax = _rate(Rate), scalar(Residual, "Residual"), _due(Due), scalar(TaxRate, "TaxRate")
    if price <= 0 or lease < 0 or residual < 0 or residual > price or not 0 <= tax < 1:
        raise ValueError("Need Price > 0, LeasePayment >= 0, 0 <= Residual <= Price and 0 <= TaxRate < 1")
    pv_lease = lease * (1 - tax) * _annuity_factor(r, n, due)
    pv_buy = price - residual * (1 + r) ** (-n) - tax * (price - residual) / n * _annuity_factor(r, n)
    return {"PVLease": pv_lease, "PVBuy": pv_buy, "Advantage": pv_buy - pv_lease,
            "Cheaper": "lease" if pv_lease < pv_buy else "buy"}


# ---- capital budgeting and operating economics ---------------------------------------------------
def npv(Rate, CashFlows):
    """Net present value of cash flows at times 0, 1, 2, ... (Rate may be a vector for an NPV profile).

    Example: npv([0.05, 0.10], [-1000, 400, 500, 300])
    """
    flows = _flows(CashFlows)
    rates = vector(Rate, "Rate")
    if np.any(rates <= -1):
        raise ValueError("Rate must exceed -1")
    out = np.array([_npv(r, flows) for r in rates])
    return shaped(out) if np.ndim(Rate) else float(out[0])


def xnpv(Rate, CashFlows, Dates):
    """Net present value of dated cash flows with an actual/365 year fraction from the first date.

    Example: xnpv(0.09, [-1000, 300, 400, 500], ["2020-01-01", "2020-06-01", "2020-12-01", "2021-06-01"])
    """
    r = _rate(Rate)
    flows = _flows(CashFlows)
    dates = vector([_date_number(d) for d in np.asarray(Dates, dtype=object).reshape(-1)], "Dates")
    if dates.size != flows.size or np.any(dates < dates[0]):
        raise ValueError("Dates must match CashFlows in length and not precede the first date")
    return float(np.sum(flows / (1 + r) ** ((dates - dates[0]) / 365)))


def payback(CashFlows, Rate=0):
    """Payback period in periods (fractional by linear interpolation); Rate > 0 gives the discounted payback.

    Example: payback([-1000, 400, 400, 400], 0.08)
    """
    flows = _flows(CashFlows)
    r = _rate(Rate)
    pv = flows / (1 + r) ** np.arange(flows.size)
    cum = np.cumsum(pv)
    hit = np.nonzero(cum >= 0)[0]
    if flows[0] >= 0 or hit.size == 0:
        raise ValueError("The initial outlay is never recovered (or there is no outlay at time 0)")
    k = int(hit[0])
    return float(k - cum[k] / pv[k]) if cum[k] != 0 else float(k)


def profitabilityindex(Rate, CashFlows):
    """Profitability index: present value of the later cash flows divided by the initial outlay.

    Example: profitabilityindex(0.1, [-1000, 400, 500, 300])
    """
    flows, r = _flows(CashFlows), _rate(Rate)
    if flows[0] >= 0:
        raise ValueError("The first cash flow must be an outlay (negative)")
    return float((_npv(r, flows) - flows[0]) / -flows[0])


def eaa(Rate, CashFlows):
    """Equivalent annual annuity: the level yearly amount with the same NPV over the project life.

    Example: eaa(0.1, [-1000, 400, 500, 300])
    """
    flows, r = _flows(CashFlows), _rate(Rate)
    return float(_npv(r, flows) / _annuity_factor(r, flows.size - 1))


def crossoverrate(CashFlowsA, CashFlowsB):
    """Discount rate at which two projects have equal NPV (IRR of the difference of the cash flows).

    Example: crossoverrate([-1000, 500, 500, 300], [-1000, 100, 300, 800])
    """
    a, b = _flows(CashFlowsA, "CashFlowsA"), _flows(CashFlowsB, "CashFlowsB")
    n = max(a.size, b.size)
    a, b = np.pad(a, (0, n - a.size)), np.pad(b, (0, n - b.size))
    return float(_irr(a - b))


def mwrr(CashFlows, Times):
    """Money-weighted rate of return per unit of time for contributions (negative), withdrawals and final value.

    Example: mwrr([-1000, -500, 1700], [0, 0.5, 1])
    """
    flows, t = _flows(CashFlows), vector(Times, "Times", 2)
    if t.size != flows.size or np.any(t < 0) or np.any(np.diff(t) < 0):
        raise ValueError("Times must be nonnegative, nondecreasing and match CashFlows in length")
    if not (np.any(flows > 0) and np.any(flows < 0)):
        raise ValueError("Cash flows must contain both positive and negative values")
    f = lambda r: float(np.sum(flows / (1 + r) ** t))
    lo, hi = -0.999999, 1.0
    while f(lo) * f(hi) > 0 and hi < 1e9:
        hi *= 4
    if f(lo) * f(hi) > 0:
        raise ValueError("No rate of return could be found")
    return float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=500))


def breakeven(FixedCost, Price, VariableCost, TargetProfit=0):
    """Break-even (or target-profit) quantity and revenue from fixed cost, unit price and unit variable cost.

    Example: breakeven(50000, 25, 15, 10000)
    """
    fixed, price, var, target = (scalar(FixedCost, "FixedCost"), scalar(Price, "Price"),
                                 scalar(VariableCost, "VariableCost"), scalar(TargetProfit, "TargetProfit"))
    if fixed < 0 or var < 0 or price <= var:
        raise ValueError("Need FixedCost >= 0, VariableCost >= 0 and Price > VariableCost")
    margin = price - var
    units = (fixed + target) / margin
    return {"Units": units, "Revenue": units * price, "ContributionMargin": margin,
            "ContributionRatio": margin / price}


def degreeleverage(Quantity, Price, VariableCost, FixedCost, Interest=0):
    """Operating, financial and total leverage degrees at a given sales quantity.

    Example: degreeleverage(10000, 25, 15, 50000, 20000)
    """
    q, price, var, fixed, interest = (scalar(Quantity, "Quantity"), scalar(Price, "Price"),
                                      scalar(VariableCost, "VariableCost"), scalar(FixedCost, "FixedCost"),
                                      scalar(Interest, "Interest"))
    contribution = q * (price - var)
    ebit = contribution - fixed
    if ebit <= 0 or ebit - interest <= 0:
        raise ValueError("EBIT and EBIT less interest must be positive")
    dol, dfl = contribution / ebit, ebit / (ebit - interest)
    return {"EBIT": ebit, "DOL": dol, "DFL": dfl, "DTL": dol * dfl}


_MACRS = {
    3: [33.33, 44.45, 14.81, 7.41],
    5: [20.00, 32.00, 19.20, 11.52, 11.52, 5.76],
    7: [14.29, 24.49, 17.49, 12.49, 8.93, 8.92, 8.93, 4.46],
    10: [10.00, 18.00, 14.40, 11.52, 9.22, 7.37, 6.55, 6.55, 6.56, 6.55, 3.28],
    15: [5.00, 9.50, 8.55, 7.70, 6.93, 6.23, 5.90, 5.90, 5.91, 5.90, 5.91, 5.90, 5.91, 5.90, 5.91, 2.95],
    20: [3.750, 7.219, 6.677, 6.177, 5.713, 5.285, 4.888, 4.522, 4.462, 4.461, 4.462, 4.461, 4.462, 4.461,
         4.462, 4.461, 4.462, 4.461, 4.462, 4.461, 2.231],
}


def macrs(Cost, Class=5):
    """Yearly depreciation charges from the published half-year-convention table for 3-20 year property classes.

    Example: macrs(100000, 7)
    """
    cost, cls = scalar(Cost, "Cost"), scalar(Class, "Class")
    if cls not in _MACRS:
        raise ValueError("Class must be one of 3, 5, 7, 10, 15, 20")
    return cost * np.array(_MACRS[int(cls)]) / 100


def depdbswitch(Cost, Salvage, Life, Factor=2):
    """Declining-balance depreciation that switches to straight line once that gives a larger charge.

    Factor is 2 for double-declining balance. Full-year convention; the book value never drops below Salvage.

    Example: depdbswitch(10000, 1000, 5, 2)
    """
    cost, salvage, life, factor = (scalar(Cost, "Cost"), scalar(Salvage, "Salvage"), _int(Life, "Life"),
                                   scalar(Factor, "Factor"))
    if cost <= 0 or not 0 <= salvage <= cost or factor <= 0:
        raise ValueError("Need Cost > 0, 0 <= Salvage <= Cost and Factor > 0")
    book, out = cost, []
    for k in range(life):
        db = book * factor / life
        sl = (book - salvage) / (life - k)
        charge = min(max(db, sl), book - salvage)
        out.append(charge)
        book -= charge
    return np.array(out)


def deptaxshield(Depreciation, TaxRate, Rate=0):
    """Present value of the tax saved by a depreciation schedule (charges at the end of periods 1, 2, ...).

    Example: deptaxshield(macrs(100000, 5), 0.25, 0.08)
    """
    dep, tax, r = vector(Depreciation, "Depreciation"), scalar(TaxRate, "TaxRate"), _rate(Rate)
    if not 0 <= tax < 1:
        raise ValueError("TaxRate must lie in [0, 1)")
    return float(tax * np.sum(dep / (1 + r) ** np.arange(1, dep.size + 1)))


# ---- business valuation --------------------------------------------------------------------------
def wacc(EquityValue, DebtValue, CostEquity, CostDebt, TaxRate=0):
    """Weighted average cost of capital with after-tax cost of debt.

    Example: wacc(600, 400, 0.10, 0.06, 0.25)
    """
    e, d = nonnegative(scalar(EquityValue, "EquityValue"), "EquityValue"), \
        nonnegative(scalar(DebtValue, "DebtValue"), "DebtValue")
    ke, kd, tax = scalar(CostEquity, "CostEquity"), scalar(CostDebt, "CostDebt"), scalar(TaxRate, "TaxRate")
    if e + d <= 0 or not 0 <= tax < 1:
        raise ValueError("Need EquityValue + DebtValue > 0 and 0 <= TaxRate < 1")
    return float((e * ke + d * kd * (1 - tax)) / (e + d))


def capmreturn(RiskFree, Beta, MarketReturn):
    """Required equity return from the capital asset pricing line: Rf + Beta * (Rm - Rf).

    Example: capmreturn(0.03, [0.8, 1.2], 0.08)
    """
    rf, beta, rm = scalar(RiskFree, "RiskFree"), vector(Beta, "Beta"), scalar(MarketReturn, "MarketReturn")
    out = rf + beta * (rm - rf)
    return shaped(out) if np.ndim(Beta) else float(out[0])


def unleverbeta(LeveredBeta, DebtToEquity, TaxRate=0):
    """Asset (unlevered) beta from an equity beta by the Hamada relation.

    Example: unleverbeta(1.3, 0.5, 0.25)
    """
    b, de, tax = scalar(LeveredBeta, "LeveredBeta"), scalar(DebtToEquity, "DebtToEquity"), scalar(TaxRate, "TaxRate")
    if de < 0 or not 0 <= tax < 1:
        raise ValueError("Need DebtToEquity >= 0 and 0 <= TaxRate < 1")
    return float(b / (1 + (1 - tax) * de))


def releverbeta(UnleveredBeta, DebtToEquity, TaxRate=0):
    """Equity beta at a target debt-to-equity ratio from an asset beta (Hamada relation).

    Example: releverbeta(0.945, 0.8, 0.25)
    """
    b, de, tax = scalar(UnleveredBeta, "UnleveredBeta"), scalar(DebtToEquity, "DebtToEquity"), scalar(TaxRate, "TaxRate")
    if de < 0 or not 0 <= tax < 1:
        raise ValueError("Need DebtToEquity >= 0 and 0 <= TaxRate < 1")
    return float(b * (1 + (1 - tax) * de))


def ddmgordon(Dividend, Growth, Required):
    """Constant-growth dividend discount value: next dividend = Dividend * (1 + Growth), value = D1 / (r - g).

    Dividend is the dividend just paid.

    Example: ddmgordon(2.0, 0.04, 0.09)
    """
    d, g, r = scalar(Dividend, "Dividend"), scalar(Growth, "Growth"), scalar(Required, "Required")
    if r <= g:
        raise ValueError("Required return must exceed Growth")
    return float(d * (1 + g) / (r - g))


def ddmmultistage(Dividends, Required, TerminalGrowth):
    """Value of explicit dividends D1..DN plus a Gordon terminal value D_N(1+g)/(r-g) discounted from year N.

    Example: ddmmultistage([1.0, 1.2, 1.4, 1.6], 0.10, 0.03)
    """
    div, r, g = vector(Dividends, "Dividends"), _rate(Required, "Required"), scalar(TerminalGrowth, "TerminalGrowth")
    if r <= g:
        raise ValueError("Required return must exceed TerminalGrowth")
    n = div.size
    tv = div[-1] * (1 + g) / (r - g)
    return float(np.sum(div / (1 + r) ** np.arange(1, n + 1)) + tv / (1 + r) ** n)


def ddmtwostage(Dividend, HighGrowth, HighYears, Growth, Required):
    """Two-stage dividend discount value: HighGrowth for HighYears years, then constant Growth.

    Dividend is the dividend just paid.

    Example: ddmtwostage(1.5, 0.12, 5, 0.04, 0.10)
    """
    d, gh, n = scalar(Dividend, "Dividend"), scalar(HighGrowth, "HighGrowth"), _int(HighYears, "HighYears", 0)
    g, r = scalar(Growth, "Growth"), _rate(Required, "Required")
    if r <= g:
        raise ValueError("Required return must exceed Growth")
    t = np.arange(1, n + 1)
    stage = d * (1 + gh) ** t
    value = float(np.sum(stage / (1 + r) ** t))
    last = d * (1 + gh) ** n
    return value + last * (1 + g) / (r - g) / (1 + r) ** n


def _dcf(flows, r, g, multiple, metric, mid):
    n = flows.size
    t = np.arange(1, n + 1) - (0.5 if mid else 0.0)
    pv = float(np.sum(flows / (1 + r) ** t))
    if g is not None:
        if r <= g:
            raise ValueError("Rate must exceed TerminalGrowth")
        tv = flows[-1] * (1 + g) / (r - g)
        pv_tv = tv / (1 + r) ** (n - (0.5 if mid else 0.0))
    else:
        tv = multiple * metric
        pv_tv = tv / (1 + r) ** n
    return pv, tv, pv_tv


def fcfdcf(FreeCashFlows, Rate, TerminalGrowth=None, ExitMultiple=None, FinalMetric=None, MidYear=0):
    """Enterprise value from free cash flows plus a terminal value (Gordon growth or exit multiple).

    Give TerminalGrowth, or ExitMultiple together with FinalMetric (e.g. final-year EBITDA). With MidYear=1 flows
    are discounted half a year earlier (a Gordon terminal value too; an exit-multiple value stays at year N).

    Example: fcfdcf([100, 110, 120, 130, 140], 0.09, 0.025)
    """
    flows, r = vector(FreeCashFlows, "FreeCashFlows"), _rate(Rate)
    mid = bool(scalar(MidYear, "MidYear"))
    if (TerminalGrowth is None) == (ExitMultiple is None):
        raise ValueError("Give exactly one of TerminalGrowth or ExitMultiple")
    if TerminalGrowth is not None:
        pv, tv, pv_tv = _dcf(flows, r, scalar(TerminalGrowth, "TerminalGrowth"), None, None, mid)
    else:
        if FinalMetric is None:
            raise ValueError("ExitMultiple needs FinalMetric")
        pv, tv, pv_tv = _dcf(flows, r, None, scalar(ExitMultiple, "ExitMultiple"),
                             scalar(FinalMetric, "FinalMetric"), mid)
    ev = pv + pv_tv
    return {"EnterpriseValue": ev, "PVCashFlows": pv, "TerminalValue": tv, "PVTerminalValue": pv_tv,
            "TerminalShare": pv_tv / ev if ev != 0 else 0.0}


def equitybridge(EnterpriseValue, Debt, Cash=0, MinorityInterest=0, PreferredStock=0, Shares=1):
    """Equity value and value per share from enterprise value: EV - debt + cash - minorities - preferred.

    Example: equitybridge(5000, 1200, 300, 100, 50, 200)
    """
    ev, debt, cash = scalar(EnterpriseValue, "EnterpriseValue"), scalar(Debt, "Debt"), scalar(Cash, "Cash")
    mi, pref, shares = scalar(MinorityInterest, "MinorityInterest"), scalar(PreferredStock, "PreferredStock"), \
        positive(scalar(Shares, "Shares"), "Shares")
    equity = ev - debt + cash - mi - pref
    return {"EquityValue": equity, "PerShare": equity / shares, "NetDebt": debt - cash}


def dcfsensitivity(FreeCashFlows, Rates, Growths):
    """Grid of Gordon-growth enterprise values: one row per discount rate, one column per terminal growth.

    Example: dcfsensitivity([100, 110, 120], [0.08, 0.09, 0.10], [0.01, 0.02, 0.03])
    """
    flows, rates, growths = vector(FreeCashFlows, "FreeCashFlows"), vector(Rates, "Rates"), vector(Growths, "Growths")
    grid = np.empty((rates.size, growths.size))
    for i, r in enumerate(rates):
        _rate(r, "Rates")
        for j, g in enumerate(growths):
            pv, _, pv_tv = _dcf(flows, float(r), float(g), None, None, False)
            grid[i, j] = pv + pv_tv
    return grid


def rimvalue(BookValue, Earnings, Dividends, CostEquity, TerminalGrowth=0):
    """Residual-income equity value: book value plus discounted earnings above the cost of equity.

    Book value evolves by clean surplus (B_t = B_{t-1} + E_t - D_t); residual income after the last year grows at
    TerminalGrowth.

    Example: rimvalue(100, [12, 13, 14], [4, 4, 5], 0.10, 0.02)
    """
    b0, e, d = scalar(BookValue, "BookValue"), vector(Earnings, "Earnings"), vector(Dividends, "Dividends")
    ke, g = _rate(CostEquity, "CostEquity"), scalar(TerminalGrowth, "TerminalGrowth")
    if e.size != d.size or ke <= g:
        raise ValueError("Earnings and Dividends need equal length and CostEquity must exceed TerminalGrowth")
    book = b0 + np.concatenate(([0.0], np.cumsum(e - d)))
    ri = e - ke * book[:-1]
    n = e.size
    value = b0 + np.sum(ri / (1 + ke) ** np.arange(1, n + 1))
    value += ri[-1] * (1 + g) / (ke - g) / (1 + ke) ** n
    return float(value)


def eva(NOPAT, InvestedCapital, WACC):
    """Economic value added: NOPAT less a capital charge of InvestedCapital times WACC.

    Example: eva(900, 6000, 0.09)
    """
    return float(scalar(NOPAT, "NOPAT") - scalar(InvestedCapital, "InvestedCapital") * scalar(WACC, "WACC"))


def fcff(EBIT, TaxRate, Depreciation, CapitalExpenditure, ChangeInWorkingCapital):
    """Free cash flow to the firm: EBIT(1-t) + depreciation - capital expenditure - increase in working capital.

    Example: fcff(500, 0.25, 80, 120, 30)
    """
    ebit, tax = scalar(EBIT, "EBIT"), scalar(TaxRate, "TaxRate")
    if not 0 <= tax < 1:
        raise ValueError("TaxRate must lie in [0, 1)")
    return float(ebit * (1 - tax) + scalar(Depreciation, "Depreciation") - scalar(CapitalExpenditure,
                 "CapitalExpenditure") - scalar(ChangeInWorkingCapital, "ChangeInWorkingCapital"))


# ---- savings, inflation and returns --------------------------------------------------------------
def fvgrowing(Payment, Rate, Growth, NumPeriods, Due=0):
    """Future value of a contribution stream whose first payment grows by Growth each period.

    Example: fvgrowing(6000, 0.06, 0.03, 30)
    """
    p, r, g, n, due = scalar(Payment, "Payment"), _rate(Rate), scalar(Growth, "Growth"), \
        _int(NumPeriods, "NumPeriods"), _due(Due)
    if g <= -1:
        raise ValueError("Growth must exceed -1")
    return float(p * _growing_factor(r, g, n) * (1 + r) ** n * (1 + r * due))


def pvgrowing(Payment, Rate, Growth, NumPeriods, Due=0):
    """Present value of a growing payment stream (first payment Payment, then growing by Growth).

    Example: pvgrowing(40000, 0.05, 0.02, 25)
    """
    p, r, g, n, due = scalar(Payment, "Payment"), _rate(Rate), scalar(Growth, "Growth"), \
        _int(NumPeriods, "NumPeriods"), _due(Due)
    if g <= -1:
        raise ValueError("Growth must exceed -1")
    return float(p * _growing_factor(r, g, n) * (1 + r * due))


def savingsrequired(Target, Rate, NumPeriods, Initial=0, Growth=0, Due=0):
    """First contribution needed to reach Target after NumPeriods, given Initial savings and contribution Growth.

    Example: savingsrequired(1000000, 0.06, 30, 20000, 0.02)
    """
    target, r, n = scalar(Target, "Target"), _rate(Rate), _int(NumPeriods, "NumPeriods")
    init, g, due = scalar(Initial, "Initial"), scalar(Growth, "Growth"), _due(Due)
    unit = _growing_factor(r, g, n) * (1 + r) ** n * (1 + r * due)
    return float((target - init * (1 + r) ** n) / unit)


def sustainablewithdrawal(Balance, Rate, NumPeriods, Inflation=0, Residual=0, Due=0):
    """First withdrawal that exhausts Balance (less a Residual left at the end) when it rises with Inflation.

    Example: sustainablewithdrawal(1000000, 0.05, 30, 0.02)
    """
    bal, r, n = scalar(Balance, "Balance"), _rate(Rate), _int(NumPeriods, "NumPeriods")
    g, residual, due = scalar(Inflation, "Inflation"), scalar(Residual, "Residual"), _due(Due)
    if g <= -1 or bal <= 0 or residual < 0:
        raise ValueError("Need Balance > 0, Residual >= 0 and Inflation > -1")
    return float((bal - residual * (1 + r) ** (-n)) / (_growing_factor(r, g, n) * (1 + r * due)))


def realrate(Nominal, Inflation):
    """Exact real rate from nominal rate and inflation: (1+nominal)/(1+inflation) - 1 (arrays allowed).

    Example: realrate([0.05, 0.08], 0.03)
    """
    n, i = vector(Nominal, "Nominal"), vector(Inflation, "Inflation")
    if np.any(i <= -1):
        raise ValueError("Inflation must exceed -1")
    out = (1 + n) / (1 + i) - 1
    return shaped(out) if out.size > 1 else float(out[0])


def nominalrate(Real, Inflation):
    """Nominal rate that delivers a real rate at a given inflation rate: (1+real)(1+inflation) - 1.

    Example: nominalrate(0.02, 0.03)
    """
    r, i = vector(Real, "Real"), vector(Inflation, "Inflation")
    out = (1 + r) * (1 + i) - 1
    return shaped(out) if out.size > 1 else float(out[0])


def inflationadjust(Amount, Inflation, Years):
    """Amount scaled by (1+Inflation)^Years: a future price level for Years > 0, today's value for Years < 0.

    Example: inflationadjust(100, 0.03, 10)
    """
    a, i, y = vector(Amount, "Amount"), _rate(Inflation, "Inflation"), scalar(Years, "Years")
    out = a * (1 + i) ** y
    return shaped(out) if np.ndim(Amount) else float(out[0])


def cagr(BeginValue, EndValue, Years):
    """Compound annual growth rate between two positive values.

    Example: cagr(1000, 1800, 7)
    """
    b, e, y = scalar(BeginValue, "BeginValue"), scalar(EndValue, "EndValue"), scalar(Years, "Years")
    if b <= 0 or e <= 0 or y <= 0:
        raise ValueError("Values and Years must be positive")
    return float((e / b) ** (1 / y) - 1)


def timeweightedreturn(BeginValues, EndValues, Flows=0):
    """Chain-linked time-weighted return of sub-periods; Flows are deposits at the start of each sub-period.

    Returns the periodic returns and the cumulative return.

    Example: timeweightedreturn([1000, 1150, 1400], [1100, 1380, 1500], [0, 0, 200])
    """
    b, e = vector(BeginValues, "BeginValues"), vector(EndValues, "EndValues")
    f = np.broadcast_to(vector(Flows, "Flows"), b.shape) if np.size(Flows) in (1, b.size) else None
    if e.size != b.size or f is None:
        raise ValueError("BeginValues, EndValues and Flows must have the same length")
    base = b + f
    if np.any(base <= 0):
        raise ValueError("Begin value plus flow must be positive")
    periodic = e / base - 1
    return {"Periodic": periodic, "Cumulative": float(np.prod(1 + periodic) - 1)}


def bondladder(Investment, Years, Yields):
    """Equal-sized ladder of annual-coupon par bonds: cash flows per year and rung, income and average yield.

    Years are the maturities of the rungs; each bond is bought at par with coupon equal to its yield.

    Example: bondladder(50000, [1, 2, 3, 4, 5], [0.03, 0.032, 0.034, 0.036, 0.038])
    """
    total, years, y = positive(scalar(Investment, "Investment"), "Investment"), vector(Years, "Years"), \
        vector(Yields, "Yields")
    if years.size != y.size or np.any(years < 1) or np.any(years != np.round(years)):
        raise ValueError("Years must be integers >= 1 and match Yields in length")
    par = total / years.size
    horizon = int(years.max())
    flows = np.zeros((horizon, years.size))
    for j, (m, c) in enumerate(zip(years.astype(int), y)):
        flows[:m, j] = par * c
        flows[m - 1, j] += par
    return {"Cashflows": flows, "YearlyTotal": flows.sum(axis=1), "FaceValue": par,
            "AverageYield": float(y.mean()), "FirstYearIncome": float(par * y.sum())}


# ---- currency parity -----------------------------------------------------------------------------
def _fx_args(Compounding):
    return choice(Compounding, ("simple", "annual", "continuous"), "Compounding")


def fxforward(Spot, DomesticRate, ForeignRate, Time, Compounding="simple"):
    """Forward exchange rate from covered interest parity (quoted as domestic currency per foreign unit).

    Compounding is 'simple', 'annual' or 'continuous'.

    Example: fxforward(1.10, 0.04, 0.02, 0.5)
    """
    s, rd, rf, t = positive(scalar(Spot, "Spot"), "Spot"), scalar(DomesticRate, "DomesticRate"), \
        scalar(ForeignRate, "ForeignRate"), positive(scalar(Time, "Time"), "Time")
    kind = _fx_args(Compounding)
    if kind == "simple":
        return float(s * (1 + rd * t) / (1 + rf * t))
    if kind == "annual":
        return float(s * ((1 + rd) / (1 + rf)) ** t)
    return float(s * np.exp((rd - rf) * t))


def fximpliedrate(Spot, Forward, ForeignRate, Time, Compounding="simple"):
    """Domestic interest rate implied by spot, forward and the foreign rate (inverse of the parity forward).

    Example: fximpliedrate(1.10, 1.1107843, 0.02, 0.5)
    """
    s, f, rf, t = positive(scalar(Spot, "Spot"), "Spot"), positive(scalar(Forward, "Forward"), "Forward"), \
        scalar(ForeignRate, "ForeignRate"), positive(scalar(Time, "Time"), "Time")
    kind = _fx_args(Compounding)
    ratio = f / s
    if kind == "simple":
        return float((ratio * (1 + rf * t) - 1) / t)
    if kind == "annual":
        return float(ratio ** (1 / t) * (1 + rf) - 1)
    return float(np.log(ratio) / t + rf)


def fxforwardpoints(Spot, Forward, PipFactor=10000):
    """Forward points (forward minus spot, scaled by PipFactor) and the annualised forward premium.

    Example: fxforwardpoints(1.10, 1.1108)
    """
    s, f, p = positive(scalar(Spot, "Spot"), "Spot"), positive(scalar(Forward, "Forward"), "Forward"), \
        positive(scalar(PipFactor, "PipFactor"), "PipFactor")
    return {"Points": (f - s) * p, "Premium": f / s - 1}


def triarbitrage(AB, BC, CA):
    """Triangular arbitrage check from quotes AB (B per A), BC (C per B) and CA (A per C).

    Converting one unit of A around the loop A->B->C->A returns AB*BC*CA units; a product above 1 is profitable
    in that direction and below 1 in the reverse direction.

    Example: triarbitrage(1.10, 0.90, 1.02)
    """
    ab, bc, ca = positive(scalar(AB, "AB"), "AB"), positive(scalar(BC, "BC"), "BC"), positive(scalar(CA, "CA"), "CA")
    product = ab * bc * ca
    if abs(product - 1) < 1e-12:
        return {"Product": product, "Profit": 0.0, "Direction": "none"}
    if product > 1:
        return {"Product": product, "Profit": product - 1, "Direction": "A->B->C->A"}
    return {"Product": product, "Profit": 1 / product - 1, "Direction": "A->C->B->A"}


# ---- financial statement analysis ----------------------------------------------------------------
def liquidityratios(CurrentAssets, CurrentLiabilities, Inventory=0, Cash=0):
    """Current, quick (acid-test) and cash ratios from balance-sheet items.

    Example: liquidityratios(500, 300, 150, 80)
    """
    ca, cl, inv, cash = (scalar(CurrentAssets, "CurrentAssets"), positive(scalar(CurrentLiabilities,
                         "CurrentLiabilities"), "CurrentLiabilities"), scalar(Inventory, "Inventory"),
                         scalar(Cash, "Cash"))
    return {"Current": ca / cl, "Quick": (ca - inv) / cl, "Cash": cash / cl}


def leverageratios(TotalDebt, Equity, TotalAssets, EBIT, InterestExpense):
    """Debt-to-equity, debt-to-assets, equity multiplier and interest cover.

    Example: leverageratios(400, 600, 1000, 150, 30)
    """
    d, e, a = scalar(TotalDebt, "TotalDebt"), positive(scalar(Equity, "Equity"), "Equity"), \
        positive(scalar(TotalAssets, "TotalAssets"), "TotalAssets")
    ebit, i = scalar(EBIT, "EBIT"), positive(scalar(InterestExpense, "InterestExpense"), "InterestExpense")
    return {"DebtToEquity": d / e, "DebtToAssets": d / a, "EquityMultiplier": a / e, "InterestCover": ebit / i}


def dupont(NetIncome, Revenue, Assets, Equity, PretaxIncome=None, EBIT=None):
    """DuPont decomposition of return on equity: margin x asset turnover x equity multiplier (3-step).

    With PretaxIncome and EBIT the five-step form (tax burden, interest burden, EBIT margin, turnover, leverage).

    Example: dupont(80, 1000, 800, 500, 110, 140)
    """
    ni, rev, a, eq = scalar(NetIncome, "NetIncome"), positive(scalar(Revenue, "Revenue"), "Revenue"), \
        positive(scalar(Assets, "Assets"), "Assets"), positive(scalar(Equity, "Equity"), "Equity")
    out = {"NetMargin": ni / rev, "AssetTurnover": rev / a, "EquityMultiplier": a / eq, "ROE": ni / eq}
    if (PretaxIncome is None) != (EBIT is None):
        raise ValueError("Give both PretaxIncome and EBIT, or neither")
    if PretaxIncome is not None:
        ebt, ebit = scalar(PretaxIncome, "PretaxIncome"), scalar(EBIT, "EBIT")
        if ebt == 0 or ebit == 0:
            raise ValueError("PretaxIncome and EBIT must be nonzero")
        out.update({"TaxBurden": ni / ebt, "InterestBurden": ebt / ebit, "EBITMargin": ebit / rev})
    return out


def altmanz(WorkingCapital, RetainedEarnings, EBIT, EquityValue, Sales, TotalAssets, TotalLiabilities,
            Model="public"):
    """Altman Z-score and zone from five ratios.

    Model 'public' (listed manufacturers, EquityValue = market capitalisation), 'private' (book equity) or
    'services' (no sales term, book equity). Zones: distress below 1.81 / 1.23 / 1.10, safe above 2.99 / 2.90 / 2.60.

    Example: altmanz(200, 300, 150, 900, 1200, 1000, 500)
    """
    wc, re_, ebit, eq, sales = (scalar(WorkingCapital, "WorkingCapital"), scalar(RetainedEarnings,
                                "RetainedEarnings"), scalar(EBIT, "EBIT"), scalar(EquityValue, "EquityValue"),
                                scalar(Sales, "Sales"))
    ta, tl = positive(scalar(TotalAssets, "TotalAssets"), "TotalAssets"), \
        positive(scalar(TotalLiabilities, "TotalLiabilities"), "TotalLiabilities")
    kind = choice(Model, ("public", "private", "services"), "Model")
    x1, x2, x3, x4, x5 = wc / ta, re_ / ta, ebit / ta, eq / tl, sales / ta
    if kind == "public":
        z, lo, hi = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5, 1.81, 2.99
    elif kind == "private":
        z, lo, hi = 0.717 * x1 + 0.847 * x2 + 3.107 * x3 + 0.420 * x4 + 0.998 * x5, 1.23, 2.90
    else:
        z, lo, hi = 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4, 1.10, 2.60
    zone = "distress" if z < lo else ("safe" if z > hi else "grey")
    return {"Score": float(z), "Zone": zone}


def piotroski(NetIncome, OperatingCashFlow, TotalAssets, LongTermDebt, CurrentRatio, SharesOutstanding,
              GrossMargin, AssetTurnover):
    """Piotroski F-score (0-9) from two-element [previous, current] vectors of the eight inputs.

    Signals: positive ROA, positive operating cash flow, rising ROA, cash flow above income (per asset), falling
    long-term debt to assets, rising current ratio, no new shares, rising gross margin, rising asset turnover.
    ROA is net income over total assets of the same year.

    Example: piotroski([50, 60], [70, 80], [500, 520], [100, 90], [1.1, 1.3], [100, 100], [0.30, 0.32], [1.0, 1.1])
    """
    def pair(value, name):
        v = vector(value, name)
        if v.size != 2:
            raise ValueError(f"{name} must be a [previous, current] pair")
        return v

    ni, cfo, ta = pair(NetIncome, "NetIncome"), pair(OperatingCashFlow, "OperatingCashFlow"), \
        pair(TotalAssets, "TotalAssets")
    ltd, cr, sh = pair(LongTermDebt, "LongTermDebt"), pair(CurrentRatio, "CurrentRatio"), \
        pair(SharesOutstanding, "SharesOutstanding")
    gm, at = pair(GrossMargin, "GrossMargin"), pair(AssetTurnover, "AssetTurnover")
    if np.any(ta <= 0):
        raise ValueError("TotalAssets must be positive")
    roa = ni / ta
    signals = {"PositiveROA": roa[1] > 0, "PositiveCashFlow": cfo[1] > 0, "RisingROA": roa[1] > roa[0],
               "CashFlowAboveIncome": cfo[1] / ta[1] > roa[1], "FallingLeverage": ltd[1] / ta[1] < ltd[0] / ta[0],
               "RisingCurrentRatio": cr[1] > cr[0], "NoNewShares": sh[1] <= sh[0], "RisingGrossMargin": gm[1] > gm[0],
               "RisingTurnover": at[1] > at[0]}
    out = {k: int(bool(v)) for k, v in signals.items()}
    out["Score"] = int(sum(out.values()))
    return out


def cashconversioncycle(Inventory, CostOfGoodsSold, Receivables, Revenue, Payables, Days=365):
    """Cash conversion cycle: days inventory + days sales outstanding - days payables outstanding.

    Example: cashconversioncycle(200, 1200, 150, 1500, 100)
    """
    inv, cogs, rec, rev, pay = (scalar(Inventory, "Inventory"), positive(scalar(CostOfGoodsSold,
                                "CostOfGoodsSold"), "CostOfGoodsSold"), scalar(Receivables, "Receivables"),
                                positive(scalar(Revenue, "Revenue"), "Revenue"), scalar(Payables, "Payables"))
    days = positive(scalar(Days, "Days"), "Days")
    dio, dso, dpo = inv / cogs * days, rec / rev * days, pay / cogs * days
    return {"DIO": dio, "DSO": dso, "DPO": dpo, "CCC": dio + dso - dpo}


def numeric_corp_m39():
    return {
        "Loans and amortization (M39)": (ipmt, ppmt, cumipmt, cumprinc, loanschedule, varrateloan, extrapayoff,
                                         loanbalance, aprfees, refinancebreakeven, leasevsbuy),
        "Capital budgeting and depreciation (M39)": (npv, xnpv, payback, profitabilityindex, eaa, crossoverrate,
                                                     mwrr, breakeven, degreeleverage, macrs, depdbswitch,
                                                     deptaxshield),
        "Business valuation (M39)": (wacc, capmreturn, unleverbeta, releverbeta, ddmgordon, ddmmultistage,
                                     ddmtwostage, fcfdcf, equitybridge, dcfsensitivity, rimvalue, eva, fcff),
        "Savings, inflation and returns (M39)": (fvgrowing, pvgrowing, savingsrequired, sustainablewithdrawal,
                                                 realrate, nominalrate, inflationadjust, cagr,
                                                 timeweightedreturn, bondladder),
        "Currency parity (M39)": (fxforward, fximpliedrate, fxforwardpoints, triarbitrage),
        "Statement analysis (M39)": (liquidityratios, leverageratios, dupont, altmanz, piotroski,
                                     cashconversioncycle),
    }
