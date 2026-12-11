"""Aggregator for the M34 finance, financial-instrument and risk-management commands."""

from . import finance_credit_m34 as credit
from . import finance_exotics_m34 as exotics
from . import finance_models_m34 as models
from . import finance_options_m34 as options
from . import finance_portfolio_m34 as portfolio
from . import finance_rates_m34 as rates


def numeric_finance_m34_groups():
    return {
        "Financial Instruments: Equity Options (M34)": options.numeric_options_m34(),
        "Financial Instruments: Exotic and Multi-Asset Options (M34)": exotics.numeric_exotics_m34(),
        "Financial Instruments: Jump, Stochastic-Volatility and SABR Models (M34)": models.numeric_models_m34(),
        "Financial Instruments: Rate Curves, Caps and Swaptions (M34)": rates.numeric_rates_m34(),
        "Risk Management: Credit, CDS, Loss Measures and Reserving (M34)": credit.numeric_credit_m34(),
        "Financial: Portfolio Optimization (M34)": portfolio.numeric_portfolio_m34(),
    }
