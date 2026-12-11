"""Aggregator for the M39 finance packages (fixed income, risk, econometrics, corporate finance, simulation)."""

import importlib

_PACKAGES = (
    ("finance_fixedincome_m39", "numeric_fixedincome_m39"),
    ("finance_risk_m39", "numeric_risk_m39"),
    ("finance_econ_m39", "numeric_econ_m39"),
    ("finance_corp_m39", "numeric_corp_m39"),
    ("finance_mc_m39", "numeric_mc_m39"),
)


def numeric_finance_m39_groups():
    groups = {}
    for module, factory in _PACKAGES:
        package = getattr(importlib.import_module(f".{module}", __package__), factory)()
        for category, commands in package.items():
            groups[category] = (*groups.get(category, ()), *commands)
    return groups
