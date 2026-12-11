"""Aggregator for the M32 finance-curve, geodesy, aerospace and navigation commands."""

from . import geo_aero_m32 as aero
from . import geo_curves_m32 as curves
from . import geo_map_m32 as mapping
from . import geo_nav_m32 as nav
from . import geo_portfolio_m32 as portfolio


def numeric_geo_m32_groups():
    return {
        "Financial": curves.numeric_curves_m32() + portfolio.numeric_portfolio_m32(),
        "Mapping": mapping.numeric_map_m32(),
        "Aerospace": aero.numeric_aero_m32(),
        "Navigation": nav.numeric_nav_m32(),
    }
