"""Aggregator for the M34 spherical-geometry, projection, terrain and space-frame commands."""

from . import geo_proj_m34 as proj
from . import geo_space_m34 as space
from . import geo_sphere_m34 as sphere
from . import geo_terrain_m34 as terrain


def numeric_geo_m34_groups():
    return {
        "Spherical geometry and tracks (M34)": sphere.numeric_sphere_m34(),
        "Map projections and reference systems (M34)": proj.numeric_proj_m34(),
        "Terrain rasters (M34)": terrain.numeric_terrain_m34(),
        "Space time scales and frames (M34)": space.numeric_space_m34(),
    }
