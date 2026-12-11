"""Numerical geometry commands introduced in M25."""

from . import geometry_coordinates_m25 as coordinates
from . import geometry_mesh_m25 as mesh
from . import geometry_simplex_m25 as simplex


def numeric_geometry_m25_groups():
    return {
        "Coordinates and polygons": (
            coordinates.cart2pol, coordinates.pol2cart, coordinates.cart2sph, coordinates.sph2cart,
            coordinates.rectint, coordinates.polyarea, coordinates.inpolygon,
        ),
        "Triangulations": (
            simplex.convhull, simplex.convhulln, simplex.delaunay, simplex.delaunayn, simplex.dsearchn, simplex.tsearchn,
            mesh.triangulation, mesh.delaunayTriangulation, mesh.pointLocation, mesh.nearestNeighbor,
            mesh.incenter, mesh.circumcenter, mesh.faceNormal, mesh.vertexNormal, mesh.freeBoundary, mesh.edges,
            mesh.edgeAttachments, mesh.vertexAttachments, mesh.neighbors, mesh.cartesianToBarycentric,
            mesh.barycentricToCartesian, mesh.isInterior, mesh.featureEdges,
        ),
    }
