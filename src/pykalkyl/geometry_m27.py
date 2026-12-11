"""Graph, geometric and color commands introduced in M27."""

from . import alpha_geometry_m27 as alpha, colors_m27 as color, graph_blocks_m27 as blocks
from . import graph_network_m27 as network, graph_restructure_m27 as structure, graph_scores_m27 as scores
from . import polygon_boolean_m27 as boolean, polygon_m27 as polygon


def numeric_geometry_m27_groups():
    return {
        "Graphs and networks": (
            blocks.allcycles, blocks.allpaths, blocks.bctree, blocks.biconncomp, scores.centrality,
            structure.condensation, blocks.cyclebasis, structure.edgecount, structure.findedge,
            structure.findnode, structure.flipedge, structure.inedges, network.isisomorphic,
            structure.ismultigraph, network.isomorphism, structure.laplacian, network.maxflow,
            structure.outedges, structure.reordernodes, structure.rmnode, structure.simplify,
            structure.transclosure, structure.transreduction,
        ),
        "Computational geometry": (
            alpha.alphaShape, alpha.alphaSpectrum, alpha.alphaTriangulation, alpha.boundaryFacets,
            alpha.criticalAlpha, alpha.inShape, polygon.nearestvertex, alpha.numRegions,
            alpha.surfaceArea, alpha.volume, polygon.boundingbox, alpha.boundary, polygon.centroid,
            polygon.perimeter, polygon.polyshape, polygon.ishole, polygon.isinterior,
            polygon.numboundaries, polygon.numsides, polygon.regions, polygon.rmboundary,
            polygon.rmholes, polygon.sortboundaries, polygon.sortregions, polygon.translate,
            polygon.rotate, polygon.scale, boolean.subtract, boolean.overlaps,
        ),
        "Colormaps and colors": (
            color.viridis, color.turbo, color.jet, color.hsv, color.hot, color.cool, color.spring,
            color.summer, color.autumn, color.winter, color.gray, color.bone, color.copper,
            color.pink, color.colorcube, color.prism, color.flag, color.lines, color.orderedcolors,
            color.brighten, color.rgb2hex, color.hex2rgb, color.cmap2gray,
        ),
    }
