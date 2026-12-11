"""Cell, structure, table, and elementwise callback commands."""

from . import cells_m26 as cells, structures_m26 as structures, tables_m26 as tables


def numeric_containers_m26_groups():
    return {
        "Cell arrays": (
            cells.cell, cells.iscell, cells.cellstr, cells.iscellstr, cells.cell2mat, cells.mat2cell,
            cells.num2cell, cells.cellfun, cells.arrayfun,
        ),
        "Structures": (
            structures.struct, structures.isstruct, structures.isfield, structures.fieldnames,
            structures.getfield, structures.setfield, structures.rmfield, structures.orderfields,
            structures.struct2cell, structures.cell2struct, structures.structfun, structures.namedargs2cell,
        ),
        "Tables": (tables.table, tables.istable, tables.array2table, tables.table2array),
    }
