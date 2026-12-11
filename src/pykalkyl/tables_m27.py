"""Catalog groups for structured data and time introduced in M27."""

from . import calendar_dates_m27 as date
from . import calendar_duration_m27 as elapsed
from . import categorical_m27 as cat
from . import table_columns_m27 as columns
from . import table_groups_m27 as groups
from . import table_reshape_m27 as reshape
from . import timetable_m27 as tt


def numeric_tables_m27_groups():
    """Return the new table, categorical, and calendar entries."""
    return {
        "Table operations": (
            columns.width, columns.height, columns.istabular, columns.head, columns.tail, columns.variables,
            columns.vartype, columns.rowfilter, columns.addvars, columns.removevars, columns.movevars,
            columns.renamevars, columns.splitvars, columns.mergevars, columns.convertvars,
            columns.struct2table, columns.cell2table, columns.table2cell, columns.table2struct,
            reshape.innerjoin, reshape.outerjoin, reshape.stack, reshape.unstack, reshape.rows2vars,
            groups.groupfilter, groups.groupsummary, groups.grouptransform, groups.rowfun, groups.varfun,
            groups.summary, groups.pivot,
        ),
        "Categorical data": (
            cat.categorical, cat.categories, cat.countcats, cat.iscategorical, cat.isordinal, cat.isundefined,
            cat.iscategory, cat.addcats, cat.removecats, cat.renamecats, cat.reordercats, cat.mergecats, cat.setcats,
        ),
        "Timetables": (
            tt.timetable, tt.array2timetable, tt.table2timetable, tt.timetable2table, tt.istimetable,
            tt.synchronize, tt.retime, tt.timerange, tt.withtol,
        ),
        "Calendar calculations": (
            elapsed.caldays, elapsed.caldiff, date.calendar, elapsed.calendarDuration, elapsed.calmonths,
            elapsed.calquarters, elapsed.calweeks, elapsed.calyears, elapsed.iscalendarduration, date.dateshift,
            date.etime, date.exceltime, date.isdst, date.m2xdate, date.now, date.today, date.tzoffset, date.weeknum,
            date.years, date.yyyymmdd, date.x2mdate, date.timezones,
        ),
    }
