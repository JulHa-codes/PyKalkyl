"""Core text commands introduced in M25."""

from . import text_search_m25 as search, text_split_m25 as layout, text_values_m25 as values


def numeric_text_m25_groups():
    """Return the M25 string constructors, indexing, search, and layout commands."""
    return {
        "Text processing": (
            values.string, values.strings, values.isstring, values.strlength, values.strtrim,
            values.strip, values.lower, values.upper, values.reverse,
            search.startsWith, search.endsWith, search.replace, search.erase,
            search.extractAfter, search.extractBefore, search.extractBetween,
            search.insertAfter, search.insertBefore, layout.split, layout.splitlines,
            layout.strjoin, search.strfind, search.strcmp, search.strcmpi, layout.str2double,
            search.strrep, search.count, search.matches, layout.join, layout.strcat,
        ),
    }
