"""Language, validation and text commands introduced in M27."""

from . import core_values_m27 as values, display_m27 as display
from . import regex_m27 as regex, validation_m27 as validation


def numeric_core_m27_groups():
    return {
        "Argument validation": (
            validation.mustBeA, validation.mustBeBetween, validation.mustBeColumn, validation.mustBeFinite,
            validation.mustBeFloat, validation.mustBeGreaterThan, validation.mustBeGreaterThanOrEqual,
            validation.mustBeInteger, validation.mustBeLessThan, validation.mustBeLessThanOrEqual,
            validation.mustBeMatrix, validation.mustBeMember, validation.mustBeNegative, validation.mustBeNonempty,
            validation.mustBeNonmissing, validation.mustBeNonNan, validation.mustBeNonnegative,
            validation.mustBeNonpositive, validation.mustBeNonsparse, validation.mustBeNonzero,
            validation.mustBeNonzeroLengthText, validation.mustBeNumeric, validation.mustBeNumericOrLogical,
            validation.mustBePositive, validation.mustBeReal, validation.mustBeRow, validation.mustBeScalar,
            validation.mustBeScalarOrEmpty, validation.mustBeSorted, validation.mustBeSparse, validation.mustBeText,
            validation.mustBeTextScalar, validation.mustBeValidVariableName, validation.mustBeVector,
            validation.mustBeVectorOrEmpty, validation.validateattributes, validation.validatestring,
            validation.mustBeFile, validation.mustBeFolder,
        ),
        "Language": (
            values.isvarname, values.namelengthmax, values.iskeyword, values.isa, values.isobject,
            values.ismethod, values.isprop,
        ),
        "Arrays": (values.plus, values.uminus, values.uplus, values.xor, values.true, values.false,
                   values.Inf, values.NaN, values.NaT),
        "Elementary math": (values.i, values.pi),
        "Text processing": (
            display.disp, display.fprintf, display.sprintf, display.newline, display.blanks, display.deblank,
            regex.strsplit, regex.regexpi, regex.regexp, regex.regexprep, regex.regexptranslate,
        ),
        "Files and platform": (values.isfile, values.isfolder, values.fullfile, values.fileparts, values.filesep,
                               values.ismac, values.isunix),
    }
