import re
import numpy as np
import polars as pl
import math
from functools import lru_cache
from typing import TypeVar, overload, cast
from .._internal import native_formula_adduct_counts, native_clean_formula_counts
from ..hrms_core import legacy_formula_array

from .element_table import (
    NUM_ELEMENTS,
    ELEMENTS,
    ELEMENT_MASSES,
    ELEMENT_SYMBOLS,
    ELEMENT_REGEXES,
    validate_formula_array,
)

formula_array_element_dtype = np.int64

clean_formula_pattern = r'(([A-Z][a-z]?\d*))+'

element_masses = np.array(ELEMENT_MASSES, dtype=np.float64)  # For mass calculation
num_elements= NUM_ELEMENTS
#gets a formula string and a mass, returns True/False, and the formula
@lru_cache(maxsize = None)
def formula_fits_mass(formula: str, mass: float, mass_tolerance:float=3e-6) -> bool:
    if formula is None or formula == '':
        return False
    else:
        element_array = format_formula_string_to_array(formula)
        if np.any(element_array < 0):
            return False

    try:
        calculated_mass = np.inner(element_masses, element_array)
        calculated_mass = float(calculated_mass)
        mass = float(mass)
        return math.isclose(calculated_mass, mass, rel_tol=mass_tolerance, abs_tol=0.0)
    except Exception as e:
        print(f"Error in formula_fits_mass: {e}")
        print(f"Formula: {formula}, Mass: {mass}")
        return False

@lru_cache(maxsize = None)
def get_precursor_ion_formula_array(entry):
    formula_string = re.search(r'Formula: (.+)', entry)
    if formula_string is None:
        return np.zeros(NUM_ELEMENTS, dtype=formula_array_element_dtype)
    formula = formula_string.group(1)

    precursor_type = re.search(r'Precursor_type: (.+)', entry)
    if precursor_type is None:
        return format_formula_string_to_array(formula)
    precursor_type = (precursor_type.group(1)).removeprefix('[').removesuffix(']')
    precursor_ion_formula = precursor_type.replace('M',formula)

    return format_formula_string_to_array(precursor_ion_formula)

#gets a formula string, returns an array of the elements in the formula, can handle +- in formula.
@lru_cache(maxsize = None)
def format_formula_string_to_array(raw_formula : str) -> np.ndarray:
    return np.asarray(native_formula_adduct_counts(raw_formula), dtype=formula_array_element_dtype)

@lru_cache(maxsize = None)
def clean_formula_string_to_array(formula: str) -> np.ndarray:
    return np.asarray(native_clean_formula_counts(formula), dtype=formula_array_element_dtype)

T = TypeVar("T", pl.DataFrame, pl.LazyFrame)

# @overload
# def formula_to_array(df: pl.DataFrame, input_col_name: str, output_col_name: str) -> pl.DataFrame: ...
# @overload
# def formula_to_array(df: pl.LazyFrame, input_col_name: str, output_col_name: str) -> pl.LazyFrame: ...

def formula_to_array(df: T, input_col_name: str, output_col_name: str) -> T:
   
    if isinstance(df, pl.DataFrame):
        lf = df.lazy()
        eager = True
    elif isinstance(df, pl.LazyFrame):
        lf = df
        eager = False
    else:
        raise TypeError(f"In function 'formula_to_array', df must be a Polars DataFrame or LazyFrame, got {type(df)}")
    result = lf.with_columns(legacy_formula_array(pl.col(input_col_name)).alias(output_col_name))
    result = result.drop(list(ELEMENT_SYMBOLS), strict=False)
    if eager:
        result = result.collect(engine="streaming")
    return cast(T, result) # this simply tells the type checker that result is of type T, which we know. the eager check above ensures we return the correct type.

if __name__ == '__main__':
    main_df = pl.DataFrame({
        'MOLECULAR_FORMULA': ['C11H14BrNO2', 'C9H12BrN', 'C9H12BN', 'C9H12Br','C9H12B','Br', 'Br2']
    }).lazy()
    main_df = formula_to_array(main_df, 'MOLECULAR_FORMULA', 'formula_array')
    print(main_df.collect())