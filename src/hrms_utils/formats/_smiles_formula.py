"""Molecular formula counts in the library's fixed element order."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import polars as pl

from hrms_utils._internal import native_smiles_formula_counts


def smiles_to_formula(smiles: Iterable[str] | pl.Series) -> np.ndarray | pl.Series:
    is_series = isinstance(smiles, pl.Series)
    values = smiles if is_series else pl.Series("smiles", list(smiles), dtype=pl.String)
    counts = native_smiles_formula_counts(values)
    return counts if is_series else counts.to_numpy().reshape((-1, 12))
