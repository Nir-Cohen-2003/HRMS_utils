from pathlib import Path

import polars as pl

from .._internal import native_parse_mspec, native_split_mspec_entries


def parse_mspec(path: Path | str) -> pl.LazyFrame:
    """Thin parser for MSPEC/MSP files. Extracts raw fields from text."""
    return native_parse_mspec(str(Path(path)))


def _split_entries(file_contents: str) -> list[str]:
    return native_split_mspec_entries(file_contents)


from .spectral_library import process_single_file as read_MSPEC_file
from .spectral_library import process_spectral_library as create_nist_dataframe
