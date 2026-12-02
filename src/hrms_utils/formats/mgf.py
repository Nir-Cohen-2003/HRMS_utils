from pathlib import Path

import polars as pl

from .._internal import native_parse_mgf, native_read_all_ms2_files


def read_all_ms2_files(dir_path: Path | str) -> pl.DataFrame:
    """Reads all MGF files in a directory and extracts MS2 spectra."""
    return native_read_all_ms2_files([str(path) for path in Path(dir_path).glob("*.mgf")])


def parse_mgf(mgf_path: str | Path, includes_MSn: bool = False) -> pl.LazyFrame:
    """Thin parser for MGF files. Returns a LazyFrame with unified column names."""
    return native_parse_mgf(str(Path(mgf_path)), includes_MSn)


read_mgf_to_dataframe = parse_mgf
