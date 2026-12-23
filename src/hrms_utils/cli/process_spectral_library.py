"""
Process Spectral Library files (MSP/MSPEC/MGF) to a single Parquet file.

Usage:
    build-spectral-library <path>

Where <path> can be:
- A single library file (.msp/.mspec/.mgf)
- A directory containing library files
"""

import logging
from pathlib import Path


def collect_library_files(path: Path) -> list[Path]:
    """Collect all supported library files from the given path."""
    valid_suffixes = {".msp", ".mspec", ".mgf", ".MSP", ".MSPEC", ".MGF"}

    if path.is_file():
        assert path.suffix in valid_suffixes, (
            f"File {path} does not have a valid library suffix: {path.suffix}"
        )
        return [path]

    if path.is_dir():
        files = [
            f for f in path.iterdir() if f.is_file() and f.suffix in valid_suffixes
        ]
        assert len(files) > 0, f"No library files found in directory: {path}"
        return sorted(files)

    raise ValueError(f"Path does not exist or is not a file/directory: {path}")


def configure_file_logging(log_path: Path) -> logging.Logger:
    """Configure real-time file logging so crashes can be pinpointed by timestamp."""
    logging.basicConfig(
        filename=str(log_path),
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    return logging.getLogger("hrms_utils.formats.spectral_library")


def main() -> None:
    """Run the shared native spectral library command-line interface."""
    import sys

    from hrms_utils import _internal

    try:
        _internal.native_build_spectral_library(sys.argv[1:])
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
