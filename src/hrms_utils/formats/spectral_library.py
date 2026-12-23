import logging
from datetime import datetime
from pathlib import Path
from typing import Callable, TextIO, TypeVar, cast

import polars as pl
from .._internal import MsReadyAudit

from ..formula_annotation.element_table import (
    NEGATIVE_ADDUCT_DECODING,
    POSITIVE_ADDUCT_DECODING,
)
from ..hrms_core import *
from .. import _internal
from .._internal import (native_parse_collision_energy, native_parse_collision_energy_series, native_deduplicate_spectra, native_deduplicate_parquet,
    native_normalize_library_plan, native_annotate_library_plan, native_process_library_batch, native_compute_precursor_formula, native_enrich_with_pubchem, native_fill_missing_inchikeys, native_infer_formulas, native_standardize_structures, native_select_output_columns,
    native_filter_invalid_entries, native_add_base_inchikey, native_normalize_ion_mode,
    native_normalize_precursor_type_strings, native_annotate_and_filter_metadata, native_fill_missing_mslevel,
    native_annotate_spectra, native_add_precursor_type_indicators, native_add_molecular_ion_info,
    native_add_spectral_information_score, native_extract_collision_energy, native_remove_electronic_noise,
    native_combine_library_files, native_scan_library,
    native_library_stats,
    native_write_failure_report, native_collect_library_plan)
from . import mgf, nist_mspec

polarsFrame = TypeVar("polarsFrame", pl.DataFrame, pl.LazyFrame)


def _apply_native_plan(data: polarsFrame, operation: Callable[..., pl.LazyFrame], *args: object) -> polarsFrame:
    if isinstance(data, pl.DataFrame):
        return cast(polarsFrame, native_collect_library_plan(operation(data.lazy(), *args)))
    return cast(polarsFrame, operation(data, *args))

# Default Polars execution engine to streaming for the pipeline in this module.
pl.Config.set_engine_affinity("streaming")


def _select_output_columns(lf: pl.LazyFrame) -> pl.LazyFrame:
    return native_select_output_columns(lf)


def _deduce_output_path(files: list[Path | str]) -> Path:
    """Deduce the default output Parquet path from the input file list.

    - One file  -> ``<file>.parquet``
    - Multiple  -> ``<parent_dir>/<parent_dir>.parquet``
    """
    first = Path(files[0])
    if len(files) == 1:
        return first.with_suffix(".parquet")
    return first.parent / f"{first.parent.name}.parquet"


def _log(logger: logging.Logger | TextIO | None, msg: str) -> None:
    """Emit ``msg`` to ``logger`` with a timestamp, flushing immediately.

    Accepts a :class:`logging.Logger` (configured by the CLI) or a file-like
    object such as ``sys.stdout`` for backwards compatibility.
    """
    if logger is None:
        return
    timestamp = datetime.now().isoformat(timespec="seconds")
    if isinstance(logger, logging.Logger):
        logger.info(msg)
    else:
        logger.write(f"{timestamp} {msg}\n")
        try:
            logger.flush()
        except Exception:
            pass


def _collect_logged(
    lf: pl.LazyFrame, logger: logging.Logger | TextIO | None, label: str
) -> pl.DataFrame:
    """Call ``lf.collect()`` and log ``label`` immediately before and after."""
    _log(logger, f"before {label}")
    result = native_collect_library_plan(lf)
    _log(logger, f"after {label}")
    return result


def _run_logged(
    logger: logging.Logger | TextIO | None, label: str, func, *args, **kwargs
):
    """Call ``func(*args, **kwargs)`` and log ``label`` immediately before and after."""
    _log(logger, f"before {label}")
    result = func(*args, **kwargs)
    _log(logger, f"after {label}")
    return result


def _get_stats_str(lf: pl.LazyFrame, prefix: str = "", clean_only: bool = False) -> str:
    return native_library_stats(lf, prefix, clean_only)


def process_single_file(
    path: Path | str,
    raw_fragment_tolerance_ppm: float = 10.0,
    normalized_fragment_tolerance_ppm: float = 5.0,
    molecular_ion_tolerance_ppm: float = 5.0,
    includes_MSn: bool = False,
    lazy: bool = False,
    clean_identifiers: bool = True,
    annotate: bool = True,
    logger: logging.Logger | TextIO | None = None,
) -> pl.DataFrame | pl.LazyFrame:
    """Unified entry point for processing a single spectral library file (MSP, MSPEC, MGF).

    When ``annotate`` is ``False`` the pipeline only normalizes metadata and
    returns a frame that is not yet annotated. ``process_spectral_library``
    uses this mode so it can apply MS-Ready standardization and
    precursor-type inference before running spectral annotation.
    """
    path = Path(path)
    lf = _parse_file(path, includes_MSn=includes_MSn)

    # Add source file metadata
    lf = native_combine_library_files([(lf, path.name)])

    # Run processing pipeline
    lf = _process_pipeline(
        lf,
        raw_fragment_tolerance_ppm=raw_fragment_tolerance_ppm,
        normalized_fragment_tolerance_ppm=normalized_fragment_tolerance_ppm,
        molecular_ion_tolerance_ppm=molecular_ion_tolerance_ppm,
        clean_identifiers=clean_identifiers,
        annotate=annotate,
        logger=logger,
    )

    if not lazy:
        return _collect_logged(
            lf, logger, f"collecting processed single file ({path.name})"
        )
    return lf


def process_spectral_library(
    files: list[Path | str],
    raw_fragment_tolerance_ppm: float = 10.0,
    normalized_fragment_tolerance_ppm: float = 5.0,
    molecular_ion_tolerance_ppm: float = 5.0,
    includes_MSn: bool = False,
    pubchem_path: Path | None = None,
    pubchem_fill_missing_only: bool = True,
    min_explained_intensity: float | None = None,
    dedup_threshold: float = 0.99,
    deduplicate: bool = True,
    clean_identifiers: bool = True,
    inchikey_changes_path: Path | None = None,
    output_path: Path | None = None,
    logger: logging.Logger | TextIO | None = None,
    batch_size: int = 500_000,
    *,
    recover_ms2: bool = False,
    max_cleavages: int = 1,
    compare_ms2: bool = False,
    reference: Path | None = None,
    recovery_report: Path | None = None,
    structures: list[Path] | None = None,
    prepared_library: bool = False,
    ms2_tolerance_ppm: float = 5.0,
) -> pl.LazyFrame:
    """Prepare a library and return a lazy scan of its output Parquet."""
    if not files:
        raise ValueError("At least one input file is required")
    if output_path is None:
        output_path = _deduce_output_path(files)
        if prepared_library:
            suffix = "recovered" if recover_ms2 else "deduplicated"
            output_path = output_path.with_stem(f"{output_path.stem}_{suffix}")
    _log(logger, f"Preparing {len(files)} library file(s)")
    spectra, molecules = _internal.native_prepare_library(
        [Path(path) for path in files], Path(output_path), prepared_library,
        raw_fragment_tolerance_ppm, normalized_fragment_tolerance_ppm,
        molecular_ion_tolerance_ppm, ms2_tolerance_ppm, includes_MSn,
        pubchem_path, pubchem_fill_missing_only, min_explained_intensity,
        dedup_threshold, deduplicate, clean_identifiers, inchikey_changes_path,
        batch_size, recover_ms2, max_cleavages, compare_ms2, reference,
        recovery_report, structures or [],
    )
    _log(logger, f"Prepared {spectra} spectra and {molecules} structures in {output_path}")
    return native_scan_library(str(output_path))


def _parse_file(path: Path, includes_MSn: bool = False) -> pl.LazyFrame:
    suffix = path.suffix.lower()
    if suffix in [".mspec", ".msp"]:
        return nist_mspec.parse_mspec(path)
    elif suffix == ".mgf":
        # Note: we use the new parse_mgf which returns a LazyFrame and has unified columns
        return mgf.parse_mgf(path, includes_MSn=includes_MSn)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")


def _process_pipeline(
    lf: pl.LazyFrame,
    raw_fragment_tolerance_ppm: float,
    normalized_fragment_tolerance_ppm: float,
    molecular_ion_tolerance_ppm: float,
    clean_identifiers: bool = True,
    annotate: bool = True,
    logger: logging.Logger | TextIO | None = None,
) -> pl.LazyFrame:
    """
    Core processing pipeline.
    including organizing of metadata, spectrum annotation

    When ``annotate`` is ``False`` the pipeline only normalizes metadata
    (precursor-type strings, base InChIKey, instrument flags, collision
    energy extraction, optional InChIKey filling). Precursor-formula
    computation and spectral annotation are deferred to the caller so that
    :func:`process_spectral_library` can run them after MS-Ready
    standardization and precursor-type inference.
    """
    if clean_identifiers:
        lf = _fill_missing_inchikeys(lf, logger=logger)
    lf = native_normalize_library_plan(lf, _internal.__file__)
    if annotate:
        lf = _compute_precursor_formula(lf, logger=logger)
        lf = native_annotate_library_plan(
            lf, raw_fragment_tolerance_ppm, normalized_fragment_tolerance_ppm,
            molecular_ion_tolerance_ppm, _internal.__file__,
        )

    return _select_output_columns(lf)


def _process_batch(
    df: pl.DataFrame,
    raw_fragment_tolerance_ppm: float,
    normalized_fragment_tolerance_ppm: float,
    molecular_ion_tolerance_ppm: float,
    min_explained_intensity: float | None,
    logger: logging.Logger | TextIO | None = None,
) -> pl.DataFrame:
    result, filled, inferred, dropped = native_process_library_batch(
        df, raw_fragment_tolerance_ppm, normalized_fragment_tolerance_ppm,
        molecular_ion_tolerance_ppm, min_explained_intensity, _internal.__file__,
        list(NEGATIVE_ADDUCT_DECODING.items()), list(POSITIVE_ADDUCT_DECODING.items()),
    )
    if filled > 0 or inferred > 0:
        print(f"Inferred molecular_formula for {filled} rows and precursor_type for {inferred} rows from MS-Ready SMILES")
    if dropped is not None:
        _log(logger, f"Applied explained intensity filter (>= {min_explained_intensity}); dropped {dropped} rows")
    return result


def _filter_invalid_entries(lf: pl.LazyFrame) -> pl.LazyFrame:
    return native_filter_invalid_entries(lf)


def _fill_missing_inchikeys(
    lf: pl.LazyFrame, logger: logging.Logger | TextIO | None = None
) -> pl.LazyFrame:
    return _run_logged(logger, "filling missing InChIKeys", native_fill_missing_inchikeys, lf)


def _add_base_inchikey(lf: pl.LazyFrame) -> pl.LazyFrame:
    return native_add_base_inchikey(lf)


def _compute_precursor_formula(
    lf: pl.LazyFrame, logger: logging.Logger | TextIO | None = None
) -> pl.LazyFrame:
    _log(logger, "before computing precursor formula")
    result = native_compute_precursor_formula(
        lf, _internal.__file__, list(NEGATIVE_ADDUCT_DECODING.items()), list(POSITIVE_ADDUCT_DECODING.items()),
    )
    _log(logger, "after computing precursor formula")
    return result


def _fill_molecular_formula_and_infer_precursor_type(
    df: pl.DataFrame, tolerance_ppm: float
) -> pl.DataFrame:
    result, filled, inferred = native_infer_formulas(df, tolerance_ppm)
    if filled > 0 or inferred > 0:
        print(f"Inferred molecular_formula for {filled} rows and precursor_type for {inferred} rows from MS-Ready SMILES")
    return result


def _normalize_ion_mode(lf: pl.LazyFrame) -> pl.LazyFrame:
    return native_normalize_ion_mode(lf)


def _normalize_precursor_type_strings(lf: pl.LazyFrame) -> pl.LazyFrame:
    return native_normalize_precursor_type_strings(lf)


def _annotate_and_filter_metadata(data: polarsFrame) -> polarsFrame:
    return _apply_native_plan(data, native_annotate_and_filter_metadata)


def _parse_energy_string(
    raw: str | None, is_orbitrap: bool
) -> tuple[float | None, float | None, list[float] | None]:
    return native_parse_collision_energy(raw, is_orbitrap)


def _parse_energy_series(series: pl.Series) -> pl.Series:
    return native_parse_collision_energy_series(series)


def _extract_collision_energy_values(data: polarsFrame) -> polarsFrame:
    return _apply_native_plan(data, native_extract_collision_energy, _internal.__file__)


def _fill_missing_mslevel(data: polarsFrame) -> polarsFrame:
    return _apply_native_plan(data, native_fill_missing_mslevel)


def _remove_electronic_noise(data: polarsFrame) -> polarsFrame:
    return _apply_native_plan(data, native_remove_electronic_noise, _internal.__file__)


def _annotate_spectra(data: polarsFrame, raw_fragment_tolerance_ppm: float, normalized_fragment_tolerance_ppm: float) -> polarsFrame:
    return _apply_native_plan(data, native_annotate_spectra, raw_fragment_tolerance_ppm, normalized_fragment_tolerance_ppm, _internal.__file__)


def _add_precursor_type_indicators(data: polarsFrame) -> polarsFrame:
    return _apply_native_plan(data, native_add_precursor_type_indicators)


def _add_molecular_ion_info(data: polarsFrame, molecular_ion_tolerance_ppm: float) -> polarsFrame:
    return _apply_native_plan(data, native_add_molecular_ion_info, molecular_ion_tolerance_ppm)


def _add_spectral_information_score(data: polarsFrame) -> polarsFrame:
    return _apply_native_plan(data, native_add_spectral_information_score, _internal.__file__)


def _deduplicate_spectra(
    lf: pl.LazyFrame,
    fragment_tolerance_ppm: float,
    molecular_ion_tolerance_ppm: float,
    threshold: float,
    work_dir: Path,
    output_stem: str,
    logger: logging.Logger | TextIO | None = None,
) -> tuple[pl.LazyFrame, list[Path]]:
    result, paths, messages = native_deduplicate_spectra(
        lf, fragment_tolerance_ppm, molecular_ion_tolerance_ppm, threshold,
        str(work_dir), output_stem,
    )
    for message in messages:
        _log(logger, message)
    return result, [Path(path) for path in paths]


_DEDUP_REQUIRED_COLUMNS: list[str] = ["base_inchikey", "precursor_mz", "cleaned_normalized_mz", "cleaned_normalized_intensity", "source_file", "is_orbitrap", "is_TOF", "collision_energy_NCE"]


def deduplicate_spectra(
    input_path: Path,
    output_path: Path,
    fragment_tolerance_ppm: float = 5.0,
    molecular_ion_tolerance_ppm: float = 5.0,
    threshold: float = 0.99,
    logger: logging.Logger | TextIO | None = None,
) -> pl.LazyFrame:
    """Deduplicate an already-annotated spectral library Parquet in place.

    Unlike :func:`process_spectral_library`, this skips parsing, normalization,
    enrichment, and annotation: ``input_path`` must be a Parquet file produced
    by a prior ``process_spectral_library(..., deduplicate=False)`` run (or
    equivalent) and must contain the annotation columns listed in
    :data:`_DEDUP_REQUIRED_COLUMNS`.

    The deduplicated frame is streamed to ``output_path`` and a
    :class:`pl.LazyFrame` scanning that Parquet is returned. Temporary
    dedup artifacts (candidate pairs, duplicate pairs, duplicate indices)
    are removed before returning; the ``<output_stem>.overlap_matrix.txt``
    diagnostic is intentionally left next to the output, matching the full
    pipeline's behavior.
    """
    assert input_path.suffix.lower() == ".parquet", (
        f"deduplicate_spectra expects a .parquet input, got: {input_path}"
    )

    input_lf = native_scan_library(str(input_path))

    # Fail fast: a prepared library must already carry every column the dedup
    # join/similarity steps read. A missing column means the input was not
    # produced by the full annotation pipeline.
    schema_columns = set(input_lf.collect_schema().names())
    missing = [c for c in _DEDUP_REQUIRED_COLUMNS if c not in schema_columns]
    assert len(missing) == 0, (
        f"Input Parquet {input_path} is missing required dedup columns: {missing}. "
        f"Provide a library produced by process_spectral_library(deduplicate=False)."
    )

    result, messages = native_deduplicate_parquet(
        str(input_path), str(output_path), fragment_tolerance_ppm,
        molecular_ion_tolerance_ppm, threshold,
    )
    for message in messages:
        _log(logger, message)
    return result


def _enrich_with_pubchem(
    lf: pl.LazyFrame, pubchem_path: Path, fill_missing_only: bool = False
) -> pl.LazyFrame:
    return native_enrich_with_pubchem(lf, str(pubchem_path), fill_missing_only)


def _finish_msready_audit(audit: MsReadyAudit, logger: logging.Logger | TextIO | None) -> None:
    result = audit.finish()
    if result is None:
        return
    count, path = result
    message = f"Discarded {count} rows with multiple MS-Ready products; full results saved to {path}"
    if isinstance(logger, logging.Logger):
        logger.warning(message)
    elif logger is not None:
        logger.write(f"WARNING: {message}\n")
        logger.flush()
    else:
        logging.getLogger(__name__).warning(message)


def _standardize_structures_with_failures(
    df: pl.DataFrame, audit: MsReadyAudit | None = None, row_offset: int = 0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    owns_audit = audit is None
    if audit is None:
        audit = MsReadyAudit()
    standardized, failed = native_standardize_structures(df, audit, row_offset)
    if owns_audit:
        _finish_msready_audit(audit, None)
    return standardized, failed


def _standardize_structures(df: pl.DataFrame) -> pl.DataFrame:
    """MS-Ready standardization with per-call failure reporting."""
    standardized, failed_df = _standardize_structures_with_failures(df)

    if not failed_df.is_empty():
        num_failed_keys, num_failed_rows = native_write_failure_report([failed_df], "failed_structures.parquet")
        print(
            f"Standardization failed for {num_failed_keys} unique InChIKeys ({num_failed_rows} total rows). Saved to 'failed_structures.parquet'."
        )

    return standardized
