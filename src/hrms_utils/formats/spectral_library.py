import gc
import logging
import os
import tempfile
import time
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
    native_combine_library_files, native_sink_library_plan, native_scan_library, native_collect_library_slice,
    native_library_row_count, native_snapshot_identifiers, native_identifier_changes, native_drop_original_identifiers,
    native_write_library_frame, native_identifier_counts, native_library_stats,
    native_write_failure_report, native_write_identifier_changes, native_collect_library_plan, native_capture_audit_smiles)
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
) -> pl.LazyFrame:
    """Unified entry point for processing multiple spectral library files with deduplication and enrichment.

    The annotated (and, if requested, deduplicated) frame is always streamed
    to a Parquet file on disk and a :class:`pl.LazyFrame` scanning the
    resulting Parquet is returned. When ``output_path`` is not provided it
    is deduced from the input file list: a single file yields
    ``<file>.parquet``; multiple files yield
    ``<parent_dir>/<parent_dir>.parquet``.

    Processing is performed in batches to keep peak memory low:

    1. All input files are parsed with minimal work and concatenated into a
       single intermediate Parquet.
    2. Metadata is normalized once on the full frame and written to a second
       intermediate Parquet.
    3. A uniform MS-Ready mapping is built once from the unique molecular
       identifiers (with optional PubChem enrichment folded in). The mapping
       is applied inside the batch loop so every row receives the same
       standardized identifier for a given base InChIKey.
    4. The normalized frame is read in batches of ``batch_size`` rows; each
       batch applies the MS-Ready mapping and runs the full annotation
       pipeline, then is written to a per-batch Parquet file.
    5. Per-batch files are concatenated (and optionally deduplicated using the
       streaming engine) into the final output Parquet. All intermediate files
       are removed before returning.
    """

    t0 = time.perf_counter()
    if output_path is None:
        output_path = _deduce_output_path(files)

    output_dir = output_path.parent
    output_stem = output_path.stem
    parsed_path = output_dir / f"{output_stem}.parsed.parquet"
    normalized_path = output_dir / f"{output_stem}.normalized.parquet"
    temp_paths: list[Path] = [parsed_path, normalized_path]
    batch_paths: list[Path] = []
    dedup_temp_paths: list[Path] = []
    msready_audit: MsReadyAudit | None = None

    try:
        # ------------------------------------------------------------------
        # 1. Parse all files with minimal per-file work.
        # ------------------------------------------------------------------
        t_parse = time.perf_counter()
        lazyframes: list[tuple[pl.LazyFrame, str]] = []
        for f in files:
            ti = time.perf_counter()
            path = Path(f)
            lf = _parse_file(path, includes_MSn=includes_MSn)
            lazyframes.append((lf, path.name))
            _log(logger, f"[{time.perf_counter() - ti:.2f}s] Parsed {f}")

        combined_lf = native_combine_library_files(lazyframes)
        _run_logged(
            logger,
            "sinking parsed files to Parquet",
            native_sink_library_plan,
            combined_lf, str(parsed_path),
        )
        _log(
            logger,
            f"[{time.perf_counter() - t_parse:.2f}s] Parsed all files to {parsed_path}",
        )

        current_path = parsed_path

        # ------------------------------------------------------------------
        # 2. Metadata normalization (once on the full frame).
        # ------------------------------------------------------------------
        t_meta = time.perf_counter()
        df = _collect_logged(
            _process_pipeline(
                native_scan_library(str(current_path)),
                raw_fragment_tolerance_ppm=raw_fragment_tolerance_ppm,
                normalized_fragment_tolerance_ppm=normalized_fragment_tolerance_ppm,
                molecular_ion_tolerance_ppm=molecular_ion_tolerance_ppm,
                clean_identifiers=clean_identifiers,
                annotate=False,
                logger=logger,
            ),
            logger,
            "normalizing metadata",
        )
        _log(
            logger,
            f"[{time.perf_counter() - t_meta:.2f}s] Normalized metadata",
        )

        # Persist the metadata-normalized frame so the batch loop always reads
        # from a single source.
        native_write_library_frame(df, str(normalized_path))

        # The parsed intermediate is no longer needed now that normalization is
        # persisted; remove it to avoid leaving unused Parquets behind.
        _log(logger, f"removing parsed intermediate {parsed_path}")
        parsed_path.unlink(missing_ok=True)

        # ------------------------------------------------------------------
        # 3. Optional PubChem/standardization identifier stats.
        # ------------------------------------------------------------------
        if pubchem_path is not None:
            missing_both_count, have_both_count = native_identifier_counts(str(normalized_path))
            _log(
                logger,
                f"Identifier status before PubChem: {missing_both_count} rows missing both SMILES and InChI, "
                f"{have_both_count} rows have both",
            )

        # ------------------------------------------------------------------
        # 4. Process batches through the annotation pipeline.
        # ------------------------------------------------------------------
        total_rows = native_library_row_count(str(normalized_path))
        num_batches = max(1, (total_rows + batch_size - 1) // batch_size)
        _log(
            logger,
            f"Processing {total_rows} rows in {num_batches} batch(es) of up to {batch_size} rows",
        )

        batch_paths: list[Path] = []
        failed_batches: list[pl.DataFrame] = []
        msready_audit = MsReadyAudit(str(output_path)) if clean_identifiers else None
        changed_batches: list[pl.DataFrame] = []
        for batch_idx in range(num_batches):
            _log(logger, f"before batch {batch_idx + 1}/{num_batches}")
            t_batch = time.perf_counter()
            offset = batch_idx * batch_size

            batch_df = native_collect_library_slice(str(normalized_path), offset, batch_size)
            if clean_identifiers:
                batch_df = native_capture_audit_smiles(batch_df)

            # Optional PubChem enrichment inside the batch loop.
            if pubchem_path is not None:
                batch_df = _collect_logged(
                    _enrich_with_pubchem(
                        batch_df.lazy(),
                        pubchem_path,
                        fill_missing_only=pubchem_fill_missing_only,
                    ),
                    logger,
                    f"PubChem enrichment in batch {batch_idx + 1}/{num_batches}",
                )

            # Optional MS-Ready standardization inside the batch loop.
            if clean_identifiers:
                # Preserve pre-standardization identifier columns for change
                # tracking/CSV output.
                batch_df = native_snapshot_identifiers(batch_df)
                batch_df, failed_df = _run_logged(
                    logger,
                    f"MS-Ready standardization in batch {batch_idx + 1}/{num_batches}",
                    _standardize_structures_with_failures,
                    batch_df,
                    msready_audit,
                    offset,
                )
                if not failed_df.is_empty():
                    failed_batches.append(failed_df)

                if inchikey_changes_path is not None:
                    changed_batch = native_identifier_changes(batch_df)
                    if changed_batch.height > 0:
                        changed_batches.append(changed_batch)

                batch_df = native_drop_original_identifiers(batch_df)

                # Drop rows whose standardization left them without any identifier.
                pre_filter = batch_df.height
                batch_df = _collect_logged(
                    _filter_invalid_entries(batch_df.lazy()),
                    logger,
                    f"filtering invalid entries in batch {batch_idx + 1}/{num_batches}",
                )
                dropped = pre_filter - batch_df.height
                if dropped > 0:
                    _log(
                        logger,
                        f"Dropped {dropped} rows with no molecular identifier in batch {batch_idx + 1}/{num_batches}",
                    )
            else:
                _log(
                    logger,
                    "Skipped identifier standardization (clean_identifiers=False)",
                )

            batch_df = _process_batch(
                batch_df,
                raw_fragment_tolerance_ppm=raw_fragment_tolerance_ppm,
                normalized_fragment_tolerance_ppm=normalized_fragment_tolerance_ppm,
                molecular_ion_tolerance_ppm=molecular_ion_tolerance_ppm,
                min_explained_intensity=min_explained_intensity,
                logger=logger,
            )

            batch_path = output_dir / f"{output_stem}.batch_{batch_idx:06d}.parquet"
            native_write_library_frame(batch_df, str(batch_path))
            batch_paths.append(batch_path)

            # Drop the batch from memory.
            batch_df = None  # type: ignore[assignment]
            del batch_df

            _log(
                logger,
                f"[{time.perf_counter() - t_batch:.2f}s] after batch {batch_idx + 1}/{num_batches}",
            )

        # Write accumulated standardization failures and InChIKey changes once.
        if failed_batches:
            num_failed_keys, num_failed_rows = native_write_failure_report(failed_batches, "failed_structures.parquet")
            _log(
                logger,
                f"Standardization failed for {num_failed_keys} unique InChIKeys "
                f"({num_failed_rows} total rows). Saved to 'failed_structures.parquet'.",
            )
        if changed_batches:
            native_write_identifier_changes(changed_batches, str(inchikey_changes_path))

        # The normalized intermediate is no longer needed now that all batches
        # have been written; remove it to avoid leaving unused Parquets behind.
        _log(logger, f"removing normalized intermediate {normalized_path}")
        normalized_path.unlink(missing_ok=True)

        # ------------------------------------------------------------------
        # 6. Concatenate batches and optionally deduplicate.
        # ------------------------------------------------------------------
        batch_glob = output_dir / f"{output_stem}.batch_*.parquet"
        combined_lf = native_scan_library(str(batch_glob))

        if deduplicate:
            t4 = time.perf_counter()

            stats_lf = combined_lf
            _log(logger, "Library Statistics (Pre-deduplication):")
            _log(logger, _get_stats_str(stats_lf))
            _log(logger, "Library Statistics (Clean Precursors Only):")
            _log(logger, _get_stats_str(stats_lf, clean_only=True))

            combined_lf, dedup_temp_paths = _deduplicate_spectra(
                combined_lf,
                fragment_tolerance_ppm=normalized_fragment_tolerance_ppm,
                molecular_ion_tolerance_ppm=molecular_ion_tolerance_ppm,
                threshold=dedup_threshold,
                work_dir=output_dir,
                output_stem=output_stem,
                logger=logger,
            )
            _log(logger, f"[{time.perf_counter() - t4:.2f}s] Built deduplication plan")

            t6 = time.perf_counter()
            _run_logged(
                logger,
                "sinking deduplicated library to Parquet",
                native_sink_library_plan,
                combined_lf, str(output_path),
            )
            _log(
                logger,
                f"[{time.perf_counter() - t6:.2f}s] Sank deduplicated library to {output_path}",
            )
        else:
            _log(logger, "Skipped deduplication (deduplicate=False)")
            t6 = time.perf_counter()
            _run_logged(
                logger,
                "sinking final library to Parquet",
                native_sink_library_plan,
                combined_lf, str(output_path),
            )
            _log(
                logger,
                f"[{time.perf_counter() - t6:.2f}s] Sank final library to {output_path}",
            )

        result_lf = native_scan_library(str(output_path))
        if deduplicate:
            _log(logger, "Library Statistics (Post-deduplication):")
            _log(logger, _get_stats_str(result_lf))
            _log(
                logger,
                "Library Statistics (Post-deduplication, Clean Precursors Only):",
            )
            _log(logger, _get_stats_str(result_lf, clean_only=True))
        else:
            _log(logger, "Library Statistics (Final):")
            _log(logger, _get_stats_str(result_lf))

        _log(logger, f"[{time.perf_counter() - t0:.2f}s] Total execution time")
        return result_lf
    finally:
        try:
            if msready_audit is not None:
                _finish_msready_audit(msready_audit, logger)
        finally:
            for p in temp_paths:
                p.unlink(missing_ok=True)
            for p in batch_paths:
                p.unlink(missing_ok=True)
            for p in dedup_temp_paths:
                p.unlink(missing_ok=True)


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
