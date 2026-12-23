"""Spectrum and connectivity-level recovery summaries."""

from __future__ import annotations
import json
from pathlib import Path
import polars as pl
from .comparison import reference_source_allowed


def summarize(
    recovered_files: list[Path],
    reference: Path,
    exclusions: list[str],
    source: str,
    output: Path,
) -> None:
    reference_keys = (
        pl.scan_parquet(reference)
        .filter((pl.col("mslevel") == 2) & reference_source_allowed(exclusions, source))
        .select(pl.col("base_inchikey").drop_nulls().unique())
        .collect()
        .get_column("base_inchikey")
    )
    recovered = pl.concat(
        [pl.read_parquet(path) for path in recovered_files], how="diagonal_relaxed"
    ).with_columns(
        pl.col("base_inchikey")
        .is_in(reference_keys.implode())
        .alias("has_external_ms2_any_ion")
    )
    if (
        len(recovered_files) != 1
        or recovered_files[0] != output / "recovered_ms2.parquet"
    ):
        recovered.write_parquet(output / "recovered_ms2.parquet")
    recovered.filter(
        pl.col("has_fragment_peaks") & ~pl.col("spectrum_mismatch")
    ).write_parquet(output / "usable_unflagged.parquet")
    population = recovered.filter(pl.col("has_fragment_peaks"))
    structures = (
        population.filter(pl.col("base_inchikey").is_not_null())
        .group_by("base_inchikey")
        .agg(
            pl.len().alias("spectrum_count"),
            (pl.col("comparison_status") == "good_match").sum().alias("good_spectra"),
            (pl.col("comparison_status") == "comparable_poor_match")
            .sum()
            .alias("poor_spectra"),
            pl.col("reference_count").sum().alias("reference_pair_count"),
            pl.col("smiles").drop_nulls().unique().sort().alias("smiles"),
            pl.col("has_external_ms2_any_ion").any().alias("has_external_ms2_any_ion"),
            (~pl.col("spectrum_mismatch")).sum().alias("clean_unflagged_spectra"),
        )
        .with_columns(
            ((pl.col("good_spectra") > 0) & (pl.col("poor_spectra") > 0)).alias(
                "mixed_evidence"
            ),
            pl.when(pl.col("good_spectra") > 0)
            .then(pl.lit("good"))
            .when(pl.col("poor_spectra") > 0)
            .then(pl.lit("bad_without_good"))
            .when(pl.col("reference_pair_count") > 0)
            .then(pl.lit("inconclusive"))
            .otherwise(pl.lit("no_compatible_reference"))
            .alias("status"),
        )
        .sort("base_inchikey")
    )
    structures.write_parquet(output / "structures.parquet")
    counts = {
        "population": "unique assignments with fragment peaks before mismatch filtering; structures are base InChIKey connectivities",
        "spectra": len(population),
        "unknown_identity_spectra": population.get_column("base_inchikey").null_count(),
        "structures": len(structures),
        "mixed_structures": structures.get_column("mixed_evidence").sum(),
        "clean_unflagged_spectra": len(population.filter(~pl.col("spectrum_mismatch"))),
        "structure_status": structures.group_by("status")
        .agg(
            pl.len().alias("structures"),
            pl.col("spectrum_count").sum().alias("spectra"),
        )
        .to_dicts(),
        "spectrum_status": population.group_by("comparison_status").len().to_dicts(),
        "any_ion_absent_structures": len(
            structures.filter(~pl.col("has_external_ms2_any_ion"))
        ),
    }
    (output / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
