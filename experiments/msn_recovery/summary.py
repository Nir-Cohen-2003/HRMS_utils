"""Spectrum and connectivity-level recovery summaries."""

from __future__ import annotations
import json
from pathlib import Path
import polars as pl
from .comparison import reference_source_allowed


def aggregate_structures(
    population: pl.DataFrame, reference_missing: bool
) -> pl.DataFrame:
    """Summarize each connectivity using the established evidence precedence."""
    return (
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
            pl.when(pl.col("has_external_ms2_any_ion").fill_null(False).any())
            .then(pl.lit(True))
            .when(pl.col("has_external_ms2_any_ion").is_null().any())
            .then(pl.lit(None, dtype=pl.Boolean))
            .otherwise(pl.lit(False))
            .alias("has_external_ms2_any_ion"),
            (pl.col("comparison_status") == "independence_unverified")
            .any()
            .alias("independence_unverified"),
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
            .when(pl.lit(reference_missing))
            .then(pl.lit("reference_not_supplied"))
            .when(pl.col("independence_unverified"))
            .then(pl.lit("independence_unverified"))
            .otherwise(pl.lit("no_compatible_reference"))
            .alias("status"),
        )
        .sort("base_inchikey")
    )


def summarize(
    recovered_files: list[Path],
    reference: Path | None,
    exclusions: list[str],
    source: str,
    output: Path,
) -> None:
    recovered = pl.concat(
        [pl.read_parquet(path) for path in recovered_files], how="diagonal_relaxed"
    )
    if reference is None:
        recovered = recovered.with_columns(
            pl.lit(None, dtype=pl.Boolean).alias("has_external_ms2_any_ion")
        )
    else:
        keys = []
        for group in (
            recovered.select("input_file", "source_family").unique().to_dicts()
        ):
            input_file = group["input_file"]
            allowed = exclusions + ([Path(input_file).name] if input_file else [])
            reference_scan = pl.scan_parquet(reference)
            has_spectype = "spectype" in reference_scan.collect_schema().names()
            matches = (
                reference_scan.filter(
                    (pl.col("mslevel") == 2)
                    & reference_source_allowed(
                        allowed, group["source_family"], has_spectype
                    )
                )
                .select(pl.col("base_inchikey").drop_nulls().unique())
                .collect()
                .with_columns(
                    pl.lit(input_file, dtype=pl.String).alias("input_file"),
                    pl.lit(group["source_family"]).alias("source_family"),
                    pl.lit(True).alias("has_external_ms2_any_ion"),
                )
            )
            keys.append(matches)
        if not keys:
            keys.append(
                pl.DataFrame(
                    schema={
                        "base_inchikey": pl.String,
                        "input_file": pl.String,
                        "source_family": pl.String,
                        "has_external_ms2_any_ion": pl.Boolean,
                    }
                )
            )
        recovered = recovered.join(
            pl.concat(keys),
            on=["base_inchikey", "input_file", "source_family"],
            how="left",
            nulls_equal=True,
        ).with_columns(
            pl.when(pl.col("source_family") == "unknown")
            .then(pl.lit(None, dtype=pl.Boolean))
            .otherwise(pl.col("has_external_ms2_any_ion").fill_null(False))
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
    structures = aggregate_structures(population, reference is None)
    acquisition_counts: dict[str, dict[str, object]] = {}
    for label, condition in (
        ("in_source_ms2", pl.col("original_mslevel") == 2),
        ("msn_ms3_plus", pl.col("original_mslevel") >= 3),
    ):
        acquisition_population = population.filter(condition)
        acquisition_structures = aggregate_structures(
            acquisition_population, reference is None
        )
        acquisition_counts[label] = {
            "spectra_with_fragment_peaks": len(acquisition_population),
            "usable_unflagged_spectra": len(
                acquisition_population.filter(~pl.col("spectrum_mismatch"))
            ),
            "distinct_structures": len(acquisition_structures),
            "structure_status": acquisition_structures.group_by("status")
            .agg(
                pl.len().alias("structures"),
                pl.col("spectrum_count").sum().alias("spectra"),
            )
            .sort("status")
            .to_dicts(),
            "spectrum_status": acquisition_population.group_by("comparison_status")
            .len()
            .sort("comparison_status")
            .to_dicts(),
        }
    structures.write_parquet(output / "structures.parquet")
    counts = {
        "by_acquisition": acquisition_counts,
        "acquisition_levels": recovered.group_by(
            "original_mslevel", "comparison_status"
        )
        .len()
        .to_dicts(),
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
        "any_ion_absent_structures": None
        if reference is None
        or structures.get_column("has_external_ms2_any_ion").null_count()
        else len(structures.filter(~pl.col("has_external_ms2_any_ion"))),
    }
    (output / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
