"""Spectral comparison against authentic MS2 at connectivity level."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl
import hrms_utils.hrms_core  # noqa: F401 - registers expression namespace


def plan_exact_pair_chunks(
    group_counts: pl.DataFrame, maximum_pairs: int
) -> pl.DataFrame:
    records: list[dict[str, object]] = []
    for group in group_counts.to_dicts():
        query_count = group["query_count"]
        reference_count = group["reference_count"]
        reference_block = min(reference_count, maximum_pairs)
        query_block = max(1, maximum_pairs // reference_block)
        for query_offset in range(0, query_count, query_block):
            for reference_offset in range(0, reference_count, reference_block):
                records.append(
                    {
                        "structure_base_inchikey": group["structure_base_inchikey"],
                        "mode": group["mode"],
                        "query_offset": query_offset,
                        "query_length": min(query_block, query_count - query_offset),
                        "reference_offset": reference_offset,
                        "reference_length": min(
                            reference_block, reference_count - reference_offset
                        ),
                    }
                )
    return pl.DataFrame(records)


@dataclass(frozen=True)
class ComparisonConfiguration:
    mass_tolerance_ppm: float = 5.0
    similarity_threshold: float = 0.8
    energy_tolerance_nce: float = 5.0
    maximum_pairs_per_chunk: int = 100_000


def clean_peaks(frame: pl.DataFrame, identifier: str) -> pl.DataFrame:
    """Sort paired valid peaks together; discard malformed entire spectra."""
    valid = frame.filter(
        pl.col("raw_spectrum_mz").is_not_null()
        & pl.col("raw_spectrum_intensity").is_not_null()
        & (
            pl.col("raw_spectrum_mz").list.len()
            == pl.col("raw_spectrum_intensity").list.len()
        )
        & (pl.col("raw_spectrum_mz").list.len() > 0)
        & ~pl.col("raw_spectrum_mz")
        .list.eval(pl.element().is_null())
        .list.any()
        .fill_null(True)
        & ~pl.col("raw_spectrum_intensity")
        .list.eval(pl.element().is_null())
        .list.any()
        .fill_null(True)
        & pl.col("raw_spectrum_mz")
        .list.eval(pl.element().is_finite() & (pl.element() > 0))
        .list.all()
        .fill_null(False)
        & pl.col("raw_spectrum_intensity")
        .list.eval(pl.element().is_finite() & (pl.element() >= 0))
        .list.all()
        .fill_null(False)
        & (pl.col("raw_spectrum_intensity").list.sum() > 0)
        & pl.col("precursor_mz").is_finite()
        & (pl.col("precursor_mz") > 0)
    )
    peaks = (
        valid.select(
            identifier, "precursor_mz", "raw_spectrum_mz", "raw_spectrum_intensity"
        )
        .explode("raw_spectrum_mz", "raw_spectrum_intensity")
        .filter(
            (pl.col("raw_spectrum_mz") < pl.col("precursor_mz") - 1.0)
            & (pl.col("raw_spectrum_intensity") > 0)
        )
        .sort(identifier, "raw_spectrum_mz")
        .group_by(identifier, maintain_order=True)
        .agg(
            pl.col("raw_spectrum_mz").alias("mz"),
            pl.col("raw_spectrum_intensity").alias("intensity"),
        )
    )
    return valid.drop("raw_spectrum_mz", "raw_spectrum_intensity").join(
        peaks, on=identifier, how="inner"
    )


def reference_source_allowed(
    excluded_basenames: list[str], source: str, has_spectype: bool = False
) -> pl.Expr:
    basename = (
        pl.col("source_file")
        .str.replace_all(r"\\", "/")
        .str.split("/")
        .list.last()
        .str.to_lowercase()
    )
    allowed = (
        pl.col("source_file").is_not_null()
        & (basename.str.strip_chars().str.len_chars() > 0)
        & ~basename.is_in([item.lower() for item in excluded_basenames])
        & ~basename.str.contains("pseudo")
    )
    spectrum_type = (
        pl.col("spectype").fill_null("").str.strip_chars().str.to_uppercase()
        if has_spectype
        else pl.lit("")
    )
    genuine = spectrum_type.is_in(
        ["SINGLE_SCAN", "SINGLE_BEST_SCAN", "SAME_ENERGY", "ALL_ENERGIES"]
    )
    return (
        allowed
        & ~spectrum_type.str.contains("PSEUDO|UNKNOWN_MSN_EXPORT")
        & (~basename.str.contains(r"_(?:pos|neg)_(?:msn|ms2)[.]mgf$") | genuine)
    )


def reference_quality(schema: pl.Schema, exclusions: list[str], source: str) -> pl.Expr:
    names = schema.names()
    allowed = (pl.col("mslevel") == 2) & reference_source_allowed(
        exclusions, source, "spectype" in names
    )
    if "is_recovered_ms2" in names:
        allowed &= pl.col("is_recovered_ms2") == False  # noqa: E712
    if "original_mslevel" in names:
        allowed &= pl.col("original_mslevel").is_null()
    if "explained_intensity" in names:
        allowed &= pl.col("explained_intensity").is_finite() & (
            pl.col("explained_intensity") >= 0.8
        )
    return allowed


def explicit_nce(column: str) -> pl.Expr:
    raw = pl.col(column).fill_null("").str.to_uppercase()
    pattern = r"^\s*NCE\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)\s*%?\s*(?:[0-9]+(?:\.[0-9]+)?\s*EV)?\s*$"
    return raw.str.extract(pattern, 1).cast(pl.Float64, strict=False)


def msnlib_single_nce(source_column: str, orbitrap: pl.Expr) -> pl.Expr:
    return (
        pl.when(
            pl.col(source_column)
            .fill_null("")
            .str.to_lowercase()
            .str.contains(r"_(?:pos|neg)_(?:msn|ms2)[.]mgf$")
            & pl.col("spectype")
            .fill_null("")
            .str.to_uppercase()
            .is_in(["SINGLE_SCAN", "SINGLE_BEST_SCAN", "SAME_ENERGY"])
            & orbitrap
        )
        .then(
            pl.col("collision_energy_raw")
            .str.strip_chars()
            .str.extract(r"^\[?\s*([0-9]+(?:\.[0-9]+)?)\s*\]?$", 1)
            .cast(pl.Float64, strict=False)
        )
        .otherwise(None)
    )


def reference_eligibility() -> pl.Expr:
    nce = pl.col("collision_energy_NCE")
    ev = pl.col("collision_energy_ev")
    mz = pl.col("precursor_mz_right")
    explicit = explicit_nce("collision_energy_raw_right")
    reliable = (
        explicit.is_not_null()
        | pl.col("msnlib_reference_nce").is_not_null()
        | (
            nce.is_finite()
            & (nce > 0)
            & ev.is_finite()
            & (ev > 0)
            & mz.is_finite()
            & (mz > 0)
            & (
                (nce - (ev * 500 / mz).abs()).abs()
                > 1e-8 * pl.max_horizontal(pl.lit(1.0), nce)
            )
        )
    )
    return (
        (
            pl.col("collision_energy_list").is_null()
            | (pl.col("collision_energy_list").list.len() <= 1)
        )
        & ~pl.col("multiple_collision_energies").fill_null(False)
        & reliable
        & (
            ~pl.col("collision_energy_raw_right")
            .fill_null("")
            .str.to_uppercase()
            .str.contains("NCE")
            | explicit.is_not_null()
        )
        & (pl.col("reference_nce") > 0)
        & (pl.col("query_method") == pl.col("reference_method"))
    ).fill_null(False)


def comparison_status(
    frame: pl.DataFrame, configuration: ComparisonConfiguration
) -> pl.DataFrame:
    return frame.with_columns(
        pl.when(pl.col("structure_base_inchikey").is_null())
        .then(pl.lit("identity_unavailable"))
        .when(pl.col("reference_count") == 0)
        .then(pl.lit("no_reference"))
        .when(pl.col("best_score") >= configuration.similarity_threshold)
        .then(pl.lit("good_match"))
        .when(pl.col("scored_count") == 0)
        .then(pl.lit("unscorable"))
        .when(pl.col("comparable_count") == 0)
        .then(pl.lit("no_comparable_energy"))
        .otherwise(pl.lit("comparable_poor_match"))
        .alias("comparison_status")
    ).with_columns(
        (pl.col("comparison_status") == "comparable_poor_match").alias(
            "candidate_mismatch"
        )
    )


def compare(
    spectra: pl.DataFrame,
    candidates: pl.DataFrame,
    reference_path: Path,
    excluded_basenames: list[str],
    configuration: ComparisonConfiguration,
    source: str,
) -> pl.DataFrame:
    query_optional = [
        column
        for column in [
            "original_mslevel",
            "mslevel",
            "collision_energy_raw",
            "spectype",
            "input_file",
            "fragmentation_method",
        ]
        if column in spectra.columns
    ]
    queries = candidates.join(
        spectra.select(
            "row_id",
            "mode",
            "isolated_mz",
            "raw_spectrum_mz",
            "raw_spectrum_intensity",
            "final_energies",
            "instrument_type",
            "msn_fragmentation_methods",
            "msn_collision_energies",
            "msn_precursor_mzs",
            *query_optional,
        ),
        on="row_id",
    ).rename(
        {"isolated_mz": "precursor_mz", "instrument_type": "query_instrument_type"}
    )
    for column in [
        "collision_energy_raw",
        "spectype",
        "input_file",
        "fragmentation_method",
    ]:
        if column not in queries.columns:
            queries = queries.with_columns(pl.lit(None, dtype=pl.String).alias(column))
    level = (
        pl.coalesce("original_mslevel", "mslevel")
        if "original_mslevel" in queries.columns and "mslevel" in queries.columns
        else pl.col(
            "original_mslevel" if "original_mslevel" in queries.columns else "mslevel"
        )
    )
    query_type = pl.col("query_instrument_type").fill_null("").str.to_uppercase()
    query_method = (
        pl.when(query_type.str.contains("IT-FT|ION TRAP"))
        .then(pl.lit("IT-FT"))
        .when(
            (
                query_type.str.contains("HCD")
                | (
                    (
                        pl.col("fragmentation_method").fill_null("").str.to_uppercase()
                        == "HCD"
                    )
                    & query_type.str.contains("ORBITRAP")
                )
                | (
                    (
                        (level >= 3)
                        | pl.col("input_file")
                        .fill_null("")
                        .str.to_lowercase()
                        .str.contains(r"_(?:pos|neg)_(?:msn|ms2)[.]mgf$")
                    )
                    & query_type.str.contains("ORBITRAP")
                    & (
                        pl.col("msn_fragmentation_methods")
                        .list.last()
                        .str.to_uppercase()
                        == "HCD"
                    )
                )
            )
        )
        .then(pl.lit("HCD"))
        .otherwise(None)
    )
    queries = queries.with_columns(
        query_method.alias("query_method"),
        pl.coalesce(
            explicit_nce("collision_energy_raw"),
            msnlib_single_nce(
                "input_file",
                query_type.str.contains("ORBITRAP")
                & (
                    (
                        pl.col("fragmentation_method").fill_null("").str.to_uppercase()
                        == "HCD"
                    )
                    | (
                        pl.col("msn_fragmentation_methods")
                        .list.last()
                        .str.to_uppercase()
                        == "HCD"
                    )
                ),
            ),
        ).alias("explicit_query_nce"),
    )
    queries = queries.with_columns(
        (
            (
                (level >= 3)
                & (
                    (pl.col("final_energies").list.len() == 1)
                    & (pl.col("msn_collision_energies").list.len() > 0)
                    & pl.col("msn_collision_energies")
                    .list.eval(pl.element().list.len().is_not_null())
                    .list.all()
                    .fill_null(False)
                    & pl.col("msn_collision_energies")
                    .list.eval(pl.element().list.len())
                    .list.min()
                    .eq(pl.col("msn_precursor_mzs").list.len())
                    & pl.col("msn_collision_energies")
                    .list.eval(pl.element().list.len())
                    .list.max()
                    .eq(pl.col("msn_precursor_mzs").list.len())
                    & pl.col("msn_collision_energies")
                    .list.eval(pl.element().list.last().is_not_null())
                    .list.all()
                    .fill_null(False)
                    & pl.col("final_energies").list.first().is_finite()
                    & (pl.col("final_energies").list.first() > 0)
                    & pl.col("query_instrument_type")
                    .str.to_uppercase()
                    .str.contains("ORBITRAP")
                    & (
                        pl.col("msn_fragmentation_methods").list.len()
                        == pl.col("msn_precursor_mzs").list.len()
                    )
                    & (
                        pl.col("msn_fragmentation_methods")
                        .list.last()
                        .str.to_uppercase()
                        == "HCD"
                    )
                ).fill_null(False)
            )
            | (
                (level == 2)
                & pl.col("query_method").is_not_null()
                & pl.col("explicit_query_nce").is_finite()
                & (pl.col("explicit_query_nce") > 0)
            )
        ).alias("query_energy_eligible"),
        pl.when(level == 2)
        .then(pl.col("explicit_query_nce"))
        .otherwise(pl.col("final_energies").list.first())
        .alias("query_nce"),
    )
    keys = queries.get_column("structure_base_inchikey").drop_nulls().unique().to_list()
    reference_schema = pl.scan_parquet(reference_path).collect_schema()
    needed = [
        "base_inchikey",
        "ion_mode",
        "mslevel",
        "source_file",
        "precursor_type",
        "charge",
        "precursor_mz",
        "raw_spectrum_mz",
        "raw_spectrum_intensity",
        "instrument_type",
        "is_orbitrap",
        "collision_energy_NCE",
        "collision_energy_ev",
        "collision_energy_list",
        "multiple_collision_energies",
    ]
    missing = sorted(set(needed) - set(reference_schema.names()))
    if missing:
        raise ValueError(f"Reference is missing required columns: {missing}")
    reference_scan = pl.scan_parquet(reference_path).with_row_index("reference_id")
    references = (
        reference_scan.filter(
            reference_quality(reference_schema, excluded_basenames, source)
            & pl.col("base_inchikey").is_in(keys)
        )
        .select(
            needed
            + ["reference_id"]
            + [
                column
                for column in [
                    "collision_energy_raw",
                    "fragmentation_method",
                    "spectype",
                ]
                if column in reference_schema.names()
            ]
        )
        .collect()
    )
    for column in ["collision_energy_raw", "fragmentation_method", "spectype"]:
        if column not in references.columns:
            references = references.with_columns(
                pl.lit(None, dtype=pl.String).alias(column)
            )
    reference_type = pl.col("instrument_type").fill_null("").str.to_uppercase()
    method = (
        pl.col("fragmentation_method")
        .fill_null("")
        .str.strip_chars()
        .str.to_uppercase()
    )
    msnlib_nce = msnlib_single_nce(
        "source_file", pl.col("is_orbitrap").fill_null(False)
    )
    references = references.with_columns(msnlib_nce.alias("msnlib_reference_nce"))
    references = (
        references.with_columns(
            pl.coalesce(
                explicit_nce("collision_energy_raw"),
                pl.col("msnlib_reference_nce"),
                pl.col("collision_energy_NCE"),
            ).alias("reference_nce"),
            pl.when(method.is_in(["IT-FT", "ION TRAP"]))
            .then(pl.lit("IT-FT"))
            .when((method == "HCD") & pl.col("is_orbitrap").fill_null(False))
            .then(pl.lit("HCD"))
            .when(method == "")
            .then(
                pl.when(reference_type.str.contains("IT-FT|ION TRAP"))
                .then(pl.lit("IT-FT"))
                .when(
                    (reference_type == "HCD") & pl.col("is_orbitrap").fill_null(False)
                )
                .then(pl.lit("HCD"))
                .otherwise(None)
            )
            .otherwise(None)
            .alias("reference_method"),
            pl.col("source_file")
            .str.replace_all(r"\\", "/")
            .str.split("/")
            .list.last()
            .alias("source_basename"),
            pl.when(pl.col("ion_mode").str.to_uppercase().is_in(["P", "POSITIVE"]))
            .then(pl.lit("P"))
            .when(pl.col("ion_mode").str.to_uppercase().is_in(["N", "NEGATIVE"]))
            .then(pl.lit("N"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("mode"),
        )
        .filter(
            (
                ((pl.col("mode") == "P") & (pl.col("precursor_type") == "[M+H]+"))
                | ((pl.col("mode") == "N") & (pl.col("precursor_type") == "[M-H]-"))
            )
            & (
                pl.col("charge").is_null()
                | (pl.col("charge").cast(pl.String).str.strip_chars() == "1")
                | (
                    (pl.col("mode") == "P")
                    & pl.col("charge")
                    .cast(pl.String)
                    .str.strip_chars()
                    .is_in(["1+", "+1"])
                )
                | (
                    (pl.col("mode") == "N")
                    & pl.col("charge")
                    .cast(pl.String)
                    .str.strip_chars()
                    .is_in(["1-", "-1"])
                )
            )
        )
        .rename({"base_inchikey": "structure_base_inchikey"})
    )
    references = clean_peaks(references, "reference_id")
    group_keys = ["structure_base_inchikey", "mode"]
    counts = references.group_by(group_keys).agg(
        pl.len().alias("reference_count"),
        pl.col("source_basename")
        .str.to_lowercase()
        .str.ends_with(".mgf")
        .sum()
        .alias("mgf_reference_count"),
    )
    base = (
        queries.select("candidate_id", *group_keys)
        .join(counts, on=group_keys, how="left")
        .with_columns(pl.col("reference_count", "mgf_reference_count").fill_null(0))
    )
    clean_queries = clean_peaks(queries, "candidate_id")
    clean_references = references
    plans = plan_exact_pair_chunks(
        clean_queries.group_by(group_keys)
        .agg(pl.len().alias("query_count"))
        .join(
            clean_references.group_by(group_keys).agg(
                pl.len().alias("reference_count")
            ),
            on=group_keys,
            how="inner",
        ),
        configuration.maximum_pairs_per_chunk,
    )
    summaries: list[pl.DataFrame] = []
    for plan in plans.to_dicts():
        conditions = [pl.col(key) == plan[key] for key in group_keys]
        query_block = (
            clean_queries.filter(pl.all_horizontal(conditions))
            .sort("candidate_id")
            .slice(plan["query_offset"], plan["query_length"])
        )
        reference_block = (
            clean_references.filter(pl.all_horizontal(conditions))
            .sort("reference_id")
            .slice(plan["reference_offset"], plan["reference_length"])
        )
        pairs = (
            query_block.join(reference_block, how="cross", suffix="_right")
            .with_columns(
                pl.struct(
                    mz1=pl.col("mz"),
                    intensities1=pl.col("intensity"),
                    mz2=pl.col("mz_right"),
                    intensities2=pl.col("intensity_right"),
                    precursor_mz1=pl.col("precursor_mz"),
                    precursor_mz2=pl.col("precursor_mz_right"),
                )
                .spectral_similarity.dotprod_similarity(
                    ms2_tolerance_in_ppm=configuration.mass_tolerance_ppm,
                    clean_spectra_first=True,
                    ignore_precursor=True,
                    noise_threshold=0.001,
                )
                .alias("score"),
                (
                    pl.col("query_energy_eligible")
                    & reference_eligibility()
                    & (
                        (pl.col("query_nce") - pl.col("reference_nce")).abs()
                        <= configuration.energy_tolerance_nce
                    )
                )
                .fill_null(False)
                .alias("comparable"),
            )
            .filter(pl.col("score").is_finite())
        )
        if not pairs.is_empty():
            summaries.append(
                pairs.group_by("candidate_id").agg(
                    pl.len().alias("scored_count"),
                    pl.col("comparable").sum().alias("comparable_count"),
                    pl.col("score").max().alias("best_score"),
                    pl.col("reference_id")
                    .sort_by("score", descending=True)
                    .first()
                    .alias("best_reference_id"),
                    pl.col("source_file")
                    .sort_by("score", descending=True)
                    .first()
                    .alias("best_reference_source"),
                    pl.col("score")
                    .filter(pl.col("comparable"))
                    .max()
                    .alias("best_comparable_score"),
                    pl.col("reference_id")
                    .filter(pl.col("comparable"))
                    .sort_by(
                        pl.col("score").filter(pl.col("comparable")), descending=True
                    )
                    .first()
                    .alias("best_comparable_reference_id"),
                    pl.col("source_file")
                    .filter(pl.col("comparable"))
                    .sort_by(
                        pl.col("score").filter(pl.col("comparable")), descending=True
                    )
                    .first()
                    .alias("best_comparable_reference_source"),
                    pl.col("reference_nce")
                    .filter(pl.col("comparable"))
                    .sort_by(
                        pl.col("score").filter(pl.col("comparable")), descending=True
                    )
                    .first()
                    .alias("best_comparable_reference_nce"),
                )
            )
    if summaries:
        summary = (
            pl.concat(summaries)
            .group_by("candidate_id")
            .agg(
                pl.col("scored_count", "comparable_count").sum(),
                pl.col("best_score").max(),
                pl.col("best_reference_id", "best_reference_source")
                .sort_by("best_score", descending=True)
                .first(),
                pl.col("best_comparable_score").max(),
                pl.col(
                    "best_comparable_reference_id",
                    "best_comparable_reference_source",
                    "best_comparable_reference_nce",
                )
                .sort_by("best_comparable_score", descending=True, nulls_last=True)
                .first(),
            )
        )
    else:
        summary = pl.DataFrame(
            schema={
                "candidate_id": pl.UInt32,
                "scored_count": pl.UInt32,
                "comparable_count": pl.UInt32,
                "best_score": pl.Float64,
                "best_reference_id": pl.UInt32,
                "best_reference_source": pl.String,
                "best_comparable_score": pl.Float64,
                "best_comparable_reference_id": pl.UInt32,
                "best_comparable_reference_source": pl.String,
                "best_comparable_reference_nce": pl.Float64,
            }
        )
    result = comparison_status(
        base.join(summary, on="candidate_id", how="left").with_columns(
            pl.col("scored_count", "comparable_count").fill_null(0)
        ),
        configuration,
    )
    return result
