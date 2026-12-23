"""Read source spectra and resolve exact parent structures."""

from __future__ import annotations

from pathlib import Path
import polars as pl
from hrms_utils._internal import native_smiles_to_properties
from hrms_utils.formats.mgf import parse_mgf
from hrms_utils.formats.nist_mspec import parse_mspec


def read_input(path: Path, source: str) -> pl.DataFrame:
    frame = (
        parse_mgf(path, includes_MSn=True) if source == "msnlib" else parse_mspec(path)
    ).with_row_index("row_id")
    required = {
        "mslevel",
        "raw_spectrum_mz",
        "raw_spectrum_intensity",
        "msn_precursor_mzs",
    }
    if source == "nist":
        required.add("msn_pathway")
    missing = required - set(frame.collect_schema().names())
    if missing:
        raise RuntimeError(
            f"Installed hrms_utils reader lacks {sorted(missing)}; install a build with ordered MSn paths and corrected MGF peak parsing"
        )
    frame = frame.filter(pl.col("mslevel") >= 3)
    if source == "msnlib":
        frame = frame.filter(
            ~pl.col("spectype")
            .fill_null("")
            .str.to_uppercase()
            .str.contains("PSEUDO_MS2")
        )
    data = frame.collect().with_columns(pl.lit(path.name).alias("input_file"))
    invalid_peaks = (
        pl.col("raw_spectrum_mz").is_null()
        | pl.col("raw_spectrum_intensity").is_null()
        | (
            pl.col("raw_spectrum_mz").list.len()
            != pl.col("raw_spectrum_intensity").list.len()
        )
    )
    if source == "nist":
        invalid_peaks = (
            invalid_peaks
            | pl.col("num_peaks").is_null()
            | (pl.col("num_peaks") != pl.col("raw_spectrum_mz").list.len())
            | (pl.col("num_peaks") != pl.col("raw_spectrum_intensity").list.len())
        )
    elif "num_peaks" in data.columns:
        invalid_peaks = invalid_peaks | (
            pl.col("num_peaks").is_not_null()
            & (pl.col("num_peaks") != pl.col("raw_spectrum_mz").list.len())
        )
    invalid_count = len(data.filter(invalid_peaks.fill_null(True)))
    if invalid_count:
        raise ValueError(
            f"{path}: {invalid_count} records have inconsistent peak counts"
        )
    if source == "msnlib":
        return data
    # Only an initial protonated/deprotonated molecule, followed by neutral losses,
    # establishes the fragment ion hypothesis. Numeric labels can mark later stages.
    positive = r"^\[M\+H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]\+$"
    negative = r"^\[M-H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]-$"
    later_positive = (
        r"^(?:\[M\+H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]\+|[0-9]+(?:[.][0-9]+)?)$"
    )
    later_negative = r"^(?:\[M-H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]-|[0-9]+(?:[.][0-9]+)?)$"
    path_parts = pl.col("msn_pathway").str.replace_all(r"\s+", "").str.split("=>")
    terminal_path = (
        path_parts.list.last().str.replace(r"^\[", "").str.replace(r"\][+-]$", "")
    )
    terminal_precursor = (
        pl.col("raw_precursor_type")
        .str.replace_all(r"\s+", "")
        .str.replace(r"^\[", "")
        .str.replace(r"\][+-]$", "")
    )
    numeric_terminal = terminal_path.str.contains(
        r"^[0-9]+(?:[.][0-9]+)?$"
    ) & terminal_precursor.str.contains(r"^[0-9]+(?:[.][0-9]+)?$")
    path_decimals = (
        terminal_path.str.extract(r"[.]([0-9]+)$", 1).str.len_chars().fill_null(0)
    )
    precursor_decimals = (
        terminal_precursor.str.extract(r"[.]([0-9]+)$", 1).str.len_chars().fill_null(0)
    )
    rounding_tolerance = 0.5 * (
        pl.lit(10.0).pow(-path_decimals.cast(pl.Int32))
        + pl.lit(10.0).pow(-precursor_decimals.cast(pl.Int32))
    )
    terminal_agrees = (terminal_path == terminal_precursor) | (
        numeric_terminal
        & (
            (
                terminal_path.cast(pl.Float64, strict=False)
                - terminal_precursor.cast(pl.Float64, strict=False)
            ).abs()
            <= rounding_tolerance
        )
    )
    raw_charge = pl.col("raw_charge").str.strip_chars()
    positive_path = (
        terminal_agrees
        & (raw_charge.is_null() | raw_charge.is_in(["1", "1+", "+1", "+"]))
        & (pl.col("ion_mode").str.to_uppercase() == "P")
        & (path_parts.list.len() == pl.col("mslevel") - 1)
        & path_parts.list.first().str.contains(positive)
        & path_parts.list.eval(pl.element().str.contains(later_positive)).list.all()
        & pl.col("raw_precursor_type")
        .str.replace_all(r"\s+", "")
        .str.contains(
            r"^(?:\[M\+H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]|\[[0-9]+(?:[.][0-9]+)?\])\+$"
        )
    )
    negative_path = (
        terminal_agrees
        & (raw_charge.is_null() | raw_charge.is_in(["1", "-1", "1-", "-"]))
        & (pl.col("ion_mode").str.to_uppercase() == "N")
        & (path_parts.list.len() == pl.col("mslevel") - 1)
        & path_parts.list.first().str.contains(negative)
        & path_parts.list.eval(pl.element().str.contains(later_negative)).list.all()
        & pl.col("raw_precursor_type")
        .str.replace_all(r"\s+", "")
        .str.contains(
            r"^(?:\[M-H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]|\[[0-9]+(?:[.][0-9]+)?\])-$"
        )
    )
    return data.rename(
        {
            "precursor_type": "raw_precursor_type",
            "smiles": "raw_smiles",
            "inchikey": "parent_inchikey",
            "charge": "raw_charge",
        }
    ).with_columns(
        pl.when(positive_path)
        .then(pl.lit("[M+H]+"))
        .when(negative_path)
        .then(pl.lit("[M-H]-"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("precursor_type"),
        pl.when(positive_path)
        .then(pl.lit(1))
        .when(negative_path)
        .then(pl.lit(-1))
        .otherwise(pl.lit(None, dtype=pl.Int64))
        .alias("charge"),
        pl.lit(None, dtype=pl.String).alias("smiles"),
        pl.lit(None, dtype=pl.String).alias("usi"),
        pl.lit(None, dtype=pl.String).alias("spectype"),
        pl.concat_list(
            pl.col("collision_energy_raw")
            .str.extract(r"(?i)NCE\s*=\s*([0-9.]+)\s*%", 1)
            .cast(pl.Float64, strict=False)
        )
        .list.eval(pl.concat_list(pl.element()))
        .alias("msn_collision_energies"),
        pl.lit(None, dtype=pl.List(pl.String)).alias("msn_fragmentation_methods"),
    )


def resolve_parents(keys: pl.Series, paths: list[Path]) -> pl.DataFrame:
    keys = keys.drop_nulls().unique()
    frames: list[pl.DataFrame] = []
    for path in paths:
        scan = pl.scan_parquet(path)
        names = scan.collect_schema().names()
        key = next((name for name in ("InChIKey", "inchikey") if name in names), None)
        smiles = next(
            (name for name in ("SMILES", "smiles", "CanonicalSMILES") if name in names),
            None,
        )
        if key is None or smiles is None:
            raise ValueError(f"{path}: expected InChIKey and SMILES columns")
        matches = (
            scan.filter(pl.col(key).is_in(keys.implode()))
            .select(
                pl.col(key).alias("parent_inchikey"),
                pl.col(smiles).alias("candidate_smiles"),
            )
            .unique()
            .collect()
            .with_columns(pl.lit(str(path)).alias("structure_source"))
        )
        frames.append(matches)
    schema = {
        "parent_inchikey": pl.String,
        "smiles": pl.String,
        "parent_resolution": pl.String,
        "structure_sources": pl.List(pl.String),
        "parent_candidates": pl.List(pl.String),
    }
    if not frames:
        return pl.DataFrame({"parent_inchikey": keys}).with_columns(
            pl.lit(None, dtype=pl.String).alias("smiles"),
            pl.lit("missing").alias("parent_resolution"),
            pl.lit(None, dtype=pl.List(pl.String)).alias("structure_sources"),
            pl.lit(None, dtype=pl.List(pl.String)).alias("parent_candidates"),
        )
    matches = (
        pl.concat(frames).filter(pl.col("candidate_smiles").is_not_null()).unique()
    )
    smiles_values = matches.get_column("candidate_smiles").unique().to_list()
    outcomes = []
    for offset in range(0, len(smiles_values), 5000):
        outcomes.extend(
            native_smiles_to_properties(smiles_values[offset : offset + 5000])
        )
    identities = pl.DataFrame(
        {
            "candidate_smiles": smiles_values,
            "canonical": [x[1][0] if x[1] else None for x in outcomes],
            "computed_key": [x[1][2] if x[1] else None for x in outcomes],
            "chemistry_status": [x[0] for x in outcomes],
        },
        schema={
            "candidate_smiles": pl.String,
            "canonical": pl.String,
            "computed_key": pl.String,
            "chemistry_status": pl.String,
        },
    )
    grouped = (
        matches.join(identities, on="candidate_smiles")
        .group_by("parent_inchikey")
        .agg(
            pl.col("canonical")
            .filter(
                (pl.col("computed_key") == pl.col("parent_inchikey"))
                & (pl.col("chemistry_status") == "success")
            )
            .drop_nulls()
            .unique()
            .alias("valid_canonical"),
            pl.col("structure_source").unique().sort().alias("structure_sources"),
            pl.col("candidate_smiles").unique().sort().alias("parent_candidates"),
        )
    )
    return (
        pl.DataFrame({"parent_inchikey": keys})
        .join(grouped, on="parent_inchikey", how="left")
        .with_columns(
            pl.when(pl.col("valid_canonical").list.len() == 1)
            .then(pl.col("valid_canonical").list.first())
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("smiles"),
            pl.when(pl.col("parent_candidates").is_null())
            .then(pl.lit("missing"))
            .when(pl.col("valid_canonical").list.len() == 0)
            .then(pl.lit("invalid_or_key_mismatch"))
            .when(pl.col("valid_canonical").list.len() > 1)
            .then(pl.lit("ambiguous"))
            .otherwise(pl.lit("exact"))
            .alias("parent_resolution"),
        )
        .drop("valid_canonical")
        .select(list(schema))
    )
