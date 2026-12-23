"""Normalize raw and prepared spectra for reusable recovery."""

from __future__ import annotations

from pathlib import Path
import polars as pl
from hrms_utils._internal import native_smiles_to_properties
from hrms_utils.formats.mgf import parse_mgf
from hrms_utils.formats.nist_mspec import parse_mspec

SUPPORTED_SUFFIXES = {".msp", ".mspec", ".mgf", ".parquet"}


def source_family(column: str) -> pl.Expr:
    basename = (
        pl.col(column)
        .str.replace_all(r"\\", "/")
        .str.split("/")
        .list.last()
        .str.to_lowercase()
    )
    return (
        pl.when(
            basename.str.contains(
                r"^(?:nist_hr_msms2_[0-9]+|hr_msms_[0-9]+)[.](?:mspec|msp)$"
            )
        )
        .then(pl.lit("nist"))
        .when(basename.str.contains(r"_(?:pos|neg)_ms[2n][.]mgf$"))
        .then(pl.lit("msnlib"))
        .otherwise(pl.lit("unknown"))
    )


def prepare_spectra(spectra: pl.LazyFrame) -> pl.LazyFrame:
    """Normalize measured spectra without inventing missing MSn isolation paths."""
    schema = spectra.collect_schema()
    names = schema.names()
    if (
        "raw_precursor_type" in names
        and "parent_inchikey" in names
        and "source_family" in names
    ):
        return (
            spectra
            if "is_recovered_ms2" in names
            else spectra.with_columns(
                pl.lit(None, dtype=pl.Boolean).alias("is_recovered_ms2")
            )
        )
    missing = {"mslevel", "raw_spectrum_mz", "raw_spectrum_intensity"} - set(names)
    if missing:
        raise ValueError(f"Spectra missing required columns: {sorted(missing)}")
    optional = {
        "is_recovered_ms2": pl.Boolean,
        "input_file": pl.String,
        "source_file": pl.String,
        "msn_pathway": pl.String,
        "precursor_type": pl.String,
        "smiles": pl.String,
        "inchikey": pl.String,
        "msn_parent_inchikey": pl.String,
        "charge": pl.String,
        "msn_raw_charge": pl.String,
        "ion_mode": pl.String,
        "precursor_mz": pl.Float64,
        "msn_precursor_mzs": pl.List(pl.Float64),
        "msn_collision_energies": pl.List(pl.List(pl.Float64)),
        "msn_fragmentation_methods": pl.List(pl.String),
        "collision_energy_raw": pl.String,
        "molecular_formula": pl.String,
        "instrument": pl.String,
        "instrument_type": pl.String,
        "fragmentation_method": pl.String,
        "usi": pl.List(pl.String),
        "spectype": pl.String,
        "name": pl.String,
        "source_row_id": pl.UInt32,
    }
    spectra = spectra.with_columns(
        [
            pl.lit(None, dtype=dtype).alias(name)
            for name, dtype in optional.items()
            if name not in names
        ]
    )
    if "row_id" not in names:
        spectra = spectra.with_row_index("row_id")
    spectra = spectra.with_columns(
        pl.coalesce(pl.col("source_file"), pl.col("input_file"))
        .cast(pl.String)
        .alias("input_file"),
        pl.col("precursor_type").cast(pl.String).alias("raw_precursor_type"),
        pl.col("smiles").cast(pl.String).alias("raw_smiles"),
        pl.coalesce("msn_parent_inchikey", "inchikey")
        .cast(pl.String)
        .alias("parent_inchikey"),
        pl.coalesce("msn_raw_charge", "charge").cast(pl.String).alias("raw_charge"),
        pl.col("mslevel").cast(pl.Int64, strict=False),
        pl.col("raw_spectrum_mz").cast(pl.List(pl.Float64)),
        pl.col("raw_spectrum_intensity").cast(pl.List(pl.Float64)),
        pl.when(pl.col("ion_mode").str.to_uppercase().is_in(["P", "POSITIVE"]))
        .then(pl.lit("P"))
        .when(pl.col("ion_mode").str.to_uppercase().is_in(["N", "NEGATIVE"]))
        .then(pl.lit("N"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("ion_mode"),
    )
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
    return spectra.with_columns(
        source_family("input_file").alias("source_family"),
        pl.col("source_row_id").cast(pl.UInt32),
        pl.when(pl.col("mslevel") == 2)
        .then(
            pl.coalesce(
                pl.col("msn_precursor_mzs"), pl.concat_list(pl.col("precursor_mz"))
            )
        )
        .otherwise(pl.col("msn_precursor_mzs"))
        .alias("msn_precursor_mzs"),
        pl.when(pl.col("mslevel") == 2)
        .then(pl.col("raw_precursor_type"))
        .when(positive_path)
        .then(pl.lit("[M+H]+"))
        .when(negative_path)
        .then(pl.lit("[M-H]-"))
        .when(
            pl.col("msn_pathway").is_null()
            & (pl.col("input_file").str.to_lowercase().str.ends_with(".mgf"))
        )
        .then(pl.col("raw_precursor_type"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("precursor_type"),
        pl.when(pl.col("raw_charge").str.strip_chars().is_in(["1+", "+1", "+"]))
        .then(pl.lit(1))
        .when(pl.col("raw_charge").str.strip_chars().is_in(["1-", "-1", "-"]))
        .then(pl.lit(-1))
        .when(
            (pl.col("raw_charge").str.strip_chars() == "1")
            & (pl.col("ion_mode") == "N")
        )
        .then(pl.lit(-1))
        .otherwise(pl.col("raw_charge").cast(pl.Int64, strict=False))
        .alias("charge"),
        pl.coalesce(
            pl.col("msn_collision_energies"),
            pl.concat_list(
                pl.col("collision_energy_raw")
                .str.extract(r"(?i)NCE\s*=\s*([0-9.]+)\s*%", 1)
                .cast(pl.Float64, strict=False)
            ).list.eval(pl.concat_list(pl.element())),
        ).alias("msn_collision_energies"),
    )


def select_spectra_paths(paths: list[Path]) -> list[Path]:
    selected: list[Path] = []
    for path in paths:
        if path.is_dir():
            selected.extend(
                sorted(
                    p
                    for p in path.iterdir()
                    if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
                )
            )
        elif not path.is_file():
            raise FileNotFoundError(path)
        elif path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported spectra file: {path}")
        else:
            selected.append(path)
    if not selected:
        raise ValueError("No supported spectra files selected")
    resolved = [p.resolve() for p in selected]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Duplicate spectra paths")
    raw_names = [
        path.name.lower() for path in selected if path.suffix.lower() != ".parquet"
    ]
    if len(set(raw_names)) != len(raw_names):
        raise ValueError(
            "Raw spectra files have duplicate basenames and ambiguous provenance"
        )
    return selected


MAIN_SCHEMA: dict[str, pl.DataType] = {
    "name": pl.String,
    "source_file": pl.String,
    "source_row_id": pl.UInt32,
    "mslevel": pl.Int64,
    "is_recovered_ms2": pl.Boolean,
    "precursor_type": pl.String,
    "precursor_mz": pl.Float64,
    "charge": pl.String,
    "msn_raw_charge": pl.String,
    "ion_mode": pl.String,
    "inchikey": pl.String,
    "msn_parent_inchikey": pl.String,
    "feature_id": pl.String,
    "fragmentation_method": pl.String,
    "msn_isolation_windows": pl.List(pl.Float64),
    "smiles": pl.String,
    "molecular_formula": pl.String,
    "raw_spectrum_mz": pl.List(pl.Float64),
    "raw_spectrum_intensity": pl.List(pl.Float64),
    "msn_precursor_mzs": pl.List(pl.Float64),
    "msn_collision_energies": pl.List(pl.List(pl.Float64)),
    "msn_fragmentation_methods": pl.List(pl.String),
    "msn_pathway": pl.String,
    "instrument": pl.String,
    "instrument_type": pl.String,
    "collision_energy_raw": pl.String,
    "collision_energy_NCE": pl.Float64,
    "collision_energy_ev": pl.Float64,
    "spectype": pl.String,
    "nist_id": pl.Int64,
    "db_id": pl.Int64,
    "usi": pl.List(pl.String),
    "num_peaks": pl.Int64,
}


def scan_spectra(paths: list[Path]) -> pl.LazyFrame:
    """Read paths into the common prepared spectral-library schema."""
    frames = []
    for path in select_spectra_paths(paths):
        suffix = path.suffix.lower()
        frame = (
            pl.scan_parquet(path)
            if suffix == ".parquet"
            else (
                parse_mgf(path, includes_MSn=True)
                if suffix == ".mgf"
                else parse_mspec(path)
            )
        )
        schema = frame.collect_schema()
        names = schema.names()
        missing = {"mslevel", "raw_spectrum_mz", "raw_spectrum_intensity"} - set(names)
        if missing:
            raise ValueError(f"{path}: missing required columns: {sorted(missing)}")
        if "source_row_id" not in names and suffix != ".parquet":
            frame = frame.with_row_index("source_row_id")
            names.append("source_row_id")
        if "source_file" not in names:
            frame = frame.with_columns(
                pl.lit(
                    path.name if suffix != ".parquet" else None, dtype=pl.String
                ).alias("source_file")
            )
            names.append("source_file")
        if "usi" in names and schema["usi"] == pl.String:
            frame = frame.with_columns(pl.concat_list("usi").alias("usi"))
        expressions = [
            pl.col(name).cast(dtype, strict=False).alias(name)
            if name in names
            else pl.lit(None, dtype=dtype).alias(name)
            for name, dtype in MAIN_SCHEMA.items()
        ]
        frames.append(frame.select(expressions))
    return pl.concat(frames, how="vertical")


def materialize_spectra(paths: list[Path], output: Path) -> None:
    scan_spectra(paths).sink_parquet(output)
    invalid = (
        pl.scan_parquet(output)
        .filter(
            pl.col("raw_spectrum_mz").is_null()
            | pl.col("raw_spectrum_intensity").is_null()
            | (
                pl.col("raw_spectrum_mz").list.len()
                != pl.col("raw_spectrum_intensity").list.len()
            )
            | (
                pl.col("num_peaks").is_not_null()
                & (pl.col("num_peaks") != pl.col("raw_spectrum_mz").list.len())
            )
        )
        .select(pl.len())
        .collect()
        .item()
    )
    if invalid:
        raise ValueError(f"{invalid} spectra have inconsistent peak counts")


def select_recovery_spectra(spectra: pl.LazyFrame) -> pl.LazyFrame:
    """Select MS3+ and plausible annotated MS2, retaining malformed losses."""
    label = (
        pl.col("raw_precursor_type")
        .str.replace_all(r"[−–—]", "-")
        .str.replace_all(r"\s+", "")
    )
    return spectra.filter(
        (pl.col("mslevel") >= 3)
        | (
            (pl.col("mslevel") == 2)
            & label.str.contains(r"\[[^]]*-")
            & (label != "[M-H]-")
        )
    ).filter(
        ~pl.col("is_recovered_ms2").fill_null(False)
        & ~pl.col("spectype")
        .fill_null("")
        .str.to_uppercase()
        .str.contains("PSEUDO|UNKNOWN_MSN_EXPORT")
        & ~(
            (pl.col("mslevel") == 2)
            & pl.col("input_file")
            .fill_null("")
            .str.to_lowercase()
            .str.contains(r"_(?:pos|neg)_ms2[.]mgf$")
        )
    )


def recover_spectra(
    spectra: pl.LazyFrame,
    tolerance: float = 5.0,
    structures: list[Path] | None = None,
    two_bond_cleavage: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Resolve parents and recover eligible prepared spectra with explicit settings."""
    from .recovery import recover

    frame = (
        select_recovery_spectra(prepare_spectra(spectra))
        .drop("row_id")
        .with_row_index("row_id")
        .collect()
    )
    return recover(
        resolve_inline_parents(frame, structures or []), tolerance, two_bond_cleavage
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


def resolve_inline_parents(frame: pl.DataFrame, paths: list[Path]) -> pl.DataFrame:
    """Validate inline identities and record conflicts with explicit mappings."""
    from .neutral_loss import parse_formula

    values = frame.get_column("raw_smiles").drop_nulls().unique().to_list()
    formulas = frame.get_column("molecular_formula").drop_nulls().unique().to_list()
    formula_mapping = pl.DataFrame(
        {
            "molecular_formula": formulas,
            "metadata_counts": [parse_formula(value) for value in formulas],
        },
        schema={"molecular_formula": pl.String, "metadata_counts": pl.List(pl.Int64)},
    )
    outcomes = []
    for offset in range(0, len(values), 5000):
        outcomes.extend(native_smiles_to_properties(values[offset : offset + 5000]))
    identities = pl.DataFrame(
        {
            "raw_smiles": values,
            "inline_smiles": [item[1][0] if item[1] else None for item in outcomes],
            "inline_key": [item[1][2] if item[1] else None for item in outcomes],
            "inline_counts": [item[1][3] if item[1] else None for item in outcomes],
        },
        schema={
            "raw_smiles": pl.String,
            "inline_smiles": pl.String,
            "inline_key": pl.String,
            "inline_counts": pl.List(pl.Int64),
        },
    )
    parents = resolve_parents(frame.get_column("parent_inchikey"), paths).rename(
        {"smiles": "external_smiles", "parent_resolution": "external_resolution"}
    )
    return (
        frame.drop("smiles")
        .join(identities, on="raw_smiles", how="left")
        .join(formula_mapping, on="molecular_formula", how="left")
        .join(parents, on="parent_inchikey", how="left")
        .with_columns(
            (
                pl.col("inline_key").is_not_null()
                & pl.col("parent_inchikey").is_not_null()
                & (pl.col("inline_key") != pl.col("parent_inchikey"))
            )
            .fill_null(False)
            .alias("inline_key_conflict"),
            (
                pl.col("molecular_formula").is_not_null()
                & (pl.col("inline_counts") != pl.col("metadata_counts"))
            )
            .fill_null(False)
            .alias("inline_formula_conflict"),
            (
                pl.col("inline_smiles").is_not_null()
                & pl.col("external_smiles").is_not_null()
                & (pl.col("inline_smiles") != pl.col("external_smiles"))
            )
            .fill_null(False)
            .alias("external_structure_conflict"),
            pl.when(
                (
                    pl.col("parent_inchikey").is_null()
                    | (pl.col("inline_key") == pl.col("parent_inchikey"))
                )
            )
            .then(pl.col("inline_smiles"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("verified_inline"),
        )
        .with_columns(
            pl.coalesce("verified_inline", "external_smiles").alias("smiles"),
            pl.when(pl.col("verified_inline").is_not_null())
            .then(pl.lit("inline"))
            .when(pl.col("external_smiles").is_not_null())
            .then(pl.lit("exact"))
            .when(pl.col("inline_key_conflict"))
            .then(pl.lit("inline_key_mismatch"))
            .when(
                pl.col("raw_smiles").is_not_null() & pl.col("inline_smiles").is_null()
            )
            .then(pl.lit("invalid_inline"))
            .otherwise(pl.col("external_resolution").fill_null("missing"))
            .alias("parent_resolution"),
        )
    )
