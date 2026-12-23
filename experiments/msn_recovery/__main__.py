"""Recover and compare MSnLib fragment hypotheses."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import json

import polars as pl
from hrms_utils.formats.mgf import parse_mgf
from .comparison import ComparisonConfiguration, clean_peaks, compare
from .recovery import recover


@dataclass(frozen=True)
class Configuration:
    input_file: Path | None
    input_directory: Path
    reference: Path
    output_directory: Path
    mass_tolerance_ppm: float
    similarity_threshold: float
    energy_tolerance_nce: float
    maximum_pairs_per_chunk: int


def arguments() -> Configuration:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path)
    parser.add_argument(
        "--input-directory",
        type=Path,
        default=Path("/home/nirc/data/spectral_libs/MSnLib"),
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("/home/nirc/data/spectral_libs/iibr_261207/iibr_261207.parquet"),
    )
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--mass-tolerance-ppm", type=float, default=5.0)
    parser.add_argument("--similarity-threshold", type=float, default=0.8)
    parser.add_argument("--energy-tolerance-nce", type=float, default=5.0)
    parser.add_argument("--maximum-pairs-per-chunk", type=int, default=100_000)
    return Configuration(**vars(parser.parse_args()))


def write_usable_spectra(
    recovered_files: list[Path],
    reference: Path,
    excluded_basenames: list[str],
    output: Path,
) -> None:
    reference_keys = (
        pl.scan_parquet(reference)
        .filter(
            (pl.col("mslevel") == 2)
            & pl.col("source_file").is_not_null()
            & ~pl.col("source_file")
            .str.replace_all(r"\\", "/")
            .str.split("/")
            .list.last()
            .is_in(excluded_basenames)
        )
        .select(pl.col("base_inchikey").drop_nulls().unique())
        .collect()
        .get_column("base_inchikey")
    )
    (
        pl.scan_parquet(recovered_files)
        .filter(pl.col("has_fragment_peaks") & ~pl.col("spectrum_mismatch"))
        .with_columns(
            pl.col("base_inchikey")
            .is_in(reference_keys.implode())
            .alias("has_external_ms2_any_ion")
        )
        .sort("input_file", "row_id")
        .sink_parquet(output)
    )


def main() -> None:
    configuration = arguments()
    if not configuration.reference.is_file():
        raise FileNotFoundError(configuration.reference)
    if not configuration.input_directory.is_dir():
        raise FileNotFoundError(configuration.input_directory)
    if (
        configuration.mass_tolerance_ppm <= 0
        or not 0 <= configuration.similarity_threshold <= 1
        or configuration.energy_tolerance_nce < 0
        or configuration.maximum_pairs_per_chunk <= 0
    ):
        raise ValueError("Invalid tolerance, similarity threshold or pair budget")
    all_inputs = sorted(configuration.input_directory.glob("*_msn.mgf"))
    if not all_inputs:
        raise FileNotFoundError(
            f"No *_msn.mgf files in {configuration.input_directory}"
        )
    files = [configuration.input_file] if configuration.input_file else all_inputs
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    configuration.output_directory.mkdir(parents=True, exist_ok=True)
    settings = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(configuration).items()
    }
    settings.update(
        {
            "identity_matching": "base InChIKey connectivity; stereochemistry is not distinguished",
            "stereochemistry_handling": "Recovered smiles uses the MS-ready structure when available; component_smiles is a representative of grouped candidates and its stereochemistry is not established",
            "query_energy_assumption": "MSnLib final HCD energy interpreted as NCE",
            "reference_energy_provenance": "NIST-specific dual-value corroboration; library otherwise reports or estimates NCE",
            "structure_coverage": "neutral single-bridge cuts and one preceding-isolation bounded second bridge cut",
        }
    )
    (configuration.output_directory / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n"
    )
    compare_configuration = ComparisonConfiguration(
        configuration.mass_tolerance_ppm,
        configuration.similarity_threshold,
        configuration.energy_tolerance_nce,
        configuration.maximum_pairs_per_chunk,
    )
    recovered_files: list[Path] = []
    excluded_basenames = [
        item.name for item in configuration.input_directory.glob("*.mgf")
    ] + [path.name for path in files]
    for path in files:
        print(f"Processing {path}", flush=True)
        frame = (
            parse_mgf(path, includes_MSn=True)
            .with_row_index("row_id")
            .filter(
                (pl.col("mslevel") >= 3)
                & ~pl.col("spectype")
                .fill_null("")
                .str.to_uppercase()
                .str.contains("PSEUDO_MS2")
            )
            .collect()
        )
        required = {
            "smiles",
            "mslevel",
            "precursor_type",
            "ion_mode",
            "charge",
            "msn_precursor_mzs",
            "msn_collision_energies",
            "msn_fragmentation_methods",
            "raw_spectrum_mz",
            "raw_spectrum_intensity",
            "instrument_type",
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Input is missing required columns: {sorted(missing)}")
        spectra, candidates = recover(frame, configuration.mass_tolerance_ppm)
        evidence = compare(
            spectra,
            candidates,
            configuration.reference,
            excluded_basenames,
            compare_configuration,
        )
        candidates = candidates.join(
            evidence.drop("structure_base_inchikey", "mode"),
            on="candidate_id",
            how="left",
        ).with_columns(pl.lit(path.name).alias("input_file"))
        flags = candidates.group_by("row_id").agg(
            pl.col("candidate_mismatch").any().alias("candidate_mismatch_any")
        )
        spectra = (
            spectra.join(flags, on="row_id", how="left")
            .with_columns(
                pl.lit(path.name).alias("input_file"),
                pl.col("mslevel").alias("original_mslevel"),
                pl.lit(2).alias("recovered_mslevel"),
                (
                    (pl.col("recovery_status") == "unique")
                    & pl.col("candidate_mismatch_any").fill_null(False)
                ).alias("spectrum_mismatch"),
            )
            .drop("candidate_mismatch_any")
        )
        output = configuration.output_directory / path.stem
        output.mkdir(exist_ok=True)
        spectra.write_parquet(output / "spectra.parquet")
        candidates.write_parquet(output / "candidates.parquet")
        recovered = (
            spectra.filter(pl.col("recovery_status") == "unique")
            .select(
                "row_id",
                "input_file",
                "original_mslevel",
                pl.col("name").alias("parent_name"),
                pl.col("smiles").alias("parent_smiles"),
                pl.col("precursor_type"),
                pl.col("mode").alias("ion_mode"),
                "charge",
                "usi",
                "spectype",
                pl.col("isolated_mz").alias("precursor_mz"),
                "msn_precursor_mzs",
                "msn_collision_energies",
                "final_energies",
                "msn_fragmentation_methods",
                "raw_spectrum_mz",
                "raw_spectrum_intensity",
                "spectrum_mismatch",
            )
            .join(candidates.drop("input_file"), on="row_id")
            .rename(
                {
                    "structure_inchikey": "inchikey",
                    "structure_base_inchikey": "base_inchikey",
                }
            )
            .with_columns(
                pl.lit(2).alias("mslevel"),
                pl.coalesce("structure_smiles_msready", "component_smiles").alias(
                    "smiles"
                ),
            )
        )
        usable_peaks = (
            clean_peaks(
                recovered.select(
                    "row_id",
                    "precursor_mz",
                    "raw_spectrum_mz",
                    "raw_spectrum_intensity",
                ),
                "row_id",
            )
            .select("row_id")
            .with_columns(pl.lit(True).alias("has_fragment_peaks"))
        )
        recovered = recovered.join(usable_peaks, on="row_id", how="left").with_columns(
            pl.col("has_fragment_peaks").fill_null(False)
        )
        recovered_path = output / "recovered_ms2.parquet"
        recovered.write_parquet(recovered_path)
        recovered_files.append(recovered_path)
        print(
            f"  {len(spectra)} spectra; {len(candidates)} hypotheses; {spectra.get_column('spectrum_mismatch').sum()} flagged",
            flush=True,
        )

    write_usable_spectra(
        recovered_files,
        configuration.reference,
        excluded_basenames,
        configuration.output_directory / "usable_unflagged.parquet",
    )


if __name__ == "__main__":
    main()
