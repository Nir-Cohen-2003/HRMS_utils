"""Recover MSn fragment hypotheses and compare independent MS2 spectra."""

from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
import polars as pl
from hrms_utils.formats.mgf import parse_mgf
from .comparison import ComparisonConfiguration, clean_peaks, compare
from .inputs import (
    materialize_spectra,
    prepare_spectra,
    resolve_inline_parents,
    select_spectra_paths,
    select_recovery_spectra,
)
from .recovery import recover
from .summary import summarize


@dataclass(frozen=True)
class Configuration:
    spectra: list[Path]
    reference: Path | None
    output_directory: Path
    structures: list[Path]
    exclude_basename: list[str]
    mass_tolerance_ppm: float
    similarity_threshold: float
    energy_tolerance_nce: float
    maximum_pairs_per_chunk: int
    two_bond_cleavage: bool = False


def arguments() -> Configuration:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spectra",
        type=Path,
        action="append",
        required=True,
        help="Raw MSP/MSPEC/MGF or prepared Parquet file or directory; repeat as needed",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Optional prepared independent MS2 reference Parquet",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        required=True,
        help="New or empty output directory",
    )
    parser.add_argument(
        "--structures",
        type=Path,
        action="append",
        default=[],
        help="Optional parent structure Parquet; repeat as needed",
    )
    parser.add_argument(
        "--exclude-basename",
        action="append",
        default=[],
        help="Additional reference source basename to exclude",
    )
    parser.add_argument(
        "--mass-tolerance-ppm",
        type=float,
        default=5.0,
        help="Mass tolerance in ppm (default 5; 0.001 Da floor below 200 Da)",
    )
    parser.add_argument("--similarity-threshold", type=float, default=0.8)
    parser.add_argument("--energy-tolerance-nce", type=float, default=5.0)
    parser.add_argument("--maximum-pairs-per-chunk", type=int, default=100_000)
    parser.add_argument(
        "--two-bond-cleavage",
        action="store_true",
        help="Enumerate simultaneous parent ring bond pairs, including speculative reconnection",
    )
    return Configuration(**vars(parser.parse_args()))


def check_mgf_reader() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "reader-check.mgf"
        path.write_text(
            "BEGIN IONS\nTITLE=reader-check\nPEPMASS=300\nMSLEVEL=3\n100.0 10\n150.0 20\nEND IONS\n"
        )
        frame = parse_mgf(path, includes_MSn=True).collect()
        if len(frame) != 1 or frame.get_column("raw_spectrum_mz")[0].to_list() != [
            100.0,
            150.0,
        ]:
            raise RuntimeError(
                "Installed hrms_utils MGF reader loses peaks; install a build with the corrected native reader"
            )


def main() -> None:
    configuration = arguments()
    from hrms_utils import _internal

    if not hasattr(_internal, "native_enumerate_water_losses"):
        raise RuntimeError(
            "Installed hrms_utils lacks native water-loss enumeration; install a compatible build before running recovery"
        )
    if configuration.two_bond_cleavage and not hasattr(
        _internal, "native_enumerate_two_bond_cleavages"
    ):
        raise RuntimeError(
            "Installed hrms_utils lacks native two-bond cleavage enumeration; install a compatible build"
        )
    files = select_spectra_paths(configuration.spectra)
    for path in [
        *configuration.structures,
        *([configuration.reference] if configuration.reference else []),
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if (
        configuration.mass_tolerance_ppm <= 0
        or not 0 <= configuration.similarity_threshold <= 1
        or configuration.energy_tolerance_nce < 0
        or configuration.maximum_pairs_per_chunk <= 0
    ):
        raise ValueError("Invalid tolerance, similarity threshold or pair budget")
    output = configuration.output_directory
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output directory is not empty: {output}")
    if any(path.suffix.lower() == ".mgf" for path in files):
        check_mgf_reader()
    output.mkdir(parents=True, exist_ok=True)
    settings = {
        key: str(value)
        if isinstance(value, Path)
        else [str(item) for item in value]
        if isinstance(value, list)
        else value
        for key, value in asdict(configuration).items()
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    materialize_spectra(files, output / "spectra.parquet")
    normalized = prepare_spectra(pl.scan_parquet(output / "spectra.parquet"))
    selected = select_recovery_spectra(normalized)
    groups = (
        selected.select("input_file", "source_family")
        .unique()
        .collect()
        .with_row_index("group_id")
    )
    identity_pairs = (
        selected.select("raw_smiles", "parent_inchikey", "molecular_formula")
        .unique()
        .collect()
        .with_columns(pl.col("raw_smiles").alias("smiles"))
    )
    parent_mapping = resolve_inline_parents(identity_pairs, configuration.structures)
    temporary_partitions = tempfile.TemporaryDirectory(prefix="msn-recovery-")
    selected.join(
        groups.lazy(), on=["input_file", "source_family"], nulls_equal=True
    ).sink_parquet(
        pl.PartitionBy(
            temporary_partitions.name,
            key="group_id",
            include_key=True,
            approximate_bytes_per_file=None,
        )
    )
    comparison = ComparisonConfiguration(
        configuration.mass_tolerance_ppm,
        configuration.similarity_threshold,
        configuration.energy_tolerance_nce,
        configuration.maximum_pairs_per_chunk,
    )
    recovered_files: list[Path] = []
    terminal_counts: list[dict[str, object]] = []
    for batch_number, partition in enumerate(
        sorted(Path(temporary_partitions.name).rglob("*.parquet")), 1
    ):
        frame = pl.read_parquet(partition)
        if frame.is_empty():
            continue
        input_file = frame.get_column("input_file")[0]
        family = frame.get_column("source_family")[0]
        frame = (
            frame.drop("row_id", "smiles")
            .join(
                parent_mapping,
                on=["raw_smiles", "parent_inchikey", "molecular_formula"],
                how="left",
                nulls_equal=True,
            )
            .with_row_index("row_id")
        )
        spectra, candidates = recover(
            frame, configuration.mass_tolerance_ppm, configuration.two_bond_cleavage
        )
        exclusions = configuration.exclude_basename + (
            [Path(input_file).name] if input_file else []
        )
        if configuration.reference is None:
            evidence = candidates.select(
                "candidate_id", "structure_base_inchikey"
            ).with_columns(
                pl.lit("reference_not_supplied").alias("comparison_status"),
                pl.lit(False).alias("candidate_mismatch"),
                pl.lit(0, dtype=pl.UInt32).alias("reference_count"),
            )
        else:
            evidence = compare(
                spectra,
                candidates,
                configuration.reference,
                exclusions,
                comparison,
                family,
            )
        candidates = candidates.join(
            evidence.drop("structure_base_inchikey", strict=False).drop(
                "mode", strict=False
            ),
            on="candidate_id",
            how="left",
        ).with_columns(pl.lit(input_file).alias("input_file"))
        flags = candidates.group_by("row_id").agg(
            pl.col("candidate_mismatch").any().alias("candidate_mismatch_any")
        )
        spectra = (
            spectra.join(flags, on="row_id", how="left")
            .with_columns(
                pl.col("mslevel").alias("original_mslevel"),
                pl.lit(2).alias("recovered_mslevel"),
                (
                    (pl.col("recovery_status") == "unique")
                    & pl.col("candidate_mismatch_any").fill_null(False)
                ).alias("spectrum_mismatch"),
            )
            .drop("candidate_mismatch_any")
        )
        file_output = output / f"batch_{batch_number:06d}"
        file_output.mkdir()
        spectra.write_parquet(file_output / "spectra.parquet")
        terminal_counts.extend(
            spectra.group_by("original_mslevel", "recovery_status")
            .len()
            .with_columns(pl.lit(input_file).alias("input_file"))
            .to_dicts()
        )
        candidates.write_parquet(file_output / "candidates.parquet")
        extra_columns = [
            column
            for column in [
                "parent_inchikey",
                "parent_resolution",
                "structure_sources",
                "parent_candidates",
                "nist_id",
                "db_id",
                "raw_precursor_type",
                "loss_formula",
                "source_family",
                "source_row_id",
                "msn_pathway",
                "collision_energy_raw",
                "instrument",
                "instrument_type",
                "raw_charge",
            ]
            if column in spectra.columns
        ]
        recovered = (
            spectra.filter(pl.col("recovery_status") == "unique")
            .select(
                "row_id",
                "input_file",
                "original_mslevel",
                pl.col("name").alias("parent_name"),
                pl.col("smiles").alias("parent_smiles"),
                "precursor_type",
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
                *extra_columns,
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
        usable = (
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
        recovered = recovered.join(usable, on="row_id", how="left").with_columns(
            pl.col("has_fragment_peaks").fill_null(False)
        )
        recovered_path = file_output / "recovered_ms2.parquet"
        recovered.write_parquet(recovered_path)
        recovered_files.append(recovered_path)
        summarize(
            [recovered_path],
            configuration.reference,
            exclusions,
            family,
            file_output,
        )
        print(
            f"Processed {input_file}: {len(frame)} spectra, {len(candidates)} hypotheses",
            flush=True,
        )
    if not recovered_files:
        raise ValueError("No eligible MS2 or MS3+ spectra found in the selected input")
    (output / "recovery_counts.json").write_text(
        json.dumps(terminal_counts, indent=2) + "\n"
    )
    summarize(
        recovered_files,
        configuration.reference,
        configuration.exclude_basename,
        "mixed",
        output,
    )


if __name__ == "__main__":
    main()
