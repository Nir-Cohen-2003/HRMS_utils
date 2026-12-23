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
from .inputs import read_input, resolve_parents
from .recovery import recover
from .summary import summarize


@dataclass(frozen=True)
class Configuration:
    source: str
    input_file: Path | None
    input_directory: Path | None
    reference: Path
    output_directory: Path
    structures: list[Path]
    exclude_basename: list[str]
    mass_tolerance_ppm: float
    similarity_threshold: float
    energy_tolerance_nce: float
    maximum_pairs_per_chunk: int


def arguments() -> Configuration:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=["msnlib", "nist"],
        required=True,
        help="Input format and reference-exclusion policy: MSnLib MGF or NIST MSPEC",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--input-file",
        type=Path,
        help="Single source file: MGF for msnlib or MSPEC for nist",
    )
    inputs.add_argument(
        "--input-directory",
        type=Path,
        help="Directory containing *_msn.mgf for msnlib or *.mspec for nist; matching is case-insensitive",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Prepared spectral-library Parquet with MS2 spectra, identities, ions, energies and source provenance",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        required=True,
        help="New or empty directory for diagnostics and summaries",
    )
    parser.add_argument(
        "--structures",
        type=Path,
        action="append",
        default=[],
        help="Parent structure Parquet; repeat as needed, required for nist. Columns: InChIKey or inchikey and SMILES, smiles or CanonicalSMILES",
    )
    parser.add_argument(
        "--exclude-basename",
        action="append",
        default=[],
        help="Additional reference source basename to exclude; repeat as needed",
    )
    parser.add_argument(
        "--mass-tolerance-ppm",
        type=float,
        default=5.0,
        help="Mass tolerance in ppm (default: 5); mass decomposition uses a 200 m/z floor, giving 0.001 Da below 200 at 5 ppm",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.8,
        help="Minimum dot-product score for a good match (default: 0.8)",
    )
    parser.add_argument(
        "--energy-tolerance-nce",
        type=float,
        default=5.0,
        help="Maximum NCE difference for comparable poor evidence (default: 5)",
    )
    parser.add_argument(
        "--maximum-pairs-per-chunk",
        type=int,
        default=100_000,
        help="Maximum query/reference spectrum pairs per scoring chunk (default: 100000)",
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
    for path in [configuration.reference, *configuration.structures]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if configuration.source == "nist" and not configuration.structures:
        raise ValueError("NIST input requires at least one --structures parquet")
    if (
        configuration.mass_tolerance_ppm <= 0
        or not 0 <= configuration.similarity_threshold <= 1
        or configuration.energy_tolerance_nce < 0
        or configuration.maximum_pairs_per_chunk <= 0
    ):
        raise ValueError("Invalid tolerance, similarity threshold or pair budget")
    if configuration.input_file:
        files = [configuration.input_file]
    else:
        directory = configuration.input_directory
        if directory is None or not directory.is_dir():
            raise FileNotFoundError(directory)
        files = sorted(
            path
            for path in directory.iterdir()
            if path.is_file()
            and (
                path.name.lower().endswith("_msn.mgf")
                if configuration.source == "msnlib"
                else path.suffix.lower() == ".mspec"
            )
        )
    if not files:
        raise FileNotFoundError("No matching input files")
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    stems = [path.stem.lower() for path in files]
    if len(set(stems)) != len(stems):
        raise ValueError("Input file names would collide in output")
    output = configuration.output_directory
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    if configuration.source == "msnlib":
        check_mgf_reader()
    output.mkdir(parents=True, exist_ok=True)
    exclusions = configuration.exclude_basename + [path.name for path in files]
    settings = {
        key: str(value)
        if isinstance(value, Path)
        else [str(item) for item in value]
        if isinstance(value, list)
        else value
        for key, value in asdict(configuration).items()
    }
    settings.update(
        {
            "excluded_basenames": exclusions,
            "identity_matching": "NIST parents use exact full InChIKey; MSnLib parents use input SMILES. Recovered fragments are grouped by connectivity, which does not distinguish stereochemistry.",
            "stereochemistry_handling": "Recovered SMILES uses the MS-ready structure when available; component SMILES is a representative of grouped candidates and its stereochemistry is not established.",
            "structure_coverage": "single bridge cuts and bounded second bridge cuts",
            "energy_policy": (
                "NIST final NCE is retained when explicit; earlier stages are unknown. Negative evidence is unresolved without independent comparable method and energy; good scores remain decisive."
                if configuration.source == "nist"
                else "MSnLib final HCD energy is interpreted as NCE. Poor evidence requires comparable HCD/Orbitrap reference energy; good scores remain decisive."
            ),
        }
    )
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    frames = (
        [(path, read_input(path, configuration.source)) for path in files]
        if configuration.source == "nist"
        else []
    )
    if configuration.source == "nist":
        keys = pl.concat(
            [frame.select("parent_inchikey") for _, frame in frames]
        ).get_column("parent_inchikey")
        parents = resolve_parents(keys, configuration.structures)
        parents.write_parquet(output / "parent_mapping.parquet")
        frames = [
            (
                path,
                frame.drop("smiles")
                .join(parents, on="parent_inchikey", how="left")
                .with_columns(pl.col("parent_resolution").fill_null("missing")),
            )
            for path, frame in frames
        ]
    comparison = ComparisonConfiguration(
        configuration.mass_tolerance_ppm,
        configuration.similarity_threshold,
        configuration.energy_tolerance_nce,
        configuration.maximum_pairs_per_chunk,
    )
    recovered_files: list[Path] = []
    terminal_counts: list[dict[str, object]] = []
    iterable = (
        frames
        if configuration.source == "nist"
        else ((path, read_input(path, configuration.source)) for path in files)
    )
    for path, frame in iterable:
        print(f"Processing {path}: {len(frame)} MS3+ spectra", flush=True)
        if frame.is_empty():
            continue
        spectra, candidates = recover(frame, configuration.mass_tolerance_ppm)
        evidence = compare(
            spectra,
            candidates,
            configuration.reference,
            exclusions,
            comparison,
            configuration.source,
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
                pl.col("mslevel").alias("original_mslevel"),
                pl.lit(2).alias("recovered_mslevel"),
                (
                    (pl.col("recovery_status") == "unique")
                    & pl.col("candidate_mismatch_any").fill_null(False)
                ).alias("spectrum_mismatch"),
            )
            .drop("candidate_mismatch_any")
        )
        file_output = output / path.stem
        file_output.mkdir()
        spectra.write_parquet(file_output / "spectra.parquet")
        terminal_counts.extend(
            spectra.group_by("recovery_status")
            .len()
            .with_columns(pl.lit(path.name).alias("input_file"))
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
            configuration.source,
            file_output,
        )
        print(
            f"  {len(candidates)} hypotheses; {spectra.get_column('spectrum_mismatch').sum()} flagged",
            flush=True,
        )
    if not recovered_files:
        raise ValueError("No MS3+ spectra found in the selected input")
    (output / "recovery_counts.json").write_text(
        json.dumps(terminal_counts, indent=2) + "\n"
    )
    summarize(
        recovered_files,
        configuration.reference,
        exclusions,
        configuration.source,
        output,
    )


if __name__ == "__main__":
    main()
