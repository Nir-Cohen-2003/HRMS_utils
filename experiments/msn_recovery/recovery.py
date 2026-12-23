"""Finite bridge-cut hypotheses for isolated MSn ions."""

from __future__ import annotations

import polars as pl
import hrms_utils.hrms_core  # noqa: F401 - registers expression namespace
from hrms_utils._internal import (
    native_enumerate_parents,
    native_structure_identity_lookup,
)
from hrms_utils.formats._smiles_formula import smiles_to_formula


def enumerate_components(smiles: pl.Series) -> tuple[pl.DataFrame, pl.DataFrame]:
    values = smiles.drop_nulls().unique().to_list()
    records = native_enumerate_parents(values)
    parents = pl.DataFrame(
        {"smiles": values, "parent_error": [record[0] for record in records]},
        schema={"smiles": pl.String, "parent_error": pl.String},
    )
    components = [
        {
            "smiles": parent,
            "component_smiles": item[3],
            "bond_index": item[0],
            "bond_atom_indices": list(item[1]),
            "formal_charge": item[5],
        }
        for parent, record in zip(values, records)
        if record[0] is None
        for item in record[6]
        if item[5] == 0
    ]
    frame = pl.DataFrame(
        components,
        schema={
            "smiles": pl.String,
            "component_smiles": pl.String,
            "bond_index": pl.Int64,
            "bond_atom_indices": pl.List(pl.Int64),
            "formal_charge": pl.Int64,
        },
    )
    valid = parents.filter(pl.col("parent_error").is_null()).get_column("smiles")
    parent_formulas = pl.DataFrame(
        {"smiles": valid, "parent_formula": smiles_to_formula(valid)}
    )
    parents = parents.join(parent_formulas, on="smiles", how="left")
    if not frame.is_empty():
        unique = frame.get_column("component_smiles").unique()
        frame = frame.join(
            pl.DataFrame(
                {
                    "component_smiles": unique,
                    "component_formula": smiles_to_formula(unique),
                }
            ),
            on="component_smiles",
        )
    else:
        frame = frame.with_columns(
            pl.lit(None, dtype=pl.Array(pl.Int64, 12)).alias("component_formula")
        )
    return parents, frame


def decompose(frame: pl.DataFrame, mass_column: str, tolerance: float) -> pl.DataFrame:
    """Decompose each distinct mass/bound/polarity combination in native code."""
    if frame.is_empty():
        return frame.with_columns(
            pl.lit(None, dtype=pl.Array(pl.Int32, 12)).alias("ion_formula"),
            pl.lit(None, dtype=pl.String).alias("ion_formula_string"),
            pl.lit(None, dtype=pl.Float64).alias("mass_error_ppm"),
        )
    hydrogen = (
        pl.when(pl.col("mode") == "P")
        .then(pl.lit([1] + [0] * 11))
        .otherwise(pl.lit([-1] + [0] * 11))
        .cast(pl.Array(pl.Int64, 12))
    )
    lookup = (
        frame.select(mass_column, "parent_formula", "mode")
        .unique()
        .with_columns(
            pl.col(mass_column).alias("mass"),
            pl.lit([0] * 12, dtype=pl.Array(pl.Int32, 12)).alias("min_bounds"),
            (pl.col("parent_formula") + hydrogen)
            .cast(pl.Array(pl.Int32, 12))
            .alias("max_bounds"),
        )
        .filter(pl.col("max_bounds").arr.min() >= 0)
        .with_columns(
            pl.struct("mass", "min_bounds", "max_bounds")
            .mass_decomposition.decompose_mass_with_bounds(
                tolerance_ppm=tolerance,
                min_dbe=-10,
                max_dbe=100,
                dbe_mode="half_integer",
                polarity=pl.when(pl.col("mode") == "P")
                .then(pl.lit("positive"))
                .otherwise(pl.lit("negative")),
            )
            .alias("decomposition")
        )
        .unnest("decomposition")
        .explode("formulas", "formulas_str", "errors_ppm")
        .filter(pl.col("formulas").is_not_null())
        .select(
            mass_column,
            "parent_formula",
            "mode",
            pl.col("formulas").alias("ion_formula"),
            pl.col("formulas_str").alias("ion_formula_string"),
            pl.col("errors_ppm").alias("mass_error_ppm"),
        )
    )
    return frame.join(lookup, on=[mass_column, "parent_formula", "mode"], how="inner")


def recover(
    spectra: pl.DataFrame, tolerance: float
) -> tuple[pl.DataFrame, pl.DataFrame]:
    parents, components = enumerate_components(spectra.get_column("smiles"))
    working = (
        spectra.join(parents, on="smiles", how="left")
        .with_columns(
            pl.when(pl.col("ion_mode").str.to_uppercase().is_in(["POSITIVE", "P"]))
            .then(pl.lit("P"))
            .when(pl.col("ion_mode").str.to_uppercase().is_in(["NEGATIVE", "N"]))
            .then(pl.lit("N"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("mode"),
            pl.col("msn_precursor_mzs")
            .list.get(-1, null_on_oob=True)
            .alias("isolated_mz"),
            pl.col("msn_precursor_mzs")
            .list.get(-2, null_on_oob=True)
            .alias("previous_mz"),
            pl.col("msn_collision_energies")
            .list.eval(pl.element().list.last())
            .list.unique()
            .list.sort()
            .alias("final_energies"),
        )
        .with_columns(
            pl.when(pl.col("smiles").is_null() | (pl.col("smiles") == ""))
            .then(pl.lit("missing_smiles"))
            .when(pl.col("parent_error").is_not_null())
            .then(pl.lit("invalid_parent"))
            .when(
                pl.col("mode").is_null()
                | ~(
                    ((pl.col("mode") == "P") & (pl.col("precursor_type") == "[M+H]+"))
                    | ((pl.col("mode") == "N") & (pl.col("precursor_type") == "[M-H]-"))
                ).fill_null(False)
                | (pl.col("charge").is_not_null() & (pl.col("charge").abs() != 1))
            )
            .then(pl.lit("unsupported_ion"))
            .when(
                (pl.col("msn_precursor_mzs").list.len() != pl.col("mslevel") - 1)
                | ~pl.col("msn_precursor_mzs")
                .list.eval(
                    pl.element().is_not_null()
                    & pl.element().is_finite()
                    & (pl.element() > 0)
                )
                .list.all()
                .fill_null(False)
                | pl.col("isolated_mz").is_null()
                | ~pl.col("isolated_mz").is_finite()
                | (pl.col("isolated_mz") <= 0)
            )
            .then(pl.lit("invalid_isolation_path"))
            .otherwise(pl.lit("eligible"))
            .alias("recovery_status")
        )
    )
    eligible = working.filter(pl.col("recovery_status") == "eligible").select(
        "row_id",
        "smiles",
        "mslevel",
        "mode",
        "isolated_mz",
        "previous_mz",
        "parent_formula",
    )
    decomposed = decompose(eligible, "isolated_mz", tolerance)
    ion_modes = pl.DataFrame(
        {"mode": ["P", "N"], "hydrogen": [[1] + [0] * 11, [-1] + [0] * 11]}
    ).with_columns(pl.col("hydrogen").cast(pl.Array(pl.Int64, 12)))
    component_ions = (
        components.join(ion_modes, how="cross")
        .with_columns(
            (pl.col("component_formula") + pl.col("hydrogen"))
            .cast(pl.Array(pl.Int32, 12))
            .alias("ion_formula")
        )
        .filter(pl.col("ion_formula").arr.min() >= 0)
        .drop("hydrogen")
    )
    direct = decomposed.join(
        component_ions, on=["smiles", "mode", "ion_formula"]
    ).with_columns(
        pl.lit("direct").alias("cut_path"),
        pl.lit(None, dtype=pl.String).alias("intermediate_smiles"),
        pl.lit(None, dtype=pl.Int64).alias("first_bond_index"),
    )
    previous = decompose(
        eligible.filter(
            (pl.col("mslevel") >= 4)
            & pl.col("previous_mz").is_finite()
            & (pl.col("previous_mz") > 0)
        ),
        "previous_mz",
        tolerance,
    )
    first = previous.join(component_ions, on=["smiles", "mode", "ion_formula"])
    _, descendants = enumerate_components(first.get_column("component_smiles"))
    descendant_ions = (
        descendants.join(ion_modes, how="cross")
        .with_columns(
            (pl.col("component_formula") + pl.col("hydrogen"))
            .cast(pl.Array(pl.Int32, 12))
            .alias("ion_formula")
        )
        .filter(pl.col("ion_formula").arr.min() >= 0)
        .drop("hydrogen")
    )
    second = (
        first.select(
            "row_id",
            "mode",
            pl.col("component_smiles").alias("intermediate_smiles"),
            pl.col("bond_index").alias("first_bond_index"),
        )
        .unique()
        .join(
            descendant_ions.rename({"smiles": "intermediate_smiles"}),
            on=["intermediate_smiles", "mode"],
        )
    )
    indirect = decomposed.join(
        second, on=["row_id", "mode", "ion_formula"]
    ).with_columns(pl.lit("second_cut").alias("cut_path"))
    columns = [
        "row_id",
        "component_smiles",
        "ion_formula",
        "ion_formula_string",
        "mass_error_ppm",
        "cut_path",
        "intermediate_smiles",
        "first_bond_index",
        "bond_index",
        "bond_atom_indices",
    ]
    matches = pl.concat(
        [direct.select(columns), indirect.select(columns)], how="vertical"
    ).unique()
    if not matches.is_empty():
        identities = native_structure_identity_lookup(
            matches.get_column("component_smiles").unique()
        ).rename({"structure_smiles": "component_smiles"})
        matches = matches.join(identities, on="component_smiles", how="left")
        # Use canonical MS-ready identity when available to collapse the same structure reached by different cuts.
        matches = matches.with_columns(
            pl.coalesce(
                "structure_inchikey", "structure_smiles_msready", "component_smiles"
            ).alias("structure_key")
        )
        candidates = (
            matches.sort("component_smiles")
            .group_by("row_id", "structure_key")
            .agg(
                pl.col("component_smiles").first(),
                pl.col("structure_smiles_msready").first(),
                pl.col("structure_inchikey").first(),
                pl.col("structure_base_inchikey").first(),
                pl.col("structure_standardization_status").first(),
                pl.col("ion_formula").first(),
                pl.col("ion_formula_string").first(),
                pl.col("mass_error_ppm").first(),
                pl.struct(
                    "cut_path",
                    "intermediate_smiles",
                    "first_bond_index",
                    "bond_index",
                    "bond_atom_indices",
                ).alias("cut_provenance"),
            )
            .with_row_index("candidate_id")
        )
    else:
        candidates = pl.DataFrame(
            schema={
                "candidate_id": pl.UInt32,
                "row_id": pl.UInt32,
                "structure_key": pl.String,
                "component_smiles": pl.String,
                "structure_smiles_msready": pl.String,
                "structure_inchikey": pl.String,
                "structure_base_inchikey": pl.String,
                "structure_standardization_status": pl.String,
                "ion_formula": pl.Array(pl.Int32, 12),
                "ion_formula_string": pl.String,
                "mass_error_ppm": pl.Float64,
                "cut_provenance": pl.List(
                    pl.Struct(
                        {
                            "cut_path": pl.String,
                            "intermediate_smiles": pl.String,
                            "first_bond_index": pl.Int64,
                            "bond_index": pl.Int64,
                            "bond_atom_indices": pl.List(pl.Int64),
                        }
                    )
                ),
            }
        )
    formula_counts = decomposed.group_by("row_id").agg(
        pl.len().alias("formula_count"),
        pl.struct("ion_formula", "ion_formula_string", "mass_error_ppm").alias(
            "formula_alternatives"
        ),
    )
    counts = candidates.group_by("row_id").agg(pl.len().alias("candidate_count"))
    working = (
        working.join(formula_counts, on="row_id", how="left")
        .join(counts, on="row_id", how="left")
        .with_columns(pl.col("formula_count", "candidate_count").fill_null(0))
        .with_columns(
            pl.when(pl.col("recovery_status") != "eligible")
            .then(pl.col("recovery_status"))
            .when(pl.col("formula_count") == 0)
            .then(pl.lit("no_formula"))
            .when(pl.col("candidate_count") == 0)
            .then(pl.lit("no_structure"))
            .when(pl.col("candidate_count") == 1)
            .then(pl.lit("unique"))
            .otherwise(pl.lit("ambiguous"))
            .alias("recovery_status")
        )
    )
    return working, candidates
