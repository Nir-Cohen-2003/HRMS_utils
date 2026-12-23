"""Finite bridge-cut hypotheses for isolated MSn ions."""

from __future__ import annotations

import polars as pl
import hrms_utils.hrms_core  # noqa: F401 - registers expression namespace
from hrms_utils._internal import (
    native_enumerate_parents,
    native_structure_identity_lookup,
)
from hrms_utils.formats._smiles_formula import smiles_to_formula

from .neutral_loss import formula_lookup, loss_lookup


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


def enumerate_second_ms2_cuts(
    decomposed: pl.DataFrame, components: pl.DataFrame
) -> pl.DataFrame:
    """Limit second cuts to intermediates able to contain the target composition."""
    first = (
        decomposed.filter(pl.col("mslevel") == 2)
        .select("row_id", "smiles", "mode", "target_formula", "ion_formula")
        .unique()
        .join(components, on="smiles")
        .with_columns(
            (pl.col("component_formula") - pl.col("target_formula")).alias("remaining")
        )
        .filter(
            (pl.col("remaining").arr.min() >= 0)
            & (pl.col("remaining").arr.to_list().list.slice(1).list.sum() > 0)
        )
    )
    _, descendants = enumerate_components(first.get_column("component_smiles"))
    targets = (
        first.select(
            pl.col("component_smiles").alias("intermediate_smiles"), "target_formula"
        )
        .unique()
        .join(
            descendants.rename({"smiles": "intermediate_smiles"}),
            on="intermediate_smiles",
        )
        .filter(pl.col("component_formula") == pl.col("target_formula"))
    )
    second = (
        first.select(
            "row_id",
            "mode",
            "target_formula",
            "ion_formula",
            pl.col("component_smiles").alias("intermediate_smiles"),
            pl.col("bond_index").alias("first_bond_index"),
        )
        .unique()
        .join(targets, on=["intermediate_smiles", "target_formula"])
    )
    return (
        decomposed.filter(pl.col("mslevel") == 2)
        .join(second.drop("target_formula"), on=["row_id", "mode", "ion_formula"])
        .with_columns(pl.lit("second_cut").alias("cut_path"))
    )


def enumerate_mixed_water_cuts(
    water_rows: pl.DataFrame,
    decomposed: pl.DataFrame,
    components: pl.DataFrame,
    water: pl.DataFrame,
    matches: pl.DataFrame,
) -> pl.DataFrame:
    """Enumerate one water elimination and one bridge cut, in either order."""
    water_formula = pl.lit([2, 0, 0, 1] + [0] * 8, dtype=pl.Array(pl.Int64, 12))
    mixed = water_rows.filter(
        (pl.col("loss_counts") - water_formula * pl.col("water_count")).arr.sum() > 0
    )
    if mixed.is_empty():
        return matches
    targets = decomposed.join(mixed.select("row_id"), on="row_id")
    if targets.is_empty():
        return matches

    # Elimination first: only enumerate descendants of products containing the target.
    water_first = (
        targets.select("row_id", "smiles", "target_formula")
        .join(water, on="smiles")
        .with_columns(
            (pl.col("component_formula") - pl.col("target_formula")).alias("remaining")
        )
        .filter(
            (pl.col("remaining").arr.min() >= 0)
            & (pl.col("remaining").arr.to_list().list.slice(1).list.sum() > 0)
        )
    )
    if not water_first.is_empty():
        _, descendants = enumerate_components(
            water_first.get_column("component_smiles")
        )
        water_cut = (
            water_first.select(
                "row_id",
                "target_formula",
                pl.col("component_smiles").alias("intermediate_smiles"),
                pl.col("elimination_site").alias("first_elimination_site"),
            )
            .join(
                descendants.rename({"smiles": "intermediate_smiles"}),
                on="intermediate_smiles",
            )
            .filter(pl.col("component_formula") == pl.col("target_formula"))
            .drop("target_formula")
            .join(targets, on="row_id")
            .with_columns(
                pl.lit("water_then_cut").alias("cut_path"),
                pl.lit(None, dtype=pl.Int64).alias("first_bond_index"),
                pl.lit(None, dtype=pl.List(pl.Int64)).alias("elimination_site"),
            )
        )
        matches = pl.concat([matches, water_cut.select(matches.columns)]).unique()

    # A single dehydration removes exactly H2O, so only this intermediate formula can match.
    cut_first = (
        targets.select("row_id", "smiles", "target_formula")
        .join(components, on="smiles")
        .filter(pl.col("component_formula") == pl.col("target_formula") + water_formula)
    )
    if not cut_first.is_empty():
        from hrms_utils._internal import native_enumerate_water_losses

        intermediates = cut_first.get_column("component_smiles").unique().to_list()
        records = native_enumerate_water_losses(intermediates)
        products = pl.DataFrame(
            [
                {
                    "intermediate_smiles": parent,
                    "component_smiles": item[0],
                    "elimination_site": list(item[1:]),
                }
                for parent, items in zip(intermediates, records)
                for item in items
            ],
            schema={
                "intermediate_smiles": pl.String,
                "component_smiles": pl.String,
                "elimination_site": pl.List(pl.Int64),
            },
        )
        if not products.is_empty():
            unique_products = products.get_column("component_smiles").unique()
            products = products.join(
                pl.DataFrame(
                    {
                        "component_smiles": unique_products,
                        "product_formula": smiles_to_formula(unique_products),
                    }
                ),
                on="component_smiles",
            )
            cut_water = (
                cut_first.select(
                    "row_id",
                    "target_formula",
                    pl.col("component_smiles").alias("intermediate_smiles"),
                    pl.col("bond_index").alias("first_bond_index"),
                )
                .join(products, on="intermediate_smiles")
                .filter(pl.col("product_formula") == pl.col("target_formula"))
                .drop("target_formula")
                .join(targets, on="row_id")
                .with_columns(
                    pl.lit("cut_then_water").alias("cut_path"),
                    pl.lit(None, dtype=pl.Int64).alias("bond_index"),
                    pl.lit(None, dtype=pl.List(pl.Int64)).alias("bond_atom_indices"),
                    pl.lit(None, dtype=pl.List(pl.Int64)).alias(
                        "first_elimination_site"
                    ),
                )
            )
            matches = pl.concat([matches, cut_water.select(matches.columns)]).unique()
    return matches


def enumerate_water_matches(
    working: pl.DataFrame,
    decomposed: pl.DataFrame,
    ion_modes: pl.DataFrame,
    matches: pl.DataFrame,
    components: pl.DataFrame,
) -> pl.DataFrame:
    """Add bounded water elimination products and their atom-level provenance."""
    water_rows = working.filter(
        (pl.col("recovery_status") == "eligible")
        & (pl.col("mslevel") == 2)
        & (pl.col("water_count") > 0)
    )
    if not water_rows.is_empty():
        from hrms_utils._internal import native_enumerate_water_losses

        water_parents = water_rows.get_column("smiles").drop_nulls().unique().to_list()
        water_records = native_enumerate_water_losses(water_parents)
        water_sites = [
            {
                "smiles": parent,
                "component_smiles": item[0],
                "elimination_site": list(item[1:]),
            }
            for parent, records in zip(water_parents, water_records)
            for item in records
        ]
        water_schema = {
            "smiles": pl.String,
            "component_smiles": pl.String,
            "elimination_site": pl.List(pl.Int64),
        }
        water = pl.DataFrame(water_sites, schema=water_schema)
        if not water.is_empty():
            water_products = water.get_column("component_smiles").unique()
            water = water.join(
                pl.DataFrame(
                    {
                        "component_smiles": water_products,
                        "component_formula": smiles_to_formula(water_products),
                    }
                ),
                on="component_smiles",
            )
        else:
            water = water.with_columns(
                pl.lit(None, dtype=pl.Array(pl.Int64, 12)).alias("component_formula")
            )
        matches = enumerate_mixed_water_cuts(
            water_rows, decomposed, components, water, matches
        )
        if not water.is_empty():
            water_ions = water.join(ion_modes, how="cross").with_columns(
                (pl.col("component_formula") + pl.col("hydrogen"))
                .cast(pl.Array(pl.Int32, 12))
                .alias("ion_formula")
            )
            water_matches = (
                decomposed.filter(pl.col("mslevel") == 2)
                .join(water_rows.select("row_id"), on="row_id")
                .join(water_ions, on=["smiles", "mode", "ion_formula"])
                .with_columns(
                    pl.lit("water_elimination").alias("cut_path"),
                    pl.lit(None, dtype=pl.String).alias("intermediate_smiles"),
                    pl.lit(None, dtype=pl.Int64).alias("first_bond_index"),
                    pl.lit(None, dtype=pl.Int64).alias("bond_index"),
                    pl.lit(None, dtype=pl.List(pl.Int64)).alias("bond_atom_indices"),
                    pl.lit(None, dtype=pl.List(pl.Int64)).alias(
                        "first_elimination_site"
                    ),
                )
            )
            matches = pl.concat(
                [matches, water_matches.select(matches.columns)]
            ).unique()
            if water_rows.filter(pl.col("water_count") >= 2).height:
                intermediate = (
                    water.join(
                        water_rows.filter(pl.col("water_count") >= 2)
                        .select("smiles", "target_formula")
                        .unique(),
                        on="smiles",
                    )
                    .filter(
                        (
                            pl.col("component_formula") - pl.col("target_formula")
                        ).arr.min()
                        >= 0
                    )
                    .get_column("component_smiles")
                    .unique()
                    .to_list()
                )
                repeat_records = native_enumerate_water_losses(intermediate)
                repeat = pl.DataFrame(
                    [
                        {
                            "intermediate_smiles": parent,
                            "component_smiles": item[0],
                            "elimination_site": list(item[1:]),
                        }
                        for parent, records in zip(intermediate, repeat_records)
                        for item in records
                    ],
                    schema={
                        "intermediate_smiles": pl.String,
                        "component_smiles": pl.String,
                        "elimination_site": pl.List(pl.Int64),
                    },
                )
                if not repeat.is_empty():
                    products = repeat.get_column("component_smiles").unique()
                    repeat = repeat.join(
                        pl.DataFrame(
                            {
                                "component_smiles": products,
                                "component_formula": smiles_to_formula(products),
                            }
                        ),
                        on="component_smiles",
                    )
                    repeat = (
                        water.rename(
                            {
                                "component_smiles": "intermediate_smiles",
                                "elimination_site": "first_elimination_site",
                            }
                        )
                        .select(
                            "smiles", "intermediate_smiles", "first_elimination_site"
                        )
                        .join(repeat, on="intermediate_smiles")
                        .join(ion_modes, how="cross")
                        .with_columns(
                            (pl.col("component_formula") + pl.col("hydrogen"))
                            .cast(pl.Array(pl.Int32, 12))
                            .alias("ion_formula")
                        )
                    )
                    repeat_matches = (
                        decomposed.filter(pl.col("mslevel") == 2)
                        .join(
                            water_rows.filter(pl.col("water_count") >= 2).select(
                                "row_id"
                            ),
                            on="row_id",
                        )
                        .join(repeat, on=["smiles", "mode", "ion_formula"])
                        .with_columns(
                            pl.lit("two_water_eliminations").alias("cut_path"),
                            pl.lit(None, dtype=pl.Int64).alias("first_bond_index"),
                            pl.lit(None, dtype=pl.Int64).alias("bond_index"),
                            pl.lit(None, dtype=pl.List(pl.Int64)).alias(
                                "bond_atom_indices"
                            ),
                        )
                    )
                    matches = pl.concat(
                        [matches, repeat_matches.select(matches.columns)]
                    ).unique()
    return matches


def enumerate_two_bond_matches(
    decomposed: pl.DataFrame, ion_modes: pl.DataFrame, matches: pl.DataFrame
) -> pl.DataFrame:
    """Match bounded simultaneous cuts against measured ionic compositions."""
    from hrms_utils import _internal

    if not hasattr(_internal, "native_enumerate_two_bond_cleavages"):
        raise RuntimeError(
            "Installed hrms_utils lacks native two-bond cleavage enumeration; install a compatible build"
        )
    matches = matches.with_columns(
        pl.lit(None, dtype=pl.List(pl.Int64)).alias("first_bond_atom_indices"),
        pl.lit(None, dtype=pl.List(pl.Int64)).alias("retained_atom_indices"),
    )
    targets = (
        decomposed.join(ion_modes, on="mode")
        .with_columns(
            (
                pl.col("ion_formula").cast(pl.Array(pl.Int64, 12)) - pl.col("hydrogen")
            ).alias("neutral_formula")
        )
        .filter(
            (pl.col("neutral_formula").arr.min() >= 0)
            & (pl.col("neutral_formula").arr.sum() > 0)
        )
        .select("smiles", "neutral_formula")
        .unique()
        .group_by("smiles")
        .agg(pl.col("neutral_formula").arr.to_list().alias("targets"))
    )
    if targets.is_empty():
        return matches
    records = _internal.native_enumerate_two_bond_cleavages(
        targets.select("smiles", "targets").rows()
    )
    products = pl.DataFrame(
        records,
        schema={
            "smiles": pl.String,
            "component_smiles": pl.String,
            "first_bond_index": pl.Int64,
            "first_bond_atom_indices": pl.List(pl.Int64),
            "bond_index": pl.Int64,
            "bond_atom_indices": pl.List(pl.Int64),
            "cut_path": pl.String,
            "retained_atom_indices": pl.List(pl.Int64),
        },
        orient="row",
    )
    if products.is_empty():
        return matches
    distinct_products = products.get_column("component_smiles").unique()
    products = (
        products.join(
            pl.DataFrame(
                {
                    "component_smiles": distinct_products,
                    "component_formula": smiles_to_formula(distinct_products),
                }
            ),
            on="component_smiles",
        )
        .join(ion_modes, how="cross")
        .with_columns(
            (pl.col("component_formula") + pl.col("hydrogen"))
            .cast(pl.Array(pl.Int32, 12))
            .alias("ion_formula")
        )
        .filter(pl.col("ion_formula").arr.min() >= 0)
    )
    new_matches = (
        decomposed.join(products, on=["smiles", "mode", "ion_formula"])
        .with_columns(
            pl.lit(None, dtype=pl.String).alias("intermediate_smiles"),
            pl.lit(None, dtype=pl.List(pl.Int64)).alias("elimination_site"),
            pl.lit(None, dtype=pl.List(pl.Int64)).alias("first_elimination_site"),
        )
        .select(matches.columns)
    )
    return pl.concat([matches, new_matches]).unique()


def recover(
    spectra: pl.DataFrame, tolerance: float, two_bond_cleavage: bool = False
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if "raw_charge" not in spectra.columns:
        spectra = spectra.with_columns(
            pl.lit(None, dtype=pl.String).alias("raw_charge")
        )
    parents, components = enumerate_components(spectra.get_column("smiles"))
    labels = loss_lookup(
        spectra.filter(pl.col("mslevel") == 2).get_column("raw_precursor_type")
    )
    formulas = formula_lookup(
        spectra.filter(pl.col("mslevel") == 2).get_column("molecular_formula")
    )
    working = (
        spectra.join(parents, on="smiles", how="left")
        .join(labels, on="raw_precursor_type", how="left")
        .join(formulas, on="molecular_formula", how="left")
        .with_columns(
            pl.when(pl.col("mslevel") == 2)
            .then(pl.col("loss_formula"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("loss_formula"),
            pl.when(pl.col("mslevel") == 2)
            .then(pl.col("loss_counts"))
            .otherwise(pl.lit(None, dtype=pl.Array(pl.Int64, 12)))
            .alias("loss_counts"),
        )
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
            pl.when((pl.col("mslevel") == 2) & (pl.col("label_status") == "eligible"))
            .then(
                pl.when(pl.col("label_mode") == "P")
                .then(pl.lit("[M+H]+"))
                .otherwise(pl.lit("[M-H]-"))
            )
            .otherwise(pl.col("precursor_type"))
            .alias("precursor_type"),
            (pl.col("parent_formula") - pl.col("loss_counts")).alias("target_formula"),
        )
        .with_columns(
            pl.when(pl.col("smiles").is_null() | (pl.col("smiles") == ""))
            .then(pl.lit("missing_smiles"))
            .when(
                pl.col("parent_error").is_not_null()
                | pl.col("parent_formula").is_null()
            )
            .then(pl.lit("invalid_parent"))
            .when(
                (pl.col("mslevel") >= 3)
                & (
                    pl.col("msn_precursor_mzs").is_null()
                    | (pl.col("msn_precursor_mzs").list.len() == 0)
                )
            )
            .then(pl.lit("missing_isolation_path"))
            .when((pl.col("mslevel") == 2) & (pl.col("label_status") != "eligible"))
            .then(pl.col("label_status"))
            .when((pl.col("mslevel") == 2) & (pl.col("label_mode") != pl.col("mode")))
            .then(pl.lit("unsupported_ion"))
            .when(
                (pl.col("mslevel") == 2)
                & pl.col("raw_charge").is_not_null()
                & pl.col("charge").is_null()
            )
            .then(pl.lit("unsupported_ion"))
            .when(
                (pl.col("mslevel") == 2)
                & pl.col("charge").is_not_null()
                & (
                    ((pl.col("mode") == "P") & (pl.col("charge") != 1))
                    | ((pl.col("mode") == "N") & (pl.col("charge") != -1))
                )
            )
            .then(pl.lit("unsupported_ion"))
            .when(
                (pl.col("mslevel") == 2)
                & pl.col("molecular_formula").is_not_null()
                & (
                    pl.col("metadata_formula").is_null()
                    | (pl.col("metadata_formula") != pl.col("parent_formula"))
                )
            )
            .then(pl.lit("parent_formula_mismatch"))
            .when(
                (pl.col("mslevel") == 2)
                & (
                    (pl.col("target_formula").arr.min() < 0)
                    | (pl.col("target_formula").arr.sum() == 0)
                )
            )
            .then(pl.lit("invalid_loss_formula"))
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
        "target_formula",
    )
    decomposed = decompose(eligible, "isolated_mz", tolerance)
    decomposed = decomposed.filter(
        (pl.col("mslevel") != 2)
        | (
            pl.col("ion_formula").cast(pl.Array(pl.Int64, 12))
            == pl.col("target_formula")
            + pl.when(pl.col("mode") == "P")
            .then(pl.lit([1] + [0] * 11))
            .otherwise(pl.lit([-1] + [0] * 11))
            .cast(pl.Array(pl.Int64, 12))
        )
    )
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
    ms2_indirect = enumerate_second_ms2_cuts(decomposed, components)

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
    matches = (
        pl.concat(
            [
                direct.select(columns),
                indirect.select(columns),
                ms2_indirect.select(columns),
            ],
            how="vertical",
        )
        .unique()
        .with_columns(
            pl.lit(None, dtype=pl.List(pl.Int64)).alias("elimination_site"),
            pl.lit(None, dtype=pl.List(pl.Int64)).alias("first_elimination_site"),
        )
    )
    matches = enumerate_water_matches(
        working, decomposed, ion_modes, matches, components
    )

    if two_bond_cleavage:
        matches = enumerate_two_bond_matches(decomposed, ion_modes, matches)

    provenance_columns = [
        "cut_path",
        "intermediate_smiles",
        "first_bond_index",
        "bond_index",
        "bond_atom_indices",
        "elimination_site",
        "first_elimination_site",
    ]
    if two_bond_cleavage:
        provenance_columns.extend(["first_bond_atom_indices", "retained_atom_indices"])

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
                pl.struct(provenance_columns).alias("cut_provenance"),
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
                            "elimination_site": pl.List(pl.Int64),
                            "first_elimination_site": pl.List(pl.Int64),
                            **(
                                {
                                    "first_bond_atom_indices": pl.List(pl.Int64),
                                    "retained_atom_indices": pl.List(pl.Int64),
                                }
                                if two_bond_cleavage
                                else {}
                            ),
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
