use polars::prelude::*;

const OUTPUT_COLUMNS: &[&str] = &[
    "name",
    "instrument_type",
    "instrument",
    "ionization",
    "ion_mode",
    "mslevel",
    "is_recovered_ms2",
    "collision_energy_NCE",
    "collision_energy_ev",
    "collision_energy_list",
    "multiple_collision_energies",
    "collision_energy_mean",
    "cas",
    "inchikey",
    "base_inchikey",
    "smiles",
    "inchi",
    "is_orbitrap",
    "is_TOF",
    "is_ESI",
    "is_LC",
    "precursor_type",
    "precursor_mz",
    "molecular_formula",
    "molecular_formula_array",
    "precursor_formula_array",
    "clean_precursor",
    "exact_mass",
    "raw_spectrum_mz",
    "raw_spectrum_intensity",
    "cleaned_normalized_mz",
    "cleaned_normalized_intensity",
    "cleaned_fragment_formulas",
    "cleaned_fragment_formulas_str",
    "cleaned_fragment_errors_ppm",
    "explained_intensity",
    "molecular_ion_intensity",
    "spectral_information_score",
    "spectral_information_score_with_hydrogens",
    "source_file",
    "source_row_id",
    "spectype",
    "collision_energy_raw",
    "nist_id",
    "db_id",
    "usi",
    "feature_id",
    "fragmentation_method",
    "rt_seconds",
    "precursor_intensity",
    "pubchem_cid",
    "ccs",
    "charge",
    "adduct",
    "precursor_im",
    "sample_inlet",
    "column_type",
    "spectral_entropy",
    "num_explained_peaks",
    "explained_intensity_raw",
    "enamine_catalog_id",
    "iupac_name",
    "adduct_formula",
    "original_mslevel",
    "loss_formula",
    "parent_inchikey",
    "parent_smiles",
    "parent_name",
    "final_energies",
    "raw_precursor_type",
    "isolated_mz",
    "cut_provenance",
    "comparison_status",
    "candidate_mismatch",
    "spectrum_mismatch",
    "best_reference_source",
    "best_reference_source_row_id",
    "best_comparable_reference_id",
    "reference_count",
    "scored_count",
    "comparable_count",
    "best_score",
    "best_reference_id",
    "best_comparable_score",
];

pub fn select_output_columns(mut frame: LazyFrame) -> PolarsResult<LazyFrame> {
    if !frame.collect_schema()?.contains("is_recovered_ms2") {
        frame = frame.with_column(lit(NULL).cast(DataType::Boolean).alias("is_recovered_ms2"));
    }
    let schema = frame.collect_schema()?;
    let mut expressions: Vec<Expr> = OUTPUT_COLUMNS
        .iter()
        .filter(|name| schema.contains(name))
        .map(|name| col(*name))
        .collect();
    expressions.extend(
        schema
            .iter_names()
            .filter(|name| name.starts_with("msn_"))
            .map(|name| col(name.as_str())),
    );
    Ok(frame.select(expressions))
}

pub fn filter_invalid_entries(frame: LazyFrame) -> PolarsResult<LazyFrame> {
    let present = |name: &str| col(name).is_not_null().and(col(name).neq(lit("")));
    Ok(frame.filter(
        present("inchikey")
            .or(present("smiles"))
            .or(present("inchi")),
    ))
}

pub fn add_base_inchikey(mut frame: LazyFrame) -> PolarsResult<LazyFrame> {
    if frame.collect_schema()?.contains("base_inchikey") {
        return Ok(frame);
    }
    Ok(frame.with_column(
        col("inchikey")
            .str()
            .split(lit("-"))
            .list()
            .get(lit(0), false)
            .alias("base_inchikey"),
    ))
}

pub fn normalize_ion_mode(mut frame: LazyFrame) -> PolarsResult<LazyFrame> {
    if !frame.collect_schema()?.contains("ion_mode") {
        return Ok(frame);
    }
    let upper = col("ion_mode").str().to_uppercase();
    Ok(frame.with_column(
        when(
            upper
                .clone()
                .eq(lit("P"))
                .or(upper.clone().eq(lit("POSITIVE"))),
        )
        .then(lit("P"))
        .when(upper.clone().eq(lit("N")).or(upper.eq(lit("NEGATIVE"))))
        .then(lit("N"))
        .otherwise(lit(NULL))
        .alias("ion_mode"),
    ))
}

pub fn normalize_precursor_type_strings(frame: LazyFrame) -> PolarsResult<LazyFrame> {
    let cleaned = col("precursor_type")
        .str()
        .strip_chars(lit(NULL))
        .str()
        .replace_all(lit(r"\s+"), lit(""), false)
        .str()
        .replace_all(lit("[−–—]"), lit("-"), false);
    Ok(frame.with_column(
        when(col("precursor_type").is_not_null())
            .then(cleaned)
            .otherwise(lit(NULL))
            .alias("precursor_type"),
    ))
}

fn contains(name: &str, pattern: &str) -> Expr {
    col(name)
        .str()
        .contains(lit(pattern), true)
        .fill_null(lit(false))
}

pub fn annotate_and_filter_metadata(mut frame: LazyFrame) -> PolarsResult<LazyFrame> {
    let schema = frame.collect_schema()?;
    let columns = [
        "instrument",
        "instrument_type",
        "ionization",
        "sample_inlet",
    ];
    let mut qq = lit(false);
    let mut lc = lit(false);
    let mut orbitrap = lit(false);
    let mut tof = lit(false);
    let mut esi = lit(false);
    for name in columns.into_iter().filter(|name| schema.contains(name)) {
        qq = qq.or(contains(name, "(?i)QQ"));
        lc = lc.or(contains(name, "(?i)LC|HPLC"));
        orbitrap = orbitrap
            .or(contains(name, "(?i)orbi(?:trap)?|HCD"))
            .or(contains(name, "(?i)thermo"))
            .or(contains(name, "(?i)FT")
                .and(contains(name, "(?i)ICR").not())
                .and(contains(name, "(?i)TOF").not()));
        tof = tof.or(contains(name, "(?i)TOF"));
        esi = esi.or(contains(name, "(?i)ESI|LC"));
    }
    Ok(frame.filter(qq.not()).with_columns([
        lc.alias("is_LC"),
        orbitrap.alias("is_orbitrap"),
        tof.alias("is_TOF"),
        esi.alias("is_ESI"),
    ]))
}

pub fn fill_missing_mslevel(mut frame: LazyFrame) -> PolarsResult<LazyFrame> {
    let value = lit(2i64);
    let expression = if frame.collect_schema()?.contains("mslevel") {
        when(col("mslevel").is_null())
            .then(value)
            .otherwise(col("mslevel"))
    } else {
        value
    };
    Ok(frame.with_column(expression.alias("mslevel")))
}

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::PyLazyFrame;

#[cfg(feature = "python")]
macro_rules! metadata_binding {
    ($binding:ident, $implementation:ident) => {
        #[pyfunction]
        fn $binding(frame: PyLazyFrame) -> PyResult<PyLazyFrame> {
            $implementation(frame.0)
                .map(PyLazyFrame)
                .map_err(crate::python_errors::polars_error)
        }
    };
}
#[cfg(feature = "python")]
metadata_binding!(native_select_output_columns, select_output_columns);
#[cfg(feature = "python")]
metadata_binding!(native_filter_invalid_entries, filter_invalid_entries);
#[cfg(feature = "python")]
metadata_binding!(native_add_base_inchikey, add_base_inchikey);
#[cfg(feature = "python")]
metadata_binding!(native_normalize_ion_mode, normalize_ion_mode);
#[cfg(feature = "python")]
metadata_binding!(
    native_normalize_precursor_type_strings,
    normalize_precursor_type_strings
);
#[cfg(feature = "python")]
metadata_binding!(
    native_annotate_and_filter_metadata,
    annotate_and_filter_metadata
);
#[cfg(feature = "python")]
metadata_binding!(native_fill_missing_mslevel, fill_missing_mslevel);

#[cfg(feature = "python")]
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(native_select_output_columns, module)?)?;
    module.add_function(wrap_pyfunction!(native_filter_invalid_entries, module)?)?;
    module.add_function(wrap_pyfunction!(native_add_base_inchikey, module)?)?;
    module.add_function(wrap_pyfunction!(native_normalize_ion_mode, module)?)?;
    module.add_function(wrap_pyfunction!(
        native_normalize_precursor_type_strings,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        native_annotate_and_filter_metadata,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(native_fill_missing_mslevel, module)?)?;
    Ok(())
}
