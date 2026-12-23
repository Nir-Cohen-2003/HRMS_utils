use polars::prelude::*;
use polars_plan::prelude::{FunctionExpr, FunctionFlags, FunctionOptions};

// The plugin interface expects Python pickle bytes. These protocol 2 values are
// deliberately restricted to the scalar kwargs accepted by these two plugins.
enum KeywordValue<'a> {
    Float(f64),
    String(&'a str),
    Boolean(bool),
}

fn pickle_string(output: &mut Vec<u8>, value: &str) {
    output.push(b'X');
    output.extend_from_slice(&(value.len() as u32).to_le_bytes());
    output.extend_from_slice(value.as_bytes());
}

fn pickle_keywords(values: &[(&str, KeywordValue<'_>)]) -> Vec<u8> {
    let mut output = vec![0x80, 2, b'}', b'('];
    for (key, value) in values {
        pickle_string(&mut output, key);
        match value {
            KeywordValue::Float(value) => {
                output.push(b'G');
                output.extend_from_slice(&value.to_be_bytes());
            }
            KeywordValue::String(value) => pickle_string(&mut output, value),
            KeywordValue::Boolean(value) => output.push(if *value { 0x88 } else { 0x89 }),
        }
    }
    output.extend_from_slice(&[b'u', b'.']);
    output
}

pub fn plugin_expression(
    input: Vec<Expr>,
    library_path: &str,
    function_name: &str,
    kwargs: Vec<u8>,
) -> Expr {
    let mut flags = FunctionFlags::default();
    flags.set_elementwise();
    Expr::Function {
        input,
        function: FunctionExpr::FfiPlugin {
            flags: FunctionOptions {
                flags,
                ..Default::default()
            },
            lib: library_path.into(),
            symbol: function_name.into(),
            kwargs: kwargs.into(),
            is_deterministic: true,
        },
    }
}

pub fn annotate_spectra(
    frame: LazyFrame,
    raw_fragment_tolerance_ppm: f64,
    normalized_fragment_tolerance_ppm: f64,
    library_path: &str,
) -> PolarsResult<LazyFrame> {
    let normalized_intensity = col("raw_spectrum_intensity")
        .true_div(col("raw_spectrum_intensity").list().sum())
        .alias("raw_spectrum_intensity");
    let input = as_struct(vec![
        col("precursor_formula_array").alias("precursor_formula"),
        col("raw_spectrum_mz").alias("mz"),
        col("raw_spectrum_intensity").alias("intensities"),
    ]);
    let kwargs = pickle_keywords(&[
        (
            "raw_fragment_tolerance_ppm",
            KeywordValue::Float(raw_fragment_tolerance_ppm),
        ),
        (
            "normalized_fragment_tolerance_ppm",
            KeywordValue::Float(normalized_fragment_tolerance_ppm),
        ),
        ("min_dbe", KeywordValue::Float(-0.5)),
        ("max_dbe", KeywordValue::Float(40.0)),
        ("dbe_mode", KeywordValue::String("half_integer")),
        ("water_absorption", KeywordValue::Boolean(true)),
    ]);
    let plugin = if library_path.is_empty() {
        input.map(
            move |column| {
                let kwargs = crate::mass_decomposition::common::CleanAndNormalizeSpectrumKwargs {
                    raw_fragment_tolerance_ppm: Some(raw_fragment_tolerance_ppm),
                    raw_fragment_tolerance_da: None,
                    normalized_fragment_tolerance_ppm: Some(normalized_fragment_tolerance_ppm),
                    normalized_fragment_tolerance_da: None,
                    min_dbe: -0.5,
                    max_dbe: 40.0,
                    dbe_mode: "half_integer".to_owned(),
                    water_absorption: true,
                };
                Ok(crate::mass_decomposition::polars_interface::spectrum_decomposition_normalized_kernel(
                    &[column.as_materialized_series().clone()], kwargs,
                )?.into())
            },
            |_, field| crate::mass_decomposition::polars_interface::spectrum_decomposition_normalized_output(&[field.clone()]),
        )
    } else {
        plugin_expression(vec![input], library_path, "spectrum_decomposition_normalized", kwargs)
    }.alias("cleaned_normalized_spectra");
    let fields = [
        ("normalized_masses", "cleaned_normalized_mz"),
        ("intensities", "cleaned_normalized_intensity"),
        ("formulas", "cleaned_fragment_formulas"),
        ("formulas_str", "cleaned_fragment_formulas_str"),
        ("errors_ppm", "cleaned_fragment_errors_ppm"),
    ];
    let expressions: Vec<Expr> = fields
        .iter()
        .map(|(field, name)| {
            col("cleaned_normalized_spectra")
                .struct_()
                .field_by_name(field)
                .alias(*name)
        })
        .collect();
    Ok(frame
        .with_column(normalized_intensity)
        .with_column(plugin)
        .with_columns(expressions)
        .drop(cols(["cleaned_normalized_spectra"]))
        .with_column(
            col("cleaned_normalized_intensity")
                .list()
                .sum()
                .true_div(col("raw_spectrum_intensity").list().sum())
                .alias("explained_intensity"),
        ))
}

pub fn add_precursor_type_indicators(frame: LazyFrame) -> PolarsResult<LazyFrame> {
    let patterns = [
        ("Isotope", "i"),
        ("Cation", "Cat"),
        ("Multimer", "[0-9]M"),
        ("MultiCharge", "][0-9]"),
        (
            "Fragment",
            r"-\d*((H(\d+|[A-Z]|[a-z]))|([A-G]|[I-Z])[a-z]?\d*)(([A-Z][a-z]?\d*))*",
        ),
    ];
    let indicators: Vec<Expr> = patterns
        .iter()
        .map(|(name, pattern)| {
            col("precursor_type")
                .str()
                .contains(lit(*pattern), true)
                .alias(*name)
        })
        .collect();
    let dirty = col("Isotope")
        .or(col("Cation"))
        .or(col("Multimer"))
        .or(col("MultiCharge"))
        .or(col("Fragment"))
        .or(col("precursor_type").str().contains(lit("M"), true).not());
    Ok(frame
        .with_columns(indicators)
        .with_column(dirty.not().alias("clean_precursor")))
}

pub fn add_molecular_ion_info(frame: LazyFrame, tolerance_ppm: f64) -> PolarsResult<LazyFrame> {
    let close = col("cleaned_normalized_mz").list().last().is_close(
        col("precursor_mz"),
        200.0 * tolerance_ppm * 1e-6,
        tolerance_ppm * 1e-6,
        false,
    );
    Ok(frame.with_column(
        when(close)
            .then(col("cleaned_normalized_intensity").list().last())
            .otherwise(lit(NULL))
            .alias("molecular_ion_intensity"),
    ))
}

pub fn add_spectral_information_score(
    frame: LazyFrame,
    library_path: &str,
) -> PolarsResult<LazyFrame> {
    let input = as_struct(vec![
        col("precursor_formula_array").alias("precursor_formula"),
        col("cleaned_fragment_formulas").alias("fragment_formulas"),
    ])
    .alias("spectra_for_spectral_info");
    let score = |ignore_hydrogens: bool, name: &str| {
        (if library_path.is_empty() {
            col("spectra_for_spectral_info").map(
                move |column| {
                    let kwargs = crate::spectral_information::polars_interface::SpectralInfoKwargs {
                        distance_metric: "l2".to_owned(),
                        ignore_hydrogens,
                    };
                    Ok(crate::spectral_information::polars_interface::tree_spectral_info_score_kernel(
                        &[column.as_materialized_series().clone()], kwargs,
                    )?.into())
                },
                |_, field| Ok(Field::new(field.name().clone(), DataType::Float64)),
            )
        } else {
            plugin_expression(
                vec![col("spectra_for_spectral_info")], library_path, "tree_spectral_info_score",
                pickle_keywords(&[("distance_metric", KeywordValue::String("l2")),
                    ("ignore_hydrogens", KeywordValue::Boolean(ignore_hydrogens))]),
            )
        })
        .alias(name)
    };
    Ok(frame.with_column(input).with_columns([
        score(true, "spectral_information_score"),
        score(false, "spectral_information_score_with_hydrogens"),
    ]))
}

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::PyLazyFrame;

#[cfg(feature = "python")]
#[pyfunction]
fn native_annotate_spectra(
    frame: PyLazyFrame,
    raw_fragment_tolerance_ppm: f64,
    normalized_fragment_tolerance_ppm: f64,
    library_path: &str,
) -> PyResult<PyLazyFrame> {
    annotate_spectra(
        frame.0,
        raw_fragment_tolerance_ppm,
        normalized_fragment_tolerance_ppm,
        library_path,
    )
    .map(PyLazyFrame)
    .map_err(crate::python_errors::polars_error)
}
#[cfg(feature = "python")]
#[pyfunction]
fn native_add_precursor_type_indicators(frame: PyLazyFrame) -> PyResult<PyLazyFrame> {
    add_precursor_type_indicators(frame.0)
        .map(PyLazyFrame)
        .map_err(crate::python_errors::polars_error)
}
#[cfg(feature = "python")]
#[pyfunction]
fn native_add_molecular_ion_info(frame: PyLazyFrame, tolerance_ppm: f64) -> PyResult<PyLazyFrame> {
    add_molecular_ion_info(frame.0, tolerance_ppm)
        .map(PyLazyFrame)
        .map_err(crate::python_errors::polars_error)
}
#[cfg(feature = "python")]
#[pyfunction]
fn native_add_spectral_information_score(
    frame: PyLazyFrame,
    library_path: &str,
) -> PyResult<PyLazyFrame> {
    add_spectral_information_score(frame.0, library_path)
        .map(PyLazyFrame)
        .map_err(crate::python_errors::polars_error)
}

#[cfg(feature = "python")]
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(native_annotate_spectra, module)?)?;
    module.add_function(wrap_pyfunction!(
        native_add_precursor_type_indicators,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(native_add_molecular_ion_info, module)?)?;
    module.add_function(wrap_pyfunction!(
        native_add_spectral_information_score,
        module
    )?)?;
    Ok(())
}
