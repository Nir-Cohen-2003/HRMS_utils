pub mod cli;
pub mod collision_energy;
pub mod formula;
pub mod noise;
pub mod recovery;
pub mod report;
pub mod validation;
pub mod workflow;

pub mod annotation;
pub(crate) mod deduplication;
pub mod enrichment;
pub mod identifiers;
pub mod inference;
pub mod metadata;
pub mod staging;
pub mod standardization;

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::PyLazyFrame;

#[cfg(feature = "python")]
fn py_error(error: polars::prelude::PolarsError) -> PyErr {
    crate::python_errors::polars_error(error)
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_normalize_library_plan(frame: PyLazyFrame, library_path: &str) -> PyResult<PyLazyFrame> {
    let frame = metadata::add_base_inchikey(frame.0).map_err(py_error)?;
    let frame = metadata::normalize_ion_mode(frame).map_err(py_error)?;
    let frame = metadata::normalize_precursor_type_strings(frame).map_err(py_error)?;
    let frame = metadata::annotate_and_filter_metadata(frame).map_err(py_error)?;
    let frame =
        collision_energy::extract_collision_energy(frame, library_path).map_err(py_error)?;
    let frame = metadata::fill_missing_mslevel(frame).map_err(py_error)?;
    Ok(PyLazyFrame(
        noise::remove_electronic_noise(frame, library_path).map_err(py_error)?,
    ))
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_extract_collision_energy(
    frame: PyLazyFrame,
    library_path: &str,
) -> PyResult<PyLazyFrame> {
    Ok(PyLazyFrame(
        collision_energy::extract_collision_energy(frame.0, library_path).map_err(py_error)?,
    ))
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_remove_electronic_noise(frame: PyLazyFrame, library_path: &str) -> PyResult<PyLazyFrame> {
    Ok(PyLazyFrame(
        noise::remove_electronic_noise(frame.0, library_path).map_err(py_error)?,
    ))
}

#[cfg(feature = "python")]
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(workflow::native_prepare_library, module)?)?;
    cli::register(module)?;
    module.add_function(wrap_pyfunction!(native_normalize_library_plan, module)?)?;
    module.add_function(wrap_pyfunction!(native_process_library_batch, module)?)?;
    module.add_function(wrap_pyfunction!(native_annotate_library_plan, module)?)?;
    module.add_function(wrap_pyfunction!(native_extract_collision_energy, module)?)?;
    module.add_function(wrap_pyfunction!(native_remove_electronic_noise, module)?)?;
    Ok(())
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_annotate_library_plan(
    frame: PyLazyFrame,
    raw_ppm: f64,
    normalized_ppm: f64,
    molecular_ppm: f64,
    library_path: &str,
) -> PyResult<PyLazyFrame> {
    let frame = annotation::annotate_spectra(frame.0, raw_ppm, normalized_ppm, library_path)
        .map_err(py_error)?;
    let frame = annotation::add_precursor_type_indicators(frame).map_err(py_error)?;
    let frame = annotation::add_molecular_ion_info(frame, molecular_ppm).map_err(py_error)?;
    let frame =
        annotation::add_spectral_information_score(frame, library_path).map_err(py_error)?;
    Ok(PyLazyFrame(frame))
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_process_library_batch(
    data: pyo3_polars::PyDataFrame,
    raw_ppm: f64,
    normalized_ppm: f64,
    molecular_ppm: f64,
    minimum_explained_intensity: Option<f64>,
    library_path: &str,
    negative_decoding: Vec<(String, String)>,
    positive_decoding: Vec<(String, String)>,
) -> PyResult<(pyo3_polars::PyDataFrame, usize, usize, Option<usize>)> {
    use polars::prelude::*;
    let (data, filled, inferred) = inference::native_infer_formulas(data, molecular_ppm)?;
    let plan = formula::native_compute_precursor_formula(
        PyLazyFrame(data.0.lazy()),
        library_path,
        negative_decoding,
        positive_decoding,
    )?;
    let data = plan.0.collect().map_err(py_error)?;
    let data = annotation::add_precursor_type_indicators(data.lazy())
        .map_err(py_error)?
        .collect()
        .map_err(py_error)?;
    let data = annotation::annotate_spectra(data.lazy(), raw_ppm, normalized_ppm, library_path)
        .map_err(py_error)?
        .collect()
        .map_err(py_error)?;
    let data = annotation::add_molecular_ion_info(data.lazy(), molecular_ppm)
        .map_err(py_error)?
        .collect()
        .map_err(py_error)?;
    let data = annotation::add_spectral_information_score(data.lazy(), library_path)
        .map_err(py_error)?
        .collect()
        .map_err(py_error)?;
    let initial_height = data.height();
    let mut plan = data.lazy();
    let dropped = if let Some(minimum) = minimum_explained_intensity {
        plan = plan.filter(col("explained_intensity").gt_eq(lit(minimum)));
        let count = plan.clone().select([len()]).collect().map_err(py_error)?;
        let retained = count
            .column("len")
            .map_err(py_error)?
            .u32()
            .map_err(py_error)?
            .get(0)
            .unwrap_or(0) as usize;
        Some(initial_height - retained)
    } else {
        None
    };
    let result = metadata::select_output_columns(plan)
        .map_err(py_error)?
        .collect()
        .map_err(py_error)?;
    Ok((pyo3_polars::PyDataFrame(result), filled, inferred, dropped))
}
