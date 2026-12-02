use pyo3::prelude::*;
use std::collections::HashMap;

fn mass_key(mass: f64) -> u64 {
    if mass == 0.0 { 0 } else { mass.to_bits() }
}

pub fn subtract_isobar_spectra(
    compound_masses: &[f64],
    compound_intensities: &[f64],
    compound_retention_time: f64,
    compound_height: f64,
    isobar_masses: &[f64],
    isobar_intensities: &[f64],
    isobar_retention_time: f64,
    isobar_height: f64,
) -> (Vec<f64>, Vec<f64>) {
    let coefficient = (-(compound_retention_time - isobar_retention_time).powi(2) * 10.0).exp()
        * isobar_height
        / compound_height;
    let mut contaminant = HashMap::with_capacity(isobar_masses.len());
    for (&mass, &intensity) in isobar_masses.iter().zip(isobar_intensities) {
        contaminant.insert(mass_key(mass), coefficient * intensity);
    }
    let mut positions = HashMap::with_capacity(compound_masses.len());
    let mut masses = Vec::new();
    let mut intensities = Vec::new();
    for (&mass, &intensity) in compound_masses.iter().zip(compound_intensities) {
        let key = mass_key(mass);
        if let Some(&position) = positions.get(&key) {
            intensities[position] = intensity;
        } else {
            positions.insert(key, masses.len());
            masses.push(mass);
            intensities.push(intensity);
        }
    }
    let mut output_masses = Vec::with_capacity(masses.len());
    let mut output_intensities = Vec::with_capacity(masses.len());
    for (mass, intensity) in masses.into_iter().zip(intensities) {
        let difference = intensity - contaminant.get(&mass_key(mass)).copied().unwrap_or(0.0);
        if difference > 0.0 {
            output_masses.push(mass);
            output_intensities.push(difference);
        }
    }
    (output_masses, output_intensities)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(native_subtract_isobar_spectra, module)?)?;
    module.add_function(wrap_pyfunction!(native_convert_spectra, module)?)?;
    module.add_function(wrap_pyfunction!(native_isobar_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(native_blank_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(native_clean_isobars, module)?)?;
    module.add_function(wrap_pyfunction!(native_subtract_blank, module)?)?;
    Ok(())
}

#[pyfunction]
fn native_subtract_isobar_spectra(
    compound_masses: Vec<f64>,
    compound_intensities: Vec<f64>,
    compound_retention_time: f64,
    compound_height: f64,
    isobar_masses: Vec<f64>,
    isobar_intensities: Vec<f64>,
    isobar_retention_time: f64,
    isobar_height: f64,
) -> (Vec<f64>, Vec<f64>) {
    subtract_isobar_spectra(
        &compound_masses,
        &compound_intensities,
        compound_retention_time,
        compound_height,
        &isobar_masses,
        &isobar_intensities,
        isobar_retention_time,
        isobar_height,
    )
}

#[pyfunction]
fn native_convert_spectra(frame: pyo3_polars::PyLazyFrame) -> pyo3_polars::PyLazyFrame {
    use polars::prelude::*;
    let masses = |column: &str, name: &str| {
        col(column)
            .str()
            .extract_all(lit(r"(\d+\.\d+)"))
            .list()
            .eval(element().cast(DataType::Float64))
            .alias(name)
    };
    let intensities = |column: &str, name: &str| {
        col(column)
            .str()
            .extract_all(lit(r"(\d+)\s|(\d+$)"))
            .list()
            .eval(
                element()
                    .str()
                    .extract(lit(r"(\d+)"), 1)
                    .cast(DataType::Float64),
            )
            .alias(name)
    };
    pyo3_polars::PyLazyFrame(
        frame
            .0
            .with_columns([
                masses("MSMS spectrum", "msms_m/z"),
                intensities("MSMS spectrum", "msms_intensity"),
                masses("MS1 isotopes", "ms1_isotopes_m/z"),
                intensities("MS1 isotopes", "ms1_isotopes_intensity"),
            ])
            .with_columns([
                (col("msms_intensity").true_div(col("msms_intensity").list().max()))
                    .alias("msms_intensity"),
            ]),
    )
}

#[pyfunction]
fn native_isobar_candidates(frame: pyo3_polars::PyLazyFrame) -> pyo3_polars::PyLazyFrame {
    use polars::prelude::*;
    let with_spectra = frame.0.clone().filter(col("msms_intensity").is_not_null());
    let candidates = with_spectra
        .clone()
        .join_builder()
        .with(with_spectra)
        .suffix("_isobar")
        .join_where(vec![
            col("nominal_mass").eq(col("nominal_mass_isobar")),
            (col("RT_(sec)") - col("RT_(sec)_isobar"))
                .abs()
                .lt_eq(lit(6i64)),
            (col("Height").true_div(col("Height_isobar"))).lt_eq(lit(3i64)),
            col("Peak ID").neq(col("Peak ID_isobar")),
        ])
        .group_by([col("Peak ID")])
        .agg([col("Peak ID_isobar").alias("isobars")]);
    pyo3_polars::PyLazyFrame(
        frame
            .0
            .left_join(candidates, col("Peak ID"), col("Peak ID")),
    )
}

#[pyfunction]
fn native_blank_candidates(
    sample: pyo3_polars::PyLazyFrame,
    blank: pyo3_polars::PyLazyFrame,
    retention_tolerance: f64,
    mass_tolerance: f64,
    height_ratio: f64,
) -> pyo3_polars::PyLazyFrame {
    use polars::prelude::*;
    pyo3_polars::PyLazyFrame(
        sample
            .0
            .join_builder()
            .with(blank.0)
            .suffix("_blank")
            .join_where(vec![
                col("RT (min)").lt(col("RT (min)_blank") + lit(retention_tolerance)),
                col("RT (min)").gt(col("RT (min)_blank") - lit(retention_tolerance)),
                (col("Precursor_mz_MSDIAL").true_div(col("Precursor_mz_MSDIAL_blank")) - lit(1.0))
                    .abs()
                    .lt_eq(lit(mass_tolerance)),
                col("Height").lt(col("Height_blank") * lit(height_ratio)),
            ]),
    )
}

fn float_list(
    column: &polars::prelude::ListChunked,
    index: usize,
) -> polars::prelude::PolarsResult<Vec<f64>> {
    use polars::prelude::*;
    let series = column
        .get_as_series(index)
        .ok_or_else(|| PolarsError::ComputeError("missing spectrum".into()))?;
    series
        .f64()?
        .iter()
        .map(|value| value.ok_or_else(|| PolarsError::ComputeError("null spectrum value".into())))
        .collect()
}

fn clean_isobars(
    mut frame: polars::prelude::DataFrame,
) -> polars::prelude::PolarsResult<polars::prelude::DataFrame> {
    use polars::prelude::*;
    let ids = frame.column("Peak ID")?.i64()?;
    let masses = frame.column("msms_m/z")?.list()?;
    let intensities = frame.column("msms_intensity")?.list()?;
    let retention_column = frame.column("RT (min)")?.cast(&DataType::Float64)?;
    let height_column = frame.column("Height")?.cast(&DataType::Float64)?;
    let retention = retention_column.f64()?;
    let heights = height_column.f64()?;
    let candidates = frame.column("isobars")?.list()?;
    let mut index = HashMap::with_capacity(frame.height());
    for (position, id) in ids.iter().enumerate() {
        let id = id.ok_or_else(|| PolarsError::ComputeError("null Peak ID".into()))?;
        if index.insert(id, position).is_some() {
            return Err(PolarsError::ComputeError("duplicate Peak ID".into()));
        }
    }
    let mut output_masses: Vec<Option<Series>> = Vec::with_capacity(frame.height());
    let mut output_intensities: Vec<Option<Series>> = Vec::with_capacity(frame.height());
    for row in 0..frame.height() {
        let Some(neighbors) = candidates.get_as_series(row) else {
            output_masses.push(None);
            output_intensities.push(None);
            continue;
        };
        let mut current_masses = float_list(masses, row)?;
        let mut current_intensities = float_list(intensities, row)?;
        let current_rt = retention
            .get(row)
            .ok_or_else(|| PolarsError::ComputeError("null retention time".into()))?;
        let current_height = heights
            .get(row)
            .ok_or_else(|| PolarsError::ComputeError("null height".into()))?;
        for neighbor in neighbors.i64()?.iter() {
            let neighbor =
                neighbor.ok_or_else(|| PolarsError::ComputeError("null isobar ID".into()))?;
            let position = *index
                .get(&neighbor)
                .ok_or_else(|| PolarsError::ComputeError("unknown isobar ID".into()))?;
            let neighbor_masses = float_list(masses, position)?;
            let neighbor_intensities = float_list(intensities, position)?;
            let neighbor_rt = retention
                .get(position)
                .ok_or_else(|| PolarsError::ComputeError("null isobar retention time".into()))?;
            let neighbor_height = heights
                .get(position)
                .ok_or_else(|| PolarsError::ComputeError("null isobar height".into()))?;
            (current_masses, current_intensities) = subtract_isobar_spectra(
                &current_masses,
                &current_intensities,
                current_rt,
                current_height,
                &neighbor_masses,
                &neighbor_intensities,
                neighbor_rt,
                neighbor_height,
            );
        }
        if current_masses.is_empty() {
            output_masses.push(None);
            output_intensities.push(None);
        } else {
            output_masses.push(Some(Series::new(PlSmallStr::EMPTY, current_masses)));
            output_intensities.push(Some(Series::new(PlSmallStr::EMPTY, current_intensities)));
        }
    }
    let data_type = DataType::List(Box::new(DataType::Float64));
    frame.with_column(
        Series::new("msms_m/z_cleaned".into(), output_masses)
            .cast(&data_type)?
            .into(),
    )?;
    frame.with_column(
        Series::new("msms_intensity_cleaned".into(), output_intensities)
            .cast(&data_type)?
            .into(),
    )?;
    Ok(frame)
}

#[pyfunction]
fn native_clean_isobars(frame: pyo3_polars::PyDataFrame) -> PyResult<pyo3_polars::PyDataFrame> {
    clean_isobars(frame.0)
        .map(pyo3_polars::PyDataFrame)
        .map_err(crate::python_errors::polars_error)
}

fn blank_subtraction(
    sample: polars::prelude::DataFrame,
    blank: polars::prelude::DataFrame,
    use_ms2: bool,
    retention_tolerance: f64,
    retention_tolerance_ms2: f64,
    mass_tolerance: f64,
    height_ratio: f64,
    ms2_tolerance: f64,
    ms2_fit: f64,
) -> polars::prelude::PolarsResult<polars::prelude::DataFrame> {
    use crate::spectral_similarity::polars_interface::{
        SimilarityKwargs, cosine_similarity_kernel,
    };
    use polars::prelude::*;
    let columns = if use_ms2 {
        vec![
            col("Peak ID"),
            col("RT (min)"),
            col("Precursor_mz_MSDIAL"),
            col("Height"),
            col("msms_m/z"),
            col("msms_intensity"),
        ]
    } else {
        vec![
            col("Peak ID"),
            col("RT (min)"),
            col("Precursor_mz_MSDIAL"),
            col("Height"),
        ]
    };
    let blank_columns: Vec<Expr> = columns.iter().skip(1).cloned().collect();
    let left = sample.clone().lazy().select(columns);
    let right = blank.lazy().select(blank_columns);
    let tolerance = if use_ms2 {
        retention_tolerance_ms2
    } else {
        retention_tolerance
    };
    let joined = native_blank_candidates(
        pyo3_polars::PyLazyFrame(left),
        pyo3_polars::PyLazyFrame(right),
        tolerance,
        mass_tolerance,
        height_ratio,
    )
    .0;
    let removed = if !use_ms2 {
        joined
            .select([col("Peak ID")])
            .collect_with_engine(Engine::Streaming)?
            .unwrap_single()
    } else {
        let missing = col("msms_m/z")
            .is_null()
            .or(col("msms_m/z_blank").is_null());
        let strict = joined
            .clone()
            .filter(missing.clone())
            .filter(
                col("RT (min)")
                    .lt(col("RT (min)_blank") + lit(retention_tolerance))
                    .and(col("RT (min)").gt(col("RT (min)_blank") - lit(retention_tolerance))),
            )
            .select([col("Peak ID")])
            .collect_with_engine(Engine::Streaming)?
            .unwrap_single();
        let mut spectra = joined
            .filter(missing.not())
            .collect_with_engine(Engine::Streaming)?
            .unwrap_single();
        let struct_frame = spectra
            .clone()
            .lazy()
            .select([as_struct(vec![
                col("msms_intensity").alias("intensities1"),
                col("msms_m/z").alias("mz1"),
                col("msms_intensity_blank").alias("intensities2"),
                col("msms_m/z_blank").alias("mz2"),
                col("Precursor_mz_MSDIAL").alias("precursor_mz1"),
                col("Precursor_mz_MSDIAL_blank").alias("precursor_mz2"),
            ])
            .alias("spectra")])
            .collect()?;
        let kwargs = SimilarityKwargs {
            ms2_tolerance_in_ppm: Some(ms2_tolerance),
            clean_spectra_first: Some(true),
            noise_threshold: Some(0.001),
            ignore_precursor: Some(true),
            intensity_power: Some(0.5),
            mass_power: Some(0.0),
            ..Default::default()
        };
        let similarity = cosine_similarity_kernel(
            &[struct_frame
                .column("spectra")?
                .as_materialized_series()
                .clone()],
            kwargs,
        )?;
        let mut similarity = similarity;
        similarity.rename("_similarity".into());
        spectra.with_column(similarity.into())?;
        let matching = spectra
            .lazy()
            .filter(col("_similarity").gt_eq(lit(ms2_fit)))
            .select([col("Peak ID")])
            .collect()?;
        strict.vstack(&matching)?
    };
    sample
        .lazy()
        .join(
            removed.lazy(),
            [col("Peak ID")],
            [col("Peak ID")],
            JoinArgs { maintain_order: MaintainOrderJoin::Left, ..JoinArgs::new(JoinType::Anti) },
        )?
        .collect()
}

#[pyfunction]
fn native_subtract_blank(
    sample: pyo3_polars::PyDataFrame,
    blank: pyo3_polars::PyDataFrame,
    use_ms2: bool,
    retention_tolerance: f64,
    retention_tolerance_ms2: f64,
    mass_tolerance: f64,
    height_ratio: f64,
    ms2_tolerance: f64,
    ms2_fit: f64,
) -> PyResult<pyo3_polars::PyDataFrame> {
    blank_subtraction(
        sample.0,
        blank.0,
        use_ms2,
        retention_tolerance,
        retention_tolerance_ms2,
        mass_tolerance,
        height_ratio,
        ms2_tolerance,
        ms2_fit,
    )
    .map(pyo3_polars::PyDataFrame)
    .map_err(crate::python_errors::polars_error)
}
