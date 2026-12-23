use super::ionization::{clean_ion_spectrum, IonPolarity};
#[cfg(feature = "python")]
use super::ionization::decompose_ion;
#[cfg(feature = "python")]
use super::isotope_count_error::{
    clamp_carbon_tolerance, clamp_count_margins, deduce_isotopic_pattern_with_centers,
    validate_count_errors, TARGET_ELEMENTS,
};
use crate::mass_decomposition::algorithms::{
    MassDecomposer, SpectrumDecomposer,
};
#[cfg(feature = "python")]
use crate::mass_decomposition::algorithms::deduce_isotopic_pattern_inner;
#[cfg(feature = "python")]
use crate::mass_decomposition::common::{
    default_max_bounds, default_min_bounds, DecompositionKwargs, DecompositionParams,
    DeduceIsotopicPatternKwargs, IsotopicPatternParams, ELEMENT_SYMBOLS,
};
use crate::mass_decomposition::common::{
    formula_to_string, CleanAndNormalizeSpectrumKwargs,
    CleanedAndNormalizedSpectrumResult,
    SpectrumDecompositionParams,
    NUM_ELEMENTS,
};
use itertools::Itertools;
use polars::datatypes::DataType;
use polars::prelude::*;
use polars::series::Series;
use polars_arrow::array::Int32Array;
#[cfg(feature = "python")]
use polars_arrow::array::PrimitiveArray;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use rayon::prelude::*;
#[cfg(feature = "python")]
use std::collections::HashMap;
#[cfg(feature = "python")]
use std::sync::Arc; // Add to Cargo.toml if not present

fn decode_polarities(inputs: &[Series], len: usize) -> PolarsResult<Vec<IonPolarity>> {
    if inputs.len() == 1 { return Ok(vec![IonPolarity::Neutral; len]); }
    let values = inputs[1].str()?;
    if values.len() != 1 && values.len() != len {
        return Err(PolarsError::ComputeError("polarity length must be one or match the input length".into()));
    }
    let mut decoded = Vec::with_capacity(values.len());
    for value in values.iter() {
        decoded.push(match value {
            Some("positive") => IonPolarity::Positive,
            Some("negative") => IonPolarity::Negative,
            _ => return Err(PolarsError::ComputeError("polarity must be non-null and either positive or negative".into())),
        });
    }
    if decoded.len() == 1 { Ok(vec![decoded[0]; len]) } else { Ok(decoded) }
}

#[cfg(feature = "python")]
fn mass_decomposition_output(_fields: &[Field]) -> PolarsResult<Field> {
    let formula_field = Field::new(
        "formulas".into(),
        DataType::List(Box::new(DataType::Array(
            Box::new(DataType::Int32),
            NUM_ELEMENTS,
        ))),
    );
    let formula_str_field = Field::new(
        "formulas_str".into(),
        DataType::List(Box::new(DataType::String)),
    );
    let error_field = Field::new(
        "errors_ppm".into(),
        DataType::List(Box::new(DataType::Float64)),
    );
    let v = vec![formula_field, formula_str_field, error_field];
    Ok(Field::new("mass_decomposition".into(), DataType::Struct(v)))
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=mass_decomposition_output)]
fn mass_decomposition(inputs: &[Series], kwargs: DecompositionKwargs) -> PolarsResult<Series> {
    let mass_series = inputs[0].rechunk();
    let masses = mass_series.f64()?;
    if masses.null_count() != 0 {
        return Err(PolarsError::ComputeError("mass values must be non-null".into()));
    }
    let len = masses.len();
    let polarities = decode_polarities(inputs, len)?;
    let min_bounds: [i32; NUM_ELEMENTS] = kwargs.min_bounds.unwrap();
    let max_bounds: [i32; NUM_ELEMENTS] = kwargs.max_bounds.unwrap();

    let decomposer = Arc::new(
        MassDecomposer::new(min_bounds, max_bounds)
            .map_err(|e| polars::prelude::PolarsError::ComputeError(e.to_string().into()))?,
    );

    let allow_half_integer = kwargs.dbe_mode == "half_integer";

    let mass_tolerance = kwargs
        .to_mass_tolerance()
        .map_err(|e| polars::prelude::PolarsError::ComputeError(e.to_string().into()))?;
    let params = Arc::new(DecompositionParams {
        tolerance_ppm: mass_tolerance.to_ppm(200.0),
        min_dbe: kwargs.min_dbe,
        max_dbe: kwargs.max_dbe,
        allow_half_integer,
    });

    // Get contiguous slice and process in parallel
    let masses_slice = masses.cont_slice().expect("masses should be contiguous");

    let mut indexed_results: Vec<(usize, Vec<[i32; NUM_ELEMENTS]>, Vec<f64>)> = masses_slice
        .par_iter()
        .enumerate()
        .map(|(idx, &mass)| {
            let (formulas, errors) = decompose_ion(&decomposer, mass, &params, polarities[idx]);
            (idx, formulas, errors)
        })
        .collect();

    // Sort by index to restore original order
    indexed_results.sort_unstable_by_key(|(idx, _, _)| *idx);

    // Build Series once after collecting all results
    let mut formulas_series_vec = Vec::with_capacity(len);
    let mut formulas_str_series_vec = Vec::with_capacity(len);
    let mut errors_series_vec = Vec::with_capacity(len);

    for (_idx, formulas, errors_ppm) in indexed_results {
        let formulas_vec: Vec<Option<Series>> = formulas
            .iter()
            .map(|formula| {
                let arr = Int32Array::from_slice(formula);
                let arr_boxed = Box::new(arr) as Box<dyn polars_arrow::array::Array>;
                Some(Series::try_from((PlSmallStr::EMPTY, arr_boxed)).unwrap())
            })
            .collect();

        let formulas_series = Series::new(PlSmallStr::from_static("formulas"), formulas_vec)
            .cast(&DataType::Array(Box::new(DataType::Int32), NUM_ELEMENTS))
            .unwrap();

        let formulas_str: Vec<String> = formulas.iter().map(|f| formula_to_string(f)).collect();

        formulas_series_vec.push(formulas_series);
        formulas_str_series_vec.push(Series::new("formulas_str".into(), formulas_str));
        errors_series_vec.push(Series::new("errors_ppm".into(), errors_ppm));
    }

    let out = StructChunked::from_series(
        "mass_decomposition".into(),
        len,
        [
            &Series::new("formulas".into(), formulas_series_vec),
            &Series::new("formulas_str".into(), formulas_str_series_vec),
            &Series::new("errors_ppm".into(), errors_series_vec),
        ]
        .iter()
        .copied(),
    )?;

    Ok(out.into_series())
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=mass_decomposition_output)]
fn mass_decomposition_with_bounds(
    inputs: &[Series],
    kwargs: DecompositionKwargs,
) -> PolarsResult<Series> {
    let input_series = &inputs[0];
    let input_struct = input_series.struct_()?;
    let num_rows = input_struct.len();
    let polarities = decode_polarities(inputs, num_rows)?;

    let mass_series = input_struct.field_by_name("mass")?;
    let min_bounds_series = input_struct.field_by_name("min_bounds")?;
    let max_bounds_series = input_struct.field_by_name("max_bounds")?;

    let masses_chunked = mass_series.rechunk();
    let min_bounds_chunked = min_bounds_series.rechunk();
    let max_bounds_chunked = max_bounds_series.rechunk();

    let masses_ca: &ChunkedArray<Float64Type> = masses_chunked.f64()?;
    let min_bounds_arrays: &ChunkedArray<FixedSizeListType> = min_bounds_chunked.array()?;
    let max_bounds_arrays: &ChunkedArray<FixedSizeListType> = max_bounds_chunked.array()?;

    let allow_half_integer = kwargs.dbe_mode == "half_integer";

    // Extract all data in parallel
    let bounds_data: Vec<_> = (0..num_rows)
        .into_par_iter()
        .map(|idx| {
            let mass = masses_ca.get(idx).unwrap();
            let min_bounds_arr = min_bounds_arrays.get(idx).unwrap();
            let max_bounds_arr = max_bounds_arrays.get(idx).unwrap();

            // Zero-copy slice access
            let min_bounds_values = min_bounds_arr
                .as_any()
                .downcast_ref::<PrimitiveArray<i32>>()
                .expect("min_bounds should be i32 array")
                .values();

            let max_bounds_values = max_bounds_arr
                .as_any()
                .downcast_ref::<PrimitiveArray<i32>>()
                .expect("max_bounds should be i32 array")
                .values();

            let mut min_bounds: [i32; NUM_ELEMENTS] = [0; NUM_ELEMENTS];
            let mut max_bounds: [i32; NUM_ELEMENTS] = [0; NUM_ELEMENTS];
            min_bounds.copy_from_slice(min_bounds_values);
            max_bounds.copy_from_slice(max_bounds_values);

            (idx, mass, (min_bounds, max_bounds))
        })
        .collect();

    // Group by bounds
    let mut bounds_to_data: HashMap<([i32; NUM_ELEMENTS], [i32; NUM_ELEMENTS]), Vec<(usize, f64)>> =
        HashMap::new();

    for (idx, mass, bounds) in bounds_data {
        bounds_to_data
            .entry(bounds)
            .or_insert_with(Vec::new)
            .push((idx, mass));
    }

    let mass_tolerance = kwargs
        .to_mass_tolerance()
        .map_err(|e| polars::prelude::PolarsError::ComputeError(e.to_string().into()))?;
    let params = Arc::new(DecompositionParams {
        tolerance_ppm: mass_tolerance.to_ppm(200.0),
        min_dbe: kwargs.min_dbe,
        max_dbe: kwargs.max_dbe,
        allow_half_integer,
    });

    // Process each unique bounds set in parallel
    let results_by_bounds: Vec<_> = bounds_to_data
        .into_par_iter()
        .flat_map(|((min_bounds, max_bounds), data)| {
            if (0..NUM_ELEMENTS).any(|index| min_bounds[index] > max_bounds[index]) {
                return data.into_par_iter()
                    .map(|(idx, _mass)| (idx, Vec::new(), Vec::new()))
                    .collect::<Vec<_>>();
            }
            // The precomputed cache always contains the 'ALL' preset, so construction
            // can only fail if the element set is genuinely unsupported. The
            // fail-fast style is preserved with a clear message.
            let decomposer = Arc::new(
                MassDecomposer::new(min_bounds, max_bounds).expect(
                    "precomputed cache must cover the requested element set (containing 'ALL')",
                ),
            );

            data.into_par_iter()
                .map(|(idx, mass)| {
                    let (formulas, errors) = decompose_ion(&decomposer, mass, &params, polarities[idx]);
                    (idx, formulas, errors)
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut indexed_results = results_by_bounds;
    indexed_results.sort_unstable_by_key(|(idx, _, _)| *idx);

    let mut formulas_series_vec = Vec::with_capacity(num_rows);
    let mut formulas_str_series_vec = Vec::with_capacity(num_rows);
    let mut errors_series_vec = Vec::with_capacity(num_rows);

    for (_idx, formulas, errors_ppm) in indexed_results {
        let formulas_vec: Vec<Option<Series>> = formulas
            .iter()
            .map(|formula| {
                let arr = Int32Array::from_slice(formula);
                let arr_boxed = Box::new(arr) as Box<dyn polars_arrow::array::Array>;
                Some(Series::try_from((PlSmallStr::EMPTY, arr_boxed)).unwrap())
            })
            .collect();

        let formulas_series = Series::new(PlSmallStr::from_static("formulas"), formulas_vec)
            .cast(&DataType::Array(Box::new(DataType::Int32), NUM_ELEMENTS))
            .unwrap();

        let formulas_str: Vec<String> = formulas.iter().map(|f| formula_to_string(f)).collect();

        formulas_series_vec.push(formulas_series);
        formulas_str_series_vec.push(Series::new("formulas_str".into(), formulas_str));
        errors_series_vec.push(Series::new("errors_ppm".into(), errors_ppm));
    }

    let out = StructChunked::from_series(
        "mass_decomposition_with_bounds".into(),
        num_rows,
        [
            &Series::new("formulas".into(), formulas_series_vec),
            &Series::new("formulas_str".into(), formulas_str_series_vec),
            &Series::new("errors_ppm".into(), errors_series_vec),
        ]
        .iter()
        .copied(),
    )?;

    Ok(out.into_series())
}

pub(crate) fn spectrum_decomposition_normalized_output(_fields: &[Field]) -> PolarsResult<Field> {
    let formula_field = Field::new(
        "formulas".into(),
        DataType::List(Box::new(DataType::Array(
            Box::new(DataType::Int32),
            NUM_ELEMENTS,
        ))),
    );
    let formula_str_field = Field::new(
        "formulas_str".into(),
        DataType::List(Box::new(DataType::String)),
    );
    let normalized_masses_field = Field::new(
        "normalized_masses".into(),
        DataType::List(Box::new(DataType::Float64)),
    );
    let intensities_field = Field::new(
        "intensities".into(),
        DataType::List(Box::new(DataType::Float64)),
    );
    let error_field = Field::new(
        "errors_ppm".into(),
        DataType::List(Box::new(DataType::Float64)),
    );
    let v = vec![
        formula_field,
        formula_str_field,
        normalized_masses_field,
        intensities_field,
        error_field,
    ];
    Ok(Field::new(
        "spectrum_decomposition_normalized".into(),
        DataType::Struct(v),
    ))
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=spectrum_decomposition_normalized_output)]
fn spectrum_decomposition_normalized(
    inputs: &[Series],
    kwargs: CleanAndNormalizeSpectrumKwargs,
) -> PolarsResult<Series> {
    spectrum_decomposition_normalized_kernel(inputs, kwargs)
}

pub(crate) fn spectrum_decomposition_normalized_kernel(
    inputs: &[Series],
    kwargs: CleanAndNormalizeSpectrumKwargs,
) -> PolarsResult<Series> {
    // use std::time::Instant;

    let s: &Series = &inputs[0];
    let ca: &ChunkedArray<StructType> = s.struct_()?;
    let len: usize = ca.len();
    let polarities = decode_polarities(inputs, len)?;

    // Don't rechunk - work with existing chunks directly
    let masses_series: Series = ca.field_by_name("mz")?;
    let intensities_series: Series = ca.field_by_name("intensities")?;
    let precursor_series: Series = ca.field_by_name("precursor_formula")?;

    let masses_ca: &ChunkedArray<ListType> = masses_series.list()?;
    let intensities_ca: &ChunkedArray<ListType> = intensities_series.list()?;
    let precursor_ca: &ChunkedArray<FixedSizeListType> = precursor_series.array()?;

    let mut rows = Vec::with_capacity(len);
    for index in 0..len {
        let masses = masses_ca.get_as_series(index).ok_or_else(|| PolarsError::ComputeError("null spectrum masses".into()))?;
        let intensities = intensities_ca.get_as_series(index).ok_or_else(|| PolarsError::ComputeError("null spectrum intensities".into()))?;
        let precursor = precursor_ca.get_as_series(index).ok_or_else(|| PolarsError::ComputeError("null precursor formula".into()))?;
        if masses.null_count() != 0 || intensities.null_count() != 0 || precursor.null_count() != 0 || masses.len() != intensities.len() || precursor.len() != NUM_ELEMENTS {
            return Err(PolarsError::ComputeError("invalid spectrum: null values or mismatched lengths".into()));
        }
        masses.f64()?;
        intensities.f64()?;
        precursor.i32()?;
        rows.push((masses, intensities, precursor));
    }

    let allow_half_integer = kwargs.dbe_mode == "half_integer";
    let raw_mass_tolerance = kwargs
        .raw_mass_tolerance()
        .map_err(|e| polars::prelude::PolarsError::ComputeError(e.to_string().into()))?;
    let normalized_tolerance_ppm = kwargs
        .normalized_mass_tolerance()
        .map_err(|e| polars::prelude::PolarsError::ComputeError(e.to_string().into()))?
        .to_ppm(200.0);

    // Parallel extraction AND processing using zipped vectors
    // let start_first_loop = Instant::now();
    let indexed_results: Vec<(usize, CleanedAndNormalizedSpectrumResult)> = rows
        .into_par_iter()
        .enumerate()
        .map(|(idx, (masses_list, intensities_list, precursor_arr))| {
            // For List types, we need to downcast to ListArray first, then get values
            let masses_ca: &ChunkedArray<Float64Type> =
                masses_list.f64().expect("masses should be a List(Float64)");
            let masses_vec: Vec<f64> = masses_ca.into_no_null_iter().collect();
            let masses: &[f64] = masses_vec.as_slice();

            let intensities_ca: &ChunkedArray<Float64Type> = intensities_list
                .f64()
                .expect("intensities should be a List(Float64)");
            let intensities_vec: Vec<f64> = intensities_ca.into_no_null_iter().collect();
            let intensities: &[f64] = intensities_vec.as_slice();

            let precursor_ca: &ChunkedArray<Int32Type> = precursor_arr
                .i32()
                .expect("precursor_formula should be an Array(Int32,NUM_ELEMENTS)");
            let precursor_vec: Vec<i32> = precursor_ca.into_no_null_iter().collect();
            let precursor_slice: &[i32] = precursor_vec.as_slice();

            let mut precursor_formula: [i32; NUM_ELEMENTS] = [0; NUM_ELEMENTS];
            precursor_formula.copy_from_slice(precursor_slice);

            let mut max_bounds = precursor_formula.clone();
            if kwargs.water_absorption {
                max_bounds[0] += 2; //H
                max_bounds[3] += 1; //O
            }
            let min_bounds = [0; NUM_ELEMENTS];

            let params = SpectrumDecompositionParams {
                mass_tolerance: raw_mass_tolerance,
                min_dbe: kwargs.min_dbe,
                max_dbe: kwargs.max_dbe,
                allow_half_integer,
                water_absorption: kwargs.water_absorption,
            };

            let decomposer = SpectrumDecomposer::new(min_bounds, max_bounds).expect(
                "precomputed cache must cover the requested element set (containing 'ALL')",
            );

            let mass_decomposer = MassDecomposer::new(min_bounds, max_bounds).expect(
                "precomputed cache must cover the requested element set (containing 'ALL')",
            );
            let result = clean_ion_spectrum(
                &mass_decomposer, &decomposer, masses, intensities, &params,
                normalized_tolerance_ppm, polarities[idx],
            );

            (idx, result)
        })
        .collect();
    // let first_loop_duration = start_first_loop.elapsed();
    // println!("First loop (decomposition) took: {:?}", first_loop_duration);
    // println!("Decomposition results collected");

    // Sort to restore order
    let mut sorted_results = indexed_results;
    sorted_results.sort_unstable_by_key(|(idx, _)| *idx);

    // Build Series in parallel
    // let start_second_loop = Instant::now();
    let series_data: Vec<_> = sorted_results
        .into_par_iter()
        .map(|(_idx, result)| {
            let formulas_vec: Vec<Option<Series>> = result
                .fragments
                .iter()
                .map(|frag| {
                    let arr = Int32Array::from_slice(&frag.formula);
                    let arr_boxed = Box::new(arr) as Box<dyn polars_arrow::array::Array>;
                    Some(Series::try_from((PlSmallStr::EMPTY, arr_boxed)).unwrap())
                })
                .collect();

            let formulas_series = Series::new(PlSmallStr::from_static("formulas"), formulas_vec)
                .cast(&DataType::Array(Box::new(DataType::Int32), NUM_ELEMENTS))
                .unwrap();

            let formulas_str: Vec<String> = result
                .fragments
                .iter()
                .map(|frag| formula_to_string(&frag.formula))
                .collect();

            let normalized_masses: Vec<f64> = result
                .fragments
                .iter()
                .map(|frag| frag.normalized_mass)
                .collect();

            let intensities: Vec<f64> =
                result.fragments.iter().map(|frag| frag.intensity).collect();

            let errors: Vec<f64> = result.fragments.iter().map(|frag| frag.error_ppm).collect();

            (
                formulas_series,
                Series::new("formulas_str".into(), formulas_str),
                Series::new("normalized_masses".into(), normalized_masses),
                Series::new("intensities".into(), intensities),
                Series::new("errors_ppm".into(), errors),
            )
        })
        .collect();
    // let second_loop_duration = start_second_loop.elapsed();
    // println!("Second loop (series building) took: {:?}", second_loop_duration);

    let (
        formulas_series_vec,
        formulas_str_series_vec,
        normalized_masses_series_vec,
        intensities_series_vec,
        errors_series_vec,
    ): (Vec<_>, Vec<_>, Vec<_>, Vec<_>, Vec<_>) = series_data
        .into_iter()
        .map(|(f, fs, nm, i, e)| (f, fs, nm, i, e))
        .multiunzip();

    let fields = [
        Series::new("formulas".into(), formulas_series_vec).cast(&DataType::List(Box::new(DataType::Array(Box::new(DataType::Int32), NUM_ELEMENTS))))?,
        Series::new("formulas_str".into(), formulas_str_series_vec).cast(&DataType::List(Box::new(DataType::String)))?,
        Series::new("normalized_masses".into(), normalized_masses_series_vec).cast(&DataType::List(Box::new(DataType::Float64)))?,
        Series::new("intensities".into(), intensities_series_vec).cast(&DataType::List(Box::new(DataType::Float64)))?,
        Series::new("errors_ppm".into(), errors_series_vec).cast(&DataType::List(Box::new(DataType::Float64)))?,
    ];
    let out = StructChunked::from_series("spectrum_decomposition_normalized".into(), len, fields.iter())?;

    Ok(out.into_series())
}

#[cfg(feature = "python")]
fn isotopic_pattern_output(_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "isotopic_bounds".into(),
        DataType::Array(Box::new(DataType::Int32), NUM_ELEMENTS * 2),
    ))
}

#[cfg(feature = "python")]
fn parse_bounds(
    bounds_map: Option<&HashMap<String, i32>>,
    defaults: [i32; NUM_ELEMENTS],
) -> Result<[i32; NUM_ELEMENTS], String> {
    let mut bounds = defaults;
    if let Some(map) = bounds_map {
        for (key, value) in map {
            let idx = ELEMENT_SYMBOLS.iter().position(|&symbol| symbol == key)
                .ok_or_else(|| format!("unsupported element symbol {key:?} in manual bounds"))?;
            if *value < 0 {
                return Err(format!("manual bound for {key} must be nonnegative"));
            }
            bounds[idx] = *value;
        }
    }
    Ok(bounds)
}

#[cfg(feature = "python")]
#[polars_expr(output_type_func=isotopic_pattern_output)]
fn deduce_isotopic_pattern(
    inputs: &[Series],
    kwargs: DeduceIsotopicPatternKwargs,
) -> PolarsResult<Series> {
    validate_count_errors(
        kwargs.minimum_element_count_error.as_ref(),
        kwargs.maximum_element_count_error.as_ref(),
    )
    .map_err(|message| polars_err!(ComputeError: "{}", message))?;
    if kwargs.carbon_tolerance.is_some_and(|value| !value.is_finite() || value < 0.0) {
        return Err(polars_err!(ComputeError: "carbon_tolerance must be a nonnegative finite value"));
    }
    let minimum_errors = kwargs.minimum_element_count_error;
    let maximum_errors = kwargs.maximum_element_count_error;
    let carbon_tolerance = kwargs.carbon_tolerance;
    let apply_count_errors = minimum_errors.is_some() || maximum_errors.is_some();
    let infer_centers = apply_count_errors || carbon_tolerance.is_some();
    let kwargs = kwargs.inference;
    let precursor_mzs = inputs[0].f64()?;
    let ms1_mzs_series = &inputs[1];
    let ms1_intensities_series = &inputs[2];

    let ms1_mzs_ca = ms1_mzs_series.list()?;
    let ms1_intensities_ca = ms1_intensities_series.list()?;

    let len = precursor_mzs.len();

    // Parse bounds
    let min_bounds_base = parse_bounds(kwargs.min_bounds.as_ref(), default_min_bounds())
        .map_err(|message| polars_err!(ComputeError: "{}", message))?;
    let max_bounds_base = parse_bounds(kwargs.max_bounds.as_ref(), default_max_bounds())
        .map_err(|message| polars_err!(ComputeError: "{}", message))?;
    let manual_min: [Option<i32>; NUM_ELEMENTS] = std::array::from_fn(|index| {
        kwargs.min_bounds.as_ref().and_then(|values| values.get(ELEMENT_SYMBOLS[index])).copied()
    });
    let manual_max: [Option<i32>; NUM_ELEMENTS] = std::array::from_fn(|index| {
        kwargs.max_bounds.as_ref().and_then(|values| values.get(ELEMENT_SYMBOLS[index])).copied()
    });

    let params = IsotopicPatternParams {
        ms1_mass_tolerance_ppm: kwargs.ms1_mass_tolerance_ppm,
        isotopic_mass_tolerance_ppm: kwargs.isotopic_mass_tolerance_ppm,
        minimum_intensity: kwargs.minimum_intensity,
        model: kwargs.model,
    };

    // Prepare base result array (min..max)
    let mut base_result = [0i32; NUM_ELEMENTS * 2];
    for i in 0..NUM_ELEMENTS {
        base_result[i] = min_bounds_base[i];
        base_result[i + NUM_ELEMENTS] = max_bounds_base[i];
    }

    // Collect into Vecs for parallel iteration
    let precursor_vec: Vec<Option<f64>> = precursor_mzs.iter().collect();
    let ms1_mzs_vec: Vec<Option<Series>> = ms1_mzs_ca.series_iter().collect();
    let ms1_intensities_vec: Vec<Option<Series>> = ms1_intensities_ca.series_iter().collect();

    // Parallel processing
    let results: Vec<Option<[i32; NUM_ELEMENTS * 2]>> = precursor_vec
        .into_par_iter()
        .zip(ms1_mzs_vec.into_par_iter())
        .zip(ms1_intensities_vec.into_par_iter())
        .map(|((precursor_opt, ms1_mzs_opt), ms1_int_opt)| {
            if let (Some(precursor_mz), Some(ms1_mzs_s), Some(ms1_int_s)) =
                (precursor_opt, ms1_mzs_opt, ms1_int_opt)
            {
                let ms1_mzs_tmp = ms1_mzs_s
                    .cast(&DataType::Float64)
                    .expect("Failed to cast ms1_mzs to Float64");
                let ms1_mzs = ms1_mzs_tmp
                    .f64()
                    .expect("Failed to get ms1_mzs as Float64 ChunkedArray");

                let ms1_int_tmp = ms1_int_s
                    .cast(&DataType::Float64)
                    .expect("Failed to cast ms1_intensities to Float64");
                let ms1_int = ms1_int_tmp
                    .f64()
                    .expect("Failed to get ms1_intensities as Float64 ChunkedArray");

                // Convert to Vec or slice
                let ms1_mzs_slice: Vec<f64> = ms1_mzs.into_no_null_iter().collect();
                let ms1_int_slice: Vec<f64> = ms1_int.into_no_null_iter().collect();

                let (deduced, centers) = if infer_centers {
                    deduce_isotopic_pattern_with_centers(
                        precursor_mz, &ms1_mzs_slice, &ms1_int_slice, &params,
                    )
                } else {
                    (
                        deduce_isotopic_pattern_inner(
                            precursor_mz, &ms1_mzs_slice, &ms1_int_slice, &params,
                        ),
                        [None; 4],
                    )
                };

                // deduced is [C_l, S_l, Cl_l, Br_l, C_u, S_u, Cl_u, Br_u]
                // Indices: C=1, S=7, Cl=8, Br=10

                let mut row_result = base_result;

                // Helper to update
                let update_elem =
                    |idx_elem: usize, val_l: f64, val_u: f64, res: &mut [i32; NUM_ELEMENTS * 2]| {
                        res[idx_elem] = val_l.ceil() as i32;
                        res[idx_elem + NUM_ELEMENTS] = val_u.floor() as i32;
                    };

                update_elem(1, deduced[0], deduced[4], &mut row_result); // C
                update_elem(7, deduced[1], deduced[5], &mut row_result); // S
                update_elem(8, deduced[2], deduced[6], &mut row_result); // Cl
                update_elem(10, deduced[3], deduced[7], &mut row_result); // Br

                if apply_count_errors {
                    for (result_index, &(element_index, symbol)) in TARGET_ELEMENTS.iter().enumerate() {
                        let minimum = minimum_errors.as_ref()
                            .and_then(|values| values.get(symbol)).copied();
                        let maximum = maximum_errors.as_ref()
                            .and_then(|values| values.get(symbol)).copied();
                        if let Some(center) = centers[result_index] {
                            if minimum.is_some() || maximum.is_some() {
                                let (lower, upper) = clamp_count_margins(
                                    center, deduced[result_index], deduced[result_index + 4],
                                    minimum, maximum,
                                    min_bounds_base[element_index], max_bounds_base[element_index],
                                );
                                row_result[element_index] = lower;
                                row_result[element_index + NUM_ELEMENTS] = upper;
                            }
                        }
                    }
                }
                if let (Some(tolerance), Some(center)) = (carbon_tolerance, centers[0]) {
                    let (lower, upper) = clamp_carbon_tolerance(
                        center,
                        tolerance,
                        min_bounds_base[1],
                        max_bounds_base[1],
                    );
                    row_result[1] = lower;
                    row_result[1 + NUM_ELEMENTS] = upper;
                }
                if row_result.iter().any(|value| *value < 0) {
                    return Some(row_result);
                }
                for index in 0..NUM_ELEMENTS {
                    if let Some(minimum) = manual_min[index] {
                        row_result[index] = row_result[index].max(minimum);
                    }
                    if let Some(maximum) = manual_max[index] {
                        row_result[index + NUM_ELEMENTS] = row_result[index + NUM_ELEMENTS].min(maximum);
                    }
                }
                Some(row_result)
            } else {
                None
            }
        })
        .collect();

    // Convert to Series
    // For Array type, we need to construct it carefully.
    // Since polars 0.37+, Series::new with Array type might be tricky from Vec<[i32]>.
    // Best way is to flatten and create Array from it? Or use List then cast?
    // But output type is fixed size Array.

    // Let's try creating a list of series and casting? Or Int32Array directly if we can.
    // FixedSizeListArray in arrow.

    // Simplest: Create a flattened Vec<i32>, then create Series, then reshape/cast?
    // But Array support in Series construction is evolving.

    // Let's use the List approach then cast to Array.
    let mut flattened: Vec<Option<Series>> = Vec::with_capacity(len);
    for res in results {
        if let Some(arr) = res {
            let s = Series::new(PlSmallStr::EMPTY, arr.as_ref());
            flattened.push(Some(s));
        } else {
            flattened.push(None);
        }
    }

    let list_series = Series::new(PlSmallStr::from_static("isotopic_bounds"), flattened);
    let array_series = list_series.cast(&DataType::Array(
        Box::new(DataType::Int32),
        NUM_ELEMENTS * 2,
    ))?;

    Ok(array_series)
}
