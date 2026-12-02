use crate::chemistry::{ChemistryOutcome, smiles_to_properties};
use crate::common::{ATOMIC_MASSES, ELEMENT_SYMBOLS, NUM_ELEMENTS};
use polars::prelude::*;
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;

fn formula_string(counts: &[i64; NUM_ELEMENTS]) -> String {
    let mut indices: Vec<usize> = (0..NUM_ELEMENTS)
        .filter(|index| counts[*index] > 0)
        .collect();
    indices.sort_by_key(|index| ELEMENT_SYMBOLS[*index]);
    if counts[1] > 0 {
        indices.retain(|index| *index != 1 && *index != 0);
        indices.insert(0, 1);
        if counts[0] > 0 {
            indices.insert(1, 0);
        }
    }
    let mut result = String::new();
    for index in indices {
        result.push_str(ELEMENT_SYMBOLS[index]);
        if counts[index] != 1 {
            result.push_str(&counts[index].to_string());
        }
    }
    result
}

#[pyfunction]
pub fn native_infer_formulas(
    data: PyDataFrame,
    tolerance_ppm: f64,
) -> PyResult<(PyDataFrame, usize, usize)> {
    let mut frame = data.0;
    let smiles_series = frame
        .column("smiles")
        .and_then(|column| column.cast(&DataType::String))
        .map_err(super::py_error)?;
    let formula_series = frame
        .column("molecular_formula")
        .and_then(|column| column.cast(&DataType::String))
        .map_err(super::py_error)?;
    let precursor_series = frame
        .column("precursor_type")
        .and_then(|column| column.cast(&DataType::String))
        .map_err(super::py_error)?;
    let mode_series = frame
        .column("ion_mode")
        .and_then(|column| column.cast(&DataType::String))
        .map_err(super::py_error)?;
    let mz_series = frame
        .column("precursor_mz")
        .and_then(|column| column.cast(&DataType::Float64))
        .map_err(super::py_error)?;
    let smiles = smiles_series.str().map_err(super::py_error)?;
    let formulas = formula_series.str().map_err(super::py_error)?;
    let precursors = precursor_series.str().map_err(super::py_error)?;
    let modes = mode_series.str().map_err(super::py_error)?;
    let masses = mz_series.f64().map_err(super::py_error)?;
    let indices: Vec<usize> = (0..frame.height())
        .filter(|index| {
            smiles.get(*index).is_some_and(|value| !value.is_empty())
                && (formulas.get(*index).is_none()
                    || (precursors.get(*index).is_none()
                        && masses.get(*index).is_some_and(|value| value != 0.0)))
        })
        .collect();
    if indices.is_empty() {
        return Ok((PyDataFrame(frame), 0, 0));
    }
    let inputs: Vec<Option<String>> = indices
        .iter()
        .map(|index| smiles.get(*index).map(str::to_owned))
        .collect();
    let properties = smiles_to_properties(&inputs);
    let mut output_formulas: Vec<Option<String>> = formulas
        .iter()
        .map(|value| value.map(str::to_owned))
        .collect();
    let mut output_precursors: Vec<Option<String>> = precursors
        .iter()
        .map(|value| value.map(str::to_owned))
        .collect();
    let has_exact_mass = frame.column("exact_mass").is_ok();
    let mut output_exact = if has_exact_mass {
        frame
            .column("exact_mass")
            .and_then(|column| column.cast(&DataType::Float64))
            .map_err(super::py_error)?
            .f64()
            .map_err(super::py_error)?
            .iter()
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut filled = 0usize;
    let mut inferred = 0usize;
    for (position, source_index) in indices.iter().copied().enumerate() {
        let counts = match &properties[position] {
            ChemistryOutcome::Success(value) | ChemistryOutcome::UnsupportedElements(value) => {
                value.formula_counts
            }
            _ => [0; NUM_ELEMENTS],
        };
        let formula = formula_string(&counts);
        let neutral_mass: f64 = counts
            .iter()
            .zip(ATOMIC_MASSES)
            .map(|(count, mass)| *count as f64 * mass)
            .sum();
        let candidate = masses.get(source_index).and_then(|mz| {
            let matches = |offset: f64| {
                ((neutral_mass + offset - mz).abs() / mz.abs() * 1e6) <= tolerance_ppm
            };
            match modes.get(source_index) {
                Some("P") if matches(1.007276) => Some("[M+H]+"),
                Some("P") if matches(22.989218) => Some("[M+Na]+"),
                Some("N") if matches(-1.007276) => Some("[M-H]-"),
                _ => None,
            }
        });
        if formulas.get(source_index).is_none() && !formula.is_empty() {
            filled += 1;
        }
        if precursors.get(source_index).is_none()
            && masses.get(source_index).is_some_and(|value| value != 0.0)
            && candidate.is_some()
        {
            inferred += 1;
        }
        if formulas.get(source_index).is_none() {
            if !formula.is_empty() {
                output_formulas[source_index] = Some(formula);
            }
            if has_exact_mass {
                output_exact[source_index] = Some(neutral_mass);
            }
        }
        if precursors.get(source_index).is_none()
            && masses.get(source_index).is_some_and(|value| value != 0.0)
        {
            if let Some(candidate) = candidate {
                output_precursors[source_index] = Some(candidate.to_owned());
            }
        }
    }
    frame
        .with_column(Series::new("molecular_formula".into(), output_formulas).into())
        .map_err(super::py_error)?;
    frame
        .with_column(Series::new("precursor_type".into(), output_precursors).into())
        .map_err(super::py_error)?;
    if has_exact_mass {
        frame
            .with_column(Series::new("exact_mass".into(), output_exact).into())
            .map_err(super::py_error)?;
    }
    Ok((PyDataFrame(frame), filled, inferred))
}
