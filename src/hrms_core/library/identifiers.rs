use crate::chemistry::{ChemistryOutcome, inchi_to_smiles, smiles_to_properties};
use polars::prelude::*;
use pyo3::prelude::*;
use pyo3_polars::PyLazyFrame;
use std::collections::HashMap;

#[pyfunction]
pub fn native_fill_missing_inchikeys(frame: PyLazyFrame) -> PyResult<PyLazyFrame> {
    let original = frame.0;
    let mut data = original.clone().collect().map_err(super::py_error)?;
    let keys = data
        .column("inchikey")
        .and_then(|column| column.str())
        .map_err(super::py_error)?;
    let inchis = data
        .column("inchi")
        .and_then(|column| column.str())
        .map_err(super::py_error)?;
    let smiles = data
        .column("smiles")
        .and_then(|column| column.str())
        .map_err(super::py_error)?;
    if !(0..data.height()).any(|index| {
        keys.get(index).is_none() && (inchis.get(index).is_some() || smiles.get(index).is_some())
    }) {
        return Ok(PyLazyFrame(original));
    }
    let inchi_inputs: Vec<Option<String>> = (0..data.height())
        .map(|index| {
            if keys.get(index).is_none() && smiles.get(index).is_none() {
                inchis.get(index).map(str::to_owned)
            } else {
                None
            }
        })
        .collect();
    let mut inchi_indices = HashMap::new();
    let mut unique_inchis = Vec::new();
    for value in inchi_inputs.iter().flatten() {
        if !inchi_indices.contains_key(value) {
            inchi_indices.insert(value.clone(), unique_inchis.len());
            unique_inchis.push(Some(value.clone()));
        }
    }
    let converted = inchi_to_smiles(&unique_inchis);
    let new_smiles: Vec<Option<String>> = (0..data.height())
        .map(|index| {
            if let Some(inchi) = &inchi_inputs[index] {
                converted[inchi_indices[inchi]].clone()
            } else {
                smiles.get(index).map(str::to_owned)
            }
        })
        .collect();
    let smile_inputs: Vec<Option<String>> = (0..data.height())
        .map(|index| {
            if keys.get(index).is_none() {
                new_smiles[index].clone()
            } else {
                None
            }
        })
        .collect();
    let mut smile_indices = HashMap::new();
    let mut unique_smiles = Vec::new();
    for value in smile_inputs.iter().flatten() {
        if !smile_indices.contains_key(value) {
            smile_indices.insert(value.clone(), unique_smiles.len());
            unique_smiles.push(Some(value.clone()));
        }
    }
    let properties = smiles_to_properties(&unique_smiles);
    let new_keys: Vec<Option<String>> = (0..data.height())
        .map(|index| {
            if keys.get(index).is_some() {
                return keys.get(index).map(str::to_owned);
            }
            let Some(smile) = &smile_inputs[index] else {
                return None;
            };
            match &properties[smile_indices[smile]] {
                ChemistryOutcome::Success(properties)
                | ChemistryOutcome::UnsupportedElements(properties) => properties.inchikey.clone(),
                _ => None,
            }
        })
        .collect();
    data.with_column(Series::new("smiles".into(), new_smiles).into())
        .map_err(super::py_error)?;
    data.with_column(Series::new("inchikey".into(), new_keys).into())
        .map_err(super::py_error)?;
    Ok(PyLazyFrame(data.lazy()))
}
