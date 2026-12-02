use crate::chemistry::{MsReadyOutcome, PyMsReadyAudit, msready};
use polars::prelude::*;
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;
use std::collections::HashMap;

type GroupKey = (Option<String>, Option<String>);

#[pyfunction]
pub(crate) fn native_standardize_structures(
    data: PyDataFrame,
    mut audit: PyRefMut<'_, PyMsReadyAudit>,
    row_offset: usize,
) -> PyResult<(PyDataFrame, PyDataFrame)> {
    let frame = data.0;
    let base_column = frame
        .column("base_inchikey")
        .and_then(|column| column.cast(&DataType::String))
        .map_err(super::py_error)?;
    let smiles_column = frame
        .column("smiles")
        .and_then(|column| column.cast(&DataType::String))
        .map_err(super::py_error)?;
    let base = base_column.str().map_err(super::py_error)?;
    let smiles = smiles_column.str().map_err(super::py_error)?;
    let original_smiles_column = frame
        .column("_msready_original_smiles")
        .ok()
        .map(|column| column.cast(&DataType::String))
        .transpose()
        .map_err(super::py_error)?;
    let original_smiles = original_smiles_column
        .as_ref()
        .map(|column| column.str())
        .transpose()
        .map_err(super::py_error)?;
    let sources = frame
        .column("source_file")
        .ok()
        .map(|column| column.cast(&DataType::String))
        .transpose()
        .map_err(super::py_error)?;
    let sources = sources
        .as_ref()
        .map(|column| column.str())
        .transpose()
        .map_err(super::py_error)?;
    let mut group_map: HashMap<GroupKey, usize> = HashMap::new();
    let mut representatives: Vec<Option<String>> = Vec::new();
    let mut row_groups = Vec::with_capacity(frame.height());
    for index in 0..frame.height() {
        let base_value = base.get(index).map(str::to_owned);
        let smile = smiles.get(index).map(str::to_owned);
        let key = (
            base_value.clone(),
            if base_value.as_deref().is_none_or(str::is_empty) {
                smile.clone()
            } else {
                None
            },
        );
        let group = match group_map.get(&key) {
            Some(group) => *group,
            None => {
                let group = representatives.len();
                group_map.insert(key, group);
                representatives.push(None);
                group
            }
        };
        if representatives[group].is_none() {
            representatives[group] = smile;
        }
        row_groups.push(group);
    }
    let outcomes = msready(&representatives);
    let mut keep = Vec::with_capacity(frame.height());
    let mut output_smiles: Vec<Option<String>> = Vec::with_capacity(frame.height());
    let mut output_inchi: Vec<Option<String>> = Vec::with_capacity(frame.height());
    let mut output_keys: Vec<Option<String>> = Vec::with_capacity(frame.height());
    for index in 0..frame.height() {
        match &outcomes[row_groups[index]] {
            MsReadyOutcome::Multiple {
                submitted_smiles,
                debug_payload,
            } => {
                let relation = sources
                    .and_then(|source| source.get(index))
                    .map(|source| format!("library:{source}"))
                    .unwrap_or_else(|| "library".to_owned());
                audit.audit.record(
                    &relation,
                    &(row_offset + index).to_string(),
                    original_smiles.map_or_else(|| smiles.get(index), |column| column.get(index)),
                    submitted_smiles,
                    debug_payload,
                )?;
                keep.push(false);
            }
            MsReadyOutcome::Singleton(properties) if base.get(index).is_some() => {
                keep.push(true);
                output_smiles.push(Some(properties.canonical_smiles.clone()));
                output_inchi.push(properties.inchi.clone());
                output_keys.push(properties.inchikey.clone());
            }
            _ => {
                keep.push(true);
                output_smiles.push(None);
                output_inchi.push(None);
                output_keys.push(None);
            }
        }
    }
    let mask = BooleanChunked::from_slice(PlSmallStr::EMPTY, &keep);
    let mut joined = frame.filter(&mask).map_err(super::py_error)?;
    joined
        .with_column(Series::new("msready_smiles".into(), output_smiles.clone()).into())
        .map_err(super::py_error)?;
    joined
        .with_column(Series::new("msready_inchi".into(), output_inchi.clone()).into())
        .map_err(super::py_error)?;
    joined
        .with_column(Series::new("msready_inchikey".into(), output_keys.clone()).into())
        .map_err(super::py_error)?;
    let failed_mask: Vec<bool> = output_keys
        .iter()
        .map(|key| key.as_deref().is_none_or(str::is_empty))
        .collect();
    let failed = joined
        .filter(&BooleanChunked::from_slice(PlSmallStr::EMPTY, &failed_mask))
        .map_err(super::py_error)?;
    let output_base: Vec<Option<String>> = output_keys
        .iter()
        .map(|key| {
            key.as_ref()
                .and_then(|key| key.split_once('-').map(|(base, _)| base.to_owned()))
        })
        .collect();
    joined
        .with_column(Series::new("smiles".into(), output_smiles).into())
        .map_err(super::py_error)?;
    joined
        .with_column(Series::new("inchi".into(), output_inchi).into())
        .map_err(super::py_error)?;
    joined
        .with_column(Series::new("inchikey".into(), output_keys).into())
        .map_err(super::py_error)?;
    joined
        .with_column(Series::new("base_inchikey".into(), output_base).into())
        .map_err(super::py_error)?;
    let standardized = joined.drop_many(["msready_smiles", "msready_inchi", "msready_inchikey"]);
    Ok((PyDataFrame(standardized), PyDataFrame(failed)))
}
