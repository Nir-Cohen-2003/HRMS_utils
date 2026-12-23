use polars::lazy::dsl::sink::{SinkDestination, SinkTarget, UnifiedSinkArgs};
use polars::prelude::*;
use pyo3::prelude::*;
use pyo3_polars::{PyDataFrame, PyLazyFrame};
use std::path::Path;
use std::sync::Arc;

fn scan(path: &str) -> PolarsResult<LazyFrame> {
    LazyFrame::scan_parquet(
        PlRefPath::try_from_path(Path::new(path))?,
        ScanArgsParquet::default(),
    )
}

#[pyfunction]
pub fn native_combine_library_files(frames: Vec<(PyLazyFrame, String)>) -> PyResult<PyLazyFrame> {
    let plans: Vec<LazyFrame> = frames
        .into_iter()
        .map(|(frame, name)| {
            let mut frame = frame.0;
            if !frame.collect_schema()?.contains("source_row_id") {
                frame = frame.with_row_index("source_row_id", None);
            }
            let schema = frame.collect_schema()?;
            if schema.contains("inchikey") && !schema.contains("msn_parent_inchikey") {
                frame = frame.with_column(col("inchikey").alias("msn_parent_inchikey"));
            }
            Ok(frame.with_column(lit(name).alias("source_file")))
        })
        .collect::<PolarsResult<_>>()
        .map_err(super::py_error)?;
    let args = UnionArgs {
        to_supertypes: true,
        ..Default::default()
    };
    Ok(PyLazyFrame(
        concat_lf_diagonal(plans, args).map_err(super::py_error)?,
    ))
}

#[pyfunction]
pub fn native_sink_library_plan(frame: PyLazyFrame, path: &str) -> PyResult<()> {
    frame
        .0
        .sink(
            SinkDestination::File {
                target: SinkTarget::Path(
                    PlRefPath::try_from_path(Path::new(path)).map_err(super::py_error)?,
                ),
            },
            FileWriteFormat::Parquet(Arc::new(ParquetWriteOptions::default())),
            UnifiedSinkArgs::default(),
        )
        .and_then(|plan| plan.collect_with_engine(Engine::Streaming))
        .map_err(super::py_error)?;
    Ok(())
}

#[pyfunction]
pub fn native_scan_library(path: &str) -> PyResult<PyLazyFrame> {
    Ok(PyLazyFrame(scan(path).map_err(super::py_error)?))
}

#[pyfunction]
pub fn native_collect_library_slice(path: &str, offset: i64, length: u32) -> PyResult<PyDataFrame> {
    Ok(PyDataFrame(
        scan(path)
            .and_then(|frame| frame.slice((offset, length as usize)).collect())
            .map_err(super::py_error)?,
    ))
}

#[pyfunction]
pub fn native_library_row_count(path: &str) -> PyResult<usize> {
    let data = scan(path)
        .and_then(|frame| frame.select([len()]).collect())
        .map_err(super::py_error)?;
    Ok(data
        .column("len")
        .and_then(|column| column.u32())
        .map_err(super::py_error)?
        .get(0)
        .unwrap_or(0) as usize)
}

#[pyfunction]
pub fn native_snapshot_identifiers(data: PyDataFrame) -> PyResult<PyDataFrame> {
    Ok(PyDataFrame(
        data.0
            .lazy()
            .with_columns([
                col("base_inchikey").alias("original_base_inchikey"),
                col("inchikey").alias("original_inchikey"),
                col("smiles").alias("original_smiles"),
                col("inchi").alias("original_inchi"),
            ])
            .collect()
            .map_err(super::py_error)?,
    ))
}

#[pyfunction]
pub fn native_identifier_changes(data: PyDataFrame) -> PyResult<PyDataFrame> {
    Ok(PyDataFrame(
        data.0
            .lazy()
            .filter(col("base_inchikey").neq(col("original_base_inchikey")))
            .select([
                col("name"),
                col("original_inchikey"),
                col("original_base_inchikey"),
                col("original_smiles"),
                col("original_inchi"),
                col("inchikey").alias("new_inchikey"),
                col("base_inchikey").alias("new_base_inchikey"),
                col("smiles").alias("new_smiles"),
                col("inchi").alias("new_inchi"),
            ])
            .collect()
            .map_err(super::py_error)?,
    ))
}

#[pyfunction]
pub fn native_drop_original_identifiers(data: PyDataFrame) -> PyDataFrame {
    PyDataFrame(data.0.drop_many([
        "original_base_inchikey",
        "original_inchikey",
        "original_smiles",
        "original_inchi",
        "_msready_original_smiles",
    ]))
}

#[pyfunction]
pub fn native_write_library_frame(data: PyDataFrame, path: &str) -> PyResult<()> {
    native_sink_library_plan(PyLazyFrame(data.0.lazy()), path)
}

#[pyfunction]
pub fn native_identifier_counts(path: &str) -> PyResult<(u32, u32)> {
    let frame = scan(path)
        .map_err(super::py_error)?
        .select([
            col("smiles")
                .is_null()
                .and(col("inchi").is_null())
                .sum()
                .alias("missing"),
            col("smiles")
                .is_not_null()
                .and(col("inchi").is_not_null())
                .sum()
                .alias("present"),
        ])
        .collect()
        .map_err(super::py_error)?;
    let missing = frame
        .column("missing")
        .and_then(|column| column.u32())
        .map_err(super::py_error)?
        .get(0)
        .unwrap_or(0);
    let present = frame
        .column("present")
        .and_then(|column| column.u32())
        .map_err(super::py_error)?
        .get(0)
        .unwrap_or(0);
    Ok((missing, present))
}

#[pyfunction]
pub fn native_library_stats(
    frame: PyLazyFrame,
    prefix: &str,
    clean_only: bool,
) -> PyResult<String> {
    let mut plan = frame.0;
    if clean_only {
        plan = plan.filter(col("clean_precursor"));
    }
    let totals = plan
        .clone()
        .select([
            len().alias("total"),
            col("base_inchikey").n_unique().alias("molecules"),
        ])
        .collect()
        .map_err(super::py_error)?;
    let total = totals
        .column("total")
        .and_then(|column| column.u32())
        .map_err(super::py_error)?
        .get(0)
        .unwrap_or(0);
    let molecules = totals
        .column("molecules")
        .and_then(|column| column.u32())
        .map_err(super::py_error)?
        .get(0)
        .unwrap_or(0);
    let rows = plan
        .group_by([col("source_file")])
        .agg([
            len().alias("spectra"),
            col("base_inchikey").n_unique().alias("molecules"),
        ])
        .sort(["source_file"], SortMultipleOptions::default())
        .collect()
        .map_err(super::py_error)?;
    let sources = rows
        .column("source_file")
        .and_then(|column| column.str())
        .map_err(super::py_error)?;
    let spectra = rows
        .column("spectra")
        .and_then(|column| column.u32())
        .map_err(super::py_error)?;
    let counts = rows
        .column("molecules")
        .and_then(|column| column.u32())
        .map_err(super::py_error)?;
    let mut result = format!("{prefix}Total: {total} spectra, {molecules} molecules\n");
    for index in 0..rows.height() {
        result.push_str(&format!(
            "  {}: {} spectra, {} molecules\n",
            sources.get(index).unwrap_or("None"),
            spectra.get(index).unwrap_or(0),
            counts.get(index).unwrap_or(0)
        ));
    }
    Ok(result)
}

#[pyfunction]
pub fn native_write_failure_report(
    frames: Vec<PyDataFrame>,
    path: &str,
) -> PyResult<(usize, usize)> {
    let mut frames = frames.into_iter();
    let mut combined = frames
        .next()
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("Expected at least one failure batch")
        })?
        .0;
    for frame in frames {
        combined.vstack_mut(&frame.0).map_err(super::py_error)?;
    }
    let unique = combined
        .column("base_inchikey")
        .and_then(|column| column.n_unique())
        .map_err(super::py_error)?;
    let rows = combined.height();
    let file = std::fs::File::create(path)?;
    ParquetWriter::new(file)
        .finish(&mut combined)
        .map_err(super::py_error)?;
    Ok((unique, rows))
}

#[pyfunction]
pub fn native_write_identifier_changes(frames: Vec<PyDataFrame>, path: &str) -> PyResult<()> {
    let mut frames = frames.into_iter();
    let mut combined = frames
        .next()
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("Expected at least one changed batch")
        })?
        .0;
    for frame in frames {
        combined.vstack_mut(&frame.0).map_err(super::py_error)?;
    }
    let file = std::fs::File::create(path)?;
    CsvWriter::new(file)
        .include_header(true)
        .finish(&mut combined)
        .map_err(super::py_error)?;
    Ok(())
}

#[pyfunction]
pub fn native_collect_library_plan(frame: PyLazyFrame) -> PyResult<PyDataFrame> {
    Ok(PyDataFrame(
        frame
            .0
            .collect_with_engine(Engine::Streaming)
            .map_err(super::py_error)?
            .unwrap_single(),
    ))
}

#[pyfunction]
pub fn native_capture_audit_smiles(data: PyDataFrame) -> PyResult<PyDataFrame> {
    Ok(PyDataFrame(
        data.0
            .lazy()
            .with_column(col("smiles").alias("_msready_original_smiles"))
            .collect()
            .map_err(super::py_error)?,
    ))
}
