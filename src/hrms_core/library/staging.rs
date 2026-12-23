use polars::lazy::dsl::sink::{SinkDestination, SinkTarget, UnifiedSinkArgs};
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::{PyDataFrame, PyLazyFrame};
use std::path::Path;
use std::sync::Arc;

fn scan(path: &str) -> PolarsResult<LazyFrame> {
    LazyFrame::scan_parquet(
        PlRefPath::try_from_path(Path::new(path))?,
        ScanArgsParquet::default(),
    )
}

pub fn combine_library_files(frames: Vec<(LazyFrame, String)>) -> PolarsResult<LazyFrame> {
    let plans: Vec<LazyFrame> = frames
        .into_iter()
        .map(|(frame, name)| {
            let mut frame = frame;
            if !frame.collect_schema()?.contains("source_row_id") {
                frame = frame.with_row_index("source_row_id", None);
            }
            let schema = frame.collect_schema()?;
            if schema.contains("inchikey") && !schema.contains("msn_parent_inchikey") {
                frame = frame.with_column(col("inchikey").alias("msn_parent_inchikey"));
            }
            Ok(frame.with_column(lit(name).alias("source_file")))
        })
        .collect::<PolarsResult<_>>()?;
    let args = UnionArgs {
        to_supertypes: true,
        ..Default::default()
    };
    Ok(concat_lf_diagonal(plans, args)?)
}

pub fn sink_library_plan(frame: LazyFrame, path: &str) -> PolarsResult<()> {
    frame
        .sink(
            SinkDestination::File {
                target: SinkTarget::Path(PlRefPath::try_from_path(Path::new(path))?),
            },
            FileWriteFormat::Parquet(Arc::new(ParquetWriteOptions::default())),
            UnifiedSinkArgs::default(),
        )
        .and_then(|plan| plan.collect_with_engine(Engine::Streaming))?;
    Ok(())
}

pub fn scan_library(path: &str) -> PolarsResult<LazyFrame> {
    Ok(scan(path)?)
}

pub fn collect_library_slice(path: &str, offset: i64, length: u32) -> PolarsResult<DataFrame> {
    scan(path)?.slice((offset, length as usize)).collect()
}

pub fn library_row_count(path: &str) -> PolarsResult<usize> {
    let data = scan(path).and_then(|frame| frame.select([len()]).collect())?;
    Ok(data
        .column("len")
        .and_then(|column| column.u32())?
        .get(0)
        .unwrap_or(0) as usize)
}

pub fn snapshot_identifiers(data: DataFrame) -> PolarsResult<DataFrame> {
    Ok(data
        .lazy()
        .with_columns([
            col("base_inchikey").alias("original_base_inchikey"),
            col("inchikey").alias("original_inchikey"),
            col("smiles").alias("original_smiles"),
            col("inchi").alias("original_inchi"),
        ])
        .collect()?)
}

pub fn identifier_changes(data: DataFrame) -> PolarsResult<DataFrame> {
    data.lazy()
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
}

pub fn drop_original_identifiers(data: DataFrame) -> DataFrame {
    data.drop_many([
        "original_base_inchikey",
        "original_inchikey",
        "original_smiles",
        "original_inchi",
        "_msready_original_smiles",
    ])
}

pub fn write_library_frame(data: DataFrame, path: &str) -> PolarsResult<()> {
    sink_library_plan(data.lazy(), path)
}

pub fn identifier_counts(path: &str) -> PolarsResult<(u32, u32)> {
    let frame = scan(path)?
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
        .collect()?;
    let missing = frame
        .column("missing")
        .and_then(|column| column.u32())?
        .get(0)
        .unwrap_or(0);
    let present = frame
        .column("present")
        .and_then(|column| column.u32())?
        .get(0)
        .unwrap_or(0);
    Ok((missing, present))
}

pub fn library_stats(frame: LazyFrame, prefix: &str, clean_only: bool) -> PolarsResult<String> {
    let mut plan = frame;
    if clean_only {
        plan = plan.filter(col("clean_precursor"));
    }
    let totals = plan
        .clone()
        .select([
            len().alias("total"),
            col("base_inchikey").n_unique().alias("molecules"),
        ])
        .collect()?;
    let total = totals
        .column("total")
        .and_then(|column| column.u32())?
        .get(0)
        .unwrap_or(0);
    let molecules = totals
        .column("molecules")
        .and_then(|column| column.u32())?
        .get(0)
        .unwrap_or(0);
    let rows = plan
        .group_by([col("source_file")])
        .agg([
            len().alias("spectra"),
            col("base_inchikey").n_unique().alias("molecules"),
        ])
        .sort(["source_file"], SortMultipleOptions::default())
        .collect()?;
    let sources = rows.column("source_file").and_then(|column| column.str())?;
    let spectra = rows.column("spectra").and_then(|column| column.u32())?;
    let counts = rows.column("molecules").and_then(|column| column.u32())?;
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

pub fn write_failure_report(frames: Vec<DataFrame>, path: &str) -> PolarsResult<(usize, usize)> {
    let mut frames = frames.into_iter();
    let mut combined = frames
        .next()
        .ok_or_else(|| PolarsError::ComputeError("Expected at least one failure batch".into()))?;
    for frame in frames {
        combined.vstack_mut(&frame)?;
    }
    let unique = combined
        .column("base_inchikey")
        .and_then(|column| column.n_unique())?;
    let rows = combined.height();
    let file = std::fs::File::create(path)?;
    ParquetWriter::new(file).finish(&mut combined)?;
    Ok((unique, rows))
}

pub fn write_identifier_changes(frames: Vec<DataFrame>, path: &str) -> PolarsResult<()> {
    let mut frames = frames.into_iter();
    let mut combined = frames
        .next()
        .ok_or_else(|| PolarsError::ComputeError("Expected at least one changed batch".into()))?;
    for frame in frames {
        combined.vstack_mut(&frame)?;
    }
    let file = std::fs::File::create(path)?;
    CsvWriter::new(file)
        .include_header(true)
        .finish(&mut combined)?;
    Ok(())
}

pub fn collect_library_plan(frame: LazyFrame) -> PolarsResult<DataFrame> {
    Ok(frame
        .collect_with_engine(Engine::Streaming)?
        .unwrap_single())
}

pub fn capture_audit_smiles(data: DataFrame) -> PolarsResult<DataFrame> {
    data.lazy()
        .with_column(col("smiles").alias("_msready_original_smiles"))
        .collect()
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn native_combine_library_files(frames: Vec<(PyLazyFrame, String)>) -> PyResult<PyLazyFrame> {
    Ok(PyLazyFrame(
        combine_library_files(
            frames
                .into_iter()
                .map(|(frame, name)| (frame.0, name))
                .collect(),
        )
        .map_err(super::py_error)?,
    ))
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_sink_library_plan(frame: PyLazyFrame, path: &str) -> PyResult<()> {
    sink_library_plan(frame.0, path).map_err(super::py_error)
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_scan_library(path: &str) -> PyResult<PyLazyFrame> {
    Ok(PyLazyFrame(scan_library(path).map_err(super::py_error)?))
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_collect_library_slice(path: &str, offset: i64, length: u32) -> PyResult<PyDataFrame> {
    Ok(PyDataFrame(
        collect_library_slice(path, offset, length).map_err(super::py_error)?,
    ))
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_library_row_count(path: &str) -> PyResult<usize> {
    library_row_count(path).map_err(super::py_error)
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_snapshot_identifiers(data: PyDataFrame) -> PyResult<PyDataFrame> {
    Ok(PyDataFrame(
        snapshot_identifiers(data.0).map_err(super::py_error)?,
    ))
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_identifier_changes(data: PyDataFrame) -> PyResult<PyDataFrame> {
    Ok(PyDataFrame(
        identifier_changes(data.0).map_err(super::py_error)?,
    ))
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_drop_original_identifiers(data: PyDataFrame) -> PyDataFrame {
    PyDataFrame(drop_original_identifiers(data.0))
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_write_library_frame(data: PyDataFrame, path: &str) -> PyResult<()> {
    write_library_frame(data.0, path).map_err(super::py_error)
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_identifier_counts(path: &str) -> PyResult<(u32, u32)> {
    identifier_counts(path).map_err(super::py_error)
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_library_stats(
    frame: PyLazyFrame,
    prefix: &str,
    clean_only: bool,
) -> PyResult<String> {
    library_stats(frame.0, prefix, clean_only).map_err(super::py_error)
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_write_failure_report(
    frames: Vec<PyDataFrame>,
    path: &str,
) -> PyResult<(usize, usize)> {
    if frames.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected at least one failure batch",
        ));
    }
    write_failure_report(frames.into_iter().map(|frame| frame.0).collect(), path)
        .map_err(super::py_error)
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_write_identifier_changes(frames: Vec<PyDataFrame>, path: &str) -> PyResult<()> {
    if frames.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected at least one changed batch",
        ));
    }
    write_identifier_changes(frames.into_iter().map(|frame| frame.0).collect(), path)
        .map_err(super::py_error)
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_collect_library_plan(frame: PyLazyFrame) -> PyResult<PyDataFrame> {
    Ok(PyDataFrame(
        collect_library_plan(frame.0).map_err(super::py_error)?,
    ))
}
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_capture_audit_smiles(data: PyDataFrame) -> PyResult<PyDataFrame> {
    Ok(PyDataFrame(
        capture_audit_smiles(data.0).map_err(super::py_error)?,
    ))
}
