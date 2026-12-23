use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(feature = "python")]
use crate::python_errors::polars_error;
use crate::spectral_similarity::polars_interface::{SimilarityKwargs, explained_intensity_kernel};
use polars::frame::PivotColumnNaming;
use polars::lazy::dsl::sink::{SinkDestination, SinkTarget, UnifiedSinkArgs};
use polars::prelude::*;

fn scan(path: &Path) -> PolarsResult<LazyFrame> {
    LazyFrame::scan_parquet(PlRefPath::try_from_path(path)?, ScanArgsParquet::default())
}

fn sink(frame: LazyFrame, path: &Path) -> PolarsResult<()> {
    frame
        .sink(
            SinkDestination::File {
                target: SinkTarget::Path(PlRefPath::try_from_path(path)?),
            },
            FileWriteFormat::Parquet(Arc::new(ParquetWriteOptions::default())),
            UnifiedSinkArgs::default(),
        )?
        .collect_with_engine(Engine::Streaming)?;
    Ok(())
}

fn similarity(reverse: bool, tolerance: f64, name: &str) -> Expr {
    let (left, right) = if reverse {
        ("_right", "")
    } else {
        ("", "_right")
    };
    let input = as_struct(vec![
        col(format!("cleaned_normalized_mz{left}")).alias("mz1"),
        col(format!("cleaned_normalized_intensity{left}")).alias("intensities1"),
        col(format!("cleaned_normalized_mz{right}")).alias("mz2"),
        col(format!("cleaned_normalized_intensity{right}")).alias("intensities2"),
        col(format!("precursor_mz{left}")).alias("precursor_mz1"),
        col(format!("precursor_mz{right}")).alias("precursor_mz2"),
    ]);
    input
        .map(
            move |input| {
                let kwargs = SimilarityKwargs {
                    ms2_tolerance_in_ppm: Some(tolerance),
                    clean_spectra_first: Some(false),
                    noise_threshold: Some(0.001),
                    ignore_precursor: Some(false),
                    intensity_power: Some(1.0),
                    mass_power: Some(0.0),
                    permissive: Some(true),
                };
                Ok(
                    explained_intensity_kernel(&[input.as_materialized_series().clone()], kwargs)
                        .map_err(|error| {
                            PolarsError::ComputeError(
                                format!("the plugin failed with message: {error}").into(),
                            )
                        })?
                        .into(),
                )
            },
            |_, field| Ok(Field::new(field.name().clone(), DataType::Float64)),
        )
        .alias(name)
}

struct TemporaryPaths(Vec<PathBuf>);
impl Drop for TemporaryPaths {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(crate) fn deduplicate_spectra(
    mut frame: LazyFrame,
    fragment_tolerance_ppm: f64,
    molecular_ion_tolerance_ppm: f64,
    threshold: f64,
    work_dir: &Path,
    output_stem: &str,
) -> PolarsResult<(LazyFrame, Vec<PathBuf>, Vec<String>)> {
    let candidate_path = work_dir.join(format!("{output_stem}.candidate_pairs.parquet"));
    let duplicate_path = work_dir.join(format!("{output_stem}.duplicate_pairs.parquet"));
    let indices_path = work_dir.join(format!("{output_stem}.duplicate_indices.parquet"));
    let mut guard = TemporaryPaths(vec![
        candidate_path.clone(),
        duplicate_path.clone(),
        indices_path.clone(),
    ]);
    for path in &guard.0 {
        match std::fs::remove_file(path) {
            Ok(()) => (),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.into()),
        }
    }
    let provenance = if frame.collect_schema()?.contains("is_recovered_ms2") {
        col("is_recovered_ms2")
    } else {
        lit(NULL).cast(DataType::Boolean).alias("is_recovered_ms2")
    };
    let frame = frame.with_row_index("_dedup_idx", None);
    let base = frame
        .clone()
        .filter(
            col("base_inchikey")
                .is_not_null()
                .and(col("base_inchikey").neq(lit(""))),
        )
        .select([
            col("_dedup_idx"),
            col("base_inchikey"),
            col("cleaned_normalized_mz"),
            col("cleaned_normalized_intensity"),
            col("precursor_mz"),
            col("source_file"),
            col("is_orbitrap"),
            col("is_TOF"),
            col("collision_energy_NCE"),
            provenance,
        ])
        .with_columns([col("precursor_mz")
            .round(0, RoundMode::HalfToEven)
            .strict_cast(DataType::Int64)
            .alias("_mz_bin")])
        .sort_by_exprs(
            [col("base_inchikey"), col("_mz_bin")],
            SortMultipleOptions::default(),
        )
        .collect()?
        .lazy();
    let pairs = base
        .clone()
        .join(
            base,
            [col("base_inchikey"), col("_mz_bin")],
            [col("base_inchikey"), col("_mz_bin")],
            JoinArgs::new(JoinType::Inner),
        )?
        .filter(col("_dedup_idx").lt(col("_dedup_idx_right")))
        .with_columns([((col("precursor_mz") - col("precursor_mz_right"))
            .abs()
            .true_div(col("precursor_mz_right"))
            * lit(1e6))
        .alias("_ppm_diff")])
        .filter(col("_ppm_diff").lt_eq(lit(molecular_ion_tolerance_ppm)));
    sink(pairs, &candidate_path)?;
    let duplicates = scan(&candidate_path)?
        .with_columns([
            similarity(false, fragment_tolerance_ppm, "sim_forward"),
            similarity(true, fragment_tolerance_ppm, "sim_reverse"),
        ])
        .filter(
            col("sim_forward")
                .gt_eq(lit(threshold))
                .and(col("sim_reverse").gt_eq(lit(threshold))),
        )
        .drop(cols(["sim_forward", "sim_reverse"]))
        .filter(
            col("is_orbitrap")
                .and(col("is_orbitrap_right"))
                .or(col("is_TOF").and(col("is_TOF_right")))
                .or(col("is_orbitrap")
                    .or(col("is_orbitrap_right"))
                    .or(col("is_TOF"))
                    .or(col("is_TOF_right"))
                    .not()),
        )
        .with_columns([when(
            col("is_recovered_ms2")
                .eq(lit(false))
                .fill_null(lit(false))
                .and(
                    col("is_recovered_ms2_right")
                        .eq(lit(false))
                        .fill_null(lit(false))
                        .not(),
                ),
        )
        .then(col("_dedup_idx_right"))
        .when(
            col("is_recovered_ms2_right")
                .eq(lit(false))
                .fill_null(lit(false))
                .and(
                    col("is_recovered_ms2")
                        .eq(lit(false))
                        .fill_null(lit(false))
                        .not(),
                ),
        )
        .then(col("_dedup_idx"))
        .when(
            col("collision_energy_NCE")
                .is_not_null()
                .and(col("collision_energy_NCE_right").is_null()),
        )
        .then(col("_dedup_idx_right"))
        .when(
            col("collision_energy_NCE")
                .is_null()
                .and(col("collision_energy_NCE_right").is_not_null()),
        )
        .then(col("_dedup_idx"))
        .otherwise(col("_dedup_idx_right"))
        .alias("_dedup_idx_to_remove")]);
    sink(duplicates, &duplicate_path)?;
    let stats = scan(&duplicate_path)?.select([
        col("_dedup_idx_to_remove"),
        col("source_file"),
        col("source_file_right"),
    ]);
    let total = stats
        .clone()
        .select([col("_dedup_idx_to_remove").n_unique()])
        .collect()?;
    let by_file = stats
        .clone()
        .group_by([col("source_file_right")])
        .agg([col("_dedup_idx_to_remove")
            .n_unique()
            .alias("num_duplicates")])
        .collect()?;
    let mut logs = vec![format!(
        "Deduplication: found {} duplicate spectra",
        total.column("_dedup_idx_to_remove")?.get(0)?
    )];
    for index in 0..by_file.height() {
        let source = by_file.column("source_file_right")?.get(index)?;
        let source = match &source {
            AnyValue::Null => "None".to_owned(),
            _ => source
                .extract_str()
                .map(str::to_owned)
                .unwrap_or_else(|| source.to_string()),
        };
        logs.push(format!(
            "  {}: {} duplicates",
            source,
            by_file.column("num_duplicates")?.get(index)?
        ));
    }
    let overlap = stats
        .clone()
        .group_by([col("source_file"), col("source_file_right")])
        .agg([len().alias("count")])
        .collect()?;
    let on_columns = overlap
        .clone()
        .lazy()
        .select([col("source_file_right")])
        .unique_stable(None, UniqueKeepStrategy::Any)
        .collect()?;
    let matrix = overlap
        .lazy()
        .pivot(
            cols(["source_file_right"]),
            Arc::new(on_columns),
            cols(["source_file"]),
            cols(["count"]),
            element().first(),
            true,
            "_".into(),
            PivotColumnNaming::default(),
        )
        .with_columns([all()
            .exclude_cols([PlSmallStr::from_static("source_file")])
            .as_expr()
            .fill_null(lit(0))])
        .collect()?;
    let overlap_path = work_dir.join(format!("{output_stem}.overlap_matrix.txt"));
    std::fs::write(&overlap_path, matrix.to_string())?;
    logs.push(format!(
        "overlap matrix written to {}",
        overlap_path.display()
    ));
    sink(
        stats
            .select([col("_dedup_idx_to_remove")])
            .unique(None, UniqueKeepStrategy::Any),
        &indices_path,
    )?;
    let remove = scan(&indices_path)?.with_columns([lit(true).alias("_is_dup")]);
    let mut join_args = JoinArgs::new(JoinType::Left);
    join_args.maintain_order = MaintainOrderJoin::Left;
    let result = frame
        .join(
            remove,
            [col("_dedup_idx")],
            [col("_dedup_idx_to_remove")],
            join_args,
        )?
        .filter(col("_is_dup").is_null())
        .drop(cols(["_dedup_idx", "_is_dup"]));
    Ok((result, std::mem::take(&mut guard.0), logs))
}

#[cfg(feature = "python")]
pub(crate) fn register(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::prelude::*;
    module.add_function(wrap_pyfunction!(native_deduplicate_spectra, module)?)?;
    module.add_function(wrap_pyfunction!(native_deduplicate_parquet, module)?)?;
    Ok(())
}

#[cfg(feature = "python")]
#[pyo3::pyfunction]
fn native_deduplicate_spectra(
    frame: pyo3_polars::PyLazyFrame,
    fragment_tolerance_ppm: f64,
    molecular_ion_tolerance_ppm: f64,
    threshold: f64,
    work_dir: &str,
    output_stem: &str,
) -> pyo3::PyResult<(pyo3_polars::PyLazyFrame, Vec<String>, Vec<String>)> {
    let (frame, paths, logs) = deduplicate_spectra(
        frame.0,
        fragment_tolerance_ppm,
        molecular_ion_tolerance_ppm,
        threshold,
        Path::new(work_dir),
        output_stem,
    )
    .map_err(polars_error)?;
    Ok((
        pyo3_polars::PyLazyFrame(frame),
        paths
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect(),
        logs,
    ))
}

#[cfg(feature = "python")]
#[pyo3::pyfunction]
fn native_deduplicate_parquet(
    input_path: &str,
    output_path: &str,
    fragment_tolerance_ppm: f64,
    molecular_ion_tolerance_ppm: f64,
    threshold: f64,
) -> pyo3::PyResult<(pyo3_polars::PyLazyFrame, Vec<String>)> {
    let output = Path::new(output_path);
    let work_dir = output.parent().unwrap_or(Path::new(""));
    let stem = output
        .file_stem()
        .and_then(|value| value.to_str())
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("Output path must have a UTF-8 file stem")
        })?;
    let input = scan(Path::new(input_path)).map_err(polars_error)?;
    let (frame, paths, logs) = deduplicate_spectra(
        input,
        fragment_tolerance_ppm,
        molecular_ion_tolerance_ppm,
        threshold,
        work_dir,
        stem,
    )
    .map_err(polars_error)?;
    let guard = TemporaryPaths(paths);
    sink(frame, output).map_err(polars_error)?;
    drop(guard);
    let result = scan(output).map_err(polars_error)?;
    Ok((pyo3_polars::PyLazyFrame(result), logs))
}
