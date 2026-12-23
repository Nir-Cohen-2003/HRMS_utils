use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use polars::lazy::dsl::sink::{SinkDestination, SinkTarget, UnifiedSinkArgs};
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3::prelude::*;

use super::{
    annotation, collision_energy, deduplication, enrichment, formula, identifiers, inference,
    metadata, noise, recovery, report, staging, standardization, validation,
};
use crate::chemistry::MsReadyAudit;

#[derive(Debug, Clone)]
pub struct RecoveryOptions {
    pub max_cleavages: u8,
    pub compare_ms2: bool,
    pub reference: Option<PathBuf>,
    pub report_path: Option<PathBuf>,
    pub structures: Vec<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct PreparationOptions {
    pub files: Vec<PathBuf>,
    pub output_path: PathBuf,
    pub prepared_library: bool,
    pub raw_fragment_tolerance_ppm: f64,
    pub normalized_fragment_tolerance_ppm: f64,
    pub molecular_ion_tolerance_ppm: f64,
    pub ms2_tolerance_ppm: f64,
    pub includes_msn: bool,
    pub pubchem_path: Option<PathBuf>,
    pub pubchem_fill_missing_only: bool,
    pub min_explained_intensity: Option<f64>,
    pub dedup_threshold: f64,
    pub deduplicate: bool,
    pub clean_identifiers: bool,
    pub inchikey_changes_path: Option<PathBuf>,
    pub log_file: Option<PathBuf>,
    pub recovery: Option<RecoveryOptions>,
    pub batch_size: usize,
}

#[derive(Debug)]
pub struct PreparationResult {
    pub spectra: usize,
    pub structures: usize,
}

static SEQUENCE: AtomicU64 = AtomicU64::new(0);
struct Workspace(PathBuf);
impl Workspace {
    fn new(output: &Path) -> PolarsResult<Self> {
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        loop {
            let path = parent.join(format!(
                ".hrms-preparation-{}-{}",
                std::process::id(),
                SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error.into()),
            }
        }
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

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
fn union(frames: Vec<LazyFrame>) -> PolarsResult<LazyFrame> {
    concat_lf_diagonal(
        frames,
        UnionArgs {
            to_supertypes: true,
            ..Default::default()
        },
    )
}
fn normalized_path(path: &Path) -> PolarsResult<PathBuf> {
    if path.exists() {
        return Ok(path.canonicalize()?);
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Ok(parent.canonicalize()?.join(
        path.file_name()
            .ok_or_else(|| polars_err!(ComputeError: "Invalid output path: {}", path.display()))?,
    ))
}
fn check_paths(options: &PreparationOptions) -> PolarsResult<()> {
    polars_ensure!(!options.files.is_empty(), ComputeError: "At least one input file is required");
    polars_ensure!(options.batch_size > 0, ComputeError: "batch_size must be positive");
    for value in [
        options.raw_fragment_tolerance_ppm,
        options.normalized_fragment_tolerance_ppm,
        options.molecular_ion_tolerance_ppm,
        options.ms2_tolerance_ppm,
    ] {
        polars_ensure!(value.is_finite() && value > 0.0, ComputeError: "Mass tolerances must be finite and positive");
    }
    polars_ensure!(options.dedup_threshold.is_finite() && (0.0..=1.0).contains(&options.dedup_threshold), ComputeError: "dedup_threshold must be between 0 and 1");
    if let Some(value) = options.min_explained_intensity {
        polars_ensure!(value.is_finite() && (0.0..=1.0).contains(&value), ComputeError: "min_explained_intensity must be between 0 and 1");
    }
    let mut inputs = options.files.clone();
    inputs.extend(options.pubchem_path.iter().cloned());
    if let Some(recovery) = &options.recovery {
        polars_ensure!((1..=2).contains(&recovery.max_cleavages), ComputeError: "max_cleavages must be 1 or 2");
        if let Some(path) = &recovery.reference {
            inputs.push(path.clone());
            if path.is_dir() {
                inputs.extend(reference_files(path)?);
            }
        }
        inputs.extend(recovery.structures.iter().cloned());
    }
    let inputs: Vec<PathBuf> = inputs
        .iter()
        .map(|p| p.canonicalize().map_err(Into::into))
        .collect::<PolarsResult<_>>()?;
    let mut outputs = vec![options.output_path.clone()];
    outputs.extend(options.inchikey_changes_path.iter().cloned());
    outputs.extend(options.log_file.iter().cloned());
    if let Some(recovery) = &options.recovery {
        outputs.push(
            recovery
                .report_path
                .clone()
                .unwrap_or_else(|| options.output_path.with_extension("recovery.json")),
        );
    }
    if options.clean_identifiers && !options.prepared_library {
        outputs.push(PathBuf::from("failed_structures.parquet"));
    }
    let mut seen = Vec::new();
    for path in outputs {
        let path = normalized_path(&path)?;
        polars_ensure!(!inputs.contains(&path), ComputeError: "Output overlaps an input: {}", path.display());
        polars_ensure!(!seen.contains(&path), ComputeError: "Output paths overlap: {}", path.display());
        seen.push(path);
    }
    Ok(())
}
fn normalize(mut frame: LazyFrame, clean: bool) -> PolarsResult<LazyFrame> {
    if clean {
        frame = identifiers::fill_missing_inchikeys(frame)?;
    }
    frame = metadata::add_base_inchikey(frame)?;
    frame = metadata::normalize_ion_mode(frame)?;
    frame = metadata::normalize_precursor_type_strings(frame)?;
    frame = metadata::annotate_and_filter_metadata(frame)?;
    frame = collision_energy::extract_collision_energy(frame, "")?;
    frame = metadata::fill_missing_mslevel(frame)?;
    noise::remove_electronic_noise(frame, "")
}
fn annotate(data: DataFrame, options: &PreparationOptions) -> PolarsResult<DataFrame> {
    let (data, _, _) = inference::infer_formulas(data, options.molecular_ion_tolerance_ppm)?;
    let data = formula::compute_precursor_formula(data.lazy())?.collect()?;
    let data = annotation::add_precursor_type_indicators(data.lazy())?.collect()?;
    let data = annotation::annotate_spectra(
        data.lazy(),
        options.raw_fragment_tolerance_ppm,
        options.normalized_fragment_tolerance_ppm,
        "",
    )?
    .collect()?;
    let data =
        annotation::add_molecular_ion_info(data.lazy(), options.molecular_ion_tolerance_ppm)?
            .collect()?;
    let mut frame = annotation::add_spectral_information_score(data.lazy(), "")?;
    if let Some(minimum) = options.min_explained_intensity {
        frame = frame.filter(col("explained_intensity").gt_eq(lit(minimum)));
    }
    metadata::select_output_columns(frame)?.collect()
}
fn source_plan(path: &Path, options: &PreparationOptions) -> PolarsResult<LazyFrame> {
    let mut frame = if options.prepared_library {
        scan(path)?
    } else {
        let name = path.to_string_lossy();
        match path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str()
        {
            "mgf" => crate::format_readers::parse_mgf(
                &name,
                options.includes_msn || options.recovery.is_some(),
            )?,
            "msp" | "mspec" => crate::format_readers::parse_mspec(&name)?,
            _ => polars_bail!(ComputeError: "Unsupported library format: {}", path.display()),
        }
    };
    let schema = frame.collect_schema()?;
    if options.prepared_library
        && options.recovery.is_some()
        && !schema.contains("is_recovered_ms2")
    {
        let known_recovered = if schema.contains("original_mslevel") {
            col("original_mslevel").is_not_null()
        } else {
            lit(false)
        };
        frame = frame.with_column(
            when(known_recovered)
                .then(lit(true))
                .when(col("mslevel").cast(DataType::Int64).eq(lit(2_i64)))
                .then(lit(false))
                .otherwise(lit(NULL).cast(DataType::Boolean))
                .alias("is_recovered_ms2"),
        );
    }
    if !schema.contains("source_row_id") {
        frame = frame.with_row_index("source_row_id", None);
    }
    if schema.contains("inchikey") && !schema.contains("msn_parent_inchikey") {
        frame = frame.with_column(col("inchikey").alias("msn_parent_inchikey"));
    }
    if !schema.contains("source_file") {
        frame = frame.with_column(
            lit(path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string())
            .alias("source_file"),
        );
    }
    Ok(frame)
}

fn log(options: &PreparationOptions, message: &str) -> PolarsResult<()> {
    if let Some(path) = &options.log_file {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        writeln!(file, "{message}")?;
    }
    Ok(())
}
fn reference_files(path: &Path) -> PolarsResult<Vec<PathBuf>> {
    if !path.is_dir() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let path = entry?.path();
        if path.is_file()
            && matches!(
                path.extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .as_str(),
                "msp" | "mspec" | "mgf"
            )
        {
            files.push(path);
        }
    }
    files.sort();
    polars_ensure!(!files.is_empty(), ComputeError: "No raw library files in reference directory {}", path.display());
    Ok(files)
}
pub fn prepare(options: PreparationOptions) -> PolarsResult<PreparationResult> {
    prepare_inner(options, Path::new("failed_structures.parquet"))
}
fn prepare_inner(
    options: PreparationOptions,
    failure_path: &Path,
) -> PolarsResult<PreparationResult> {
    check_paths(&options)?;
    log(
        &options,
        &format!("Preparing {} library file(s)", options.files.len()),
    )?;
    let workspace = Workspace::new(&options.output_path)?;
    let parsed = union(
        options
            .files
            .iter()
            .map(|p| source_plan(p, &options))
            .collect::<PolarsResult<Vec<_>>>()?,
    )?;
    let normalized_path = workspace.0.join("normalized.parquet");
    sink(
        if options.prepared_library {
            parsed
        } else {
            normalize(parsed, options.clean_identifiers)?
        },
        &normalized_path,
    )?;
    let count_frame = scan(&normalized_path)?.select([len()]).collect()?;
    let count = count_frame.column("len")?.u32()?.get(0).unwrap_or(0) as usize;
    log(
        &options,
        &format!(
            "Processing {count} spectra in batches of {}",
            options.batch_size
        ),
    )?;
    let source_names = scan(&normalized_path)?
        .select([col("source_file").unique()])
        .collect()?;
    let filenames: std::collections::HashSet<String> = source_names
        .column("source_file")?
        .str()?
        .iter()
        .flatten()
        .map(str::to_owned)
        .collect();
    let duplicate_exports: Vec<String> = filenames
        .iter()
        .filter(|name| {
            ["_pos_ms2.mgf", "_neg_ms2.mgf"].iter().any(|suffix| {
                name.strip_suffix(suffix)
                    .map(|prefix| {
                        filenames.contains(&format!(
                            "{prefix}{}",
                            suffix.replace("_ms2.mgf", "_msn.mgf")
                        ))
                    })
                    .unwrap_or(false)
            })
        })
        .cloned()
        .collect();
    let mut direct_paths = Vec::new();
    let mut recovered_paths = Vec::new();
    let mut statuses = BTreeMap::new();
    let mut audit = MsReadyAudit::new(Some(&options.output_path))?;
    let mut failures = Vec::new();
    let mut changes = Vec::new();
    for (index, offset) in (0..count.max(1)).step_by(options.batch_size).enumerate() {
        log(&options, &format!("Processing batch {}", index + 1))?;
        let mut data = scan(&normalized_path)?
            .slice((offset as i64, options.batch_size))
            .collect()?;
        if let Some(recovery_options) = &options.recovery {
            let mut structures = recovery_options.structures.clone();
            if let Some(path) = &options.pubchem_path {
                structures.push(path.clone());
            }
            let schema = data.schema();
            let label =
                if schema.contains("raw_precursor_type") && schema.contains("precursor_type") {
                    coalesce(&[col("raw_precursor_type"), col("precursor_type")])
                } else if schema.contains("raw_precursor_type") {
                    col("raw_precursor_type")
                } else if schema.contains("precursor_type") {
                    col("precursor_type")
                } else {
                    lit(NULL).cast(DataType::String)
                };
            let potential_loss = label.clone().str().contains(lit("-"), true).and(
                label
                    .str()
                    .replace_all(lit(" "), lit(""), true)
                    .neq(lit("[M-H]-")),
            );
            let mut recovery_input = data.clone().lazy().filter(
                col("mslevel")
                    .cast(DataType::Int64)
                    .gt_eq(lit(3_i64))
                    .or(col("mslevel")
                        .cast(DataType::Int64)
                        .eq(lit(2_i64))
                        .and(potential_loss)),
            );
            for source in &duplicate_exports {
                recovery_input = recovery_input.filter(col("source_file").neq(lit(source.clone())));
            }
            let recovery_input = recovery_input.collect()?;
            if recovery_input.height() > 0 {
                let recovered = recovery::recover_batch(
                    &recovery_input,
                    &structures,
                    recovery_options.max_cleavages,
                    options.molecular_ion_tolerance_ppm,
                )?;
                for (status, count) in recovered.statuses {
                    *statuses.entry(status).or_insert(0) += count;
                }
                if recovered.rows.height() > 0 {
                    let recovered_data = annotate(recovered.rows, &options)?;
                    let path = workspace.0.join(format!("recovered-{index}.parquet"));
                    sink(recovered_data.lazy(), &path)?;
                    recovered_paths.push(path);
                }
            }
        }
        if !options.prepared_library {
            if options.clean_identifiers {
                data = staging::capture_audit_smiles(data)?;
            }
            if let Some(path) = &options.pubchem_path {
                data = enrichment::enrich_with_pubchem(
                    data.lazy(),
                    path,
                    options.pubchem_fill_missing_only,
                )?
                .collect()?;
            }
        }
        if !options.prepared_library {
            if options.clean_identifiers {
                data = staging::snapshot_identifiers(data)?;
                let (standardized, failed) =
                    standardization::standardize_structures(data, &mut audit, offset)?;
                data = standardized;
                if failed.height() > 0 {
                    failures.push(failed);
                }
                if options.inchikey_changes_path.is_some() {
                    let changed = staging::identifier_changes(data.clone())?;
                    if changed.height() > 0 {
                        changes.push(changed);
                    }
                }
                data = staging::drop_original_identifiers(data);
                data = metadata::filter_invalid_entries(data.lazy())?.collect()?;
            }
            data = annotate(data, &options)?;
        }
        let path = workspace.0.join(format!("direct-{index}.parquet"));
        sink(data.lazy(), &path)?;
        direct_paths.push(path);
    }
    audit.finish()?;
    if !failures.is_empty() {
        staging::write_failure_report(failures, &failure_path.to_string_lossy())?;
    }
    if let Some(path) = &options.inchikey_changes_path {
        if !changes.is_empty() {
            staging::write_identifier_changes(changes, &path.to_string_lossy())?;
        }
    }
    let mut all_paths = direct_paths.clone();
    let mut recovery_report = None;
    if let Some(recovery_options) = &options.recovery {
        let mut reference = if recovery_options.compare_ms2 || recovery_options.reference.is_some()
        {
            if let Some(path) = &recovery_options.reference {
                if path
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("parquet"))
                    .unwrap_or(false)
                {
                    Some(scan(path)?)
                } else {
                    let reference_output = workspace.0.join("reference.parquet");
                    let mut reference_options = options.clone();
                    reference_options.files = reference_files(path)?;
                    reference_options.output_path = reference_output.clone();
                    reference_options.prepared_library = false;
                    reference_options.recovery = None;
                    reference_options.deduplicate = false;
                    reference_options.inchikey_changes_path = None;
                    reference_options.log_file = None;
                    prepare_inner(
                        reference_options,
                        &workspace.0.join("reference-failures.parquet"),
                    )?;
                    Some(scan(&reference_output)?)
                }
            } else {
                Some(union(
                    direct_paths
                        .iter()
                        .map(|p| scan(p))
                        .collect::<PolarsResult<Vec<_>>>()?,
                )?)
            }
        } else {
            None
        };
        if let Some(reference_plan) = reference.as_mut() {
            validation::check_reference(reference_plan)?;
            if !recovered_paths.is_empty() {
                let keys = union(
                    recovered_paths
                        .iter()
                        .map(|path| scan(path))
                        .collect::<PolarsResult<Vec<_>>>()?,
                )?
                .select([col("base_inchikey")])
                .filter(col("base_inchikey").is_not_null())
                .unique(None, UniqueKeepStrategy::Any);
                let filtered = reference_plan
                    .clone()
                    .with_row_index("_validation_reference_id", None)
                    .join(
                        keys,
                        [col("base_inchikey")],
                        [col("base_inchikey")],
                        JoinArgs::new(JoinType::Semi),
                    )?;
                let filtered_path = workspace.0.join("filtered-reference.parquet");
                sink(filtered, &filtered_path)?;
                *reference_plan = scan(&filtered_path)?;
            }
        }
        let mut report = report::RecoveryReport::default();
        for (index, path) in recovered_paths.iter().enumerate() {
            let data = validation::validate_batch(
                scan(path)?.collect()?,
                reference.as_ref(),
                options.ms2_tolerance_ppm,
            )?;
            report.observe(&data)?;
            let scored = workspace.0.join(format!("scored-{index}.parquet"));
            sink(data.lazy(), &scored)?;
            all_paths.push(scored);
        }
        let report_path = recovery_options
            .report_path
            .clone()
            .unwrap_or_else(|| options.output_path.with_extension("recovery.json"));
        recovery_report = Some((report, report_path));
    }
    let combined = union(
        all_paths
            .iter()
            .map(|p| scan(p))
            .collect::<PolarsResult<Vec<_>>>()?,
    )?;
    let fragment_ppm = if options.prepared_library {
        options.ms2_tolerance_ppm
    } else {
        options.normalized_fragment_tolerance_ppm
    };
    let (final_plan, _dedup_paths) = if options.deduplicate {
        let (plan, paths, _) = deduplication::deduplicate_spectra(
            combined,
            fragment_ppm,
            options.molecular_ion_tolerance_ppm,
            options.dedup_threshold,
            &workspace.0,
            "dedup",
        )?;
        (plan, paths)
    } else {
        (combined, Vec::new())
    };
    sink(final_plan, &options.output_path)?;
    let result = counts(&options.output_path)?;
    if let Some((report, report_path)) = recovery_report {
        let retained = scan(&options.output_path)?
            .filter(col("is_recovered_ms2").eq(lit(true)))
            .select([len()])
            .collect()?;
        let retained = retained.column("len")?.u32()?.get(0).unwrap_or(0) as usize;
        report.write(&report_path, &statuses, retained, &options)?;
    }
    log(
        &options,
        &format!(
            "Prepared {} spectra and {} structures",
            result.spectra, result.structures
        ),
    )?;
    Ok(result)
}
fn counts(path: &Path) -> PolarsResult<PreparationResult> {
    let data = scan(path)?
        .select([
            len().alias("spectra"),
            col("base_inchikey")
                .filter(col("base_inchikey").neq(lit("")))
                .drop_nulls()
                .n_unique()
                .alias("structures"),
        ])
        .collect()?;
    Ok(PreparationResult {
        spectra: data.column("spectra")?.u32()?.get(0).unwrap_or(0) as usize,
        structures: data.column("structures")?.u32()?.get(0).unwrap_or(0) as usize,
    })
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (files, output_path, prepared_library, raw_fragment_tolerance_ppm, normalized_fragment_tolerance_ppm, molecular_ion_tolerance_ppm, ms2_tolerance_ppm, includes_msn, pubchem_path, pubchem_fill_missing_only, min_explained_intensity, dedup_threshold, deduplicate, clean_identifiers, inchikey_changes_path, batch_size, recover_ms2, max_cleavages, compare_ms2, reference, recovery_report, structures))]
#[allow(clippy::too_many_arguments)]
pub fn native_prepare_library(
    py: Python<'_>,
    files: Vec<PathBuf>,
    output_path: PathBuf,
    prepared_library: bool,
    raw_fragment_tolerance_ppm: f64,
    normalized_fragment_tolerance_ppm: f64,
    molecular_ion_tolerance_ppm: f64,
    ms2_tolerance_ppm: f64,
    includes_msn: bool,
    pubchem_path: Option<PathBuf>,
    pubchem_fill_missing_only: bool,
    min_explained_intensity: Option<f64>,
    dedup_threshold: f64,
    deduplicate: bool,
    clean_identifiers: bool,
    inchikey_changes_path: Option<PathBuf>,
    batch_size: usize,
    recover_ms2: bool,
    max_cleavages: u8,
    compare_ms2: bool,
    reference: Option<PathBuf>,
    recovery_report: Option<PathBuf>,
    structures: Vec<PathBuf>,
) -> PyResult<(usize, usize)> {
    if !recover_ms2
        && (max_cleavages != 1
            || compare_ms2
            || reference.is_some()
            || recovery_report.is_some()
            || !structures.is_empty())
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Recovery options require recover_ms2=True",
        ));
    }
    let recovery = recover_ms2.then_some(RecoveryOptions {
        max_cleavages,
        compare_ms2: compare_ms2 || reference.is_some(),
        reference,
        report_path: recovery_report,
        structures,
    });
    let options = PreparationOptions {
        files,
        output_path,
        prepared_library,
        raw_fragment_tolerance_ppm,
        normalized_fragment_tolerance_ppm,
        molecular_ion_tolerance_ppm,
        ms2_tolerance_ppm,
        includes_msn,
        pubchem_path,
        pubchem_fill_missing_only,
        min_explained_intensity,
        dedup_threshold,
        deduplicate,
        clean_identifiers,
        inchikey_changes_path,
        log_file: None,
        recovery,
        batch_size,
    };
    let result = py
        .detach(move || prepare(options))
        .map_err(super::py_error)?;
    Ok((result.spectra, result.structures))
}
