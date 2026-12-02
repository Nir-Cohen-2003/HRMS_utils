//! Ordered detached fingerprint batches and native rectangular similarity.
use crate::FingerprintBatch;
use crate::{
    Fingerprint, Molecule, MorganFingerprintParams, SmilesParseParams, TopologicalFingerprintParams,
};
use std::{error::Error, fmt, sync::Arc};

#[derive(Debug, Clone, PartialEq)]
pub enum FingerprintConfig {
    Morgan(MorganFingerprintParams),
    Topological(TopologicalFingerprintParams),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FingerprintFamily {
    Morgan,
    Topological,
}

impl FingerprintConfig {
    pub fn morgan(params: MorganFingerprintParams) -> Self {
        Self::Morgan(params)
    }
    pub fn topological(params: TopologicalFingerprintParams) -> Self {
        Self::Topological(params)
    }
    pub fn family(&self) -> FingerprintFamily {
        match self {
            Self::Morgan(_) => FingerprintFamily::Morgan,
            Self::Topological(_) => FingerprintFamily::Topological,
        }
    }
    fn validate(&self) -> Result<(), BulkSimilarityError> {
        match self {
            Self::Morgan(params) => {
                cosmolkit_fingerprints::validate_morgan_batch_params(&params.generator).map_err(
                    |source| {
                        BulkSimilarityError::MorganConfig(crate::MorganReadError::Generator(source))
                    },
                )?;
                crate::MorganFingerprintGenerator::new(Some(&params.generator), None, None)
                    .map_err(BulkSimilarityError::MorganConfig)?;
                cosmolkit_fingerprints::validate_morgan_dense_output(&params.generator).map_err(
                    |source| {
                        BulkSimilarityError::MorganConfig(crate::MorganReadError::Generator(source))
                    },
                )?;
                Ok(())
            }
            Self::Topological(params) => params
                .validate()
                .map_err(BulkSimilarityError::TopologicalConfig),
        }
    }
}

/// Execution and tiling options for bulk similarity.
#[derive(Debug, Clone, PartialEq, Eq, cosmolkit_macros::Configuration)]
pub struct BulkSimilarityParams {
    /// Maximum inputs prepared per chunk.
    pub batch_size: usize,
    /// Maximum output tile rows.
    pub tile_rows: usize,
    /// Maximum output tile columns.
    pub tile_cols: usize,
    /// Optional worker count; None uses the ambient pool.
    pub n_jobs: Option<usize>,
    /// Display progress while processing tiles.
    pub progress_bar: bool,
}
impl Default for BulkSimilarityParams {
    fn default() -> Self {
        Self {
            batch_size: 256,
            tile_rows: 256,
            tile_cols: 1024,
            n_jobs: None,
            progress_bar: false,
        }
    }
}
impl BulkSimilarityParams {
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }
    pub fn tile_rows(&self) -> usize {
        self.tile_rows
    }
    pub fn tile_cols(&self) -> usize {
        self.tile_cols
    }
    pub fn n_jobs(&self) -> Option<usize> {
        self.n_jobs
    }
    pub fn progress_bar(&self) -> bool {
        self.progress_bar
    }
    fn validate(&self) -> Result<(), BulkSimilarityError> {
        for (name, value) in [
            ("batch_size", self.batch_size),
            ("tile_rows", self.tile_rows),
            ("tile_cols", self.tile_cols),
        ] {
            if value == 0 {
                return Err(BulkSimilarityError::InvalidParameter { name });
            }
        }
        if self.n_jobs == Some(0) {
            return Err(BulkSimilarityError::InvalidParameter { name: "n_jobs" });
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum BulkSimilarityError {
    InvalidParameter {
        name: &'static str,
    },
    MorganConfig(crate::MorganReadError),
    TopologicalConfig(crate::TopologicalFingerprintError),
    Execution(crate::BatchValidationError),
    IncompatibleConfigurations,
    MissingConfiguration {
        side: &'static str,
    },
    IncompatibleWidths {
        side: &'static str,
        index: usize,
        expected: u32,
        actual: u32,
    },
    SizeOverflow,
    Allocation,
    OutputAborted {
        completed_tiles: usize,
    },
    OutputFailure {
        completed_tiles: usize,
        source: Box<BulkSimilarityError>,
    },
    Fingerprint(crate::FingerprintError),
}
impl fmt::Display for BulkSimilarityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { name } => write!(f, "{name} must be positive"),
            Self::MorganConfig(source) => write!(f, "invalid Morgan configuration: {source}"),
            Self::TopologicalConfig(source) => {
                write!(f, "invalid topological configuration: {source}")
            }
            Self::Execution(source) => write!(f, "batch execution failed: {source}"),
            Self::IncompatibleConfigurations => f.write_str("fingerprint configurations differ"),
            Self::MissingConfiguration { side } => write!(
                f,
                "{side} fingerprint batch has no preparation configuration"
            ),
            Self::IncompatibleWidths {
                side,
                index,
                expected,
                actual,
            } => write!(
                f,
                "incompatible fingerprint width at {side}[{index}]: {actual}, expected {expected}"
            ),
            Self::SizeOverflow => f.write_str("similarity shape or tile size overflow"),
            Self::Allocation => f.write_str("similarity scratch allocation failed"),
            Self::OutputAborted { completed_tiles } => {
                write!(f, "output aborted after {completed_tiles} completed tiles")
            }
            Self::OutputFailure {
                completed_tiles,
                source,
            } => write!(
                f,
                "output failed after {completed_tiles} completed tiles: {source}"
            ),
            Self::Fingerprint(source) => write!(f, "fingerprint similarity failed: {source}"),
        }
    }
}
impl Error for BulkSimilarityError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::MorganConfig(source) => Some(source),
            Self::TopologicalConfig(source) => Some(source),
            Self::Execution(source) => Some(source),
            Self::Fingerprint(source) => Some(source),
            Self::OutputFailure { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FingerprintInputStage {
    Parse,
    Fingerprint,
    MissingFingerprint,
}
#[derive(Debug, Clone)]
pub enum FingerprintInputCause {
    Parse(Arc<crate::SmilesError>),
    Morgan(Arc<crate::MorganReadError>),
    Topological(Arc<crate::TopologicalFingerprintError>),
    MissingFingerprint,
}
#[derive(Debug, Clone)]
pub struct FingerprintInputFailure {
    index: usize,
    stage: FingerprintInputStage,
    input: Option<String>,
    family: FingerprintFamily,
    cause: FingerprintInputCause,
}
impl FingerprintInputFailure {
    pub fn index(&self) -> usize {
        self.index
    }
    pub fn stage(&self) -> FingerprintInputStage {
        self.stage
    }
    pub fn input(&self) -> Option<&str> {
        self.input.as_deref()
    }
    pub fn family(&self) -> FingerprintFamily {
        self.family
    }
    pub fn cause(&self) -> &FingerprintInputCause {
        &self.cause
    }
}
impl fmt::Display for FingerprintInputFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.cause {
            FingerprintInputCause::Parse(error) => error.fmt(f),
            FingerprintInputCause::Morgan(error) => error.fmt(f),
            FingerprintInputCause::Topological(error) => error.fmt(f),
            FingerprintInputCause::MissingFingerprint => f.write_str("missing fingerprint"),
        }
    }
}
impl Error for FingerprintInputFailure {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match &self.cause {
            FingerprintInputCause::Parse(error) => Some(error.as_ref()),
            FingerprintInputCause::Morgan(error) => Some(error.as_ref()),
            FingerprintInputCause::Topological(error) => Some(error.as_ref()),
            FingerprintInputCause::MissingFingerprint => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FingerprintBatchOrigin {
    Generated,
    CallerDeclared,
}
#[derive(Debug, Clone, PartialEq)]
pub struct FingerprintBatchMetadata {
    family: FingerprintFamily,
    configuration: serde_json::Value,
    parser: Option<SmilesParseParams>,
    origin: FingerprintBatchOrigin,
    actual_widths: Vec<Option<u32>>,
}
impl FingerprintBatchMetadata {
    pub fn family(&self) -> FingerprintFamily {
        self.family
    }
    pub fn configuration(&self) -> &serde_json::Value {
        &self.configuration
    }
    /// JSON-compatible explicit effective settings and provenance.
    pub fn to_dict(&self) -> serde_json::Value {
        let parser = self.parser.as_ref().map(|value| {
            serde_json::json!({
                "sanitize": value.sanitize, "allow_cxsmiles": value.allow_cxsmiles,
                "strict_cxsmiles": value.strict_cxsmiles, "parse_name": value.parse_name,
                "remove_hydrogens": value.remove_hs, "skip_cleanup": value.skip_cleanup,
                "debug_parse": value.debug_parse, "replacements": value.replacements,
            })
        });
        serde_json::json!({
            "schema_version": 1, "cosmolkit_version": crate::version(),
            "family": match self.family { FingerprintFamily::Morgan => "morgan", FingerprintFamily::Topological => "topological" },
            "parameters": self.configuration, "parser": parser,
            "origin": match self.origin { FingerprintBatchOrigin::Generated => "generated", FingerprintBatchOrigin::CallerDeclared => "caller_declared" },
            "actual_widths": self.actual_widths,
        })
    }
    pub fn parser(&self) -> Option<&SmilesParseParams> {
        self.parser.as_ref()
    }
    pub fn origin(&self) -> FingerprintBatchOrigin {
        self.origin
    }
    pub fn actual_widths(&self) -> &[Option<u32>] {
        &self.actual_widths
    }
}
#[derive(Debug, Clone)]
pub(crate) struct BatchPreparation {
    errors: Vec<FingerprintInputFailure>,
    metadata: FingerprintBatchMetadata,
}
impl BatchPreparation {
    pub(crate) fn select(&self, indices: &[usize]) -> Self {
        let metadata = FingerprintBatchMetadata {
            family: self.metadata.family,
            configuration: self.metadata.configuration.clone(),
            parser: self.metadata.parser.clone(),
            origin: self.metadata.origin,
            actual_widths: indices
                .iter()
                .map(|&i| self.metadata.actual_widths[i])
                .collect(),
        };
        let errors = indices
            .iter()
            .enumerate()
            .flat_map(|(index, &original)| {
                let start = self.errors.partition_point(|error| error.index < original);
                let end = self.errors.partition_point(|error| error.index <= original);
                self.errors[start..end].iter().map(move |error| {
                    let mut error = error.clone();
                    error.index = index;
                    error
                })
            })
            .collect();
        Self { errors, metadata }
    }
}
impl crate::FingerprintBatch {
    pub fn fingerprints(&self) -> &[Option<Fingerprint>] {
        self.values()
    }
    pub fn errors(&self) -> &[FingerprintInputFailure] {
        self.preparation.as_ref().map_or(&[], |p| &p.errors)
    }
    pub fn metadata(&self) -> Option<&FingerprintBatchMetadata> {
        self.preparation.as_ref().map(|p| &p.metadata)
    }
    pub fn valid_mask(&self) -> Vec<bool> {
        self.values().iter().map(Option::is_some).collect()
    }

    pub fn from_smiles(
        smiles: &[String],
        config: &FingerprintConfig,
        parse_params: &SmilesParseParams,
        execution: &BulkSimilarityParams,
    ) -> Result<Self, BulkSimilarityError> {
        execution.validate()?;
        config.validate()?;
        let executor = cosmolkit_batch::IndexedExecutor::new(execution.n_jobs)
            .map_err(BulkSimilarityError::Execution)?;
        Self::prepare(smiles, config, parse_params, execution, &executor)
    }
    fn prepare(
        smiles: &[String],
        config: &FingerprintConfig,
        parser: &SmilesParseParams,
        execution: &BulkSimilarityParams,
        executor: &cosmolkit_batch::IndexedExecutor,
    ) -> Result<Self, BulkSimilarityError> {
        let mut fingerprints = Vec::new();
        fingerprints
            .try_reserve_exact(smiles.len())
            .map_err(|_| BulkSimilarityError::Allocation)?;
        let mut errors = Vec::new();
        let progress = execution.progress_bar.then(|| {
            cosmolkit_batch::BatchProgressBar::new(smiles.len(), "Preparing fingerprints")
        });
        for (chunk_index, chunk) in smiles.chunks(execution.batch_size).enumerate() {
            let offset = chunk_index
                .checked_mul(execution.batch_size)
                .ok_or(BulkSimilarityError::SizeOverflow)?;
            let results = executor.run_indexed(chunk.len(), None, "Preparing fingerprints", |i| {
                let input = &chunk[i];
                let result = (|| {
                    let molecule = Molecule::from_smiles_with_params(input, parser)
                        .map_err(|error| FingerprintInputCause::Parse(Arc::new(error)))?;
                    match config {
                        FingerprintConfig::Morgan(params) => molecule
                            .fingerprint_morgan_with_params(params, None)
                            .map_err(|error| FingerprintInputCause::Morgan(Arc::new(error))),
                        FingerprintConfig::Topological(params) => molecule
                            .fingerprint_topological_with_params(params)
                            .map_err(|error| FingerprintInputCause::Topological(Arc::new(error))),
                    }
                })();
                if let Some(progress) = &progress {
                    progress.inc(1);
                }
                result
            });
            for (i, result) in results.into_iter().enumerate() {
                match result {
                    Ok(fingerprint) => fingerprints.push(Some(fingerprint)),
                    Err(cause) => {
                        let index = offset + i;
                        let stage = if matches!(&cause, FingerprintInputCause::Parse(_)) {
                            FingerprintInputStage::Parse
                        } else {
                            FingerprintInputStage::Fingerprint
                        };
                        errors.push(FingerprintInputFailure {
                            index,
                            stage,
                            input: Some(smiles[index].clone()),
                            family: config.family(),
                            cause,
                        });
                        fingerprints.push(None);
                    }
                }
            }
        }
        if let Some(progress) = progress {
            progress.finish();
        }
        Ok(Self::finish(
            fingerprints,
            errors,
            config,
            Some(parser.clone()),
            FingerprintBatchOrigin::Generated,
        ))
    }
    pub fn from_fingerprints(
        fingerprints: &[Option<Fingerprint>],
        config: &FingerprintConfig,
    ) -> Result<Self, BulkSimilarityError> {
        config.validate()?;
        let errors = fingerprints
            .iter()
            .enumerate()
            .filter_map(|(index, fp)| {
                fp.is_none().then_some(FingerprintInputFailure {
                    index,
                    stage: FingerprintInputStage::MissingFingerprint,
                    input: None,
                    family: config.family(),
                    cause: FingerprintInputCause::MissingFingerprint,
                })
            })
            .collect();
        Ok(Self::finish(
            fingerprints.to_vec(),
            errors,
            config,
            None,
            FingerprintBatchOrigin::CallerDeclared,
        ))
    }
    fn finish(
        fingerprints: Vec<Option<Fingerprint>>,
        errors: Vec<FingerprintInputFailure>,
        config: &FingerprintConfig,
        parser: Option<SmilesParseParams>,
        origin: FingerprintBatchOrigin,
    ) -> Self {
        // Capture the caller's borrowed query graphs before any source-defined
        // recursive QueryGraph clone can discard nested metadata.
        let configuration = fingerprint_configuration_metadata(config);
        let actual_widths = fingerprints
            .iter()
            .map(|fp| fp.as_ref().map(Fingerprint::n_bits))
            .collect();
        let mut batch = Self::from_calculation(fingerprints, 0);
        batch.preparation = Some(BatchPreparation {
            errors,
            metadata: FingerprintBatchMetadata {
                family: config.family(),
                configuration,
                parser,
                origin,
                actual_widths,
            },
        });
        batch
    }
}

fn fingerprint_configuration_metadata(config: &FingerprintConfig) -> serde_json::Value {
    match config {
        FingerprintConfig::Morgan(params) => {
            let invariants = match &params.invariants {
                crate::MorganInvariants::Connectivity => serde_json::json!({"kind":"connectivity"}),
                crate::MorganInvariants::Features => serde_json::json!({"kind":"features"}),
                crate::MorganInvariants::FeaturePatterns(patterns) => serde_json::json!({
                    "kind":"feature_patterns",
                    "patterns":cosmolkit_fingerprints::morgan_feature_patterns_parameter_metadata(patterns),
                }),
            };
            let generator = &params.generator;
            serde_json::json!({
                "generator": { "radius": generator.radius, "include_chirality": generator.include_chirality,
                    "use_bond_types": generator.use_bond_types, "include_ring_membership": generator.include_ring_membership,
                    "only_nonzero_invariants": generator.only_nonzero_invariants,
                    "include_redundant_environments": generator.include_redundant_environments,
                    "fp_size": generator.fp_size, "count_simulation": generator.count_simulation,
                    "count_bounds": generator.count_bounds, "bits_per_feature": generator.bits_per_feature },
                "from_atoms": params.from_atoms, "ignore_atoms": params.ignore_atoms,
                "custom_atom_invariants": params.custom_atom_invariants,
                "custom_bond_invariants": params.custom_bond_invariants,
                "conformer_id": params.conformer_id, "invariants": invariants,
            })
        }
        FingerprintConfig::Topological(params) => serde_json::json!({
            "min_path": params.min_path, "max_path": params.max_path, "fp_size": params.fp_size,
            "num_bits_per_feature": params.num_bits_per_feature, "use_hs": params.use_hs,
            "target_density": params.target_density, "target_density_bits": format!("0x{:016x}", params.target_density.to_bits()),
            "min_size": params.min_size, "branched_paths": params.branched_paths,
            "use_bond_order": params.use_bond_order, "atom_invariants": params.atom_invariants,
            "from_atoms": params.from_atoms, "ignore_atoms": params.ignore_atoms,
        }),
    }
}

/// One owned row-major f32 output tile, delivered synchronously to the sink.
#[derive(Debug)]
pub struct SimilarityTile {
    row_offset: usize,
    column_offset: usize,
    rows: usize,
    columns: usize,
    values: Vec<f32>,
}
impl SimilarityTile {
    pub fn row_offset(&self) -> usize {
        self.row_offset
    }
    pub fn column_offset(&self) -> usize {
        self.column_offset
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn columns(&self) -> usize {
        self.columns
    }
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// Ordered input evidence and controls for a completed rectangular calculation.
#[derive(Debug, Clone)]
pub struct BulkSimilaritySummary {
    shape: (usize, usize),
    row_mask: Vec<bool>,
    column_mask: Vec<bool>,
    left_errors: Vec<FingerprintInputFailure>,
    right_errors: Vec<FingerprintInputFailure>,
    left_metadata: FingerprintBatchMetadata,
    right_metadata: FingerprintBatchMetadata,
    execution: BulkSimilarityParams,
    effective_n_jobs: usize,
    effective_width: Option<u32>,
    completed_tiles: usize,
}
impl BulkSimilaritySummary {
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }
    pub fn row_mask(&self) -> &[bool] {
        &self.row_mask
    }
    pub fn column_mask(&self) -> &[bool] {
        &self.column_mask
    }
    pub fn left_errors(&self) -> &[FingerprintInputFailure] {
        &self.left_errors
    }
    pub fn right_errors(&self) -> &[FingerprintInputFailure] {
        &self.right_errors
    }
    pub fn left_metadata(&self) -> &FingerprintBatchMetadata {
        &self.left_metadata
    }
    pub fn right_metadata(&self) -> &FingerprintBatchMetadata {
        &self.right_metadata
    }
    pub fn execution(&self) -> &BulkSimilarityParams {
        &self.execution
    }
    pub fn effective_n_jobs(&self) -> usize {
        self.effective_n_jobs
    }
    pub fn effective_width(&self) -> Option<u32> {
        self.effective_width
    }
    pub fn completed_tiles(&self) -> usize {
        self.completed_tiles
    }
    pub fn dtype(&self) -> &'static str {
        "float32"
    }
    pub fn layout(&self) -> &'static str {
        "C"
    }
    pub fn invalid_value(&self) -> &'static str {
        "NaN"
    }
}

fn validated_width(
    left: &FingerprintBatch,
    right: &FingerprintBatch,
) -> Result<Option<u32>, BulkSimilarityError> {
    let mut width = None;
    for (side, batch) in [("left", left), ("right", right)] {
        for (index, fingerprint) in batch.values.iter().enumerate() {
            if let Some(fingerprint) = fingerprint {
                let actual = fingerprint.n_bits();
                match width {
                    Some(expected) if actual != expected => {
                        return Err(BulkSimilarityError::IncompatibleWidths {
                            side,
                            index,
                            expected,
                            actual,
                        });
                    }
                    None => width = Some(actual),
                    Some(_) => {}
                }
            }
        }
    }
    Ok(width)
}

#[cfg(test)]
thread_local! {
    // Current tiles, peak concurrent tiles, peak resident f32 capacity.
    static TILE_TEST_COUNTS: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
}
#[cfg(test)]
struct TileTestGuard;
#[cfg(test)]
impl TileTestGuard {
    fn new() -> Self {
        TILE_TEST_COUNTS.with(|counts| {
            let (current, peak, payload) = counts.get();
            counts.set((current + 1, peak.max(current + 1), payload));
        });
        Self
    }
    fn record_payload(elements: usize) {
        TILE_TEST_COUNTS.with(|counts| {
            let (current, peak, payload) = counts.get();
            counts.set((current, peak, payload.max(elements)));
        });
    }
}
#[cfg(test)]
impl Drop for TileTestGuard {
    fn drop(&mut self) {
        TILE_TEST_COUNTS.with(|counts| {
            let (current, peak, payload) = counts.get();
            counts.set((current - 1, peak, payload));
        });
    }
}

/// Compute one tile at a time and synchronously deliver it to `output`.
/// Request validation occurs before the first sink invocation. A sink error
/// reports completed tiles; earlier writes are not rolled back.
pub fn cross_similarity(
    left: &FingerprintBatch,
    right: &FingerprintBatch,
    params: &BulkSimilarityParams,
    output: &mut dyn FnMut(&SimilarityTile) -> Result<(), BulkSimilarityError>,
) -> Result<BulkSimilaritySummary, BulkSimilarityError> {
    // Native rectangular orchestration calls the owner scalar-equivalent row
    // kernel, without claiming a source bulk implementation. Complexity is
    // O(N*M*packed_words), at most two tile payloads in scratch, and one pool.
    params.validate()?;
    let executor = cosmolkit_batch::IndexedExecutor::new(params.n_jobs)
        .map_err(BulkSimilarityError::Execution)?;
    cross_similarity_with_executor(left, right, params, output, &executor)
}

/// Prepare both text axes with one executor and score them through the same tile sink.
pub fn cross_similarity_smiles(
    left_smiles: &[String],
    right_smiles: &[String],
    config: &FingerprintConfig,
    parse_params: &SmilesParseParams,
    params: &BulkSimilarityParams,
    output: &mut dyn FnMut(&SimilarityTile) -> Result<(), BulkSimilarityError>,
) -> Result<BulkSimilaritySummary, BulkSimilarityError> {
    params.validate()?;
    config.validate()?;
    let executor = cosmolkit_batch::IndexedExecutor::new(params.n_jobs)
        .map_err(BulkSimilarityError::Execution)?;
    let left = FingerprintBatch::prepare(left_smiles, config, parse_params, params, &executor)?;
    let right = FingerprintBatch::prepare(right_smiles, config, parse_params, params, &executor)?;
    cross_similarity_with_executor(&left, &right, params, output, &executor)
}

#[cfg(test)]
thread_local! {
    static FAIL_TILE_ALLOCATION_AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn cross_similarity_with_executor(
    left: &FingerprintBatch,
    right: &FingerprintBatch,
    params: &BulkSimilarityParams,
    output: &mut dyn FnMut(&SimilarityTile) -> Result<(), BulkSimilarityError>,
    executor: &cosmolkit_batch::IndexedExecutor,
) -> Result<BulkSimilaritySummary, BulkSimilarityError> {
    let left_metadata = left
        .metadata()
        .ok_or(BulkSimilarityError::MissingConfiguration { side: "left" })?;
    let right_metadata = right
        .metadata()
        .ok_or(BulkSimilarityError::MissingConfiguration { side: "right" })?;
    if left_metadata.family != right_metadata.family
        || left_metadata.configuration != right_metadata.configuration
    {
        return Err(BulkSimilarityError::IncompatibleConfigurations);
    }
    let width = validated_width(left, right)?;
    let (rows, columns) = (left.len(), right.len());
    rows.checked_mul(columns)
        .ok_or(BulkSimilarityError::SizeOverflow)?;
    rows.min(params.tile_rows)
        .checked_mul(columns.min(params.tile_cols))
        .and_then(|size| size.checked_mul(8))
        .ok_or(BulkSimilarityError::SizeOverflow)?;
    let row_tiles = rows / params.tile_rows + usize::from(rows % params.tile_rows != 0);
    let column_tiles = columns / params.tile_cols + usize::from(columns % params.tile_cols != 0);
    let total_tiles = row_tiles
        .checked_mul(column_tiles)
        .ok_or(BulkSimilarityError::SizeOverflow)?;
    let progress = params
        .progress_bar
        .then(|| cosmolkit_batch::BatchProgressBar::new(total_tiles, "Scoring similarity tiles"));
    let mut completed_tiles = 0;
    let result = (|| {
        let mut row_offset = 0;
        while row_offset < rows {
            let tile_rows = (rows - row_offset).min(params.tile_rows);
            let mut column_offset = 0;
            while column_offset < columns {
                #[cfg(test)]
                if FAIL_TILE_ALLOCATION_AFTER.with(|index| index.get() == Some(completed_tiles)) {
                    return Err(BulkSimilarityError::Allocation);
                }
                #[cfg(test)]
                let _tile_guard = TileTestGuard::new();
                let tile_columns = (columns - column_offset).min(params.tile_cols);
                let score_rows =
                    executor.run_indexed(tile_rows, None, "Scoring similarity rows", |local_row| {
                        let mut values = Vec::new();
                        values
                            .try_reserve_exact(tile_columns)
                            .map_err(|_| BulkSimilarityError::Allocation)?;
                        values.resize(tile_columns, f32::NAN);
                        cosmolkit_fingerprints::similarity::tanimoto_row(
                            left.values[row_offset + local_row].as_ref(),
                            &right.values[column_offset..column_offset + tile_columns],
                            &mut values,
                        )
                        .map_err(BulkSimilarityError::Fingerprint)?;
                        Ok::<_, BulkSimilarityError>(values)
                    });
                let capacity = tile_rows
                    .checked_mul(tile_columns)
                    .ok_or(BulkSimilarityError::SizeOverflow)?;
                let mut values = Vec::new();
                values
                    .try_reserve_exact(capacity)
                    .map_err(|_| BulkSimilarityError::Allocation)?;
                #[cfg(test)]
                TileTestGuard::record_payload(
                    values.capacity()
                        + score_rows
                            .iter()
                            .filter_map(|row| row.as_ref().ok())
                            .map(Vec::capacity)
                            .sum::<usize>(),
                );
                for row in score_rows {
                    values.extend(row?);
                }
                let tile = SimilarityTile {
                    row_offset,
                    column_offset,
                    rows: tile_rows,
                    columns: tile_columns,
                    values,
                };
                output(&tile).map_err(|source| BulkSimilarityError::OutputFailure {
                    completed_tiles,
                    source: Box::new(source),
                })?;
                completed_tiles += 1;
                if let Some(progress) = &progress {
                    progress.inc(1);
                }
                column_offset += tile_columns;
            }
            row_offset += tile_rows;
        }
        Ok(BulkSimilaritySummary {
            shape: (rows, columns),
            row_mask: left.valid_mask(),
            column_mask: right.valid_mask(),
            left_errors: left.errors().to_vec(),
            right_errors: right.errors().to_vec(),
            left_metadata: left_metadata.clone(),
            right_metadata: right_metadata.clone(),
            execution: params.clone(),
            effective_n_jobs: executor.thread_count(),
            effective_width: width,
            completed_tiles,
        })
    })();
    if let Some(progress) = progress {
        progress.finish();
    }
    result.map_err(|error| {
        if completed_tiles > 0 && !matches!(error, BulkSimilarityError::OutputFailure { .. }) {
            BulkSimilarityError::OutputFailure {
                completed_tiles,
                source: Box::new(error),
            }
        } else {
            error
        }
    })
}

#[cfg(test)]
mod tile_tests {
    use super::*;
    #[test]
    fn late_allocation_failure_retains_original_category_and_committed_tiles() {
        let config = FingerprintConfig::morgan(MorganFingerprintParams::default());
        let batch =
            FingerprintBatch::from_fingerprints(&vec![Some(Fingerprint::new(64)); 3], &config)
                .unwrap();
        let params = BulkSimilarityParams {
            tile_rows: 1,
            tile_cols: 1,
            n_jobs: Some(1),
            ..Default::default()
        };
        FAIL_TILE_ALLOCATION_AFTER.with(|index| index.set(Some(2)));
        let mut committed = 0;
        let error = cross_similarity(&batch, &batch, &params, &mut |_| {
            committed += 1;
            Ok(())
        })
        .unwrap_err();
        FAIL_TILE_ALLOCATION_AFTER.with(|index| index.set(None));
        assert_eq!(committed, 2);
        assert!(
            matches!(error, BulkSimilarityError::OutputFailure { completed_tiles: 2, source } if matches!(*source, BulkSimilarityError::Allocation))
        );
    }

    #[test]
    fn native_tiles_have_one_inflight_and_bounded_payload() {
        let config = FingerprintConfig::morgan(MorganFingerprintParams::default());
        let left =
            FingerprintBatch::from_fingerprints(&vec![Some(Fingerprint::new(64)); 7], &config)
                .unwrap();
        let right =
            FingerprintBatch::from_fingerprints(&vec![Some(Fingerprint::new(64)); 9], &config)
                .unwrap();
        let params = BulkSimilarityParams {
            tile_rows: 3,
            tile_cols: 4,
            n_jobs: Some(2),
            ..Default::default()
        };
        TILE_TEST_COUNTS.with(|counts| counts.set((0, 0, 0)));
        let mut calls = 0;
        let summary = cross_similarity(&left, &right, &params, &mut |tile| {
            calls += 1;
            assert_eq!(tile.values.len(), tile.rows * tile.columns);
            assert!(tile.values.iter().all(|score| *score == 0.0));
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, 9);
        assert_eq!(summary.completed_tiles(), 9);
        TILE_TEST_COUNTS.with(|counts| {
            let (current, peak_tiles, peak_payload) = counts.get();
            assert_eq!(current, 0);
            assert_eq!(peak_tiles, 1);
            assert!(peak_payload <= 2 * 3 * 4);
        });
    }
    fn make(bits: &[u32], width: u32) -> Fingerprint {
        let mut value = Fingerprint::new(width);
        for bit in bits {
            value.set_bit(*bit).unwrap();
        }
        value
    }
    #[test]
    fn rectangular_tiles_match_scalar_masks_and_order_across_pools() {
        let config = FingerprintConfig::morgan(MorganFingerprintParams::default());
        let left_fps = vec![
            Some(make(&[0, 64], 65)),
            None,
            Some(make(&[], 65)),
            Some(make(&[1, 3, 64], 65)),
        ];
        let right_fps = vec![
            Some(make(&[0], 65)),
            Some(make(&[], 65)),
            None,
            Some(make(&[0, 1, 64], 65)),
            Some(make(&[3], 65)),
        ];
        let left = FingerprintBatch::from_fingerprints(&left_fps, &config).unwrap();
        let right = FingerprintBatch::from_fingerprints(&right_fps, &config).unwrap();
        for (tile_rows, tile_cols, jobs) in [(1, 1, Some(1)), (2, 3, Some(2)), (3, 4, None)] {
            let params = BulkSimilarityParams {
                tile_rows,
                tile_cols,
                n_jobs: jobs,
                ..Default::default()
            };
            let mut scores = vec![f32::INFINITY; left.len() * right.len()];
            let summary = cross_similarity(&left, &right, &params, &mut |tile| {
                for r in 0..tile.rows {
                    for c in 0..tile.columns {
                        scores[(tile.row_offset + r) * right.len() + tile.column_offset + c] =
                            tile.values[r * tile.columns + c];
                    }
                }
                Ok(())
            })
            .unwrap();
            assert_eq!(summary.shape(), (4, 5));
            assert_eq!(summary.row_mask(), &[true, false, true, true]);
            assert_eq!(summary.column_mask(), &[true, true, false, true, true]);
            assert_eq!(summary.left_errors()[0].index(), 1);
            assert_eq!(summary.right_errors()[0].index(), 2);
            assert_eq!(summary.effective_width(), Some(65));
            for (i, l) in left_fps.iter().enumerate() {
                for (j, r) in right_fps.iter().enumerate() {
                    let value = scores[i * right.len() + j];
                    match (l, r) {
                        (Some(l), Some(r)) => assert_eq!(value, l.tanimoto(r).unwrap() as f32),
                        _ => assert!(value.is_nan()),
                    }
                }
            }
        }
    }
    #[test]
    fn request_errors_never_invoke_sink_even_when_axis_is_empty() {
        let config = FingerprintConfig::morgan(MorganFingerprintParams::default());
        let other_config = FingerprintConfig::topological(TopologicalFingerprintParams::default());
        let empty = FingerprintBatch::from_fingerprints(&[], &config).unwrap();
        let mixed = FingerprintBatch::from_fingerprints(
            &[Some(make(&[], 64)), Some(make(&[], 65))],
            &config,
        )
        .unwrap();
        let other = FingerprintBatch::from_fingerprints(&[], &other_config).unwrap();
        let mut calls = 0;
        let mut sink = |_: &SimilarityTile| {
            calls += 1;
            Ok(())
        };
        assert!(matches!(
            cross_similarity(&empty, &mixed, &Default::default(), &mut sink),
            Err(BulkSimilarityError::IncompatibleWidths {
                side: "right",
                index: 1,
                expected: 64,
                actual: 65
            })
        ));
        assert!(matches!(
            cross_similarity(&empty, &other, &Default::default(), &mut sink),
            Err(BulkSimilarityError::IncompatibleConfigurations)
        ));
        assert!(matches!(
            cross_similarity(
                &empty,
                &empty,
                &BulkSimilarityParams {
                    n_jobs: Some(0),
                    ..Default::default()
                },
                &mut sink
            ),
            Err(BulkSimilarityError::InvalidParameter { name: "n_jobs" })
        ));
        assert!(matches!(
            cross_similarity(
                &empty,
                &empty,
                &BulkSimilarityParams {
                    tile_rows: 0,
                    ..Default::default()
                },
                &mut sink
            ),
            Err(BulkSimilarityError::InvalidParameter { name: "tile_rows" })
        ));
        let summary = cross_similarity(&empty, &empty, &Default::default(), &mut sink).unwrap();
        assert_eq!(summary.shape(), (0, 0));
        assert_eq!(summary.effective_width(), None);
        assert_eq!(summary.completed_tiles(), 0);
        assert_eq!(calls, 0);
    }
    #[test]
    fn sink_failure_keeps_completed_tile_count_and_cause() {
        let config = FingerprintConfig::morgan(MorganFingerprintParams::default());
        let values = FingerprintBatch::from_fingerprints(
            &[Some(make(&[0], 8)), Some(make(&[1], 8))],
            &config,
        )
        .unwrap();
        let params = BulkSimilarityParams {
            tile_rows: 1,
            tile_cols: 1,
            ..Default::default()
        };
        let mut calls = 0;
        let error = cross_similarity(&values, &values, &params, &mut |_| {
            calls += 1;
            if calls == 3 {
                Err(BulkSimilarityError::OutputAborted { completed_tiles: 2 })
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!(calls, 3);
        assert!(
            matches!(error, BulkSimilarityError::OutputFailure { completed_tiles: 2, ref source } if matches!(source.as_ref(), BulkSimilarityError::OutputAborted { completed_tiles: 2 }))
        );
        assert!(error.source().is_some());
    }
}
