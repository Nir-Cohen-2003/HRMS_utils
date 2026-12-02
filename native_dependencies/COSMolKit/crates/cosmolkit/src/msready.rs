//! Shared-borrow bridge to the detached Native MSReady owner.
use crate::{Molecule, MsReadyFailure, MsReadyParams, MsReadyResult};

impl Molecule {
    /// Derives stereo-free, isotope-preserving MSReady products with default limits.
    ///
    /// Returns detached values, never live molecules, and leaves all input blocks
    /// and runtime caches unchanged. This finite Native profile does not claim
    /// historical KNIME/Indigo/EPA equivalence. Requires opt-in `cap-msready`.
    pub fn with_msready(&self) -> Result<MsReadyResult, MsReadyFailure> {
        self.with_msready_with_params(&MsReadyParams::default())
    }

    /// Derives MSReady products with archival metadata and explicit resource limits.
    ///
    /// Chemistry is frozen by the profile. `MsReadyParams::max_edits` counts
    /// committed edits across all stages/components of the original input.
    /// `MsReadyParams::max_matches_per_sweep` is not an input-wide candidate cap:
    /// one group sweep pools all six appearances and their rematches; a separate
    /// proton sweep pools internal/reservoir phases and their rematches. The
    /// initial disconnection scan is its own sweep. New component/group/proton
    /// sweeps reset candidate counts, never the accumulated edit count.
    ///
    /// A failure retains original input and completed evidence; it does not
    /// return a partial successful collection.
    pub fn with_msready_with_params(
        &self,
        params: &MsReadyParams,
    ) -> Result<MsReadyResult, MsReadyFailure> {
        cosmolkit_msready::standardize(self.topology(), self.properties(), params)
    }
}

/// Standardizes the actual SMILES text through the Native owner parser.
pub fn msready_from_smiles(
    smiles: &str,
    params: &MsReadyParams,
) -> Result<MsReadyResult, MsReadyFailure> {
    cosmolkit_msready::standardize_smiles(smiles, params)
}

#[cfg(feature = "cap-batch")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MsReadyBatchInputParams {
    Shared(MsReadyParams),
    PerInput(Vec<MsReadyParams>),
}

#[cfg(feature = "cap-batch")]
/// Execution options for an MSReady batch.
#[derive(Clone, Debug, Default, PartialEq, Eq, cosmolkit_macros::Configuration)]
pub struct MsReadyBatchParams {
    /// Optional worker count; None uses the ambient pool.
    pub n_jobs: Option<usize>,
    /// Display progress while processing inputs.
    pub progress_bar: bool,
}

#[cfg(feature = "cap-batch")]
#[derive(Clone, Debug, PartialEq)]
pub struct MsReadyBatchRecord {
    pub index: usize,
    pub result: Option<MsReadyResult>,
    pub error: Option<MsReadyFailure>,
}

#[cfg(feature = "cap-batch")]
#[derive(Clone, Debug, PartialEq)]
pub struct MsReadyBatchResult {
    pub records: Vec<MsReadyBatchRecord>,
    pub valid_mask: Vec<bool>,
}

#[cfg(feature = "cap-batch")]
impl MsReadyBatchParams {
    pub fn n_jobs(&self) -> Option<usize> {
        self.n_jobs
    }
    pub fn progress_bar(&self) -> bool {
        self.progress_bar
    }
}

#[cfg(feature = "cap-batch")]
impl MsReadyBatchRecord {
    pub fn index(&self) -> usize {
        self.index
    }
    pub fn result(&self) -> Option<&MsReadyResult> {
        self.result.as_ref()
    }
    pub fn error(&self) -> Option<&MsReadyFailure> {
        self.error.as_ref()
    }
}

#[cfg(feature = "cap-batch")]
impl MsReadyBatchResult {
    pub fn records(&self) -> &[MsReadyBatchRecord] {
        &self.records
    }
    pub fn valid_mask(&self) -> &[bool] {
        &self.valid_mask
    }
}

/// Standardizes every input in order, retaining individual native failures.
#[cfg(feature = "cap-batch")]
pub fn msready_from_smiles_list(
    smiles: &[String],
    params: &MsReadyBatchInputParams,
    execution: &MsReadyBatchParams,
) -> Result<MsReadyBatchResult, crate::BatchValidationError> {
    if let MsReadyBatchInputParams::PerInput(per_input) = params {
        if per_input.len() != smiles.len() {
            return Err(crate::BatchValidationError::parameter(
                "params",
                "per-input parameters must match the input length",
            ));
        }
    }
    let executor = cosmolkit_batch::IndexedExecutor::new(execution.n_jobs)?;
    let records = executor.run_indexed(
        smiles.len(),
        Some(execution.progress_bar),
        "MSReady",
        |index| {
            let row_params = match params {
                MsReadyBatchInputParams::Shared(shared) => shared,
                MsReadyBatchInputParams::PerInput(per_input) => &per_input[index],
            };
            match msready_from_smiles(&smiles[index], row_params) {
                Ok(result) => MsReadyBatchRecord {
                    index,
                    result: Some(result),
                    error: None,
                },
                Err(error) => MsReadyBatchRecord {
                    index,
                    result: None,
                    error: Some(error),
                },
            }
        },
    );
    let valid_mask = records
        .iter()
        .map(|record| record.result.is_some())
        .collect();
    Ok(MsReadyBatchResult {
        records,
        valid_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn shared_borrow_preserves_all_four_runtime_blocks_on_success_and_failure() {
        let mut builder = crate::MoleculeBuilder::new();
        builder.add_atom(crate::AtomSpec::new(crate::Element::C));
        let molecule = builder.build().unwrap();
        let peer = molecule.clone();
        let topology = molecule.topology_arc_runtime();
        let coordinates = molecule.coordinates_arc_runtime();
        let properties = molecule.properties_arc_runtime();
        let cache = molecule.derived_cache_arc_runtime();
        let original_topology = molecule.topology().clone();
        let original_properties = molecule.properties().clone();
        molecule.with_msready().unwrap();
        molecule
            .with_msready_with_params(&MsReadyParams {
                max_edits: 0,
                ..Default::default()
            })
            .unwrap_err();
        for value in [&molecule, &peer] {
            assert!(Arc::ptr_eq(&topology, &value.topology_arc_runtime()));
            assert!(Arc::ptr_eq(&coordinates, &value.coordinates_arc_runtime()));
            assert!(Arc::ptr_eq(&properties, &value.properties_arc_runtime()));
            assert!(Arc::ptr_eq(&cache, &value.derived_cache_arc_runtime()));
            assert_eq!(value.topology(), &original_topology);
            assert_eq!(value.properties(), &original_properties);
        }
    }
}
