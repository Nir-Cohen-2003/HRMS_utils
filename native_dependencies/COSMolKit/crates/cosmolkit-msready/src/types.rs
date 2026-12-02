use cosmolkit_model::{MoleculeProperties, TopologyBlock, TopologyMapping};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsReadyStage {
    Input,
    Validation,
    Disconnection,
    Exclusion,
    Normalization,
    Finalization,
    Identifier,
    Accounting,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsReadyFailureKind {
    InvalidInput,
    InvalidValence,
    UnsupportedChemistry,
    UnsupportedIdentifier,
    InvariantViolation,
    OwnerError,
    TransformationLimit,
    TransformationCycle,
}

/// All atom/bond rows refer to the immutable original input, not fragment rows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MsReadyLocation {
    pub input_component: Option<usize>,
    pub component_index: Option<usize>,
    pub rule_id: Option<String>,
    pub atom_indices: Vec<usize>,
    pub bond_indices: Vec<usize>,
    pub owner_category: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MsReadyInputLink {
    pub record_id: Option<String>,
    /// Optional caller archival metadata, not the actual parsed text.
    pub original_smiles: Option<String>,
    pub source_smiles: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MsReadyFailure {
    pub kind: MsReadyFailureKind,
    pub stage: MsReadyStage,
    pub context: String,
    pub original: Option<MsReadyOriginal>,
    pub evidence: MsReadyFailureEvidence,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MsReadyFailureEvidence {
    pub input_link: MsReadyInputLink,
    pub location: MsReadyLocation,
    pub exclusions: Vec<MsReadyExclusion>,
    pub events: Vec<MsReadyEvent>,
    pub warnings: Vec<MsReadyWarning>,
}
impl MsReadyFailure {
    pub(crate) fn new(
        kind: MsReadyFailureKind,
        stage: MsReadyStage,
        context: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            stage,
            context: context.into(),
            original: None,
            evidence: MsReadyFailureEvidence::default(),
        }
    }
    pub(crate) fn with_atoms(mut self, rows: Vec<usize>) -> Self {
        self.evidence.location.atom_indices = rows;
        self
    }
    pub(crate) fn with_bonds(mut self, rows: Vec<usize>) -> Self {
        self.evidence.location.bond_indices = rows;
        self
    }
}
impl std::fmt::Display for MsReadyFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} at {:?}: {}", self.kind, self.stage, self.context)
    }
}
impl std::error::Error for MsReadyFailure {}

/// Options for one Native MSReady input.
#[derive(Clone, Debug, PartialEq, Eq, cosmolkit_macros::Configuration)]
pub struct MsReadyParams {
    /// Optional source record identifier.
    pub record_id: Option<String>,
    /// Optional original input SMILES.
    pub original_smiles: Option<String>,
    /// Maximum permitted rewrite edits.
    pub max_edits: usize,
    /// Maximum matches considered per sweep.
    pub max_matches_per_sweep: usize,
}
impl Default for MsReadyParams {
    fn default() -> Self {
        Self {
            record_id: None,
            original_smiles: None,
            max_edits: 1024,
            max_matches_per_sweep: 4096,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct MsReadyOriginal {
    pub topology: TopologyBlock,
    pub properties: MoleculeProperties,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsReadyRunInfo {
    pub profile_id: &'static str,
    pub profile_version: &'static str,
    pub behavior: &'static str,
    pub rule_sha256: &'static str,
    pub exclusion_sha256: &'static str,
    pub exclusion_variants_sha256: &'static str,
    pub nitrate_templates_sha256: &'static str,
    pub inchi_engine_version: &'static str,
    pub writer_params: cosmolkit_smiles::SmilesWriteParams,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MsReadyResult {
    pub original: MsReadyOriginal,
    pub input_link: MsReadyInputLink,
    pub run_info: MsReadyRunInfo,
    pub status: MsReadyStatus,
    pub exclusions: Vec<MsReadyExclusion>,
    pub events: Vec<MsReadyEvent>,
    pub warnings: Vec<MsReadyWarning>,
    pub atom_dispositions: Vec<MsReadyAtomDisposition>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum MsReadyStatus {
    Products(Vec<MsReadyProduct>),
    NoEligibleComponent,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MsReadyProduct {
    pub topology: TopologyBlock,
    pub canonical_smiles: String,
    pub inchi: String,
    pub inchi_key: String,
    pub identifier: MsReadyIdentifierDiagnostics,
    pub formula: String,
    pub isotope_composition: Vec<MsReadyCompositionEntry>,
    pub formal_charge: i32,
    pub neutral_atom_mass: f64,
    pub origins: Vec<MsReadyOrigin>,
    pub multiplicity: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsReadyIdentifierDiagnostics {
    pub engine_version: &'static str,
    pub return_code: i32,
    pub message: Vec<u8>,
    pub log: Vec<u8>,
    pub diagnostics: Vec<String>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsReadyCompositionEntry {
    pub atomic_number: u8,
    pub isotope: Option<u16>,
    pub count: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsReadyOrigin {
    pub input_component: usize,
    pub component_index: usize,
    pub final_component_index: usize,
    pub atom_indices: Vec<usize>,
    pub bond_indices: Vec<usize>,
    pub topology_mapping: TopologyMapping,
    pub hydrogen_dispositions: Vec<MsReadyHydrogenDisposition>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsReadyExclusion {
    pub source_id: String,
    pub source_sha256: &'static str,
    pub source_field: String,
    pub template_id: Option<String>,
    pub adaptation_id: Option<String>,
    pub comparison_only: bool,
    pub matched_formula: String,
    pub matched_formal_charge: i32,
    pub origin: MsReadyOrigin,
    pub atom_mappings: Vec<Vec<usize>>,
    pub folded_hydrogen_mappings: Vec<(usize, usize)>,
    pub reason: &'static str,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsReadyEventKind {
    ParserRadicalInitialization,
    AlkaliDisconnection,
    GroupRewrite,
    InternalProtonTransfer,
    ReservoirDeprotonation,
    ReservoirProtonation,
    LabelledReservoirBlocked,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MsReadyProtonCarrier {
    InferredOrdinary,
    BracketOrdinary,
    ExplicitAtom {
        input_atom_row: usize,
        isotope: Option<u16>,
    },
    TrackedIsotope {
        isotope: u16,
    },
    Reservoir,
    None,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsReadyEvent {
    pub kind: MsReadyEventKind,
    pub stage: MsReadyStage,
    pub rule_id: String,
    pub appearance_order: Option<usize>,
    pub location: MsReadyLocation,
    pub donor_input_row: Option<usize>,
    pub acceptor_input_row: Option<usize>,
    pub carrier: MsReadyProtonCarrier,
    pub delta_hydrogens: i32,
    pub delta_charge: i32,
    pub atom_charge_deltas: Vec<(usize, i8)>,
    pub hydrogen_counts_before: Vec<(usize, u32)>,
    pub radical_electrons_before: Option<u8>,
    pub radical_electrons_after: Option<u8>,
    pub formula_before: String,
    pub formula_after: String,
    pub total_charge_before: i32,
    pub total_charge_after: i32,
    pub topology_mapping: TopologyMapping,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsReadyWarning {
    pub code: String,
    pub message: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsReadyHydrogenDispositionKind {
    FoldedInto {
        input_parent_row: usize,
    },
    Retained {
        output_atom_row: usize,
    },
    RetainedIsotope {
        output_atom_row: usize,
        isotope: u16,
    },
    DeletedToReservoir,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsReadyHydrogenDisposition {
    pub input_atom_row: usize,
    pub kind: MsReadyHydrogenDispositionKind,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MsReadyAtomDispositionKind {
    Retained {
        product_index: usize,
        origin_index: usize,
        output_atom_row: usize,
    },
    FoldedHydrogen {
        product_index: usize,
        origin_index: usize,
        input_parent_row: usize,
    },
    DeletedToReservoir,
    Excluded {
        exclusion_indices: Vec<usize>,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsReadyAtomDisposition {
    pub input_atom_row: usize,
    pub kind: MsReadyAtomDispositionKind,
}

// Immutable value accessors support compiler-checked cross-language projections.
impl MsReadyLocation {
    pub fn input_component(&self) -> Option<usize> {
        self.input_component
    }
    pub fn component_index(&self) -> Option<usize> {
        self.component_index
    }
    pub fn rule_id(&self) -> Option<&str> {
        self.rule_id.as_deref()
    }
    pub fn atom_indices(&self) -> &[usize] {
        &self.atom_indices
    }
    pub fn bond_indices(&self) -> &[usize] {
        &self.bond_indices
    }
    pub fn owner_category(&self) -> Option<&str> {
        self.owner_category.as_deref()
    }
}

impl MsReadyInputLink {
    pub fn record_id(&self) -> Option<&str> {
        self.record_id.as_deref()
    }
    pub fn original_smiles(&self) -> Option<&str> {
        self.original_smiles.as_deref()
    }
    pub fn source_smiles(&self) -> Option<&str> {
        self.source_smiles.as_deref()
    }
}

impl MsReadyFailure {
    pub fn kind(&self) -> MsReadyFailureKind {
        self.kind
    }
    pub fn stage(&self) -> MsReadyStage {
        self.stage
    }
    pub fn context(&self) -> &str {
        &self.context
    }
    pub fn original(&self) -> Option<&MsReadyOriginal> {
        self.original.as_ref()
    }
    pub fn evidence(&self) -> &MsReadyFailureEvidence {
        &self.evidence
    }
}

impl MsReadyFailureEvidence {
    pub fn input_link(&self) -> &MsReadyInputLink {
        &self.input_link
    }
    pub fn location(&self) -> &MsReadyLocation {
        &self.location
    }
    pub fn exclusions(&self) -> &[MsReadyExclusion] {
        &self.exclusions
    }
    pub fn events(&self) -> &[MsReadyEvent] {
        &self.events
    }
    pub fn warnings(&self) -> &[MsReadyWarning] {
        &self.warnings
    }
}

impl MsReadyParams {
    pub fn record_id(&self) -> Option<&str> {
        self.record_id.as_deref()
    }
    pub fn original_smiles(&self) -> Option<&str> {
        self.original_smiles.as_deref()
    }
    pub fn max_edits(&self) -> usize {
        self.max_edits
    }
    pub fn max_matches_per_sweep(&self) -> usize {
        self.max_matches_per_sweep
    }
}

impl MsReadyOriginal {
    pub fn topology(&self) -> &TopologyBlock {
        &self.topology
    }
    pub fn properties(&self) -> &MoleculeProperties {
        &self.properties
    }
}

impl MsReadyRunInfo {
    pub fn profile_id(&self) -> &'static str {
        self.profile_id
    }
    pub fn profile_version(&self) -> &'static str {
        self.profile_version
    }
    pub fn behavior(&self) -> &'static str {
        self.behavior
    }
    pub fn rule_sha256(&self) -> &'static str {
        self.rule_sha256
    }
    pub fn exclusion_sha256(&self) -> &'static str {
        self.exclusion_sha256
    }
    pub fn exclusion_variants_sha256(&self) -> &'static str {
        self.exclusion_variants_sha256
    }
    pub fn nitrate_templates_sha256(&self) -> &'static str {
        self.nitrate_templates_sha256
    }
    pub fn inchi_engine_version(&self) -> &'static str {
        self.inchi_engine_version
    }
    pub fn writer_params(&self) -> &cosmolkit_smiles::SmilesWriteParams {
        &self.writer_params
    }
}

impl MsReadyResult {
    pub fn products(&self) -> &[MsReadyProduct] {
        self.status.products()
    }
    pub fn original(&self) -> &MsReadyOriginal {
        &self.original
    }
    pub fn input_link(&self) -> &MsReadyInputLink {
        &self.input_link
    }
    pub fn run_info(&self) -> &MsReadyRunInfo {
        &self.run_info
    }
    pub fn status(&self) -> &MsReadyStatus {
        &self.status
    }
    pub fn exclusions(&self) -> &[MsReadyExclusion] {
        &self.exclusions
    }
    pub fn events(&self) -> &[MsReadyEvent] {
        &self.events
    }
    pub fn warnings(&self) -> &[MsReadyWarning] {
        &self.warnings
    }
    pub fn atom_dispositions(&self) -> &[MsReadyAtomDisposition] {
        &self.atom_dispositions
    }
}

impl MsReadyProduct {
    pub fn topology(&self) -> &TopologyBlock {
        &self.topology
    }
    pub fn canonical_smiles(&self) -> &str {
        &self.canonical_smiles
    }
    pub fn inchi(&self) -> &str {
        &self.inchi
    }
    pub fn inchi_key(&self) -> &str {
        &self.inchi_key
    }
    pub fn identifier(&self) -> &MsReadyIdentifierDiagnostics {
        &self.identifier
    }
    pub fn formula(&self) -> &str {
        &self.formula
    }
    pub fn isotope_composition(&self) -> &[MsReadyCompositionEntry] {
        &self.isotope_composition
    }
    pub fn formal_charge(&self) -> i32 {
        self.formal_charge
    }
    pub fn neutral_atom_mass(&self) -> f64 {
        self.neutral_atom_mass
    }
    pub fn origins(&self) -> &[MsReadyOrigin] {
        &self.origins
    }
    pub fn multiplicity(&self) -> usize {
        self.multiplicity
    }
}

impl MsReadyIdentifierDiagnostics {
    pub fn engine_version(&self) -> &'static str {
        self.engine_version
    }
    pub fn return_code(&self) -> i32 {
        self.return_code
    }
    pub fn message(&self) -> &[u8] {
        &self.message
    }
    pub fn log(&self) -> &[u8] {
        &self.log
    }
    pub fn diagnostics(&self) -> &[String] {
        &self.diagnostics
    }
}

impl MsReadyCompositionEntry {
    pub fn atomic_number(&self) -> u8 {
        self.atomic_number
    }
    pub fn isotope(&self) -> Option<u16> {
        self.isotope
    }
    pub fn count(&self) -> u32 {
        self.count
    }
}

impl MsReadyOrigin {
    pub fn input_component(&self) -> usize {
        self.input_component
    }
    pub fn component_index(&self) -> usize {
        self.component_index
    }
    pub fn final_component_index(&self) -> usize {
        self.final_component_index
    }
    pub fn atom_indices(&self) -> &[usize] {
        &self.atom_indices
    }
    pub fn bond_indices(&self) -> &[usize] {
        &self.bond_indices
    }
    pub fn topology_mapping(&self) -> &TopologyMapping {
        &self.topology_mapping
    }
    pub fn hydrogen_dispositions(&self) -> &[MsReadyHydrogenDisposition] {
        &self.hydrogen_dispositions
    }
}

impl MsReadyExclusion {
    pub fn source_id(&self) -> &str {
        &self.source_id
    }
    pub fn source_sha256(&self) -> &'static str {
        self.source_sha256
    }
    pub fn source_field(&self) -> &str {
        &self.source_field
    }
    pub fn template_id(&self) -> Option<&str> {
        self.template_id.as_deref()
    }
    pub fn adaptation_id(&self) -> Option<&str> {
        self.adaptation_id.as_deref()
    }
    pub fn comparison_only(&self) -> bool {
        self.comparison_only
    }
    pub fn matched_formula(&self) -> &str {
        &self.matched_formula
    }
    pub fn matched_formal_charge(&self) -> i32 {
        self.matched_formal_charge
    }
    pub fn origin(&self) -> &MsReadyOrigin {
        &self.origin
    }
    pub fn atom_mappings(&self) -> &[Vec<usize>] {
        &self.atom_mappings
    }
    pub fn folded_hydrogen_mappings(&self) -> &[(usize, usize)] {
        &self.folded_hydrogen_mappings
    }
    pub fn reason(&self) -> &'static str {
        self.reason
    }
}

impl MsReadyEvent {
    pub fn kind(&self) -> &MsReadyEventKind {
        &self.kind
    }
    pub fn stage(&self) -> MsReadyStage {
        self.stage
    }
    pub fn rule_id(&self) -> &str {
        &self.rule_id
    }
    pub fn appearance_order(&self) -> Option<usize> {
        self.appearance_order
    }
    pub fn location(&self) -> &MsReadyLocation {
        &self.location
    }
    pub fn donor_input_row(&self) -> Option<usize> {
        self.donor_input_row
    }
    pub fn acceptor_input_row(&self) -> Option<usize> {
        self.acceptor_input_row
    }
    pub fn carrier(&self) -> &MsReadyProtonCarrier {
        &self.carrier
    }
    pub fn delta_hydrogens(&self) -> i32 {
        self.delta_hydrogens
    }
    pub fn delta_charge(&self) -> i32 {
        self.delta_charge
    }
    pub fn atom_charge_deltas(&self) -> &[(usize, i8)] {
        &self.atom_charge_deltas
    }
    pub fn hydrogen_counts_before(&self) -> &[(usize, u32)] {
        &self.hydrogen_counts_before
    }
    pub fn radical_electrons_before(&self) -> Option<u8> {
        self.radical_electrons_before
    }
    pub fn radical_electrons_after(&self) -> Option<u8> {
        self.radical_electrons_after
    }
    pub fn formula_before(&self) -> &str {
        &self.formula_before
    }
    pub fn formula_after(&self) -> &str {
        &self.formula_after
    }
    pub fn total_charge_before(&self) -> i32 {
        self.total_charge_before
    }
    pub fn total_charge_after(&self) -> i32 {
        self.total_charge_after
    }
    pub fn topology_mapping(&self) -> &TopologyMapping {
        &self.topology_mapping
    }
}

impl MsReadyWarning {
    pub fn code(&self) -> &str {
        &self.code
    }
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl MsReadyHydrogenDisposition {
    pub fn input_atom_row(&self) -> usize {
        self.input_atom_row
    }
    pub fn kind(&self) -> MsReadyHydrogenDispositionKind {
        self.kind
    }
}

impl MsReadyAtomDisposition {
    pub fn input_atom_row(&self) -> usize {
        self.input_atom_row
    }
    pub fn kind(&self) -> &MsReadyAtomDispositionKind {
        &self.kind
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsReadyStatusTag {
    Products,
    NoEligibleComponent,
}
impl MsReadyStatus {
    pub fn tag(&self) -> MsReadyStatusTag {
        match self {
            Self::Products(_) => MsReadyStatusTag::Products,
            Self::NoEligibleComponent => MsReadyStatusTag::NoEligibleComponent,
        }
    }
    pub fn products(&self) -> &[MsReadyProduct] {
        match self {
            Self::Products(products) => products,
            Self::NoEligibleComponent => &[],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsReadyProtonCarrierTag {
    InferredOrdinary,
    BracketOrdinary,
    ExplicitAtom,
    TrackedIsotope,
    Reservoir,
    NoCarrier,
}
impl MsReadyProtonCarrier {
    pub fn tag(&self) -> MsReadyProtonCarrierTag {
        match self {
            Self::InferredOrdinary => MsReadyProtonCarrierTag::InferredOrdinary,
            Self::BracketOrdinary => MsReadyProtonCarrierTag::BracketOrdinary,
            Self::ExplicitAtom { .. } => MsReadyProtonCarrierTag::ExplicitAtom,
            Self::TrackedIsotope { .. } => MsReadyProtonCarrierTag::TrackedIsotope,
            Self::Reservoir => MsReadyProtonCarrierTag::Reservoir,
            Self::None => MsReadyProtonCarrierTag::NoCarrier,
        }
    }
    pub fn input_atom_row(&self) -> Option<usize> {
        match self {
            Self::ExplicitAtom { input_atom_row, .. } => Some(*input_atom_row),
            _ => None,
        }
    }
    pub fn isotope(&self) -> Option<u16> {
        match self {
            Self::ExplicitAtom { isotope, .. } => *isotope,
            Self::TrackedIsotope { isotope } => Some(*isotope),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsReadyHydrogenDispositionTag {
    FoldedInto,
    Retained,
    RetainedIsotope,
    DeletedToReservoir,
}
impl MsReadyHydrogenDispositionKind {
    pub fn tag(&self) -> MsReadyHydrogenDispositionTag {
        match self {
            Self::FoldedInto { .. } => MsReadyHydrogenDispositionTag::FoldedInto,
            Self::Retained { .. } => MsReadyHydrogenDispositionTag::Retained,
            Self::RetainedIsotope { .. } => MsReadyHydrogenDispositionTag::RetainedIsotope,
            Self::DeletedToReservoir => MsReadyHydrogenDispositionTag::DeletedToReservoir,
        }
    }
    pub fn input_parent_row(&self) -> Option<usize> {
        match self {
            Self::FoldedInto { input_parent_row } => Some(*input_parent_row),
            _ => None,
        }
    }
    pub fn output_atom_row(&self) -> Option<usize> {
        match self {
            Self::Retained { output_atom_row }
            | Self::RetainedIsotope {
                output_atom_row, ..
            } => Some(*output_atom_row),
            _ => None,
        }
    }
    pub fn isotope(&self) -> Option<u16> {
        match self {
            Self::RetainedIsotope { isotope, .. } => Some(*isotope),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsReadyAtomDispositionTag {
    Retained,
    FoldedHydrogen,
    DeletedToReservoir,
    Excluded,
}
impl MsReadyAtomDispositionKind {
    pub fn tag(&self) -> MsReadyAtomDispositionTag {
        match self {
            Self::Retained { .. } => MsReadyAtomDispositionTag::Retained,
            Self::FoldedHydrogen { .. } => MsReadyAtomDispositionTag::FoldedHydrogen,
            Self::DeletedToReservoir => MsReadyAtomDispositionTag::DeletedToReservoir,
            Self::Excluded { .. } => MsReadyAtomDispositionTag::Excluded,
        }
    }
    pub fn product_index(&self) -> Option<usize> {
        match self {
            Self::Retained { product_index, .. } | Self::FoldedHydrogen { product_index, .. } => {
                Some(*product_index)
            }
            _ => None,
        }
    }
    pub fn origin_index(&self) -> Option<usize> {
        match self {
            Self::Retained { origin_index, .. } | Self::FoldedHydrogen { origin_index, .. } => {
                Some(*origin_index)
            }
            _ => None,
        }
    }
    pub fn output_atom_row(&self) -> Option<usize> {
        match self {
            Self::Retained {
                output_atom_row, ..
            } => Some(*output_atom_row),
            _ => None,
        }
    }
    pub fn input_parent_row(&self) -> Option<usize> {
        match self {
            Self::FoldedHydrogen {
                input_parent_row, ..
            } => Some(*input_parent_row),
            _ => None,
        }
    }
    pub fn exclusion_indices(&self) -> Option<&[usize]> {
        match self {
            Self::Excluded { exclusion_indices } => Some(exclusion_indices),
            _ => None,
        }
    }
}
