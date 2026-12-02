//! Detached, isotope-preserving and stereo-free Native MSReady standardization.
//! This finite published-concept profile does not claim historical workflow parity.
mod charge;
mod components;
mod composition;
mod disconnect;
mod exclusions;
mod finalize;
mod hydrogens;
mod identify;
mod pipeline;
mod profile;
mod rewrite;
mod rules;
mod types;
mod validate;

pub use cosmolkit_smiles::SmilesWriteParams;
#[cfg(test)]
use disconnect::disconnect_all_alkali_oxygen;
pub(crate) use exclusions::match_exact_exclusions;
pub use pipeline::{
    EXCLUSION_SHA256, EXCLUSION_VARIANTS_SHA256, NITRATE_TEMPLATES_SHA256, RULE_SHA256, run_info,
    standardize, standardize_smiles,
};
pub use profile::{BEHAVIOR, NITRATE_ADAPTATION_ID, PROFILE_ID, PROFILE_VERSION};
#[doc(hidden)]
pub use types::__configuration_MsReadyParams;
pub use types::*;
#[cfg(test)]
use validate::validate_input;
pub(crate) use validate::{retained_metal_states, validate_syntax};

#[cfg(test)]
mod profile_tests {
    use super::*;
    #[test]
    fn readonly_value_accessors_preserve_tagged_payloads() {
        let carrier = MsReadyProtonCarrier::ExplicitAtom {
            input_atom_row: 3,
            isotope: Some(2),
        };
        assert_eq!(carrier.tag(), MsReadyProtonCarrierTag::ExplicitAtom);
        assert_eq!(carrier.input_atom_row(), Some(3));
        assert_eq!(carrier.isotope(), Some(2));
        let disposition = MsReadyAtomDispositionKind::Excluded {
            exclusion_indices: vec![1, 3],
        };
        assert_eq!(disposition.tag(), MsReadyAtomDispositionTag::Excluded);
        assert_eq!(disposition.exclusion_indices(), Some(&[1, 3][..]));
        let hydrogen = MsReadyHydrogenDispositionKind::RetainedIsotope {
            output_atom_row: 4,
            isotope: 2,
        };
        assert_eq!(
            hydrogen.tag(),
            MsReadyHydrogenDispositionTag::RetainedIsotope
        );
        assert_eq!(hydrogen.output_atom_row(), Some(4));
        assert_eq!(hydrogen.isotope(), Some(2));
        let no_products = MsReadyStatus::NoEligibleComponent;
        assert_eq!(no_products.tag(), MsReadyStatusTag::NoEligibleComponent);
        assert!(no_products.products().is_empty());
        let params = MsReadyParams::default();
        assert_eq!(params.max_edits(), params.max_edits);
    }
    #[test]
    fn frozen_profile_and_nitrate_comparison_adaptation_are_explicit() {
        assert_eq!(PROFILE_ID, "cosmolkit_msready_v1");
        assert_eq!(PROFILE_VERSION, "1.0.0");
        assert_eq!(BEHAVIOR, "Native");
        assert_eq!(
            NITRATE_ADAPTATION_ID,
            "nitrate_comparison_charge_adaptation_v1"
        );
        assert_eq!(MsReadyParams::default().max_edits, 1024);
        assert_eq!(MsReadyParams::default().max_matches_per_sweep, 4096);
    }
}
