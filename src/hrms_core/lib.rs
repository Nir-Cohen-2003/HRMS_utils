#[cfg(feature = "python")]
use crate::common::{ATOMIC_MASSES, ELEMENT_SYMBOLS, NUM_ELEMENTS};
#[cfg(feature = "python")]
use pyo3::prelude::*;

pub mod chemistry;
pub mod common;
pub mod format_readers;
#[cfg(feature = "python")]
pub mod io_mzml;
pub mod library;
pub mod mass_decomposition;
#[cfg(feature = "python")]
pub mod msdial;
#[cfg(feature = "python")]
mod python_errors;
pub mod spectral_information;
pub mod spectral_similarity;

#[cfg(feature = "python")]
#[pymodule]
fn _internal(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("NUM_ELEMENTS", NUM_ELEMENTS)?;
    m.add("ATOMIC_MASSES", ATOMIC_MASSES)?;
    m.add("ELEMENT_SYMBOLS", ELEMENT_SYMBOLS)?;
    m.add_function(wrap_pyfunction!(io_mzml::read_mzml_files, m)?)?;
    chemistry::register(m)?;
    format_readers::register(m)?;
    library::deduplication::register(m)?;
    m.add_function(wrap_pyfunction!(
        library::enrichment::native_enrich_with_structure_list,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::identifiers::native_fill_missing_inchikeys,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::inference::native_infer_formulas,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::standardization::native_standardize_structures,
        m
    )?)?;
    library::register(m)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_combine_library_files,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_sink_library_plan,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(library::staging::native_scan_library, m)?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_collect_library_slice,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_library_row_count,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_snapshot_identifiers,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_identifier_changes,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_drop_original_identifiers,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_write_library_frame,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_identifier_counts,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(library::staging::native_library_stats, m)?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_write_failure_report,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_write_identifier_changes,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_collect_library_plan,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::staging::native_capture_audit_smiles,
        m
    )?)?;
    library::metadata::register(m)?;
    library::annotation::register(m)?;
    m.add_function(wrap_pyfunction!(
        library::formula::native_formula_adduct_counts,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::formula::native_clean_formula_counts,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::formula::native_compute_precursor_formula,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::collision_energy::native_parse_collision_energy,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        library::collision_energy::native_parse_collision_energy_series,
        m
    )?)?;
    msdial::register(m)?;
    Ok(())
}
// The global allocator remains disabled as a conservative default; mzML reading no longer
// pulls in the dotnet-backed Thermo RAW reader, but we keep the PolarsAllocator opt-in off.
// #[global_allocator]
// static ALLOC: PolarsAllocator = PolarsAllocator::new();
