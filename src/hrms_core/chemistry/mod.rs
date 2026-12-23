use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use cosmolkit::{Molecule, MsReadyParams, msready_from_smiles};
#[cfg(feature = "python")]
use pyo3::prelude::*;
use rayon::prelude::*;

const ELEMENTS: [&str; 12] = [
    "H", "C", "N", "O", "F", "Na", "P", "S", "Cl", "K", "Br", "I",
];
static REPORT_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug)]
pub struct ChemistryProperties {
    pub canonical_smiles: String,
    pub inchi: Option<String>,
    pub inchikey: Option<String>,
    pub formula_counts: [i64; 12],
    pub exact_mass: Option<f64>,
}

#[derive(Clone, Debug)]
pub enum ChemistryOutcome {
    Missing,
    Failure(String),
    UnsupportedElements(ChemistryProperties),
    Success(ChemistryProperties),
}

#[derive(Clone, Debug)]
pub enum MsReadyOutcome {
    Missing,
    Failure(String),
    NoEligible,
    Singleton(ChemistryProperties),
    Multiple {
        submitted_smiles: String,
        debug_payload: String,
    },
}

fn formula_counts(formula: &str) -> Result<[i64; 12], String> {
    let bytes = formula.as_bytes();
    let mut counts = [0_i64; 12];
    let mut index = 0;
    while index < bytes.len() {
        if !bytes[index].is_ascii_uppercase() {
            if matches!(bytes[index], b'+' | b'-')
                && bytes[index + 1..].iter().all(u8::is_ascii_digit)
            {
                break;
            }
            return Err(format!(
                "Invalid molecular formula {formula:?} at byte {index}"
            ));
        }
        let start = index;
        index += 1;
        if index < bytes.len() && bytes[index].is_ascii_lowercase() {
            index += 1;
        }
        let symbol = &formula[start..index];
        let start_count = index;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        let count = if start_count == index {
            1
        } else {
            formula[start_count..index]
                .parse::<i64>()
                .map_err(|error| format!("Invalid molecular formula {formula:?}: {error}"))?
        };
        if let Some(position) = ELEMENTS.iter().position(|element| *element == symbol) {
            counts[position] = counts[position]
                .checked_add(count)
                .ok_or_else(|| format!("Molecular formula count overflow: {formula:?}"))?;
        }
    }
    Ok(counts)
}

/// Obtain the supported elemental composition without generating molecular identifiers.
pub fn smiles_formula_counts(smiles: &str) -> Option<[i64; 12]> {
    let molecule = Molecule::from_smiles(smiles).ok()?;
    formula_counts(&molecule.molecular_formula().ok()?).ok()
}

fn molecule_properties(molecule: &Molecule) -> Result<ChemistryProperties, String> {
    let canonical_smiles = molecule.to_smiles().map_err(|error| error.to_string())?;
    let canonical_smiles =
        String::from_utf8(canonical_smiles.into_bytes()).map_err(|error| error.to_string())?;
    let formula = molecule
        .molecular_formula()
        .map_err(|error| error.to_string())?;
    Ok(ChemistryProperties {
        canonical_smiles,
        inchi: molecule.to_inchi().ok(),
        inchikey: molecule.to_inchi_key().ok(),
        formula_counts: formula_counts(&formula)?,
        exact_mass: molecule.exact_molecular_weight().ok(),
    })
}

pub fn inchi_to_smiles(inputs: &[Option<String>]) -> Vec<Option<String>> {
    inputs
        .par_iter()
        .map(|input| {
            let molecule = Molecule::from_inchi(input.as_deref()?).ok()?;
            String::from_utf8(molecule.to_smiles().ok()?.into_bytes()).ok()
        })
        .collect()
}

pub fn smiles_to_properties(inputs: &[Option<String>]) -> Vec<ChemistryOutcome> {
    inputs
        .par_iter()
        .map(|input| {
            let Some(smiles) = input.as_deref() else {
                return ChemistryOutcome::Missing;
            };
            let molecule = match Molecule::from_smiles(smiles) {
                Ok(molecule) => molecule,
                Err(error) => return ChemistryOutcome::Failure(error.to_string()),
            };
            let unsupported = molecule.atoms().iter().any(|atom| {
                ![1, 6, 7, 8, 9, 11, 15, 16, 17, 19, 35, 53].contains(&atom.atomic_number())
            });
            match molecule_properties(&molecule) {
                Ok(properties) if unsupported => ChemistryOutcome::UnsupportedElements(properties),
                Ok(properties) => ChemistryOutcome::Success(properties),
                Err(error) => ChemistryOutcome::Failure(error),
            }
        })
        .collect()
}

pub fn msready(inputs: &[Option<String>]) -> Vec<MsReadyOutcome> {
    inputs
        .par_iter()
        .map(|input| {
            let Some(smiles) = input.as_deref() else {
                return MsReadyOutcome::Missing;
            };
            let result = match msready_from_smiles(smiles, &MsReadyParams::default()) {
                Ok(result) => result,
                Err(error) => return MsReadyOutcome::Failure(format!("{error:#?}")),
            };
            match result.products() {
                [] => MsReadyOutcome::NoEligible,
                [product] => {
                    let molecule = match Molecule::from_smiles(&product.canonical_smiles) {
                        Ok(molecule) => molecule,
                        Err(error) => return MsReadyOutcome::Failure(error.to_string()),
                    };
                    match molecule_properties(&molecule) {
                        Ok(mut properties) => {
                            properties.canonical_smiles = product.canonical_smiles.clone();
                            properties.inchi = Some(product.inchi.clone());
                            properties.inchikey = Some(product.inchi_key.clone());
                            MsReadyOutcome::Singleton(properties)
                        }
                        Err(error) => MsReadyOutcome::Failure(error),
                    }
                }
                _ => MsReadyOutcome::Multiple {
                    submitted_smiles: smiles.to_owned(),
                    debug_payload: format!("{result:#?}"),
                },
            }
        })
        .collect()
}

pub struct MsReadyAudit {
    directory: PathBuf,
    stem: String,
    writer: Option<BufWriter<File>>,
    path: Option<PathBuf>,
    count: usize,
}

impl MsReadyAudit {
    pub fn new(output: Option<&Path>) -> io::Result<Self> {
        let (directory, stem) = match output {
            Some(path) => (
                path.parent()
                    .filter(|parent| !parent.as_os_str().is_empty())
                    .unwrap_or(Path::new(".")),
                path.file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or("msready"),
            ),
            None => (Path::new("."), "msready"),
        };
        Ok(Self {
            directory: directory.canonicalize()?,
            stem: stem.to_owned(),
            writer: None,
            path: None,
            count: 0,
        })
    }

    pub fn record(
        &mut self,
        relation: &str,
        row_id: &str,
        original_smiles: Option<&str>,
        submitted_smiles: &str,
        debug_payload: &str,
    ) -> io::Result<()> {
        if self.writer.is_none() {
            loop {
                let sequence = REPORT_SEQUENCE.fetch_add(1, Ordering::Relaxed);
                let timestamp = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_err(io::Error::other)?
                    .as_nanos();
                let path = self.directory.join(format!(
                    "{}.msready.{}.{}.{}.txt",
                    self.stem,
                    std::process::id(),
                    timestamp,
                    sequence
                ));
                match OpenOptions::new().write(true).create_new(true).open(&path) {
                    Ok(file) => {
                        self.path = Some(path);
                        self.writer = Some(BufWriter::new(file));
                        break;
                    }
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(error) => return Err(error),
                }
            }
        }
        writeln!(
            self.writer.as_mut().expect("report writer initialized"),
            "relation={relation:?}\nrow_id={row_id:?}\noriginal_smiles={original_smiles:?}\nsubmitted_smiles={submitted_smiles:?}\nnative_result={debug_payload:?}\n"
        )?;
        self.count += 1;
        Ok(())
    }

    pub fn finish(&mut self) -> io::Result<Option<(usize, PathBuf)>> {
        if let Some(writer) = self.writer.as_mut() {
            writer.flush()?;
        }
        Ok(self.path.as_ref().map(|path| (self.count, path.clone())))
    }
}

#[cfg(feature = "python")]
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(native_smiles_to_properties, module)?)?;
    module.add_function(wrap_pyfunction!(native_inchi_to_smiles, module)?)?;
    module.add_function(wrap_pyfunction!(native_msready, module)?)?;
    module.add_class::<PyMsReadyAudit>()?;
    module.add_function(wrap_pyfunction!(native_enumerate_parents, module)?)?;
    module.add_function(wrap_pyfunction!(native_enumerate_two_bond_cleavages, module)?)?;
    module.add_function(wrap_pyfunction!(native_enumerate_water_losses, module)?)?;
    module.add_function(wrap_pyfunction!(native_cosmolkit_version, module)?)?;
    module.add_function(wrap_pyfunction!(native_structure_identity_lookup, module)?)?;
    module.add_function(wrap_pyfunction!(
        native_attach_structure_identities,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(native_sanitize_pubchem_smiles, module)?)?;
    module.add_function(wrap_pyfunction!(native_smiles_formula_counts, module)?)?;
    module.add_function(wrap_pyfunction!(native_exact_mass, module)?)?;
    module.add_function(wrap_pyfunction!(native_exact_mass_batch, module)?)?;
    Ok(())
}

type TwoBondTuple = (
    String,
    String,
    usize,
    Vec<usize>,
    usize,
    Vec<usize>,
    String,
    Vec<usize>,
);

#[cfg(feature = "python")]
#[pyfunction]
fn native_enumerate_two_bond_cleavages(
    inputs: Vec<(String, Vec<Vec<i64>>)>,
) -> PyResult<Vec<TwoBondTuple>> {
    use pyo3::exceptions::PyValueError;
    for (_, targets) in &inputs {
        if targets.iter().any(|target| {
            target.len() != ELEMENTS.len()
                || target.iter().any(|count| *count < 0)
                || target.iter().all(|count| *count == 0)
        }) {
            return Err(PyValueError::new_err(
                "Each target must contain 12 nonnegative element counts and at least one atom",
            ));
        }
    }
    Ok(inputs
        .par_iter()
        .flat_map_iter(|(smiles, targets)| enumerate_two_bond_cleavages(smiles, targets))
        .collect())
}

fn ring_components(adjacency: &[Vec<(usize, usize)>], removed: &[usize]) -> Vec<Vec<usize>> {
    let mut visited = vec![false; adjacency.len()];
    let mut components = Vec::new();
    for start in 0..adjacency.len() {
        if visited[start] {
            continue;
        }
        let mut pending = vec![start];
        let mut component = Vec::new();
        visited[start] = true;
        while let Some(atom) = pending.pop() {
            component.push(atom);
            for &(neighbor, bond) in &adjacency[atom] {
                if !removed.contains(&bond) && !visited[neighbor] {
                    visited[neighbor] = true;
                    pending.push(neighbor);
                }
            }
        }
        component.sort_unstable();
        components.push(component);
    }
    components
}

fn enumerate_two_bond_cleavages(smiles: &str, targets: &[Vec<i64>]) -> Vec<TwoBondTuple> {
    use cosmolkit::{
        AtomId, AtomSpec, BondDirection, BondId, BondOrder, BondSpec, BondStereo, ChiralTag,
        SubgraphSelection,
    };
    use std::collections::HashSet;
    if targets.is_empty() || validate_parent_structure(smiles).is_err() {
        return Vec::new();
    }
    let parameters = cosmolkit::SmilesParseParams {
        remove_hs: false,
        ..Default::default()
    };
    let Ok(parent) = Molecule::from_smiles_with_params(smiles, &parameters) else {
        return Vec::new();
    };
    if parent
        .atoms()
        .iter()
        .map(|atom| i32::from(atom.formal_charge()))
        .sum::<i32>()
        != 0
        || parent
            .atoms()
            .iter()
            .any(|atom| atom.isotope().is_some() || atom.radical_electrons() != 0)
    {
        return Vec::new();
    }
    let Ok(molecule) = parent.with_kekulized_bonds() else {
        return Vec::new();
    };
    let mut adjacency = vec![Vec::new(); molecule.num_atoms()];
    for (index, bond) in molecule.bonds().iter().enumerate() {
        let left = bond.begin().index();
        let right = bond.end().index();
        adjacency[left].push((right, index));
        adjacency[right].push((left, index));
    }
    let mut atom_counts = Vec::with_capacity(molecule.num_atoms());
    let mut hydrogens = Vec::with_capacity(molecule.num_atoms());
    let mut total = [0_i64; 12];
    let atomic_numbers = [1, 6, 7, 8, 9, 11, 15, 16, 17, 19, 35, 53];
    for (index, atom) in molecule.atoms().iter().enumerate() {
        let Some(element) = atomic_numbers
            .iter()
            .position(|number| *number == atom.atomic_number())
        else {
            return Vec::new();
        };
        let Ok(hydrogen_count) = molecule.atom(AtomId::new(index)).unwrap().total_hydrogens()
        else {
            return Vec::new();
        };
        let Ok(hydrogen_count) = u8::try_from(hydrogen_count) else {
            return Vec::new();
        };
        let mut counts = [0_i64; 12];
        counts[element] += 1;
        counts[0] += i64::from(hydrogen_count);
        for position in 0..12 {
            total[position] += counts[position];
        }
        atom_counts.push(counts);
        hydrogens.push(hydrogen_count);
    }
    let Ok(parent_formula) = parent.molecular_formula() else {
        return Vec::new();
    };
    let Ok(parent_formula) = formula_counts(&parent_formula) else {
        return Vec::new();
    };
    if total != parent_formula {
        return Vec::new();
    }
    let targets: HashSet<[i64; 12]> = targets
        .iter()
        .filter_map(|target| target.as_slice().try_into().ok())
        .collect();
    let eligible: Vec<usize> = molecule
        .bonds()
        .iter()
        .enumerate()
        .filter_map(|(index, bond)| {
            let left = bond.begin().index();
            let right = bond.end().index();
            (bond.order() == BondOrder::Single
                && molecule.atoms()[left].atomic_number() > 1
                && molecule.atoms()[right].atomic_number() > 1
                && ring_components(&adjacency, &[index]).len() == 1)
                .then_some(index)
        })
        .collect();
    let mut results = Vec::new();
    for (offset, &first) in eligible.iter().enumerate() {
        for &second in &eligible[offset + 1..] {
            let components = ring_components(&adjacency, &[first, second]);
            if components.len() != 2 {
                continue;
            }
            for atoms in &components {
                let mut composition = [0_i64; 12];
                for &atom in atoms {
                    for position in 0..12 {
                        composition[position] += atom_counts[atom][position];
                    }
                }
                let mut capped_composition = composition;
                capped_composition[0] += 2;
                let needs_capped = targets.contains(&capped_composition);
                let needs_conserved = targets.contains(&composition);
                if !needs_capped && !needs_conserved {
                    continue;
                }
                let endpoints: Vec<[usize; 2]> = [first, second]
                    .iter()
                    .map(|&index| {
                        let bond = &molecule.bonds()[index];
                        let left = bond.begin().index();
                        let right = bond.end().index();
                        if atoms.binary_search(&left).is_ok() {
                            [left, right]
                        } else {
                            [right, left]
                        }
                    })
                    .collect();
                if endpoints.iter().any(|ends| {
                    atoms.binary_search(&ends[0]).is_err() || atoms.binary_search(&ends[1]).is_ok()
                }) {
                    continue;
                }
                let retained = [endpoints[0][0], endpoints[1][0]];
                // Bond stereo whose definition touches an edited site cannot safely be retained.
                if molecule.bonds().iter().any(|bond| {
                    let touches_site = retained.contains(&bond.begin().index())
                        || retained.contains(&bond.end().index())
                        || bond.stereo_atoms().is_some_and(|atoms| {
                            atoms.iter().any(|atom| retained.contains(&atom.index()))
                        });
                    touches_site
                        && (bond.direction() != BondDirection::None
                            || bond.stereo() != BondStereo::None)
                }) {
                    continue;
                }
                let existing = adjacency[retained[0]]
                    .iter()
                    .find(|&&(neighbor, bond)| {
                        neighbor == retained[1] && bond != first && bond != second
                    })
                    .map(|&(_, bond)| bond);
                for path in [
                    "two_bond_capped",
                    "two_bond_speculative_join",
                    "two_bond_speculative_promote",
                ] {
                    if (path == "two_bond_capped" && !needs_capped)
                        || (path != "two_bond_capped"
                            && (!needs_conserved || retained[0] == retained[1]))
                    {
                        continue;
                    }
                    if path == "two_bond_speculative_join" && existing.is_some() {
                        continue;
                    }
                    if path == "two_bond_speculative_promote"
                        && existing.map_or(true, |index| {
                            molecule.bonds()[index].order() != BondOrder::Single
                        })
                    {
                        continue;
                    }
                    let selected_bonds: Vec<BondId> = molecule
                        .bonds()
                        .iter()
                        .enumerate()
                        .filter_map(|(index, bond)| {
                            (index != first
                                && index != second
                                && atoms.binary_search(&bond.begin().index()).is_ok()
                                && atoms.binary_search(&bond.end().index()).is_ok())
                            .then_some(BondId::new(index))
                        })
                        .collect();
                    let selection = SubgraphSelection::atoms_and_bonds(
                        atoms.iter().copied().map(AtomId::new).collect(),
                        selected_bonds,
                    );
                    let Ok(subgraph) = molecule.extract_subgraph(&selection) else {
                        continue;
                    };
                    let mut edited = subgraph.molecule().clone();
                    let local: Vec<usize> = retained
                        .iter()
                        .map(|index| atoms.binary_search(index).unwrap())
                        .collect();
                    let mut valid = true;
                    for &index in &local {
                        let source = atoms[index];
                        let atom = &edited.atoms()[index];
                        let extra = if path == "two_bond_capped" {
                            local.iter().filter(|&&end| end == index).count() as u8
                        } else {
                            0
                        };
                        let Some(hydrogen_count) = hydrogens[source].checked_add(extra) else {
                            valid = false;
                            break;
                        };
                        let mut replacement = AtomSpec::new(atom.element())
                            .with_formal_charge(atom.formal_charge())
                            .with_explicit_hydrogens(hydrogen_count)
                            .with_chiral_tag(ChiralTag::Unspecified)
                            .with_aromatic(false)
                            .with_no_implicit(true)
                            .with_hybridization(atom.hybridization());
                        if let Some(map) = atom.atom_map() {
                            replacement = replacement.with_atom_map(map);
                        }
                        match edited.with_atom_replaced(AtomId::new(index), &replacement, true) {
                            Ok(next) => edited = next,
                            Err(_) => {
                                valid = false;
                                break;
                            }
                        }
                    }
                    if !valid {
                        continue;
                    }
                    if path != "two_bond_capped" {
                        let mut builder = edited.to_builder();
                        let changed = if path == "two_bond_speculative_join" {
                            builder
                                .add_bond(BondSpec::new(
                                    AtomId::new(local[0]),
                                    AtomId::new(local[1]),
                                    BondOrder::Single,
                                ))
                                .map(|_| ())
                        } else {
                            let Some(bond) = subgraph
                                .mapping()
                                .source_bond_indices()
                                .iter()
                                .position(|id| id.index() == existing.unwrap())
                            else {
                                continue;
                            };
                            builder.set_bond_order(BondId::new(bond), BondOrder::Double)
                        };
                        if changed.is_err() {
                            continue;
                        }
                        let Ok(next) = builder.build() else {
                            continue;
                        };
                        edited = next;
                    }
                    let Ok(raw) = edited.to_smiles() else {
                        continue;
                    };
                    let Ok(raw) = String::from_utf8(raw.into_bytes()) else {
                        continue;
                    };
                    let Ok(product) = Molecule::from_smiles(&raw) else {
                        continue;
                    };
                    if product
                        .fragments()
                        .map_or(true, |fragments| fragments.len() != 1)
                        || product
                            .atoms()
                            .iter()
                            .map(|atom| i32::from(atom.formal_charge()))
                            .sum::<i32>()
                            != 0
                        || product
                            .atoms()
                            .iter()
                            .any(|atom| atom.radical_electrons() != 0)
                    {
                        continue;
                    }
                    let Ok(formula) = product.molecular_formula() else {
                        continue;
                    };
                    let expected = if path == "two_bond_capped" {
                        capped_composition
                    } else {
                        composition
                    };
                    if formula_counts(&formula).ok() != Some(expected)
                        || product
                            .exact_molecular_weight()
                            .map_or(true, |mass| !mass.is_finite())
                    {
                        continue;
                    }
                    let Ok(canonical) = product.to_smiles() else {
                        continue;
                    };
                    let Ok(canonical) = String::from_utf8(canonical.into_bytes()) else {
                        continue;
                    };
                    results.push((
                        smiles.to_owned(),
                        canonical,
                        first,
                        endpoints[0].to_vec(),
                        second,
                        endpoints[1].to_vec(),
                        path.to_owned(),
                        atoms.clone(),
                    ));
                }
            }
        }
    }
    results
}

/// A target-matched pair of cleavages and its atom-level provenance.
#[derive(Clone, Debug)]
pub struct TwoBondCleavage {
    pub component_smiles: String,
    pub first_bond_index: usize,
    pub first_bond_atom_indices: Vec<usize>,
    pub bond_index: usize,
    pub bond_atom_indices: Vec<usize>,
    pub cut_path: String,
    pub retained_atom_indices: Vec<usize>,
}

/// Enumerate paired cuts for neutral product compositions in element-table order.
pub fn enumerate_targeted_two_bond_cleavages(
    smiles: &str,
    targets: &[[i64; 12]],
) -> Vec<TwoBondCleavage> {
    let targets: Vec<Vec<i64>> = targets.iter().map(|target| target.to_vec()).collect();
    enumerate_two_bond_cleavages(smiles, &targets)
        .into_iter()
        .map(|(_, component_smiles, first_bond_index, first_bond_atom_indices, bond_index, bond_atom_indices, cut_path, retained_atom_indices)| TwoBondCleavage {
            component_smiles, first_bond_index, first_bond_atom_indices,
            bond_index, bond_atom_indices, cut_path, retained_atom_indices,
        })
        .collect()
}

/// A dehydration product and the five atom indices identifying its elimination site.
#[derive(Clone, Debug)]
pub struct WaterLoss {
    pub component_smiles: String,
    pub elimination_site: [usize; 5],
}

pub fn enumerate_dehydrations(smiles: &str) -> Vec<WaterLoss> {
    enumerate_water_losses(smiles)
        .into_iter()
        .map(|(component_smiles, a, b, c, d, e)| WaterLoss {
            component_smiles,
            elimination_site: [a, b, c, d, e],
        })
        .collect()
}

type WaterLossTuple = (String, usize, usize, usize, usize, usize);

#[cfg(feature = "python")]
#[pyfunction]
fn native_enumerate_water_losses(inputs: Vec<String>) -> Vec<Vec<WaterLossTuple>> {
    inputs
        .par_iter()
        .map(|smiles| enumerate_water_losses(smiles))
        .collect()
}

fn enumerate_water_losses(smiles: &str) -> Vec<WaterLossTuple> {
    use cosmolkit::{AtomId, AtomSpec, BondId, BondOrder, ChiralTag};
    if validate_parent_structure(smiles).is_err() {
        return Vec::new();
    }
    let parameters = cosmolkit::SmilesParseParams {
        remove_hs: false,
        ..Default::default()
    };
    let Ok(molecule) = Molecule::from_smiles_with_params(smiles, &parameters) else {
        return Vec::new();
    };
    if molecule
        .atoms()
        .iter()
        .any(|atom| atom.atomic_number() == 1 || atom.formal_charge() != 0)
    {
        return Vec::new();
    }
    let Ok(parent) = molecule_properties(&molecule) else {
        return Vec::new();
    };
    let Some(parent_mass) = parent.exact_mass else {
        return Vec::new();
    };
    let mut target = parent.formula_counts;
    target[0] -= 2;
    target[3] -= 1;
    if target[0] < 0 || target[3] < 0 {
        return Vec::new();
    }
    let mut results = Vec::new();
    for (broken_index, bond) in molecule.bonds().iter().enumerate() {
        if bond.order() != BondOrder::Single {
            continue;
        }
        for (oxygen, alpha) in [
            (bond.begin().index(), bond.end().index()),
            (bond.end().index(), bond.begin().index()),
        ] {
            let oxygen_atom = &molecule.atoms()[oxygen];
            let alpha_atom = &molecule.atoms()[alpha];
            if oxygen_atom.atomic_number() != 8
                || oxygen_atom.is_aromatic()
                || alpha_atom.atomic_number() != 6
                || alpha_atom.is_aromatic()
            {
                continue;
            }
            if molecule.bonds().iter().any(|bond| {
                (bond.begin().index() == alpha || bond.end().index() == alpha)
                    && bond.order() != BondOrder::Single
            }) {
                continue;
            }
            let oxygen_view = molecule.atom(AtomId::new(oxygen)).unwrap();
            if oxygen_view.degree() != 1 || oxygen_view.total_hydrogens().ok() != Some(1) {
                continue;
            }
            'site: for (promoted_index, promoted) in molecule.bonds().iter().enumerate() {
                if promoted.order() != BondOrder::Single {
                    continue;
                }
                let beta = if promoted.begin().index() == alpha {
                    promoted.end().index()
                } else if promoted.end().index() == alpha {
                    promoted.begin().index()
                } else {
                    continue;
                };
                let beta_atom = &molecule.atoms()[beta];
                if beta_atom.atomic_number() != 6
                    || beta_atom.is_aromatic()
                    || molecule
                        .atom(AtomId::new(beta))
                        .unwrap()
                        .total_hydrogens()
                        .unwrap_or(0)
                        < 1
                {
                    continue;
                }
                if molecule.bonds().iter().any(|bond| {
                    (bond.begin().index() == beta || bond.end().index() == beta)
                        && bond.order() != BondOrder::Single
                }) {
                    continue;
                }
                let mut edited = molecule.clone();
                for index in [alpha, beta] {
                    let atom = &edited.atoms()[index];
                    let hydrogen_count = atom.explicit_hydrogens();
                    let removed_hydrogen = index == beta && hydrogen_count > 0;
                    let mut replacement = AtomSpec::new(atom.element())
                        .with_formal_charge(atom.formal_charge())
                        .with_explicit_hydrogens(hydrogen_count - u8::from(removed_hydrogen))
                        .with_chiral_tag(ChiralTag::Unspecified)
                        .with_aromatic(atom.is_aromatic())
                        .with_no_implicit(atom.no_implicit())
                        .with_hybridization(atom.hybridization());
                    if let Some(map) = atom.atom_map() {
                        replacement = replacement.with_atom_map(map);
                    }
                    let Ok(next) =
                        edited.with_atom_replaced(AtomId::new(index), &replacement, true)
                    else {
                        continue 'site;
                    };
                    edited = next;
                }
                let mut builder = edited.to_builder();
                if builder
                    .set_bond_order(BondId::new(promoted_index), BondOrder::Double)
                    .is_err()
                {
                    continue;
                }
                let Ok(edited) = builder
                    .build()
                    .and_then(|value| value.without_atom(AtomId::new(oxygen)))
                else {
                    continue;
                };
                let Ok(raw_smiles) = edited.to_smiles() else {
                    continue;
                };
                let Ok(raw_smiles) = String::from_utf8(raw_smiles.into_bytes()) else {
                    continue;
                };
                let Ok(product) = Molecule::from_smiles(&raw_smiles) else {
                    continue;
                };
                if product
                    .fragments()
                    .map_or(true, |fragments| fragments.len() != 1)
                {
                    continue;
                }
                let Ok(properties) = molecule_properties(&product) else {
                    continue;
                };
                if properties.formula_counts != target
                    || properties.exact_mass.map_or(true, |mass| {
                        (parent_mass - mass - 18.010564684).abs() > 0.00001
                    })
                {
                    continue;
                }
                results.push((
                    properties.canonical_smiles,
                    oxygen,
                    alpha,
                    beta,
                    broken_index,
                    promoted_index,
                ));
            }
        }
    }
    results
}

#[derive(Clone, Debug)]
pub struct FragmentComponent {
    pub bond_index: usize,
    pub atom_indices: [usize; 2],
    pub component_index: usize,
    pub component_smiles: String,
    pub companion_smiles: String,
    pub formal_charge: i32,
}

#[derive(Clone, Debug)]
pub struct ParentEnumeration {
    pub eligible_bond_count: usize,
    pub fragmentation_failure_bond_count: usize,
    pub radical_rejected_bond_count: usize,
    pub components: Vec<FragmentComponent>,
}

pub fn validate_parent_structure(smiles: &str) -> Result<Molecule, &'static str> {
    if smiles.trim().is_empty() {
        return Err("missing_smiles");
    }
    let molecule = Molecule::from_smiles(smiles).map_err(|_| "invalid_smiles")?;
    let fragments = molecule.fragments().map_err(|_| "invalid_smiles")?;
    if fragments.len() != 1 {
        return Err("disconnected_parent");
    }
    if molecule.atoms().iter().any(|atom| {
        ![1, 6, 7, 8, 9, 11, 15, 16, 17, 19, 35, 53].contains(&atom.atomic_number())
            || atom.isotope().is_some()
            || atom.radical_electrons() != 0
    }) {
        return Err("unsupported_structure");
    }
    Ok(molecule)
}

pub fn enumerate_parent_components(molecule: &Molecule) -> ParentEnumeration {
    use cosmolkit::{AtomId, BondId, BondOrder, SubgraphSelection};
    let mut result = ParentEnumeration {
        eligible_bond_count: 0,
        fragmentation_failure_bond_count: 0,
        radical_rejected_bond_count: 0,
        components: Vec::new(),
    };
    for (bond_index, bond) in molecule.bonds().iter().enumerate() {
        let begin = bond.begin().index();
        let end = bond.end().index();
        if bond.order() != BondOrder::Single
            || molecule.atoms()[begin].atomic_number() <= 1
            || molecule.atoms()[end].atomic_number() <= 1
        {
            continue;
        }
        let mut reached = vec![false; molecule.num_atoms()];
        let mut pending = vec![begin];
        reached[begin] = true;
        while let Some(atom) = pending.pop() {
            for (other_index, other_bond) in molecule.bonds().iter().enumerate() {
                if other_index == bond_index {
                    continue;
                }
                let left = other_bond.begin().index();
                let right = other_bond.end().index();
                let neighbor = if left == atom {
                    Some(right)
                } else if right == atom {
                    Some(left)
                } else {
                    None
                };
                if let Some(neighbor) = neighbor {
                    if !reached[neighbor] {
                        reached[neighbor] = true;
                        pending.push(neighbor);
                    }
                }
            }
        }
        if reached[end] {
            continue;
        }
        result.eligible_bond_count += 1;
        let atoms = (0..molecule.num_atoms()).map(AtomId::new).collect();
        let bonds = (0..molecule.num_bonds())
            .filter(|index| *index != bond_index)
            .map(BondId::new)
            .collect();
        let fragments = molecule
            .extract_subgraph(&SubgraphSelection::atoms_and_bonds(atoms, bonds))
            .and_then(|cut| cap_explicit_endpoints(cut.molecule(), [begin, end]))
            .and_then(|cut| cut.fragments());
        let fragments = match fragments {
            Ok(fragments) if fragments.len() == 2 => fragments,
            _ => {
                result.fragmentation_failure_bond_count += 1;
                continue;
            }
        };
        if fragments.iter().any(|fragment| {
            fragment
                .atoms()
                .iter()
                .any(|atom| atom.radical_electrons() != 0)
        }) {
            result.radical_rejected_bond_count += 1;
            continue;
        }
        let smiles: Result<Vec<String>, _> = fragments
            .iter()
            .map(|fragment| {
                fragment
                    .to_smiles()
                    .map_err(|error| error.to_string())
                    .and_then(|value| {
                        String::from_utf8(value.into_bytes()).map_err(|error| error.to_string())
                    })
            })
            .collect();
        let smiles = match smiles {
            Ok(smiles) => smiles,
            Err(_) => {
                result.fragmentation_failure_bond_count += 1;
                continue;
            }
        };
        for component_index in 0..2 {
            let mut atom_indices = [begin, end];
            atom_indices.sort();
            result.components.push(FragmentComponent {
                bond_index,
                atom_indices,
                component_index,
                component_smiles: smiles[component_index].clone(),
                companion_smiles: smiles[1 - component_index].clone(),
                formal_charge: fragments[component_index]
                    .atoms()
                    .iter()
                    .map(|atom| i32::from(atom.formal_charge()))
                    .sum(),
            });
        }
    }
    result
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_smiles_to_properties(
    inputs: Vec<Option<String>>,
) -> Vec<(String, Option<ChemistryTuple>)> {
    smiles_to_properties(&inputs)
        .into_iter()
        .map(|outcome| match outcome {
            ChemistryOutcome::Missing => ("missing".to_owned(), None),
            ChemistryOutcome::Failure(_) => ("failure".to_owned(), None),
            ChemistryOutcome::UnsupportedElements(properties) => {
                ("unsupported".to_owned(), Some(properties_tuple(properties)))
            }
            ChemistryOutcome::Success(properties) => {
                ("success".to_owned(), Some(properties_tuple(properties)))
            }
        })
        .collect()
}

#[cfg(feature = "python")]
type ChemistryTuple = (
    String,
    Option<String>,
    Option<String>,
    Vec<i64>,
    Option<f64>,
);
#[cfg(feature = "python")]
fn properties_tuple(properties: ChemistryProperties) -> ChemistryTuple {
    (
        properties.canonical_smiles,
        properties.inchi,
        properties.inchikey,
        properties.formula_counts.to_vec(),
        properties.exact_mass,
    )
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_inchi_to_smiles(inputs: Vec<Option<String>>) -> Vec<Option<String>> {
    inchi_to_smiles(&inputs)
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_msready(
    inputs: Vec<Option<String>>,
) -> Vec<(
    String,
    Option<ChemistryTuple>,
    Option<String>,
    Option<String>,
)> {
    msready(&inputs)
        .into_iter()
        .map(|outcome| match outcome {
            MsReadyOutcome::Missing => ("missing".to_owned(), None, None, None),
            MsReadyOutcome::Failure(error) => ("failure".to_owned(), None, None, Some(error)),
            MsReadyOutcome::NoEligible => ("no_eligible".to_owned(), None, None, None),
            MsReadyOutcome::Singleton(properties) => (
                "singleton".to_owned(),
                Some(properties_tuple(properties)),
                None,
                None,
            ),
            MsReadyOutcome::Multiple {
                submitted_smiles,
                debug_payload,
            } => (
                "multiple".to_owned(),
                None,
                Some(submitted_smiles),
                Some(debug_payload),
            ),
        })
        .collect()
}

#[cfg(feature = "python")]
#[pyclass(name = "MsReadyAudit")]
pub(crate) struct PyMsReadyAudit {
    pub(crate) audit: MsReadyAudit,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMsReadyAudit {
    #[new]
    #[pyo3(signature = (output=None))]
    fn new(output: Option<String>) -> PyResult<Self> {
        Ok(Self {
            audit: MsReadyAudit::new(output.as_deref().map(Path::new))?,
        })
    }

    #[pyo3(signature = (relation, row_id, original_smiles, submitted_smiles, debug_payload))]
    fn record(
        &mut self,
        relation: &str,
        row_id: &str,
        original_smiles: Option<&str>,
        submitted_smiles: &str,
        debug_payload: &str,
    ) -> PyResult<()> {
        Ok(self.audit.record(
            relation,
            row_id,
            original_smiles,
            submitted_smiles,
            debug_payload,
        )?)
    }

    fn finish(&mut self) -> PyResult<Option<(usize, String)>> {
        Ok(self
            .audit
            .finish()?
            .map(|(count, path)| (count, path.to_string_lossy().into_owned())))
    }
}

#[cfg(feature = "python")]
type FragmentTuple = (usize, Vec<usize>, usize, String, String, i32);
#[cfg(feature = "python")]
type ParentTuple = (
    Option<String>,
    Option<String>,
    Option<Vec<i64>>,
    usize,
    usize,
    usize,
    Vec<FragmentTuple>,
);

#[cfg(feature = "python")]
#[pyfunction]
fn native_enumerate_parents(inputs: Vec<Option<String>>) -> Vec<ParentTuple> {
    inputs
        .par_iter()
        .map(|input| {
            let Some(smiles) = input.as_deref() else {
                return (
                    Some("missing_smiles".to_owned()),
                    None,
                    None,
                    0,
                    0,
                    0,
                    Vec::new(),
                );
            };
            let molecule = match validate_parent_structure(smiles) {
                Ok(molecule) => molecule,
                Err(reason) => return (Some(reason.to_owned()), None, None, 0, 0, 0, Vec::new()),
            };
            let properties = match molecule_properties(&molecule) {
                Ok(properties) => properties,
                Err(error) => return (Some(error), None, None, 0, 0, 0, Vec::new()),
            };
            let enumeration = enumerate_parent_components(&molecule);
            let components = enumeration
                .components
                .into_iter()
                .map(|component| {
                    (
                        component.bond_index,
                        component.atom_indices.to_vec(),
                        component.component_index,
                        component.component_smiles,
                        component.companion_smiles,
                        component.formal_charge,
                    )
                })
                .collect();
            (
                None,
                Some(properties.canonical_smiles),
                Some(properties.formula_counts.to_vec()),
                enumeration.eligible_bond_count,
                enumeration.fragmentation_failure_bond_count,
                enumeration.radical_rejected_bond_count,
                components,
            )
        })
        .collect()
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_cosmolkit_version() -> &'static str {
    cosmolkit::version()
}

#[cfg(feature = "python")]
fn structure_identity_lookup(
    series: polars::prelude::Series,
) -> polars::prelude::PolarsResult<polars::prelude::DataFrame> {
    use polars::prelude::*;
    use std::collections::HashSet;
    let mut seen = HashSet::new();
    let values: Vec<Option<String>> = series
        .str()?
        .iter()
        .flatten()
        .filter(|value| !value.trim().is_empty() && seen.insert((*value).to_owned()))
        .map(|value| Some(value.to_owned()))
        .collect();
    let outcomes = msready(&values);
    let mut source = Vec::with_capacity(values.len());
    let mut ready = Vec::with_capacity(values.len());
    let mut keys = Vec::with_capacity(values.len());
    let mut bases = Vec::with_capacity(values.len());
    let mut statuses = Vec::with_capacity(values.len());
    let mut payloads = Vec::with_capacity(values.len());
    for (value, outcome) in values.into_iter().zip(outcomes) {
        source.push(value);
        let (smiles, key, status, payload) = match outcome {
            MsReadyOutcome::Singleton(properties) => {
                let key = properties.inchikey.filter(|key| {
                    let parts: Vec<&str> = key.split('-').collect();
                    parts.len() == 3
                        && parts[0].len() == 14
                        && parts[1].len() == 10
                        && parts[2].len() == 1
                        && parts
                            .iter()
                            .all(|part| part.bytes().all(|byte| byte.is_ascii_uppercase()))
                });
                let status = if key.is_some() {
                    "success"
                } else {
                    "inchikey_failed"
                };
                (Some(properties.canonical_smiles), key, status, None)
            }
            MsReadyOutcome::NoEligible => (Some("<INORGANIC>".to_owned()), None, "inorganic", None),
            MsReadyOutcome::Multiple { debug_payload, .. } => {
                (None, None, "multiple", Some(debug_payload))
            }
            MsReadyOutcome::Missing | MsReadyOutcome::Failure(_) => {
                (None, None, "msready_failed", None)
            }
        };
        bases.push(key.as_deref().map(|key| {
            key.split('-')
                .next()
                .expect("InChIKey component")
                .to_owned()
        }));
        ready.push(smiles);
        keys.push(key);
        statuses.push(status);
        payloads.push(payload);
    }
    DataFrame::new(
        series.len().min(source.len()),
        vec![
            Series::new("structure_smiles".into(), source).into(),
            Series::new("structure_smiles_msready".into(), ready).into(),
            Series::new("structure_inchikey".into(), keys).into(),
            Series::new("structure_base_inchikey".into(), bases).into(),
            Series::new("structure_standardization_status".into(), statuses).into(),
            Series::new("_msready_payload".into(), payloads).into(),
        ],
    )
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_structure_identity_lookup(
    series: pyo3_polars::PySeries,
) -> PyResult<pyo3_polars::PyDataFrame> {
    structure_identity_lookup(series.0)
        .map(pyo3_polars::PyDataFrame)
        .map_err(crate::python_errors::polars_error)
}

#[cfg(feature = "python")]
fn attach_structure_identities(
    candidates: polars::prelude::DataFrame,
    library: polars::prelude::DataFrame,
    identity: polars::prelude::DataFrame,
    audit: &mut MsReadyAudit,
) -> polars::prelude::PolarsResult<(polars::prelude::DataFrame, polars::prelude::DataFrame)> {
    use polars::prelude::*;
    let rejected = identity
        .clone()
        .lazy()
        .filter(col("structure_standardization_status").eq(lit("multiple")))
        .select([col("structure_smiles"), col("_msready_payload")])
        .collect()?;
    let candidate_rejected = candidates
        .clone()
        .lazy()
        .join(
            rejected.clone().lazy(),
            [col("recovered_smiles_raw")],
            [col("structure_smiles")],
            JoinArgs::new(JoinType::Inner),
        )?
        .collect()?;
    let library_rejected = library
        .clone()
        .lazy()
        .join(
            rejected.lazy(),
            [col("smiles")],
            [col("structure_smiles")],
            JoinArgs::new(JoinType::Inner),
        )?
        .collect()?;
    for (relation, rows, id_column, submitted_column) in [
        (
            "candidate",
            &candidate_rejected,
            "source_row_id",
            "recovered_smiles_raw",
        ),
        ("library", &library_rejected, "library_row_id", "smiles"),
    ] {
        for row in 0..rows.height() {
            let id = rows.column(id_column)?.get(row)?.to_string();
            let original = rows.column("smiles")?.str()?.get(row);
            let submitted = rows
                .column(submitted_column)?
                .str()?
                .get(row)
                .ok_or_else(|| PolarsError::ComputeError("missing submitted SMILES".into()))?;
            let payload = rows
                .column("_msready_payload")?
                .str()?
                .get(row)
                .ok_or_else(|| PolarsError::ComputeError("missing MSReady payload".into()))?;
            audit
                .record(relation, &id, original, submitted, payload)
                .map_err(|error| PolarsError::ComputeError(error.to_string().into()))?;
        }
    }
    let replace_columns: Vec<PlSmallStr> = [
        "recovered_smiles_msready",
        "recovered_inchikey",
        "recovered_base_inchikey",
        "standardization_status",
    ]
    .into_iter()
    .filter(|name| candidates.column(name).is_ok())
    .map(Into::into)
    .collect();
    let candidate_frame = candidates.lazy().join(
        candidate_rejected.lazy().select([col("source_row_id")]),
        [col("source_row_id")],
        [col("source_row_id")],
        JoinArgs { maintain_order: MaintainOrderJoin::Left, ..JoinArgs::new(JoinType::Anti) },
    )?;
    let library_frame = library.lazy().join(
        library_rejected.lazy().select([col("library_row_id")]),
        [col("library_row_id")],
        [col("library_row_id")],
        JoinArgs { maintain_order: MaintainOrderJoin::Left, ..JoinArgs::new(JoinType::Anti) },
    )?;
    let identities = identity
        .lazy()
        .filter(col("structure_standardization_status").neq(lit("multiple")));
    let candidate_identity = identities.clone().select([
        col("structure_smiles").alias("recovered_smiles_raw"),
        col("structure_smiles_msready").alias("recovered_smiles_msready"),
        col("structure_inchikey").alias("recovered_inchikey"),
        col("structure_base_inchikey").alias("recovered_base_inchikey"),
        col("structure_standardization_status").alias("standardization_status_identity"),
    ]);
    let candidate_output = candidate_frame
        .drop(cols(replace_columns))
        .left_join(
            candidate_identity,
            col("recovered_smiles_raw"),
            col("recovered_smiles_raw"),
        )
        .with_columns([when(col("recovery_status").eq(lit("unique")))
            .then(col("standardization_status_identity"))
            .otherwise(lit("not_attempted"))
            .alias("standardization_status")])
        .drop(cols(["standardization_status_identity"]))
        .collect()?;
    let library_identity = identities.select([
        col("structure_smiles").alias("smiles"),
        col("structure_smiles_msready").alias("library_smiles_msready"),
        col("structure_inchikey").alias("library_inchikey_recomputed"),
        col("structure_base_inchikey").alias("library_base_inchikey_recomputed"),
        col("structure_standardization_status").alias("library_standardization_status"),
    ]);
    let library_output = library_frame
        .left_join(library_identity, col("smiles"), col("smiles"))
        .with_columns([when(
            col("smiles")
                .is_null()
                .or(col("smiles").str().strip_chars(lit(NULL)).eq(lit(""))),
        )
        .then(lit("missing_smiles"))
        .otherwise(col("library_standardization_status"))
        .alias("library_standardization_status")])
        .collect()?;
    Ok((candidate_output, library_output))
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_attach_structure_identities(
    candidates: pyo3_polars::PyDataFrame,
    library: pyo3_polars::PyDataFrame,
    identity: pyo3_polars::PyDataFrame,
    mut audit: PyRefMut<'_, PyMsReadyAudit>,
) -> PyResult<(pyo3_polars::PyDataFrame, pyo3_polars::PyDataFrame)> {
    attach_structure_identities(candidates.0, library.0, identity.0, &mut audit.audit)
        .map(|(candidates, library)| {
            (
                pyo3_polars::PyDataFrame(candidates),
                pyo3_polars::PyDataFrame(library),
            )
        })
        .map_err(crate::python_errors::polars_error)
}

fn cap_explicit_endpoints(
    molecule: &Molecule,
    endpoints: [usize; 2],
) -> Result<Molecule, cosmolkit::OperationError> {
    use cosmolkit::{AtomId, AtomSpec};
    let mut capped = molecule.clone();
    for index in endpoints {
        let atom = &capped.atoms()[index];
        if !atom.no_implicit() {
            continue;
        }
        let mut replacement = AtomSpec::new(atom.element())
            .with_formal_charge(atom.formal_charge())
            .with_explicit_hydrogens(
                atom.explicit_hydrogens()
                    .checked_add(1)
                    .expect("explicit hydrogen count overflow during bond capping"),
            )
            .with_chiral_tag(atom.chiral_tag())
            .with_aromatic(atom.is_aromatic())
            .with_no_implicit(atom.no_implicit())
            .with_hybridization(atom.hybridization());
        if let Some(map) = atom.atom_map() {
            replacement = replacement.with_atom_map(map);
        }
        capped = capped.with_atom_replaced(AtomId::new(index), &replacement, true)?;
    }
    Ok(capped)
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_sanitize_pubchem_smiles(
    series: pyo3_polars::PySeries,
) -> PyResult<pyo3_polars::PySeries> {
    use polars::prelude::*;
    let values = series.0.str().map_err(crate::python_errors::polars_error)?;
    let inputs: Vec<&str> = values
        .iter()
        .map(|value| {
            value.ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("SMILES must be strings"))
        })
        .collect::<PyResult<_>>()?;
    let params = cosmolkit::SmilesWriteParams {
        isomeric_smiles: false,
        ..Default::default()
    };
    let results: Vec<String> = inputs
        .par_iter()
        .map(|input| {
            Molecule::from_smiles(input)
                .ok()
                .and_then(|molecule| molecule.to_smiles_with_params(&params).ok())
                .and_then(|text| String::from_utf8(text.into_bytes()).ok())
                .unwrap_or_default()
        })
        .collect();
    Ok(pyo3_polars::PySeries(Series::new(
        series.0.name().clone(),
        results,
    )))
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_smiles_formula_counts(series: pyo3_polars::PySeries) -> PyResult<pyo3_polars::PySeries> {
    use polars::prelude::*;
    let values = series.0.str().map_err(crate::python_errors::polars_error)?;
    let inputs: Vec<Option<&str>> = values.iter().collect();
    let counts: Result<Vec<[i64; 12]>, String> = inputs
        .par_iter()
        .map(|value| {
            let Some(value) = value else {
                return Ok([0; 12]);
            };
            let molecule = match Molecule::from_smiles(value) {
                Ok(molecule) => molecule,
                Err(_) => return Ok([0; 12]),
            };
            let formula = molecule
                .molecular_formula()
                .map_err(|error| error.to_string())?;
            formula_counts(&formula)
        })
        .collect();
    let rows: Vec<Option<Series>> = counts
        .map_err(pyo3::exceptions::PyValueError::new_err)?
        .into_iter()
        .map(|counts| Some(Series::new(PlSmallStr::EMPTY, counts.as_slice())))
        .collect();
    let output = Series::new(series.0.name().clone(), rows)
        .cast(&DataType::Array(Box::new(DataType::Int64), 12))
        .map_err(crate::python_errors::polars_error)?;
    Ok(pyo3_polars::PySeries(output))
}

#[cfg(feature = "python")]
fn exact_mass_from_smiles(smiles: Option<&str>) -> Option<f64> {
    let Some(smiles) = smiles else {
        return Some(-1.0);
    };
    if smiles.is_empty() {
        return Some(0.0);
    }
    Molecule::from_smiles(smiles)
        .ok()?
        .exact_molecular_weight()
        .ok()
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_exact_mass(smiles: Option<&str>) -> Option<f64> {
    exact_mass_from_smiles(smiles)
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_exact_mass_batch(smiles: Vec<Option<String>>) -> Vec<Option<f64>> {
    smiles
        .par_iter()
        .map(|value| exact_mass_from_smiles(value.as_deref()))
        .collect()
}
