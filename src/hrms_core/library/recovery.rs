//! Structural recovery of isolated MSn products.

mod inputs;

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::chemistry::{self, ChemistryOutcome, ChemistryProperties, MsReadyOutcome};
use crate::mass_decomposition::algorithms::MassDecomposer;
use crate::mass_decomposition::common::DecompositionParams;
use crate::mass_decomposition::ionization::{IonPolarity, decompose_ion};
use polars::prelude::*;
use rayon::prelude::*;

const ELEMENTS: [&str; 12] = [
    "H", "C", "N", "O", "F", "Na", "P", "S", "Cl", "K", "Br", "I",
];

pub struct RecoveryBatch {
    pub rows: DataFrame,
    pub statuses: BTreeMap<String, usize>,
}

#[derive(Clone)]
struct Loss {
    mode: &'static str,
    counts: [i64; 12],
    formula: String,
    water_count: usize,
}

fn parse_formula(value: &str) -> Option<[i64; 12]> {
    let bytes = value.as_bytes();
    let mut counts = [0_i64; 12];
    let mut index = 0;
    while index < bytes.len() {
        if !bytes[index].is_ascii_uppercase() {
            return None;
        }
        let start = index;
        index += 1;
        if index < bytes.len() && bytes[index].is_ascii_lowercase() {
            index += 1;
        }
        let element = ELEMENTS
            .iter()
            .position(|symbol| *symbol == &value[start..index])?;
        let start_count = index;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        let count = if start_count == index {
            1
        } else {
            if bytes[start_count] == b'0' {
                return None;
            }
            value[start_count..index].parse::<i64>().ok()?
        };
        counts[element] = counts[element].checked_add(count)?;
        if counts[element] > i32::MAX as i64 {
            return None;
        }
    }
    counts.iter().any(|count| *count > 0).then_some(counts)
}

fn normalized_formula(counts: &[i64; 12]) -> String {
    let order: &[usize] = if counts[1] > 0 {
        &[1, 0, 10, 8, 4, 11, 9, 2, 5, 3, 6, 7]
    } else {
        &[10, 1, 8, 4, 0, 11, 9, 2, 5, 3, 6, 7]
    };
    let mut result = String::new();
    for &index in order {
        if counts[index] > 0 {
            result.push_str(ELEMENTS[index]);
            if counts[index] != 1 {
                result.push_str(&counts[index].to_string());
            }
        }
    }
    result
}

fn normalize_loss_label(value: &str, mode: &str) -> String {
    use regex::Regex;
    use std::sync::LazyLock;

    static PARENTHESIZED: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^\[\(M((?:-[a-zA-Z0-9]+)+)\)([+-]H)\]([+-])$")
            .expect("valid loss alias pattern")
    });
    static UNBRACKETED_NEGATIVE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^M-H-[A-Za-z0-9-]+$").expect("valid negative loss alias pattern")
    });
    let text: String = value
        .chars()
        .filter(|character| !character.is_whitespace())
        .map(|character| match character {
            '−' | '–' | '—' => '-',
            other => other,
        })
        .collect();
    if let Some(capture) = PARENTHESIZED.captures(&text) {
        return format!("[M{}{}]{}", &capture[1], &capture[2], &capture[3]);
    }
    if mode == "N" && UNBRACKETED_NEGATIVE.is_match(&text) {
        return format!("[{text}]-");
    }
    text
}

fn parse_loss(value: &str) -> Result<Loss, &'static str> {
    let text: String = value
        .chars()
        .filter(|character| !character.is_whitespace())
        .map(|character| match character {
            '−' | '–' | '—' => '-',
            other => other,
        })
        .collect();
    let (body, mode) = if let Some(body) = text
        .strip_prefix("[M")
        .and_then(|text| text.strip_suffix("]+"))
    {
        (body, "P")
    } else if let Some(body) = text
        .strip_prefix("[M")
        .and_then(|text| text.strip_suffix("]-"))
    {
        (body, "N")
    } else if let Some(body) = text
        .strip_prefix("[M")
        .and_then(|text| text.strip_suffix("]1+"))
    {
        (body, "P")
    } else if let Some(body) = text
        .strip_prefix("[M")
        .and_then(|text| text.strip_suffix("]1-"))
    {
        (body, "N")
    } else {
        return Err("unsupported_ion");
    };
    let bytes = body.as_bytes();
    let mut offset = 0;
    let mut carrier = false;
    let mut counts = [0_i64; 12];
    let mut water_count = 0_usize;
    while offset < bytes.len() {
        let sign = bytes[offset];
        if sign != b'+' && sign != b'-' {
            return Err("unsupported_ion");
        }
        offset += 1;
        let coefficient_start = offset;
        while offset < bytes.len() && bytes[offset].is_ascii_digit() {
            offset += 1;
        }
        let coefficient_text = &body[coefficient_start..offset];
        let coefficient = if coefficient_text.is_empty() {
            1
        } else {
            if coefficient_text.starts_with('0') {
                return Err("unsupported_ion");
            }
            coefficient_text
                .parse::<i64>()
                .map_err(|_| "unsupported_ion")?
        };
        let start = offset;
        while offset < bytes.len() && bytes[offset] != b'+' && bytes[offset] != b'-' {
            offset += 1;
        }
        let formula = &body[start..offset];
        if !carrier
            && coefficient_text.is_empty()
            && formula == "H"
            && sign == if mode == "P" { b'+' } else { b'-' }
        {
            carrier = true;
            continue;
        }
        if sign != b'-' {
            return Err("unsupported_ion");
        }
        let term = parse_formula(formula).ok_or("unsupported_ion")?;
        if [0, 2, 4, 5, 6, 8, 9, 10, 11]
            .iter()
            .map(|&i| term[i])
            .sum::<i64>()
            % 2
            != 0
        {
            return Err("unsupported_radical_loss");
        }
        if term == [2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0] {
            water_count += coefficient as usize;
        }
        for i in 0..12 {
            counts[i] = counts[i]
                .checked_add(term[i].checked_mul(coefficient).ok_or("unsupported_ion")?)
                .ok_or("unsupported_ion")?;
            if counts[i] > i32::MAX as i64 {
                return Err("unsupported_ion");
            }
        }
    }
    if !carrier {
        return Err("unsupported_ion");
    }
    if counts.iter().all(|count| *count == 0) {
        return Err("ordinary_ion");
    }
    Ok(Loss {
        mode,
        formula: normalized_formula(&counts),
        counts,
        water_count,
    })
}

#[derive(Clone)]
struct Product {
    smiles: String,
    provenance: String,
    formula: Option<[i64; 12]>,
}

fn properties(smiles: &str) -> Option<ChemistryProperties> {
    match chemistry::smiles_to_properties(&[Some(smiles.to_owned())])
        .into_iter()
        .next()?
    {
        ChemistryOutcome::Success(properties) => Some(properties),
        _ => None,
    }
}

fn components(smiles: &str, cache: &mut HashMap<String, Vec<Product>>) -> Vec<Product> {
    if let Some(products) = cache.get(smiles) {
        return products.clone();
    }
    let products = chemistry::validate_parent_structure(smiles)
        .ok()
        .map(|parent| {
            chemistry::enumerate_parent_components(&parent)
                .components
                .into_iter()
                .filter(|component| component.formal_charge == 0)
                .map(|component| Product {
                    formula: chemistry::smiles_formula_counts(&component.component_smiles),
                    smiles: component.component_smiles,
                    provenance: format!(
                        "direct:bond={}:atoms={:?}",
                        component.bond_index, component.atom_indices
                    ),
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    cache.insert(smiles.to_owned(), products.clone());
    products
}

fn waters(smiles: &str, cache: &mut HashMap<String, Vec<Product>>) -> Vec<Product> {
    if let Some(products) = cache.get(smiles) {
        return products.clone();
    }
    let products = chemistry::enumerate_dehydrations(smiles)
        .into_iter()
        .map(|product| Product {
            formula: chemistry::smiles_formula_counts(&product.component_smiles),
            smiles: product.component_smiles,
            provenance: format!("water_elimination:site={:?}", product.elimination_site),
        })
        .collect::<Vec<_>>();
    cache.insert(smiles.to_owned(), products.clone());
    products
}

fn string_at(frame: &DataFrame, name: &str, index: usize) -> Option<String> {
    frame
        .column(name)
        .ok()?
        .str()
        .ok()?
        .get(index)
        .map(str::to_owned)
}

fn boolean_at(frame: &DataFrame, name: &str, index: usize) -> bool {
    frame
        .column(name)
        .ok()
        .and_then(|column| column.bool().ok())
        .and_then(|column| column.get(index))
        .unwrap_or(false)
}

fn list_f64_at(frame: &DataFrame, name: &str, index: usize) -> Option<Vec<f64>> {
    let value = frame.column(name).ok()?.list().ok()?.get_as_series(index)?;
    value.f64().ok()?.iter().collect()
}

fn property_for(
    smiles: &str,
    cache: &mut HashMap<String, Option<ChemistryProperties>>,
) -> Option<ChemistryProperties> {
    if let Some(value) = cache.get(smiles) {
        return value.clone();
    }
    let value = properties(smiles);
    cache.insert(smiles.to_owned(), value.clone());
    value
}

fn matching_formulae(
    parent: &[i64; 12],
    mode: &str,
    mass: f64,
    tolerance: f64,
    cache: &mut HashMap<([i64; 12], bool, u64), Vec<[i64; 12]>>,
) -> PolarsResult<Vec<[i64; 12]>> {
    let positive = mode == "P";
    let key = (*parent, positive, mass.to_bits());
    if let Some(value) = cache.get(&key) {
        return Ok(value.clone());
    }
    let mut maximum = [0_i32; 12];
    for index in 0..12 {
        maximum[index] = i32::try_from(parent[index]).map_err(|_| {
            PolarsError::ComputeError("Parent formula exceeds decomposition bounds".into())
        })?;
    }
    maximum[0] += if positive { 1 } else { -1 };
    if maximum.iter().any(|value| *value < 0) {
        return Ok(Vec::new());
    }
    let decomposer = MassDecomposer::new([0_i32; 12], maximum).map_err(|error| {
        PolarsError::ComputeError(format!("Could not construct mass decomposer: {error}").into())
    })?;
    let parameters = DecompositionParams {
        tolerance_ppm: tolerance,
        min_dbe: -10.0,
        max_dbe: 100.0,
        allow_half_integer: true,
    };
    let polarity = if positive {
        IonPolarity::Positive
    } else {
        IonPolarity::Negative
    };
    let formulas = decompose_ion(&decomposer, mass, &parameters, polarity)
        .0
        .into_iter()
        .filter_map(|formula| {
            let mut neutral = [0_i64; 12];
            for index in 0..12 {
                neutral[index] = i64::from(formula[index]);
            }
            neutral[0] -= if positive { 1 } else { -1 };
            neutral.iter().all(|count| *count >= 0).then_some(neutral)
        })
        .collect::<Vec<_>>();
    cache.insert(key, formulas.clone());
    Ok(formulas)
}

fn paired_cuts(
    smiles: &str,
    targets: &[[i64; 12]],
    cache: &mut HashMap<(String, Vec<[i64; 12]>), Vec<Product>>,
) -> Vec<Product> {
    let mut targets = targets.to_vec();
    targets.sort_unstable();
    targets.dedup();
    let key = (smiles.to_owned(), targets);
    if let Some(products) = cache.get(&key) {
        return products.clone();
    }
    let products = chemistry::enumerate_targeted_two_bond_cleavages(smiles, &key.1)
        .into_iter()
        .map(|product| Product {
            formula: chemistry::smiles_formula_counts(&product.component_smiles),
            smiles: product.component_smiles,
            provenance: format!(
                "{}:first_bond={}:first_atoms={:?}:bond={}:atoms={:?}:retained={:?}",
                product.cut_path,
                product.first_bond_index,
                product.first_bond_atom_indices,
                product.bond_index,
                product.bond_atom_indices,
                product.retained_atom_indices
            ),
        })
        .collect::<Vec<_>>();
    cache.insert(key, products.clone());
    products
}

fn combine(first: &Product, second: &Product, path: &str) -> Product {
    Product {
        formula: second.formula,
        smiles: second.smiles.clone(),
        provenance: format!(
            "{path}:intermediate={};first={};second={}",
            first.smiles, first.provenance, second.provenance
        ),
    }
}

fn event_products(
    smiles: &str,
    targets: &[[i64; 12]],
    allow_water: bool,
    max_cleavages: u8,
    component_cache: &mut HashMap<String, Vec<Product>>,
    water_cache: &mut HashMap<String, Vec<Product>>,
    pair_cache: &mut HashMap<(String, Vec<[i64; 12]>), Vec<Product>>,
) -> Vec<Product> {
    let bridges = components(smiles, component_cache);
    let water_products = if allow_water {
        waters(smiles, water_cache)
    } else {
        Vec::new()
    };
    let mut products = bridges.clone();
    products.extend(water_products.clone());
    if max_cleavages == 2 {
        products.extend(paired_cuts(smiles, targets, pair_cache));
        for first in bridges.iter().chain(water_products.iter()) {
            let Some(formula) = first.formula else {
                continue;
            };
            if !targets
                .iter()
                .any(|target| (0..12).all(|index| formula[index] >= target[index]))
            {
                continue;
            }
            for second in components(&first.smiles, component_cache) {
                products.push(combine(first, &second, "second_cut"));
            }
            if allow_water {
                for second in waters(&first.smiles, water_cache) {
                    products.push(combine(first, &second, "water_step"));
                }
            }
        }
    }
    products
}

/// Recover only spectra for which the measured mass supports one distinct product identity.
pub fn recover_batch(
    input: &DataFrame,
    structure_list: Option<&Path>,
    max_cleavages: u8,
    mass_ppm: f64,
) -> PolarsResult<RecoveryBatch> {
    if !(1..=2).contains(&max_cleavages) || !mass_ppm.is_finite() || mass_ppm <= 0.0 {
        return Err(PolarsError::ComputeError(
            "Recovery requires max_cleavages 1 or 2 and a positive finite mass tolerance".into(),
        ));
    }
    let prepared = inputs::prepare_input(input, structure_list)?;
    // Keep nearby repeat acquisitions together to share chemistry caches.
    // Indexed parallel iteration preserves the input order across partitions.
    const PARTITION_SIZE: usize = 512;
    let partitions = prepared.height().div_ceil(PARTITION_SIZE).max(1);
    let results = (0..partitions)
        .into_par_iter()
        .map(|index| {
            let part = prepared.slice(((index * PARTITION_SIZE) as i64, PARTITION_SIZE));
            recover_partition(part, max_cleavages, mass_ppm)
        })
        .collect::<PolarsResult<Vec<_>>>()?;
    let mut results = results.into_iter();
    let mut combined = results.next().expect("at least one partition");
    for part in results {
        combined.rows.vstack_mut(&part.rows)?;
        for (status, count) in part.statuses {
            *combined.statuses.entry(status).or_default() += count;
        }
    }
    Ok(combined)
}

fn recover_partition(
    prepared: DataFrame,
    max_cleavages: u8,
    mass_ppm: f64,
) -> PolarsResult<RecoveryBatch> {
    let mut statuses = BTreeMap::<String, usize>::new();
    let mut component_cache = HashMap::new();
    let mut water_cache = HashMap::new();
    let mut pair_cache = HashMap::new();
    let mut property_cache = HashMap::new();
    let mut formula_cache = HashMap::new();
    let mut identity_cache = HashMap::<String, Option<ChemistryProperties>>::new();
    let mut selected = Vec::<IdxSize>::new();
    let mut levels = Vec::<i64>::new();
    let mut modes = Vec::<String>::new();
    let mut isolated = Vec::<f64>::new();
    let mut losses = Vec::<Option<String>>::new();
    let mut product_properties = Vec::<ChemistryProperties>::new();
    let mut provenance = Vec::<Vec<String>>::new();
    let mslevels = prepared.column("mslevel")?.i64()?;
    for row in 0..prepared.height() {
        // Bound cache memory even when a batch contains many unrelated structures.
        if component_cache.len()
            + water_cache.len()
            + pair_cache.len()
            + property_cache.len()
            + formula_cache.len()
            + identity_cache.len()
            > 8192
        {
            component_cache.clear();
            water_cache.clear();
            pair_cache.clear();
            property_cache.clear();
            formula_cache.clear();
            identity_cache.clear();
        }
        let level = mslevels.get(row).unwrap_or(0);
        let label = string_at(&prepared, "raw_precursor_type", row).unwrap_or_default();
        let mode = string_at(&prepared, "ion_mode", row).unwrap_or_default();
        let normalized_label = normalize_loss_label(&label, &mode);
        let eligible_ms2 =
            level == 2 && normalized_label.contains('-') && normalized_label != "[M-H]-";
        if level < 3 && !eligible_ms2 {
            continue;
        }
        let spectype = string_at(&prepared, "spectype", row)
            .unwrap_or_default()
            .to_ascii_uppercase();
        if boolean_at(&prepared, "is_recovered_ms2", row)
            || spectype.contains("PSEUDO")
            || spectype.contains("UNKNOWN_MSN_EXPORT")
        {
            continue;
        }
        let mut status = "unique";
        let resolution = string_at(&prepared, "parent_resolution", row).unwrap_or_default();
        let parent_smiles = string_at(&prepared, "parent_smiles", row);
        let conflict = [
            "inline_key_conflict",
            "inline_formula_conflict",
            "external_structure_conflict",
        ]
        .iter()
        .any(|name| boolean_at(&prepared, name, row));
        if conflict {
            status = "parent_conflict";
        } else if !matches!(resolution.as_str(), "inline" | "exact") || parent_smiles.is_none() {
            status = "missing_parent";
        }
        let charge = prepared
            .column("charge")
            .ok()
            .and_then(|column| column.i64().ok())
            .and_then(|column| column.get(row));
        let precursor_type = string_at(&prepared, "precursor_type", row).unwrap_or_default();
        let loss = if level == 2 {
            Some(parse_loss(&normalized_label))
        } else {
            None
        };
        if status == "unique" {
            if let Some(Err(reason)) = &loss {
                status = reason;
            } else if !matches!(mode.as_str(), "P" | "N")
                || (string_at(&prepared, "raw_charge", row).is_some() && charge.is_none())
                || charge.is_some_and(|charge| charge != if mode == "P" { 1 } else { -1 })
                || (level >= 3 && precursor_type != if mode == "P" { "[M+H]+" } else { "[M-H]-" })
                || loss
                    .as_ref()
                    .and_then(|value| value.as_ref().ok())
                    .is_some_and(|value| value.mode != mode)
            {
                status = "unsupported_ion";
            }
        }
        let path = list_f64_at(&prepared, "msn_precursor_mzs", row).unwrap_or_default();
        if status == "unique" && path.is_empty() {
            status = "missing_isolation_path";
        }
        if status == "unique"
            && (path.len() != (level - 1) as usize
                || path.iter().any(|value| !value.is_finite() || *value <= 0.0))
        {
            status = "invalid_isolation_path";
        }
        let peaks = list_f64_at(&prepared, "raw_spectrum_mz", row);
        let intensities = list_f64_at(&prepared, "raw_spectrum_intensity", row);
        if status == "unique"
            && !peaks
                .as_ref()
                .zip(intensities.as_ref())
                .is_some_and(|(mz, intensity)| {
                    !mz.is_empty()
                        && mz.len() == intensity.len()
                        && mz.iter().all(|value| value.is_finite() && *value > 0.0)
                        && intensity
                            .iter()
                            .all(|value| value.is_finite() && *value >= 0.0)
                        && mz.iter().zip(intensity).any(|(mz, intensity)| {
                            mz.is_finite()
                                && *mz > 0.0
                                && *mz < path[path.len() - 1] - 1.0
                                && intensity.is_finite()
                                && *intensity > 0.0
                        })
                })
        {
            status = "unusable_peaks";
        }
        if status != "unique" {
            *statuses.entry(status.to_owned()).or_default() += 1;
            continue;
        }
        let parent_smiles = parent_smiles.expect("parent presence checked");
        let Some(parent) = property_for(&parent_smiles, &mut property_cache) else {
            *statuses.entry("invalid_parent".to_owned()).or_default() += 1;
            continue;
        };
        if chemistry::validate_parent_structure(&parent_smiles).is_err() {
            *statuses.entry("invalid_parent".to_owned()).or_default() += 1;
            continue;
        }
        if let Some(metadata) =
            string_at(&prepared, "molecular_formula", row).filter(|value| !value.is_empty())
        {
            if parse_formula(&metadata) != Some(parent.formula_counts) {
                *statuses
                    .entry("parent_formula_mismatch".to_owned())
                    .or_default() += 1;
                continue;
            }
        }
        let mut targets = matching_formulae(
            &parent.formula_counts,
            &mode,
            *path.last().expect("path checked"),
            mass_ppm,
            &mut formula_cache,
        )?;
        let loss = loss.and_then(Result::ok);
        if let Some(loss) = &loss {
            let mut target = parent.formula_counts;
            for index in 0..12 {
                target[index] -= loss.counts[index];
            }
            if target.iter().any(|value| *value < 0) || target.iter().all(|value| *value == 0) {
                *statuses
                    .entry("invalid_loss_formula".to_owned())
                    .or_default() += 1;
                continue;
            }
            targets.retain(|formula| *formula == target);
        }
        if targets.is_empty() {
            *statuses.entry("no_formula".to_owned()).or_default() += 1;
            continue;
        }
        let allow_water = level >= 3 || loss.as_ref().is_some_and(|loss| loss.water_count > 0);
        let mut products = event_products(
            &parent_smiles,
            &targets,
            allow_water,
            max_cleavages,
            &mut component_cache,
            &mut water_cache,
            &mut pair_cache,
        );
        // A pathway may begin with an in-source loss, which is its own event.
        // Its annotated composition and measured mass must both support it.
        let first_loss = string_at(&prepared, "msn_pathway", row)
            .and_then(|pathway| pathway.split("=>").next().map(str::to_owned))
            .and_then(|first| parse_loss(&normalize_loss_label(&first, &mode)).ok());
        if level >= 4 || (level >= 3 && first_loss.is_some()) {
            let mut intermediates = vec![Product {
                smiles: parent_smiles.clone(),
                provenance: "parent".to_owned(),
                formula: Some(parent.formula_counts),
            }];
            let start = if first_loss.is_some() { 0 } else { 1 };
            for (step, &measured) in path.iter().enumerate().skip(start) {
                let mut step_targets = matching_formulae(
                    &parent.formula_counts,
                    &mode,
                    measured,
                    mass_ppm,
                    &mut formula_cache,
                )?;
                if step == 0 {
                    let loss = first_loss.as_ref().expect("first loss checked");
                    let mut target = parent.formula_counts;
                    for (count, removed) in target.iter_mut().zip(loss.counts) {
                        *count -= removed;
                    }
                    step_targets.retain(|formula| loss.mode == mode && *formula == target);
                }
                let mut next = Vec::new();
                for first in &intermediates {
                    let descendants = event_products(
                        &first.smiles,
                        &step_targets,
                        true,
                        max_cleavages,
                        &mut component_cache,
                        &mut water_cache,
                        &mut pair_cache,
                    );
                    for descendant in descendants {
                        if descendant
                            .formula
                            .is_some_and(|formula| step_targets.contains(&formula))
                        {
                            next.push(combine(first, &descendant, "measured_step"));
                        }
                    }
                }
                intermediates = next;
                if intermediates.is_empty() {
                    break;
                }
            }
            products.extend(intermediates);
        }
        let mut identities = BTreeMap::<String, (ChemistryProperties, Vec<String>)>::new();
        let mut unkeyed_product = false;
        for product in products {
            if !product
                .formula
                .is_some_and(|formula| targets.contains(&formula))
            {
                continue;
            }
            let Some(product_property) = property_for(&product.smiles, &mut property_cache) else {
                continue;
            };
            let identity = identity_cache
                .entry(product.smiles.clone())
                .or_insert_with(|| {
                    match chemistry::msready(&[Some(product.smiles.clone())])
                        .into_iter()
                        .next()
                    {
                        Some(MsReadyOutcome::Singleton(property)) => Some(property),
                        _ => None,
                    }
                });
            let chosen = identity.clone().unwrap_or(product_property);
            let Some(key) = chosen
                .inchikey
                .as_deref()
                .and_then(inputs::connectivity)
                .map(str::to_owned)
            else {
                unkeyed_product = true;
                continue;
            };
            let entry = identities
                .entry(key)
                .or_insert_with(|| (chosen, Vec::new()));
            if !entry.1.contains(&product.provenance) {
                entry.1.push(product.provenance);
            }
        }
        if unkeyed_product {
            *statuses.entry("unkeyed_product".to_owned()).or_default() += 1;
            continue;
        }
        if identities.is_empty() {
            *statuses.entry("no_structure".to_owned()).or_default() += 1;
            continue;
        }
        if identities.len() > 1 {
            *statuses.entry("ambiguous".to_owned()).or_default() += 1;
            continue;
        }
        let (_, (property, cuts)) = identities.into_iter().next().expect("one identity checked");
        selected.push(row as IdxSize);
        levels.push(level);
        modes.push(mode);
        isolated.push(*path.last().expect("path checked"));
        losses.push(loss.map(|loss| loss.formula));
        product_properties.push(property);
        provenance.push(cuts);
        *statuses.entry("unique".to_owned()).or_default() += 1;
    }
    let indices = IdxCa::from_vec("recovery_rows".into(), selected);
    let mut rows = prepared.take(&indices)?;
    let parent_name = rows.column("name").ok().cloned();
    for name in [
        "molecular_formula_array",
        "precursor_formula",
        "precursor_formula_array",
        "cleaned_normalized_spectra",
        "cleaned_normalized_mz",
        "cleaned_normalized_intensity",
        "cleaned_fragment_formulas_str",
        "cleaned_fragment_errors_ppm",
        "spectral_information_score_with_hydrogens",
        "num_explained_peaks",
        "explained_intensity_raw",
        "Isotope",
        "Cation",
        "Multimer",
        "MultiCharge",
        "Fragment",
        "iupac_name",
        "enamine_catalog_id",
        "cleaned_spectrum_mz",
        "cleaned_spectrum_intensity",
        "cleaned_fragment_formulas",
        "cleaned_fragment_formula",
        "explained_intensity",
        "spectral_information",
        "spectral_information_score",
        "molecular_ion_intensity",
        "clean_precursor",
        "spectrum_id",
        "spectrum_hash",
        "compound_id",
        "id",
        "pubchem_cid",
        "cas",
        "adduct",
        "adduct_formula",
        "name",
    ] {
        if rows.column(name).is_ok() {
            rows.drop_in_place(name)?;
        }
    }
    if let Some(mut parent_name) = parent_name {
        parent_name.rename("parent_name".into());
        rows.with_column(parent_name)?;
    } else {
        rows.with_column(
            Series::full_null("parent_name".into(), rows.height(), &DataType::String).into(),
        )?;
    }
    let formulas: Vec<String> = product_properties
        .iter()
        .map(|property| normalized_formula(&property.formula_counts))
        .collect();
    let smiles: Vec<String> = product_properties
        .iter()
        .map(|property| property.canonical_smiles.clone())
        .collect();
    let inchis: Vec<Option<String>> = product_properties
        .iter()
        .map(|property| property.inchi.clone())
        .collect();
    let keys: Vec<Option<String>> = product_properties
        .iter()
        .map(|property| property.inchikey.clone())
        .collect();
    let bases: Vec<Option<String>> = keys
        .iter()
        .map(|key| {
            key.as_ref()
                .map(|key| key.split('-').next().unwrap_or(key).to_owned())
        })
        .collect();
    let masses: Vec<Option<f64>> = product_properties
        .iter()
        .map(|property| property.exact_mass)
        .collect();
    let isolated_mz = isolated.clone();
    let precursor_types: Vec<&str> = modes
        .iter()
        .map(|mode| if mode == "P" { "[M+H]+" } else { "[M-H]-" })
        .collect();
    let charges: Vec<i64> = modes
        .iter()
        .map(|mode| if mode == "P" { 1 } else { -1 })
        .collect();
    let cut_provenance = if provenance.is_empty() {
        Series::full_null(
            "cut_provenance".into(),
            0,
            &DataType::List(Box::new(DataType::String)),
        )
    } else {
        let mut values: ListChunked = provenance
            .iter()
            .map(|cuts| Some(Series::new("".into(), cuts.as_slice())))
            .collect();
        values.rename("cut_provenance".into());
        values.into_series()
    };
    for column in [
        Series::new("original_mslevel".into(), levels),
        Series::new("mslevel".into(), vec![2_i64; rows.height()]),
        Series::new("is_recovered_ms2".into(), vec![true; rows.height()]),
        Series::new("ion_mode".into(), modes),
        Series::new("charge".into(), charges),
        Series::new("precursor_type".into(), precursor_types),
        Series::new("precursor_mz".into(), isolated),
        Series::new("isolated_mz".into(), isolated_mz),
        Series::new("loss_formula".into(), losses),
        Series::new("molecular_formula".into(), formulas),
        Series::new("smiles".into(), smiles),
        Series::new("inchi".into(), inchis),
        Series::new("inchikey".into(), keys),
        Series::new("base_inchikey".into(), bases),
        Series::new("exact_mass".into(), masses),
        cut_provenance,
    ] {
        rows.with_column(column.into())?;
    }
    Ok(RecoveryBatch { rows, statuses })
}
