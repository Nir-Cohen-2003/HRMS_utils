use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::LazyLock;

use polars::prelude::*;
use regex::Regex;

use crate::chemistry::{ChemistryOutcome, ChemistryProperties, smiles_to_properties};

fn string_values(frame: &DataFrame, name: &str) -> PolarsResult<Vec<Option<String>>> {
    match frame.column(name) {
        Ok(column) => Ok(column
            .cast(&DataType::String)?
            .str()?
            .iter()
            .map(|value| value.map(str::to_owned))
            .collect()),
        Err(_) => Ok(vec![None; frame.height()]),
    }
}

fn formula_counts(formula: &str) -> Option<[i64; 12]> {
    static TOKENS: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(Na|Cl|Br|H|C|N|O|F|P|S|K|I)([1-9][0-9]*)?").unwrap());
    let elements = [
        "H", "C", "N", "O", "F", "Na", "P", "S", "Cl", "K", "Br", "I",
    ];
    let mut counts = [0_i64; 12];
    let mut end = 0;
    for capture in TOKENS.captures_iter(formula) {
        let whole = capture.get(0)?;
        if whole.start() != end {
            return None;
        }
        let index = elements
            .iter()
            .position(|element| *element == &capture[1])?;
        let count = capture
            .get(2)
            .map_or(Some(1), |value| value.as_str().parse::<i64>().ok())?;
        counts[index] = counts[index].checked_add(count)?;
        if counts[index] > i32::MAX as i64 {
            return None;
        }
        end = whole.end();
    }
    (end == formula.len() && end > 0).then_some(counts)
}

fn valid_path(path: &str, precursor: &str, level: i64, mode: &str, charge: Option<&str>) -> bool {
    let path: String = path
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    let precursor: String = precursor
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    let parts: Vec<&str> = path.split("=>").collect();
    if level < 3 || parts.len() != (level - 1) as usize {
        return false;
    }
    static POSITIVE_FIRST: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\[M\+H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]\+$").unwrap());
    static POSITIVE_LATER: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:\[M\+H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]\+|[0-9]+(?:\.[0-9]+)?)$").unwrap()
    });
    static POSITIVE_TERMINAL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:\[M\+H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]|\[[0-9]+(?:\.[0-9]+)?\])\+$")
            .unwrap()
    });
    static NEGATIVE_FIRST: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\[M-H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]-$").unwrap());
    static NEGATIVE_LATER: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:\[M-H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]-|[0-9]+(?:\.[0-9]+)?)$").unwrap()
    });
    static NEGATIVE_TERMINAL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:\[M-H(?:-[0-9]*[A-Z][A-Za-z0-9]*)*\]|\[[0-9]+(?:\.[0-9]+)?\])-$").unwrap()
    });
    let (first, later, terminal, valid_charges) = if mode == "P" {
        (
            &*POSITIVE_FIRST,
            &*POSITIVE_LATER,
            &*POSITIVE_TERMINAL,
            &["1", "1+", "+1", "+"][..],
        )
    } else if mode == "N" {
        (
            &*NEGATIVE_FIRST,
            &*NEGATIVE_LATER,
            &*NEGATIVE_TERMINAL,
            &["1", "-1", "1-", "-"][..],
        )
    } else {
        return false;
    };
    if charge.is_some_and(|value| !valid_charges.contains(&value.trim()))
        || !first.is_match(parts[0])
        || !parts.iter().all(|part| later.is_match(part))
        || !terminal.is_match(&precursor)
    {
        return false;
    }
    let strip = |value: &str| {
        value
            .trim_start_matches('[')
            .trim_end_matches('+')
            .trim_end_matches('-')
            .trim_end_matches(']')
            .to_owned()
    };
    let left = strip(parts[parts.len() - 1]);
    let right = strip(&precursor);
    if left == right {
        return true;
    }
    match (left.parse::<f64>(), right.parse::<f64>()) {
        (Ok(a), Ok(b)) => {
            let decimals = |value: &str| {
                value
                    .split_once('.')
                    .map_or(0, |(_, fraction)| fraction.len()) as i32
            };
            (a - b).abs() <= 0.5 * (10_f64.powi(-decimals(&left)) + 10_f64.powi(-decimals(&right)))
        }
        _ => false,
    }
}

fn connectivity(key: &str) -> Option<&str> {
    let bytes = key.as_bytes();
    if bytes.len() != 27
        || bytes[14] != b'-'
        || bytes[25] != b'-'
        || bytes
            .iter()
            .enumerate()
            .any(|(index, byte)| index != 14 && index != 25 && !byte.is_ascii_uppercase())
    {
        return None;
    }
    Some(&key[..14])
}

/// Preserve source rows and parent evidence while normalizing recovery inputs.
pub(super) fn prepare_input(input: &DataFrame, structures: &[PathBuf]) -> PolarsResult<DataFrame> {
    let mut frame = input.clone();
    let height = frame.height();
    let prepared_input =
        frame.column("explained_intensity").is_ok() && frame.column("base_inchikey").is_ok();
    let original_smiles = string_values(&frame, "raw_smiles")?;
    let prepared_keys = string_values(&frame, "inchikey")?;
    let original_parent_keys = string_values(&frame, "msn_parent_inchikey")?;
    let raw_smiles = original_smiles
        .iter()
        .cloned()
        .zip(string_values(&frame, "smiles")?)
        .map(|(raw, current)| raw.or(current))
        .collect::<Vec<_>>();
    let raw_precursor = string_values(&frame, "raw_precursor_type")?
        .into_iter()
        .zip(string_values(&frame, "precursor_type")?)
        .map(|(raw, current)| raw.or(current))
        .collect::<Vec<_>>();
    let parent_keys = string_values(&frame, "parent_inchikey")?
        .into_iter()
        .zip(string_values(&frame, "msn_parent_inchikey")?)
        .zip(string_values(&frame, "inchikey")?)
        .map(|((existing, msn), key)| existing.or(msn).or(key))
        .collect::<Vec<_>>();
    let raw_charges = string_values(&frame, "raw_charge")?
        .into_iter()
        .zip(string_values(&frame, "msn_raw_charge")?)
        .zip(string_values(&frame, "charge")?)
        .map(|((raw, msn), charge)| raw.or(msn).or(charge))
        .collect::<Vec<_>>();
    let files = string_values(&frame, "source_file")?
        .into_iter()
        .zip(string_values(&frame, "input_file")?)
        .map(|(source, input)| source.or(input))
        .collect::<Vec<_>>();
    let pathways = string_values(&frame, "msn_pathway")?;
    let modes = string_values(&frame, "ion_mode")?
        .into_iter()
        .map(
            |mode| match mode.as_deref().map(str::to_ascii_uppercase).as_deref() {
                Some("P" | "POSITIVE") => Some("P"),
                Some("N" | "NEGATIVE") => Some("N"),
                _ => None,
            },
        )
        .collect::<Vec<_>>();
    let levels_column = frame.column("mslevel")?.cast(&DataType::Int64)?;
    let levels = levels_column.i64()?.iter().collect::<Vec<_>>();
    let charges = raw_charges
        .iter()
        .zip(&modes)
        .map(|(raw, mode)| match raw.as_deref().map(str::trim) {
            Some("1+" | "+1" | "+") => Some(1_i64),
            Some("1-" | "-1" | "-") => Some(-1),
            Some("1") if *mode == Some("N") => Some(-1),
            Some(value) => value.parse().ok(),
            None => None,
        })
        .collect::<Vec<_>>();
    let precursors = (0..height)
        .map(|index| {
            let raw = raw_precursor[index].as_deref()?;
            if levels[index] == Some(2) {
                return Some(raw.to_owned());
            }
            if let (Some(path), Some(mode), Some(level)) =
                (pathways[index].as_deref(), modes[index], levels[index])
            {
                if valid_path(path, raw, level, mode, raw_charges[index].as_deref()) {
                    return Some(if mode == "P" { "[M+H]+" } else { "[M-H]-" }.to_owned());
                }
            }
            if pathways[index].is_none()
                && files[index]
                    .as_deref()
                    .is_some_and(|file| file.to_ascii_lowercase().ends_with(".mgf"))
            {
                return Some(raw.to_owned());
            }
            None
        })
        .collect::<Vec<_>>();
    let unique_keys: BTreeSet<String> = parent_keys.iter().flatten().cloned().collect();
    let key_frame = DataFrame::new(
        unique_keys.len(),
        vec![
            Series::new(
                "parent_inchikey".into(),
                unique_keys.into_iter().collect::<Vec<_>>(),
            )
            .into(),
        ],
    )?;
    let mut candidates: HashMap<String, BTreeSet<String>> = HashMap::new();
    for path in structures {
        let mut scan =
            LazyFrame::scan_parquet(PlRefPath::try_from_path(path)?, ScanArgsParquet::default())?;
        let schema = scan.collect_schema()?;
        let key = ["InChIKey", "inchikey"]
            .into_iter()
            .find(|name| schema.contains(name))
            .ok_or_else(
                || polars_err!(ComputeError: "{}: expected InChIKey column", path.display()),
            )?;
        let smiles = ["SMILES", "smiles", "CanonicalSMILES"]
            .into_iter()
            .find(|name| schema.contains(name))
            .ok_or_else(
                || polars_err!(ComputeError: "{}: expected SMILES column", path.display()),
            )?;
        let matches = scan
            .select([
                col(key).cast(DataType::String).alias("parent_inchikey"),
                col(smiles).cast(DataType::String).alias("candidate_smiles"),
            ])
            .join(
                key_frame.clone().lazy(),
                [col("parent_inchikey")],
                [col("parent_inchikey")],
                JoinArgs::new(JoinType::Semi),
            )?
            .collect()?;
        let keys = matches.column("parent_inchikey")?.str()?;
        let values = matches.column("candidate_smiles")?.str()?;
        for (key, value) in keys.iter().zip(values.iter()) {
            if let (Some(key), Some(value)) = (key, value) {
                candidates
                    .entry(key.to_owned())
                    .or_default()
                    .insert(value.to_owned());
            }
        }
    }
    let unique_smiles: BTreeSet<String> = raw_smiles
        .iter()
        .flatten()
        .cloned()
        .chain(
            candidates
                .values()
                .flat_map(|values| values.iter().cloned()),
        )
        .collect();
    let inputs = unique_smiles.into_iter().map(Some).collect::<Vec<_>>();
    let properties: HashMap<String, ChemistryProperties> = inputs
        .iter()
        .zip(smiles_to_properties(&inputs))
        .filter_map(|(input, result)| match result {
            ChemistryOutcome::Success(value) => Some((input.clone().unwrap(), value)),
            _ => None,
        })
        .collect();
    let formulas = string_values(&frame, "molecular_formula")?;
    let mut resolved = Vec::with_capacity(height);
    let mut statuses = Vec::with_capacity(height);
    let mut key_conflicts = Vec::with_capacity(height);
    let mut formula_conflicts = Vec::with_capacity(height);
    let mut structure_conflicts = Vec::with_capacity(height);
    for index in 0..height {
        let inline = raw_smiles[index]
            .as_ref()
            .and_then(|value| properties.get(value));
        let key = parent_keys[index].as_deref();
        let matched = key.and_then(|value| candidates.get(value));
        let external: BTreeSet<String> = matched
            .into_iter()
            .flatten()
            .filter_map(|candidate| properties.get(candidate))
            .filter(|value| value.inchikey.as_deref() == key)
            .map(|value| value.canonical_smiles.clone())
            .collect();
        let external_one = (external.len() == 1).then(|| external.iter().next().unwrap().clone());
        // A prepared SMILES can have had stereochemistry removed. It is only
        // evidence for its own prepared key, not for the original full key.
        let prepared_without_raw = prepared_input && original_smiles[index].is_none();
        let prepared_inline_verified = prepared_without_raw
            && inline
                .and_then(|value| value.inchikey.as_deref())
                .zip(prepared_keys[index].as_deref())
                .zip(original_parent_keys[index].as_deref())
                .is_some_and(|((computed, prepared), original)| {
                    computed == prepared
                        && key == Some(original)
                        && connectivity(prepared)
                            .zip(connectivity(original))
                            .is_some_and(|(left, right)| left == right)
                });
        let use_external = prepared_without_raw && external_one.is_some();
        let key_conflict = !use_external
            && !prepared_inline_verified
            && inline
                .and_then(|value| value.inchikey.as_deref())
                .zip(key)
                .is_some_and(|(inline_key, expected)| inline_key != expected);
        let formula_conflict = (!use_external)
            && inline
                .zip(formulas[index].as_deref())
                .is_some_and(|(value, formula)| {
                    formula_counts(formula).is_some_and(|counts| counts != value.formula_counts)
                });
        let structure_conflict = external.len() > 1
            || (!use_external
                && inline
                    .zip(external_one.as_ref())
                    .is_some_and(|(value, external)| value.canonical_smiles != *external));
        let verified = inline.filter(|value| {
            !use_external
                && (prepared_inline_verified || key.is_none() || value.inchikey.as_deref() == key)
        });
        let status = if verified.is_some() {
            "inline"
        } else if external_one.is_some() {
            "exact"
        } else if key_conflict {
            "inline_key_mismatch"
        } else if raw_smiles[index].is_some() && inline.is_none() {
            "invalid_inline"
        } else if matched.is_none() {
            "missing"
        } else if external.is_empty() {
            "invalid_or_key_mismatch"
        } else {
            "ambiguous"
        };
        resolved.push(
            verified
                .map(|value| value.canonical_smiles.clone())
                .or(external_one),
        );
        statuses.push(status);
        key_conflicts.push(key_conflict);
        formula_conflicts.push(formula_conflict);
        structure_conflicts.push(structure_conflict);
    }
    let preserved_raw_smiles = raw_smiles
        .into_iter()
        .zip(original_smiles)
        .map(
            |(raw, original)| {
                if prepared_input { original } else { raw }
            },
        )
        .collect::<Vec<_>>();
    frame.with_column(Series::new("raw_smiles".into(), preserved_raw_smiles).into())?;
    frame.with_column(Series::new("raw_precursor_type".into(), raw_precursor).into())?;
    frame.with_column(Series::new("raw_charge".into(), raw_charges).into())?;
    frame.with_column(Series::new("parent_inchikey".into(), parent_keys).into())?;
    frame.with_column(Series::new("parent_smiles".into(), resolved).into())?;
    frame.with_column(Series::new("parent_resolution".into(), statuses).into())?;
    frame.with_column(Series::new("inline_key_conflict".into(), key_conflicts).into())?;
    frame.with_column(Series::new("inline_formula_conflict".into(), formula_conflicts).into())?;
    frame.with_column(
        Series::new("external_structure_conflict".into(), structure_conflicts).into(),
    )?;
    frame.with_column(Series::new("input_file".into(), files).into())?;
    frame.with_column(Series::new("mslevel".into(), levels).into())?;
    frame.with_column(Series::new("ion_mode".into(), modes).into())?;
    frame.with_column(Series::new("charge".into(), charges).into())?;
    frame.with_column(Series::new("precursor_type".into(), precursors).into())?;
    let path_type = DataType::List(Box::new(DataType::Float64));
    if frame.column("msn_precursor_mzs").is_err() {
        frame.with_column(
            Series::full_null("msn_precursor_mzs".into(), height, &path_type).into(),
        )?;
    }
    if frame.column("precursor_mz").is_err() {
        frame.with_column(
            Series::full_null("precursor_mz".into(), height, &DataType::Float64).into(),
        )?;
    }
    if frame.column("msn_collision_energies").is_err() {
        frame.with_column(
            Series::full_null(
                "msn_collision_energies".into(),
                height,
                &DataType::List(Box::new(path_type.clone())),
            )
            .into(),
        )?;
    }
    if frame.column("collision_energy_raw").is_err() {
        frame.with_column(
            Series::full_null("collision_energy_raw".into(), height, &DataType::String).into(),
        )?;
    }
    frame
        .lazy()
        .with_columns([
            when(col("mslevel").eq(lit(2_i64)))
                .then(coalesce(&[
                    col("msn_precursor_mzs").cast(path_type.clone()),
                    concat_list([col("precursor_mz").cast(DataType::Float64)])?,
                ]))
                .otherwise(col("msn_precursor_mzs").cast(path_type.clone()))
                .alias("msn_precursor_mzs"),
            coalesce(&[
                col("msn_collision_energies")
                    .list()
                    .eval(element().list().last())
                    .list()
                    .eval(element().unique().sort(Default::default())),
                concat_list([col("collision_energy_raw")
                    .cast(DataType::String)
                    .str()
                    .extract(lit(r"(?i)NCE\s*=\s*([0-9.]+)\s*%"), 1)
                    .cast(DataType::Float64)])?,
            ])
            .alias("final_energies"),
        ])
        .collect()
}
