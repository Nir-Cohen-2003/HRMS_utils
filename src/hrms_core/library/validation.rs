use std::collections::HashMap;
use std::sync::LazyLock;

use polars::prelude::*;
use regex::Regex;

use crate::spectral_similarity::algorithms::general_cosine_similarity;
use crate::spectral_similarity::common::{Peak, Spectrum};

pub(super) const MATCH_THRESHOLD: f64 = 0.8;
pub(super) const MAX_NCE_DIFFERENCE: f64 = 5.0;
pub(super) const MIN_REFERENCE_EXPLAINED: f64 = 0.8;

pub(crate) fn text(frame: &DataFrame, name: &str, row: usize) -> Option<String> {
    match frame.column(name).ok()?.get(row).ok()? {
        AnyValue::String(value) => Some(value.to_owned()),
        AnyValue::StringOwned(value) => Some(value.to_string()),
        AnyValue::Null => None,
        value => Some(value.to_string()),
    }
}
pub(crate) fn number(frame: &DataFrame, name: &str, row: usize) -> Option<f64> {
    let value = match frame.column(name).ok()?.get(row).ok()? {
        AnyValue::Float64(value) => value,
        AnyValue::Float32(value) => value as f64,
        AnyValue::Int8(value) => value as f64,
        AnyValue::Int16(value) => value as f64,
        AnyValue::Int32(value) => value as f64,
        AnyValue::Int64(value) => value as f64,
        AnyValue::UInt8(value) => value as f64,
        AnyValue::UInt16(value) => value as f64,
        AnyValue::UInt32(value) => value as f64,
        AnyValue::UInt64(value) => value as f64,
        _ => return None,
    };
    value.is_finite().then_some(value)
}
pub(crate) fn boolean(frame: &DataFrame, name: &str, row: usize) -> Option<bool> {
    frame.column(name).ok()?.bool().ok()?.get(row)
}
pub(crate) fn values(frame: &DataFrame, name: &str, row: usize) -> Option<Vec<f64>> {
    let series = frame.column(name).ok()?.list().ok()?.get_as_series(row)?;
    let cast = series.cast(&DataType::Float64).ok()?;
    cast.f64().ok()?.iter().collect()
}
pub(crate) fn polarity(frame: &DataFrame, row: usize) -> Option<String> {
    match text(frame, "ion_mode", row)?.trim().to_uppercase().as_str() {
        "P" | "POSITIVE" => Some("P".into()),
        "N" | "NEGATIVE" => Some("N".into()),
        _ => None,
    }
}
pub(crate) fn peaks(frame: &DataFrame, row: usize) -> Option<Spectrum> {
    let masses = values(frame, "raw_spectrum_mz", row)?;
    let intensities = values(frame, "raw_spectrum_intensity", row)?;
    let precursor = number(frame, "precursor_mz", row)?;
    if precursor <= 0.0
        || masses.is_empty()
        || masses.len() != intensities.len()
        || masses
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        || intensities
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        || intensities.iter().sum::<f64>() <= 0.0
    {
        return None;
    }
    let mut peaks: Vec<Peak> = masses
        .into_iter()
        .zip(intensities)
        .filter(|(mass, intensity)| *mass < precursor - 1.0 && *intensity > 0.0)
        .map(|(mz, intensity)| Peak {
            mz,
            intensity,
            weight: mz,
        })
        .collect();
    peaks.sort_by(|left, right| left.mz.total_cmp(&right.mz));
    if peaks.is_empty() {
        None
    } else {
        Some(Spectrum::new(peaks))
    }
}
fn source_is_msnlib(source: &str) -> bool {
    let lower = source.to_lowercase();
    [
        "_pos_msn.mgf",
        "_neg_msn.mgf",
        "_pos_ms2.mgf",
        "_neg_ms2.mgf",
    ]
    .iter()
    .any(|suffix| lower.ends_with(suffix))
}
fn eligible(frame: &DataFrame, row: usize, mode: &str) -> bool {
    let Some(source) = text(frame, "source_file", row) else {
        return false;
    };
    let basename = source
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .trim()
        .to_lowercase();
    let spectrum_type = text(frame, "spectype", row)
        .unwrap_or_default()
        .trim()
        .to_uppercase();
    let genuine = [
        "SINGLE_SCAN",
        "SINGLE_BEST_SCAN",
        "SAME_ENERGY",
        "ALL_ENERGIES",
    ]
    .contains(&spectrum_type.as_str());
    if basename.is_empty()
        || basename.contains("pseudo")
        || spectrum_type.contains("PSEUDO")
        || spectrum_type.contains("UNKNOWN_MSN_EXPORT")
        || (source_is_msnlib(&basename) && !genuine)
        || number(frame, "mslevel", row) != Some(2.0)
        || (frame.column("is_recovered_ms2").is_ok()
            && boolean(frame, "is_recovered_ms2", row) != Some(false))
        || number(frame, "original_mslevel", row).is_some()
    {
        return false;
    }
    if frame.column("explained_intensity").is_ok()
        && number(frame, "explained_intensity", row).unwrap_or(-1.0) < MIN_REFERENCE_EXPLAINED
    {
        return false;
    }
    let expected = if mode == "P" { "[M+H]+" } else { "[M-H]-" };
    if text(frame, "precursor_type", row).as_deref() != Some(expected) {
        return false;
    }
    let charge = text(frame, "charge", row).unwrap_or_default();
    let charge = charge.trim();
    if !charge.is_empty()
        && charge != "1"
        && !(mode == "P" && ["1+", "+1"].contains(&charge))
        && !(mode == "N" && ["1-", "-1"].contains(&charge))
    {
        return false;
    }
    peaks(frame, row).is_some()
}
fn explicit_nce(raw: &str) -> Option<f64> {
    static EXPRESSION: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)^\s*NCE\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)\s*%?\s*(?:[0-9]+(?:\.[0-9]+)?\s*EV)?\s*$",
        )
        .unwrap()
    });
    EXPRESSION
        .captures(raw)?
        .get(1)?
        .as_str()
        .parse::<f64>()
        .ok()
        .filter(|value| *value > 0.0)
}
fn last_string(frame: &DataFrame, name: &str, row: usize) -> Option<String> {
    let series = frame.column(name).ok()?.list().ok()?.get_as_series(row)?;
    let strings = series.str().ok()?;
    strings
        .get(strings.len().checked_sub(1)?)
        .map(str::to_owned)
}
fn method(frame: &DataFrame, row: usize, query: bool) -> Option<&'static str> {
    let instrument = text(frame, "instrument_type", row)
        .unwrap_or_default()
        .to_uppercase();
    let fragmentation = text(frame, "fragmentation_method", row)
        .unwrap_or_default()
        .trim()
        .to_uppercase();
    let last_fragmentation = last_string(frame, "msn_fragmentation_methods", row)
        .unwrap_or_default()
        .to_uppercase();
    if (query && (instrument.contains("IT-FT") || instrument.contains("ION TRAP")))
        || (!query
            && (["IT-FT", "ION TRAP"].contains(&fragmentation.as_str())
                || (fragmentation.is_empty()
                    && (instrument.contains("IT-FT") || instrument.contains("ION TRAP")))))
    {
        return Some("IT-FT");
    }
    if (query
        && (instrument.contains("HCD")
            || (instrument.contains("ORBITRAP")
                && (fragmentation == "HCD"
                    || (number(frame, "original_mslevel", row).unwrap_or(2.0) >= 3.0
                        && last_fragmentation == "HCD")))))
        || (!query
            && boolean(frame, "is_orbitrap", row).unwrap_or(false)
            && (fragmentation == "HCD" || (fragmentation.is_empty() && instrument == "HCD")))
    {
        return Some("HCD");
    }
    None
}
fn energy(frame: &DataFrame, row: usize, query: bool) -> Option<f64> {
    if query && number(frame, "original_mslevel", row).unwrap_or(2.0) >= 3.0 {
        let instrument = text(frame, "instrument_type", row)?.to_uppercase();
        let final_energies = values(frame, "final_energies", row)?;
        let precursor_masses = values(frame, "msn_precursor_mzs", row)?;
        let methods = frame
            .column("msn_fragmentation_methods")
            .ok()?
            .list()
            .ok()?
            .get_as_series(row)?;
        let paths = frame
            .column("msn_collision_energies")
            .ok()?
            .list()
            .ok()?
            .get_as_series(row)?;
        let nested = paths.list().ok()?;
        if !instrument.contains("ORBITRAP")
            || last_string(frame, "msn_fragmentation_methods", row)?.to_uppercase() != "HCD"
            || final_energies.len() != 1
            || !final_energies[0].is_finite()
            || final_energies[0] <= 0.0
            || precursor_masses.is_empty()
            || methods.len() != precursor_masses.len()
            || nested.is_empty()
        {
            return None;
        }
        for index in 0..nested.len() {
            let path = nested.get_as_series(index)?;
            if path.len() != precursor_masses.len() || path.null_count() > 0 {
                return None;
            }
        }
        return Some(final_energies[0]);
    }
    if boolean(frame, "multiple_collision_energies", row).unwrap_or(false)
        || values(frame, "collision_energy_list", row).is_some_and(|values| values.len() > 1)
    {
        return None;
    }
    let raw = text(frame, "collision_energy_raw", row).unwrap_or_default();
    if let Some(value) = explicit_nce(&raw) {
        return Some(value);
    }
    if raw.to_uppercase().contains("NCE") {
        return None;
    }
    let source = text(frame, if query { "input_file" } else { "source_file" }, row)
        .or_else(|| text(frame, "source_file", row))
        .unwrap_or_default();
    let kind = text(frame, "spectype", row)
        .unwrap_or_default()
        .to_uppercase();
    let orbitrap = if query {
        text(frame, "instrument_type", row)
            .unwrap_or_default()
            .to_uppercase()
            .contains("ORBITRAP")
    } else {
        boolean(frame, "is_orbitrap", row).unwrap_or(false)
    };
    if source_is_msnlib(&source)
        && orbitrap
        && ["SINGLE_SCAN", "SINGLE_BEST_SCAN", "SAME_ENERGY"].contains(&kind.as_str())
    {
        if let Ok(value) = raw.trim().trim_matches(['[', ']']).trim().parse::<f64>() {
            if value.is_finite() && value > 0.0 {
                return Some(value);
            }
        }
    }
    if query {
        return None;
    }
    let nce = number(frame, "collision_energy_NCE", row)?;
    let ev = number(frame, "collision_energy_ev", row)?;
    let mz = number(frame, "precursor_mz", row)?;
    if nce > 0.0
        && ev > 0.0
        && mz > 0.0
        && (nce - (ev * 500.0 / mz).abs()).abs() > 1e-8 * nce.max(1.0)
    {
        Some(nce)
    } else {
        None
    }
}

pub fn check_reference(frame: &mut LazyFrame) -> PolarsResult<()> {
    let schema = frame.collect_schema()?;
    let required = [
        "base_inchikey",
        "ion_mode",
        "mslevel",
        "source_file",
        "precursor_type",
        "precursor_mz",
        "raw_spectrum_mz",
        "raw_spectrum_intensity",
    ];
    for name in required {
        if !schema.contains(name) {
            return Err(PolarsError::SchemaMismatch(
                format!("Reference spectrum schema is missing required column '{name}'").into(),
            ));
        }
    }
    for name in ["base_inchikey", "ion_mode", "source_file", "precursor_type"] {
        if schema.get(name) != Some(&DataType::String) {
            return Err(PolarsError::SchemaMismatch(
                format!("Reference column '{name}' must have String dtype").into(),
            ));
        }
    }
    for name in ["mslevel", "precursor_mz"] {
        if !schema.get(name).is_some_and(DataType::is_numeric) {
            return Err(PolarsError::SchemaMismatch(
                format!("Reference column '{name}' must have a numeric dtype").into(),
            ));
        }
    }
    for name in ["raw_spectrum_mz", "raw_spectrum_intensity"] {
        if !matches!(schema.get(name), Some(DataType::List(inner)) if inner.is_numeric()) {
            return Err(PolarsError::SchemaMismatch(
                format!("Reference column '{name}' must be a list of numbers").into(),
            ));
        }
    }
    for name in [
        "is_recovered_ms2",
        "is_orbitrap",
        "multiple_collision_energies",
    ] {
        if schema
            .get(name)
            .is_some_and(|dtype| !matches!(dtype, DataType::Boolean | DataType::Null))
        {
            return Err(PolarsError::SchemaMismatch(
                format!("Reference column '{name}' must have Boolean dtype").into(),
            ));
        }
    }
    for name in [
        "original_mslevel",
        "explained_intensity",
        "collision_energy_NCE",
        "collision_energy_ev",
    ] {
        if schema
            .get(name)
            .is_some_and(|dtype| *dtype != DataType::Null && !dtype.is_numeric())
        {
            return Err(PolarsError::SchemaMismatch(
                format!("Reference column '{name}' must have a numeric dtype").into(),
            ));
        }
    }
    for name in [
        "instrument_type",
        "collision_energy_raw",
        "fragmentation_method",
        "spectype",
    ] {
        if schema
            .get(name)
            .is_some_and(|dtype| !matches!(dtype, DataType::String | DataType::Null))
        {
            return Err(PolarsError::SchemaMismatch(
                format!("Reference column '{name}' must have String dtype").into(),
            ));
        }
    }
    if schema
        .get("collision_energy_list")
        .is_some_and(|dtype| !matches!(dtype, DataType::Null | DataType::List(_)))
    {
        return Err(PolarsError::SchemaMismatch(
            "Reference column 'collision_energy_list' must be a list".into(),
        ));
    }
    Ok(())
}

pub fn validate_batch(
    mut rows: DataFrame,
    reference: Option<&LazyFrame>,
    tolerance_ppm: f64,
) -> PolarsResult<DataFrame> {
    let mut groups: HashMap<
        (String, String),
        Vec<(usize, Spectrum, Option<&'static str>, Option<f64>)>,
    > = HashMap::new();
    let mut collected = None;
    if let Some(reference) = reference {
        let keys = rows
            .clone()
            .lazy()
            .select([col("base_inchikey")])
            .filter(col("base_inchikey").is_not_null())
            .unique(None, UniqueKeepStrategy::Any);
        let mut scan = reference.clone();
        check_reference(&mut scan)?;
        let schema = scan.collect_schema()?;
        let columns = [
            "_validation_reference_id",
            "base_inchikey",
            "ion_mode",
            "mslevel",
            "source_file",
            "source_row_id",
            "precursor_type",
            "charge",
            "precursor_mz",
            "raw_spectrum_mz",
            "raw_spectrum_intensity",
            "instrument_type",
            "is_orbitrap",
            "collision_energy_NCE",
            "collision_energy_ev",
            "collision_energy_list",
            "multiple_collision_energies",
            "collision_energy_raw",
            "fragmentation_method",
            "spectype",
            "is_recovered_ms2",
            "original_mslevel",
            "explained_intensity",
        ];
        let selected: Vec<Expr> = columns
            .iter()
            .filter(|name| schema.contains(**name))
            .map(|name| col(*name))
            .collect();
        let frame = scan
            .select(selected)
            .join(
                keys,
                [col("base_inchikey")],
                [col("base_inchikey")],
                JoinArgs::new(JoinType::Semi),
            )?
            .collect()?;
        for row in 0..frame.height() {
            if let (Some(key), Some(mode)) =
                (text(&frame, "base_inchikey", row), polarity(&frame, row))
            {
                if eligible(&frame, row, &mode) {
                    groups.entry((key, mode)).or_default().push((
                        row,
                        peaks(&frame, row).unwrap(),
                        method(&frame, row, false),
                        energy(&frame, row, false),
                    ));
                }
            }
        }
        collected = Some(frame);
    }
    let (
        mut statuses,
        mut mismatch,
        mut counts,
        mut scored,
        mut comparable,
        mut best,
        mut best_reference,
        mut best_comparable,
        mut best_comparable_reference,
        mut best_reference_source,
        mut best_reference_source_row_id,
    ) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    for row in 0..rows.height() {
        let key = text(&rows, "base_inchikey", row).filter(|value| !value.is_empty());
        let mode = polarity(&rows, row);
        let references = key
            .as_ref()
            .zip(mode.as_ref())
            .and_then(|(key, mode)| groups.get(&(key.clone(), mode.clone())));
        let mut maximum: Option<f64> = None;
        let mut maximum_id: Option<u64> = None;
        let mut maximum_comparable: Option<f64> = None;
        let mut maximum_comparable_id: Option<u64> = None;
        let mut maximum_source: Option<String> = None;
        let mut maximum_source_row_id: Option<String> = None;
        let mut score_count = 0u64;
        let mut comparable_count = 0u64;
        if let (Some(query), Some(references), Some(frame), Some(precursor)) = (
            peaks(&rows, row),
            references,
            collected.as_ref(),
            number(&rows, "precursor_mz", row),
        ) {
            let query_method = method(&rows, row, true);
            let query_energy = energy(&rows, row, true);
            for (index, spectrum, reference_method, reference_energy) in references {
                let score = general_cosine_similarity(
                    &query,
                    spectrum,
                    precursor,
                    number(frame, "precursor_mz", *index).unwrap(),
                    tolerance_ppm,
                    0.5,
                    0.0,
                    true,
                    Some(0.001),
                    true,
                );
                if !score.is_finite() {
                    continue;
                }
                score_count += 1;
                if maximum.is_none_or(|value| score > value) {
                    maximum = Some(score);
                    maximum_id =
                        number(frame, "_validation_reference_id", *index).map(|value| value as u64);
                    maximum_source = text(frame, "source_file", *index);
                    maximum_source_row_id = text(frame, "source_row_id", *index);
                }
                let is_comparable = query_method
                    .zip(*reference_method)
                    .is_some_and(|(left, right)| left == right)
                    && query_energy
                        .zip(*reference_energy)
                        .is_some_and(|(left, right)| (left - right).abs() <= MAX_NCE_DIFFERENCE);
                if is_comparable {
                    comparable_count += 1;
                    if maximum_comparable.is_none_or(|value| score > value) {
                        maximum_comparable = Some(score);
                        maximum_comparable_id = number(frame, "_validation_reference_id", *index)
                            .map(|value| value as u64);
                    }
                }
            }
        }
        let count = references.map_or(0, |items| items.len() as u64);
        let status = if reference.is_none() {
            "comparison_off"
        } else if key.is_none() {
            "identity_unavailable"
        } else if count == 0 {
            "no_reference"
        } else if maximum.is_some_and(|value| value >= MATCH_THRESHOLD) {
            "good_match"
        } else if score_count == 0 {
            "unscorable"
        } else if comparable_count == 0 {
            "no_comparable_energy"
        } else {
            "comparable_poor_match"
        };
        statuses.push(status);
        mismatch.push(status == "comparable_poor_match");
        counts.push(count);
        scored.push(score_count);
        comparable.push(comparable_count);
        best.push(maximum);
        best_reference.push(maximum_id);
        best_reference_source.push(maximum_source);
        best_reference_source_row_id.push(maximum_source_row_id);
        best_comparable.push(maximum_comparable);
        best_comparable_reference.push(maximum_comparable_id);
    }
    rows.with_column(Series::new("comparison_status".into(), statuses).into())?;
    rows.with_column(Series::new("candidate_mismatch".into(), mismatch.clone()).into())?;
    rows.with_column(Series::new("spectrum_mismatch".into(), mismatch).into())?;
    rows.with_column(Series::new("reference_count".into(), counts).into())?;
    rows.with_column(Series::new("scored_count".into(), scored).into())?;
    rows.with_column(Series::new("comparable_count".into(), comparable).into())?;
    rows.with_column(Series::new("best_score".into(), best).into())?;
    rows.with_column(Series::new("best_reference_id".into(), best_reference).into())?;
    rows.with_column(Series::new("best_reference_source".into(), best_reference_source).into())?;
    rows.with_column(
        Series::new(
            "best_reference_source_row_id".into(),
            best_reference_source_row_id,
        )
        .into(),
    )?;
    rows.with_column(Series::new("best_comparable_score".into(), best_comparable).into())?;
    rows.with_column(
        Series::new(
            "best_comparable_reference_id".into(),
            best_comparable_reference,
        )
        .into(),
    )?;
    Ok(rows)
}
