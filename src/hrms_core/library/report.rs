use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::path::Path;

use polars::prelude::*;
use serde_json::{Value, json};

use super::validation::{
    MATCH_THRESHOLD, MAX_NCE_DIFFERENCE, MIN_REFERENCE_EXPLAINED, boolean, number, peaks, polarity,
    text,
};
use super::workflow::PreparationOptions;

#[derive(Default)]
struct Evidence {
    connectivity: Option<String>,
    good: bool,
    poor: bool,
    has_reference: bool,
    comparison_off: bool,
    unscorable: bool,
    no_comparable_energy: bool,
    best_score: Option<f64>,
    best_comparable: Option<f64>,
}
impl Evidence {
    fn observe(&mut self, frame: &DataFrame, row: usize) {
        self.connectivity = self
            .connectivity
            .take()
            .or_else(|| text(frame, "base_inchikey", row).filter(|value| !value.is_empty()));
        self.good |= number(frame, "best_score", row).is_some_and(|value| value >= MATCH_THRESHOLD);
        self.poor |= boolean(frame, "candidate_mismatch", row).unwrap_or(false);
        self.comparison_off |=
            text(frame, "comparison_status", row).as_deref() == Some("comparison_off");
        self.unscorable |= text(frame, "comparison_status", row).as_deref() == Some("unscorable");
        self.no_comparable_energy |=
            text(frame, "comparison_status", row).as_deref() == Some("no_comparable_energy");
        self.has_reference |= number(frame, "reference_count", row).unwrap_or(0.0) > 0.0;
        self.best_score = maximum(self.best_score, number(frame, "best_score", row));
        self.best_comparable = maximum(
            self.best_comparable,
            number(frame, "best_comparable_score", row),
        );
    }
}
fn maximum(left: Option<f64>, right: Option<f64>) -> Option<f64> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.max(right)),
        (Some(value), None) | (None, Some(value)) => Some(value),
        _ => None,
    }
}
fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    Some(if values.len() % 2 == 0 {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    })
}
fn fingerprint(frame: &DataFrame, row: usize) -> u64 {
    let identity = text(frame, "base_inchikey", row)
        .filter(|value| !value.is_empty())
        .or_else(|| text(frame, "smiles", row))
        .unwrap_or_default();
    let mode = polarity(frame, row).unwrap_or_default();
    let mut hash = DefaultHasher::new();
    identity.hash(&mut hash);
    mode.hash(&mut hash);
    if let Some(spectrum) = peaks(frame, row) {
        let max = spectrum
            .peaks
            .iter()
            .map(|peak| peak.intensity)
            .fold(0.0_f64, f64::max);
        for peak in spectrum.peaks {
            ((peak.mz * 1_000_000.0).round() as i64).hash(&mut hash);
            (((peak.intensity / max) * 10_000_000.0).round() as i64).hash(&mut hash);
        }
    } else {
        // Invalid peak lists must never collapse unrelated acquisitions.
        text(frame, "source_file", row)
            .unwrap_or_default()
            .hash(&mut hash);
        text(frame, "source_row_id", row)
            .unwrap_or_else(|| row.to_string())
            .hash(&mut hash);
    }
    hash.finish()
}
fn summarize(group: &HashMap<u64, Evidence>) -> Value {
    let mut connectivities = BTreeSet::new();
    let (
        mut good,
        mut poor,
        mut mixed,
        mut inconclusive,
        mut missing,
        mut unkeyed,
        mut comparable,
        mut agreement,
        mut disabled,
    ) = (
        0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize,
    );
    let mut structures: HashMap<&str, Evidence> = HashMap::new();
    let mut scores = Vec::new();
    let mut comparable_scores = Vec::new();
    let mut unscorable = 0usize;
    let mut no_comparable_energy = 0usize;
    for evidence in group.values() {
        if let Some(key) = &evidence.connectivity {
            connectivities.insert(key);
            let structure = structures.entry(key.as_str()).or_default();
            structure.good |= evidence.good;
            structure.poor |= evidence.poor;
            structure.has_reference |= evidence.has_reference;
            structure.comparison_off |= evidence.comparison_off;
        } else {
            unkeyed += 1;
        }
        if evidence.good {
            good += 1;
            if evidence.poor {
                mixed += 1;
            }
        } else if evidence.poor {
            poor += 1;
        } else if evidence.has_reference {
            inconclusive += 1;
        } else if evidence.comparison_off {
            disabled += 1;
        } else if evidence.connectivity.is_some() {
            missing += 1;
        }
        if !evidence.good && !evidence.poor && evidence.unscorable {
            unscorable += 1;
        }
        if !evidence.good && !evidence.poor && evidence.no_comparable_energy {
            no_comparable_energy += 1;
        }
        if let Some(value) = evidence.best_score {
            scores.push(value);
        }
        if let Some(value) = evidence.best_comparable {
            comparable += 1;
            if value >= MATCH_THRESHOLD {
                agreement += 1;
            }
            comparable_scores.push(value);
        }
    }
    let mut structure_good = 0;
    let mut structure_poor = 0;
    let mut structure_mixed = 0;
    let mut structure_inconclusive = 0;
    let mut structure_missing = 0;
    let mut structure_disabled = 0;
    for evidence in structures.values() {
        if evidence.good {
            structure_good += 1;
            if evidence.poor {
                structure_mixed += 1;
            }
        } else if evidence.poor {
            structure_poor += 1;
        } else if evidence.has_reference {
            structure_inconclusive += 1;
        } else if evidence.comparison_off {
            structure_disabled += 1;
        } else {
            structure_missing += 1;
        }
    }
    json!({
        "connectivity_evidence": {
            "good": structure_good,
            "poor_only": structure_poor,
            "mixed_evidence": structure_mixed,
            "inconclusive": structure_inconclusive,
            "missing_reference": structure_missing,
            "comparison_off": structure_disabled,
        },
        "comparison_off": disabled,
        "unscorable": unscorable,
        "no_comparable_energy": no_comparable_energy,
        "spectra": group.len(),
        "distinct_connectivities": connectivities.len(),
        "unkeyed": unkeyed,
        "good": good,
        "poor_only": poor,
        "mixed_evidence": mixed,
        "inconclusive": inconclusive,
        "missing_reference": missing,
        "comparable_agreement": {
            "numerator": agreement,
            "denominator": comparable,
            "percent": if comparable == 0 {
                None
            } else {
                Some(100.0 * agreement as f64 / comparable as f64)
            },
        },
        "median_best_score": median(scores),
        "median_best_comparable_score": median(comparable_scores),
    })
}
#[derive(Default)]
pub struct RecoveryReport {
    groups: BTreeMap<String, HashMap<u64, Evidence>>,
}
impl RecoveryReport {
    pub fn observe(&mut self, frame: &DataFrame) -> PolarsResult<()> {
        for row in 0..frame.height() {
            let fingerprint = fingerprint(frame, row);
            let level = number(frame, "original_mslevel", row).map(|value| value as i64);
            let mut groups = vec!["overall".to_string()];
            if let Some(level) = level {
                groups.push(format!("level:{level}"));
                if level == 2 {
                    if let Some(loss) =
                        text(frame, "loss_formula", row).filter(|value| !value.is_empty())
                    {
                        groups.push(format!("loss:{loss}"));
                    }
                }
            }
            for group in groups {
                self.groups
                    .entry(group)
                    .or_default()
                    .entry(fingerprint)
                    .or_default()
                    .observe(frame, row);
            }
        }
        Ok(())
    }
    pub fn write(
        &self,
        path: &Path,
        statuses: &BTreeMap<String, usize>,
        retained: usize,
        options: &PreparationOptions,
    ) -> PolarsResult<()> {
        let recovery = options.recovery.as_ref().expect("report requires recovery");
        let overall = self
            .groups
            .get("overall")
            .map(summarize)
            .unwrap_or_else(|| summarize(&HashMap::new()));
        let levels: BTreeMap<String, Value> = self
            .groups
            .iter()
            .filter_map(|(key, group)| {
                key.strip_prefix("level:")
                    .map(|level| (level.to_string(), summarize(group)))
            })
            .collect();
        let mut losses: Vec<(&str, &HashMap<u64, Evidence>)> = self
            .groups
            .iter()
            .filter_map(|(key, group)| key.strip_prefix("loss:").map(|loss| (loss, group)))
            .collect();
        losses.sort_by(|(left_name, left), (right_name, right)| {
            right
                .len()
                .cmp(&left.len())
                .then_with(|| left_name.cmp(right_name))
        });
        let losses: Vec<Value> = losses
            .into_iter()
            .take(10)
            .map(|(formula, group)| json!({"loss_formula": formula, "summary": summarize(group)}))
            .collect();
        let output = json!({
            "population": "Distinct newly recovered spectra after quality filtering and before final library deduplication",
            "settings": {
                "max_cleavages_per_step": recovery.max_cleavages,
                "molecular_ion_tolerance_ppm": options.molecular_ion_tolerance_ppm,
                "min_explained_intensity": options.min_explained_intensity,
                "comparison": if recovery.reference.is_some() { "external" } else if recovery.compare_ms2 { "same_run" } else { "off" },
                "reference": recovery.reference,
                "ms2_tolerance_ppm": options.ms2_tolerance_ppm,
                "match_threshold": MATCH_THRESHOLD,
                "max_nce_difference": MAX_NCE_DIFFERENCE,
                "min_reference_explained_intensity_if_available": MIN_REFERENCE_EXPLAINED,
            },
            "terminal_assignment_counts": statuses,
            "output_recovered_spectra_including_prior_runs": retained,
            "overall": overall,
            "original_ms_levels": levels,
            "in_source_top_losses": losses,
        });
        let bytes = serde_json::to_vec_pretty(&output)
            .map_err(|error| PolarsError::ComputeError(error.to_string().into()))?;
        std::fs::write(path, bytes).map_err(|error| {
            PolarsError::ComputeError(
                format!(
                    "Failed to write recovery report {}: {error}",
                    path.display()
                )
                .into(),
            )
        })?;
        Ok(())
    }
}
