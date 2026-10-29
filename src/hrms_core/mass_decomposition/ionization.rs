use super::algorithms::{MassDecomposer, SpectrumDecomposer};
use super::common::{
    ATOMIC_MASSES, CleanedAndNormalizedSpectrumResult, CorrectedFragment, DecompositionParams,
    ELECTRON_MASS, Formula, SpectrumDecompositionParams,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum IonPolarity {
    Neutral,
    Positive,
    Negative,
}

impl IonPolarity {
    fn electron_shift(self) -> f64 {
        match self {
            Self::Neutral => 0.0,
            Self::Positive => ELECTRON_MASS,
            Self::Negative => -ELECTRON_MASS,
        }
    }
}

fn ion_mass(formula: &Formula, polarity: IonPolarity) -> f64 {
    formula
        .iter()
        .enumerate()
        .map(|(index, count)| ATOMIC_MASSES[index] * *count as f64)
        .sum::<f64>()
        - polarity.electron_shift()
}

pub fn decompose_ion(
    decomposer: &MassDecomposer,
    measured_mass: f64,
    params: &DecompositionParams,
    polarity: IonPolarity,
) -> (Vec<Formula>, Vec<f64>) {
    if polarity == IonPolarity::Neutral {
        return decomposer.decompose(measured_mass, params);
    }
    let target = measured_mass + polarity.electron_shift();
    let window = params.tolerance_ppm * 1e-6 * measured_mass.max(200.0);
    let guard = 8.0 * f64::EPSILON * measured_mass.abs().max(target.abs()).max(200.0);
    let search_params = DecompositionParams {
        tolerance_ppm: (window + guard) * 1e6 / target.max(200.0),
        min_dbe: params.min_dbe,
        max_dbe: params.max_dbe,
        allow_half_integer: params.allow_half_integer,
    };
    let (formulas, _) = decomposer.decompose(target, &search_params);
    formulas
        .into_iter()
        .filter_map(|formula| {
            let theoretical = ion_mass(&formula, polarity);
            let error = theoretical - measured_mass;
            (error.abs() <= window).then_some((formula, error / theoretical * 1e6))
        })
        .unzip()
}

pub fn clean_ion_spectrum(
    decomposer: &MassDecomposer,
    neutral_decomposer: &SpectrumDecomposer,
    masses: &[f64],
    intensities: &[f64],
    params: &SpectrumDecompositionParams,
    normalized_tolerance_ppm: f64,
    polarity: IonPolarity,
) -> CleanedAndNormalizedSpectrumResult {
    if polarity == IonPolarity::Neutral {
        return neutral_decomposer.clean_and_normalize_spectrum(
            masses,
            intensities,
            params,
            normalized_tolerance_ppm,
        );
    }
    let solutions: Vec<_> = masses
        .iter()
        .map(|&mass| {
            let search_params = DecompositionParams {
                tolerance_ppm: params.mass_tolerance.to_ppm(mass),
                min_dbe: params.min_dbe,
                max_dbe: params.max_dbe,
                allow_half_integer: params.allow_half_integer,
            };
            decompose_ion(decomposer, mass, &search_params, polarity).0
        })
        .collect();
    let (intercept, slope) = if solutions
        .iter()
        .filter(|formulas| !formulas.is_empty())
        .count()
        >= 3
    {
        let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (index, formulas) in solutions.iter().enumerate() {
            if formulas.is_empty() {
                continue;
            }
            let mass = masses[index];
            let error = formulas
                .iter()
                .map(|formula| ion_mass(formula, polarity) - mass)
                .min_by(|a, b| a.abs().partial_cmp(&b.abs()).unwrap())
                .unwrap();
            let weight = intensities[index];
            sw += weight;
            sx += weight * mass;
            sy += weight * error;
            sxx += weight * mass * mass;
            sxy += weight * mass * error;
        }
        let denominator: f64 = sw * sxx - sx * sx;
        if denominator.abs() < 1e-12 {
            (0.0, 0.0)
        } else {
            let slope = (sw * sxy - sx * sy) / denominator;
            ((sy - slope * sx) / sw, slope)
        }
    } else {
        (0.0, 0.0)
    };
    let mut fragments = Vec::new();
    for (index, formulas) in solutions.iter().enumerate() {
        let normalized_mass = masses[index] + intercept + slope * masses[index];
        let tolerance = normalized_tolerance_ppm * 1e-6 * normalized_mass.max(200.0);
        let mut best: Option<(Formula, f64, f64)> = None;
        for formula in formulas {
            let theoretical = ion_mass(formula, polarity);
            let error = (theoretical - normalized_mass).abs();
            if error <= tolerance
                && best
                    .as_ref()
                    .is_none_or(|(_, _, best_error)| error < *best_error)
            {
                best = Some((*formula, theoretical, error));
            }
        }
        if let Some((formula, theoretical, _)) = best {
            fragments.push(CorrectedFragment {
                normalized_mass,
                intensity: intensities[index],
                formula,
                error_ppm: (theoretical - normalized_mass) / theoretical * 1e6,
            });
        }
    }
    CleanedAndNormalizedSpectrumResult { fragments }
}
