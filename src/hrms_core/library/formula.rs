use crate::common::{ELEMENT_SYMBOLS, NUM_ELEMENTS};
use regex::Regex;
use std::sync::LazyLock;

static MAIN_FORMULA: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:[A-Z][a-z]?\d*)+").unwrap());
static ADDED_FORMULA: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\+\d?(?:[A-Z][a-z]?\d*)+").unwrap());
static SUBTRACTED_FORMULA: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"-\d?(?:[A-Z][a-z]?\d*)+").unwrap());
static ELEMENT_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    ELEMENT_SYMBOLS
        .iter()
        .map(|symbol| Regex::new(&format!(r"{}(\d+|[A-Z]|$)", symbol)).unwrap())
        .collect()
});
static EXTRACT_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    ELEMENT_SYMBOLS
        .iter()
        .map(|symbol| Regex::new(&format!(r"{}(\d*)", symbol)).unwrap())
        .collect()
});
static DIGITS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d+").unwrap());

pub fn clean_formula_counts(formula: &str) -> Result<[i64; NUM_ELEMENTS], std::num::ParseIntError> {
    let mut counts = [0; NUM_ELEMENTS];
    for (index, pattern) in ELEMENT_PATTERNS.iter().enumerate() {
        if let Some(element) = pattern.find(formula) {
            counts[index] = match DIGITS.find(element.as_str()) {
                Some(number) => {
                    super::collision_energy::normalize_decimal(number.as_str()).parse()?
                }
                None => 1,
            };
        }
    }
    Ok(counts)
}

pub fn formula_adduct_counts(
    formula: &str,
) -> Result<[i64; NUM_ELEMENTS], std::num::ParseIntError> {
    let Some(main) = MAIN_FORMULA.find(formula) else {
        return Ok([0; NUM_ELEMENTS]);
    };
    let mut counts = clean_formula_counts(main.as_str())?;
    for (pattern, sign) in [(&*ADDED_FORMULA, 1i64), (&*SUBTRACTED_FORMULA, -1i64)] {
        if let Some(term) = pattern.find(formula) {
            let text = term.as_str();
            let multiplier = DIGITS
                .find(&text[1..])
                .filter(|value| value.start() == 0)
                .map(|value| {
                    super::collision_energy::normalize_decimal(value.as_str()).parse::<i64>()
                })
                .transpose()?
                .unwrap_or(1);
            let term_counts = clean_formula_counts(text)?;
            for index in 0..NUM_ELEMENTS {
                counts[index] = counts[index].wrapping_add(
                    sign.wrapping_mul(multiplier)
                        .wrapping_mul(term_counts[index]),
                );
            }
        }
    }
    Ok(counts)
}

fn formula_output(
    _fields: &[polars::prelude::Field],
) -> polars::prelude::PolarsResult<polars::prelude::Field> {
    use polars::prelude::*;
    Ok(Field::new(
        "formula_array".into(),
        DataType::Array(Box::new(DataType::Int64), NUM_ELEMENTS),
    ))
}

#[cfg(feature = "python")]
#[pyo3_polars::derive::polars_expr(output_type_func=formula_output)]
fn formula_adduct_array(
    inputs: &[polars::prelude::Series],
) -> polars::prelude::PolarsResult<polars::prelude::Series> {
    formula_adduct_kernel(inputs)
}

fn formula_adduct_kernel(
    inputs: &[polars::prelude::Series],
) -> polars::prelude::PolarsResult<polars::prelude::Series> {
    use polars::prelude::*;
    let values = inputs[0].str()?;
    let mut rows: Vec<Option<Series>> = Vec::with_capacity(values.len());
    for value in values.iter() {
        let row = value
            .map(formula_adduct_counts)
            .transpose()
            .map_err(|error| PolarsError::ComputeError(error.to_string().into()))?;
        rows.push(row.map(|counts| Series::new(PlSmallStr::EMPTY, counts.as_slice())));
    }
    Series::new(inputs[0].name().clone(), rows)
        .cast(&DataType::Array(Box::new(DataType::Int64), NUM_ELEMENTS))
}

#[cfg(feature = "python")]
#[pyo3::pyfunction]
pub fn native_formula_adduct_counts(formula: &str) -> pyo3::PyResult<Vec<i64>> {
    formula_adduct_counts(formula)
        .map(|counts| counts.to_vec())
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
}

#[cfg(feature = "python")]
#[pyo3::pyfunction]
pub fn native_clean_formula_counts(formula: &str) -> pyo3::PyResult<Vec<i64>> {
    clean_formula_counts(formula)
        .map(|counts| counts.to_vec())
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
}

#[cfg(feature = "python")]
#[pyo3_polars::derive::polars_expr(output_type_func=formula_output)]
fn legacy_formula_array(
    inputs: &[polars::prelude::Series],
) -> polars::prelude::PolarsResult<polars::prelude::Series> {
    legacy_formula_kernel(inputs)
}

fn legacy_formula_kernel(
    inputs: &[polars::prelude::Series],
) -> polars::prelude::PolarsResult<polars::prelude::Series> {
    use polars::prelude::*;
    let values = inputs[0].str()?;
    let mut rows = Vec::with_capacity(values.len());
    for value in values.iter() {
        let counts: Vec<Option<i64>> = ELEMENT_PATTERNS
            .iter()
            .zip(EXTRACT_PATTERNS.iter())
            .map(|(guard, extract)| {
                let Some(formula) = value else {
                    return Some(0);
                };
                if !guard.is_match(formula) {
                    return Some(0);
                }
                let digits = extract
                    .captures(formula)
                    .expect("guard requires element")
                    .get(1)
                    .unwrap()
                    .as_str();
                if digits.is_empty() {
                    Some(1)
                } else {
                    digits.parse().ok()
                }
            })
            .collect();
        rows.push(Some(Series::new(PlSmallStr::EMPTY, counts.as_slice())));
    }
    Series::new(inputs[0].name().clone(), rows)
        .cast(&DataType::Array(Box::new(DataType::Int64), NUM_ELEMENTS))
}

#[cfg(feature = "python")]
#[pyo3::pyfunction]
pub fn native_compute_precursor_formula(
    frame: pyo3_polars::PyLazyFrame,
    library_path: &str,
    negative_decoding: Vec<(String, String)>,
    positive_decoding: Vec<(String, String)>,
) -> pyo3::PyResult<pyo3_polars::PyLazyFrame> {
    compute_precursor_formula_with_decoding(
        frame.0,
        library_path,
        negative_decoding,
        positive_decoding,
    )
    .map(pyo3_polars::PyLazyFrame)
    .map_err(|error| match &error {
        polars::prelude::PolarsError::ComputeError(message)
            if message.to_string() == "Molecular formula missing for entry with InChIKey." =>
        {
            pyo3::exceptions::PyNotImplementedError::new_err(message.to_string())
        }
        _ => super::py_error(error),
    })
}

pub fn compute_precursor_formula(
    frame: polars::prelude::LazyFrame,
) -> polars::prelude::PolarsResult<polars::prelude::LazyFrame> {
    compute_precursor_formula_with_decoding(frame, "", vec![("FA".into(), "CHO2".into())], vec![])
}

fn formula_expression(
    input: polars::prelude::Expr,
    library_path: &str,
    legacy: bool,
) -> polars::prelude::Expr {
    if library_path.is_empty() {
        input.map(
            move |column| {
                let input = [column.as_materialized_series().clone()];
                let result = if legacy {
                    legacy_formula_kernel(&input)
                } else {
                    formula_adduct_kernel(&input)
                }?;
                Ok(result.into())
            },
            |_, field| formula_output(&[field.clone()]),
        )
    } else {
        super::annotation::plugin_expression(
            vec![input],
            library_path,
            if legacy {
                "legacy_formula_array"
            } else {
                "formula_adduct_array"
            },
            vec![0x80, 2, b'}', b'.'],
        )
    }
}

fn compute_precursor_formula_with_decoding(
    mut frame: polars::prelude::LazyFrame,
    library_path: &str,
    negative_decoding: Vec<(String, String)>,
    positive_decoding: Vec<(String, String)>,
) -> polars::prelude::PolarsResult<polars::prelude::LazyFrame> {
    use polars::prelude::*;
    let schema = frame.collect_schema()?;
    if !schema.contains("molecular_formula_array") {
        let formula = formula_expression(col("molecular_formula"), library_path, true);
        let drop_names: Vec<PlSmallStr> = ELEMENT_SYMBOLS
            .iter()
            .filter(|name| schema.contains(**name))
            .map(|name| (*name).into())
            .collect();
        frame = frame.with_column(formula.alias("molecular_formula_array"));
        if !drop_names.is_empty() {
            frame = frame.drop(cols(drop_names));
        }
    }
    let precursor_type = when(col("precursor_type").is_not_null())
        .then(
            col("precursor_type")
                .str()
                .replace(lit(r"\[(M.*)\][+\\-]?\\d*"), lit("$1"), false),
        )
        .otherwise(
            when(col("ion_mode").eq(lit("P")))
                .then(lit("M+H"))
                .otherwise(lit("M-H")),
        );
    frame = frame.with_column(
        precursor_type
            .str()
            .replace(lit("M"), col("molecular_formula"), false)
            .alias("precursor_formula"),
    );
    let missing = frame
        .clone()
        .filter(
            col("molecular_formula")
                .is_null()
                .and(col("inchikey").is_not_null()),
        )
        .limit(1)
        .collect()?;
    if missing.height() > 0 {
        polars_bail!(ComputeError: "Molecular formula missing for entry with InChIKey.");
    }
    for (table, positive) in [(negative_decoding, false), (positive_decoding, true)] {
        if table.is_empty() {
            continue;
        }
        let mut expression = col("precursor_formula");
        for (shorthand, formula) in table {
            expression = expression.str().replace(lit(shorthand), lit(formula), true);
        }
        let condition = if positive {
            col("ion_mode").eq(lit("P"))
        } else {
            col("ion_mode").neq(lit("P"))
        };
        frame = frame.with_column(
            when(condition)
                .then(expression)
                .otherwise(col("precursor_formula"))
                .alias("precursor_formula"),
        );
    }
    let formula = formula_expression(col("precursor_formula"), library_path, false);
    Ok(frame.with_column(
        formula
            .cast(DataType::Array(Box::new(DataType::Int32), NUM_ELEMENTS))
            .alias("precursor_formula_array"),
    ))
}
