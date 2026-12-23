use regex::Regex;
use std::sync::LazyLock;

static NUMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"-?\d+(?:\.\d+)?").unwrap());
static NCE_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bNCE\b").unwrap());
static EV_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\b(?:eV|CE)\b").unwrap());
static NCE_PREFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bNCE\b\s*[:=]?\s*(-?\d+(?:\.\d+)?)").unwrap());
static NCE_SUFFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(-?\d+(?:\.\d+)?)\s*(?:\(?NCE\)?|%)").unwrap());
static EV_PREFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:ev|CE)\b\s*[:=]?\s*(-?\d+(?:\.\d+)?)").unwrap());
static EV_SUFFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(-?\d+(?:\.\d+)?)\s*(?:ev|CE)\b").unwrap());

pub struct CollisionEnergy {
    pub nce: Option<f64>,
    pub ev: Option<f64>,
    pub energy_list: Option<Vec<f64>>,
}

pub(super) fn normalize_decimal(text: &str) -> String {
    const ZEROES: &[u32] = &[
        0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
        0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
        0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0,
        0xff10, 0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0,
        0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60,
        0x16ac0, 0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0,
        0x1e950, 0x1fbf0,
    ];
    text.chars()
        .map(|character| {
            let code = character as u32;
            ZEROES
                .iter()
                .find(|zero| code >= **zero && code < **zero + 10)
                .and_then(|zero| char::from_digit(code - *zero, 10))
                .unwrap_or(character)
        })
        .collect()
}

fn decimal_number(text: &str) -> Result<f64, std::num::ParseFloatError> {
    if text.is_ascii() {
        text.parse::<f64>()
    } else {
        normalize_decimal(text).parse::<f64>()
    }
}

fn labeled_values(
    text: &str,
    prefix: &Regex,
    suffix: &Regex,
) -> Result<Vec<f64>, std::num::ParseFloatError> {
    prefix
        .captures_iter(text)
        .chain(suffix.captures_iter(text))
        .map(|value| decimal_number(&value[1]).map(f64::abs))
        .collect()
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

pub fn parse_collision_energy(
    raw: Option<&str>,
    is_orbitrap: bool,
) -> Result<CollisionEnergy, std::num::ParseFloatError> {
    let mut result = CollisionEnergy {
        nce: None,
        ev: None,
        energy_list: None,
    };
    let Some(raw) = raw else {
        return Ok(result);
    };
    let values: Vec<f64> = NUMBER
        .find_iter(raw)
        .map(|value| decimal_number(value.as_str()).map(f64::abs))
        .collect::<Result<_, _>>()?;
    if values.is_empty() {
        return Ok(result);
    }
    if values.len() == 1 {
        if NCE_WORD.is_match(raw)
            || (!EV_WORD.is_match(raw) && !EV_SUFFIX.is_match(raw) && is_orbitrap)
        {
            result.nce = Some(values[0]);
        } else {
            result.ev = Some(values[0]);
        }
        return Ok(result);
    }
    let nce = labeled_values(raw, &NCE_PREFIX, &NCE_SUFFIX)?;
    let ev = labeled_values(raw, &EV_PREFIX, &EV_SUFFIX)?;
    if nce.is_empty() && ev.is_empty() {
        if is_orbitrap {
            result.nce = mean(&values);
        } else {
            result.ev = mean(&values);
        }
    } else {
        result.nce = mean(&nce);
        result.ev = mean(&ev);
    }
    if values.len() != 2 || nce.is_empty() || ev.is_empty() {
        result.energy_list = Some(values);
    }
    Ok(result)
}

#[cfg(feature = "python")]
#[pyo3::pyfunction]
pub fn native_parse_collision_energy(
    raw: Option<&str>,
    is_orbitrap: bool,
) -> pyo3::PyResult<(Option<f64>, Option<f64>, Option<Vec<f64>>)> {
    let parsed = parse_collision_energy(raw, is_orbitrap)
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
    Ok((parsed.nce, parsed.ev, parsed.energy_list))
}

fn collision_energy_output(
    _fields: &[polars::prelude::Field],
) -> polars::prelude::PolarsResult<polars::prelude::Field> {
    use polars::prelude::*;
    Ok(Field::new(
        "_energy_parsed".into(),
        DataType::Struct(vec![
            Field::new("nce".into(), DataType::Float64),
            Field::new("ev".into(), DataType::Float64),
            Field::new(
                "energy_list".into(),
                DataType::List(Box::new(DataType::Float64)),
            ),
        ]),
    ))
}

#[cfg(feature = "python")]
#[pyo3_polars::derive::polars_expr(output_type_func=collision_energy_output)]
fn collision_energy_parse(
    inputs: &[polars::prelude::Series],
) -> polars::prelude::PolarsResult<polars::prelude::Series> {
    collision_energy_kernel(inputs)
}

fn collision_energy_kernel(
    inputs: &[polars::prelude::Series],
) -> polars::prelude::PolarsResult<polars::prelude::Series> {
    use polars::prelude::*;
    let raw = inputs[0].str()?;
    let orbitrap = inputs[1].bool()?;
    let mut nce = Vec::with_capacity(raw.len());
    let mut ev = Vec::with_capacity(raw.len());
    let mut lists = Vec::with_capacity(raw.len());
    for index in 0..raw.len() {
        let parsed = parse_collision_energy(
            raw.get(index),
            orbitrap
                .get(if orbitrap.len() == 1 { 0 } else { index })
                .unwrap_or(false),
        )
        .map_err(|error| PolarsError::ComputeError(error.to_string().into()))?;
        nce.push(parsed.nce);
        ev.push(parsed.ev);
        lists.push(
            parsed
                .energy_list
                .map(|values| Series::new(PlSmallStr::EMPTY, values)),
        );
    }
    let columns = [
        Series::new("nce".into(), nce),
        Series::new("ev".into(), ev),
        Series::new("energy_list".into(), lists)
            .cast(&DataType::List(Box::new(DataType::Float64)))?,
    ];
    Ok(
        StructChunked::from_series("_energy_parsed".into(), raw.len(), columns.iter())?
            .into_series(),
    )
}

pub fn extract_collision_energy(
    mut frame: polars::prelude::LazyFrame,
    library_path: &str,
) -> polars::prelude::PolarsResult<polars::prelude::LazyFrame> {
    use polars::prelude::*;
    let schema = frame.collect_schema()?;
    let has_precursor_mz = schema.contains("precursor_mz");
    if schema.contains("collision_energy_raw") {
        let orbitrap = if schema.contains("is_orbitrap") {
            col("is_orbitrap").fill_null(lit(false))
        } else {
            lit(false)
        };
        let parsed = if library_path.is_empty() {
            col("collision_energy_raw").map_many(
                |columns| {
                    let inputs: Vec<Series> = columns
                        .iter()
                        .map(|column| column.as_materialized_series().clone())
                        .collect();
                    Ok(collision_energy_kernel(&inputs)?.into())
                },
                &[orbitrap],
                |_, fields| collision_energy_output(fields),
            )
        } else {
            super::annotation::plugin_expression(
                vec![col("collision_energy_raw"), orbitrap],
                library_path,
                "collision_energy_parse",
                vec![0x80, 2, b'}', b'.'],
            )
        };
        frame = frame.with_column(parsed.alias("_energy_parsed"));
        frame = frame
            .with_columns([
                col("_energy_parsed")
                    .struct_()
                    .field_by_name("nce")
                    .alias("collision_energy_NCE"),
                col("_energy_parsed")
                    .struct_()
                    .field_by_name("ev")
                    .alias("collision_energy_ev"),
                col("_energy_parsed")
                    .struct_()
                    .field_by_name("energy_list")
                    .alias("collision_energy_list"),
            ])
            .drop(cols(["_energy_parsed"]));
    }
    let schema = frame.collect_schema()?;
    let mut missing = Vec::new();
    for (name, dtype) in [
        ("collision_energy_NCE", DataType::Float64),
        ("collision_energy_ev", DataType::Float64),
        (
            "collision_energy_list",
            DataType::List(Box::new(DataType::Float64)),
        ),
    ] {
        if !schema.contains(name) {
            missing.push(lit(NULL).cast(dtype).alias(name));
        }
    }
    frame = frame.with_columns(missing);
    if has_precursor_mz {
        let mz_valid = col("precursor_mz")
            .is_not_null()
            .and(col("precursor_mz").neq(lit(0.0)));
        frame = frame.with_columns([
            when(
                col("collision_energy_NCE")
                    .is_null()
                    .and(col("collision_energy_ev").is_not_null())
                    .and(mz_valid.clone()),
            )
            .then((col("collision_energy_ev") * lit(500.0) / col("precursor_mz")).abs())
            .otherwise(col("collision_energy_NCE"))
            .alias("collision_energy_NCE"),
            when(
                col("collision_energy_ev")
                    .is_null()
                    .and(col("collision_energy_NCE").is_not_null())
                    .and(mz_valid),
            )
            .then((col("collision_energy_NCE") * col("precursor_mz") / lit(500.0)).abs())
            .otherwise(col("collision_energy_ev"))
            .alias("collision_energy_ev"),
        ]);
    }
    Ok(frame.with_columns([
        col("collision_energy_list")
            .list()
            .len()
            .gt_eq(lit(2u32))
            .fill_null(lit(false))
            .alias("multiple_collision_energies"),
        coalesce(&[
            col("collision_energy_list").list().mean(),
            col("collision_energy_NCE"),
            col("collision_energy_ev"),
        ])
        .alias("collision_energy_mean"),
    ]))
}

#[cfg(feature = "python")]
#[pyo3::pyfunction]
pub fn native_parse_collision_energy_series(
    series: pyo3_polars::PySeries,
) -> pyo3::PyResult<pyo3_polars::PySeries> {
    let fields = series.0.struct_().map_err(super::py_error)?;
    let raw = fields
        .field_by_name("collision_energy_raw")
        .map_err(super::py_error)?;
    let orbitrap = fields
        .field_by_name("is_orbitrap")
        .map_err(super::py_error)?;
    Ok(pyo3_polars::PySeries(
        collision_energy_kernel(&[raw, orbitrap]).map_err(super::py_error)?,
    ))
}
