use polars::prelude::*;

fn cleaned_spectrum_output(fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "_cleaned_noise".into(),
        DataType::Struct(vec![
            Field::new("mz".into(), fields[0].dtype().clone()),
            Field::new("intensity".into(), fields[1].dtype().clone()),
        ]),
    ))
}

#[cfg(feature = "python")]
#[pyo3_polars::derive::polars_expr(output_type_func=cleaned_spectrum_output)]
fn clean_electronic_noise(inputs: &[Series]) -> PolarsResult<Series> {
    clean_electronic_noise_kernel(inputs)
}

fn clean_electronic_noise_kernel(inputs: &[Series]) -> PolarsResult<Series> {
    let masses = inputs[0].list()?;
    let intensities = inputs[1].list()?;
    let mut output_masses = Vec::with_capacity(masses.len());
    let mut output_intensities = Vec::with_capacity(masses.len());
    for index in 0..masses.len() {
        let mass_row = masses
            .get_as_series(index)
            .filter(|series| !series.is_empty())
            .unwrap_or_else(|| Series::full_null(PlSmallStr::EMPTY, 1, masses.inner_dtype()));
        let intensity_row = intensities
            .get_as_series(index)
            .filter(|series| !series.is_empty())
            .unwrap_or_else(|| Series::full_null(PlSmallStr::EMPTY, 1, intensities.inner_dtype()));
        if mass_row.len() != intensity_row.len() {
            polars_bail!(ShapeMismatch: "raw spectrum mass and intensity lists must have equal exploded lengths");
        }
        let numerical_intensities = intensity_row.cast(&DataType::Float64)?;
        let values = numerical_intensities.f64()?;
        let minimum = values.iter().flatten().reduce(f64::min);
        let maximum = values.iter().flatten().reduce(f64::max);
        let selected: Vec<bool> = match (minimum, maximum) {
            (Some(minimum), Some(maximum)) => values
                .iter()
                .map(|value| {
                    minimum >= 0.01 * maximum
                        || value.is_some_and(|value| (value - minimum).abs() > 0.01 * minimum)
                })
                .collect(),
            _ => vec![false; values.len()],
        };
        if selected.iter().any(|selected| *selected) {
            let mask = BooleanChunked::from_slice(PlSmallStr::EMPTY, &selected);
            output_masses.push(Some(mass_row.filter(&mask)?));
            output_intensities.push(Some(intensity_row.filter(&mask)?));
        } else {
            output_masses.push(None);
            output_intensities.push(None);
        }
    }
    let columns = [
        Series::new("mz".into(), output_masses).cast(inputs[0].dtype())?,
        Series::new("intensity".into(), output_intensities).cast(inputs[1].dtype())?,
    ];
    Ok(
        StructChunked::from_series("_cleaned_noise".into(), masses.len(), columns.iter())?
            .into_series(),
    )
}

pub fn remove_electronic_noise(
    mut frame: LazyFrame,
    library_path: &str,
) -> PolarsResult<LazyFrame> {
    let schema = frame.collect_schema()?;
    if !schema.contains("raw_spectrum_mz") || !schema.contains("raw_spectrum_intensity") {
        return Ok(frame);
    }
    let expression = if library_path.is_empty() {
        col("raw_spectrum_mz").map_many(
            |columns| {
                let inputs: Vec<Series> = columns
                    .iter()
                    .map(|column| column.as_materialized_series().clone())
                    .collect();
                Ok(clean_electronic_noise_kernel(&inputs)?.into())
            },
            &[col("raw_spectrum_intensity")],
            |_, fields| cleaned_spectrum_output(fields),
        )
    } else {
        super::annotation::plugin_expression(
            vec![col("raw_spectrum_mz"), col("raw_spectrum_intensity")],
            library_path,
            "clean_electronic_noise",
            vec![0x80, 2, b'}', b'.'],
        )
    };
    Ok(frame
        .with_column(expression.alias("_cleaned_noise"))
        .with_columns([
            col("_cleaned_noise")
                .struct_()
                .field_by_name("mz")
                .alias("raw_spectrum_mz"),
            col("_cleaned_noise")
                .struct_()
                .field_by_name("intensity")
                .alias("raw_spectrum_intensity"),
        ])
        .drop(cols(["_cleaned_noise"])))
}
