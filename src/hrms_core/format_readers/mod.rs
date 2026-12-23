use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::PyLazyFrame;

#[cfg(feature = "python")]
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(native_parse_mspec, module)?)?;
    module.add_function(wrap_pyfunction!(native_parse_mgf, module)?)?;
    module.add_function(wrap_pyfunction!(native_split_mspec_entries, module)?)?;
    module.add_function(wrap_pyfunction!(native_read_all_ms2_files, module)?)?;
    Ok(())
}

#[cfg(feature = "python")]
fn read_text(py: Python<'_>, path: &str) -> PyResult<String> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) => {
            if let Some(code) = error.raw_os_error() {
                let description = py.import("os")?.getattr("strerror")?.call1((code,))?;
                let exception = py.get_type::<pyo3::exceptions::PyOSError>().call1((
                    code,
                    description,
                    path,
                ))?;
                return Err(PyErr::from_value(exception));
            }
            return Err(error.into());
        }
    };
    match String::from_utf8(bytes) {
        Ok(text) => Ok(text.replace("\r\n", "\n").replace('\r', "\n")),
        Err(error) => {
            let detail = error.utf8_error();
            let start = detail.valid_up_to();
            let end = start + detail.error_len().unwrap_or(error.as_bytes().len() - start);
            let reason = if detail.error_len().is_none() {
                "unexpected end of data"
            } else if error.as_bytes()[start] >= 0xc2 && error.as_bytes()[start] <= 0xf4 {
                "invalid continuation byte"
            } else {
                "invalid start byte"
            };
            let bytes = pyo3::types::PyBytes::new(py, error.as_bytes());
            let exception = py
                .get_type::<pyo3::exceptions::PyUnicodeDecodeError>()
                .call1(("utf-8", bytes, start, end, reason))?;
            Err(PyErr::from_value(exception))
        }
    }
}

fn read_native_text(path: &str) -> PolarsResult<String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| PolarsError::ComputeError(format!("{path}: {error}").into()))?;
    Ok(text.replace("\r\n", "\n").replace('\r', "\n"))
}

fn extract(pattern: &str, name: &str) -> Expr {
    col("raw")
        .str()
        .extract(lit(pattern.to_owned()), 1)
        .alias(name)
}

fn is_msn_export_filename(path: &str) -> bool {
    let filename = std::path::Path::new(path)
        .file_name()
        .map(|name| name.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    filename.contains("msnlib")
        || regex::Regex::new(r"_(?:pos|neg)_(?:msn|ms2)\.mgf$")
            .unwrap()
            .is_match(&filename)
}

fn original_ms2_provenance(level: Expr) -> Expr {
    when(level.clone().is_null().or(level.eq(lit(2i64))))
        .then(lit(false))
        .otherwise(lit(NULL).cast(DataType::Boolean))
        .alias("is_recovered_ms2")
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_parse_mspec(py: Python<'_>, path: &str) -> PyResult<PyLazyFrame> {
    let contents = read_text(py, path)?;
    Ok(PyLazyFrame(parse_mspec_contents(path, &contents).map_err(
        |error| pyo3::exceptions::PyValueError::new_err(error.to_string()),
    )?))
}

pub fn parse_mspec(path: &str) -> PolarsResult<LazyFrame> {
    let contents = read_native_text(path)?;
    parse_mspec_contents(path, &contents)
}

fn parse_mspec_contents(path: &str, contents: &str) -> PolarsResult<LazyFrame> {
    let splitter = regex::Regex::new(r"\n\s*\n").unwrap();
    let mut entries: Vec<&str> = splitter.split(&contents).collect();
    if entries.last() == Some(&"") {
        entries.pop();
    }
    let declared_pattern =
        regex::Regex::new(r"(?i)^[ \t]*Num[ _]*Peaks[ \t]*:[ \t]*(\d+)[ \t]*$").unwrap();
    let peak_pattern = regex::Regex::new(r"^[ \t]*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)[ \t]+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:[ \t]|$)").unwrap();
    let mut mass_rows = Vec::with_capacity(entries.len());
    let mut intensity_rows = Vec::with_capacity(entries.len());
    for (entry_index, entry) in entries.iter().enumerate() {
        let lines: Vec<&str> = entry.lines().collect();
        let declaration = lines
            .iter()
            .enumerate()
            .find_map(|(index, line)| {
                declared_pattern
                    .captures(line)
                    .map(|capture| (index, capture[1].to_owned()))
            })
            .map(|(index, count)| {
                count
                    .parse::<usize>()
                    .map(|count| (index, count))
                    .map_err(|_| {
                        PolarsError::ComputeError(
                            format!(
                                "{path}: record {} has an invalid declared peak count {count}",
                                entry_index + 1
                            )
                            .into(),
                        )
                    })
            })
            .transpose()?;
        let mut masses = Vec::new();
        let mut intensities = Vec::new();
        for line in lines
            .iter()
            .skip(declaration.map_or(0, |(index, _)| index + 1))
        {
            let mut quote = None;
            let mut start = 0;
            for (index, character) in line
                .char_indices()
                .chain(std::iter::once((line.len(), ';')))
            {
                if matches!(character, '"' | '\'') {
                    if quote == Some(character) {
                        quote = None;
                    } else if quote.is_none() {
                        quote = Some(character);
                    }
                } else if character == ';' && quote.is_none() {
                    if let Some(capture) = peak_pattern.captures(&line[start..index]) {
                        masses.push(capture[1].parse::<f64>().unwrap());
                        intensities.push(capture[2].parse::<f64>().unwrap());
                    }
                    start = index + 1;
                }
            }
        }
        if let Some((_, count)) = declaration {
            if masses.len() != count || intensities.len() != count {
                return Err(PolarsError::ComputeError(format!(
                    "{path}: record {} declares {count} peaks but parsed {} masses and {} intensities",
                    entry_index + 1,
                    masses.len(),
                    intensities.len()
                ).into()));
            }
        }
        mass_rows.push(Some(Series::new(PlSmallStr::EMPTY, masses)));
        intensity_rows.push(Some(Series::new(PlSmallStr::EMPTY, intensities)));
    }
    let frame = df!("raw" => entries, "raw_spectrum_mz" => mass_rows, "raw_spectrum_intensity" => intensity_rows)
        ?.lazy();
    let mut expressions = vec![
        extract(r"(?mi)^\s*COMPOUND_?NAME:\s*(.+)", "_compound_name"),
        extract(r"(?mi)^\s*Name:\s*(.+)", "_name"),
        extract(r"(?mi)^\s*TITLE:\s*(.+)", "_title"),
        extract(r"(?i)NIST#: (\d+)", "nist_id"),
        extract(r"(?i)DB#: (\d+)", "db_id"),
        extract(r"(?i)Instrument_?type: (.+)", "instrument_type"),
        extract(r"(?i)Instrument: (.+)", "instrument"),
        extract(r"(?i)(?:Spectrum_type|MSLEVEL): (?:MS)?(\d+)", "mslevel"),
        extract(
            r"(?mi)^[ \t]*(?:SPECTYPE|SPEC_TYPE)[ \t]*:[ \t]*([^\r\n]+)",
            "spectype",
        ),
        extract(r"(?i)Collision_gas: (.+)", "collision_gas"),
        extract(
            r"(?mi)^\s*COLLISION_ENERGY:\s*(-?\d+\.?\d*(?:[eE][+-]?\d+)?|nan)",
            "collision_energy",
        ),
        extract(
            r"(?mi)^\s*COLLISION_ENERGY_1:\s*(-?\d+\.?\d*(?:[eE][+-]?\d+)?|nan)",
            "collision_energy_1",
        ),
        extract(
            r"(?mi)^\s*COLLISION_ENERGY_2:\s*(-?\d+\.?\d*(?:[eE][+-]?\d+)?|nan)",
            "collision_energy_2",
        ),
        extract(
            r"(?mi)^\s*COLLISION_ENERGY_3:\s*(-?\d+\.?\d*(?:[eE][+-]?\d+)?|nan)",
            "collision_energy_3",
        ),
        extract(
            r"(?mi)^\s*NORMALIZED_COLLISION_ENERGY:\s*(-?\d+\.?\d*(?:[eE][+-]?\d+)?|nan)",
            "normalized_collision_energy",
        ),
        extract(
            r"(?mi)^\s*NORMALIZED_COLLISION_ENERGY_1:\s*(-?\d+\.?\d*(?:[eE][+-]?\d+)?|nan)",
            "normalized_collision_energy_1",
        ),
        extract(
            r"(?mi)^\s*NORMALIZED_COLLISION_ENERGY_2:\s*(-?\d+\.?\d*(?:[eE][+-]?\d+)?|nan)",
            "normalized_collision_energy_2",
        ),
        extract(
            r"(?mi)^\s*NORMALIZED_COLLISION_ENERGY_3:\s*(-?\d+\.?\d*(?:[eE][+-]?\d+)?|nan)",
            "normalized_collision_energy_3",
        ),
        extract(r"(?i)Ionization: (.+)", "ionization"),
        extract(r"(?i)Ion_?mode: (p|n)", "_ion_mode_short"),
        extract(r"(?i)Ion_?mode: (.+)", "ion_mode_full"),
        extract(r"(?i)Precursor_?type: (.+)", "precursor_type"),
        extract(
            r"(?mi)^[ \t]*PrecursorMZ:[ \t]*([^\n]*)$",
            "_msn_precursor_mzs_raw",
        ),
        extract(r"(?mi)^[ \t]*msN_pathway:[ \t]*([^\n]*)$", "msn_pathway"),
        extract(
            r"(?i)(?:PrecursorMZ|Selected Ion m/z): (\d+\.?\d*)",
            "_precursor_mz_raw",
        ),
        extract(r"(?i)PEPMASS: (\d+\.?\d*)", "_pepmass"),
        extract(r"(?i)MW: (\d+)", "mw"),
        extract(r"(?i)Formula: (.+)", "molecular_formula"),
        extract(r"(?i)Num Peaks: (\d+)", "num_peaks"),
        extract(r"(?i)\nCAS#: ([0-9,-]+)", "cas"),
        extract(r"(?i)\nInChIKey: (.+)", "inchikey"),
        extract(r"(?i)\nExactMass: (\d+\.\d+)", "exact_mass"),
        extract(r"(?i)SMILES: (.+)", "smiles"),
        extract(r"(?i)InChI: (.+)", "inchi"),
        extract(r"(?i)CHARGE: (.+)", "charge"),
        extract(r"(?i)ADDUCT: (.+)", "adduct"),
        extract(r"(?i)RTINSECONDS: (\d+\.?\d*)", "rt_seconds"),
        extract(r"(?i)CCS: (\d+\.?\d*)", "ccs"),
        extract(
            r"(?i)PRECURSOR_?INTENSITY: (\d+\.?\d*)",
            "precursor_intensity",
        ),
        extract(r"(?i)PRECURSOR_?IM: (\d+\.?\d*)", "precursor_im"),
        extract(r"(?i)SAMPLE_?INLET: (.+)", "sample_inlet"),
        extract(r"(?i)COLUMN_?TYPE: (.+)", "column_type"),
        extract(r"(?i)SPECTRAL_?ENTROPY: (\d+\.?\d*)", "spectral_entropy"),
        extract(r"(?i)ENAMINE_?CATALOG_?ID: (.+)", "enamine_catalog_id"),
        extract(r"(?i)PUBCHEM_?CID: (\d+)", "pubchem_cid"),
        extract(r"(?i)IUPAC_?NAME: (.+)", "iupac_name"),
        extract(r"(?i)NUM_?EXPLAINED_?PEAKS: (\d+)", "num_explained_peaks"),
        extract(
            r"(?i)EXPLAINED_?INTENSITY: (\d+\.?\d*)",
            "explained_intensity_raw",
        ),
        extract(r"(?i)PEAKS_?PPM: (-?\d+\.?\d*)", "peaks_ppm"),
        extract(r"(?i)PEAKS_?ABS_?PPM: (\d+\.?\d*)", "peaks_abs_ppm"),
        extract(r"(?i)PRECURSOR_?PPM: (-?\d+\.?\d*)", "precursor_ppm"),
        extract(r"(?i)ADDUCT_?FORMULA: (.+)", "adduct_formula"),
        extract(
            r"(?mi)^\s*(?:energ(?:y|ies)[^:\n]*|(?:[^M\n]|M[^S\n]|MS[^n\n]|MSn[^_\-\n])[^:\n]*energ(?:y|ies))[^:\n]*:\s*(.+)$",
            "collision_energy_raw",
        ),
    ];
    // Extraction order determines output column order.
    let energy = expressions.pop().unwrap();
    expressions.insert(9, energy);
    let frame = frame.with_columns(expressions);
    let mut conversions = vec![
        col("nist_id").str().to_integer(lit(10), None, true),
        col("db_id").str().to_integer(lit(10), None, true),
        col("mw").str().to_integer(lit(10), None, true),
        col("_ion_mode_short").str().to_uppercase(),
        when(col("_ion_mode_short").is_not_null())
            .then(col("_ion_mode_short"))
            .when(
                col("ion_mode_full")
                    .str()
                    .contains(lit("(?i)positive"), true),
            )
            .then(lit("P"))
            .when(
                col("ion_mode_full")
                    .str()
                    .contains(lit("(?i)negative"), true),
            )
            .then(lit("N"))
            .when(col("raw").str().contains(lit(r"(?mi)^\s*Positive\b"), true))
            .then(lit("P"))
            .when(col("raw").str().contains(lit(r"(?mi)^\s*Negative\b"), true))
            .then(lit("N"))
            .otherwise(lit(NULL))
            .alias("ion_mode"),
        when(col("ionization").is_not_null())
            .then(col("ionization"))
            .when(
                col("ion_mode_full")
                    .str()
                    .extract(lit("(?i)(ESI|APCI|EI|CI|FAB|MALDI|DESI)"), 1)
                    .is_not_null(),
            )
            .then(
                col("ion_mode_full")
                    .str()
                    .extract(lit("(?i)(ESI|APCI|EI|CI|FAB|MALDI|DESI)"), 1),
            )
            .when(
                col("raw")
                    .str()
                    .contains(lit(r"(?mi)^\s*Electrospr[a-z]* ionization\b"), true),
            )
            .then(lit("ESI"))
            .otherwise(lit(NULL))
            .alias("ionization"),
        col("num_peaks").str().to_integer(lit(10), None, true),
        coalesce(&[col("precursor_type"), col("adduct")]).alias("precursor_type"),
        coalesce(&[col("_precursor_mz_raw"), col("_pepmass")])
            .strict_cast(DataType::Float64)
            .alias("precursor_mz"),
        when(col("_msn_precursor_mzs_raw").str().contains(
            lit(r"^[ \t]*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[ \t]*(?:,[ \t]*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[ \t]*)*$"),
            true,
        ))
        .then(
            col("_msn_precursor_mzs_raw")
                .str()
                .split(lit(","))
                .list()
                .eval(element().str().strip_chars(lit(" \t")).cast(DataType::Float64)),
        )
        .otherwise(lit(NULL))
        .alias("msn_precursor_mzs"),
        col("msn_pathway").str().strip_chars(lit(" \t")),
        coalesce(&[col("_compound_name"), col("_name"), col("_title")]).alias("name"),
        col("mslevel").cast(DataType::Int64),
    ];
    for name in [
        "exact_mass",
        "rt_seconds",
        "ccs",
        "precursor_intensity",
        "collision_energy",
        "collision_energy_1",
        "collision_energy_2",
        "collision_energy_3",
        "normalized_collision_energy",
        "normalized_collision_energy_1",
        "normalized_collision_energy_2",
        "normalized_collision_energy_3",
        "precursor_im",
        "spectral_entropy",
        "explained_intensity_raw",
        "peaks_ppm",
        "peaks_abs_ppm",
        "precursor_ppm",
    ] {
        conversions.push(col(name).cast(DataType::Float64));
    }
    for name in ["pubchem_cid", "num_explained_peaks"] {
        conversions.push(col(name).str().to_integer(lit(10), None, true));
    }
    let ambiguous_msn_source = col("raw")
        .str()
        .contains(lit(r"(?i)(?:SOURCE[ \t]*=[ \t]*MSnLib|FILENAME[ \t]*=[ \t]*[^ \t\r\n]*_ms2\.json|MSn_precursor_mzs)"), true)
        .or(lit(is_msn_export_filename(path)));
    let frame = frame
        .with_columns(conversions)
        .with_columns([
            original_ms2_provenance(col("mslevel")),
            when(
                col("spectype")
                    .is_null()
                    .and(col("mslevel").is_null().or(col("mslevel").eq(lit(2i64))))
                    .and(ambiguous_msn_source),
            )
            .then(lit("UNKNOWN_MSN_EXPORT"))
            .otherwise(col("spectype"))
            .alias("spectype"),
        ])
        .drop(cols([
            "raw",
            "_pepmass",
            "ion_mode_full",
            "_ion_mode_short",
            "_precursor_mz_raw",
            "_msn_precursor_mzs_raw",
            "_compound_name",
            "_name",
            "_title",
        ]));
    Ok(frame)
}

const MGF_KEYS: &[(&str, &str)] = &[
    ("COMPOUND_NAME", "name"),
    ("NAME", "name"),
    ("TITLE", "title"),
    ("EXACTMASS", "exact_mass"),
    ("EXACT_MASS", "exact_mass"),
    ("FORMULA", "molecular_formula"),
    ("MOLECULAR_FORMULA", "molecular_formula"),
    ("INCHI", "inchi"),
    ("INCHIAUX", "inchikey"),
    ("INCHIKEY", "inchikey"),
    ("SMILES", "smiles"),
    ("MSLEVEL", "mslevel"),
    ("MS_LEVEL", "mslevel"),
    ("ADDUCT", "precursor_type"),
    ("PRECURSOR_TYPE", "precursor_type"),
    ("PEPMASS", "precursor_mz"),
    ("PRECURSOR_MZ", "precursor_mz"),
    ("IONMODE", "ion_mode"),
    ("ION_MODE", "ion_mode"),
    ("INSTRUMENT_TYPE", "instrument_type"),
    ("SOURCE_INSTRUMENT", "instrument"),
    ("ION_SOURCE", "ionization"),
    ("RTINSECONDS", "rt_seconds"),
    ("RT_SECONDS", "rt_seconds"),
    ("CHARGE", "charge"),
    ("FEATURE_ID", "feature_id"),
    ("DESCRIPTION", "description"),
    ("FEATURE_MS1_HEIGHT", "feature_ms1_height"),
    ("SPECTYPE", "spectype"),
    ("SPEC_TYPE", "spectype"),
    ("FRAGMENTATION_METHOD", "fragmentation_method"),
    ("ISOLATION_WINDOW", "isolation_window"),
    ("ACQUISITION", "acquisition"),
    ("IMS_TYPE", "ims_type"),
    ("PI", "pi"),
    ("DATACOLLECTOR", "datacollector"),
    ("DATASET_ID", "dataset_id"),
    ("USI", "usi"),
    ("SCANS", "scans"),
    ("PRECURSOR_PURITY", "precursor_purity"),
    ("QUALITY_EXPLAINED_INTENSITY", "quality_explained_intensity"),
    ("QUALITY_EXPLAINED_SIGNALS", "quality_explained_signals"),
    ("Num peaks", "num_peaks"),
    ("NUM_PEAKS", "num_peaks"),
    ("COLLISION_ENERGY_1", "collision_energy_1"),
    ("COLLISION_ENERGY_2", "collision_energy_2"),
    ("COLLISION_ENERGY_3", "collision_energy_3"),
    ("NORMALIZED_COLLISION_ENERGY", "normalized_collision_energy"),
    (
        "NORMALIZED_COLLISION_ENERGY_1",
        "normalized_collision_energy_1",
    ),
    (
        "NORMALIZED_COLLISION_ENERGY_2",
        "normalized_collision_energy_2",
    ),
    (
        "NORMALIZED_COLLISION_ENERGY_3",
        "normalized_collision_energy_3",
    ),
];

#[cfg(feature = "python")]
#[pyfunction]
fn native_parse_mgf(py: Python<'_>, path: &str, includes_msn: bool) -> PyResult<PyLazyFrame> {
    let contents = read_text(py, path)?;
    if !contents.contains("BEGIN IONS") || !contents.contains("END IONS") {
        let exception = py
            .import("polars.exceptions")?
            .getattr("InvalidOperationError")?
            .call1(("expected String type, got: null",))?;
        return Err(PyErr::from_value(exception));
    }
    match parse_mgf_contents(path, includes_msn, &contents) {
        Ok(frame) => Ok(PyLazyFrame(frame)),
        Err(PolarsError::InvalidOperation(_)) => {
            let exception = py
                .import("polars.exceptions")?
                .getattr("InvalidOperationError")?
                .call1(("expected String type, got: null",))?;
            Err(PyErr::from_value(exception))
        }
        Err(error) => Err(pyo3::exceptions::PyValueError::new_err(error.to_string())),
    }
}

pub fn parse_mgf(path: &str, includes_msn: bool) -> PolarsResult<LazyFrame> {
    let contents = read_native_text(path)?;
    parse_mgf_contents(path, includes_msn, &contents)
}

fn parse_mgf_contents(path: &str, includes_msn: bool, contents: &str) -> PolarsResult<LazyFrame> {
    let includes_msn = includes_msn
        || regex::Regex::new(r"(?mi)^[ \t]*MSn_precursor_mzs[ \t]*=")
            .unwrap()
            .is_match(&contents);
    let entry_pattern = regex::Regex::new(r"(?s)BEGIN IONS(.*?)END IONS").unwrap();
    let entries: Vec<&str> = entry_pattern
        .captures_iter(&contents)
        .map(|capture| capture.get(1).unwrap().as_str())
        .collect();
    if entries.is_empty() {
        return Err(PolarsError::InvalidOperation(
            "expected String type, got: null".into(),
        ));
    }
    let mut groups: Vec<(&str, Vec<&str>)> = Vec::new();
    for &(key, name) in MGF_KEYS {
        if let Some((_, keys)) = groups.iter_mut().find(|(existing, _)| *existing == name) {
            keys.push(key);
        } else {
            groups.push((name, vec![key]));
        }
    }
    for (name, keys) in &groups {
        for first in 0..keys.len() {
            for second in first + 1..keys.len() {
                let a = regex::Regex::new(&format!(r"(?mi)^{}=(.+)$", keys[first])).unwrap();
                let b = regex::Regex::new(&format!(r"(?mi)^{}=(.+)$", keys[second])).unwrap();
                let mut count = 0;
                let mut example = ("", "");
                for entry in &entries {
                    if let (Some(left), Some(right)) = (a.captures(entry), b.captures(entry)) {
                        let values = (
                            left.get(1).unwrap().as_str(),
                            right.get(1).unwrap().as_str(),
                        );
                        if values.0 != values.1 {
                            if count == 0 {
                                example = values;
                            }
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    return Err(PolarsError::ComputeError(format!(
                        "Mismatch in file {path}: keys '{}' and '{}' both map to '{}' but have different values in {count} entries. Example mismatch: '{}'='{}', '{}'='{}'",
                        keys[first],
                        keys[second],
                        name,
                        keys[first],
                        example.0,
                        keys[second],
                        example.1
                    ).into()));
                }
            }
        }
    }
    let frame = df!("entry" => entries)?.lazy();
    let mut raw: Vec<Expr> = MGF_KEYS
        .iter()
        .map(|(key, _)| {
            col("entry")
                .str()
                .extract(lit(format!(r"(?mi)^{}=(.+)$", key)), 1)
                .alias(&format!("raw_{key}"))
        })
        .collect();
    raw.push(col("entry").str().extract(lit(r"(?mi)^\s*(?:energ(?:y|ies)[^=\n]*|(?:[^M\n]|M[^S\n]|MS[^n\n]|MSn[^_\-\n])[^=\n]*energ(?:y|ies))[^=\n]*=(.+)$"), 1).alias("collision_energy_raw"));
    let frame = frame.with_columns(raw);
    let unified: Vec<Expr> = groups
        .iter()
        .map(|(name, keys)| {
            coalesce(
                &keys
                    .iter()
                    .map(|key| col(format!("raw_{key}")))
                    .collect::<Vec<_>>(),
            )
            .alias(*name)
        })
        .collect();
    let raw_names: Vec<String> = MGF_KEYS
        .iter()
        .map(|(key, _)| format!("raw_{key}"))
        .collect();
    let frame = frame
        .with_columns(unified)
        .drop(cols(raw_names))
        .with_columns([col("name").fill_null(col("title"))])
        .drop(cols(["title"]));
    let mut fields = Vec::new();
    if includes_msn {
        for key in [
            "MSn_collision_energies",
            "MSn_precursor_mzs",
            "MSn_fragmentation_methods",
            "MSn_isolation_windows",
        ] {
            fields.push(
                col("entry")
                    .str()
                    .extract(lit(format!(r"(?mi)^[ \t]*{}[ \t]*=(.+)$", key)), 1)
                    .alias(&key.to_lowercase()),
            );
        }
    }
    fields.push(
        col("entry")
            .str()
            .extract_all(lit(r"(?m)^[ \t]*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[ \t]+[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[ \t]*\r?$"))
            .alias("mz_int_pairs"),
    );
    let frame = frame
        .with_columns(fields)
        .with_columns([
            original_ms2_provenance(
                col("mslevel")
                    .str()
                    .extract(lit(r"(?i)^(?:MS?)?(\d+)$"), 1)
                    .cast(DataType::Int64),
            ),
            when(
                col("spectype")
                    .is_null()
                    .and(
                        col("mslevel")
                            .is_null()
                            .or(col("mslevel").str().contains(lit(r"(?i)^(?:MS?)?2$"), true)),
                    )
                    .and(
                        col("entry")
                            .str()
                            .contains(
                                lit(r"(?i)(?:SOURCE[ \t]*=[ \t]*MSnLib|MSn_precursor_mzs[ \t]*=)"),
                                true,
                            )
                            .or(lit(is_msn_export_filename(path))),
                    ),
            )
            .then(lit("UNKNOWN_MSN_EXPORT"))
            .otherwise(col("spectype"))
            .alias("spectype"),
        ])
        .drop(cols(["entry"]));
    let lower = col("ion_mode").str().to_lowercase();
    let mut conversions = vec![
        col("spectype").fill_null(lit("SINGLE_BEST_SCAN")),
        col("charge").alias("msn_raw_charge"),
        col("precursor_mz")
            .str()
            .strip_chars(lit(" \t"))
            .str()
            .replace(
                lit(r"[ \t]+[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[ \t]*$"),
                lit(""),
                false,
            )
            .alias("precursor_mz"),
        col("charge")
            .str()
            .strip_chars(lit(" \t"))
            .str()
            .replace(lit(r"^(\d+)\+$"), lit("${1}"), false)
            .str()
            .replace(lit(r"^(\d+)-$"), lit("-${1}"), false)
            .alias("charge"),
        when(lower.clone().eq(lit("positive")))
            .then(lit("P"))
            .when(lower.clone().eq(lit("negative")))
            .then(lit("N"))
            .otherwise(lower)
            .alias("ion_mode"),
        col("mslevel")
            .str()
            .extract(lit(r"(?i)MS?(\d+)"), 1)
            .fill_null(col("mslevel"))
            .alias("mslevel"),
    ];
    let frame = frame.with_columns(conversions.clone());
    conversions.clear();
    for name in [
        "exact_mass",
        "rt_seconds",
        "precursor_mz",
        "feature_ms1_height",
        "isolation_window",
        "precursor_purity",
        "quality_explained_intensity",
        "quality_explained_signals",
        "collision_energy_1",
        "collision_energy_2",
        "collision_energy_3",
        "normalized_collision_energy",
        "normalized_collision_energy_1",
        "normalized_collision_energy_2",
        "normalized_collision_energy_3",
    ] {
        conversions.push(col(name).strict_cast(DataType::Float64));
    }
    for name in ["charge", "mslevel", "num_peaks"] {
        conversions.push(col(name).strict_cast(DataType::Int64));
    }
    let frame = frame.with_columns(conversions);
    let spectra: Vec<Expr> = [(0i64, "raw_spectrum_mz"), (1, "raw_spectrum_intensity")]
        .into_iter()
        .map(|(index, name)| {
            col("mz_int_pairs")
                .list()
                .eval(
                    element()
                        .str()
                        .strip_chars(lit(" \t\r"))
                        .str()
                        .replace_all(lit(r"[ \t]+"), lit(" "), false)
                        .str()
                        .split(lit(" "))
                        .list()
                        .get(lit(index), false)
                        .strict_cast(DataType::Float64),
                )
                .alias(name)
        })
        .collect();
    let mut frame = frame
        .with_columns(spectra)
        .drop(cols(["mz_int_pairs"]))
        .with_columns([col("usi")
            .str()
            .strip_chars(lit("[]"))
            .str()
            .split(lit(","))
            .alias("usi")])
        .with_columns([col("usi").list().len().alias("num_merged_spectra")])
        .with_columns([col("num_merged_spectra")
            .eq(lit(1))
            .alias("is_single_spectra")]);
    if includes_msn {
        for key in ["msn_precursor_mzs", "msn_isolation_windows"] {
            frame = frame.with_columns([when(col(key).is_not_null())
                .then(
                    col(key)
                        .str()
                        .strip_chars(lit("[]"))
                        .str()
                        .split(lit(","))
                        .list()
                        .eval(
                            element()
                                .str()
                                .strip_chars(lit(" "))
                                .strict_cast(DataType::Float64),
                        ),
                )
                .otherwise(lit(NULL))
                .alias(key)]);
        }
        frame = frame.with_columns([when(col("msn_fragmentation_methods").is_not_null())
            .then(
                col("msn_fragmentation_methods")
                    .str()
                    .strip_chars(lit("[]"))
                    .str()
                    .split(lit(","))
                    .list()
                    .eval(element().str().strip_chars(lit(" \t\"'"))),
            )
            .otherwise(lit(NULL))
            .alias("msn_fragmentation_methods")]);
        let energies = col("msn_collision_energies")
            .str()
            .strip_prefix(lit("["))
            .str()
            .strip_suffix(lit("]"))
            .str()
            .replace_all(lit("],"), lit("]|"), false)
            .str()
            .split(lit("|"))
            .list()
            .eval(
                element()
                    .str()
                    .strip_chars(lit(" \t"))
                    .str()
                    .strip_prefix(lit("["))
                    .str()
                    .strip_suffix(lit("]"))
                    .str()
                    .split(lit(","))
                    .list()
                    .eval(
                        element()
                            .str()
                            .strip_chars(lit(" "))
                            .cast(DataType::Float64),
                    ),
            );
        frame = frame.with_columns([when(col("msn_collision_energies").is_not_null())
            .then(energies)
            .otherwise(lit(NULL))
            .alias("msn_collision_energies")]);
        frame = frame.with_columns([when(col("msn_precursor_mzs").is_not_null())
            .then(col("msn_precursor_mzs").list().get(lit(-1i64), false))
            .otherwise(col("precursor_mz"))
            .alias("precursor_mz")]);
    }
    Ok(frame)
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_split_mspec_entries(contents: &str) -> Vec<String> {
    let splitter = regex::Regex::new(r"\n\s*\n").unwrap();
    let mut entries: Vec<String> = splitter.split(contents).map(str::to_owned).collect();
    if entries.last().is_some_and(String::is_empty) {
        entries.pop();
    }
    entries
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_read_all_ms2_files(
    py: Python<'_>,
    paths: Vec<String>,
) -> PyResult<pyo3_polars::PyDataFrame> {
    use pyo3::exceptions::PyValueError;
    let frames: Vec<DataFrame> = paths
        .into_iter()
        .map(|path| {
            native_parse_mgf(py, &path, false)?
                .0
                .collect()
                .map_err(|error| PyValueError::new_err(error.to_string()))
        })
        .collect::<PyResult<_>>()?;
    let mut frames = frames.into_iter();
    let mut result = frames
        .next()
        .ok_or_else(|| PyValueError::new_err("cannot concat empty list"))?;
    for frame in frames {
        result
            .vstack_mut(&frame)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
    }
    let result = result
        .lazy()
        .filter(col("is_single_spectra").and(col("mslevel").eq(lit(2i64))))
        .collect()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(pyo3_polars::PyDataFrame(result))
}
