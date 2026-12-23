use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;

use super::workflow::{PreparationOptions, RecoveryOptions, prepare};

const HELP: &str = "\
Process spectral libraries into a Parquet file.

Usage: hrms-build-spectral-library <input_path> [OPTIONS]

  input_path                              Raw library file or directory; in prepared mode, a Parquet file or quoted glob
  -h, --help                              Show this help
      --output PATH                       Output Parquet path (default: derived from input)
  -p, --pubchem PATH                      Parquet with PubChem data for enrichment
  -r, --raw-fragment-tolerance-ppm FLOAT  Raw fragment tolerance (default: 10)
  -n, --normalized-fragment-tolerance-ppm FLOAT  Normalized fragment tolerance (default: 5)
  -m, --molecular-ion-tolerance-ppm FLOAT Molecular ion and recovery mass tolerance (default: 5)
  -t, --ms2-tolerance-ppm FLOAT           Validation and prepared-library deduplication tolerance (default: 5)
  -d, --dedup-threshold FLOAT             Deduplication threshold (default: 0.99)
  -e, --min-explained-intensity FLOAT     Minimum explained intensity (default: 0.95)
      --no-deduplicate                    Skip pairwise spectrum deduplication
      --prepared-library                  Use prepared Parquet input for deduplication or recovery
      --no-clean-identifiers              Skip molecular identifier standardization
      --pubchem-enrich-all                Enrich all rows (default: fill missing structures)
  -l, --log-file PATH                     Log path (default: output with .log extension)
      --include-msn                       Include MSn spectra from MGF files
  -b, --batch-size INTEGER                Rows per batch (default: 500000)
      --recover-ms2                       Recover MS2 from in-source losses and MS3+ (off by default)
      --max-cleavages {1,2}               Maximum cleavages per event (default: 1; requires --recover-ms2)
      --compare-ms2                       Compare recovered spectra with current-run references (requires --recover-ms2)
      --reference PATH                    Prepared Parquet or raw file/directory for comparison; enables comparison and requires recovery
      --recovery-report PATH              Recovery JSON report (default: output stem plus .recovery.json; requires recovery)
      --structures PATH                   Additional structure Parquet; repeatable, requires recovery
";

fn absolute(path: &Path) -> Result<PathBuf, String> {
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| error.to_string())?
            .join(path)
    };
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => (),
            Component::ParentDir => {
                normalized.pop();
            }
            _ => normalized.push(component.as_os_str()),
        }
    }
    // Resolve existing ancestors too, so generated paths cannot alias inputs through symlinks.
    let mut ancestor = normalized.as_path();
    let mut missing = Vec::new();
    while !ancestor.exists() {
        let name = ancestor
            .file_name()
            .ok_or_else(|| format!("Invalid path: {}", normalized.display()))?;
        missing.push(name.to_os_string());
        ancestor = ancestor
            .parent()
            .ok_or_else(|| format!("Invalid path: {}", normalized.display()))?;
    }
    let mut resolved = ancestor
        .canonicalize()
        .map_err(|error| format!("{}: {error}", ancestor.display()))?;
    for name in missing.iter().rev() {
        resolved.push(name);
    }
    Ok(resolved)
}

fn path_value(value: &str) -> Result<PathBuf, String> {
    absolute(Path::new(value))
}
fn parse_number<T: std::str::FromStr>(option: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("Invalid value for {option}: {value}"))
}
fn with_stem_suffix(path: &Path, suffix: &str) -> Result<PathBuf, String> {
    let stem = path
        .file_stem()
        .ok_or_else(|| format!("Invalid output path: {}", path.display()))?;
    let mut name = stem.to_os_string();
    name.push(suffix);
    Ok(path.with_file_name(name))
}
fn common_parent(files: &[PathBuf]) -> Result<PathBuf, String> {
    let mut parent = files[0]
        .parent()
        .ok_or_else(|| "Input has no parent directory".to_string())?
        .to_path_buf();
    while files.iter().any(|file| !file.starts_with(&parent)) {
        if !parent.pop() {
            return Err("Inputs have no common parent directory".into());
        }
    }
    Ok(parent)
}

pub fn run(arguments: impl IntoIterator<Item = String>) -> Result<(), String> {
    let mut input = None;
    let mut output = None;
    let mut pubchem = None;
    let mut raw_ppm = 10.0;
    let mut normalized_ppm = 5.0;
    let mut molecular_ppm = 5.0;
    let mut ms2_ppm = 5.0;
    let mut threshold = 0.99;
    let mut minimum = 0.95;
    let mut deduplicate = true;
    let mut prepared = false;
    let mut clean = true;
    let mut fill_missing = true;
    let mut log_file = None;
    let mut includes_msn = false;
    let mut batch_size = 500_000usize;
    let mut recover = false;
    let mut max_cleavages = None;
    let mut compare = false;
    let mut reference = None;
    let mut report = None;
    let mut structures = Vec::new();
    let mut positional_only = false;
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        if !positional_only && argument == "--" {
            positional_only = true;
            continue;
        }
        if !positional_only && (argument == "--help" || argument == "-h") {
            print!("{HELP}");
            return Ok(());
        }
        let (option, inline) = if !positional_only && argument.starts_with('-') {
            argument
                .split_once('=')
                .map_or((argument.as_str(), None), |(key, value)| (key, Some(value)))
        } else {
            (argument.as_str(), None)
        };
        if !positional_only && option.starts_with('-') {
            let mut value = || -> Result<String, String> {
                inline
                    .map(str::to_owned)
                    .or_else(|| arguments.next())
                    .filter(|value| {
                        !value.is_empty() && (inline.is_some() || !value.starts_with('-'))
                    })
                    .ok_or_else(|| format!("{option} requires a value"))
            };
            match option {
                "--output" => output = Some(path_value(&value()?)?),
                "--pubchem" | "-p" => pubchem = Some(path_value(&value()?)?),
                "--raw-fragment-tolerance-ppm" | "-r" => raw_ppm = parse_number(option, &value()?)?,
                "--normalized-fragment-tolerance-ppm" | "-n" => {
                    normalized_ppm = parse_number(option, &value()?)?
                }
                "--molecular-ion-tolerance-ppm" | "-m" => {
                    molecular_ppm = parse_number(option, &value()?)?
                }
                "--ms2-tolerance-ppm" | "-t" => ms2_ppm = parse_number(option, &value()?)?,
                "--dedup-threshold" | "-d" => threshold = parse_number(option, &value()?)?,
                "--min-explained-intensity" | "-e" => minimum = parse_number(option, &value()?)?,
                "--log-file" | "-l" => log_file = Some(path_value(&value()?)?),
                "--batch-size" | "-b" => batch_size = parse_number(option, &value()?)?,
                "--max-cleavages" => max_cleavages = Some(parse_number::<u8>(option, &value()?)?),
                "--reference" => reference = Some(path_value(&value()?)?),
                "--recovery-report" => report = Some(path_value(&value()?)?),
                "--structures" => structures.push(path_value(&value()?)?),
                "--no-deduplicate"
                | "--prepared-library"
                | "--no-clean-identifiers"
                | "--pubchem-enrich-all"
                | "--include-msn"
                | "--recover-ms2"
                | "--compare-ms2" => {
                    if inline.is_some() {
                        return Err(format!("{option} does not accept a value"));
                    }
                    match option {
                        "--no-deduplicate" => deduplicate = false,
                        "--prepared-library" => prepared = true,
                        "--no-clean-identifiers" => clean = false,
                        "--pubchem-enrich-all" => fill_missing = false,
                        "--include-msn" => includes_msn = true,
                        "--recover-ms2" => recover = true,
                        "--compare-ms2" => compare = true,
                        _ => unreachable!(),
                    }
                }
                _ => return Err(format!("Unknown option: {option}")),
            }
        } else if input.replace(path_value(&argument)?).is_some() {
            return Err("Only one input path may be supplied".into());
        }
    }
    let input = input.ok_or_else(|| "Missing required input_path (see --help)".to_string())?;
    if prepared && !deduplicate && !recover {
        return Err("--prepared-library is incompatible with --no-deduplicate".into());
    }
    if !recover
        && (compare
            || reference.is_some()
            || report.is_some()
            || !structures.is_empty()
            || max_cleavages.is_some())
    {
        return Err("Recovery options require --recover-ms2".into());
    }
    if !matches!(max_cleavages.unwrap_or(1), 1 | 2) {
        return Err("--max-cleavages must be 1 or 2".into());
    }
    if batch_size == 0 {
        return Err("--batch-size must be greater than zero".into());
    }
    for path in pubchem
        .iter()
        .chain(reference.iter())
        .chain(structures.iter())
    {
        if !path.exists() {
            return Err(format!("Input path does not exist: {}", path.display()));
        }
    }
    let mut glob_pattern = None;
    let files = if prepared {
        if !input
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("parquet"))
        {
            return Err(format!(
                "--prepared-library requires a .parquet file or glob: {}",
                input.display()
            ));
        }
        let text = input
            .to_str()
            .ok_or_else(|| "Input path is not valid UTF-8".to_string())?;
        let is_glob = !input.is_file() && glob::Pattern::escape(text) != text;
        let mut files = if is_glob {
            let pattern = glob::Pattern::new(text).map_err(|error| error.to_string())?;
            let found = glob::glob(text)
                .map_err(|error| error.to_string())?
                .map(|entry| {
                    entry
                        .map_err(|error| error.to_string())
                        .and_then(|path| absolute(&path))
                })
                .collect::<Result<Vec<_>, _>>()?;
            glob_pattern = Some(pattern);
            found
        } else {
            vec![input.clone()]
        };
        if files.is_empty() {
            return Err(format!(
                "--prepared-library glob matched no files: {}",
                input.display()
            ));
        }
        for file in &files {
            if !file.is_file()
                || !file
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("parquet"))
            {
                return Err(format!(
                    "--prepared-library requires .parquet files: {}",
                    file.display()
                ));
            }
        }
        files.sort();
        files
    } else if input.is_file() {
        vec![input.clone()]
    } else if input.is_dir() {
        let mut files = std::fs::read_dir(&input)
            .map_err(|error| format!("{}: {error}", input.display()))?
            .map(|entry| {
                entry
                    .map(|entry| entry.path())
                    .map_err(|error| error.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        files.retain(|file| {
            file.is_file()
                && file.extension().is_some_and(|extension| {
                    matches!(
                        extension.to_str(),
                        Some("msp" | "mspec" | "mgf" | "MSP" | "MSPEC" | "MGF")
                    )
                })
        });
        files.sort();
        if files.is_empty() {
            return Err(format!(
                "No library files found in directory: {}",
                input.display()
            ));
        }
        files
    } else {
        return Err(format!("Input path does not exist: {}", input.display()));
    };
    if !prepared
        && files.iter().any(|file| {
            !file.extension().is_some_and(|extension| {
                matches!(
                    extension.to_str(),
                    Some("msp" | "mspec" | "mgf" | "MSP" | "MSPEC" | "MGF")
                )
            })
        })
    {
        return Err(format!("Unsupported library file: {}", input.display()));
    }
    let output = match output {
        Some(path) => path,
        None if prepared && glob_pattern.is_some() => {
            let parent = common_parent(&files)?;
            let name = parent
                .file_name()
                .ok_or_else(|| "Cannot derive output name from root directory".to_string())?
                .to_string_lossy();
            let suffix = if recover { "recovered" } else { "deduplicated" };
            parent.join(format!("{name}_{suffix}.parquet"))
        }
        None if prepared && recover => with_stem_suffix(&input, "_recovered.parquet")?,
        None if prepared => with_stem_suffix(&input, "_deduplicated.parquet")?,
        None if input.is_dir() => input.join(format!(
            "{}.parquet",
            input
                .file_name()
                .ok_or_else(|| "Cannot derive output name from root directory".to_string())?
                .to_string_lossy()
        )),
        None => input.with_extension("parquet"),
    };
    let log_file = log_file.unwrap_or_else(|| output.with_extension("log"));
    let changes = if prepared {
        None
    } else {
        Some(output.with_extension("inchikey_changes.csv"))
    };
    let report = if recover {
        Some(report.unwrap_or(with_stem_suffix(&output, ".recovery.json")?))
    } else {
        None
    };
    let mut protected: HashSet<PathBuf> = files
        .iter()
        .map(|file| absolute(file))
        .collect::<Result<_, _>>()?;
    for path in pubchem
        .iter()
        .chain(reference.iter())
        .chain(structures.iter())
    {
        protected.insert(absolute(path)?);
    }
    let mut generated = vec![output.clone(), log_file.clone()];
    generated.extend(changes.iter().cloned());
    generated.extend(report.iter().cloned());
    if prepared {
        for suffix in [
            ".candidate_pairs.parquet",
            ".duplicate_pairs.parquet",
            ".duplicate_indices.parquet",
        ] {
            generated.push(with_stem_suffix(&output, suffix)?);
        }
    }
    let mut seen = HashSet::new();
    for path in &generated {
        let resolved = absolute(path)?;
        if protected.contains(&resolved) {
            return Err(format!(
                "Generated path overlaps an input file: {}",
                path.display()
            ));
        }
        if !seen.insert(resolved.clone()) {
            return Err(format!("Generated paths overlap: {}", path.display()));
        }
        if glob_pattern
            .as_ref()
            .is_some_and(|pattern| pattern.matches_path(&resolved))
        {
            return Err(format!(
                "Generated path {} matches input glob {}; choose paths outside the glob",
                path.display(),
                input.display()
            ));
        }
    }
    let recovery = if recover {
        Some(RecoveryOptions {
            max_cleavages: max_cleavages.unwrap_or(1),
            compare_ms2: compare || reference.is_some(),
            reference,
            report_path: report,
            structures,
        })
    } else {
        None
    };
    let started = Instant::now();
    println!("Found {} file(s) to process", files.len());
    let result = prepare(PreparationOptions {
        files,
        output_path: output.clone(),
        prepared_library: prepared,
        raw_fragment_tolerance_ppm: raw_ppm,
        normalized_fragment_tolerance_ppm: normalized_ppm,
        molecular_ion_tolerance_ppm: molecular_ppm,
        ms2_tolerance_ppm: ms2_ppm,
        includes_msn: includes_msn || recover,
        pubchem_path: pubchem,
        pubchem_fill_missing_only: fill_missing,
        min_explained_intensity: Some(minimum),
        dedup_threshold: threshold,
        deduplicate,
        clean_identifiers: clean,
        inchikey_changes_path: changes,
        log_file: Some(log_file.clone()),
        recovery,
        batch_size,
    })
    .map_err(|error| error.to_string())?;
    println!(
        "Processed {} spectra in {:.2} seconds",
        result.spectra,
        started.elapsed().as_secs_f64()
    );
    println!("Unique compounds: {}", result.structures);
    println!("Success! Output written to {}", output.display());
    println!("Log written to {}", log_file.display());
    Ok(())
}

#[cfg(feature = "python")]
#[pyfunction]
fn native_build_spectral_library(py: Python<'_>, arguments: Vec<String>) -> PyResult<()> {
    py.detach(move || run(arguments))
        .map_err(PyValueError::new_err)
}

#[cfg(feature = "python")]
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(native_build_spectral_library, module)?)?;
    Ok(())
}
