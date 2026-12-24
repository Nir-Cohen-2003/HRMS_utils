use cosmolkit::Molecule;
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::PyLazyFrame;
use rayon::prelude::*;
use std::path::Path;

pub(super) fn scan_structure_list(path: &Path) -> PolarsResult<LazyFrame> {
    let source = PlRefPath::try_from_path(path)?;
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    let mut scan = if extension.eq_ignore_ascii_case("parquet") {
        LazyFrame::scan_parquet(
            source,
            ScanArgsParquet {
                low_memory: true,
                ..Default::default()
            },
        )?
    } else if extension.eq_ignore_ascii_case("csv") {
        LazyCsvReader::new(source)
            .with_infer_schema_length(Some(0))
            .finish()?
    } else {
        polars_bail!(ComputeError: "{}: expected a CSV or Parquet structure list", path.display());
    };
    let schema = scan
        .collect_schema()
        .map_err(|error| polars_err!(ComputeError: "{}: {}", path.display(), error))?;
    let find = |names: &[&str]| -> PolarsResult<Option<String>> {
        let matches: Vec<_> = schema
            .iter_names()
            .filter(|name| {
                names
                    .iter()
                    .any(|candidate| name.as_str().eq_ignore_ascii_case(candidate))
            })
            .map(|name| name.to_string())
            .collect();
        polars_ensure!(matches.len() <= 1, ComputeError: "{}: duplicate structure columns: {:?}", path.display(), matches);
        Ok(matches.into_iter().next())
    };
    let key = find(&["inchikey"])?;
    let base_key = find(&["base_inchikey"])?;
    polars_ensure!(key.is_some() || base_key.is_some(), ComputeError: "{}: expected InChIKey or base_inchikey column", path.display());
    let smiles = find(&["smiles"])?.or(find(&["canonicalsmiles"])?);
    let inchi = find(&["inchi"])?;
    polars_ensure!(smiles.is_some() || inchi.is_some(), ComputeError: "{}: expected SMILES or InChI column", path.display());
    let normalized = |name: Option<String>, alias: &str| {
        let value = name.map_or_else(
            || lit(NULL).cast(DataType::String),
            |name| {
                col(&name)
                    .cast(DataType::String)
                    .str()
                    .strip_chars(lit(" \t\r\n"))
            },
        );
        when(value.clone().eq(lit("")))
            .then(lit(NULL).cast(DataType::String))
            .otherwise(value)
            .alias(alias)
    };
    Ok(scan
        .select([
            coalesce(&[
                normalized(key, "full_key"),
                normalized(base_key, "base_key"),
            ])
            .alias("structure_inchikey"),
            normalized(smiles, "structure_smiles"),
            normalized(inchi, "structure_inchi"),
        ])
        .filter(
            col("structure_inchikey").is_not_null().and(
                col("structure_smiles")
                    .is_not_null()
                    .or(col("structure_inchi").is_not_null()),
            ),
        ))
}

pub(super) fn fill_structure_smiles(mut frame: DataFrame) -> PolarsResult<DataFrame> {
    let smiles = frame.column("structure_smiles")?.str()?;
    let inchi = frame.column("structure_inchi")?.str()?;
    let inputs: Vec<Option<String>> = smiles
        .iter()
        .zip(inchi.iter())
        .map(|(smiles, inchi)| {
            if smiles.is_none() {
                inchi.map(str::to_owned)
            } else {
                None
            }
        })
        .collect();
    let converted: Vec<Option<String>> = inputs
        .par_iter()
        .map(|input| {
            let molecule = Molecule::from_inchi(input.as_deref()?).ok()?;
            let tautomer = molecule.canonical_tautomer().ok();
            let original_key = molecule.to_inchi_key().ok();
            let chosen = tautomer
                .as_ref()
                .filter(|candidate| {
                    original_key
                        .as_deref()
                        .and_then(|key| key.get(..14))
                        .zip(
                            candidate
                                .to_inchi_key()
                                .ok()
                                .as_deref()
                                .and_then(|key| key.get(..14)),
                        )
                        .is_some_and(|(original, selected)| original == selected)
                })
                .unwrap_or(&molecule);
            String::from_utf8(chosen.to_smiles().ok()?.into_bytes()).ok()
        })
        .collect();
    let values: Vec<Option<String>> = smiles
        .iter()
        .zip(converted)
        .map(|(smiles, converted)| smiles.map(str::to_owned).or(converted))
        .collect();
    frame.with_column(Series::new("structure_smiles".into(), values).into())?;
    Ok(frame)
}

pub fn enrich_with_structure_list(
    frame: LazyFrame,
    path: &Path,
    enrich_all_structures: bool,
) -> PolarsResult<LazyFrame> {
    let frame = frame.with_row_index("_enrich_idx", None);
    let enrich = if enrich_all_structures {
        frame.clone()
    } else {
        frame
            .clone()
            .filter(col("smiles").is_null().and(col("inchi").is_null()))
    };
    let enrich = enrich
        .select([col("_enrich_idx"), col("base_inchikey")])
        .filter(
            col("base_inchikey")
                .is_not_null()
                .and(col("base_inchikey").neq(lit(""))),
        );
    let structures = scan_structure_list(path)?
        .with_column(
            col("structure_inchikey")
                .str()
                .split(lit("-"))
                .list()
                .get(lit(0), false)
                .alias("base_inchikey"),
        )
        .join(
            enrich.clone().select([col("base_inchikey")]),
            [col("base_inchikey")],
            [col("base_inchikey")],
            JoinArgs::new(JoinType::Semi),
        )?
        .collect()?;
    let structures = fill_structure_smiles(structures)?
        .lazy()
        .filter(col("structure_smiles").is_not_null())
        .unique_stable(Some(cols(["base_inchikey"])), UniqueKeepStrategy::First);
    let joined = enrich
        .join(
            structures,
            [col("base_inchikey")],
            [col("base_inchikey")],
            JoinArgs {
                maintain_order: MaintainOrderJoin::Left,
                ..JoinArgs::new(JoinType::Left)
            },
        )?
        .drop(cols(["base_inchikey"]));
    let matched = col("structure_smiles").is_not_null();
    Ok(frame
        .join(
            joined,
            [col("_enrich_idx")],
            [col("_enrich_idx")],
            JoinArgs {
                maintain_order: MaintainOrderJoin::Left,
                ..JoinArgs::new(JoinType::Left)
            },
        )?
        .with_columns([
            when(matched.clone())
                .then(col("structure_smiles"))
                .otherwise(col("smiles"))
                .alias("smiles"),
            when(matched.clone())
                .then(col("structure_inchi"))
                .otherwise(col("inchi"))
                .alias("inchi"),
            when(matched.and(col("structure_inchikey").str().len_chars().gt(lit(14))))
                .then(col("structure_inchikey"))
                .otherwise(col("inchikey"))
                .alias("inchikey"),
        ])
        .drop(cols([
            "_enrich_idx",
            "structure_smiles",
            "structure_inchi",
            "structure_inchikey",
        ])))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn native_enrich_with_structure_list(
    frame: PyLazyFrame,
    path: &str,
    enrich_all_structures: bool,
) -> PyResult<PyLazyFrame> {
    Ok(PyLazyFrame(
        enrich_with_structure_list(frame.0, Path::new(path), enrich_all_structures)
            .map_err(super::py_error)?,
    ))
}
