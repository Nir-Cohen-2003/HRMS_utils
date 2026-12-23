use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::PyLazyFrame;
use std::path::Path;

pub fn enrich_with_pubchem(
    frame: LazyFrame,
    path: &Path,
    fill_missing_only: bool,
) -> PolarsResult<LazyFrame> {
    let pubchem = LazyFrame::scan_parquet(
        PlRefPath::try_from_path(path)?,
        ScanArgsParquet {
            low_memory: true,
            ..Default::default()
        },
    )?
    .select([
        col("CID").alias("cid"),
        col("InChIKey").alias("inchikey_pubchem"),
        col("SMILES").alias("smiles_pubchem"),
        col("InChI").alias("inchi_pubchem"),
    ])
    .with_column(
        col("inchikey_pubchem")
            .str()
            .split(lit("-"))
            .list()
            .get(lit(0), false)
            .alias("base_inchikey"),
    )
    .unique(Some(cols(["base_inchikey"])), UniqueKeepStrategy::Any);
    let frame = frame.with_row_index("_enrich_idx", None);
    let enrich = if fill_missing_only {
        frame
            .clone()
            .filter(col("smiles").is_null().and(col("inchi").is_null()))
    } else {
        frame.clone()
    };
    let enriched = enrich
        .select([
            col("_enrich_idx"),
            col("base_inchikey"),
            col("smiles"),
            col("inchi"),
            col("inchikey"),
        ])
        .filter(
            col("base_inchikey")
                .is_not_null()
                .and(col("base_inchikey").neq(lit(""))),
        )
        .join(
            pubchem,
            [col("base_inchikey")],
            [col("base_inchikey")],
            JoinArgs {
                maintain_order: MaintainOrderJoin::Left,
                ..JoinArgs::new(JoinType::Left)
            },
        )?
        .with_columns([
            coalesce(&[col("smiles_pubchem"), col("smiles")]).alias("smiles_enriched"),
            coalesce(&[col("inchi_pubchem"), col("inchi")]).alias("inchi_enriched"),
            coalesce(&[col("inchikey_pubchem"), col("inchikey")]).alias("inchikey_enriched"),
        ])
        .select([
            col("_enrich_idx"),
            col("smiles_enriched"),
            col("inchi_enriched"),
            col("inchikey_enriched"),
        ]);
    Ok(frame
        .join(
            enriched,
            [col("_enrich_idx")],
            [col("_enrich_idx")],
            JoinArgs {
                maintain_order: MaintainOrderJoin::Left,
                ..JoinArgs::new(JoinType::Left)
            },
        )?
        .with_columns([
            coalesce(&[col("smiles_enriched"), col("smiles")]).alias("smiles"),
            coalesce(&[col("inchi_enriched"), col("inchi")]).alias("inchi"),
            coalesce(&[col("inchikey_enriched"), col("inchikey")]).alias("inchikey"),
        ])
        .drop(cols([
            "_enrich_idx",
            "smiles_enriched",
            "inchi_enriched",
            "inchikey_enriched",
        ])))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn native_enrich_with_pubchem(
    frame: PyLazyFrame,
    path: &str,
    fill_missing_only: bool,
) -> PyResult<PyLazyFrame> {
    Ok(PyLazyFrame(
        enrich_with_pubchem(frame.0, Path::new(path), fill_missing_only)
            .map_err(super::py_error)?,
    ))
}
