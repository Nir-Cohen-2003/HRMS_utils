# HRMS Utils

Polars-based utilities for high-resolution mass spectrometry data.

## Prepare a spectral library

The Rust spectral library preparation CLI accepts an MSP, MSPEC, or MGF file,
or a directory of raw spectra. It can also read prepared Parquet input with
`--prepared-library`.

Run the CLI from the repository root using Pixi. This command annotates, filters,
and deduplicates the input and writes a Parquet file.

```bash
pixi run -e testing hrms-build-spectral-library library.msp \
  --output library.parquet
```

Optionally recover MS2 spectra from in-source fragments and MS3+ spectra, using
one or two bond cuts per step (default one). The optional structure list can be
CSV or Parquet and contain `InChIKey` or `base_inchikey` and `SMILES` or `InChI`.
Recovery assigns a structure only when its candidates resolve to one distinct
base InChIKey, the first 14 characters of an InChIKey.

```bash
pixi run -e testing hrms-build-spectral-library spectra \
  --structure-list structures.csv --recover-ms2 --max-cleavages 2 \
  --compare-ms2 --output expanded.parquet
```

Comparison is off by default. `--compare-ms2` searches genuine MS2 spectra
prepared in the same run. Use `--reference reference.parquet` for a separate
reference library instead. The output identifies recovered spectra with
`is_recovered_ms2` and writes recovery details to `expanded.recovery.json`.
Run `pixi run -e testing hrms-build-spectral-library --help` for all options.

## User workflows

- [mzML → MS-DIAL → formula annotation](docs/tutorials/01-msdial-chromatogram-annotation.md)
- [Calibrate isotopic parameters](docs/how-to/calibrate-isotopic-parameters.md)
- [Canonical data structures and output schema](docs/reference/data-structures.md)

MS-DIAL is an external executable. Download it from the [official releases](https://github.com/systemsomicslab/MsdialWorkbench/releases)
and follow the documented MS-DIAL 5 metadata-CSV workflow before parsing its
compatible tabular output with HRMS Utils.
