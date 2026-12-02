from importlib import machinery, metadata
from pathlib import Path
import hashlib
import json
import sys

import hrms_utils
import hrms_utils._internal as native
import hrms_utils.cli.msdial_annotation
import hrms_utils.msdial_annotation
import polars
from hrms_utils.formats._smiles_formula import smiles_to_formula

archive = Path(sys.argv[1]).resolve()
expected_platform = sys.argv[2]
prefix = Path(sys.prefix).resolve()
records = list((prefix / "conda-meta").glob("hrms_utils-*.json"))
assert len(records) == 1, f"Expected one installed HRMS record, found {records}"
record = json.loads(records[0].read_text())
assert record["name"] == "hrms_utils" and record["version"] == "0.11.0", record
assert record["subdir"] == expected_platform and record["fn"] == archive.name, record
assert record["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest(), record
assert metadata.version("hrms_utils") == native.__version__ == "0.11.0"
assert polars.__version__ == "2.2.0"
for module in (hrms_utils, native):
    assert Path(module.__file__).resolve().is_relative_to(prefix), module.__file__
assert any(native.__file__.endswith(suffix) for suffix in machinery.EXTENSION_SUFFIXES), native.__file__
assert int(smiles_to_formula(["CCO"]).sum()) == 9
print(f"Validated {archive.name} in {prefix}: {hrms_utils.__file__}, {native.__file__}")
