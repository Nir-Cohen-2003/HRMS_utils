from pathlib import Path
import os
import shutil
import subprocess
import tempfile


host_prefix = Path(os.environ["PREFIX"])
host_python = host_prefix / ("python.exe" if os.name == "nt" else "bin/python")
source_directory = Path(os.environ["SRC_DIR"]) / "HRMS_utils" / "src"
# Rattler stages source separately from the checkout; discard ignored local caches.
for cache in source_directory.rglob("__pycache__"):
    shutil.rmtree(cache)
for bytecode in source_directory.rglob("*.pyc"):
    bytecode.unlink()
environment = os.environ.copy()
if os.name == "nt":
    environment["RUSTC_WRAPPER"] = ""
    drive = Path(Path(tempfile.gettempdir()).anchor)
    environment.setdefault("CARGO_HOME", str(drive / "hrms-cargo"))
    environment.setdefault("CARGO_TARGET_DIR", str(drive / "hrms-target"))
    environment.setdefault("CARGO_BUILD_JOBS", "2")
else:
    environment.setdefault("RUSTC_WRAPPER", "sccache")
with tempfile.TemporaryDirectory(prefix="hrms-wheels-") as temporary_directory:
    wheel_directory = Path(temporary_directory)
    subprocess.run(
        [str(host_python), "-m", "build", str(source_directory), "--wheel", "--outdir", str(wheel_directory), "--no-isolation", "--skip-dependency-check"],
        check=True,
        env=environment,
    )
    wheels = list(wheel_directory.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected exactly one wheel, found {wheels}")
    subprocess.run(
        [str(host_python), "-m", "pip", "install", str(wheels[0]), "--no-deps", "--no-build-isolation"],
        check=True,
        env=environment,
    )
    artifact_directory = Path(os.environ.get("WHEEL_OUTPUT_DIR", str(Path(os.environ["RECIPE_DIR"]).parent / "dist")))
    artifact_directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wheels[0], artifact_directory / wheels[0].name)
