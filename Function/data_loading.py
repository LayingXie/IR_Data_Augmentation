"""Locate authorized input files and create an isolated private run directory."""
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "Function"
PROJECT = Path(os.environ.get("CSBJ_DATA_DIR", ROOT / "Data")).expanduser().resolve()
if not os.environ.get("CSBJ_RUN_DIR"):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    os.environ["CSBJ_RUN_DIR"] = str(ROOT / ".private_runs" / stamp)
OUTPUT = Path(os.environ["CSBJ_RUN_DIR"]).resolve()
AUDIT = OUTPUT / "audit"
AUDIT.mkdir(parents=True, exist_ok=True)


def sha(path):
    """Return the SHA-256 digest of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    """Write JSON atomically inside the private run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n")
    pending.replace(path)


def sub(name):
    directory = OUTPUT / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def verify_inputs():
    """Check authorized input paths without printing patient-level records."""
    required = ("spectra1.pkl", "spectra_raw1.pkl", "data.xlsx",
                "data/raw_data/immune_meta_data.xlsx", "data/preprocessed_data")
    absent = [name for name in required if not (PROJECT / name).exists()]
    raw = PROJECT / "data/raw_data"
    pixel_files = sum(1 for p in raw.glob("*.csv") if not p.name.startswith("."))
    if absent or pixel_files != 31:
        raise FileNotFoundError(f"Authorized inputs missing or incomplete. Missing: {absent}. Pixel exports: {pixel_files}/31.")
    return {"pixel_export_files": pixel_files, "authorized_data_available": True}
