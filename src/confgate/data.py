"""Download, SHA-256 verify, and load UCI Default of Credit Card Clients (30,000 real records)."""

from __future__ import annotations

import hashlib
import urllib.request
import warnings
import zipfile
from pathlib import Path

import pandas as pd

UCI_CREDIT_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
EXPECTED_ZIP_SHA256 = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"
EXPECTED_XLS_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def xls_path_in(data_dir: Path | None = None) -> Path:
    base = Path(data_dir) if data_dir is not None else Path.cwd() / "data"
    return base / "default_of_credit_card_clients.xls"


def download_credit_default(data_dir: Path | None = None, force: bool = False) -> Path:
    """Download UCI Credit Default zip, verify SHA-256, and extract the XLS workbook."""
    base = Path(data_dir) if data_dir is not None else Path.cwd() / "data"
    base.mkdir(parents=True, exist_ok=True)
    target = xls_path_in(base)

    if target.exists() and not force:
        digest = sha256_file(target)
        if digest == EXPECTED_XLS_SHA256:
            return target
        raise ValueError(f"Checksum mismatch on {target}: got {digest}, expected {EXPECTED_XLS_SHA256}")

    # Check nested extraction if already downloaded
    nested = base / "raw" / "default of credit card clients.xls"
    if nested.exists() and not force and sha256_file(nested) == EXPECTED_XLS_SHA256:
        target.write_bytes(nested.read_bytes())
        return target

    zip_path = base / "default+of+credit+card+clients.zip"
    if not zip_path.exists() or force:
        urllib.request.urlretrieve(UCI_CREDIT_URL, zip_path)

    zip_sha = sha256_file(zip_path)
    if zip_sha != EXPECTED_ZIP_SHA256:
        raise ValueError(f"Zip checksum mismatch: got {zip_sha}, expected {EXPECTED_ZIP_SHA256}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        xls_bytes = zf.read("default of credit card clients.xls")
    target.write_bytes(xls_bytes)

    xls_sha = sha256_file(target)
    if xls_sha != EXPECTED_XLS_SHA256:
        raise ValueError(f"Extracted XLS checksum mismatch: got {xls_sha}, expected {EXPECTED_XLS_SHA256}")
    return target


def load_credit_default(xls_path: Path | None = None) -> pd.DataFrame:
    """Load the 30,000 real credit card records with clean target column."""
    path = Path(xls_path) if xls_path is not None else xls_path_in()
    if not path.exists():
        alt = path.parent / "raw" / "default of credit card clients.xls"
        if alt.exists():
            path = alt
        else:
            raise FileNotFoundError(f"Dataset not found at {path}. Run `confgate download` first.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = pd.read_excel(path, header=1, engine="xlrd")
    df = df.rename(columns={"default payment next month": "target"})
    df["target"] = df["target"].astype(int)
    return df
