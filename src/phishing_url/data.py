"""Download and load PhiUSIIL.

Throughout this package the target is ``y = 1`` for phishing. The raw file uses the
opposite convention (``label = 1`` means legitimate).

    python -m phishing_url.data      # downloads the CSV into data/
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .features import canonical_host, registered_domain

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
RESULTS = ROOT / "results"
DATA_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
N_ROWS = 235_795
SEED = 42


def download(path: Path = CSV_PATH) -> Path:
    if path.exists():
        print(f"Already there: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATA_URL} (15 MB)")
    with urllib.request.urlopen(DATA_URL, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    path.write_bytes(archive.read(path.name))
    print(f"Saved {path}")
    return path


def load_raw(path: Path = CSV_PATH) -> pd.DataFrame:
    """All rows and columns, plus ``y`` (1 = phishing)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m phishing_url.data")
    df = pd.read_csv(path, encoding="utf-8-sig").drop(columns="FILENAME", errors="ignore")
    if len(df) != N_ROWS:
        # A half-uploaded CSV parses without complaint and silently changes every score.
        raise ValueError(f"Expected {N_ROWS:,} rows, found {len(df):,}. Is the file truncated?")
    df["y"] = 1 - df["label"].astype(int)
    return df


def host_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per hostname (no scheme, ``www.``, path or query), with its registered domain.

    Hostnames that occur under both labels are dropped: they are shared services such as
    docs.google.com, where the hostname alone cannot decide.
    """
    table = pd.DataFrame({"host": [canonical_host(u) for u in df["URL"]], "y": df["y"].to_numpy()})
    ambiguous = table.groupby("host")["y"].transform("nunique") > 1
    table = table[~ambiguous].drop_duplicates("host").reset_index(drop=True)
    table["domain"] = [registered_domain(h) for h in table["host"]]
    return table


def grouped_split(table: pd.DataFrame):
    """80/20 split in which no registered domain appears on both sides."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return next(splitter.split(table["host"], table["y"], table["domain"]))


if __name__ == "__main__":
    download()
