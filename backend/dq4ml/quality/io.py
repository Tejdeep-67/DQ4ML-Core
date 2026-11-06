"""Read a table from disk for the CLI and the GitHub Action: CSV/TSV (encoding and delimiter
detected), JSON lines, Parquet (if pyarrow is installed)."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from ..csvio import detect_delimiter, detect_encoding
from .core import DQ4MLError


def load_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise DQ4MLError(f"file not found: {path}")
    suffix = p.suffix.lower()
    try:
        if suffix == ".parquet":
            return pd.read_parquet(p)
        if suffix in (".jsonl", ".ndjson"):
            return pd.read_json(p, lines=True)
        if suffix == ".json":
            return pd.read_json(p)
        data = p.read_bytes()
        if not data:
            raise DQ4MLError(f"file is empty: {path}")
        enc = detect_encoding(data)
        sample = data[: 64 * 1024].decode(enc, errors="replace")
        sep = "\t" if suffix == ".tsv" else detect_delimiter(sample)
        # pandas' default NA strings only; '?' and friends stay visible to the disguised_missing check
        return pd.read_csv(io.BytesIO(data), sep=sep, encoding=enc, low_memory=False, skipinitialspace=True)
    except DQ4MLError:
        raise
    except ImportError as exc:
        raise DQ4MLError(f"cannot read {p.name}: {exc}") from exc
    except Exception as exc:
        raise DQ4MLError(f"cannot read {p.name}: {type(exc).__name__}: {str(exc)[:200]}") from exc
