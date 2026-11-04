"""Safe CSV reading.

The uploaded bytes are never executed or evaluated; they are only parsed by
pandas' C parser. Encoding and delimiter are detected once at upload time and
stored, so the same bytes always parse into the same DataFrame.
"""
import csv
import io
import re

import pandas as pd

from .errors import DQError
from .limits import Limits, SERVER_LIMITS

ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
DELIMITERS = [",", ";", "\t", "|"]
NA_VALUES = ["", "NA", "N/A", "n/a", "na", "NaN", "nan", "NULL", "null", "None", "?", "-", "--"]


def detect_encoding(data: bytes) -> str:
    sample = data[: 1024 * 1024]
    for enc in ENCODINGS:
        try:
            sample.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def detect_delimiter(text_sample: str) -> str:
    lines = [ln for ln in text_sample.splitlines() if ln.strip()][:50]
    if not lines:
        return ","
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines), delimiters="".join(DELIMITERS))
        if dialect.delimiter in DELIMITERS:
            return dialect.delimiter
    except csv.Error:
        pass
    # fall back to the delimiter that gives the most consistent column count
    best, best_score = ",", -1
    for d in DELIMITERS:
        counts = [len(next(csv.reader([ln], delimiter=d))) for ln in lines]
        if counts[0] < 2:
            continue
        score = sum(1 for c in counts if c == counts[0])
        if score > best_score:
            best, best_score = d, score
    return best


def _clean_columns(cols):
    out, seen = [], {}
    for i, c in enumerate(cols):
        name = str(c).strip()
        name = re.sub(r"\s+", " ", name)
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{i + 1}"
        base = name
        k = seen.get(base, 0)
        while name in seen:
            k += 1
            name = f"{base}_{k}"
        seen[base] = k
        seen[name] = 0
        out.append(name)
    return out


def parse_csv(data: bytes, encoding: str, delimiter: str, limits: Limits = SERVER_LIMITS) -> pd.DataFrame:
    try:
        df = pd.read_csv(
            io.BytesIO(data),
            sep=delimiter,
            encoding=encoding,
            na_values=NA_VALUES,
            keep_default_na=True,
            skipinitialspace=True,
            low_memory=False,
            on_bad_lines="error",
            nrows=limits.max_rows + 1,
        )
    except pd.errors.EmptyDataError:
        raise DQError("The file is empty or has no header row.", code="empty_file")
    except pd.errors.ParserError as e:
        msg = str(e).split("\n")[0][:200]
        raise DQError(f"The CSV could not be parsed: {msg}", code="malformed_csv")
    except UnicodeDecodeError:
        raise DQError("The file's text encoding could not be read. Save it as UTF-8 and try again.", code="bad_encoding")
    except ValueError as e:
        raise DQError(f"The CSV could not be parsed: {str(e)[:200]}", code="malformed_csv")

    if len(df) > limits.max_rows:
        raise DQError(
            f"The dataset has more than {limits.max_rows:,} rows, which is above this engine's limit.",
            code="too_many_rows",
        )
    if df.shape[1] > limits.max_columns:
        raise DQError(f"The dataset has {df.shape[1]} columns; the limit is {limits.max_columns}.", code="too_many_columns")
    df.columns = _clean_columns(df.columns)
    # strip surrounding whitespace in text cells
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
            df[c] = df[c].replace({"": None})
    return df


def read_upload(data: bytes, filename: str, limits: Limits = SERVER_LIMITS):
    """Validate and parse uploaded bytes. Returns (df, info)."""
    if not filename or not filename.lower().endswith((".csv", ".txt", ".tsv")):
        raise DQError("Only CSV files (.csv, .tsv or .txt) can be uploaded.", code="bad_file_type")
    if len(data) == 0:
        raise DQError("The file is empty.", code="empty_file")
    if len(data) > limits.max_upload_bytes:
        mb = limits.max_upload_bytes / (1024 * 1024)
        raise DQError(f"The file is larger than {mb:.0f} MB.", code="file_too_large")
    if b"\x00" in data[:4096]:
        raise DQError("This looks like a binary file, not a CSV.", code="bad_file_type")

    encoding = detect_encoding(data)
    text_sample = data[: 64 * 1024].decode(encoding, errors="replace")
    delimiter = "\t" if filename.lower().endswith(".tsv") else detect_delimiter(text_sample)
    df = parse_csv(data, encoding, delimiter, limits)

    if df.shape[1] < 2:
        raise DQError(
            "The file needs at least two columns (one or more features and a target). "
            "If it does have more, the delimiter may be unusual.",
            code="too_few_columns",
        )
    if len(df) < 20:
        raise DQError("The dataset needs at least 20 data rows for a train/test experiment.", code="too_few_rows")
    if df.dropna(how="all").empty:
        raise DQError("Every cell in the file is empty.", code="empty_file")

    info = {"encoding": encoding, "delimiter": delimiter, "rows": int(len(df)), "columns": int(df.shape[1])}
    return df, info
