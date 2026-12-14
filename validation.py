"""Read customer files in memory. Keep excluded records out of the pipeline."""
import csv
from dataclasses import dataclass
from io import BytesIO, TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.compose import ColumnTransformer


class InputError(ValueError):
    """Safe, user-facing validation message."""


@dataclass
class Dataset:
    preview: pd.DataFrame
    features: pd.DataFrame
    excluded: pd.DataFrame
    extras: list[str]
    generated_ids: bool
    corrected_records: int = 0


def read_table(name: str, content: bytes) -> pd.DataFrame:
    """Read the original header before any automatic renaming of duplicates."""
    suffix = Path(name).suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise InputError("Please choose a CSV or XLSX file.")
    if not content:
        raise InputError("The file is empty.")
    stream = BytesIO(content)
    try:
        if suffix == ".csv":
            rows = csv.reader(TextIOWrapper(stream, encoding="utf-8-sig", newline=""), strict=True)
            return _read_rows(rows)
        with ZipFile(stream) as archive:
            if sum(item.file_size for item in archive.infolist()) > 100_000_000:
                raise InputError("This workbook is too large. Export the customer sheet as CSV.")
        book = load_workbook(stream, read_only=True, data_only=True, keep_links=False)
        try:
            sheet = book.worksheets[0]
            if (sheet.max_column or 0) > 250 or (sheet.max_row or 0) > 100001:
                raise InputError("Use up to 100,000 customers and 250 columns per file.")
            return _read_rows(sheet.values)
        finally:
            book.close()
    except InputError:
        raise
    except Exception:
        raise InputError("Cannot read this file. Use UTF-8 comma-separated CSV or an unprotected XLSX with headers on the first sheet.") from None


def _read_rows(rows) -> pd.DataFrame:
    header = [str(x).strip() if x is not None else "" for x in next(rows, [])]
    if not header or not all(header):
        raise InputError("The file is empty or has blank column names.")
    if len(set(header)) != len(header):
        raise InputError("Duplicate column names found. Give each column a unique name.")
    records = []
    for row in rows:
        if len(header) > 250 or len(records) >= 100000:
            raise InputError("Use up to 100,000 customers and 250 columns per file.")
        if len(row) > len(header):
            raise InputError(f"Record {len(records)+1} has more values than column names.")
        records.append([str(x).strip() if x is not None else "" for x in row]
                       + [""] * (len(header) - len(row)))
    if not records:
        raise InputError("No customer records found. Add rows below the header.")
    return pd.DataFrame(records, columns=header)


def categories(pre: ColumnTransformer) -> dict[str, list[str]]:
    """Use the encoder's training vocabulary even when it ignores unknowns."""
    encoder = pre.named_transformers_["cat"]
    return {name: list(values) for name, values in
            zip(encoder.feature_names_in_, encoder.categories_, strict=True)}


def validate(data: pd.DataFrame, required: list[str], pre: ColumnTransformer) -> Dataset:
    """Validate each record and retain source positions for correction."""
    if data.empty:
        raise InputError("No customer records found.")
    data = data.reset_index(drop=True).copy()
    data.columns = data.columns.str.strip()
    if data.columns.has_duplicates:
        raise InputError("Duplicate column names found.")
    missing = [col for col in required if col not in data]
    if missing:
        raise InputError("Missing required columns — " + ", ".join(missing))
    generated = "customerID" not in data
    if generated:
        data.insert(0, "customerID", [f"Row-{i+1}" for i in data.index])
    for col in ["customerID", *required]:
        data[col] = data[col].astype("string").fillna("").str.strip()
    ids = data["customerID"]
    issues = pd.Series("", index=data.index)

    def mark(mask: pd.Series, message: str) -> None:
        issues.loc[mask] += message + " | "

    mark(ids.eq(""), "Missing customerID")
    mark(ids.ne("") & ids.duplicated(keep=False), "Duplicate customerID")
    mark(ids.str.contains(r"[\x00-\x1f]") | ids.str.len().gt(255), "Invalid customerID")
    features = data[required].copy()
    allowed = categories(pre)
    # Match notebook preprocessing: a zero-month customer with genuinely
    # blank accumulated charges has not yet been billed. Do not repair
    # malformed numeric strings, infinity, or blank charges at positive tenure.
    correction_mask = (
        data["TotalCharges"].eq("")
        & pd.to_numeric(data["tenure"], errors="coerce").eq(0).fillna(False)
    )
    for col in required:
        raw = data[col]
        if col == "TotalCharges":
            raw = raw.mask(correction_mask, "0")
        present = raw.ne("")
        mark(~present, f"{col} is missing")
        if col in allowed:
            mark(present & ~raw.isin(allowed[col]), f"{col} is outside the allowed categories")
            features[col] = raw.astype(object)
            continue
        values = pd.to_numeric(raw, errors="coerce").astype(float)
        finite = np.isfinite(values)
        mark(present & ~finite, f"{col} must be a finite number")
        # The fitted forest processes float32 inputs. Isolate extreme outliers
        # before they can prevent prediction for an otherwise valid batch.
        mark(finite & (values > float(np.finfo(np.float32).max)), f"{col} exceeds the supported range")
        mark(finite & (values < 0), f"{col} cannot be negative")
        if col == "tenure":
            mark(finite & (values % 1 != 0), "tenure must be a whole number")
        if col == "SeniorCitizen":
            mark(finite & ~values.isin([0, 1]), "SeniorCitizen must be 0 or 1")
        features[col] = values

    bad = issues.ne("")
    excluded = pd.DataFrame({"Record": data.index + 1, "customerID": ids,
                             "Reason": issues.str.rstrip(" |")}).loc[bad]
    valid = features.loc[~bad].copy()
    valid.index = pd.Index(ids.loc[~bad], name="customerID", dtype=object)
    extras = [c for c in data if c not in required and c != "customerID"]
    corrected_records = int((correction_mask & ~bad).sum())
    return Dataset(data.head(10).copy(), valid, excluded, extras, generated, corrected_records)
