"""Public dataset download, checksum verification, schema audit, and splitting."""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from bank_propensity.config import (
    ALLOWED_CATEGORIES,
    DATA_RAW_DIR,
    EXPECTED_CSV_SHA256,
    INNER_ZIP_FILENAME,
    LEAKY_COLUMNS,
    RAW_CATEGORICAL_FEATURES,
    RAW_CSV_FILENAME,
    RAW_NUMERIC_FEATURES,
    RAW_ZIP_FILENAME,
    TARGET_COLUMN,
    TrainingConfig,
    UCI_BANK_MARKETING_URL,
)


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_bank_full_csv(archive_bytes: bytes, dest_csv: Path) -> None:
    """Extract bank-full.csv from UCI archive (handling nested bank.zip)."""
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as outer_zip:
        names = outer_zip.namelist()
        if RAW_CSV_FILENAME in names:
            dest_csv.write_bytes(outer_zip.read(RAW_CSV_FILENAME))
            return
        if INNER_ZIP_FILENAME in names:
            inner_bytes = outer_zip.read(INNER_ZIP_FILENAME)
            with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner_zip:
                if RAW_CSV_FILENAME in inner_zip.namelist():
                    dest_csv.write_bytes(inner_zip.read(RAW_CSV_FILENAME))
                    return
    raise FileNotFoundError(
        f"Could not locate {RAW_CSV_FILENAME} inside downloaded UCI archive."
    )


def download_bank_marketing(
    raw_dir: Path = DATA_RAW_DIR,
    url: str = UCI_BANK_MARKETING_URL,
    force: bool = False,
    expected_csv_sha256: str | None = EXPECTED_CSV_SHA256,
) -> dict[str, str | int]:
    """Download and verify the public UCI Bank Marketing dataset.

    Returns provenance metadata including local paths and SHA-256 digests.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / RAW_ZIP_FILENAME
    csv_path = raw_dir / RAW_CSV_FILENAME
    manifest_path = raw_dir / "dataset_manifest.json"

    if force or not csv_path.exists():
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "bank-marketing-propensity-ml/0.1"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            archive_bytes = response.read()
        zip_path.write_bytes(archive_bytes)
        _extract_bank_full_csv(archive_bytes, csv_path)

    csv_sha256 = compute_sha256(csv_path)
    if expected_csv_sha256 and csv_sha256 != expected_csv_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {csv_path}: expected {expected_csv_sha256}, "
            f"got {csv_sha256}"
        )

    zip_sha256 = compute_sha256(zip_path) if zip_path.exists() else None
    manifest = {
        "source_url": url,
        "csv_path": str(csv_path),
        "csv_bytes": csv_path.stat().st_size,
        "csv_sha256": csv_sha256,
        "zip_sha256": zip_sha256,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_raw_dataframe(csv_path: Path | None = None) -> pd.DataFrame:
    """Load the raw semicolon-delimited bank-full.csv dataset."""
    resolved = csv_path or (DATA_RAW_DIR / RAW_CSV_FILENAME)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Dataset not found at {resolved}. Run download_bank_marketing() first."
        )
    return pd.read_csv(resolved, sep=";")


@dataclass(frozen=True)
class DatasetAudit:
    """Structured audit summary of raw and modeling-ready data."""

    raw_rows: int
    raw_columns: int
    null_value_counts: dict[str, int]
    unknown_category_counts: dict[str, int]
    pdays_never_contacted_count: int
    negative_balance_count: int
    raw_exact_duplicate_rows: int
    post_leakage_exact_duplicate_rows: int
    modeling_rows: int
    modeling_features: int
    positive_count: int
    positive_rate: float
    dropped_columns: list[str]
    unexpected_categories: dict[str, list[str]]

    def to_dict(self) -> dict:
        return asdict(self)


def validate_and_prepare_dataset(
    raw_df: pd.DataFrame,
    config: TrainingConfig = TrainingConfig(),
) -> tuple[pd.DataFrame, DatasetAudit]:
    """Validate schema, audit anomalies/unknowns, drop leaky fields, encode target."""
    expected_cols = (
        set(RAW_NUMERIC_FEATURES)
        | set(RAW_CATEGORICAL_FEATURES)
        | set(LEAKY_COLUMNS)
        | {TARGET_COLUMN}
    )
    missing_cols = sorted(expected_cols - set(raw_df.columns))
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    df = raw_df.copy()
    null_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_target = int(df[TARGET_COLUMN].isna().sum())
    if missing_target > 0:
        df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

    unknown_counts = {
        col: int((df[col].astype(str) == "unknown").sum())
        for col in RAW_CATEGORICAL_FEATURES
    }

    unexpected: dict[str, list[str]] = {}
    for col, allowed in ALLOWED_CATEGORIES.items():
        observed = set(df[col].astype(str).unique())
        diff = sorted(observed - set(allowed))
        if diff:
            unexpected[col] = diff

    raw_dups = int(df.duplicated().sum())
    pdays_never = int((df["pdays"] == -1).sum())
    neg_balance = int((df["balance"] < 0).sum())

    dropped_cols: list[str] = []
    if config.drop_leaky_duration:
        for col in LEAKY_COLUMNS:
            if col in df.columns:
                df = df.drop(columns=[col])
                dropped_cols.append(col)

    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"no": 0, "yes": 1})
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Target column 'y' must contain only 'yes' and 'no'.")
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    post_dups = int(df.duplicated().sum())
    if config.deduplicate_exact_rows and post_dups > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    audit = DatasetAudit(
        raw_rows=int(len(raw_df)),
        raw_columns=int(raw_df.shape[1]),
        null_value_counts=null_counts,
        unknown_category_counts=unknown_counts,
        pdays_never_contacted_count=pdays_never,
        negative_balance_count=neg_balance,
        raw_exact_duplicate_rows=raw_dups,
        post_leakage_exact_duplicate_rows=post_dups,
        modeling_rows=int(len(df)),
        modeling_features=int(df.shape[1] - 1),
        positive_count=int(df[TARGET_COLUMN].sum()),
        positive_rate=float(df[TARGET_COLUMN].mean()),
        dropped_columns=dropped_cols,
        unexpected_categories=unexpected,
    )
    return df, audit


@dataclass(frozen=True)
class DatasetSplits:
    """Strict train/validation/test feature matrices and target vectors."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray


def split_dataset(
    df: pd.DataFrame,
    config: TrainingConfig = TrainingConfig(),
) -> DatasetSplits:
    """Create deterministic stratified train, validation, and test splits."""
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].to_numpy(dtype=int)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        stratify=y,
        random_state=config.random_seed,
    )

    relative_val_size = config.val_size / (1.0 - config.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=relative_val_size,
        stratify=y_train_val,
        random_state=config.random_seed,
    )

    return DatasetSplits(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train,
        X_val=X_val.reset_index(drop=True),
        y_val=y_val,
        X_test=X_test.reset_index(drop=True),
        y_test=y_test,
    )
