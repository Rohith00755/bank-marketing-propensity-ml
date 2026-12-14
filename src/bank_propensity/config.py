"""Configuration, paths, and dataset schema constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent

DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
OUTPUTS_DIR = REPO_ROOT / "outputs"

UCI_BANK_MARKETING_URL = (
    "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
)
RAW_ZIP_FILENAME = "bank+marketing.zip"
INNER_ZIP_FILENAME = "bank.zip"
RAW_CSV_FILENAME = "bank-full.csv"
EXPECTED_CSV_SHA256 = (
    "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"
)
TARGET_COLUMN = "y"
LEAKY_COLUMNS = ("duration",)

RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
CV_FOLDS = 5
BOOTSTRAP_ITERATIONS = 1000

RAW_NUMERIC_FEATURES = (
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
)

RAW_CATEGORICAL_FEATURES = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
)

ORDINAL_EDUCATION_ORDER = ("unknown", "primary", "secondary", "tertiary")
MONTH_ORDER = (
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
)

ALLOWED_CATEGORIES: dict[str, tuple[str, ...]] = {
    "job": (
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    ),
    "marital": ("divorced", "married", "single"),
    "education": ORDINAL_EDUCATION_ORDER,
    "default": ("no", "yes"),
    "housing": ("no", "yes"),
    "loan": ("no", "yes"),
    "contact": ("cellular", "telephone", "unknown"),
    "month": MONTH_ORDER,
    "poutcome": ("failure", "other", "success", "unknown"),
}


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible parameters controlling data splits, CV, and evaluation."""

    random_seed: int = RANDOM_SEED
    test_size: float = TEST_SIZE
    val_size: float = VAL_SIZE
    cv_folds: int = CV_FOLDS
    bootstrap_iterations: int = BOOTSTRAP_ITERATIONS
    drop_leaky_duration: bool = True
    deduplicate_exact_rows: bool = True
    cost_false_positive: float = 1.0
    benefit_true_positive: float = 8.0
