from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.config import load_config, set_random_seed
from src.io_utils import read_oasis_csv, resolve_path


SUBJECT_PATTERN = re.compile(r"(OAS1_\d{4})")


def extract_subject_id(series: pd.Series) -> pd.Series:
    subject_ids = series.astype("string").str.extract(SUBJECT_PATTERN, expand=False)
    missing_n = int(subject_ids.isna().sum())
    if missing_n:
        raise ValueError(f"Could not extract an OAS1 subject ID for {missing_n} rows")
    return subject_ids


def encode_sex(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip().str.upper()
    unknown = sorted(normalized[~normalized.isin(["M", "F"])].dropna().unique())
    if unknown:
        raise ValueError(f"Unexpected sex values: {unknown}")
    return normalized.map({"M": 1, "F": 0}).astype("Int64")


def extract_scan_number(series: pd.Series) -> pd.Series:
    scan_numbers = series.astype("string").str.extract(r"_MR(\d+)$", expand=False)
    return pd.to_numeric(scan_numbers, errors="coerce").fillna(-1).astype(int)


def deduplicate_subjects(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = data.copy()
    frame["SubjectID"] = extract_subject_id(frame["ID"])
    frame["_scan_number"] = extract_scan_number(frame["ID"])

    kept_rows = []
    retention_records = []
    for subject_id, subject_frame in frame.groupby("SubjectID", sort=True):
        subject_frame = subject_frame.sort_values(
            ["_scan_number", "ID"], kind="stable"
        )
        kept = subject_frame.iloc[-1:].copy()
        kept_rows.append(kept)
        retention_records.append(
            {
                "SubjectID": subject_id,
                "source_row_n": len(subject_frame),
                "kept_id": kept.iloc[0]["ID"],
                "retained_scan_number": int(kept.iloc[0]["_scan_number"]),
                "action": "kept_latest_scan",
            }
        )

    deduplicated = pd.concat(kept_rows, ignore_index=True)
    deduplicated = deduplicated.drop(columns=["_scan_number"])
    return deduplicated, pd.DataFrame(retention_records)


def drop_uninformative_columns(
    data: pd.DataFrame, drop_columns: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = data.copy()
    records = []
    existing_drops = [column for column in drop_columns if column in frame.columns]
    for column in existing_drops:
        missing_n = int(frame[column].isna().sum())
        unique_n = int(frame[column].nunique(dropna=False))
        records.append(
            {
                "column": column,
                "action": "drop",
                "dataset_n": len(frame),
                "missing_n": missing_n,
                "unique_n": unique_n,
                "reason": (
                    "constant"
                    if unique_n <= 1
                    else "high_missing_or_not_used_in_three_research_questions"
                ),
            }
        )
    frame = frame.drop(columns=existing_drops)
    if "ID" in frame.columns:
        frame = frame.drop(columns=["ID"])
    return frame, pd.DataFrame(records)


def split_by_subject(
    data: pd.DataFrame,
    test_size: float,
    random_seed: int,
    cv_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if "SubjectID" not in data.columns:
        raise ValueError("SubjectID is required for a subject-level split")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    frame = data.copy()
    cdr_label = pd.Categorical(frame["CDR"].fillna(-1).astype(float)).codes
    n_splits = max(2, min(int(cv_folds), int(round(1 / test_size))))
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )
    train_indices, test_indices = next(
        splitter.split(frame, cdr_label, groups=frame["SubjectID"])
    )

    train = frame.iloc[train_indices].copy()
    test = frame.iloc[test_indices].copy()
    split_table = pd.DataFrame(
        {
            "SubjectID": frame["SubjectID"].to_numpy(),
            "split": "test",
        }
    )
    split_table.loc[train_indices, "split"] = "train"

    overlap = set(train["SubjectID"]).intersection(test["SubjectID"])
    if overlap:
        raise RuntimeError(
            f"Subject leakage detected across train/test: {sorted(overlap)}"
        )
    return train, test, split_table


def fit_imputer_and_scaler(
    train: pd.DataFrame,
    test: pd.DataFrame,
    impute_columns: list[str],
    scale_columns: list[str],
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_clean = train.copy()
    test_clean = test.copy()

    imputation_records = []
    for column in impute_columns:
        if column not in train_clean.columns:
            continue
        median = pd.to_numeric(train_clean[column], errors="coerce").median()
        train_missing = int(train_clean[column].isna().sum())
        test_missing = int(test_clean[column].isna().sum())
        if pd.isna(median):
            raise ValueError(
                f"No observed training values available to impute {column}"
            )
        train_clean[column] = pd.to_numeric(
            train_clean[column], errors="coerce"
        ).fillna(median)
        test_clean[column] = pd.to_numeric(
            test_clean[column], errors="coerce"
        ).fillna(median)
        imputation_records.append(
            {
                "column": column,
                "method": "training_median",
                "training_median": float(median),
                "train_imputed_n": train_missing,
                "test_imputed_n": test_missing,
                "fit_source": "train_only",
            }
        )

    available_scale = [
        column for column in scale_columns if column in train_clean.columns
    ]
    scaler = StandardScaler()
    train_scale_values = train_clean[available_scale].apply(
        pd.to_numeric, errors="coerce"
    )
    test_scale_values = test_clean[available_scale].apply(
        pd.to_numeric, errors="coerce"
    )
    scaler.fit(train_scale_values)
    joblib.dump(scaler, output_dir / "scaler.joblib")

    train_scaled = scaler.transform(train_scale_values)
    test_scaled = scaler.transform(test_scale_values)
    for offset, column in enumerate(available_scale):
        train_clean[f"{column}_zscore"] = train_scaled[:, offset]
        test_clean[f"{column}_zscore"] = test_scaled[:, offset]

    imputer_payload = {
        "method": "training_median",
        "columns": impute_columns,
        "medians": {
            row["column"]: row["training_median"] for row in imputation_records
        },
    }
    joblib.dump(imputer_payload, output_dir / "imputer.joblib")
    pd.DataFrame(imputation_records).to_csv(
        output_dir / "imputation_record.csv", index=False
    )
    return train_clean, test_clean, pd.DataFrame(imputation_records)


def make_outlier_report(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    records = []
    for column in columns:
        if column not in data.columns:
            continue
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        if values.empty:
            continue
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        records.append(
            {
                "column": column,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower,
                "upper_bound": upper,
                "outlier_n": int(((values < lower) | (values > upper)).sum()),
                "action": "retain_pending_manual_review",
            }
        )
    return pd.DataFrame(records)


def run_preprocessing(project_root: Path | None = None) -> dict[str, Any]:
    root, config = load_config(project_root)
    seed = int(config["random_seed"])
    set_random_seed(seed)

    csv_path = resolve_path(root, config["paths"]["cross_sectional_csv"])
    raw = read_oasis_csv(csv_path)
    preprocessing_config = config["preprocessing"]
    test_size = float(preprocessing_config["test_size"])
    cv_folds = int(preprocessing_config["cv_folds"])

    deduplicated, retention = deduplicate_subjects(raw)
    cleaned, drop_record = drop_uninformative_columns(
        deduplicated, list(preprocessing_config["drop_columns"])
    )
    cleaned["Sex"] = encode_sex(cleaned["M/F"])
    cleaned = cleaned.drop(columns=["M/F"])

    train, test, subject_split = split_by_subject(
        cleaned, test_size=test_size, random_seed=seed, cv_folds=cv_folds
    )

    processed_dir = root / "data" / "processed"
    output_dir = root / "outputs" / "02_preprocessing"
    interim_dir = root / "data" / "interim"
    for directory in (processed_dir, output_dir, interim_dir):
        directory.mkdir(parents=True, exist_ok=True)

    impute_columns = list(preprocessing_config["impute_columns"])
    scale_columns = list(preprocessing_config["scale_columns"])
    train_clean, test_clean, imputation_record = fit_imputer_and_scaler(
        train,
        test,
        impute_columns,
        scale_columns,
        output_dir,
    )

    clean_full = (
        pd.concat([train_clean, test_clean], axis=0)
        .sort_values(["SubjectID"], kind="stable")
        .reset_index(drop=True)
    )
    split_lookup = subject_split.set_index("SubjectID")["split"]
    clean_full.insert(
        0,
        "split",
        clean_full["SubjectID"].map(split_lookup),
    )

    clean_full.to_csv(processed_dir / "clean_full.csv", index=False)
    train_clean.to_csv(processed_dir / "train.csv", index=False)
    test_clean.to_csv(processed_dir / "test.csv", index=False)
    subject_split.to_csv(output_dir / "subject_split.csv", index=False)

    encoding_map = pd.DataFrame(
        [
            {
                "source_column": "M/F",
                "source_value": "M",
                "encoded_column": "Sex",
                "encoded_value": 1,
            },
            {
                "source_column": "M/F",
                "source_value": "F",
                "encoded_column": "Sex",
                "encoded_value": 0,
            },
        ]
    )
    encoding_map.to_csv(output_dir / "encoding_map.csv", index=False)

    outlier_report = make_outlier_report(
        clean_full,
        ["Age", "MMSE", "eTIV", "nWBV"],
    )
    outlier_report.to_csv(output_dir / "outlier_report.csv", index=False)

    missing_summary = pd.DataFrame(
        {
            "column": cleaned.columns,
            "missing_n": [
                int(cleaned[column].isna().sum()) for column in cleaned.columns
            ],
            "missing_pct": [
                round(float(cleaned[column].isna().mean() * 100), 2)
                for column in cleaned.columns
            ],
            "dataset_n": len(cleaned),
        }
    )
    missing_summary.to_csv(
        output_dir / "missingness_after_deduplication.csv", index=False
    )

    pre_records = [
        {
            "step": "subject_id_extraction",
            "rows_before": len(raw),
            "rows_after": len(deduplicated),
            "reason": "Extracted OAS1_xxxx and retained the latest MRI scan per subject",
        },
        {
            "step": "column_dropping",
            "rows_before": len(deduplicated),
            "rows_after": len(cleaned),
            "reason": "Dropped constant, high-missing, collinear, or unused columns",
        },
        {
            "step": "subject_split",
            "rows_before": len(cleaned),
            "rows_after": len(cleaned),
            "reason": (
                f"Stratified subject split test_size={test_size}; "
                "no SubjectID appears in both sets"
            ),
        },
    ]
    preprocessing_record = pd.concat(
        [
            pd.DataFrame(pre_records),
            drop_record.assign(step="column_detail"),
        ],
        ignore_index=True,
        sort=False,
    )
    preprocessing_record.to_csv(
        output_dir / "preprocessing_record.csv", index=False
    )
    retention.to_csv(interim_dir / "subject_retention.csv", index=False)

    overlap = set(train_clean["SubjectID"]).intersection(test_clean["SubjectID"])
    if overlap:
        raise RuntimeError("Subject leakage detected in processed datasets")

    print(f"Cross-sectional source: {len(raw)} rows")
    print(f"Deduplicated subjects: {len(deduplicated)}")
    print(
        f"Train subjects/rows: {train_clean['SubjectID'].nunique()} "
        f"/ {len(train_clean)}"
    )
    print(
        f"Test subjects/rows: {test_clean['SubjectID'].nunique()} "
        f"/ {len(test_clean)}"
    )
    print(f"Clean full rows: {len(clean_full)}")
    print(f"Saved processed data to {processed_dir}")
    print(f"Saved preprocessing outputs to {output_dir}")

    return {
        "root": root,
        "config": config,
        "raw": raw,
        "deduplicated": deduplicated,
        "clean_full": clean_full,
        "train": train_clean,
        "test": test_clean,
        "subject_split": subject_split,
        "preprocessing_record": preprocessing_record,
        "encoding_map": encoding_map,
        "outlier_report": outlier_report,
    }
