"""依新版分析母體規則去重、篩選並保存可追溯的處理產物。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config, set_random_seed
from src.io_utils import read_oasis_csv, resolve_path


SUBJECT_PATTERN = re.compile(r"(OAS1_\d{4})")
SCAN_PATTERN = re.compile(r"_MR(\d+)$")


def extract_subject_id(series: pd.Series) -> pd.Series:
    """從掃描 ID 擷取受試者代碼，並拒絕格式不完整的列。"""
    subject_ids = series.astype("string").str.extract(SUBJECT_PATTERN, expand=False)
    if subject_ids.isna().any():
        raise ValueError(
            f"Could not extract an OAS1 subject ID for {int(subject_ids.isna().sum())} rows"
        )
    return subject_ids


def encode_sex(series: pd.Series) -> pd.Series:
    """將性別欄位轉為數值型別，男性為 1、女性為 0。"""
    normalized = series.astype("string").str.strip().str.upper()
    unknown = sorted(normalized[~normalized.isin(["M", "F"])].dropna().unique())
    if unknown:
        raise ValueError(f"Unexpected sex values: {unknown}")
    return normalized.map({"M": 1, "F": 0}).astype("Int64")


def extract_scan_number(series: pd.Series) -> pd.Series:
    """讀取掃描 ID 尾碼，供 MR1/MR2 稽核與去重記錄使用。"""
    scan_numbers = series.astype("string").str.extract(SCAN_PATTERN, expand=False)
    if scan_numbers.isna().any():
        raise ValueError("Every cross-sectional ID must end with an MR scan number")
    return pd.to_numeric(scan_numbers, errors="raise").astype(int)


def deduplicate_subjects(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """排除 MR2，保留每位受試者的 MR1 並產生可追溯的掃描紀錄。"""
    required = {"ID", "Delay"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Cross-sectional data is missing columns: {missing}")

    frame = data.copy()
    frame["SubjectID"] = extract_subject_id(frame["ID"])
    frame["_scan_number"] = extract_scan_number(frame["ID"])
    frame["_is_mr2"] = (
        frame["ID"].astype("string").str.endswith("_MR2") | frame["Delay"].notna()
    )

    kept_rows = []
    retention_records = []
    for subject_id, subject_frame in frame.groupby("SubjectID", sort=True):
        kept = subject_frame.loc[~subject_frame["_is_mr2"]]
        if len(kept) != 1:
            raise ValueError(
                f"Expected exactly one retained MR1 for {subject_id}; "
                f"found {len(kept)}"
            )
        kept_row = kept.iloc[0].copy()
        kept_rows.append(kept_row)
        retention_records.append(
            {
                "SubjectID": subject_id,
                "source_row_n": len(subject_frame),
                "excluded_mr2_n": int(subject_frame["_is_mr2"].sum()),
                "kept_id": str(kept_row["ID"]),
                "retained_scan_number": int(kept_row["_scan_number"]),
                "action": (
                    "kept_mr1_excluded_mr2"
                    if subject_frame["_is_mr2"].any()
                    else "kept_only_scan"
                ),
            }
        )

    deduplicated = pd.DataFrame(kept_rows).reset_index(drop=True)
    deduplicated = deduplicated.drop(columns=["_scan_number", "_is_mr2"])
    return deduplicated, pd.DataFrame(retention_records)


def drop_uninformative_columns(
    data: pd.DataFrame, drop_columns: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """依設定移除常數或不納入模型的欄位，並記錄刪除原因及缺值數。"""
    frame = data.copy()
    records = []
    existing_drops = [column for column in drop_columns if column in frame.columns]
    for column in existing_drops:
        unique_n = int(frame[column].nunique(dropna=False))
        records.append(
            {
                "column": column,
                "action": "drop",
                "dataset_n": len(frame),
                "missing_n": int(frame[column].isna().sum()),
                "unique_n": unique_n,
                "reason": "constant" if unique_n <= 1 else "excluded_by_analysis_design",
            }
        )
    frame = frame.drop(columns=existing_drops)
    if "ID" in frame.columns:
        records.append(
            {
                "column": "ID",
                "action": "drop",
                "dataset_n": len(frame),
                "missing_n": int(frame["ID"].isna().sum()),
                "unique_n": int(frame["ID"].nunique(dropna=False)),
                "reason": "scan identifier retained only in the audit record",
            }
        )
        frame = frame.drop(columns=["ID"])
    return frame, pd.DataFrame(records)


def build_analysis_populations(
    data: pd.DataFrame, age_min: int, age_sensitive_min: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """保留 CDR 實測列，建立 full、Age 門檻主分析與 65+ 敏感度母體。"""
    if age_sensitive_min < age_min:
        raise ValueError("age_sensitive_min must be greater than or equal to age_min")
    missing_columns = [column for column in ("Age", "CDR") if column not in data]
    if missing_columns:
        raise ValueError(f"Population data is missing columns: {missing_columns}")

    frame = data.copy()
    for column in ("Age", "CDR"):
        numeric = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame[column].notna() & numeric.isna()
        if invalid.any():
            raise ValueError(f"{column} contains non-numeric values")
        frame[column] = numeric

    # CDR 是標籤與模型特徵，不得插補；缺值列只進入結構性缺失紀錄。
    clean_full = frame.loc[frame["CDR"].notna()].copy()
    clean_core = clean_full.loc[clean_full["Age"] >= age_min].copy()
    clean_core65 = clean_core.loc[
        clean_core["Age"] >= age_sensitive_min
    ].copy()
    if clean_full.empty or clean_core.empty or clean_core65.empty:
        raise ValueError("One of the configured analysis populations is empty")
    return clean_full, clean_core, clean_core65


def make_outlier_report(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """以 IQR 標記主分析母體的候選離群值，但不自動刪除真實觀察值。"""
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
                "n": len(values),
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


def _missingness_summary(data: pd.DataFrame, age_min: int) -> pd.DataFrame:
    """記錄 Educ、MMSE、CDR 缺值筆數與缺值者年齡範圍，檢視結構性缺失。"""
    records = []
    for column in ("Educ", "MMSE", "CDR"):
        if column not in data.columns:
            continue
        missing_mask = data[column].isna()
        missing_ages = pd.to_numeric(
            data.loc[missing_mask, "Age"], errors="coerce"
        ).dropna()
        records.append(
            {
                "column": column,
                "dataset_n": len(data),
                "missing_n": int(missing_mask.sum()),
                "observed_n": int((~missing_mask).sum()),
                "missing_age_min": (
                    float(missing_ages.min()) if not missing_ages.empty else pd.NA
                ),
                "missing_age_max": (
                    float(missing_ages.max()) if not missing_ages.empty else pd.NA
                ),
                "all_missing_below_age_min": bool(
                    missing_ages.empty or (missing_ages < age_min).all()
                ),
                "missing_mask_matches_cdr": bool(
                    data[column].isna().equals(data["CDR"].isna())
                ),
                "imputation": "not_performed",
            }
        )
    return pd.DataFrame(records)


def _sample_flow(
    raw: pd.DataFrame,
    deduplicated: pd.DataFrame,
    clean_full: pd.DataFrame,
    clean_core: pd.DataFrame,
    clean_core65: pd.DataFrame,
    age_min: int,
    age_sensitive_min: int,
) -> pd.DataFrame:
    """建立從原始掃描到主分析及敏感度母體的逐步樣本流程。"""
    stages = [
        ("raw_source", raw, 0, "Original cross-sectional rows"),
        (
            "after_mr2_exclusion",
            deduplicated,
            len(raw) - len(deduplicated),
            "Excluded repeat scans; retained MR1",
        ),
        (
            "clean_full",
            clean_full,
            len(deduplicated) - len(clean_full),
            "Excluded rows with structurally missing CDR; no label imputation",
        ),
        (
            "clean_core",
            clean_core,
            len(clean_full) - len(clean_core),
            f"Restricted to Age >= {age_min}",
        ),
        (
            "clean_core65",
            clean_core65,
            len(clean_core) - len(clean_core65),
            f"Age >= {age_sensitive_min} sensitivity population",
        ),
    ]
    return pd.DataFrame(
        [
            {
                "stage": stage,
                "n": len(frame),
                "excluded_from_previous_n": excluded_n,
                "age_min": (
                    float(pd.to_numeric(frame["Age"], errors="coerce").min())
                    if len(frame)
                    else pd.NA
                ),
                "age_max": (
                    float(pd.to_numeric(frame["Age"], errors="coerce").max())
                    if len(frame)
                    else pd.NA
                ),
                "cdr_missing_n": int(frame["CDR"].isna().sum()),
                "reason": reason,
            }
            for stage, frame, excluded_n, reason in stages
        ]
    )


def run_preprocessing(project_root: Path | None = None) -> dict[str, Any]:
    """依新版規格排除 MR2、建立三個母體並輸出樣本流程與處理紀錄。"""
    root, config = load_config(project_root)
    set_random_seed(int(config["random_seed"]))
    csv_path = resolve_path(root, config["paths"]["cross_sectional_csv"])
    raw = read_oasis_csv(csv_path)
    preprocessing_config = config["preprocessing"]
    age_min = int(preprocessing_config["age_min"])
    age_sensitive_min = int(preprocessing_config["age_sensitive_min"])

    # 先以 Delay 或 MR2 尾碼辨識重複掃描，保留 MR1 後才建立分析母體。
    deduplicated, retention = deduplicate_subjects(raw)
    cleaned, drop_record = drop_uninformative_columns(
        deduplicated, list(preprocessing_config["drop_columns"])
    )
    cleaned["Sex"] = encode_sex(cleaned["M/F"])
    cleaned = cleaned.drop(columns=["M/F"])
    clean_full, clean_core, clean_core65 = build_analysis_populations(
        cleaned,
        age_min=age_min,
        age_sensitive_min=age_sensitive_min,
    )

    processed_dir = resolve_path(root, config["paths"]["processed_output"])
    output_dir = resolve_path(root, config["paths"]["preprocessing_output"])
    interim_dir = resolve_path(root, config["paths"]["interim_output"])
    for directory in (processed_dir, output_dir, interim_dir):
        directory.mkdir(parents=True, exist_ok=True)

    populations = {
        "clean_full.csv": clean_full,
        "clean_core.csv": clean_core,
        "clean_core65.csv": clean_core65,
    }
    for filename, frame in populations.items():
        frame.to_csv(processed_dir / filename, index=False)

    # 同一份流程表存入 processed 供後續 notebook 使用，並存入 outputs 作稽核。
    sample_flow = _sample_flow(
        raw,
        cleaned,
        clean_full,
        clean_core,
        clean_core65,
        age_min,
        age_sensitive_min,
    )
    sample_flow.to_csv(processed_dir / "sample_flow.csv", index=False)
    sample_flow.to_csv(output_dir / "sample_flow.csv", index=False)

    retention["dataset_n"] = len(retention)
    subject_list = retention.copy()
    subject_list["dataset_n"] = len(subject_list)
    subject_list["in_clean_full"] = subject_list["SubjectID"].isin(
        clean_full["SubjectID"]
    )
    subject_list["in_clean_core"] = subject_list["SubjectID"].isin(
        clean_core["SubjectID"]
    )
    subject_list["in_clean_core65"] = subject_list["SubjectID"].isin(
        clean_core65["SubjectID"]
    )
    subject_list.to_csv(output_dir / "subject_list.csv", index=False)
    retention.to_csv(interim_dir / "subject_retention.csv", index=False)

    encoding_map = pd.DataFrame(
        [
            {
                "source_column": "M/F",
                "source_value": "M",
                "encoded_column": "Sex",
                "encoded_value": 1,
                "dataset_n": len(cleaned),
            },
            {
                "source_column": "M/F",
                "source_value": "F",
                "encoded_column": "Sex",
                "encoded_value": 0,
                "dataset_n": len(cleaned),
            },
        ]
    )
    encoding_map.to_csv(output_dir / "encoding_map.csv", index=False)
    structural_missingness = _missingness_summary(cleaned, age_min)
    if not structural_missingness["all_missing_below_age_min"].all():
        raise ValueError(
            "Educ, MMSE and CDR missing values must be restricted to Age < age_min"
        )
    if not structural_missingness["missing_mask_matches_cdr"].all():
        raise ValueError(
            "Educ, MMSE and CDR are expected to share the documented structural "
            "missingness rows"
        )
    structural_missingness.to_csv(
        output_dir / "structural_missingness.csv", index=False
    )
    clean_core_missingness = pd.DataFrame(
        {
            "column": clean_core.columns,
            "dataset_n": len(clean_core),
            "missing_n": [int(clean_core[column].isna().sum()) for column in clean_core],
            "missing_pct": [
                round(float(clean_core[column].isna().mean() * 100), 2)
                for column in clean_core
            ],
        }
    )
    clean_core_missingness.to_csv(
        output_dir / "missingness_clean_core.csv", index=False
    )
    outlier_report = make_outlier_report(
        clean_core,
        ["Age", "MMSE", "eTIV", "nWBV"],
    )
    outlier_report.to_csv(output_dir / "outlier_report.csv", index=False)

    preprocessing_record = pd.DataFrame(
        [
            {
                "step": "subject_id_extraction",
                "rows_before": len(raw),
                "rows_after": len(cleaned),
                "reason": "Extract OAS1 subject ID and retain MR1 only",
            },
            {
                "step": "cdr_structural_missing_exclusion",
                "rows_before": len(cleaned),
                "rows_after": len(clean_full),
                "reason": "Exclude missing CDR labels; never impute CDR or MMSE",
            },
            {
                "step": "analysis_population_filter",
                "rows_before": len(clean_full),
                "rows_after": len(clean_core),
                "reason": f"Primary population Age >= {age_min}",
            },
            {
                "step": "sensitivity_population_filter",
                "rows_before": len(clean_core),
                "rows_after": len(clean_core65),
                "reason": f"Sensitivity population Age >= {age_sensitive_min}",
            },
        ]
    )
    preprocessing_record = pd.concat(
        [preprocessing_record, drop_record.assign(step="column_detail")],
        ignore_index=True,
        sort=False,
    )
    preprocessing_record.to_csv(
        output_dir / "preprocessing_record.csv", index=False
    )

    print(f"Cross-sectional source rows: {len(raw)}")
    print(f"Subjects after MR2 exclusion: {len(cleaned)}")
    print(f"clean_full rows (CDR observed): {len(clean_full)}")
    print(f"clean_core rows (Age >= {age_min}): {len(clean_core)}")
    print(
        f"clean_core65 rows (Age >= {age_sensitive_min}): {len(clean_core65)}"
    )
    print(f"Processed datasets: {processed_dir}")
    print(f"Preprocessing outputs: {output_dir}")
    return {
        "root": root,
        "config": config,
        "raw": raw,
        "deduplicated": cleaned,
        "clean_full": clean_full,
        "clean_core": clean_core,
        "clean_core65": clean_core65,
        "sample_flow": sample_flow,
        "subject_list": subject_list,
        "preprocessing_record": preprocessing_record,
        "encoding_map": encoding_map,
        "outlier_report": outlier_report,
    }
