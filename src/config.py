"""提供專案設定、可重現環境初始化與原始資料結構檢查。"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.io_utils import read_oasis_csv, resolve_path


PACKAGE_DISTRIBUTIONS = {
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "sklearn": "scikit-learn",
    "statsmodels": "statsmodels",
    "yaml": "PyYAML",
    "joblib": "joblib",
    "jupyter": "jupyter",
}


def find_project_root(start: Path | None = None) -> Path:
    """由目前位置往父目錄尋找同時含有設定檔與資料目錄的專案根目錄。"""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "config.yaml").is_file() and (candidate / "data").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate project root (expected config.yaml and data/ in this "
        "directory or one of its parents)."
    )


def load_config(project_root: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """讀取專案 YAML 設定，並回傳根目錄與設定內容。"""
    root = find_project_root(project_root)
    config_path = root / "config.yaml"
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")
    return root, config


def set_random_seed(seed: int) -> None:
    """固定 Python 與 NumPy 的隨機種子，確保隨機流程可重現。"""
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)


def package_versions() -> dict[str, str]:
    """取得專案分析套件的安裝版本，供環境快照與執行紀錄使用。"""
    versions = {}
    for module_name, distribution_name in PACKAGE_DISTRIBUTIONS.items():
        if importlib.util.find_spec(module_name) is None:
            versions[distribution_name] = "NOT INSTALLED"
            continue
        try:
            versions[distribution_name] = importlib.metadata.version(distribution_name)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution_name] = "VERSION UNKNOWN"
    return versions


def run_setup_check(project_root: Path | None = None) -> dict[str, Any]:
    """檢查原始資料、套件與資料集結構，並寫出環境及資料稽核紀錄。"""
    root, config = load_config(project_root)
    seed = int(config["random_seed"])
    set_random_seed(seed)
    versions = package_versions()
    missing_packages = [
        name for name, version in versions.items() if version == "NOT INSTALLED"
    ]
    if missing_packages:
        raise ImportError(
            "Required packages are missing: "
            + ", ".join(missing_packages)
            + ". Install them with `python -m pip install -r requirements.txt`."
        )

    datasets = {
        "cross-sectional": (
            "cross_sectional_csv",
            "cross_sectional_shape",
            "cross_sectional_required_columns",
        ),
        "longitudinal": (
            "longitudinal_csv",
            "longitudinal_shape",
            "longitudinal_required_columns",
        ),
    }
    data_frames = {}
    check_rows = []
    for label, (path_key, shape_key, columns_key) in datasets.items():
        csv_path = resolve_path(root, config["paths"][path_key])
        frame = read_oasis_csv(csv_path)
        expected_shape = tuple(config["data_expectations"][shape_key])
        required_columns = config["data_expectations"][columns_key]
        missing_columns = [column for column in required_columns if column not in frame]
        if missing_columns:
            raise ValueError(
                f"{label} CSV is missing required columns: {missing_columns}"
            )
        shape_matches = frame.shape == expected_shape
        check_rows.append(
            {
                "dataset": label,
                "file": str(csv_path.relative_to(root)),
                "actual_rows": frame.shape[0],
                "actual_columns": frame.shape[1],
                "expected_shape": f"{expected_shape[0]} x {expected_shape[1]}",
                "shape_check": "PASS" if shape_matches else "WARN",
            }
        )
        data_frames[label] = frame

    import pandas as pd

    checks = pd.DataFrame(check_rows)
    cross_sectional = data_frames["cross-sectional"]
    subject_ids = cross_sectional["ID"].astype("string").str.extract(
        r"(OAS1_\d{4})", expand=False
    )
    if subject_ids.isna().any():
        raise ValueError("Cross-sectional data contains IDs without OAS1 subject codes")
    mr2_by_id = cross_sectional["ID"].astype("string").str.endswith("_MR2")
    mr2_by_delay = cross_sectional["Delay"].notna()
    source_audit = {
        "unique_subjects": int(subject_ids.nunique()),
        "mr2_rows_by_id": int(mr2_by_id.sum()),
        "mr2_rows_by_delay": int(mr2_by_delay.sum()),
        "mr2_marker_disagreements": int((mr2_by_id != mr2_by_delay).sum()),
        "mr2_rows_union": int((mr2_by_id | mr2_by_delay).sum()),
    }
    expected_subjects = int(
        config["data_expectations"]["cross_sectional_subjects"]
    )
    expected_mr2 = int(config["data_expectations"]["cross_sectional_mr2_rows"])
    source_audit["subject_count_check"] = (
        "PASS" if source_audit["unique_subjects"] == expected_subjects else "WARN"
    )
    source_audit["mr2_count_check"] = (
        "PASS" if source_audit["mr2_rows_union"] == expected_mr2 else "WARN"
    )
    source_audit["mr2_marker_check"] = (
        "PASS" if source_audit["mr2_marker_disagreements"] == 0 else "WARN"
    )
    print(f"Project: {config.get('project', {}).get('name', root.name)}")
    print(f"Root: {root}")
    print(f"Python: {platform.python_version()} ({sys.executable})")
    print(f"Random seed: {seed}")
    print("\nPackage versions:")
    print("\n".join(f"{name}: {version}" for name, version in versions.items()))
    print("\nDataset checks (shape differences are warnings):")
    print(checks.to_string(index=False))
    print("\nCross-sectional subject audit:")
    print(
        f"- Unique subjects: {source_audit['unique_subjects']} "
        f"(expected {expected_subjects}): {source_audit['subject_count_check']}"
    )
    print(
        f"- MR2 rows (ID or Delay): {source_audit['mr2_rows_union']} "
        f"(expected {expected_mr2}): {source_audit['mr2_count_check']}"
    )
    if source_audit["mr2_marker_disagreements"]:
        print(
            "- MR2 ID/Delay marker differences: "
            f"{source_audit['mr2_marker_disagreements']} "
            f"({source_audit['mr2_marker_check']}; either marker qualifies)"
        )
    for label, frame in data_frames.items():
        print(f"\n{label} dtypes:")
        print(frame.dtypes.astype(str).to_string())
        print(f"\n{label} missing-value counts:")
        print(frame.isna().sum().to_string())

    output_dir = resolve_path(root, config["paths"]["reproducibility_output"])
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    environment_lines = [
        f"Project: {config.get('project', {}).get('name', root.name)}",
        f"Timestamp (UTC): {timestamp}",
        f"Python: {platform.python_version()}",
        f"Executable: {sys.executable}",
        f"Platform: {platform.platform()}",
        f"Random seed: {seed}",
        "",
        "Package versions:",
        *[f"{name}: {version}" for name, version in versions.items()],
    ]
    (output_dir / "environment_snapshot.txt").write_text(
        "\n".join(environment_lines) + "\n", encoding="utf-8"
    )

    log_lines = [
        f"Setup check run (UTC): {timestamp}",
        f"Project root: {root}",
        f"Python: {platform.python_version()}",
        f"Random seed: {seed}",
        "",
        "Dataset checks:",
    ]
    for row in check_rows:
        log_lines.append(
            f"- {row['dataset']}: {row['actual_rows']} x {row['actual_columns']} "
            f"(expected {row['expected_shape']}): {row['shape_check']}"
        )
    log_lines.extend(
        [
            "",
            "Cross-sectional subject audit:",
            f"- Unique subjects: {source_audit['unique_subjects']} "
            f"(expected {expected_subjects}): {source_audit['subject_count_check']}",
            f"- MR2 rows by ID: {source_audit['mr2_rows_by_id']}",
            f"- MR2 rows by Delay: {source_audit['mr2_rows_by_delay']}",
            f"- MR2 rows by ID or Delay: {source_audit['mr2_rows_union']}",
            f"- MR2 marker disagreements: "
            f"{source_audit['mr2_marker_disagreements']}",
            f"- MR2 count check: {source_audit['mr2_count_check']}",
        ]
    )
    log_lines.extend(["", "Missing values and dtypes:"])
    for label, frame in data_frames.items():
        log_lines.append(f"- {label}: {frame.shape[0]} rows, {frame.shape[1]} columns")
        for column in frame.columns:
            log_lines.append(
                f"  {column}: dtype={frame[column].dtype}, "
                f"missing={int(frame[column].isna().sum())}"
            )
    log_lines.extend(["", "Package versions:"])
    log_lines.extend(f"- {name}: {version}" for name, version in versions.items())
    (output_dir / "run_log.txt").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )
    print(f"\nSaved reproducibility files to {output_dir}")
    return {
        "root": root,
        "config": config,
        "datasets": data_frames,
        "checks": checks,
        "source_audit": source_audit,
    }