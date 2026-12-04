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
    """Find the project root from the current directory or a descendant."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "config.yaml").is_file() and (candidate / "data").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate project root (expected config.yaml and data/ in this "
        "directory or one of its parents)."
    )


def load_config(project_root: Path | None = None) -> tuple[Path, dict[str, Any]]:
    root = find_project_root(project_root)
    config_path = root / "config.yaml"
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")
    return root, config


def set_random_seed(seed: int) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)


def package_versions() -> dict[str, str]:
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
    print(f"Project: {config.get('project', {}).get('name', root.name)}")
    print(f"Root: {root}")
    print(f"Python: {platform.python_version()} ({sys.executable})")
    print(f"Random seed: {seed}")
    print("\nPackage versions:")
    print("\n".join(f"{name}: {version}" for name, version in versions.items()))
    print("\nDataset checks (shape differences are warnings):")
    print(checks.to_string(index=False))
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
    return {"root": root, "config": config, "datasets": data_frames, "checks": checks}