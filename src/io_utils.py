from pathlib import Path
from typing import Any

import pandas as pd


def resolve_path(project_root: Path, configured_path: str) -> Path:
    """Resolve a config path relative to the project root."""
    path = Path(configured_path)
    if path.is_absolute():
        raise ValueError(f"Configured project paths must be relative: {configured_path}")
    return project_root / path


def read_oasis_csv(path: Path) -> pd.DataFrame:
    """Read an OASIS CSV while treating the source's missing-value markers as nulls."""
    if not path.is_file():
        raise FileNotFoundError(f"Required OASIS CSV was not found: {path}")
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        keep_default_na=True,
        na_values=["", "N/A", "NA", "NULL", "null"],
    )