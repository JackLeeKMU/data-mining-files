"""集中處理專案相對路徑與 OASIS CSV 讀取規則。"""

from pathlib import Path
from typing import Any

import pandas as pd


def resolve_path(project_root: Path, configured_path: str) -> Path:
    """將設定檔中的相對路徑解析為相對於專案根目錄的絕對路徑。"""
    path = Path(configured_path)
    if path.is_absolute():
        raise ValueError(f"Configured project paths must be relative: {configured_path}")
    return project_root / path


def read_oasis_csv(path: Path) -> pd.DataFrame:
    """以 UTF-8 讀取 OASIS CSV，並統一將常見缺值標記轉成空值。"""
    if not path.is_file():
        raise FileNotFoundError(f"Required OASIS CSV was not found: {path}")
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        keep_default_na=True,
        na_values=["", "N/A", "NA", "NULL", "null"],
    )