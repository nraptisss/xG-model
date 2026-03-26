"""File IO helpers used by training and pipeline scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def ensure_directory(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file into a dictionary."""
    if yaml is None:
        raise ImportError("PyYAML is required to read configuration files.")

    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("Expected the YAML file to contain a mapping at the top level.")
    return data


def save_dataframe(frame: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    """Persist a DataFrame to parquet or CSV based on the file extension."""
    destination = Path(path)
    ensure_directory(destination.parent)

    if destination.suffix.lower() == ".parquet":
        frame.to_parquet(destination, index=index)
    elif destination.suffix.lower() == ".csv":
        frame.to_csv(destination, index=index)
    else:
        raise ValueError(f"Unsupported file type for {destination}. Use .parquet or .csv.")

    return destination
