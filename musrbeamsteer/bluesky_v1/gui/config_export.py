"""Export steering configuration values as portable JSON."""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
import json
from typing import Any

import pandas as pd


def _json_compatible(value):
    if isinstance(value, pd.DataFrame):
        return _json_compatible(value.to_dict(orient="records"))
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _json_compatible(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        return _json_compatible(value.item())
    return value


def write_config_json(config: Any, path: str) -> None:
    """Write all dataclass settings and PV rows to a JSON file."""
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(_json_compatible(config), stream, indent=2, allow_nan=False)
        stream.write("\n")
