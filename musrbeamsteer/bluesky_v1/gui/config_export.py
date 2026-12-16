"""Export steering configuration values as portable JSON."""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
import json
from typing import Any

import pandas as pd

from ..blueskysteercore.isis_dae import AcquisitionDuration
from ..blueskysteercore.musr_steering_main import (
    LivePlotConfig,
    MetricConfig,
    SteeringConfig,
    SyntheticConfig,
)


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


def _read_dataclass(config_type: type[Any], data: Any, name: str) -> Any:
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be a JSON object")
    valid_fields = {field.name for field in fields(config_type)}
    unknown_fields = data.keys() - valid_fields
    if unknown_fields:
        raise ValueError(f"Unknown {name} fields: {sorted(unknown_fields)}")
    return config_type(**data)


def read_config_json(path: str) -> SteeringConfig:
    """Load and validate settings exported by :func:`write_config_json`."""
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("Settings file must contain a JSON object")

    valid_fields = {field.name for field in fields(SteeringConfig)}
    unknown_fields = data.keys() - valid_fields
    if unknown_fields:
        raise ValueError(f"Unknown settings fields: {sorted(unknown_fields)}")

    values = dict(data)
    if "duration" in values:
        duration = values["duration"]
        if not isinstance(duration, dict):
            raise ValueError("duration must be a JSON object")
        try:
            values["duration"] = AcquisitionDuration(**duration)
        except TypeError as exc:
            raise ValueError(f"Invalid duration settings: {exc}") from exc
    if "pv_df" in values:
        rows = values["pv_df"]
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("pv_df must be a JSON array of row objects")
        default_timeout = values.get("move_timeout_seconds", 30.0)
        values["pv_df"] = pd.DataFrame(
            [
                {
                    **row,
                    "timeout": row.get("timeout", default_timeout),
                    **(
                        {"safe_bounds": tuple(row["safe_bounds"])}
                        if "safe_bounds" in row else {}
                    ),
                }
                for row in rows
            ]
        )
    if "optimisation_stages" in values:
        stages = values["optimisation_stages"]
        if not isinstance(stages, list):
            raise ValueError("optimisation_stages must be a JSON array")
        values["optimisation_stages"] = tuple(tuple(stage) for stage in stages)

    if "metric" in values:
        if not isinstance(values["metric"], dict):
            raise ValueError("metric must be a JSON object")
        metric = dict(values["metric"])
        if "time_window_ns" in metric:
            metric["time_window_ns"] = tuple(metric["time_window_ns"])
        values["metric"] = _read_dataclass(MetricConfig, metric, "metric")
    if "synthetic" in values:
        values["synthetic"] = _read_dataclass(
            SyntheticConfig, values["synthetic"], "synthetic"
        )
    if "live_plot" in values:
        if not isinstance(values["live_plot"], dict):
            raise ValueError("live_plot must be a JSON object")
        live_plot = dict(values["live_plot"])
        for field_name in ("axes", "asymmetry_time_window_ns"):
            if live_plot.get(field_name) is not None:
                live_plot[field_name] = tuple(live_plot[field_name])
        values["live_plot"] = _read_dataclass(
            LivePlotConfig, live_plot, "live_plot"
        )

    config = SteeringConfig(**values)
    config.validate()
    return config
