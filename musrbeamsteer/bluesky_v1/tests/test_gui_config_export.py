"""JSON conversion for settings exported by the configuration GUI."""
from __future__ import annotations

from dataclasses import fields
import json

from ..blueskysteercore.musr_steering_main import SteeringConfig
from ..gui.config_export import write_config_json


def test_json_export_includes_all_config_fields_and_nested_values(tmp_path):
    config = SteeringConfig()
    path = tmp_path / "settings.json"
    write_config_json(config, str(path))
    exported = json.loads(path.read_text(encoding="utf-8"))

    assert set(exported) == {field.name for field in fields(config)}
    assert exported["duration"] == {"unit": "events", "value": 1_000_000}
    assert exported["final_position"] == "best_measured"
    assert exported["minimum_adaptive_points"] == 0
    assert exported["minimum_consecutive_stopping_measurements"] == 0
    assert exported["optimisation_stages"][0] == ["steering", 0.01, "sobol"]
    assert len(exported["pv_df"]) == len(config.pv_df)
    assert isinstance(exported["pv_df"][0]["safe_bounds"], list)
    assert exported["metric"]["time_window_ns"] == [0.0, 30000.0]
