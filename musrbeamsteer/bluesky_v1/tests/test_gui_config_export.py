"""JSON conversion for settings exported by the configuration GUI."""
from __future__ import annotations

from dataclasses import fields
import json

import pytest

from ..blueskysteercore.isis_dae import AcquisitionDuration
from ..blueskysteercore.musr_steering_main import SteeringConfig
from ..gui.config_export import _json_compatible, read_config_json, write_config_json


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


def test_json_import_round_trips_exported_settings(tmp_path):
    config = SteeringConfig()
    config.output_basename = "beam_test"
    config.export_video = True
    config.duration = AcquisitionDuration.seconds(2.5)
    config.metric.time_window_ns = (25.0, 12000.0)
    config.live_plot.axes = (0, 2)
    config.live_plot.asymmetry_time_window_ns = (10.0, 31000.0)
    path = tmp_path / "settings.json"
    write_config_json(config, str(path))

    imported = read_config_json(str(path))

    assert _json_compatible(imported) == json.loads(
        path.read_text(encoding="utf-8")
    )


def test_json_import_uses_default_timeout_for_legacy_pv_rows(tmp_path):
    settings = _json_compatible(SteeringConfig())
    settings["move_timeout_seconds"] = 12.5
    for row in settings["pv_df"]:
        row.pop("timeout")
    path = tmp_path / "legacy-settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")

    imported = read_config_json(str(path))

    assert imported.pv_df["timeout"].tolist() == [12.5] * len(imported.pv_df)


@pytest.mark.parametrize("basename", ["", ".", "..", "folder\\run", "run/name"])
def test_config_rejects_output_basename_that_is_not_a_filename_core(basename):
    config = SteeringConfig(output_basename=basename)

    with pytest.raises(ValueError, match="output_basename"):
        config.validate()


def test_json_import_rejects_unknown_settings(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"unknown_setting": true}', encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown settings fields"):
        read_config_json(str(path))
