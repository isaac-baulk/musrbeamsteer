"""Live GP minimum reporting, without EPICS or a hardware RunEngine."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from ..blueskysteercore import gp_kg_minimizer as gp
from ..blueskysteercore import bluesky_integration as integration
from ..blueskysteercore import musr_steering_main as steering
from .test_bluesky_integration import FakeMotor, fake_stubs, consume


def install_fake_bluesky(monkeypatch):
    bluesky = types.ModuleType("bluesky")
    bluesky.__path__ = []
    stubs = fake_stubs()
    bluesky.plan_stubs = stubs
    monkeypatch.setitem(sys.modules, "bluesky", bluesky)
    monkeypatch.setitem(sys.modules, "bluesky.plan_stubs", stubs)


def objective_records(records, first_set=False):
    return [record["metric"] for record in records]


def fake_acquire(positions):
    def acquire(x):
        positions.append(np.asarray(x).copy())
        if False:
            yield
        return {"metric": (float(x[0]) - 0.3) ** 2 + 0.002 * len(positions)}
    return acquire


def set_simple_gp(monkeypatch, *, warned_at=()):
    fit_calls = []

    def model_estimate(
        observations, bounds, *, random_state, n_points=8192, gp_prior=None
    ):
        fit_calls.append((len(observations), n_points, random_state))
        if len(observations) in warned_at:
            best = min(observations, key=lambda item: item.metric)
            return best.coordinate.copy(), best.metric, False, ("ConvergenceWarning: length_scale",)
        return np.array([0.31]), 0.0123, True, ()

    # Both modules import the model helper; patch both call sites.
    monkeypatch.setattr(gp, "_model_minimum_or_best_measurement", model_estimate)
    monkeypatch.setattr(integration, "_model_minimum_or_best_measurement", model_estimate)
    monkeypatch.setattr(gp, "gp_kg_next_coordinate",
                        lambda *args, **kwargs: (np.array([0.33]), 1.0, 0.03))
    return fit_calls


def test_bluesky_reports_best_and_model_after_every_sequential_measurement(monkeypatch, capsys):
    install_fake_bluesky(monkeypatch)
    fit_calls = set_simple_gp(monkeypatch)
    motor = FakeMotor(0.0)
    positions = []
    result = consume(integration.minimize_plan(
        [motor], [(-1.0, 1.0)], fake_acquire(positions), objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=5, final_position="last",
        minimum_estimate_points=64, verbose=True,
    ))
    out = capsys.readouterr().out
    assert "  1: x=[0.]" in out
    assert "estimated minimum pending (collecting initial design)" in out
    # The model becomes available after the full initial design at measurement 3.
    assert out.count("best measured minimum:") == 3
    assert out.count("GP estimated minimum:") == 3
    assert "x=[0.31], predicted_metric=0.0123" in out
    assert [count for count, points, seed in fit_calls].count(3) == 1
    assert [points for count, points, seed in fit_calls if points == 64] == [64, 64, 64]
    assert result.n_measurements == len(positions) == 5
    assert motor.value == pytest.approx(float(positions[-1][0]))


def test_bluesky_position_reports_use_each_motor_precision(monkeypatch, capsys):
    install_fake_bluesky(monkeypatch)

    def model_estimate(*args, **kwargs):
        return np.array([0.314159, 0.271828]), 0.0123, True, ()

    monkeypatch.setattr(gp, "_model_minimum_or_best_measurement", model_estimate)
    monkeypatch.setattr(integration, "_model_minimum_or_best_measurement", model_estimate)
    monkeypatch.setattr(
        gp, "gp_kg_next_coordinate",
        lambda *args, **kwargs: (np.array([0.336789, 0.29999]), 1.0, 0.03),
    )
    positions = []
    result = consume(integration.minimize_plan(
        [FakeMotor(0.0), FakeMotor(0.0)],
        [(0.0, 1.0), (0.0, 1.0)],
        fake_acquire(positions),
        objective_records,
        initial_coordinates=[(0.123456, 0.98765), (0.4, 0.3)],
        initial_repeats=2,
        max_measurements=4,
        precisions=[2, 1],
        final_position="last",
        minimum_estimate_points=64,
        verbose=2,
    ))

    out = capsys.readouterr().out
    assert "x=[0.12, 1.0]" in out
    assert "best measured minimum: x=[0.40, 0.3]" in out
    assert "GP estimated minimum: x=[0.31, 0.3]" in out
    assert "next=[0.34, 0.3]" in out
    assert "Final GP posterior-mean minimum: x=[0.31, 0.3]" in out
    assert result.n_measurements == len(positions) == 4


def test_uncertainty_report_rounds_positions_to_pv_precision():
    result = gp.OptimumUncertainty(
        coordinate=np.array([0.314159]),
        std=np.array([0.00456]),
        covariance=np.array([[0.0000208]]),
        ci68=np.array([[0.31, 0.32]]),
        ci95=np.array([[0.30, 0.33]]),
        loss_window=np.array([[0.3131, 0.3159]]),
        loss_fraction=0.01,
        edge_fraction=0.0,
        n_samples=100,
    )

    report = gp.format_optimum_uncertainty(
        ["motor"], result, final_position=[0.123456], precisions=[2]
    )

    assert "0.31" in report
    assert "0.00" in report
    assert "[0.31, 0.32]" in report
    assert "0.12" in report


def test_uncertainty_report_shows_plateau_as_range_without_sigma():
    result = gp.OptimumUncertainty(
        coordinate=np.array([0.5]),
        std=np.array([0.2]),
        covariance=np.array([[0.04]]),
        ci68=np.array([[0.3, 0.7]]),
        ci95=np.array([[0.1, 0.9]]),
        loss_window=np.array([[0.3, 0.7]]),
        loss_fraction=0.01,
        edge_fraction=0.0,
        n_samples=100,
    )

    report = gp.format_optimum_uncertainty(
        ["motor"],
        result,
        range_dimensions=[True],
        precisions=[2],
    )
    row = report.splitlines()[1]

    assert "[0.30, 0.70]" in row
    assert "range" in row
    assert "0.20" not in row


def test_plateau_aware_position_uses_window_centre_for_flat_dimension():
    uncertainty = gp.OptimumUncertainty(
        coordinate=np.array([0.0]),
        std=np.array([0.2]),
        covariance=np.array([[0.04]]),
        ci68=np.array([[-0.2, 0.2]]),
        ci95=np.array([[-0.4, 0.4]]),
        loss_window=np.array([[-0.6, 0.8]]),
        loss_fraction=0.01,
        edge_fraction=0.0,
        n_samples=100,
    )

    position, range_dimensions = steering._plateau_aware_position(
        [-0.5], [(-1.0, 1.0)], [2], uncertainty, enabled=True
    )

    assert position[0] == pytest.approx(0.1)
    assert range_dimensions.tolist() == [True]


def test_final_position_is_moved_inside_search_bounds_even_when_disabled():
    position, range_dimensions = steering._plateau_aware_position(
        [1.0], [(-1.0, 1.0)], [2], None, enabled=False
    )

    assert position[0] == pytest.approx(0.99)
    assert -1.0 < position[0] < 1.0
    assert range_dimensions.tolist() == [False]


def test_edge_limited_dimension_uses_window_centre_only_when_enabled():
    uncertainty = gp.OptimumUncertainty(
        coordinate=np.array([1.0]),
        std=np.array([0.3]),
        covariance=np.array([[0.09]]),
        ci68=np.array([[0.7, 1.0]]),
        ci95=np.array([[0.4, 1.0]]),
        loss_window=np.array([[0.8, 1.0]]),
        loss_fraction=0.01,
        edge_fraction=0.11,
        n_samples=100,
    )

    centred, ranges = steering._plateau_aware_position(
        [0.4], [(-1.0, 1.0)], [2], uncertainty, enabled=True
    )
    unchanged, ranges_when_disabled = steering._plateau_aware_position(
        [0.4], [(-1.0, 1.0)], [2], uncertainty, enabled=False
    )

    assert centred[0] == pytest.approx(0.9)
    assert unchanged[0] == pytest.approx(0.4)
    assert ranges.tolist() == [True]
    assert ranges_when_disabled.tolist() == [True]


def test_final_gp_minimum_is_reported_and_can_be_selected_as_destination(
    monkeypatch, capsys
):
    install_fake_bluesky(monkeypatch)
    set_simple_gp(monkeypatch)
    motor = FakeMotor(0.0)
    positions = []
    result = consume(integration.minimize_plan(
        [motor], [(-1.0, 1.0)], fake_acquire(positions), objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=5, final_position="model", verbose=1,
    ))

    out = capsys.readouterr().out
    assert "Final GP posterior-mean minimum: x=[0.31], predicted_metric=0.0123" in out
    assert "Moving to GP posterior-mean minimum for confirmation: x=[0.31]" in out
    assert "GP-minimum confirmation:" in out
    assert "GP minimum confirmed; keeping the motors there." in out
    assert result.model_fit_ok
    assert result.n_measurements == len(positions) == 5
    assert motor.value == pytest.approx(0.31)


def test_worse_gp_confirmation_returns_to_best_measured(monkeypatch, capsys):
    install_fake_bluesky(monkeypatch)
    set_simple_gp(monkeypatch)
    motor = FakeMotor(0.0)
    positions = []

    def acquire(x):
        positions.append(np.asarray(x).copy())
        metric = (
            1.0
            if np.isclose(x[0], 0.31)
            else (float(x[0]) - 0.3) ** 2 + 0.002 * len(positions)
        )
        if False:
            yield
        return {"metric": metric}

    result = consume(integration.minimize_plan(
        [motor], [(-1.0, 1.0)], acquire, objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=5, final_position="model", verbose=1,
    ))

    out = capsys.readouterr().out
    best = min(result.observations[:-1], key=lambda observation: observation.metric)
    assert "GP minimum confirmation was worse than expected" in out
    assert "returning to the best measured point" in out
    assert result.n_measurements == len(positions) == 5
    assert motor.value == pytest.approx(best.coordinate[0])


def test_model_final_position_requires_confirmation_budget(monkeypatch):
    install_fake_bluesky(monkeypatch)

    with pytest.raises(ValueError, match="reserve a confirmation measurement"):
        consume(integration.minimize_plan(
            [FakeMotor(0.0)], [(-1.0, 1.0)], fake_acquire([]),
            objective_records, max_measurements=2, final_position="model",
            verbose=False,
        ))


def test_noise_multiplier_derives_accuracy_from_initial_repeats(monkeypatch, capsys):
    install_fake_bluesky(monkeypatch)
    set_simple_gp(monkeypatch)
    monkeypatch.setattr(
        gp, "gp_kg_next_coordinate",
        lambda *args, **kwargs: (np.array([0.33]), 0.002, 0.03),
    )
    positions = []
    result = consume(integration.minimize_plan(
        [FakeMotor(0.0)], [(-1.0, 1.0)], fake_acquire(positions), objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=5, accuracy_noise_multiplier=2.0,
        final_position="last", verbose=1,
    ))
    out = capsys.readouterr().out
    expected_noise = 0.002 / np.sqrt(2.0)
    assert f"Noise-derived accuracy: {2 * expected_noise:.6g}" in out
    assert result.n_measurements == len(positions) == 3
    assert result.converged


def test_bluesky_repeats_best_point_from_initial_design(monkeypatch):
    install_fake_bluesky(monkeypatch)
    monkeypatch.setattr(
        integration, "_model_minimum_or_best_measurement",
        lambda observations, bounds, **kwargs: (np.array([0.3]), 0.0, True, ()),
    )
    positions = []
    result = consume(integration.minimize_plan(
        [FakeMotor(0.0)], [(-1.0, 1.0)], fake_acquire(positions), objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=3, final_position="last", verbose=False,
    ))

    np.testing.assert_allclose(np.asarray(positions), [[0.0], [0.5], [0.5]])
    assert result.n_measurements == 3


def test_sync_repeats_best_point_from_initial_design(monkeypatch):
    monkeypatch.setattr(
        gp, "_model_minimum_or_best_measurement",
        lambda observations, bounds, **kwargs: (np.array([0.3]), 0.0, True, ()),
    )
    positions = []

    def get_measurement(x):
        positions.append(np.asarray(x).copy())
        return {"metric": (float(x[0]) - 0.3) ** 2 + 0.002 * len(positions)}

    result = gp.search_minimum(
        1e-4, [(-1.0, 1.0)], get_measurement, objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=3, verbose=False,
    )

    np.testing.assert_allclose(np.asarray(positions), [[0.0], [0.5], [0.5]])
    assert result.n_measurements == 3


def test_warned_model_never_reports_untrusted_prediction(monkeypatch, capsys):
    install_fake_bluesky(monkeypatch)
    set_simple_gp(monkeypatch, warned_at=(3,))
    positions = []
    consume(integration.minimize_plan(
        [FakeMotor(0.0)], [(-1, 1)], fake_acquire(positions), objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=4, final_position="last", verbose=True,
    ))
    out = capsys.readouterr().out
    assert "estimated minimum: best measured (GP fit warning; model prediction not trusted)" in out
    assert out.count("GP estimated minimum:") == 1
    assert out.count("best measured minimum:") == 2
    assert len(positions) == 4


def test_sync_minimum_estimates_after_each_new_point(monkeypatch, capsys):
    fit_calls = set_simple_gp(monkeypatch)
    measured = []

    def get_measurement(x):
        measured.append(np.asarray(x).copy())
        return {"metric": (float(x[0]) - 0.3) ** 2 + len(measured) * .0001}

    gp.search_minimum(
        1e-4, [(-1, 1)], get_measurement, objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=5, minimum_estimate_points=32, verbose=True,
    )
    out = capsys.readouterr().out
    assert out.count("GP estimated minimum:") == 3
    assert [points for count, points, seed in fit_calls if points == 32] == [32, 32, 32]
    assert len(measured) == 5


def test_silent_bluesky_does_not_fit_extra_progress_models(monkeypatch):
    install_fake_bluesky(monkeypatch)
    fit_calls = set_simple_gp(monkeypatch)
    positions = []
    consume(integration.minimize_plan(
        [FakeMotor(0.0)], [(-1, 1)], fake_acquire(positions), objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=4, final_position="last", verbose=False,
    ))
    assert len(positions) == 4
    # Only the required final model evaluation, not once per acquisition.
    assert len(fit_calls) == 1
    assert fit_calls[0][1] == 8192


def test_rejects_invalid_progress_resolution_without_hardware_moves(monkeypatch):
    install_fake_bluesky(monkeypatch)
    def fail_acquire(x):
        raise AssertionError("acquisition must not happen")
        yield
    for n in (0, 1, -1, 1.5, True, 65537):
        with pytest.raises(ValueError, match="minimum_estimate_points"):
            consume(integration.minimize_plan(
                [FakeMotor(0.0)], [(-1, 1)], fail_acquire, objective_records,
                minimum_estimate_points=n, verbose=False,
            ))


def test_bluesky_verbose_level_one_reports_best_without_extra_gp_fits(monkeypatch, capsys):
    install_fake_bluesky(monkeypatch)
    fit_calls = set_simple_gp(monkeypatch)
    positions = []
    result = consume(integration.minimize_plan(
        [FakeMotor(0.0)], [(-1.0, 1.0)], fake_acquire(positions), objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=5, final_position="last", verbose=1,
    ))
    out = capsys.readouterr().out
    assert "best measured minimum:" in out
    assert out.count("best measured minimum:") == 3
    assert "GP estimated minimum:" not in out
    assert "next=" not in out
    assert "estimated minimum pending" in out
    assert [n for _, n, _ in fit_calls] == [8192]
    assert result.n_measurements == 5


def test_sync_verbose_level_one_reports_best_without_extra_gp_fits(monkeypatch, capsys):
    fit_calls = set_simple_gp(monkeypatch)
    records = []

    def get_measurement(x):
        records.append(x.copy())
        return {"metric": float((x[0] - 0.3) ** 2 + .001 * len(records))}

    result = gp.search_minimum(
        1e-4, [(-1, 1)], get_measurement, objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=5, verbose=1,
    )
    out = capsys.readouterr().out
    assert out.count("best measured minimum:") == 3
    assert "GP estimated minimum:" not in out
    assert "next=" not in out
    assert [n for _, n, _ in fit_calls] == [8192]
    assert result.n_measurements == len(records) == 5


def test_numeric_level_two_retains_gp_diagnostics(monkeypatch, capsys):
    install_fake_bluesky(monkeypatch)
    fit_calls = set_simple_gp(monkeypatch)
    positions = []
    consume(integration.minimize_plan(
        [FakeMotor(0.0)], [(-1, 1)], fake_acquire(positions), objective_records,
        initial_coordinates=[(0.0,), (0.5,)], initial_repeats=2,
        max_measurements=4, final_position="last", verbose=2,
        minimum_estimate_points=16,
    ))
    out = capsys.readouterr().out
    assert "GP estimated minimum:" in out
    assert "next=" in out
    assert [n for _, n, _ in fit_calls if n == 16] == [16, 16]


def test_verbose_levels_are_validated_before_move(monkeypatch):
    install_fake_bluesky(monkeypatch)
    for bad in (-1, 3, 1.5, None, "full"):
        with pytest.raises(ValueError, match="verbose must be"):
            consume(integration.minimize_plan(
                [FakeMotor(0.0)], [(-1, 1)], fake_acquire([]), objective_records,
                verbose=bad,
            ))
        with pytest.raises(ValueError, match="verbose must be"):
            gp.search_minimum(1e-4, [(-1, 1)], lambda x: None,
                              objective_records, verbose=bad)
    assert gp._validate_verbose(False) == 0
    assert gp._validate_verbose(True) == 2


def test_stage_gp_fit_report_includes_length_scales_sigma_and_snr():
    result = gp.SearchResult(
        coordinate=np.array([0.25, -0.5]),
        value=1.0,
        estimated_noise_std=0.5,
        n_measurements=10,
        converged=True,
        observations=[],
        kg=0.1,
        gp_prior=gp.GPPrior(
            length_scales=np.array([1.25, np.nan]),
            signal_variance=4.0,
        ),
    )

    line, data = steering._stage_gp_fit_report(
        0,
        "steering",
        ["musr_steering_1", "musr_steering_2"],
        result,
    )

    assert "Stage 1 (steering) fitted GP" in line
    assert "musr_steering_1=1.25" in line
    assert "musr_steering_2=n/a" in line
    assert "sigma=2" in line
    assert "noise_sigma=0.5" in line
    assert "SNR=4" in line
    assert data["length_scales"] == {
        "musr_steering_1": 1.25,
        "musr_steering_2": None,
    }
    assert data["sigma"] == 2.0
    assert data["noise_sigma"] == 0.5
    assert data["snr"] == 4.0
