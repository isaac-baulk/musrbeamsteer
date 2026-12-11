"""Gaussian operator-centred initial sampling without hardware access."""
from __future__ import annotations

import numpy as np
import pytest

from ..blueskysteercore.gp_kg_minimizer import gaussian_initial_coordinates
from musrbeamsteer.bluesky_v1.blueskysteercore import musr_steering_main as example

BOUNDS = ((-0.5, 0.5), (-1.5, 1.5))
STEERING_OFFSETS = {"musr_steering_1": 0.4, "musr_steering_2": 0.4}


def test_real_musr_example_configuration_matches_operator_values():
    assert example.USE_SYNTHETIC_DATA
    assert example.USE_SYNTHETIC_MOTORS
    steering = example.PV_DF[example.PV_DF["type"] == "steering"]
    assert steering["setpoint_pv"].tolist() == [
        "IN:MUSR:KEPCO_04:CURRENT:SP",
        "IN:MUSR:KEPCO_05:CURRENT:SP",
    ]
    assert steering["readback_pv"].tolist() == [
        "IN:MUSR:KEPCO_04:CURRENT",
        "IN:MUSR:KEPCO_05:CURRENT",
    ]
    assert steering["safe_bounds"].tolist() == [(-0.5, 0.5), (-1.5, 1.5)]
    assert steering["tolerance"].tolist() == [0.01, 0.01]
    assert steering["precision"].tolist() == [3, 3]
    assert example.CENTER == [0.1, -0.3, 0.0, 0.0, 60.0]
    assert example.CURVATURE == [3.0, 3.0, 1.0, 1.0, 0.001]
    assert example.METRIC_TIME_WINDOW_NS == (0., 30000.)
    assert example.METRIC_REBIN == 1
    assert example.MAX_MEASUREMENTS == 50
    assert example.VERBOSE == 2
    assert example.DURATION.unit.value == 'events'
    assert example.DURATION.value == 1_000_000
def test_reproducible_gaussian_design_avoids_boundary_and_quantises():
    points = gaussian_initial_coordinates(BOUNDS, [0.1, -0.3],
        edge_margin_fraction=.02, precisions=[3, 3], random_state=20261023)
    copy = gaussian_initial_coordinates(BOUNDS, [0.1, -0.3],
        edge_margin_fraction=.02, precisions=[3, 3], random_state=20261023)
    assert len(points) == 5  # 1 + 2*N, first is repeated by the optimiser
    assert len({tuple(x) for x in points}) == len(points)
    assert np.allclose(points, copy)
    assert any(not np.allclose(p, [0.1, -.3]) for p in points)
    # 2% of the full span must be excluded at each side.
    assert all(-.48 < x[0] < .48 and -1.44 < x[1] < 1.44 for x in points)
    assert all(np.allclose(x * 1000, np.round(x * 1000)) for x in points)


def test_warm_start_is_first_point_and_may_be_at_safe_bound():
    points = gaussian_initial_coordinates(
        BOUNDS, [0.5, 0.0], edge_margin_fraction=.02,
        precisions=[3, 3], random_state=2026, include_initial_guess=True,
    )
    assert np.array_equal(points[0], [0.5, 0.0])
    assert len({tuple(point) for point in points}) == len(points)
    assert all(-.48 < point[0] < .48 and -1.44 < point[1] < 1.44
               for point in points[1:])


def test_steering_stage_uses_five_point_cross_at_initial_guess():
    points = example._initial_coordinates_for_stage(
        ["musr_steering_1", "musr_steering_2"],
        BOUNDS,
        [0.0, 0.0],
        [3, 3],
        edge_margin_fraction=0.1,
        steering_offsets=STEERING_OFFSETS,
        random_state=2026,
        initial_shape="cross",
    )
    expected = {
        (0.0, 0.0),
        (-0.4, 0.0),
        (0.4, 0.0),
        (0.0, -0.4),
        (0.0, 0.4),
    }
    assert len(points) == 5
    assert np.array_equal(points[0], [0.0, 0.0])
    assert {tuple(point) for point in points} == expected
    assert all(
        -0.5 <= point[0] <= 0.5 and -1.5 <= point[1] <= 1.5
        for point in points
    )


def test_steering_grid_initial_design_has_nine_points():
    points = example._initial_coordinates_for_stage(
        ["musr_steering_1", "musr_steering_2"],
        BOUNDS,
        [0.0, -0.3],
        [3, 3],
        edge_margin_fraction=0.1,
        steering_offsets=STEERING_OFFSETS,
        random_state=2026,
        initial_shape="grid",
    )
    expected = {
        (x, y)
        for x in (-0.4, 0.0, 0.4)
        for y in (-0.7, -0.3, 0.1)
    }
    assert len(points) == 9
    assert np.array_equal(points[0], [0.0, -0.3])
    assert {tuple(point) for point in points} == expected


def test_sobol_initial_design_has_five_points_per_dimension():
    kwargs = dict(
        motor_names=["focus_x", "focus_y"],
        bounds=BOUNDS,
        initial_center=[0.1, -0.3],
        precisions=[3, 3],
        edge_margin_fraction=0.1,
        steering_offsets=STEERING_OFFSETS,
        random_state=2026,
        initial_shape="sobol",
    )
    points = example._initial_coordinates_for_stage(**kwargs)
    repeat = example._initial_coordinates_for_stage(**kwargs)

    assert len(points) == 10
    assert np.asarray(points).shape == (10, 2)
    assert np.array_equal(points, repeat)
    assert len({tuple(point) for point in points}) == 10
    assert all(-0.4 <= point[0] <= 0.4 for point in points)
    assert all(-1.2 <= point[1] <= 1.2 for point in points)
    assert all(np.allclose(point * 1000, np.round(point * 1000)) for point in points)


def test_even_initial_design_has_five_spaced_points_in_one_dimension():
    points = example._initial_coordinates_for_stage(
        ["focus_x"],
        [(-0.5, 0.5)],
        [0.1],
        [3],
        edge_margin_fraction=0.1,
        steering_offsets=STEERING_OFFSETS,
        random_state=2026,
        initial_shape="even",
    )

    assert len(points) == 5
    assert np.allclose(np.asarray(points).ravel(), [-0.4, -0.2, 0.0, 0.2, 0.4])


def test_even_initial_design_requires_one_motor():
    with pytest.raises(ValueError, match="exactly one motor"):
        example._initial_coordinates_for_stage(
            ["focus_x", "focus_y"],
            BOUNDS,
            [0.0, -0.3],
            [3, 3],
            edge_margin_fraction=0.1,
            steering_offsets=STEERING_OFFSETS,
            random_state=2026,
            initial_shape="even",
        )


def test_default_first_steering_stage_uses_grid():
    config = example.SteeringConfig()
    config.validate()
    assert config.optimisation_stages[0] == (
        "steering",
        1.0,
        "grid",
    )


def test_interstage_gp_warm_start_is_disabled_by_default():
    config = example.SteeringConfig()
    assert not config.warm_start_gp
    assert not config.trust_region


def test_final_position_defaults_to_best_measured_and_is_validated():
    config = example.SteeringConfig()
    assert config.final_position == "best_measured"
    config.validate()

    config.final_position = "posterior_mean"
    with pytest.raises(ValueError, match="final_position"):
        config.validate()


def test_legacy_stage_without_shape_remains_valid():
    example.SteeringConfig(
        optimisation_stages=(("steering", 1.0),)
    ).validate()


def test_optimisation_stage_rejects_unknown_initial_shape():
    config = example.SteeringConfig(
        optimisation_stages=(("steering", 1.0, "spiral"),)
    )
    with pytest.raises(ValueError, match="Invalid initial coordinate shape"):
        config.validate()


def test_grid_shape_requires_two_steering_motors():
    config = example.SteeringConfig(
        optimisation_stages=(("focusing", 1.0, "grid"),)
    )
    with pytest.raises(ValueError, match="exactly two steering motors"):
        config.validate()


def test_even_shape_requires_single_motor_selector():
    config = example.SteeringConfig(
        optimisation_stages=(("steering", 1.0, "even"),)
    )
    with pytest.raises(ValueError, match="exactly one motor"):
        config.validate()


@pytest.mark.parametrize(
    "setting,value",
    [
        ("minimum_adaptive_points", -1),
        ("minimum_consecutive_stopping_measurements", True),
    ],
)
def test_stopping_measurement_counts_are_validated(setting, value):
    config = example.SteeringConfig(**{setting: value})
    with pytest.raises(ValueError, match=setting):
        config.validate()


def test_focusing_stage_accepts_cross_with_quarter_range_offsets():
    example.SteeringConfig(
        optimisation_stages=(("focusing", 1.0, "cross"),)
    ).validate()
    points = example._initial_coordinates_for_stage(
        ["focus_x", "focus_y"],
        BOUNDS,
        [0.0, -0.3],
        [3, 3],
        edge_margin_fraction=0.1,
        steering_offsets=STEERING_OFFSETS,
        random_state=2026,
        initial_shape="cross",
    )
    assert len(points) == 5
    assert {tuple(point) for point in points} == {
        (0.0, -0.3),
        (-0.25, -0.3),
        (0.25, -0.3),
        (0.0, -1.05),
        (0.0, 0.45),
    }


def test_steering_cross_shrinks_offsets_near_safe_bound():
    points = example._initial_coordinates_for_stage(
        ["musr_steering_1", "musr_steering_2"],
        BOUNDS,
        [0.45, 0.0],
        [3, 3],
        edge_margin_fraction=0.1,
        steering_offsets=STEERING_OFFSETS,
        random_state=2026,
        initial_shape="cross",
    )
    assert np.array_equal(points[0], [0.45, 0.0])
    assert len(points) == 5
    assert {tuple(point) for point in points} == {
        (0.45, 0.0),
        (0.4, 0.0),
        (0.5, 0.0),
        (0.45, -0.4),
        (0.45, 0.4),
    }


def test_steering_cross_shrinks_offsets_symmetrically_to_bounds():
    points = example._initial_coordinates_for_stage(
        ["musr_steering_1", "musr_steering_2"],
        BOUNDS,
        [0.35, 0.0],
        [3, 3],
        edge_margin_fraction=0.1,
        steering_offsets=STEERING_OFFSETS,
        random_state=2026,
        initial_shape="cross",
    )
    x_levels = sorted({point[0] for point in points})
    assert len(points) == 5
    assert x_levels == [0.2, 0.35, 0.5]
    assert np.array_equal(points[0], [0.35, 0.0])


def test_steering_cross_requires_room_for_distinct_points():
    with pytest.raises(ValueError, match="five-point cross"):
        example._initial_coordinates_for_stage(
            ["musr_steering_1", "musr_steering_2"],
            BOUNDS,
            [0.5, 0.0],
            [3, 3],
            edge_margin_fraction=0.1,
            steering_offsets=STEERING_OFFSETS,
            random_state=2026,
            initial_shape="cross",
        )


def test_other_stages_keep_gaussian_initial_design():
    points = example._initial_coordinates_for_stage(
        ["musr_focusing_1", "musr_focusing_2"],
        BOUNDS,
        [0.1, -0.3],
        [3, 3],
        edge_margin_fraction=0.1,
        steering_offsets=STEERING_OFFSETS,
        random_state=2026,
        initial_shape="gaussian",
    )
    assert len(points) == 5
    assert np.array_equal(points[0], [0.1, -0.3])


def test_repeated_steering_stage_uses_cross_at_best_measured_center():
    points = example._initial_coordinates_for_stage(
        ["musr_steering_1", "musr_steering_2"],
        BOUNDS,
        [0.1, -0.3],
        [3, 3],
        edge_margin_fraction=0.1,
        steering_offsets=STEERING_OFFSETS,
        random_state=2026,
        initial_shape="cross",
    )
    assert len(points) == 5
    assert np.array_equal(points[0], [0.1, -0.3])
    assert {tuple(point) for point in points} == {
        (0.1, -0.3),
        (-0.3, -0.3),
        (0.5, -0.3),
        (0.1, -0.7),
        (0.1, 0.1),
    }


def test_n_dimensional_samples_follow_nearest_edge_over_three():
    # Non-symmetric guess means each axis has a distinct standard deviation.
    bounds = [(0., 6.), (-3., 7.), (-2., 2.)]
    guess = [1., 5., 0.5]
    sigma = np.minimum(np.asarray(guess) - np.asarray(bounds)[:, 0],
                       np.asarray(bounds)[:, 1] - np.asarray(guess)) / 3
    assert np.allclose(sigma, [1/3, 2/3, 1.5/3])
    points = np.asarray(gaussian_initial_coordinates(bounds, guess,
        n_points=2000, edge_margin_fraction=0, random_state=123))
    assert points.shape == (2000, 3)
    # The extreme tails are truncated by the bounds: tolerate some decrease.
    assert np.allclose(points.mean(axis=0), guess, atol=.08)
    assert np.allclose(points.std(axis=0), sigma, rtol=.15)
    assert np.all(points > np.asarray(bounds)[:, 0])
    assert np.all(points < np.asarray(bounds)[:, 1])


@pytest.mark.parametrize('guess', [
    [0.5, 0.0],  # boundary
    [0.49, 0.0],  # in restricted 2% edge margin
    [0.0, 1.49],
    [0.0],
    [np.nan, 0.0],
    [np.inf, 0.0],
])
def test_reject_unsafe_initial_guess(guess):
    with pytest.raises(ValueError):
        gaussian_initial_coordinates(BOUNDS, guess)


@pytest.mark.parametrize('extra', [
    {'edge_margin_fraction': .5},
    {'edge_margin_fraction': -0.1},
    {'n_points': 0},
    {'n_points': True},
    {'precisions': [0]},
])
def test_invalid_sampling_arguments(extra):
    with pytest.raises(ValueError):
        gaussian_initial_coordinates(BOUNDS, [0, 0], **extra)


def test_insufficient_discrete_points_never_clips_to_edge():
    with pytest.raises(ValueError, match='Unable to generate enough'):
        gaussian_initial_coordinates([(-1.5, 1.5)], [0.0],
                                     n_points=7, precisions=[0],
                                     max_attempts_per_point=100)
