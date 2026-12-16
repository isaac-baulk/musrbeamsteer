"""Bluesky N-dimensional experimental minimisation.

The optimiser and the acquisition/reduction systems are deliberately separate:

* ``minimize_plan`` owns RunEngine-compatible device moves and optimisation.
* ``acquire`` is a user-provided Bluesky plan returning a measurement record.
* ``extract_metrics`` recalculates one scalar per *all* measurements; this is
  important for PCA where historical scores change as more runs are added.

No Genie, Mantid, Ophyd or IBEX imports are required to import this module.
Only running a plan requires Bluesky; Mantid/IBEX integrations are optional.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from time import monotonic
from typing import Any

import numpy as np

from .gp_kg_minimizer import (
    GPPrior, extract_gp_prior,
    Observation, SearchResult, _validate_bounds, _validate_minimum_step_sizes,
    _validate_precisions, _validate_coordinate, _round_coordinate,
    _validate_minimum_measurement_counts,
    default_initial_coordinates,
    _recompute_all_metrics, estimate_noise_variance,
    next_coordinate_with_warning_recovery, _model_minimum_or_best_measurement,
    random_exploration_after_gp_warning, RandomExplorationExhausted,
    _format_coordinate, _print_minimum_estimate, _print_best_measured,
    _validate_verbose,
)


def minimize_plan(
    motors: Sequence[Any],
    bounds: Sequence[Sequence[float]],
    acquire: Callable[[np.ndarray], Any],
    extract_metrics: Callable[..., Sequence[float]],
    *,
    accuracy: float = 0.0001,
    accuracy_noise_multiplier: float | None = None,
    initial_coordinates: Iterable[Sequence[float]] | None = None,
    initial_repeats: int = 2,
    max_measurements: int = 30,
    minimum_adaptive_points: int = 0,
    minimum_consecutive_stopping_measurements: int = 0,
    max_acquisitions: int | None = None,
    minimum_step_sizes: Sequence[float] | None = None,
    precisions: Sequence[int] | None = None,
    settle_seconds: float = 0.0,
    random_state: int = 12345,
    n_candidate_points: int = 192,
    n_decision_points: int = 1024,
    progress_callback: Callable[[Sequence[Observation], float | None], None] | None = None,
    benchmark_recorder: Any | None = None,
    restore_on_error: bool = True,
    final_position: str = "best_measured",
    verbose: int | bool = 2,
    minimum_estimate_points: int = 1024,
    gp_prior: GPPrior | None = None,
    accuracy_fraction: float | None = None,
    accuracy_baseline: float = 0.0,
    accuracy_floor_noise_multiplier: float = 0.1,
):
    """Optimise arbitrary Ophyd positioners using RunEngine-compatible plans.

    ``acquire(coordinate)`` must return a Bluesky generator plan whose return
    value is an opaque measurement record (e.g. an external NeXus run number).
    ``extract_metrics(measurements, first_set=False)`` recomputes all scores.

    ``final_position``: 'best_measured', 'model', or 'last'. The model minimum
    is *predicted*, not necessarily measured. In ``model`` mode one measurement
    is reserved within ``max_measurements`` to verify it. The GP point is kept
    only if that measurement is no more than two estimated noise standard
    deviations worse than the best measured point; otherwise the plan returns
    to the best measured point.
    A GP fit warning (including constant_value/length_scale bound warnings)
    makes the next acquisition a random, unmeasured point in ``bounds``.
    The plan refits after each random measurement and resumes KG selection
    once fitting is warning-free. ``max_measurements`` is a hard limit.
    ``max_acquisitions`` optionally rejects a measurement budget larger than
    the capacity of the acquisition backend before any device is moved. It
    includes the model-minimum verification measurement when enabled.
    Initial coordinates are measured once before repeating the best-scoring
    one; repeats are capped by the remaining measurement budget.
    ``minimum_adaptive_points`` requires that many measurements after the
    initial design before KG-based stopping is allowed.
    ``minimum_consecutive_stopping_measurements`` requires that many
    consecutive post-design measurement states with KG below the stopping
    threshold. Both default to zero, preserving immediate stopping.
    If ``accuracy_noise_multiplier`` is set, it overrides ``accuracy`` with
    that multiplier times the measured single-acquisition noise standard
    deviation, estimated from repeats of the best-scoring initial coordinate.
    If the final GP still warns, the best measured point is returned.
    On exceptions the starting motor values are restored when possible.
    ``verbose`` controls progress reporting: 0 = quiet, 1 = measurements,
    best measured coordinate, final GP minimum and fit warnings, 2 = level 1
    plus interim GP-predicted minima and proposal diagnostics. True/False map
    to 2/0 for compatibility. Only level 2 runs the extra progress GP fits
    using ``minimum_estimate_points`` Sobol points; these never move devices.
    A GP warning suppresses untrusted model estimates. No nested RunEngine or
    ``genie_python`` commands are used.
    ``accuracy_fraction`` (optional) makes the KG stopping threshold a fixed
    FRACTION OF THE SIGNAL FOUND, in metric units, re-evaluated every
    iteration: ``max(fraction * |best_metric - accuracy_baseline|,
    accuracy_floor_noise_multiplier * noise_sigma)``. ``accuracy_baseline`` is
    the metric value meaning "no signal" (0 for metrics that vanish off the
    sample). Because the tolerance does not depend on the noise level it keeps
    the same meaning when the MEv per measurement changes; the noise term is
    only a floor, since gains below the noise cannot be resolved. Mutually
    exclusive with ``accuracy_noise_multiplier``.
    ``gp_prior`` (optional) warm-starts every GP fit with hyperparameters
    from an earlier stage, i.e. a previous result's ``gp_prior``. Its
    length-scales are in physical units and must be given for THIS call's
    dimensions (``nan`` for dimensions with no information). The returned
    result's ``gp_prior`` holds this stage's final fitted hyperparameters.
    """
    import bluesky.plan_stubs as bps

    b = _validate_bounds(bounds)
    verbose = _validate_verbose(verbose)
    minimum_adaptive_points, minimum_consecutive_stopping_measurements = (
        _validate_minimum_measurement_counts(
            minimum_adaptive_points,
            minimum_consecutive_stopping_measurements,
        )
    )
    if len(motors) != len(b) or not motors:
        raise ValueError("motors and bounds must have matching nonzero lengths")
    if len({id(m) for m in motors}) != len(motors):
        raise ValueError("motors must be distinct")
    set_axis_labels = getattr(extract_metrics, "set_axis_labels", None)
    if callable(set_axis_labels):
        set_axis_labels([str(getattr(motor, "name", f"Axis {i + 1}"))
                         for i, motor in enumerate(motors)])
    if accuracy_fraction is not None:
        if accuracy_noise_multiplier is not None:
            raise ValueError(
                "accuracy_fraction and accuracy_noise_multiplier are mutually exclusive"
            )
        if (not math.isfinite(accuracy_fraction)
                or not 0 < accuracy_fraction <= 1
                or not math.isfinite(accuracy_baseline)
                or not math.isfinite(accuracy_floor_noise_multiplier)
                or accuracy_floor_noise_multiplier < 0):
            raise ValueError(
                "accuracy_fraction must be in (0, 1]; accuracy_baseline must be "
                "finite; accuracy_floor_noise_multiplier must be finite and >= 0"
            )
        invalid_accuracy = False
    elif accuracy_noise_multiplier is None:
        invalid_accuracy = not math.isfinite(accuracy) or accuracy <= 0
    else:
        invalid_accuracy = (
            not math.isfinite(accuracy_noise_multiplier)
            or accuracy_noise_multiplier <= 0
        )
    if invalid_accuracy or initial_repeats < 2 or max_measurements < 2:
        raise ValueError(
            "accuracy or accuracy_noise_multiplier must be finite and > 0, "
            "initial_repeats >= 2 and max_measurements >= 2 required"
        )
    if final_position == "model" and max_measurements < 3:
        raise ValueError(
            "max_measurements must be at least 3 when final_position='model' "
            "to reserve a confirmation measurement"
        )
    if max_acquisitions is not None:
        if (
            isinstance(max_acquisitions, bool)
            or not isinstance(max_acquisitions, int)
            or max_acquisitions < 1
        ):
            raise ValueError("max_acquisitions must be a positive integer or None")
        if max_measurements > max_acquisitions:
            raise ValueError(
                f"max_measurements ({max_measurements}) exceeds the acquisition limit "
                f"({max_acquisitions})"
            )
    if settle_seconds < 0:
        raise ValueError("settle_seconds must be >= 0")
    if final_position not in ("best_measured", "model", "last"):
        raise ValueError("final_position must be 'best_measured', 'model', or 'last'")
    confirmation_reserve = 1 if final_position == "model" else 0
    search_measurement_limit = max_measurements - confirmation_reserve
    if (isinstance(minimum_estimate_points, bool)
            or not isinstance(minimum_estimate_points, int)
            or not 2 <= minimum_estimate_points <= 65536):
        raise ValueError("minimum_estimate_points must be an integer from 2 to 65536")

    steps = _validate_minimum_step_sizes(minimum_step_sizes, len(motors))
    digits = _validate_precisions(precisions, len(motors))
    starts = initial_coordinates if initial_coordinates is not None else default_initial_coordinates(b)
    starts = [_round_coordinate(_validate_coordinate(x, b), digits, b) for x in starts]
    if not starts:
        raise ValueError("at least one initial coordinate required")

    n_initial_design = min(len(starts), search_measurement_limit - 1)
    n_initial_repeats = min(
        initial_repeats - 1,
        search_measurement_limit - n_initial_design,
    )
    n_initial = n_initial_design + n_initial_repeats
    required_adaptive_points = max(
        minimum_adaptive_points,
        minimum_consecutive_stopping_measurements,
    )
    if search_measurement_limit - n_initial < required_adaptive_points:
        raise ValueError(
            "max_measurements does not leave room for the requested minimum "
            "adaptive points and consecutive stopping measurements"
        )

    observations: list[Observation] = []
    converged = False
    kg = float("nan")
    adaptive_measurements = 0
    consecutive_stopping_measurements = 0
    accuracy_threshold = accuracy
    random_explorations = 0
    gp_warnings: list[str] = []
    original = []
    for motor in motors:
        original.append(float((yield from bps.rd(motor))))
    # If the start lies outside the approved search space, abort before moving.
    # Restoring to that location later would otherwise violate our own limits.
    _validate_coordinate(original, b)

    def move_to(coordinate):
        safe = _validate_coordinate(coordinate, b)
        args = [item for motor, x in zip(motors, safe) for item in (motor, float(x))]
        move_started = monotonic()
        yield from bps.mv(*args)
        if benchmark_recorder is not None:
            benchmark_recorder.record("epics_move", monotonic() - move_started)
        if settle_seconds:
            yield from bps.sleep(settle_seconds)

    def acquire_one(coordinate):
        yield from move_to(coordinate)
        measurement = yield from acquire(np.asarray(coordinate, dtype=float).copy())
        if measurement is None:
            raise ValueError("acquisition plan must return a measurement record")
        observations.append(Observation(coordinate=np.asarray(coordinate, dtype=float).copy(), measurement=measurement))
        on_measurement = getattr(extract_metrics, "on_measurement", None)
        if callable(on_measurement):
            on_measurement(observations)

    def recalculate(first_set=False, *, report_progress=True):
        _recompute_all_metrics(observations, extract_metrics, first_set)
        noise = None
        try:
            noise = math.sqrt(estimate_noise_variance(observations))
        except RuntimeError:
            pass
        on_observations = getattr(extract_metrics, "on_observations", None)
        if callable(on_observations):
            on_observations(observations, noise)
        if progress_callback is not None:
            progress_callback(observations, noise)
        if verbose and report_progress:
            if noise is not None:
                if verbose >= 2:
                    _print_minimum_estimate(
                        observations, b,
                        random_state=random_state + len(observations),
                        n_points=minimum_estimate_points,
                        gp_prior=gp_prior,
                        precisions=digits,
                    )
                else:
                    _print_best_measured(observations, digits)

    try:
        for x in starts[:n_initial_design]:
            yield from acquire_one(x)
            if verbose and len(observations) < n_initial:
                print(
                    f"{len(observations):3d}: x={_format_coordinate(x, digits)}, "
                    "estimated minimum pending (collecting initial design)"
                )

        _recompute_all_metrics(observations, extract_metrics, firstSet=True)
        best_initial = min(observations, key=lambda observation: observation.metric)
        for _ in range(n_initial_repeats):
            yield from acquire_one(best_initial.coordinate)
            if verbose and len(observations) < n_initial:
                print(
                    f"{len(observations):3d}: "
                    "x="
                    f"{_format_coordinate(best_initial.coordinate, digits)}, "
                    "estimated minimum pending (collecting initial design)"
                )

        recalculate()
        initial_noise_std = math.sqrt(estimate_noise_variance(observations))
        if accuracy_noise_multiplier is not None:
            accuracy_threshold = accuracy_noise_multiplier * initial_noise_std
            if not math.isfinite(accuracy_threshold) or accuracy_threshold <= 0:
                raise ValueError(
                    "Noise-derived accuracy must be finite and > 0; "
                    "check the initial repeated measurements."
                )
            if verbose:
                print(
                    "Noise-derived accuracy: "
                    f"{accuracy_threshold:.6g} "
                    f"(noise_sigma={initial_noise_std:.6g} x "
                    f"{accuracy_noise_multiplier:.6g})"
                )

        while len(observations) < search_measurement_limit:
            try:
                proposal = next_coordinate_with_warning_recovery(
                    observations, b, steps, digits,
                    n_candidate_points=n_candidate_points,
                    n_decision_points=n_decision_points,
                    random_state=random_state + len(observations),
                    gp_prior=gp_prior,
                )
            except RandomExplorationExhausted as exc:
                # A fully sampled discretised search space cannot supply
                # another novel point, even if the GP keeps warning.
                if verbose:
                    print(f"Random exploration stopped: {exc}")
                break

            if accuracy_fraction is not None:
                best_metric = min(o.metric for o in observations)
                accuracy_threshold = max(
                    accuracy_fraction * abs(best_metric - accuracy_baseline),
                    accuracy_floor_noise_multiplier * proposal.noise_std,
                )
            # Check the final model before declaring convergence: a different
            # GP fit seed can reveal warnings even when the KG fit was clean.
            below_threshold = (
                not proposal.random_exploration
                and proposal.kg < accuracy_threshold
            )
            if proposal.random_exploration or not below_threshold:
                consecutive_stopping_measurements = 0
            elif adaptive_measurements > 0:
                consecutive_stopping_measurements += 1

            if (
                below_threshold
                and adaptive_measurements >= minimum_adaptive_points
                and consecutive_stopping_measurements
                >= minimum_consecutive_stopping_measurements
            ):
                _, _, fit_ok, fit_warnings = _model_minimum_or_best_measurement(
                    observations, b, random_state=random_state + 99999,
                    gp_prior=gp_prior,
                )
                if fit_ok:
                    kg = proposal.kg
                    converged = True
                    break
                try:
                    proposal = random_exploration_after_gp_warning(
                        observations, b, steps, digits, fit_warnings,
                        random_state=random_state + len(observations),
                    )
                except RandomExplorationExhausted:
                    if verbose:
                        print("No new random coordinate after final-model fit warning")
                    break
                consecutive_stopping_measurements = 0

            coordinate, kg = proposal.coordinate, proposal.kg
            if proposal.random_exploration:
                random_explorations += 1
                gp_warnings.extend(proposal.warning_messages)
                if verbose:
                    for message in proposal.warning_messages:
                        print(f"GP fit warning -> random exploration: {message}")
            if verbose >= 2:
                print(
                    "     next measurement="
                    f"{_format_coordinate(coordinate, digits)}, "
                    f"strategy={'random' if proposal.random_exploration else 'KG'}, "
                    f"KG={kg:.6g}, noise_sigma={proposal.noise_std:.6g}"
                )
            yield from acquire_one(coordinate)
            adaptive_measurements += 1
            recalculate()

        _recompute_all_metrics(observations, extract_metrics)
        model_position, model_value, model_fit_ok, final_warnings = _model_minimum_or_best_measurement(
            observations, b, random_state=random_state + 99999,
            gp_prior=gp_prior,
        )
        gp_warnings.extend(final_warnings)
        if final_warnings and verbose:
            print("Final GP fit still warns: using the best measured point")
        model_position = _round_coordinate(model_position, digits, b)
        noise = math.sqrt(estimate_noise_variance(observations))
        result = SearchResult(
            coordinate=model_position, value=model_value,
            estimated_noise_std=noise, n_measurements=len(observations),
            converged=converged and model_fit_ok, observations=observations, kg=kg,
            random_explorations=random_explorations,
            model_fit_ok=model_fit_ok, gp_warnings=tuple(gp_warnings),
            gp_prior=extract_gp_prior(
                observations, b, random_state=random_state + 99999,
                gp_prior=gp_prior,
            ),
        )
        if result.converged:
            print(
                f"Required search accuracy reached "
                f"(KG={result.kg:.6g} < accuracy={accuracy_threshold:.6g})."
            )
        best = min(observations, key=lambda o: o.metric)
        if verbose:
            print(
                "Final best measured point: "
                f"x={_format_coordinate(best.coordinate, digits, default_precision=5)}, "
                f"metric={best.metric:.8g}"
            )
            if model_fit_ok:
                print(
                    "Final GP posterior-mean minimum: "
                    f"x={_format_coordinate(model_position, digits, default_precision=5)}, "
                    f"predicted_metric={model_value:.8g}"
                )
            else:
                print(
                    "Final GP posterior-mean minimum unavailable; "
                    "using the best measured point."
                )
        if final_position == "model" and model_fit_ok:
            if verbose:
                print(
                    "Moving to GP posterior-mean minimum for confirmation: "
                    f"x={_format_coordinate(model_position, digits, default_precision=5)}"
                )
            yield from acquire_one(model_position)
            recalculate(report_progress=False)
            confirmation = observations[-1]
            best = min(observations[:-1], key=lambda o: o.metric)
            confirmation_limit = best.metric + 2 * noise
            if verbose:
                print(
                    "GP-minimum confirmation: "
                    f"metric={confirmation.metric:.8g}, "
                    f"best_measured_metric={best.metric:.8g}, "
                    f"acceptance_limit={confirmation_limit:.8g} "
                    f"(best measured + 2 x noise_sigma={noise:.6g})"
                )
            result.n_measurements = len(observations)
            result.estimated_noise_std = math.sqrt(
                estimate_noise_variance(observations)
            )
            if confirmation.metric <= confirmation_limit:
                if verbose:
                    print("GP minimum confirmed; keeping the motors there.")
            else:
                if verbose:
                    print(
                        "GP minimum confirmation was worse than expected; "
                        "returning to the best measured point."
                    )
                yield from move_to(best.coordinate)
        elif final_position == "model":
            if verbose:
                print(
                    "GP fit is untrusted; skipping confirmation and moving "
                    "to the best measured point."
                )
            yield from move_to(model_position)
        elif final_position == "best_measured":
            if verbose:
                print(
                    "Moving to best measured point: "
                    f"x={_format_coordinate(best.coordinate, digits, default_precision=5)}"
                )
            yield from move_to(best.coordinate)
        return result
    except Exception:
        if restore_on_error:
            try:
                yield from move_to(original)
            except Exception:
                # Preserve original failure. Operators should verify hardware state.
                print("WARNING: Could not restore all motors to their starting positions")
        raise


# Backwards compatibility with the original example.
beam_steering_plan = minimize_plan
from .acquisition import make_ibex_dae_acquire, make_bluesky_acquire