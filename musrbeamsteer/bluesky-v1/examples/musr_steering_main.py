"""MUSR multi-stage beamline optimisation, with no muon beam / no DAE required.

Edit the CONFIGURATION section, especially the actual MUSR magnet/slit EPICS
setpoint/readback PVs, readback tolerances and approved current bounds.
The old ARGUS magnet PV definitions MUST NOT be reused here.

``USE_SYNTHETIC_DATA=True``: use simulated data and do not connect to the DAE.
``USE_SYNTHETIC_MOTORS=True``: use in-memory motors and do not connect to EPICS.
The switches are independent, so synthetic data can be tested with real motors
or live data can be tested with synthetic motors.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import partial
import numpy as np
import pandas as pd

from blueskysteercore.acquisition import make_live_ibex_dae_acquire, make_synthetic_acquire
from blueskysteercore.benchmarking import BenchmarkRecorder
from blueskysteercore.bluesky_integration import minimize_plan
from blueskysteercore.gp_kg_minimizer import gaussian_initial_coordinates
from blueskysteercore.isis_dae import AcquisitionDuration, make_live_dae
from blueskysteercore.live_monitor import live_metric_monitor
from blueskysteercore.musr_metrics import (
    asym_diff_count_rate_metric,
    asym_squared_count_rate_metric,
    integrated_asymmetry_metric,
    pca_asymmetry_metric,
)
from blueskysteercore.positioners import make_setpoint_readback_axis
from blueskysteercore.synthetic import (
    SyntheticBeamline,
    SyntheticQuadrupole,
    SyntheticSlits,
    SyntheticSteering,
)


# ========================= CONFIGURATION =========================
USE_SYNTHETIC_DATA = True  # False: use the LIVE MUSR DAE
USE_SYNTHETIC_MOTORS = True  # False: use the LIVE MUSR steering magnets
MAX_PERIODS = 60  # limited by memory card of instrument
PERIOD_PER_POINT = True  # False: one DAE run per point; True: all points in one DAE run
benchmark_acq = False  # Enable DAE timing and configuration logging.

INSTRUMENT = "MUSR_LONGITUDINAL"  # other options: MUSR_TRANSVERSE, EMU, HIFI

PV_DF = pd.DataFrame(
    columns=[
        "name", "type", "group", "setpoint_pv", "readback_pv", "tolerance",
        "initial_position", "initial_guess", "safe_bounds", "settle_seconds",
        "minimum_step_size", "precision", "metric",
    ],
    data=[
        ["musr_steering_1", "steering", [1, 3], "IN:MUSR:KEPCO_04:CURRENT:SP", "IN:MUSR:KEPCO_04:CURRENT", 0.01, 0.0, 0.0, (-0.5, 0.5), 1.0, 0.01, 3, "asym_diff_count_rate"],
        ["musr_steering_2", "steering", [1, 3], "IN:MUSR:KEPCO_05:CURRENT:SP", "IN:MUSR:KEPCO_05:CURRENT", 0.01, 0.0, 0.0, (-1.5, 1.5), 1.0, 0.01, 3, "asym_diff_count_rate"],
        ["musr_focusing_1", "focusing", [2], "IN:MUONFE:GENESYS_03:1:CURR:SP", "IN:MUONFE:GENESYS_03:1:CURR", 0.01, 0.0, 0.0, (-2.0, 2.0), 1.0, 0.01, 3, "asym_diff_count_rate"],
        ["musr_focusing_2", "focusing", [2], "IN:MUONFE:GENESYS_03:2:CURR:SP", "IN:MUONFE:GENESYS_03:2:CURR", 0.01, 0.0, 0.0, (-2.0, 2.0), 1.0, 0.01, 3, "asym_diff_count_rate"],
        ["musr_slits", "collimation", [3], "IN:MUSR:MUONJAWS_01:POSN:SP", "IN:MUSR:MUONJAWS_01:POSN", 0.01, 12.0, 6.0, (2.0, 12.0), 1.0, 0.1, 3, "asym_diff_count_rate"]
    ],
)# the true range of slits is much further, but we get plateau behaviour above about 12mm

# Ordered optimisation stages: selector and multiplier of measured metric noise.
# A larger multiplier is a looser stopping threshold for the coarse steering pass.
OPTIMISATION_STAGES = (
    ("steering", 1.0),
    ("focusing", 0.25),
    ("collimation", 0.25),
    ("steering", 0.25),
)


MOVE_TIMEOUT_SECONDS = 30.0

INITIAL_EDGE_MARGIN_FRACTION = 0.10  # keep initial points 10% from each edge
# Steering shoulders are in each PV's units; calibrate these for live beam
# response. 0.4 current is about 4 mm with the synthetic 10 mm/current model.
STEERING_INITIAL_DESIGN_OFFSETS = {
    "musr_steering_1": 0.4,
    "musr_steering_2": 0.4,
}

# Use the SAME duration for synthetic and real modes.
# DURATION = AcquisitionDuration.good_frames(500)
DURATION = AcquisitionDuration.events(1_000_000)
# DURATION = AcquisitionDuration.seconds(10.0)

# Select the live-histogram metric without changing the optimiser/acquisition.
METRIC_TIME_WINDOW_NS = (0.0, 30000.0)  # synthetic t0=0; calibrate for live DAE
METRIC_REBIN = 1  # native 16 ns bins; set 8 for ~128 ns channels
METRIC_ALPHA = 1.0  # calibrate for real MUSR measurements
BACKGROUND_ASYMMETRY = 0.2  # calibrate for real MUSR measurements
MIN_BIN_COUNTS = 10.0

MAX_MEASUREMENTS = 50
INITIAL_REPEATS = 3
# 0: quiet, 1: measurements + best measured, 2: also show GP estimate/diagnostics.
VERBOSE = 2
MINIMUM_ESTIMATE_POINTS = 1024  # used only when VERBOSE=2 (no motor moves)

#============================== SYNTHETIC CONFIG =============================================
# Synthetic beamline geometry and true optima (used when USE_SYNTHETIC_DATA=True).
# These describe the synthetic beam, NOT the user's initial guess.
CENTER = [0.1, -0.3, 0.2, -0.3, 8.0]  # per-row true steering/focusing centres
MIN_BEAM_SIGMA_MM = 2.0
SAMPLE_HALF_WIDTH_MM = 5.0
APERTURE_HALF_WIDTH_MM = None  # None: count rate governed by musr_slits
STEERING_MM_PER_UNIT = 10.0  # transverse shift (mm) per steering unit
QUAD_DEFOCUS_RATE = 4.0  # beam width growth (mm) per quadrupole unit away from focus

# Static zero-field Gaussian Kubo--Toyabe parameters.
KT_DELTA_US_INV = 0.75  # KT width Delta in microseconds^-1
INITIAL_ASYMMETRY = 0.23  # same TRUE t=0 asymmetry at ALL coordinates
MUON_LIFETIME_US = 2.1969811
COUNTS_PER_GOOD_FRAME = 1000.0  # at 100% beam transmission
GOOD_FRAMES_PER_SECOND = 50.0  # illustrative for SYNTHETIC seconds/events
BIN_WIDTH_NS = 16.0
MAX_TIME_US = 32.0
N_TIME_BINS = round(MAX_TIME_US * 1000 / BIN_WIDTH_NS)  # 2000 bins, [0, 32 us)
RANDOM_SEED = 20261023
# ============================== LIVE PLOT CONFIG =============================================

# Live plots: 2D GP-predicted metric + latest forward/backward asymmetry.
PLOT_LIVE = True
PLOT_AXES = None  # default (0, 1); e.g. (1, 2) in a 3D+ scan
PLOT_GRID_SIZE = 65  # 65 x 65 GP posterior-mean colour map
PLOT_MINIMUM_POINTS = 1024  # full N-D Sobol search for slice centre
PLOT_ASYMMETRY_REBIN = 8  # 8 x 16 ns -> 128 ns per plotted point
PLOT_ASYMMETRY_TIME_WINDOW_NS = (0.0, 32000.0)
# To save a PNG instead of opening a Qt window: set PLOT_LIVE=False and
# PLOT_IMAGE_PATH=r"C:\Users\musr\Documents\Isaac\musr_monitor.png".
PLOT_IMAGE_PATH = None
# ================================================================


def _build_synthetic_beamline() -> SyntheticBeamline:
    """Build a SyntheticBeamline matching the rows and types in PV_DF."""
    elements = []
    steer_axes = ("x", "y")
    quad_planes = ("x", "y")
    steer_count = 0
    quad_count = 0

    for i, row in enumerate(PV_DF.itertuples(index=False)):
        common = dict(
            name=row.name,
            setpoint_pv=row.setpoint_pv,
            readback_pv=row.readback_pv,
            safe_bounds=tuple(row.safe_bounds),
            initial_value=float(row.initial_position),
            readback_tolerance=float(row.tolerance),
            timeout=MOVE_TIMEOUT_SECONDS,
        )
        if row.type == "steering":
            elements.append(
                SyntheticSteering(
                    **common,
                    axis=steer_axes[steer_count % 2],
                    center=float(CENTER[i]),
                    mm_per_unit=STEERING_MM_PER_UNIT,
                )
            )
            steer_count += 1
        elif row.type == "focusing":
            elements.append(
                SyntheticQuadrupole(
                    **common,
                    plane=quad_planes[quad_count % 2],
                    focus_center=float(CENTER[i]),
                    defocus_rate=QUAD_DEFOCUS_RATE,
                )
            )
            quad_count += 1
        elif row.type == "collimation":
            elements.append(SyntheticSlits(**common))
        else:
            raise ValueError(f"Unsupported synthetic element type {row.type!r}")

    return SyntheticBeamline(
        elements=tuple(elements),
        min_beam_sigma=MIN_BEAM_SIGMA_MM,
        sample_half_width=SAMPLE_HALF_WIDTH_MM,
        aperture_half_width=APERTURE_HALF_WIDTH_MM,
    )


def _full_simulator(beamline: SyntheticBeamline | None = None):
    if beamline is None:
        beamline = _build_synthetic_beamline()
    return partial(
        beamline.simulate,
        delta_us_inv=KT_DELTA_US_INV,
        initial_asymmetry=INITIAL_ASYMMETRY,
        duration=DURATION,
        muon_lifetime_us=MUON_LIFETIME_US,
        counts_per_frame=COUNTS_PER_GOOD_FRAME,
        good_frames_per_second=GOOD_FRAMES_PER_SECOND,
        n_time_bins=N_TIME_BINS,
        max_time_us=MAX_TIME_US,
        rng=np.random.default_rng(RANDOM_SEED),
    )


def make_simulator():
    """Create the full-dimensional synthetic acquisition simulator."""
    return _full_simulator()


def _metric_for_group(metric_name: str):
    options = dict(
        alpha=METRIC_ALPHA,
        time_window_ns=METRIC_TIME_WINDOW_NS,
        rebin=METRIC_REBIN,
        min_bin_counts=MIN_BIN_COUNTS,
    )
    if metric_name == "integrated_asymmetry":
        return integrated_asymmetry_metric(**options)
    if metric_name == "pca":
        return pca_asymmetry_metric(**options)
    if metric_name == "asym_squared_count_rate":
        return asym_squared_count_rate_metric(**options)
    if metric_name == "asym_diff_count_rate":
        return asym_diff_count_rate_metric(
            **options, background_asym=BACKGROUND_ASYMMETRY
        )
    raise ValueError(f"Unsupported metric {metric_name!r}")


def _stage_indices_for_selector(
    groups: Sequence[object],
    types: Sequence[str],
    selector: str | int,
) -> list[int]:
    group_indices = [
        index
        for index, row_groups in enumerate(groups)
        if any(
            str(group_id) == str(selector)
            for group_id in (
                row_groups
                if isinstance(row_groups, Iterable)
                and not isinstance(row_groups, (str, bytes))
                else (row_groups,)
            )
        )
    ]
    if group_indices:
        return group_indices
    return [index for index, pv_type in enumerate(types) if pv_type == selector]


def _steering_grid_initial_coordinates(
    bounds: Sequence[Sequence[float]],
    initial_guess: Sequence[float],
    offsets: Sequence[float],
    precisions: Sequence[int],
) -> list[np.ndarray]:
    """Make a safe 3x3 steering design around the warm-start coordinate."""
    bounds_array = np.asarray(bounds, dtype=float)
    guess = np.asarray(initial_guess, dtype=float)
    shoulder_offsets = np.asarray(offsets, dtype=float)
    digits = np.asarray(precisions)
    if (
        bounds_array.shape != (2, 2)
        or guess.shape != (2,)
        or shoulder_offsets.shape != (2,)
        or digits.shape != (2,)
        or not np.all(np.isfinite(bounds_array))
        or not np.all(np.isfinite(guess))
        or not np.all(np.isfinite(shoulder_offsets))
        or np.any(bounds_array[:, 0] >= bounds_array[:, 1])
        or np.any(shoulder_offsets <= 0)
        or np.any(digits < 0)
        or np.any(digits != digits.astype(int))
        or not np.all(
            (bounds_array[:, 0] <= guess) & (guess <= bounds_array[:, 1])
        )
        or not 0 <= INITIAL_EDGE_MARGIN_FRACTION < 0.5
    ):
        raise ValueError("Invalid bounds, center, offsets, precisions, or edge margin")

    spans = bounds_array[:, 1] - bounds_array[:, 0]
    interior_lower = bounds_array[:, 0] + INITIAL_EDGE_MARGIN_FRACTION * spans
    interior_upper = bounds_array[:, 1] - INITIAL_EDGE_MARGIN_FRACTION * spans
    interior_width = interior_upper - interior_lower
    if np.any(2 * shoulder_offsets > interior_width + 1e-12):
        raise ValueError("Steering offsets must fit within the initial-design margin")

    levels: list[list[float]] = []
    for axis in range(2):
        center = guess[axis]
        lower = interior_lower[axis]
        upper = interior_upper[axis]
        offset = shoulder_offsets[axis]
        if center < lower or center > upper:
            grid_center = float(np.clip(center, lower + offset, upper - offset))
            axis_levels = [grid_center - offset, grid_center, grid_center + offset]
        else:
            left = max(lower, center - offset)
            right = min(upper, center + offset)
            if left < center < right:
                axis_levels = [left, center, right]
            elif center <= lower:
                step = min(offset, (upper - center) / 2)
                axis_levels = [center, center + step, center + 2 * step]
            else:
                step = min(offset, (center - lower) / 2)
                axis_levels = [center - 2 * step, center - step, center]
        rounded_levels = [
            float(np.round(value, int(digits[axis]))) for value in axis_levels
        ]
        if len(set(rounded_levels)) != 3:
            raise ValueError(
                "Steering offsets must remain distinct at the configured precision"
            )
        if any(
            value < lower - 1e-12 or value > upper + 1e-12
            for value in rounded_levels
        ):
            raise ValueError("Rounded steering grid falls outside the initial margin")
        levels.append(rounded_levels)

    x_low, x_center, x_high = levels[0]
    y_low, y_center, y_high = levels[1]
    grid = [
        [x_center, y_center],
        [x_low, y_center],
        [x_high, y_center],
        [x_center, y_low],
        [x_center, y_high],
        [x_low, y_low],
        [x_low, y_high],
        [x_high, y_low],
        [x_high, y_high],
    ]

    start = [
        float(np.round(value, int(digits[axis])))
        for axis, value in enumerate(guess)
    ]
    if not np.all(
        (bounds_array[:, 0] <= start) & (start <= bounds_array[:, 1])
    ):
        raise ValueError("Rounded steering warm-start falls outside safe bounds")
    points = [np.asarray(start, dtype=float)]
    seen = {tuple(start)}
    for coordinate in grid:
        key = tuple(coordinate)
        if key not in seen:
            seen.add(key)
            points.append(np.asarray(coordinate, dtype=float))
    if len(seen) < 9:
        raise ValueError("Steering grid contains duplicate coordinates")
    return points


def _initial_coordinates_for_stage(
    motor_names: Sequence[str],
    bounds: Sequence[Sequence[float]],
    initial_center: Sequence[float],
    precisions: Sequence[int],
    *,
    random_state: int,
    use_steering_grid: bool,
) -> list[np.ndarray]:
    if use_steering_grid and len(motor_names) == 2 and all(
        name in STEERING_INITIAL_DESIGN_OFFSETS for name in motor_names
    ):
        offsets = [STEERING_INITIAL_DESIGN_OFFSETS[name] for name in motor_names]
        return _steering_grid_initial_coordinates(
            bounds, initial_center, offsets, precisions
        )
    return gaussian_initial_coordinates(
        bounds,
        initial_center,
        n_points=2 * len(motor_names) + 1,
        edge_margin_fraction=INITIAL_EDGE_MARGIN_FRACTION,
        precisions=precisions,
        random_state=random_state,
        include_initial_guess=True,
    )


def _validate_pv_configuration() -> None:
    required = {
        "name", "type", "group", "setpoint_pv", "readback_pv", "tolerance",
        "initial_position", "initial_guess", "safe_bounds", "settle_seconds",
        "minimum_step_size", "precision", "metric",
    }
    if set(PV_DF.columns) != required:
        raise ValueError(f"PV_DF columns must be exactly {sorted(required)}")
    if PV_DF.empty or PV_DF["name"].duplicated().any():
        raise ValueError("PV_DF must contain unique motor names")
    if USE_SYNTHETIC_DATA and len(CENTER) != len(PV_DF):
        raise ValueError("CENTER length must match the number of rows in PV_DF")
    if (
        not np.isfinite(INITIAL_EDGE_MARGIN_FRACTION)
        or not 0 <= INITIAL_EDGE_MARGIN_FRACTION < 0.5
    ):
        raise ValueError("INITIAL_EDGE_MARGIN_FRACTION must be in [0, 0.5)")
    if not USE_SYNTHETIC_MOTORS and (
        PV_DF["setpoint_pv"].eq("").any() or PV_DF["readback_pv"].eq("").any()
    ):
        raise ValueError("Live mode requires setpoint and readback PVs for every PV_DF row")
    for _, row in PV_DF.iterrows():
        try:
            lower, upper = (float(value) for value in row.safe_bounds)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid safe_bounds for {row.name!r}") from None
        if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
            raise ValueError(f"Invalid safe_bounds for {row.name!r}")
        try:
            initial_position = float(row.initial_position)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid initial_position for {row['name']!r}") from None
        if not np.isfinite(initial_position) or not lower <= initial_position <= upper:
            raise ValueError(
                f"initial_position outside safe_bounds for {row['name']!r}"
            )
        if not lower <= row.initial_guess <= upper:
            raise ValueError(f"initial_guess outside safe_bounds for {row.name!r}")
        if row.settle_seconds < 0 or row.tolerance <= 0:
            raise ValueError(f"Invalid timing/tolerance for {row.name!r}")
        if not isinstance(row.precision, (int, np.integer)) or row.precision < 0:
            raise ValueError(f"Invalid precision for {row.name!r}")
        if row.type == "steering":
            try:
                offset = float(STEERING_INITIAL_DESIGN_OFFSETS.get(row["name"]))
            except (TypeError, ValueError):
                offset = float("nan")
            interior_half_width = (
                (1 - 2 * INITIAL_EDGE_MARGIN_FRACTION)
                * (upper - lower)
                / 2
            )
            if (
                offset is None
                or not np.isfinite(offset)
                or offset <= 0
                or offset > interior_half_width + 1e-12
            ):
                raise ValueError(
                    f"Invalid steering initial-design offset for {row['name']!r}"
                )
    groups = PV_DF["group"].tolist()
    types = PV_DF["type"].tolist()
    for selector, noise_multiplier in OPTIMISATION_STAGES:
        if not _stage_indices_for_selector(groups, types, selector):
            raise ValueError(
                f"Optimisation selector {selector!r} matches no PV_DF group or type"
            )
        if not np.isfinite(noise_multiplier) or noise_multiplier <= 0:
            raise ValueError(f"Invalid noise multiplier for {selector!r}")


def make_plan():
    """Return sequential optimisation plans for configured stage selectors."""
    _validate_pv_configuration()
    from ophyd_async.plan_stubs import ensure_connected
    import bluesky.plan_stubs as bps

    rows = list(PV_DF.itertuples(index=False))
    row_groups = [row.group for row in rows]
    row_types = [row.type for row in rows]
    beamline = (
        _build_synthetic_beamline()
        if (USE_SYNTHETIC_MOTORS or USE_SYNTHETIC_DATA)
        else None
    )

    if USE_SYNTHETIC_MOTORS:
        assert beamline is not None
        motors = beamline.build_motors()
    else:
        if any(not row.setpoint_pv or not row.readback_pv for row in rows):
            raise ValueError("Live mode requires setpoint and readback PVs for every PV_DF row")
        motors = [
            make_setpoint_readback_axis(
                name=row.name,
                setpoint_pv=row.setpoint_pv,
                readback_pv=row.readback_pv,
                tolerance=float(row.tolerance),
                timeout=MOVE_TIMEOUT_SECONDS,
                limits=tuple(row.safe_bounds),
            )
            for row in rows
        ]

    recorder = BenchmarkRecorder() if benchmark_acq else None
    if USE_SYNTHETIC_DATA:
        acquire_full = make_synthetic_acquire(_full_simulator(beamline))
        dae = None
    else:
        dae = make_live_dae(
            duration=DURATION,
            instrument=INSTRUMENT,
            period_per_point=PERIOD_PER_POINT,
            read_time_axis=True,
            benchmark_recorder=recorder,
        )
        acquire_full = make_live_ibex_dae_acquire(
            dae, shared_run=PERIOD_PER_POINT
        )

    stages = []
    for stage_number, (selector, noise_multiplier) in enumerate(OPTIMISATION_STAGES):
        indices = _stage_indices_for_selector(row_groups, row_types, selector)
        stage_rows = [rows[index] for index in indices]
        metrics = {row.metric for row in stage_rows}
        if len(metrics) != 1:
            raise ValueError(
                f"All PVs selected by {selector!r} must use the same metric"
            )
        bounds = [tuple(row.safe_bounds) for row in stage_rows]
        metric = _metric_for_group(metrics.pop())
        if len(stage_rows) > 1 and (PLOT_LIVE or PLOT_IMAGE_PATH is not None):
            metric = live_metric_monitor(
                bounds=bounds,
                axes=PLOT_AXES,
                alpha=METRIC_ALPHA,
                asymmetry_rebin=PLOT_ASYMMETRY_REBIN,
                asymmetry_time_window_ns=PLOT_ASYMMETRY_TIME_WINDOW_NS,
                min_bin_counts=MIN_BIN_COUNTS,
                grid_size=PLOT_GRID_SIZE,
                minimum_points=PLOT_MINIMUM_POINTS,
                random_state=RANDOM_SEED + stage_number,
                show=PLOT_LIVE,
                save_path=PLOT_IMAGE_PATH,
            )(metric)
            metric.set_axis_labels([row.name for row in stage_rows])
        stages.append((
            stage_number, selector, noise_multiplier, indices, bounds, metric,
            [row.minimum_step_size for row in stage_rows],
            [row.precision for row in stage_rows],
            max(row.settle_seconds for row in stage_rows),
        ))

    # Matplotlib GUI objects must be created before the RunEngine starts.
    # Stage execution may run on a worker thread, so later boundaries only
    # show and hide these prepared windows.
    for _, _, _, _, _, metric, _, _, _ in stages:
        if hasattr(metric, "open"):
            metric.open()
            metric.deactivate()

    connected_devices = [*motors] + ([] if dae is None else [dae])

    def plan():
        yield from ensure_connected(*connected_devices, timeout=90)

        collimation_initial_moves = [
            item
            for row, motor in zip(rows, motors)
            if row.type == "collimation"
            for item in (motor, float(row.initial_position))
        ]
        if collimation_initial_moves:
            print("Moving collimation motors to configured initial positions...")
            yield from bps.mv(*collimation_initial_moves)
            collimation_settle = max(
                (row.settle_seconds for row in rows if row.type == "collimation"),
                default=0.0,
            )
            if collimation_settle:
                yield from bps.sleep(collimation_settle)

        other_initial_moves = [
            item
            for row, motor in zip(rows, motors)
            if row.type != "collimation"
            for item in (motor, float(row.initial_position))
        ]
        if other_initial_moves:
            print("Moving other motors to configured initial positions...")
            yield from bps.mv(*other_initial_moves)
            other_settle = max(
                (row.settle_seconds for row in rows if row.type != "collimation"),
                default=0.0,
            )
            if other_settle:
                yield from bps.sleep(other_settle)

        if dae is not None and PERIOD_PER_POINT:
            yield from bps.stage(dae)
        full_position = np.empty(len(motors), dtype=float)
        for index, motor in enumerate(motors):
            full_position[index] = float((yield from bps.rd(motor)))
        total_measurements = 0
        optimised_indices: set[int] = set()
        try:
            for (
                stage_number, selector, noise_multiplier, indices, bounds, metric,
                minimum_steps, precisions, settle_seconds,
            ) in stages:
                initial_center = [
                    full_position[index]
                    if index in optimised_indices
                    else rows[index].initial_guess
                    for index in indices
                ]
                initial_points = _initial_coordinates_for_stage(
                    [rows[index].name for index in indices],
                    bounds,
                    initial_center,
                    precisions,
                    random_state=RANDOM_SEED + stage_number,
                    use_steering_grid=not any(
                        index in optimised_indices for index in indices
                    ),
                )
                required_initial = len(initial_points) + INITIAL_REPEATS - 1
                remaining = (
                    MAX_PERIODS - total_measurements
                    if dae is not None and PERIOD_PER_POINT
                    else MAX_MEASUREMENTS
                )
                if remaining < required_initial:
                    raise ValueError(
                        f"Not enough acquisition capacity for {selector!r}: "
                        f"need {required_initial}, have {remaining}"
                    )

                def acquire_group(coordinate, *, _indices=indices):
                    full_position[_indices] = coordinate
                    return (yield from acquire_full(full_position.copy()))

                print(f"==============================Stage {stage_number + 1}/{len(stages)}==============================")
                print(
                    f"NOW OPTIMISING {selector} with noise multiplier "
                    f"{noise_multiplier:.3g}"
                )
                print(f"Moving motors {[motors[index].name for index in indices]}")

                if len(indices) == 1:
                    print(
                        "Live plots aren't possible for 1D optimisations; "
                        "continuing without a live plot for this stage."
                    )
                elif hasattr(metric, "activate"):
                    metric.activate()
                try:
                    result = yield from minimize_plan(
                        motors=[motors[index] for index in indices],
                        bounds=bounds,
                        acquire=acquire_group,
                        extract_metrics=metric,
                        accuracy_noise_multiplier=noise_multiplier,
                        initial_coordinates=initial_points,
                        initial_repeats=INITIAL_REPEATS,
                        max_measurements=min(MAX_MEASUREMENTS, remaining),
                        max_acquisitions=(
                            remaining if dae is not None and PERIOD_PER_POINT else None
                        ),
                        minimum_step_sizes=minimum_steps,
                        precisions=precisions,
                        settle_seconds=settle_seconds,
                        final_position="best_measured",
                        random_state=RANDOM_SEED + stage_number,
                        verbose=VERBOSE,
                        minimum_estimate_points=MINIMUM_ESTIMATE_POINTS,
                        benchmark_recorder=recorder,
                    )
                finally:
                    if hasattr(metric, "deactivate"):
                        metric.deactivate()
                total_measurements += result.n_measurements
                optimised_indices.update(indices)
                for index, motor in enumerate(motors):
                    full_position[index] = float((yield from bps.rd(motor)))
        finally:
            if dae is not None and PERIOD_PER_POINT:
                yield from bps.unstage(dae)
        print("Final PV settings:")
        for row, value in zip(rows, full_position):
            print(f"  {row.name} ({row.setpoint_pv or 'synthetic'}): {value:.6g}")
        print("Total measurements:", total_measurements)
        return full_position

    return plan()
