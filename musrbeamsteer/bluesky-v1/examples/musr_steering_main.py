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
        "initial_guess", "safe_bounds", "settle_seconds",
        "minimum_step_size", "precision", "metric",
    ],
    data=[
        ["musr_steering_1", "steering", [1, 3], "IN:MUSR:KEPCO_04:CURRENT:SP", "IN:MUSR:KEPCO_04:CURRENT", 0.01, 0.0, (-0.5, 0.5), 1.0, 0.01, 3, "asym_diff_count_rate"],
        ["musr_steering_2", "steering", [1, 3], "IN:MUSR:KEPCO_05:CURRENT:SP", "IN:MUSR:KEPCO_05:CURRENT", 0.01, 0.0, (-1.5, 1.5), 1.0, 0.01, 3, "asym_diff_count_rate"],
        ["musr_focusing_1", "focusing", [2], "IN:MUONFE:GENESYS_03:1:CURR:SP", "IN:MUONFE:GENESYS_03:1:CURR", 0.01, 0.0, (-2.0, 2.0), 1.0, 0.01, 3, "asym_diff_count_rate"],
        ["musr_focusing_2", "focusing", [2], "IN:MUONFE:GENESYS_03:2:CURR:SP", "IN:MUONFE:GENESYS_03:2:CURR", 0.01, 0.0, (-2.0, 2.0), 1.0, 0.01, 3, "asym_diff_count_rate"],
        ["musr_slits", "collimation", [3], "IN:MUSR:MUONJAWS_01:POSN:SP", "IN:MUSR:MUONJAWS_01:POSN", 0.01, 6.0, (2.0, 20.0), 1.0, 0.01, 3, "asym_diff_count_rate"],
    ],
)

# Ordered optimisation stages. Selectors can be group values or PV types.

STEER_ORDER_ACCURACIES = (
    ("1", 0.01),
    ("2", 0.001),
    ("3", 0.001),
)

"""
STEER_ORDER_ACCURACIES = (
    ("steering", 0.1),
    ("focusing", 0.001),
    ("steering", 0.001),
    ("collimation", 0.001),
)
"""


MOVE_TIMEOUT_SECONDS = 30.0

INITIAL_EDGE_MARGIN_FRACTION = 0.10  # keep initial points 10% from each edge
# Each dimension is sampled with sigma=distance to the nearest bound / 3.
# Initial draws are rejected, not clipped, when outside the interior margin.

# Use the SAME duration for synthetic and real modes.
# DURATION = AcquisitionDuration.good_frames(500)
DURATION = AcquisitionDuration.events(1_000_000)
# DURATION = AcquisitionDuration.seconds(10.0)

# Synthetic beamline geometry and true optima (used when USE_SYNTHETIC_DATA=True).
# These describe the synthetic beam, NOT the user's initial guess.
CENTER = [0.1, -0.3, 0.0, 0.0, 10.0]  # per-row true steering/focusing centres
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
            initial_value=float(row.initial_guess),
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


def _validate_pv_configuration() -> None:
    required = {
        "name", "type", "group", "setpoint_pv", "readback_pv", "tolerance",
        "initial_guess", "safe_bounds", "settle_seconds",
        "minimum_step_size", "precision", "metric",
    }
    if set(PV_DF.columns) != required:
        raise ValueError(f"PV_DF columns must be exactly {sorted(required)}")
    if PV_DF.empty or PV_DF["name"].duplicated().any():
        raise ValueError("PV_DF must contain unique motor names")
    if USE_SYNTHETIC_DATA and len(CENTER) != len(PV_DF):
        raise ValueError("CENTER length must match the number of rows in PV_DF")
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
        if not lower <= row.initial_guess <= upper:
            raise ValueError(f"initial_guess outside safe_bounds for {row.name!r}")
        if row.settle_seconds < 0 or row.tolerance <= 0:
            raise ValueError(f"Invalid timing/tolerance for {row.name!r}")
        if not isinstance(row.precision, (int, np.integer)) or row.precision < 0:
            raise ValueError(f"Invalid precision for {row.name!r}")
    groups = PV_DF["group"].tolist()
    types = PV_DF["type"].tolist()
    for selector, accuracy in STEER_ORDER_ACCURACIES:
        if not _stage_indices_for_selector(groups, types, selector):
            raise ValueError(
                f"Optimisation selector {selector!r} matches no PV_DF group or type"
            )
        if not np.isfinite(accuracy) or accuracy <= 0:
            raise ValueError(f"Invalid accuracy for {selector!r}")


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
    for stage_number, (selector, accuracy) in enumerate(STEER_ORDER_ACCURACIES):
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
            stage_number, selector, accuracy, indices, bounds, metric,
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

        # Fully open collimation slits before reading starting positions or steering
        slit_moves = [
            item
            for row, motor in zip(rows, motors)
            if row.type == "collimation"
            for item in (motor, float(row.safe_bounds[1]))
        ]
        
        if slit_moves:
            print("Opening collimation slits to upper bound before steering...")
            yield from bps.mv(*slit_moves)
            slit_settle = max(
                (row.settle_seconds for row in rows if row.type == "collimation"),
                default=0.0,
            )
            if slit_settle:
                yield from bps.sleep(slit_settle)

        if dae is not None and PERIOD_PER_POINT:
            yield from bps.stage(dae)
        full_position = np.empty(len(motors), dtype=float)
        for index, motor in enumerate(motors):
            full_position[index] = float((yield from bps.rd(motor)))
        total_measurements = 0
        try:
            for (
                stage_number, selector, accuracy, indices, bounds, metric,
                minimum_steps, precisions, settle_seconds,
            ) in stages:
                initial_points = gaussian_initial_coordinates(
                    bounds,
                    [rows[index].initial_guess for index in indices],
                    n_points=2 * len(indices) + 1,
                    edge_margin_fraction=INITIAL_EDGE_MARGIN_FRACTION,
                    precisions=precisions,
                    random_state=RANDOM_SEED + stage_number,
                )
                required_initial = 2 * len(indices) + 2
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
                print(f"NOW OPTIMISING {selector} with accuracy {accuracy:.3g}")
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
                        accuracy=accuracy,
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
