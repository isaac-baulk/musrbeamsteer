"""MUSR multi-stage beamline optimisation, with no muon beam / no DAE required.

Configure via ``SteeringConfig`` (or pass a custom instance from a GUI/script
to ``make_plan(config)``).
"""
from __future__ import annotations
import os
prefix = os.environ.get("MYPVPREFIX", "IN:MUSR")

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import ClassVar, Literal
import numpy as np
import pandas as pd
from scipy.stats import qmc

from .acquisition import make_live_ibex_dae_acquire, make_synthetic_acquire
from .benchmarking import BenchmarkRecorder, output_path
from .bluesky_integration import minimize_plan
from .gp_kg_minimizer import (
    GPFitWarning,
    GPPrior,
    OptimumUncertainty,
    SearchResult,
    _format_value,
    _validate_minimum_measurement_counts,
    format_optimum_uncertainty,
    gaussian_initial_coordinates,
    optimum_uncertainty,
    trust_region_bounds,
)
from .isis_dae import AcquisitionDuration, make_live_dae
from .live_monitor import live_metric_monitor
from .musr_metrics import (
    asym_diff_count_rate_metric,
    asym_squared_count_rate_metric,
    integrated_asymmetry_metric,
    pca_asymmetry_metric,
)
from .positioners import make_setpoint_readback_axis
from .synthetic import (
    SyntheticBeamline,
    SyntheticQuadrupole,
    SyntheticSlits,
    SyntheticSteering,
)

InitialCoordinateShape = Literal["grid", "cross", "gaussian", "sobol", "even"]
FinalPosition = Literal["best_measured", "model"]
PLATEAU_WINDOW_SPAN_FRACTION = 0.1
PLATEAU_EDGE_FRACTION_THRESHOLD = 0.1
INITIAL_COORDINATE_SHAPES: tuple[InitialCoordinateShape, ...] = (
    "grid",
    "cross",
    "gaussian",
    "sobol",
    "even",
)
OptimisationStage = (
    tuple[str | int, float]
    | tuple[str | int, float, InitialCoordinateShape]
)


def default_pv_df() -> pd.DataFrame:
    """Return a fresh copy of the default MUSR PV configuration table."""
    return pd.DataFrame(
        columns=list(SteeringConfig.PV_COLUMNS),
        data=[
            ["musr_steering_1", "steering", [1, 3], "IN:MUSR:KEPCO_04:CURRENT:SP", "IN:MUSR:KEPCO_04:CURRENT", 0.01, 0.0, 0.0, (-0.5, 0.5), 1.0, 0.01, 3, "asym_diff_count_rate", 10.0],
            ["musr_steering_2", "steering", [1, 3], "IN:MUSR:KEPCO_05:CURRENT:SP", "IN:MUSR:KEPCO_05:CURRENT", 0.01, 0.0, 0.0, (-1.5, 1.5), 1.0, 0.01, 3, "asym_diff_count_rate", 10.0],
            ["musr_focusing_1", "focusing", [2], "IN:MUONFE:GENESYS_03:1:CURR:SP", "IN:MUONFE:GENESYS_03:1:CURR", 0.01, 43.5, 43.5, (36.96, 50.02), 1.0, 0.01, 3, "asym_diff_count_rate", 10.0],
            ["musr_focusing_2", "focusing", [2], "IN:MUONFE:GENESYS_03:2:CURR:SP", "IN:MUONFE:GENESYS_03:2:CURR", 0.01, 61.5, 61.5, (52.28, 70.72), 1.0, 0.01, 3, "asym_diff_count_rate", 10.0],
            ["musr_slits", "collimation", [3], "IN:MUSR:MUONJAWS_01:POSN:SP", "IN:MUSR:MUONJAWS_01:POSN", 0.01, 12.0, 6.0, (2.0, 12.0), 1.0, 0.1, 3, "asym_diff_count_rate", 45.0],
        ],
    )


@dataclass
class MetricConfig:
    """Live-histogram metric settings."""
    SUPPORTED_METRICS: ClassVar[tuple[str, ...]] = (
        "asym_diff_count_rate",
        "asym_squared_count_rate",
        "integrated_asymmetry",
        "pca",
    )
    time_window_ns: tuple[float, float] = (500, 30000.0) #cuts from time zero
    rebin: int = 1
    alpha: float = 1.53
    background_asymmetry: float = 0.27
    min_bin_counts: float = 10.0


@dataclass
class SyntheticConfig:
    """Synthetic beamline geometry and Kubo--Toyabe simulation settings."""
    center: list[float] = field(default_factory=lambda: [0.1, -0.3, 44.0, 59.0, 8.0])
    min_beam_sigma_mm: float = 2.0
    sample_half_width_mm: float = 5.0
    aperture_half_width_mm: float | None = None
    steering_mm_per_unit: float = 10.0
    quad_defocus_rate: float = 4.0

    kt_delta_us_inv: float = 0.75
    initial_asymmetry: float = 0.23
    muon_lifetime_us: float = 2.1969811
    counts_per_good_frame: float = 500.0
    good_frames_per_second: float = 40.0
    bin_width_ns: float = 16.0
    max_time_us: float = 32.0

    @property
    def n_time_bins(self) -> int:
        return round(self.max_time_us * 1000 / self.bin_width_ns)


@dataclass
class LivePlotConfig:
    """2D GP-predicted metric, asymmetry plot and optional MP4 output settings."""
    plot_live: bool = True
    axes: tuple[int, int] | None = None
    grid_size: int = 65
    minimum_points: int = 1024
    asymmetry_rebin: int = 8
    asymmetry_time_window_ns: tuple[float, float] = (500, 32000.0)
    image_path: str | None = None
    video_path: str | None = None

    @property
    def enabled(self) -> bool:
        return (
            self.plot_live
            or self.image_path is not None
            or self.video_path is not None
        )


@dataclass
class SteeringConfig:
    """Top-level configuration for MUSR multi-stage beamline optimisation."""
    PV_COLUMNS: ClassVar[tuple[str, ...]] = (
        "name", "type", "group", "setpoint_pv", "readback_pv", "tolerance",
        "initial_position", "initial_guess", "safe_bounds", "settle_seconds",
        "minimum_step_size", "precision", "metric", "timeout",
    )
    PV_TYPES: ClassVar[tuple[str, ...]] = (
        "steering",
        "focusing",
        "collimation",
    )

    use_synthetic_data: bool = False
    use_synthetic_motors: bool = False
    max_periods: int = 37
    period_per_point: bool = True
    benchmark_acq: bool = False
    output_basename: str = "musr_beam_steering"
    export_video: bool = False
    instrument: str = "MUSR_LONGITUDINAL"

    pv_df: pd.DataFrame = field(default_factory=default_pv_df)

    # ACCURACIES

    accuracy_mode: str | None = "fraction" # fractionor noise to set as multiple of noise level in kg
    accuracy_baseline: float = 0.0

    """

    fractions:
    optimisation_stages=(
        ("steering", 0.01, "grid"),      # coarse first pass
        ("focusing", 0.01, "cross"),
        ("collimation", 0.01, "cross"),
        ("steering", 0.005, "cross"),     # final fine steering
    )
    """

    optimisation_stages: tuple[OptimisationStage, ...] = (
        ("steering", 0.01, "sobol"),
        ("focusing", 0.01, "sobol"),
        ("collimation", 0.01, "even"),
        ("steering", 0.005, "sobol"),     # final fine steering
    )

    # Stopping tolerance as a fraction of the signal found (metric units), e.g.
    # 0.01 = stop when one more measurement is expected to improve the metric
    # by < 1% of |best - accuracy_baseline|. When set it replaces the per-stage
    # noise multipliers in optimisation_stages. accuracy_baseline is the metric
    # value meaning "no signal" (0 if the metric vanishes off the sample).

    move_timeout_seconds: float = 30.0
    initial_edge_margin_fraction: float = 0.10
    steering_initial_design_offsets: dict[str, float] = field(
        default_factory=lambda: {
            "musr_steering_1": 0.4,
            "musr_steering_2": 0.4,
        }
    )
    duration: AcquisitionDuration = field(
        default_factory=lambda: AcquisitionDuration.events(1_000_000)
    )

    max_measurements: int = 50
    initial_repeats: int = 3
    minimum_adaptive_points: int = 0
    minimum_consecutive_stopping_measurements: int = 0
    verbose: int = 2
    minimum_estimate_points: int = 1024
    final_position: FinalPosition = "best_measured"
    # Centre broad loss windows or edge-limited ranges when choosing the final position.
    plateau_aware_final_position: bool = True
    random_seed: int = 20261142

    # Optional reuse of learned information when a motor is optimised again.
    # GP warm-starting is disabled by default; trust-region narrowing remains
    # a separate opt-in behavior.
    # warm_start_gp: initialize the GP from earlier length-scales and constrain
    #   them to [l/f, l*f] (f = warm_start_bounds_factor); if that fit warns,
    #   the ordinary unconstrained fit is used instead.
    # trust_region: shrink the search window of a revisited motor to
    #   +/- trust_region_length_scales fitted length-scales around its current
    #   position (never below trust_region_min_fraction of the safe range).
    warm_start_gp: bool = True
    warm_start_bounds_factor: float = 4.0
    trust_region: bool = False
    trust_region_length_scales: float = 3.0
    trust_region_min_fraction: float = 0.15

    # After each stage, report the statistical uncertainty of the optimum
    # position on each motor axis (see optimum_uncertainty). loss_fraction sets
    # the "x%-loss window": the range over which the metric stays within that
    # fraction of its best (above accuracy_baseline).
    report_uncertainty: bool = True
    uncertainty_loss_fraction: float = 0.01
    # Also show the (very conservative) GP-posterior 95% interval; it can span
    # most of the search range when there are few measurements.
    report_conservative_bound: bool = False

    metric: MetricConfig = field(default_factory=MetricConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)
    live_plot: LivePlotConfig = field(default_factory=LivePlotConfig)

    def validate(self) -> None:
        """Validate PV table, bounds, offsets, and stage selectors."""
        required = set(SteeringConfig.PV_COLUMNS)

        if (
            not self.output_basename
            or self.output_basename in (".", "..")
            or any(
                character in self.output_basename
                for character in '<>:"/\\|?*'
            )
            or self.output_basename.endswith((".", " "))
        ):
            raise ValueError(
            "output_basename must be a filename core without path separators."
            )
        try:
            default_timeout = float(self.move_timeout_seconds)
        except (TypeError, ValueError):
            raise ValueError(
            "move_timeout_seconds must be finite and > 0."
            ) from None
        if not np.isfinite(default_timeout) or default_timeout <= 0:
            raise ValueError("move_timeout_seconds must be finite and > 0.")
        if set(self.pv_df.columns) != required:
            raise ValueError(f"pv_df columns must be exactly {sorted(required)}")
        if self.pv_df.empty or self.pv_df["name"].duplicated().any():
            raise ValueError("pv_df must contain unique motor names")
        if self.use_synthetic_data and len(self.synthetic.center) != len(self.pv_df):
            raise ValueError("synthetic.center length must match the number of rows in pv_df")
        if (
            not np.isfinite(self.initial_edge_margin_fraction)
            or not 0 <= self.initial_edge_margin_fraction < 0.5
        ):
            raise ValueError("initial_edge_margin_fraction must be in [0, 0.5)")
        if self.accuracy_mode is not None and self.accuracy_mode not in ("noise", "fraction"):
            raise ValueError("accuracy_mode must be 'noise', 'fraction', or None")
        _validate_minimum_measurement_counts(
            self.minimum_adaptive_points,
            self.minimum_consecutive_stopping_measurements,
        )
        if self.final_position not in ("best_measured", "model"):
            raise ValueError(
                "final_position must be 'best_measured' or 'model'"
            )
        if not np.isfinite(self.accuracy_baseline):
            raise ValueError("accuracy_baseline must be finite")
        if (
            not np.isfinite(self.warm_start_bounds_factor)
            or self.warm_start_bounds_factor <= 1
        ):
            raise ValueError("warm_start_bounds_factor must be finite and > 1")
        if (
            not np.isfinite(self.trust_region_length_scales)
            or self.trust_region_length_scales <= 0
        ):
            raise ValueError("trust_region_length_scales must be finite and > 0")
        if (
            not np.isfinite(self.trust_region_min_fraction)
            or not 0 < self.trust_region_min_fraction <= 1
        ):
            raise ValueError("trust_region_min_fraction must be in (0, 1]")
        if not self.use_synthetic_motors and (
            self.pv_df["setpoint_pv"].eq("").any() or self.pv_df["readback_pv"].eq("").any()
        ):
            raise ValueError("Live mode requires setpoint and readback PVs for every pv_df row")

        for _, row in self.pv_df.iterrows():
            pv_name = row["name"]
            try:
                lower, upper = (float(value) for value in row.safe_bounds)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid safe_bounds for {pv_name!r}") from None
            if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
                raise ValueError(f"Invalid safe_bounds for {pv_name!r}")
            try:
                initial_position = float(row.initial_position)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid initial_position for {pv_name!r}") from None
            if not np.isfinite(initial_position) or not lower <= initial_position <= upper:
                raise ValueError(f"initial_position outside safe_bounds for {pv_name!r}")
            if not lower <= row.initial_guess <= upper:
                raise ValueError(f"initial_guess outside safe_bounds for {pv_name!r}")
            if row.settle_seconds < 0 or row.tolerance <= 0:
                raise ValueError(f"Invalid timing/tolerance for {pv_name!r}")
            try:
                timeout = float(row.timeout)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid timeout for {pv_name!r}") from None
            if not np.isfinite(timeout) or timeout <= 0:
                raise ValueError(f"Invalid timeout for {pv_name!r}")
            if not isinstance(row.precision, (int, np.integer)) or row.precision < 0:
                raise ValueError(f"Invalid precision for {pv_name!r}")
            if row.type == "steering":
                try:
                    offset = float(self.steering_initial_design_offsets.get(pv_name))
                except (TypeError, ValueError):
                    offset = float("nan")
                interior_half_width = (
                    (1 - 2 * self.initial_edge_margin_fraction)
                    * (upper - lower)
                    / 2
                )
                if (
                    not np.isfinite(offset)
                    or offset <= 0
                    or offset > interior_half_width + 1e-12
                ):
                    raise ValueError(
                        f"Invalid steering initial-design offset for {pv_name!r}"
                    )

        groups = self.pv_df["group"].tolist()
        types = self.pv_df["type"].tolist()
        for stage in self.optimisation_stages:
            if len(stage) not in (2, 3):
                raise ValueError(
                    "Each optimisation stage must be "
                    "(selector, noise_multiplier[, initial_shape])"
                )
            selector, noise_multiplier = stage[0], stage[1]
            initial_shape = stage[2] if len(stage) == 3 else None
            indices = _stage_indices_for_selector(groups, types, selector)
            if not indices:
                raise ValueError(
                    f"Optimisation selector {selector!r} matches no pv_df group or type"
                )
            if not np.isfinite(noise_multiplier) or noise_multiplier <= 0:
                raise ValueError(f"Invalid noise multiplier for {selector!r}")
            if (
                initial_shape is not None
                and initial_shape not in INITIAL_COORDINATE_SHAPES
            ):
                raise ValueError(
                    f"Invalid initial coordinate shape {initial_shape!r}; "
                    f"choose one of {INITIAL_COORDINATE_SHAPES}"
                )
            if initial_shape == "grid" and (
                len(indices) != 2
                or any(types[index] != "steering" for index in indices)
            ):
                raise ValueError(
                    "The grid initial design requires a selector "
                    "matching exactly two steering motors"
                )
            if initial_shape == "cross" and len(indices) != 2:
                raise ValueError(
                    "The cross initial design requires a selector matching "
                    "exactly two motors"
                )
            if initial_shape == "even" and len(indices) != 1:
                raise ValueError(
                    "The even initial design requires a selector matching "
                    "exactly one motor"
                )


def _build_synthetic_beamline(config: SteeringConfig) -> SyntheticBeamline:
    """Build a SyntheticBeamline matching the rows and types in config.pv_df."""
    synth = config.synthetic
    elements = []
    steer_axes = ("x", "y")
    quad_planes = ("x", "y")
    steer_count = 0
    quad_count = 0

    for i, row in enumerate(config.pv_df.itertuples(index=False)):
        common = dict(
            name=row.name,
            setpoint_pv=row.setpoint_pv,
            readback_pv=row.readback_pv,
            safe_bounds=tuple(row.safe_bounds),
            initial_value=float(row.initial_position),
            readback_tolerance=float(row.tolerance),
            timeout=float(row.timeout),
        )
        if row.type == "steering":
            elements.append(
                SyntheticSteering(
                    **common,
                    axis=steer_axes[steer_count % 2],
                    center=float(synth.center[i]),
                    mm_per_unit=synth.steering_mm_per_unit,
                )
            )
            steer_count += 1
        elif row.type == "focusing":
            elements.append(
                SyntheticQuadrupole(
                    **common,
                    plane=quad_planes[quad_count % 2],
                    focus_center=float(synth.center[i]),
                    defocus_rate=synth.quad_defocus_rate,
                )
            )
            quad_count += 1
        elif row.type == "collimation":
            elements.append(SyntheticSlits(**common))
        else:
            raise ValueError(f"Unsupported synthetic element type {row.type!r}")

    return SyntheticBeamline(
        elements=tuple(elements),
        min_beam_sigma=synth.min_beam_sigma_mm,
        sample_half_width=synth.sample_half_width_mm,
        aperture_half_width=synth.aperture_half_width_mm,
    )


def _full_simulator(
    config: SteeringConfig,
    beamline: SyntheticBeamline | None = None,
):
    if beamline is None:
        beamline = _build_synthetic_beamline(config)
    synth = config.synthetic
    return partial(
        beamline.simulate,
        delta_us_inv=synth.kt_delta_us_inv,
        initial_asymmetry=synth.initial_asymmetry,
        duration=config.duration,
        muon_lifetime_us=synth.muon_lifetime_us,
        counts_per_frame=synth.counts_per_good_frame,
        good_frames_per_second=synth.good_frames_per_second,
        n_time_bins=synth.n_time_bins,
        max_time_us=synth.max_time_us,
        rng=np.random.default_rng(config.random_seed),
    )


def make_simulator(config: SteeringConfig | None = None):
    """Create the full-dimensional synthetic acquisition simulator."""
    return _full_simulator(config or SteeringConfig())


def _metric_for_group(metric_name: str, metric_cfg: MetricConfig):
    options = dict(
        alpha=metric_cfg.alpha,
        time_window_ns=metric_cfg.time_window_ns,
        rebin=metric_cfg.rebin,
        min_bin_counts=metric_cfg.min_bin_counts,
    )
    if metric_name == "integrated_asymmetry":
        return integrated_asymmetry_metric(**options)
    if metric_name == "pca":
        return pca_asymmetry_metric(**options)
    if metric_name == "asym_squared_count_rate":
        return asym_squared_count_rate_metric(**options)
    if metric_name == "asym_diff_count_rate":
        return asym_diff_count_rate_metric(
            **options, background_asym=metric_cfg.background_asymmetry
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


def _stage_gp_fit_report(
    stage_number: int,
    selector: str | int,
    names: Sequence[str],
    result: SearchResult,
) -> tuple[str, dict[str, object]]:
    """Format fitted GP values for console and benchmark log output."""
    noise_sigma = float(result.estimated_noise_std)
    length_scales: dict[str, float | None] = {}
    sigma: float | None = None
    snr: float | None = None

    if result.gp_prior is not None:
        for name, value in zip(names, result.gp_prior.length_scales):
            value_float = float(value)
            length_scales[name] = value_float if np.isfinite(value_float) else None
        if result.gp_prior.signal_variance is not None:
            candidate_sigma = float(np.sqrt(result.gp_prior.signal_variance))
            if np.isfinite(candidate_sigma) and candidate_sigma >= 0:
                sigma = candidate_sigma
                if np.isfinite(noise_sigma) and noise_sigma > 0:
                    candidate_snr = sigma / noise_sigma
                    if np.isfinite(candidate_snr):
                        snr = candidate_snr

    ls_text = ", ".join(
        f"{name}={value:.6g}" if value is not None else f"{name}=n/a"
        for name, value in length_scales.items()
    ) or "n/a"
    sigma_text = f"{sigma:.6g}" if sigma is not None else "n/a"
    snr_text = f"{snr:.6g}" if snr is not None else "n/a"
    noise_text = (
        f"{noise_sigma:.6g}"
        if np.isfinite(noise_sigma)
        else "n/a"
    )
    line = (
        f"Stage {stage_number + 1} ({selector}) fitted GP: "
        f"length_scales={ls_text}; sigma={sigma_text}; "
        f"noise_sigma={noise_text}; SNR={snr_text}"
    )
    data: dict[str, object] = {
        "stage": stage_number + 1,
        "selector": selector,
        "length_scales": length_scales,
        "sigma": sigma,
        "noise_sigma": noise_sigma if np.isfinite(noise_sigma) else None,
        "snr": snr,
        "converged": result.converged,
        "model_fit_ok": result.model_fit_ok,
    }
    return line, data


def _plateau_aware_position(
    position: Sequence[float],
    bounds: Sequence[Sequence[float]],
    precisions: Sequence[int],
    uncertainty: OptimumUncertainty | None,
    *,
    enabled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose plateau centres and ensure positions are strictly inside bounds."""
    selected = np.asarray(position, dtype=float).copy()
    bounds_array = np.asarray(bounds, dtype=float)
    digits = np.asarray(precisions, dtype=int)
    if (
        selected.shape != (len(bounds_array),)
        or bounds_array.ndim != 2
        or bounds_array.shape[1] != 2
        or digits.shape != selected.shape
    ):
        raise ValueError("Position, bounds, and precisions must have matching dimensions")

    range_dimensions = np.zeros(len(selected), dtype=bool)
    if uncertainty is not None:
        spans = bounds_array[:, 1] - bounds_array[:, 0]
        windows = np.asarray(uncertainty.loss_window, dtype=float)
        intervals = np.asarray(uncertainty.ci95, dtype=float)
        if windows.shape != bounds_array.shape or intervals.shape != bounds_array.shape:
            raise ValueError("Uncertainty dimensions must match search bounds")
        window_widths = windows[:, 1] - windows[:, 0]
        broad_window = window_widths > PLATEAU_WINDOW_SPAN_FRACTION * spans
        window_at_bound = (
            (windows[:, 0] <= bounds_array[:, 0] + 1e-9 * spans)
            | (windows[:, 1] >= bounds_array[:, 1] - 1e-9 * spans)
        )
        interval_at_bound = (
            (intervals[:, 0] <= bounds_array[:, 0] + 1e-9 * spans)
            | (intervals[:, 1] >= bounds_array[:, 1] - 1e-9 * spans)
        )
        edge_limited = (
            uncertainty.edge_fraction > PLATEAU_EDGE_FRACTION_THRESHOLD
        )
        range_dimensions = broad_window | (
            edge_limited & (window_at_bound | interval_at_bound)
        )
        if enabled:
            selected[range_dimensions] = windows[range_dimensions].mean(axis=1)

    for axis, (lower, upper) in enumerate(bounds_array):
        centered = enabled and range_dimensions[axis]
        precision = int(digits[axis])
        if centered and precision >= 0:
            selected[axis] = np.round(selected[axis], precision)
        if lower < selected[axis] < upper:
            continue
        if precision >= 0:
            scale = 10.0 ** precision
            lower_tick = np.floor(lower * scale + 1e-10) + 1
            upper_tick = np.ceil(upper * scale - 1e-10) - 1
            if lower_tick > upper_tick:
                raise ValueError(
                    f"No representable interior position for search bounds "
                    f"[{lower}, {upper}] at precision {precision}"
                )
            selected[axis] = np.clip(
                np.round(selected[axis] * scale),
                lower_tick,
                upper_tick,
            ) / scale
        else:
            selected[axis] = np.clip(
                selected[axis],
                np.nextafter(lower, upper),
                np.nextafter(upper, lower),
            )
    return selected, range_dimensions


def _cross_initial_coordinates(
    bounds: Sequence[Sequence[float]],
    center: Sequence[float],
    offsets: Sequence[float],
    precisions: Sequence[int],
) -> list[np.ndarray]:
    """Make a five-point cross, shrinking offsets to fit safe bounds."""
    bounds_array = np.asarray(bounds, dtype=float)
    center_array = np.asarray(center, dtype=float)
    requested_offsets = np.asarray(offsets, dtype=float)
    digits = np.asarray(precisions)
    if (
        bounds_array.shape != (2, 2)
        or center_array.shape != (2,)
        or requested_offsets.shape != (2,)
        or digits.shape != (2,)
        or not np.all(np.isfinite(bounds_array))
        or not np.all(np.isfinite(center_array))
        or not np.all(np.isfinite(requested_offsets))
        or not np.all(np.isfinite(digits))
        or np.any(bounds_array[:, 0] >= bounds_array[:, 1])
        or np.any(requested_offsets <= 0)
        or np.any(digits < 0)
        or np.any(digits != digits.astype(int))
        or not np.all(
            (bounds_array[:, 0] <= center_array)
            & (center_array <= bounds_array[:, 1])
        )
    ):
        raise ValueError("Invalid cross bounds, center, offsets, or precisions")

    digits = digits.astype(int)

    def round_coordinate(coordinate: Sequence[float]) -> np.ndarray:
        return np.asarray(
            [
                np.round(value, int(digits[axis]))
                for axis, value in enumerate(coordinate)
            ],
            dtype=float,
        )

    center_array = round_coordinate(center_array)
    if not np.all(
        (bounds_array[:, 0] <= center_array)
        & (center_array <= bounds_array[:, 1])
    ):
        raise ValueError("Rounded cross center falls outside safe bounds")

    clearance = np.minimum(
        center_array - bounds_array[:, 0],
        bounds_array[:, 1] - center_array,
    )
    offsets_array = np.minimum(requested_offsets, clearance)
    precision_scale = np.power(10.0, digits)
    scaled_offsets = offsets_array * precision_scale
    scaled_offsets += (
        np.finfo(float).eps * np.maximum(1.0, np.abs(scaled_offsets)) * 8
    )
    offsets_array = np.floor(scaled_offsets) / precision_scale
    if np.any(offsets_array <= 0):
        raise ValueError(
            "Cannot form a five-point cross at this center and precision"
        )

    dx, dy = offsets_array
    points = [
        center_array,
        center_array + [-dx, 0.0],
        center_array + [dx, 0.0],
        center_array + [0.0, -dy],
        center_array + [0.0, dy],
    ]
    points = [round_coordinate(point) for point in points]
    if len({tuple(point) for point in points}) != 5:
        raise ValueError(
            "Cross offsets must remain distinct at the configured precision"
        )
    if any(
        np.any(point < bounds_array[:, 0])
        or np.any(point > bounds_array[:, 1])
        for point in points
    ):
        raise ValueError("Rounded cross falls outside safe bounds")
    return points


def _steering_grid_initial_coordinates(
    bounds: Sequence[Sequence[float]],
    initial_guess: Sequence[float],
    offsets: Sequence[float],
    precisions: Sequence[int],
    edge_margin_fraction: float,
) -> list[np.ndarray]:
    """Make a safe 3x3 steering design around the initial coordinate."""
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
        or not 0 <= edge_margin_fraction < 0.5
    ):
        raise ValueError("Invalid bounds, center, offsets, precisions, or edge margin")

    spans = bounds_array[:, 1] - bounds_array[:, 0]
    interior_lower = bounds_array[:, 0] + edge_margin_fraction * spans
    interior_upper = bounds_array[:, 1] - edge_margin_fraction * spans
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


def _sobol_initial_coordinates(
    bounds: Sequence[Sequence[float]],
    precisions: Sequence[int],
    edge_margin_fraction: float,
    random_state: int,
) -> list[np.ndarray]:
    """Generate five scrambled Sobol points per dimension inside the margin."""
    bounds_array = np.asarray(bounds, dtype=float)
    if (
        bounds_array.ndim != 2
        or bounds_array.shape[0] == 0
        or bounds_array.shape[1] != 2
    ):
        raise ValueError("Sobol bounds must contain one lower/upper pair per dimension")
    digits_array = np.asarray(precisions, dtype=float)
    if (
        digits_array.shape != (bounds_array.shape[0],)
        or not np.all(np.isfinite(digits_array))
        or np.any(digits_array < 0)
        or np.any(digits_array != digits_array.astype(int))
    ):
        raise ValueError(
            "Sobol precisions must be non-negative integers per dimension"
        )
    if (
        not np.all(np.isfinite(bounds_array))
        or np.any(bounds_array[:, 0] >= bounds_array[:, 1])
        or not np.isfinite(edge_margin_fraction)
        or not 0 <= edge_margin_fraction < 0.5
    ):
        raise ValueError("Invalid Sobol bounds or initial-design edge margin")
        
    from numpy import random
    random_state = random.randint(100) 
    
    dimension = bounds_array.shape[0]
    point_count = 5 * dimension
    power = (point_count - 1).bit_length()
    unit_points = qmc.Sobol(
        d=dimension, scramble=True, seed=random_state
    ).random_base2(power)[:point_count]
    span = bounds_array[:, 1] - bounds_array[:, 0]
    lower = bounds_array[:, 0] + edge_margin_fraction * span
    upper = bounds_array[:, 1] - edge_margin_fraction * span
    points = lower + unit_points * (upper - lower)
    digits = digits_array.astype(int)
    points = np.asarray(
        [
            [
                np.round(value, int(digits[axis]))
                for axis, value in enumerate(point)
            ]
            for point in points
        ],
        dtype=float,
    )
    if np.any(points < lower - 1e-12) or np.any(points > upper + 1e-12):
        raise ValueError(
            "Rounded Sobol points fall outside the initial-design margin"
        )
    if len({tuple(point) for point in points}) != point_count:
        raise ValueError(
            "Sobol points are not distinct at the configured precision"
        )
    return [point for point in points]


def _even_initial_coordinates(
    bounds: Sequence[Sequence[float]],
    precisions: Sequence[int],
    edge_margin_fraction: float,
) -> list[np.ndarray]:
    """Generate five evenly spaced, precision-quantised points in one dimension."""
    bounds_array = np.asarray(bounds, dtype=float)
    digits = np.asarray(precisions)
    if (
        bounds_array.shape != (1, 2)
        or digits.shape != (1,)
        or not np.all(np.isfinite(bounds_array))
        or bounds_array[0, 0] >= bounds_array[0, 1]
        or not np.isfinite(edge_margin_fraction)
        or not 0 <= edge_margin_fraction < 0.5
        or not np.isfinite(digits[0])
        or digits[0] < 0
        or digits[0] != int(digits[0])
    ):
        raise ValueError("Invalid even-design bounds, precision, or edge margin")

    span = bounds_array[0, 1] - bounds_array[0, 0]
    lower = bounds_array[0, 0] + edge_margin_fraction * span
    upper = bounds_array[0, 1] - edge_margin_fraction * span
    values = np.linspace(lower, upper, 5)
    points = [
        np.asarray([np.round(value, int(digits[0]))], dtype=float)
        for value in values
    ]
    if any(
        point[0] < lower - 1e-12 or point[0] > upper + 1e-12
        for point in points
    ):
        raise ValueError(
            "Rounded even points fall outside the initial-design margin"
        )
    if len({tuple(point) for point in points}) != 5:
        raise ValueError(
            "Five even points are not distinct at the configured precision"
        )
    return points


def _initial_coordinates_for_stage(
    motor_names: Sequence[str],
    bounds: Sequence[Sequence[float]],
    initial_center: Sequence[float],
    precisions: Sequence[int],
    *,
    edge_margin_fraction: float,
    steering_offsets: Mapping[str, float],
    random_state: int,
    initial_shape: InitialCoordinateShape,
) -> list[np.ndarray]:
    """Build an initial design with the selected shape and motor precisions."""
    if initial_shape == "gaussian":
        return gaussian_initial_coordinates(
            bounds,
            initial_center,
            n_points=2 * len(motor_names) + 1,
            edge_margin_fraction=edge_margin_fraction,
            precisions=precisions,
            random_state=random_state,
            include_initial_guess=True,
        )
    if initial_shape == "sobol":
        return _sobol_initial_coordinates(
            bounds, precisions, edge_margin_fraction, random_state
        )
    if initial_shape == "even":
        if len(motor_names) != 1:
            raise ValueError(
                "The even initial design requires exactly one motor"
            )
        return _even_initial_coordinates(
            bounds, precisions, edge_margin_fraction
        )
    if initial_shape not in ("grid", "cross"):
        raise ValueError(f"Unsupported initial coordinate shape {initial_shape!r}")
    if len(motor_names) != 2:
        raise ValueError(
            f"The {initial_shape} initial design requires exactly two motors"
        )

    if initial_shape == "grid":
        if not all(name in steering_offsets for name in motor_names):
            raise ValueError("The grid initial design requires configured steering motors")
        offsets = [steering_offsets[name] for name in motor_names]
        return _steering_grid_initial_coordinates(
            bounds,
            initial_center,
            offsets,
            precisions,
            edge_margin_fraction,
        )
    bounds_array = np.asarray(bounds, dtype=float)
    if bounds_array.shape != (2, 2):
        raise ValueError("The cross initial design requires two motor bounds")
    offsets = [
        steering_offsets.get(name, 0.25 * (upper - lower))
        for name, (lower, upper) in zip(motor_names, bounds_array)
    ]
    return _cross_initial_coordinates(bounds, initial_center, offsets, precisions)


def make_plan(config: SteeringConfig | None = None):
    """Return sequential optimisation plans for configured stage selectors."""
    cfg = config or SteeringConfig()
    cfg.validate()


    from ophyd_async.plan_stubs import ensure_connected
    import bluesky.plan_stubs as bps

    rows = list(cfg.pv_df.itertuples(index=False))
    row_groups = [row.group for row in rows]
    row_types = [row.type for row in rows]
    beamline = (
        _build_synthetic_beamline(cfg)
        if (cfg.use_synthetic_motors or cfg.use_synthetic_data)
        else None
    )

    if cfg.use_synthetic_motors:
        assert beamline is not None
        motors = beamline.build_motors()
    else:
        motors = [
            make_setpoint_readback_axis(
                name=row.name,
                setpoint_pv=row.setpoint_pv,
                readback_pv=row.readback_pv,
                tolerance=float(row.tolerance),
                timeout=float(row.timeout),
                limits=tuple(row.safe_bounds),
            )
            for row in rows
        ]

    recorder = (
        BenchmarkRecorder(
            log_path=output_path(
                cfg.output_basename, "benchmark_acq", ".log"
            )
        )
        if cfg.benchmark_acq
        else None
    )
    if cfg.use_synthetic_data:
        acquire_full = make_synthetic_acquire(_full_simulator(cfg, beamline))
        dae = None
    else:
        dae = make_live_dae(
            duration=cfg.duration,
            instrument=cfg.instrument,
            period_per_point=cfg.period_per_point,
            read_time_axis=True,
            benchmark_recorder=recorder,
        )
        acquire_full = make_live_ibex_dae_acquire(
            dae, shared_run=cfg.period_per_point
        )

    stages = []
    for stage_number, stage in enumerate(cfg.optimisation_stages):
        selector, noise_multiplier = stage[0], stage[1]
        indices = _stage_indices_for_selector(row_groups, row_types, selector)
        stage_rows = [rows[index] for index in indices]
        initial_shape = stage[2] if len(stage) == 3 else None
        if initial_shape is None:
            initial_shape = (
                "cross"
                if len(stage_rows) == 2
                and all(row.type == "steering" for row in stage_rows)
                and all(
                    row.name in cfg.steering_initial_design_offsets
                    for row in stage_rows
                )
                else "gaussian"
            )
        metrics = {row.metric for row in stage_rows}
        if len(metrics) != 1:
            raise ValueError(
                f"All PVs selected by {selector!r} must use the same metric"
            )
        bounds = [tuple(row.safe_bounds) for row in stage_rows]
        metric = _metric_for_group(metrics.pop(), cfg.metric)
        if len(stage_rows) > 1 and cfg.live_plot.enabled:
            metric = live_metric_monitor(
                bounds=bounds,
                axes=cfg.live_plot.axes,
                alpha=cfg.metric.alpha,
                asymmetry_rebin=cfg.live_plot.asymmetry_rebin,
                asymmetry_time_window_ns=cfg.live_plot.asymmetry_time_window_ns,
                min_bin_counts=cfg.metric.min_bin_counts,
                grid_size=cfg.live_plot.grid_size,
                minimum_points=cfg.live_plot.minimum_points,
                random_state=cfg.random_seed + stage_number,
                show=cfg.live_plot.plot_live,
                save_path=cfg.live_plot.image_path,
            )(metric)
            metric.set_axis_labels([row.name for row in stage_rows])
        stages.append((
            stage_number, selector, noise_multiplier, initial_shape,
            indices, bounds, metric,
            [row.minimum_step_size for row in stage_rows],
            [row.precision for row in stage_rows],
            max(row.settle_seconds for row in stage_rows),
        ))

    # Matplotlib GUI objects must be created before the RunEngine starts.
    # Stage execution may run on a worker thread, so later boundaries only
    # show and hide these prepared windows.
    for _, _, _, _, _, _, metric, _, _, _ in stages:
        if hasattr(metric, "open"):
            metric.open()
            metric.deactivate()

    connected_devices = [*motors] + ([] if dae is None else [dae])

    def plan():
        yield from ensure_connected(*connected_devices, timeout=90)

        #move motors to initial positions
        initial_moves= [
            item
            for row, motor in zip(rows, motors)
            for item in (motor, float(row.initial_position))
        ]

        if initial_moves:
            print("Moving motors to configured initial positions...")
            yield from bps.mv(*initial_moves)
            settle_seconds = max(row.settle_seconds for row in rows)
            if settle_seconds:
                yield from bps.sleep(settle_seconds)

        if dae is not None and cfg.period_per_point:
            yield from bps.stage(dae)
        full_position = np.empty(len(motors), dtype=float)
        for index, motor in enumerate(motors):
            full_position[index] = float((yield from bps.rd(motor)))
        total_measurements = 0
        optimised_indices: set[int] = set()
        # Learned from earlier stages: physical-unit GP length-scales per motor
        # and the signal variance per metric (used only as a starting value).
        learned_length_scales: dict[str, float] = {}
        learned_signal_variance: dict[str, float] = {}
        window_trusted: set[str] = set()
        uncertainty_reports: list[str] = []

        
        try:
            for (
                stage_number, selector, noise_multiplier, initial_shape,
                indices, bounds, metric,
                minimum_steps, precisions, settle_seconds,
            ) in stages:
                initial_center = [
                    full_position[index]
                    if index in optimised_indices
                    else rows[index].initial_guess
                    for index in indices
                ]
                # Reuse earlier length-scales only for explicitly enabled
                # warm-starting or trust-region narrowing.
                stage_metric_name = rows[indices[0]].metric
                stage_bounds = bounds
                stage_offsets = cfg.steering_initial_design_offsets
                stage_prior = None
                known_ls = np.array([
                    learned_length_scales.get(rows[index].name, np.nan)
                    for index in indices
                ])
                if np.any(np.isfinite(known_ls)) and (
                    cfg.warm_start_gp or cfg.trust_region
                ):
                    earlier = GPPrior(
                        known_ls,
                        signal_variance=learned_signal_variance.get(stage_metric_name),
                        bounds_factor=cfg.warm_start_bounds_factor,
                    )
                    if cfg.warm_start_gp:
                        stage_prior = earlier
                    # Only shrink around a motor whose earlier stage converged
                    # with a clean GP fit; otherwise the window could trap the
                    # search around a point that was never the optimum.
                    trusted = np.array([
                        rows[index].name in window_trusted for index in indices
                    ])
                    window_ls = np.where(trusted, known_ls, np.nan)
                    if cfg.trust_region and np.any(np.isfinite(window_ls)):
                        full = np.asarray(bounds, dtype=float)
                        centre = np.clip(full_position[indices], full[:, 0], full[:, 1])
                        window = trust_region_bounds(
                            full, centre, GPPrior(window_ls),
                            n_length_scales=cfg.trust_region_length_scales,
                            min_fraction=cfg.trust_region_min_fraction,
                        )
                        stage_bounds = [tuple(float(v) for v in w) for w in window]
                        narrowed = (window[:, 0] > full[:, 0]) | (window[:, 1] < full[:, 1])
                        clearance = np.minimum(centre - window[:, 0], window[:, 1] - centre)
                        # Keep the steering initial design inside the narrowed window.
                        stage_offsets = dict(cfg.steering_initial_design_offsets)
                        for k, index in enumerate(indices):
                            name = rows[index].name
                            if narrowed[k] and name in stage_offsets:
                                stage_offsets[name] = min(
                                    stage_offsets[name], 0.5 * float(clearance[k])
                                )
                        if np.any(narrowed):
                            print(
                                "Trust-region window from earlier fit: "
                                + ", ".join(
                                    f"{rows[index].name} "
                                    f"[{_format_value(w[0], int(precisions[axis]))}, "
                                    f"{_format_value(w[1], int(precisions[axis]))}]"
                                    for axis, (index, w) in enumerate(zip(indices, window))
                                )
                            )
                initial_points = _initial_coordinates_for_stage(
                    [rows[index].name for index in indices],
                    stage_bounds,
                    initial_center,
                    precisions,
                    edge_margin_fraction=cfg.initial_edge_margin_fraction,
                    steering_offsets=stage_offsets,
                    random_state=cfg.random_seed + stage_number,
                    initial_shape=initial_shape,
                )
                required_initial = len(initial_points) + cfg.initial_repeats - 1
                remaining = (
                    cfg.max_periods - total_measurements
                    if dae is not None and cfg.period_per_point
                    else cfg.max_measurements
                )
                stage_budget = min(cfg.max_measurements, remaining)
                required_adaptive = max(
                    cfg.minimum_adaptive_points,
                    cfg.minimum_consecutive_stopping_measurements,
                )
                required_total = (
                    required_initial
                    + required_adaptive
                    + (1 if cfg.final_position == "model" else 0)
                )
                if stage_budget < required_total:
                    raise ValueError(
                        f"Not enough acquisition capacity for {selector!r}: "
                        f"need {required_total} including adaptive measurements "
                        "and any GP confirmation, "
                        f"have {stage_budget}"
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
                        bounds=stage_bounds,
                        gp_prior=stage_prior,
                        acquire=acquire_group,
                        extract_metrics=metric,
                        accuracy_noise_multiplier=None if cfg.accuracy_mode == "fraction" else noise_multiplier,
                        accuracy_fraction=noise_multiplier if cfg.accuracy_mode == "fraction" else None,
                        accuracy_baseline=cfg.accuracy_baseline,
                        initial_coordinates=initial_points,
                        initial_repeats=cfg.initial_repeats,
                        minimum_adaptive_points=cfg.minimum_adaptive_points,
                        minimum_consecutive_stopping_measurements=(
                            cfg.minimum_consecutive_stopping_measurements
                        ),
                        max_measurements=min(cfg.max_measurements, remaining),
                        max_acquisitions=(
                            remaining if dae is not None and cfg.period_per_point else None
                        ),
                        minimum_step_sizes=minimum_steps,
                        precisions=precisions,
                        settle_seconds=settle_seconds,
                        final_position=cfg.final_position,
                        random_state=cfg.random_seed + stage_number,
                        verbose=cfg.verbose,
                        minimum_estimate_points=cfg.minimum_estimate_points,
                        benchmark_recorder=recorder,
                    )
                finally:
                    if hasattr(metric, "deactivate"):
                        metric.deactivate()
                total_measurements += result.n_measurements
                optimised_indices.update(indices)
                stage_gp_line, stage_gp_data = _stage_gp_fit_report(
                    stage_number,
                    selector,
                    [rows[index].name for index in indices],
                    result,
                )
                print(stage_gp_line)
                if recorder is not None:
                    recorder.log("stage_gp_fit", **stage_gp_data)
                if result.gp_prior is not None and (
                    cfg.warm_start_gp or cfg.trust_region
                ):
                    for k, index in enumerate(indices):
                        value = float(result.gp_prior.length_scales[k])
                        if np.isfinite(value):
                            learned_length_scales[rows[index].name] = value
                            if result.converged and result.model_fit_ok:
                                window_trusted.add(rows[index].name)
                            else:
                                window_trusted.discard(rows[index].name)
                    if result.gp_prior.signal_variance is not None:
                        learned_signal_variance[stage_metric_name] = float(
                            result.gp_prior.signal_variance
                        )
                for index, motor in enumerate(motors):
                    full_position[index] = float((yield from bps.rd(motor)))
                names = [rows[index].name for index in indices]
                uncertainty = None
                conservative = None
                if cfg.report_uncertainty or cfg.plateau_aware_final_position:
                    try:
                        common = dict(
                            gp_prior=stage_prior,
                            loss_fraction=cfg.uncertainty_loss_fraction,
                            baseline=cfg.accuracy_baseline,
                            random_state=cfg.random_seed + stage_number,
                        )
                        uncertainty = optimum_uncertainty(
                            result.observations, stage_bounds,
                            method="bootstrap", **common,
                        )
                    except (GPFitWarning, RuntimeError, ValueError) as exc:
                        print(
                            f"Stage {stage_number + 1} ({selector}): "
                            f"position uncertainty unavailable ({exc})"
                        )
                    if (
                        uncertainty is not None
                        and cfg.report_uncertainty
                        and cfg.report_conservative_bound
                    ):
                        try:
                            conservative = optimum_uncertainty(
                                result.observations, stage_bounds,
                                method="posterior", **common,
                            )
                        except (GPFitWarning, RuntimeError, ValueError) as exc:
                            print(
                                f"Stage {stage_number + 1} ({selector}): "
                                f"conservative position uncertainty unavailable "
                                f"({exc})"
                            )
                final_stage_position, range_dimensions = _plateau_aware_position(
                    full_position[indices],
                    stage_bounds,
                    precisions,
                    uncertainty,
                    enabled=cfg.plateau_aware_final_position,
                )
                if not np.array_equal(final_stage_position, full_position[indices]):
                    if (
                        cfg.plateau_aware_final_position
                        and np.any(range_dimensions)
                    ):
                        plateau_names = [
                            name for name, is_range in zip(names, range_dimensions)
                            if is_range
                        ]
                        print(
                            f"Stage {stage_number + 1} ({selector}): using the "
                            f"centre of the {100 * uncertainty.loss_fraction:g}%-loss "
                            f"window for {', '.join(plateau_names)}"
                        )
                    yield from bps.mv(*[
                        item
                        for index, value in zip(indices, final_stage_position)
                        for item in (motors[index], float(value))
                    ])
                    for index in indices:
                        full_position[index] = float((yield from bps.rd(motors[index])))
                if cfg.report_uncertainty and uncertainty is not None:
                    try:
                        names = [rows[index].name for index in indices]
                        report = format_optimum_uncertainty(
                            names,
                            uncertainty,
                            conservative=conservative,
                            final_position=full_position[indices],
                            range_dimensions=range_dimensions,
                            resolution=[10.0 ** -int(p) for p in precisions],
                            precisions=precisions,
                        )
                        uncertainty_reports.append(
                            f"Stage {stage_number} ({selector}):\n{report}"
                        )
                        print(uncertainty_reports[-1])
                    except (RuntimeError, ValueError) as exc:
                        print(
                            f"Stage {stage_number + 1} ({selector}): position "
                            f"uncertainty report unavailable ({exc})"
                        )
        finally:
            if dae is not None and cfg.period_per_point:
                yield from bps.unstage(dae)
        print("Final PV settings:")
        for row, value in zip(rows, full_position):
            print(
                f"  {row.name} ({row.setpoint_pv or 'synthetic'}): "
                f"{_format_value(value, int(row.precision))}"
            )
        print("Total measurements:", total_measurements)
        if uncertainty_reports:
            print("Position uncertainties by stage:")
            print("\n\n".join(uncertainty_reports))
        return full_position

    return plan()