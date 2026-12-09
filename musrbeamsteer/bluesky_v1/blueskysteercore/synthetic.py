"""Beam-off MUSR-like histograms for N-dimensional Bluesky experiments.

Provides:

* Soft Ophyd Async device configurations (``SyntheticMotor``,
  ``SyntheticSteering``, ``SyntheticQuadrupole``, ``SyntheticSlits``) that
  build in-memory setpoint/readback devices without connecting to EPICS.
* ``SyntheticBeamline``, which composes arbitrary steering, quadrupole, and
  horizontal slit elements into a single Gaussian beam-profile model.
* ``simulate_musr_histogram``, the shared Poisson-sampled DAE histogram
  generator used by both ``SyntheticBeamline`` and the legacy
  ``generate_synthetic_musr_data`` function.

Default bins have width 16 ns, with edges from 0 through 32000 ns (2000 bins).
A shared ``numpy.random.Generator`` gives reproducible *new* noise at every call.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np

from .isis_dae import (
    AcquisitionDuration,
    DetectorGrouping,
    DurationUnit,
    musr_longitudinal_grouping,
)


DEFAULT_BIN_WIDTH_NS = 16.0
DEFAULT_MAX_TIME_US = 32.0
DEFAULT_N_TIME_BINS = 2000


def _gaussian_1d_overlap(half_width: float, sigma: float, offset: float = 0.0) -> float:
    """Fraction of a 1-D Gaussian N(offset, sigma^2) inside [-half_width, +half_width]."""
    denom = math.sqrt(2.0) * sigma
    return 0.5 * (
        math.erf((half_width - offset) / denom)
        + math.erf((half_width + offset) / denom)
    )


@dataclass(frozen=True)
class SyntheticMotor:
    """Configuration for a soft Bluesky motor with setpoint and readback PVs.

    The PV names are metadata only: ``build()`` creates in-memory signals and
    never connects to EPICS. ``safe_bounds`` are enforced by the device before
    a setpoint is accepted.
    """

    name: str
    setpoint_pv: str
    readback_pv: str
    safe_bounds: tuple[float, float]
    initial_value: float = 0.0
    readback_tolerance: float = 0.01
    timeout: float = 30.0

    def __post_init__(self) -> None:
        lower, upper = self.safe_bounds
        if not self.name:
            raise ValueError("name is required")
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError("safe_bounds must be finite increasing bounds")
        if not lower <= self.initial_value <= upper:
            raise ValueError("initial_value must be within safe_bounds")
        if not math.isfinite(self.readback_tolerance) or self.readback_tolerance <= 0:
            raise ValueError("readback_tolerance must be finite and > 0")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be finite and > 0")

    def build(self):
        """Build an in-memory Ophyd Async device for this motor configuration."""
        from ophyd_async.core import (
            AsyncStatus,
            HintedSignal,
            StandardReadable,
            soft_signal_r_and_setter,
            wait_for_value,
        )

        configuration = self

        class SoftMotor(StandardReadable):
            def __init__(self):
                with self.add_children_as_readables(HintedSignal):
                    self.readback, self._set_readback = soft_signal_r_and_setter(
                        float, configuration.initial_value
                    )
                self.setpoint, self._set_setpoint = soft_signal_r_and_setter(
                    float, configuration.initial_value
                )
                super().__init__(name=configuration.name)

            @AsyncStatus.wrap
            async def set(self, value: float) -> None:
                target = float(value)
                lower, upper = configuration.safe_bounds
                if not math.isfinite(target) or not lower <= target <= upper:
                    raise ValueError(
                        f"{configuration.name} target {target} outside "
                        f"safe_bounds {configuration.safe_bounds}"
                    )
                self._set_setpoint(target)
                self._set_readback(target)
                await wait_for_value(
                    self.readback,
                    lambda actual: abs(float(actual) - target)
                    <= configuration.readback_tolerance,
                    timeout=configuration.timeout,
                )

        device = SoftMotor()
        device.setpoint_pv = configuration.setpoint_pv
        device.readback_pv = configuration.readback_pv
        device.safe_bounds = configuration.safe_bounds
        return device


@dataclass(frozen=True)
class SyntheticSteering(SyntheticMotor):
    """Soft steering magnet that shifts the beam centre along one transverse axis."""

    axis: Literal["x", "y"] = "x"
    center: float = 0.0
    mm_per_unit: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        lower, upper = self.safe_bounds
        if self.axis not in ("x", "y"):
            raise ValueError("axis must be 'x' or 'y'")
        if not math.isfinite(self.center) or not lower <= self.center <= upper:
            raise ValueError("center must be finite and within safe_bounds")
        if not math.isfinite(self.mm_per_unit) or self.mm_per_unit == 0:
            raise ValueError("mm_per_unit must be finite and nonzero")

    def beam_shift(self, value: float) -> float:
        """Transverse beam displacement (mm) for a given motor value."""
        return self.mm_per_unit * (float(value) - self.center)


@dataclass(frozen=True)
class SyntheticQuadrupole(SyntheticMotor):
    """Soft quadrupole magnet that focuses/defocuses the beam profile."""

    plane: Literal["both", "x", "y"] = "both"
    focus_center: float = 0.0
    defocus_rate: float = 5.0

    def __post_init__(self) -> None:
        super().__post_init__()
        lower, upper = self.safe_bounds
        if self.plane not in ("both", "x", "y"):
            raise ValueError("plane must be 'both', 'x', or 'y'")
        if not math.isfinite(self.focus_center) or not lower <= self.focus_center <= upper:
            raise ValueError("focus_center must be finite and within safe_bounds")
        if not math.isfinite(self.defocus_rate) or self.defocus_rate < 0:
            raise ValueError("defocus_rate must be finite and >= 0")

    def defocus_contribution(self, value: float) -> float:
        """Additional beam-width contribution (mm) away from ``focus_center``."""
        return self.defocus_rate * (float(value) - self.focus_center)


@dataclass(frozen=True)
class SyntheticSlits(SyntheticMotor):
    """Soft horizontal beam slits (MuSR-style) controlling horizontal aperture.

    ``value`` represents the full horizontal slit gap (in motor units, e.g. mm).
    Closing the slits clips the horizontal beam profile, reducing count rate.
    """

    mm_per_unit: float = 1.0
    zero_offset: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not math.isfinite(self.mm_per_unit) or self.mm_per_unit <= 0:
            raise ValueError("mm_per_unit must be finite and > 0")
        if not math.isfinite(self.zero_offset):
            raise ValueError("zero_offset must be finite")

    def half_width(self, value: float) -> float:
        """Horizontal half-aperture (mm) for a given slit motor setting."""
        gap_mm = self.mm_per_unit * (float(value) - self.zero_offset)
        return max(0.0, 0.5 * gap_mm)


@dataclass(frozen=True)
class SyntheticBeamline:
    """Composes steering, quadrupole, and horizontal slit motors into one MUSR simulator.

    The beam at the sample is modelled as a 2-D Gaussian with centre
    ``(dx, dy)`` and widths ``(sigma_x, sigma_y)``:

    * Steering magnets add linearly to ``dx`` or ``dy``.
    * Quadrupoles add in quadrature to ``min_beam_sigma`` in their plane(s).
    * Horizontal slits tighten the horizontal aperture half-width ``hx``.
    * ``rate_fraction`` is the fraction of the beam clearing the effective
      aperture ``(hx, hy)`` (or 1.0 if unbounded).
    * ``sample_fraction`` is the fraction of transmitted muons hitting the
      square sample of half-width ``sample_half_width``.
    """

    elements: tuple[SyntheticMotor, ...]
    min_beam_sigma: float = 2.0
    sample_half_width: float = 5.0
    aperture_half_width: float | None = 15.0

    def __post_init__(self) -> None:
        elements = tuple(self.elements)
        object.__setattr__(self, "elements", elements)
        if not elements:
            raise ValueError("elements must be nonempty")
        if not all(isinstance(el, SyntheticMotor) for el in elements):
            raise TypeError("all elements must be SyntheticMotor instances")
        if len({el.name for el in elements}) != len(elements):
            raise ValueError("element names must be distinct")
        if not math.isfinite(self.min_beam_sigma) or self.min_beam_sigma <= 0:
            raise ValueError("min_beam_sigma must be finite and > 0")
        if not math.isfinite(self.sample_half_width) or self.sample_half_width <= 0:
            raise ValueError("sample_half_width must be finite and > 0")
        if self.aperture_half_width is not None:
            if not math.isfinite(self.aperture_half_width) or self.aperture_half_width <= 0:
                raise ValueError("aperture_half_width must be finite and > 0 (or None)")

    def build_motors(self) -> list[Any]:
        """Build all in-memory Ophyd Async devices for ``minimize_plan``."""
        return [el.build() for el in self.elements]

    @property
    def bounds(self) -> list[tuple[float, float]]:
        """Safe bounds for each element, in order."""
        return [el.safe_bounds for el in self.elements]

    def beam_state(
        self, coordinate: Sequence[float] | np.ndarray
    ) -> tuple[float, float, float, float]:
        """Return ``(offset_x, offset_y, sigma_x, sigma_y)`` in mm."""
        x = np.asarray(coordinate, dtype=float)
        if x.ndim != 1 or x.size != len(self.elements) or not np.all(np.isfinite(x)):
            raise ValueError(
                f"coordinate must be a finite 1-D vector of length {len(self.elements)}"
            )

        dx = 0.0
        dy = 0.0
        qx_sq = self.min_beam_sigma ** 2
        qy_sq = self.min_beam_sigma ** 2

        for el, val in zip(self.elements, x):
            lower, upper = el.safe_bounds
            if not lower <= float(val) <= upper:
                raise ValueError(
                    f"{el.name} value {float(val)} outside safe_bounds {el.safe_bounds}"
                )
            if isinstance(el, SyntheticSteering):
                if el.axis == "x":
                    dx += el.beam_shift(float(val))
                else:
                    dy += el.beam_shift(float(val))
            elif isinstance(el, SyntheticQuadrupole):
                contrib_sq = el.defocus_contribution(float(val)) ** 2
                if el.plane in ("both", "x"):
                    qx_sq += contrib_sq
                if el.plane in ("both", "y"):
                    qy_sq += contrib_sq

        return dx, dy, math.sqrt(qx_sq), math.sqrt(qy_sq)

    def aperture_half_widths(
        self, coordinate: Sequence[float] | np.ndarray
    ) -> tuple[float | None, float | None]:
        """Return effective ``(half_width_x, half_width_y)`` in mm."""
        x = np.asarray(coordinate, dtype=float)
        hx = self.aperture_half_width
        hy = self.aperture_half_width

        for el, val in zip(self.elements, x):
            if isinstance(el, SyntheticSlits):
                slit_hw = el.half_width(float(val))
                hx = slit_hw if hx is None else min(hx, slit_hw)

        return hx, hy

    def simulate(
        self,
        coordinate: Sequence[float] | np.ndarray,
        *,
        delta_us_inv: float,
        initial_asymmetry: float = 0.23,
        duration: AcquisitionDuration = AcquisitionDuration.good_frames(500),
        counts_per_frame: float = 1000.0,
        good_frames_per_second: float = 50.0,
        muon_lifetime_us: float = 2.1969811,
        n_time_bins: int = DEFAULT_N_TIME_BINS,
        max_time_us: float = DEFAULT_MAX_TIME_US,
        grouping: DetectorGrouping | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Simulate one DAE-shaped measurement for the given N-D coordinate."""
        dx, dy, sx, sy = self.beam_state(coordinate)
        hx, hy = self.aperture_half_widths(coordinate)

        tx = 1.0 if hx is None else _gaussian_1d_overlap(hx, sx, dx)
        ty = 1.0 if hy is None else _gaussian_1d_overlap(hy, sy, dy)
        rate_frac = tx * ty

        eff_sample_x = self.sample_half_width if hx is None else min(self.sample_half_width, hx)
        eff_sample_y = self.sample_half_width if hy is None else min(self.sample_half_width, hy)
        raw_sample = (
            _gaussian_1d_overlap(eff_sample_x, sx, dx)
            * _gaussian_1d_overlap(eff_sample_y, sy, dy)
        )
        sample_frac = min(1.0, raw_sample / rate_frac) if rate_frac > 0 else 0.0

        return simulate_musr_histogram(
            coordinate=coordinate,
            sample_fraction=sample_frac,
            rate_fraction=max(rate_frac, 1e-12),
            delta_us_inv=delta_us_inv,
            initial_asymmetry=initial_asymmetry,
            duration=duration,
            counts_per_frame=counts_per_frame,
            good_frames_per_second=good_frames_per_second,
            muon_lifetime_us=muon_lifetime_us,
            n_time_bins=n_time_bins,
            max_time_us=max_time_us,
            grouping=grouping,
            rng=rng,
            seed=seed,
            extra_fields={
                "beam_offset": (dx, dy),
                "beam_sigma": (sx, sy),
                "aperture_half_widths": (hx, hy),
            },
        )


def static_gaussian_kubo_toyabe(
    time_us: Sequence[float] | np.ndarray, delta_us_inv: float
) -> np.ndarray:
    """Static Gaussian Kubo--Toyabe with t in microseconds, delta in us^-1."""
    delta = float(delta_us_inv)
    times = np.asarray(time_us, dtype=float)
    if not np.isfinite(delta) or delta < 0 or not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError("delta_us_inv and time_us must be finite and nonnegative")
    squared = np.square(delta * times)
    return 1 / 3 + (2 / 3) * (1 - squared) * np.exp(-squared / 2)


def spatial_rate_fraction(
    coordinate: Sequence[float] | np.ndarray,
    *,
    center: Sequence[float],
    bounds: Sequence[Sequence[float]],
    edge_rate_fraction: float = 0.10,
) -> float:
    """Relative muons/frame; 1 at centre, exactly edge_rate_fraction on box faces."""
    x = np.asarray(coordinate, dtype=float)
    c = np.asarray(center, dtype=float)
    b = np.asarray(bounds, dtype=float)
    if x.ndim != 1 or x.size == 0 or c.shape != x.shape or b.shape != (x.size, 2):
        raise ValueError("coordinate, center, bounds must have compatible nonzero N-D shapes")
    if not (np.isfinite(x).all() and np.isfinite(c).all() and np.isfinite(b).all()):
        raise ValueError("coordinate, center and bounds must be finite")
    if np.any(b[:, 0] >= b[:, 1]):
        raise ValueError("Every bound must satisfy lower < upper")
    if np.any(c <= b[:, 0]) or np.any(c >= b[:, 1]):
        raise ValueError("center must be strictly inside bounds")
    if np.any(x < b[:, 0]) or np.any(x > b[:, 1]):
        raise ValueError("coordinate lies outside bounds")
    if not np.isfinite(edge_rate_fraction) or not 0 < edge_rate_fraction <= 1:
        raise ValueError("edge_rate_fraction must be in (0, 1]")

    distance_to_face = np.where(x >= c, b[:, 1] - c, c - b[:, 0])
    radius = float(np.max(np.abs((x - c) / distance_to_face)))
    return float(edge_rate_fraction ** (radius * radius))


def synthetic_good_frames_and_seconds(
    duration: AcquisitionDuration,
    *,
    counts_per_frame: float,
    good_frames_per_second: float,
) -> tuple[int, float]:
    """Simulated exposure. Events use the EXPECTED position-dependent rate."""
    if counts_per_frame <= 0 or not np.isfinite(counts_per_frame):
        raise ValueError("counts_per_frame must be finite and > 0")
    if good_frames_per_second <= 0 or not np.isfinite(good_frames_per_second):
        raise ValueError("good_frames_per_second must be finite and > 0")
    if duration.unit == DurationUnit.GOOD_FRAMES:
        frames = int(duration.value)
        seconds = frames / good_frames_per_second
    elif duration.unit == DurationUnit.EVENTS:
        frames = max(1, int(np.ceil(float(duration.value) / counts_per_frame)))
        seconds = frames / good_frames_per_second
    elif duration.unit == DurationUnit.SECONDS:
        seconds = float(duration.value)
        frames = max(1, int(np.rint(seconds * good_frames_per_second)))
    else:
        raise ValueError(f"Unsupported duration unit: {duration.unit!r}")
    return frames, float(seconds)


def simulate_musr_histogram(
    *,
    coordinate: Sequence[float] | np.ndarray,
    sample_fraction: float,
    rate_fraction: float,
    delta_us_inv: float,
    initial_asymmetry: float = 0.23,
    duration: AcquisitionDuration = AcquisitionDuration.good_frames(500),
    counts_per_frame: float = 1000.0,
    good_frames_per_second: float = 50.0,
    muon_lifetime_us: float = 2.1969811,
    n_time_bins: int = DEFAULT_N_TIME_BINS,
    max_time_us: float = DEFAULT_MAX_TIME_US,
    grouping: DetectorGrouping | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate one Poisson-sampled, DAE-shaped MUSR histogram."""
    x = np.asarray(coordinate, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("coordinate must be a finite, nonempty 1-D vector")
    if not np.isfinite(sample_fraction) or not 0.0 <= sample_fraction <= 1.0:
        raise ValueError("sample_fraction must be in [0, 1]")
    if not np.isfinite(rate_fraction) or not 0.0 < rate_fraction <= 1.0:
        raise ValueError("rate_fraction must be in (0, 1]")
    if not np.isfinite(initial_asymmetry) or abs(initial_asymmetry) >= 1:
        raise ValueError("initial_asymmetry must have absolute value < 1")
    if not np.isfinite(muon_lifetime_us) or muon_lifetime_us <= 0:
        raise ValueError("muon_lifetime_us must be finite and > 0")
    if not isinstance(n_time_bins, int) or isinstance(n_time_bins, bool) or n_time_bins < 2:
        raise ValueError("n_time_bins must be an integer >= 2")
    if not np.isfinite(max_time_us) or max_time_us <= 0:
        raise ValueError("max_time_us must be finite and > 0")
    if rng is not None and seed is not None:
        raise ValueError("Pass rng OR seed, not both")
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    generator = rng if rng is not None else np.random.default_rng(seed)

    expected_counts_per_frame = float(counts_per_frame) * float(rate_fraction)
    frames, wall_seconds = synthetic_good_frames_and_seconds(
        duration,
        counts_per_frame=expected_counts_per_frame,
        good_frames_per_second=good_frames_per_second,
    )

    detector_groups = grouping if grouping is not None else musr_longitudinal_grouping()
    spectra = tuple(sorted(set(detector_groups.forward) | set(detector_groups.backward)))
    indices = {spectrum: row for row, spectrum in enumerate(spectra)}
    forward_rows = [indices[s] for s in detector_groups.forward]
    backward_rows = [indices[s] for s in detector_groups.backward]
    n_forward, n_backward = len(forward_rows), len(backward_rows)

    dt_us = float(max_time_us) / n_time_bins
    time_bin_edges_ns = np.linspace(0.0, max_time_us * 1000, n_time_bins + 1)
    time_bin_centres_ns = (time_bin_edges_ns[:-1] + time_bin_edges_ns[1:]) / 2.0
    time_us = time_bin_centres_ns / 1000.0
    weights = np.exp(-time_us / muon_lifetime_us)
    weights /= weights.sum()

    kt = static_gaussian_kubo_toyabe(time_us, delta_us_inv)
    polarisation = float(sample_fraction) * kt + (1.0 - float(sample_fraction))
    asymmetry = float(initial_asymmetry) * polarisation

    expected_per_time_bin = frames * expected_counts_per_frame * weights
    expected_forward = expected_per_time_bin * (1.0 + asymmetry) / 2.0
    expected_backward = expected_per_time_bin * (1.0 - asymmetry) / 2.0
    expected = np.zeros((len(spectra), n_time_bins), dtype=float)
    expected[forward_rows, :] = expected_forward / n_forward
    expected[backward_rows, :] = expected_backward / n_backward

    measured = generator.poisson(expected)
    forward = measured[forward_rows, :].sum(axis=0)
    backward = measured[backward_rows, :].sum(axis=0)
    total = int(measured.sum())

    result: dict[str, Any] = {
        "spectrum_numbers": np.asarray(spectra, dtype=np.int64),
        "counts_by_spectrum": measured,
        "count_std_by_spectrum": np.sqrt(measured.astype(float)),
        "forward_counts": forward,
        "backward_counts": backward,
        "total_counts": float(total),
        "good_frames": frames,
        "events_millions": total / 1e6,
        "wall_seconds": wall_seconds,
        "dae_run_duration_seconds": wall_seconds,
        "time_bins": time_bin_centres_ns,
        "time_bin_edges": time_bin_edges_ns,
        "time_bin_unit": "ns",
        "time_bin_width_ns": dt_us * 1000.0,
        "synthetic": True,
        "sample_fraction": float(sample_fraction),
        "rate_fraction": float(rate_fraction),
        "expected_counts_per_frame": expected_counts_per_frame,
        "expected_polarisation": polarisation,
        "expected_asymmetry": asymmetry,
        "expected_counts_by_spectrum": expected,
        "expected_total_counts": float(expected_per_time_bin.sum()),
        "ideal_initial_asymmetry": float(initial_asymmetry),
        "coordinate": tuple(float(y) for y in x),
    }
    if extra_fields:
        result.update(extra_fields)
    return result


def generate_synthetic_musr_data(
    coordinate: Sequence[float] | np.ndarray,
    *,
    center: Sequence[float],
    curvature: Sequence[float],
    bounds: Sequence[Sequence[float]],
    delta_us_inv: float,
    initial_asymmetry: float = 0.23,
    duration: AcquisitionDuration = AcquisitionDuration.good_frames(500),
    counts_per_frame: float = 1000.0,
    edge_rate_fraction: float = 0.10,
    good_frames_per_second: float = 50.0,
    muon_lifetime_us: float = 2.1969811,
    n_time_bins: int = DEFAULT_N_TIME_BINS,
    max_time_us: float = DEFAULT_MAX_TIME_US,
    grouping: DetectorGrouping | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Legacy N-D simulator with independent KT curvature and Chebyshev rate profile."""
    x = np.asarray(coordinate, dtype=float)
    c = np.asarray(center, dtype=float)
    k = np.asarray(curvature, dtype=float)
    if x.ndim != 1 or x.size == 0 or c.shape != x.shape or k.shape != x.shape:
        raise ValueError("coordinate, center and curvature must all have the same nonzero 1-D shape")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(c)) and np.all(np.isfinite(k))):
        raise ValueError("coordinate, center and curvature must be finite")
    if np.any(k < 0):
        raise ValueError("curvature values must be >= 0")

    rate_fraction = spatial_rate_fraction(
        x, center=c, bounds=bounds, edge_rate_fraction=edge_rate_fraction,
    )
    kt_fraction = float(np.exp(-np.sum(k * np.square(x - c))))

    return simulate_musr_histogram(
        coordinate=x,
        sample_fraction=kt_fraction,
        rate_fraction=rate_fraction,
        delta_us_inv=delta_us_inv,
        initial_asymmetry=initial_asymmetry,
        duration=duration,
        counts_per_frame=counts_per_frame,
        good_frames_per_second=good_frames_per_second,
        muon_lifetime_us=muon_lifetime_us,
        n_time_bins=n_time_bins,
        max_time_us=max_time_us,
        grouping=grouping,
        rng=rng,
        seed=seed,
    )