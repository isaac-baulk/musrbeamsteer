import sys
import matplotlib
matplotlib.use("Agg")

from numpy import var

import math
import os
import secrets
prefix = os.environ.get("MYPVPREFIX", "IN:MUSR")

import queue
import sys
import asyncio
import tempfile
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import ast
import pandas as pd
from musrbeamsteer.bluesky_v1.blueskysteercore.isis_dae import AcquisitionDuration
from musrbeamsteer.bluesky_v1.blueskysteercore.musr_steering_main import (
    FinalPosition,
    INITIAL_COORDINATE_SHAPES,
    InitialCoordinateShape,
    LivePlotConfig,
    MetricConfig,
    SteeringConfig,
    SyntheticConfig,
    default_pv_df,
    make_plan,
)
from musrbeamsteer.bluesky_v1.blueskysteercore.benchmarking import output_path
from musrbeamsteer.bluesky_v1.gui.config_export import (
    read_config_json,
    write_config_json,
)
from musrbeamsteer.bluesky_v1.gui.video_export import write_mp4

from bluesky import RunEngine
from bluesky.utils import RunEngineInterrupted

FINAL_POSITION_LABELS: dict[str, FinalPosition] = {
    "Best measured point": "best_measured",
    "GP posterior-mean minimum": "model",
}


def set_children_state(container: tk.Widget, enabled: bool) -> None:
    """Recursively enable or disable all widgets inside a frame."""
    state = "normal" if enabled else "disabled"
    for child in container.winfo_children():
        if isinstance(child, (ttk.Frame, ttk.LabelFrame)):
            set_children_state(child, enabled)
        else:
            try:
                child.configure(state=state)
            except tk.TclError:
                pass


class SteeringConfigGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("MUSR Automated Beam Steering Config")
        self.geometry("1100x800")
        self.result_config: dict | None = None

        self._init_vars()
        self._build_ui()
        self._bind_conditions()
        self._refresh_all_conditions()

        self._run_active = False
        self._close_when_run_finished = False
        self._run_state_lock = threading.Lock()
        self._cancel_requested = False
        self._run_engine_started = False
        self._re: RunEngine | None = None
        self._re_loop: asyncio.AbstractEventLoop | None = None

    def _init_vars(self) -> None:
        defaults = SteeringConfig()
        synthetic = defaults.synthetic
        metric = defaults.metric
        live_plot = defaults.live_plot

        # General & DAE
        self.use_synthetic_data = tk.BooleanVar(value=defaults.use_synthetic_data)
        self.use_synthetic_motors = tk.BooleanVar(value=defaults.use_synthetic_motors)
        self.instrument = tk.StringVar(value=defaults.instrument)
        self.period_per_point = tk.BooleanVar(value=defaults.period_per_point)
        self.max_periods = tk.IntVar(value=defaults.max_periods)
        self.benchmark_acq = tk.BooleanVar(value=defaults.benchmark_acq)
        self.output_basename = tk.StringVar(value=defaults.output_basename)
        self.export_video = tk.BooleanVar(value=defaults.export_video)

        # Duration
        self.duration_mode = tk.StringVar(value=defaults.duration.unit.value)
        self.duration_value = tk.DoubleVar(value=defaults.duration.value)

        # Stopping Threshold
        self.accuracy_mode = tk.StringVar(value=defaults.accuracy_mode or "none")
        self.accuracy_baseline = tk.DoubleVar(value=defaults.accuracy_baseline)

        # Optimiser & Metrics
        self.move_timeout = tk.DoubleVar(value=defaults.move_timeout_seconds)
        self.initial_edge_margin = tk.DoubleVar(value=defaults.initial_edge_margin_fraction)
        self.max_measurements = tk.IntVar(value=defaults.max_measurements)
        self.initial_repeats = tk.IntVar(value=defaults.initial_repeats)
        self.minimum_adaptive_points = tk.IntVar(
            value=defaults.minimum_adaptive_points
        )
        self.minimum_consecutive_stopping_measurements = tk.IntVar(
            value=defaults.minimum_consecutive_stopping_measurements
        )
        self.verbose = tk.IntVar(value=defaults.verbose)
        self.min_estimate_points = tk.IntVar(value=defaults.minimum_estimate_points)
        self.final_position = tk.StringVar(
            value=next(
                label for label, position in FINAL_POSITION_LABELS.items()
                if position == defaults.final_position
            )
        )
        self.metric_alpha = tk.DoubleVar(value=metric.alpha)
        self.background_asym = tk.DoubleVar(value=metric.background_asymmetry)
        self.metric_rebin = tk.IntVar(value=metric.rebin)
        self.min_bin_counts = tk.DoubleVar(value=metric.min_bin_counts)
        self.metric_t_min = tk.DoubleVar(value=metric.time_window_ns[0])
        self.metric_t_max = tk.DoubleVar(value=metric.time_window_ns[1])
        self.steering_offsets = tk.StringVar(
            value=repr(defaults.steering_initial_design_offsets)
        )
        self.warm_start_gp = tk.BooleanVar(value=defaults.warm_start_gp)
        self.warm_start_bounds_factor = tk.DoubleVar(
            value=defaults.warm_start_bounds_factor
        )
        self.trust_region = tk.BooleanVar(value=defaults.trust_region)
        self.trust_region_length_scales = tk.DoubleVar(
            value=defaults.trust_region_length_scales
        )
        self.trust_region_min_fraction = tk.DoubleVar(
            value=defaults.trust_region_min_fraction
        )
        self.report_uncertainty = tk.BooleanVar(value=defaults.report_uncertainty)
        self.plateau_aware_final_position = tk.BooleanVar(
            value=defaults.plateau_aware_final_position
        )
        self.uncertainty_loss_fraction = tk.DoubleVar(
            value=defaults.uncertainty_loss_fraction
        )
        self.report_conservative_bound = tk.BooleanVar(
            value=defaults.report_conservative_bound
        )

        # Synthetic
        self.center_str = tk.StringVar(value=repr(synthetic.center))
        self.min_beam_sigma = tk.DoubleVar(value=synthetic.min_beam_sigma_mm)
        self.sample_half_width = tk.DoubleVar(value=synthetic.sample_half_width_mm)
        self.aperture_half_width = tk.StringVar(
            value="" if synthetic.aperture_half_width_mm is None
            else str(synthetic.aperture_half_width_mm)
        )
        self.steering_mm_per_unit = tk.DoubleVar(value=synthetic.steering_mm_per_unit)
        self.quad_defocus_rate = tk.DoubleVar(value=synthetic.quad_defocus_rate)
        self.kt_delta = tk.DoubleVar(value=synthetic.kt_delta_us_inv)
        self.initial_asymmetry = tk.DoubleVar(value=synthetic.initial_asymmetry)
        self.muon_lifetime = tk.DoubleVar(value=synthetic.muon_lifetime_us)
        self.counts_per_good_frame = tk.DoubleVar(value=synthetic.counts_per_good_frame)
        self.good_frames_per_second = tk.DoubleVar(value=synthetic.good_frames_per_second)
        self.bin_width_ns = tk.DoubleVar(value=synthetic.bin_width_ns)
        self.max_time_us = tk.DoubleVar(value=synthetic.max_time_us)
        self.random_seed = tk.IntVar(value=defaults.random_seed)

        # Live Plot
        self.plot_live = tk.BooleanVar(value=live_plot.plot_live)
        self.plot_image_path = tk.StringVar(value=live_plot.image_path or "")
        self.plot_axes = tk.StringVar(
            value="" if live_plot.axes is None else repr(live_plot.axes)
        )
        self.plot_grid_size = tk.IntVar(value=live_plot.grid_size)
        self.plot_min_points = tk.IntVar(value=live_plot.minimum_points)
        self.plot_asym_rebin = tk.IntVar(value=live_plot.asymmetry_rebin)
        self.plot_t_min = tk.DoubleVar(value=live_plot.asymmetry_time_window_ns[0])
        self.plot_t_max = tk.DoubleVar(value=live_plot.asymmetry_time_window_ns[1])

    def _build_ui(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)

        self.tab_general = ttk.Frame(self.notebook, padding=10)
        self.tab_pvs = ttk.Frame(self.notebook, padding=10)
        self.tab_stages = ttk.Frame(self.notebook, padding=10)
        self.tab_optimiser = ttk.Frame(self.notebook, padding=10)
        self.tab_synthetic = ttk.Frame(self.notebook, padding=10)
        self.tab_plot = ttk.Frame(self.notebook, padding=10)
        self.tab_advanced = ttk.Frame(self.notebook, padding=10)
        self.tab_monitor = RunMonitorTab(self.notebook)

        self.notebook.add(self.tab_general, text="General & DAE")
        self.notebook.add(self.tab_pvs, text="PVs (PV_DF)")
        self.notebook.add(self.tab_stages, text="Optimisation Stages")
        self.notebook.add(self.tab_optimiser, text="Optimiser & Metrics")
        self.notebook.add(self.tab_synthetic, text="Synthetic")
        self.notebook.add(self.tab_plot, text="Live Plot")
        self.notebook.add(self.tab_advanced, text="Advanced")
        self.notebook.add(self.tab_monitor, text="Run Monitor")

        self._build_general_tab()
        self._build_pv_tab()
        self._build_stages_tab()
        self._build_optimiser_tab()
        self._build_synthetic_tab()
        self._build_plot_tab()
        self._build_advanced_tab()

        # Bottom action bar
        btn_bar = ttk.Frame(self, padding=(10, 0, 10, 10))
        btn_bar.pack(fill="x")
        ttk.Button(
            btn_bar, text="Import Settings...", command=self._on_import_settings
        ).pack(side="left", padx=(0, 5))
        ttk.Button(
            btn_bar, text="Export Settings...", command=self._on_export_settings
        ).pack(side="left")
        # In the bottom button bar:
        ttk.Button(btn_bar, text="Cancel", command=self._on_cancel).pack(side="right", padx=5)
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)

        self.abort_btn = ttk.Button(btn_bar, text="Abort Run", command=self._on_abort, state="disabled")
        self.abort_btn.pack(side="right", padx=(0, 5))

        self.run_btn = ttk.Button(btn_bar, text="Run Optimisation", command=self._on_submit)
        self.run_btn.pack(side="right")


    def _add_row(self, parent: tk.Widget, row: int, label: str, widget: tk.Widget) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3, padx=(0, 10))
        widget.grid(row=row, column=1, sticky="ew", pady=3)
        parent.columnconfigure(1, weight=1)

    def _build_general_tab(self) -> None:
        ttk.Checkbutton(self.tab_general, text="Use Synthetic Data", variable=self.use_synthetic_data).grid(row=0, column=0, sticky="w")
        ttk.Checkbutton(self.tab_general, text="Use Synthetic Motors", variable=self.use_synthetic_motors).grid(row=1, column=0, sticky="w")

        # Live DAE sub-frame (conditionally disabled when USE_SYNTHETIC_DATA=True)
        self.dae_frame = ttk.LabelFrame(self.tab_general, text="Live DAE Settings", padding=8)
        self.dae_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=10)

        self._add_row(
            self.dae_frame, 0, "Instrument:",
            ttk.Combobox(self.dae_frame, textvariable=self.instrument,
                         values=["MUSR_LONGITUDINAL", "MUSR_TRANSVERSE", "EMU", "HIFI"], state="readonly")
        )
        ttk.Checkbutton(self.dae_frame, text="Period Per Point (shared run)", variable=self.period_per_point).grid(row=1, column=0, columnspan=2, sticky="w")
        self.max_periods_entry = ttk.Entry(self.dae_frame, textvariable=self.max_periods)
        self._add_row(self.dae_frame, 2, "Max Periods:", self.max_periods_entry)
        ttk.Checkbutton(self.dae_frame, text="Benchmark Acquisition", variable=self.benchmark_acq).grid(row=3, column=0, columnspan=2, sticky="w")

        # Duration sub-frame (always active)
        dur_frame = ttk.LabelFrame(self.tab_general, text="Acquisition Duration", padding=8)
        dur_frame.grid(row=3, column=0, columnspan=2, sticky="ew")
        self._add_row(
            dur_frame, 0, "Mode:",
            ttk.Combobox(dur_frame, textvariable=self.duration_mode,
                         values=["events", "good_frames", "seconds"], state="readonly")
        )
        self._add_row(dur_frame, 1, "Value:", ttk.Entry(dur_frame, textvariable=self.duration_value))
        seed_frame = ttk.Frame(self.tab_general)
        ttk.Entry(seed_frame, textvariable=self.random_seed).pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(
            seed_frame, text="Generate", command=self._generate_random_seed
        ).pack(side="left", padx=(5, 0))
        self._add_row(self.tab_general, 5, "Random Seed:", seed_frame)

    def _generate_random_seed(self) -> None:
        self.random_seed.set(secrets.randbits(32))


    def _build_pv_tab(self) -> None:
        tree_frame = ttk.Frame(self.tab_pvs)
        tree_frame.pack(fill="both", expand=True)

        self.pv_tree = ttk.Treeview(tree_frame, columns=SteeringConfig.PV_COLUMNS, show="headings", height=10)
        for col in SteeringConfig.PV_COLUMNS:
            self.pv_tree.heading(col, text=col)
            width = 160 if "pv" in col or col == "metric" else 85
            self.pv_tree.column(col, width=width, anchor="w")

        y_scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.pv_tree.yview)
        x_scroll = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.pv_tree.xview)
        self.pv_tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        self.pv_tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)

        # Populate with defaults from musr_steering_main.default_pv_df()
        for _, row in default_pv_df().iterrows():
            self.pv_tree.insert("", "end", values=[repr(row[c]) if c in ("group", "safe_bounds") else row[c] for c in SteeringConfig.PV_COLUMNS])

        btn_frame = ttk.Frame(self.tab_pvs, padding=(0, 8, 0, 0))
        btn_frame.pack(fill="x")
        ttk.Button(btn_frame, text="Add PV", command=lambda: self._open_pv_modal()).pack(side="left", padx=(0, 5))
        ttk.Button(btn_frame, text="Edit Selected", command=self._edit_selected_pv).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Delete Selected", command=self._delete_selected_pv).pack(side="left", padx=5)

        self.pv_tree.bind("<Double-1>", lambda _e: self._edit_selected_pv())


    def _edit_selected_pv(self) -> None:
        sel = self.pv_tree.selection()
        if not sel:
            return
        item_id = sel[0]
        values = self.pv_tree.item(item_id, "values")
        self._open_pv_modal(item_id=item_id, initial_values=dict(zip(SteeringConfig.PV_COLUMNS, values)))


    def _delete_selected_pv(self) -> None:
        for item_id in self.pv_tree.selection():
            self.pv_tree.delete(item_id)


    def _open_pv_modal(self, item_id: str | None = None, initial_values: dict | None = None) -> None:
        modal = tk.Toplevel(self)
        modal.title("Edit PV" if item_id else "Add PV")
        modal.grab_set()

        defaults = {
            "name": "", "type": "steering", "group": "[1]",
            "setpoint_pv": "", "readback_pv": "", "tolerance": "0.01",
            "initial_position": "0.0", "initial_guess": "0.0",
            "safe_bounds": "(-1.0, 1.0)", "settle_seconds": "1.0",
            "minimum_step_size": "0.01", "precision": "3",
            "metric": "asym_diff_count_rate",
            "timeout": str(self.move_timeout.get()),
        }
        if initial_values:
            defaults.update(initial_values)

        vars_map: dict[str, tk.StringVar] = {}
        form = ttk.Frame(modal, padding=10)
        form.pack(fill="both", expand=True)

        for idx, col in enumerate(SteeringConfig.PV_COLUMNS):
            label = "Timeout (s):" if col == "timeout" else f"{col}:"
            ttk.Label(form, text=label).grid(row=idx, column=0, sticky="w", pady=2, padx=(0, 8))
            var = tk.StringVar(value=str(defaults[col]))
            vars_map[col] = var
            if col == "type":
                w = ttk.Combobox(form, textvariable=var, values=SteeringConfig.PV_TYPES, state="readonly")
            elif col == "metric":
                w = ttk.Combobox(form, textvariable=var, values=MetricConfig.SUPPORTED_METRICS, state="readonly")
            else:
                w = ttk.Entry(form, textvariable=var, width=38)
            w.grid(row=idx, column=1, sticky="ew", pady=2)

        def _save() -> None:
            try:
                # Parse & validate row types before inserting into Treeview
                row_vals = [
                    vars_map["name"].get().strip(),
                    vars_map["type"].get(),
                    repr(ast.literal_eval(vars_map["group"].get())),
                    vars_map["setpoint_pv"].get().strip(),
                    vars_map["readback_pv"].get().strip(),
                    float(vars_map["tolerance"].get()),
                    float(vars_map["initial_position"].get()),
                    float(vars_map["initial_guess"].get()),
                    repr(tuple(float(x) for x in ast.literal_eval(vars_map["safe_bounds"].get()))),
                    float(vars_map["settle_seconds"].get()),
                    float(vars_map["minimum_step_size"].get()),
                    int(vars_map["precision"].get()),
                    vars_map["metric"].get(),
                    float(vars_map["timeout"].get()),
                ]
                if not row_vals[0]:
                    raise ValueError("PV name cannot be empty.")
                if not math.isfinite(row_vals[13]) or row_vals[13] <= 0:
                    raise ValueError("PV timeout must be finite and > 0.")
            except Exception as exc:
                messagebox.showerror("Invalid PV Row", str(exc), parent=modal)
                return

            if item_id:
                self.pv_tree.item(item_id, values=row_vals)
            else:
                self.pv_tree.insert("", "end", values=row_vals)
            modal.destroy()

        btns = ttk.Frame(modal, padding=(10, 0, 10, 10))
        btns.pack(fill="x")
        ttk.Button(btns, text="Cancel", command=modal.destroy).pack(side="right", padx=5)
        ttk.Button(btns, text="Save", command=_save).pack(side="right")


    def _get_pv_df(self) -> pd.DataFrame:
        """Convert the Treeview rows back into a typed pandas DataFrame."""
        rows = []
        for item_id in self.pv_tree.get_children():
            v = self.pv_tree.item(item_id, "values")
            rows.append([
                str(v[0]),                              # name
                str(v[1]),                              # type
                ast.literal_eval(v[2]),                 # group
                str(v[3]),                              # setpoint_pv
                str(v[4]),                              # readback_pv
                float(v[5]),                            # tolerance
                float(v[6]),                            # initial_position
                float(v[7]),                            # initial_guess
                tuple(ast.literal_eval(v[8])),          # safe_bounds
                float(v[9]),                            # settle_seconds
                float(v[10]),                           # minimum_step_size
                int(v[11]),                             # precision
                str(v[12]),                             # metric
                float(v[13]),                           # timeout
            ])
        return pd.DataFrame(rows, columns=list(SteeringConfig.PV_COLUMNS))

    def _build_optimiser_tab(self) -> None:
        self._add_row(self.tab_optimiser, 0, "Default Move Timeout (s):", ttk.Entry(self.tab_optimiser, textvariable=self.move_timeout))
        self._add_row(self.tab_optimiser, 1, "Max Measurements:", ttk.Entry(self.tab_optimiser, textvariable=self.max_measurements))
        self._add_row(self.tab_optimiser, 2, "Initial Repeats:", ttk.Entry(self.tab_optimiser, textvariable=self.initial_repeats))
        self._add_row(
            self.tab_optimiser, 3,
            "Minimum Adaptive Points (after initial design; 0=disabled):",
            ttk.Entry(self.tab_optimiser, textvariable=self.minimum_adaptive_points),
        )
        self._add_row(
            self.tab_optimiser, 4,
            "Consecutive Stopping Measurements (0=disabled):",
            ttk.Entry(
                self.tab_optimiser,
                textvariable=self.minimum_consecutive_stopping_measurements,
            ),
        )
        self._add_row(
            self.tab_optimiser, 5, "Verbose Level:",
            ttk.Combobox(self.tab_optimiser, textvariable=self.verbose, values=[0, 1, 2], state="readonly")
        )
        self.min_est_entry = ttk.Entry(self.tab_optimiser, textvariable=self.min_estimate_points)
        self._add_row(self.tab_optimiser, 6, "Minimum Estimate Points (Verbose=2):", self.min_est_entry)
        self._add_row(self.tab_optimiser, 7, "Metric Alpha:", ttk.Entry(self.tab_optimiser, textvariable=self.metric_alpha))
        self._add_row(self.tab_optimiser, 8, "Background Asymmetry:", ttk.Entry(self.tab_optimiser, textvariable=self.background_asym))
        self._add_row(
            self.tab_optimiser, 9, "Final Motor Position:",
            ttk.Combobox(
                self.tab_optimiser,
                textvariable=self.final_position,
                values=tuple(FINAL_POSITION_LABELS),
                state="readonly",
            ),
        )
        ttk.Label(
            self.tab_optimiser,
            text=(
                "GP option uses one final measurement; if it is worse than "
                "the best measured metric by > 2 x noise sigma, return to best."
            ),
        ).grid(row=10, column=0, columnspan=2, sticky="w")

        # Stopping threshold
        thresh_frame = ttk.LabelFrame(self.tab_optimiser, text="Stopping Threshold", padding=8)
        thresh_frame.grid(row=11, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self._add_row(
            thresh_frame, 0, "Mode:",
            ttk.Combobox(thresh_frame, textvariable=self.accuracy_mode,
                         values=["fraction", "noise", "none"], state="readonly")
        )
        self._add_row(thresh_frame, 1, "Baseline Metric:", ttk.Entry(thresh_frame, textvariable=self.accuracy_baseline))
        self._add_row(self.tab_optimiser, 12, "Metric Rebin:", ttk.Entry(self.tab_optimiser, textvariable=self.metric_rebin))
        self._add_row(self.tab_optimiser, 13, "Time zero (ns):", ttk.Entry(self.tab_optimiser, textvariable=self.metric_t_min))
        self._add_row(self.tab_optimiser, 14, "Time max (ns):", ttk.Entry(self.tab_optimiser, textvariable=self.metric_t_max))

    def _build_synthetic_tab(self) -> None:
        self._add_row(self.tab_synthetic, 0, "True Centers (list):", ttk.Entry(self.tab_synthetic, textvariable=self.center_str))
        self._add_row(self.tab_synthetic, 1, "Min Beam Sigma (mm):", ttk.Entry(self.tab_synthetic, textvariable=self.min_beam_sigma))
        self._add_row(self.tab_synthetic, 2, "Sample Half Width (mm):", ttk.Entry(self.tab_synthetic, textvariable=self.sample_half_width))
        self._add_row(self.tab_synthetic, 3, "Aperture Half Width (blank=None):", ttk.Entry(self.tab_synthetic, textvariable=self.aperture_half_width))
        self._add_row(self.tab_synthetic, 4, "KT Delta (us^-1):", ttk.Entry(self.tab_synthetic, textvariable=self.kt_delta))
        self._add_row(self.tab_synthetic, 6, "Steering Scale (mm/unit):", ttk.Entry(self.tab_synthetic, textvariable=self.steering_mm_per_unit))
        self._add_row(self.tab_synthetic, 7, "Quadrupole Defocus Rate:", ttk.Entry(self.tab_synthetic, textvariable=self.quad_defocus_rate))
        self._add_row(self.tab_synthetic, 8, "Initial Asymmetry:", ttk.Entry(self.tab_synthetic, textvariable=self.initial_asymmetry))
        self._add_row(self.tab_synthetic, 9, "Muon Lifetime (us):", ttk.Entry(self.tab_synthetic, textvariable=self.muon_lifetime))
        self._add_row(self.tab_synthetic, 10, "Counts per Good Frame:", ttk.Entry(self.tab_synthetic, textvariable=self.counts_per_good_frame))
        self._add_row(self.tab_synthetic, 11, "Good Frames per Second:", ttk.Entry(self.tab_synthetic, textvariable=self.good_frames_per_second))
        self._add_row(self.tab_synthetic, 12, "Bin Width (ns):", ttk.Entry(self.tab_synthetic, textvariable=self.bin_width_ns))
        self._add_row(self.tab_synthetic, 13, "Maximum Time (us):", ttk.Entry(self.tab_synthetic, textvariable=self.max_time_us))

    def _build_stages_tab(self) -> None:
        cols = ("selector", "noise_multiplier", "initial_shape")
        self.stages_tree = ttk.Treeview(self.tab_stages, columns=cols, show="headings", height=8)
        self.stages_tree.heading("selector", text="Selector (group or PV type)")
        self.stages_tree.heading("noise_multiplier", text="Noise Multiplier")
        self.stages_tree.heading("initial_shape", text="Initial Coordinates")
        self.stages_tree.column("selector", width=220)
        self.stages_tree.column("noise_multiplier", width=160)
        self.stages_tree.column("initial_shape", width=150)
        self.stages_tree.pack(fill="both", expand=True)
        self.stages_tree.bind(
            "<<TreeviewSelect>>", lambda *_: self._load_selected_stage()
        )

        # Populate with default stages from SteeringConfig
        for stage in SteeringConfig().optimisation_stages:
            selector, mult = stage[0], stage[1]
            shape = stage[2] if len(stage) == 3 else "gaussian"
            self.stages_tree.insert("", "end", values=(selector, mult, shape))

        # Inline add/edit controls
        ctrl = ttk.Frame(self.tab_stages, padding=(0, 8, 0, 0))
        ctrl.pack(fill="x")

        ttk.Label(ctrl, text="Selector:").pack(side="left")
        self.stage_selector_var = tk.StringVar(value="steering")
        ttk.Entry(ctrl, textvariable=self.stage_selector_var, width=16).pack(side="left", padx=(4, 10))

        ttk.Label(ctrl, text="Noise Multiplier:").pack(side="left")
        self.stage_mult_var = tk.StringVar(value="0.25")
        ttk.Entry(ctrl, textvariable=self.stage_mult_var, width=10).pack(side="left", padx=(4, 10))

        ttk.Label(ctrl, text="Initial Coordinates:").pack(side="left")
        self.stage_shape_var = tk.StringVar(value="gaussian")
        ttk.Combobox(
            ctrl,
            textvariable=self.stage_shape_var,
            values=INITIAL_COORDINATE_SHAPES,
            state="readonly",
            width=12,
        ).pack(side="left", padx=(4, 10))

        ttk.Button(ctrl, text="Add", command=self._add_stage).pack(side="left", padx=2)
        ttk.Button(ctrl, text="Edit Stage", command=self._edit_stage).pack(side="left", padx=2)
        ttk.Button(ctrl, text="Delete", command=self._delete_stage).pack(side="left", padx=2)
        ttk.Button(ctrl, text="Move Up", command=lambda: self._move_stage(-1)).pack(side="left", padx=2)
        ttk.Button(ctrl, text="Move Down", command=lambda: self._move_stage(1)).pack(side="left", padx=2)

    def _load_selected_stage(self) -> None:
        selection = self.stages_tree.selection()
        if not selection:
            return
        selector, multiplier, shape = self.stages_tree.item(
            selection[0], "values"
        )
        self.stage_selector_var.set(selector)
        self.stage_mult_var.set(multiplier)
        self.stage_shape_var.set(shape)

    def _add_stage(self) -> None:
        selector = self.stage_selector_var.get().strip()
        shape = self.stage_shape_var.get()
        try:
            mult = float(self.stage_mult_var.get())
            if not selector:
                raise ValueError("Selector must be non-empty.")
            if not math.isfinite(mult) or mult <= 0:
                raise ValueError("Noise multiplier must be finite and > 0.")
            if shape not in INITIAL_COORDINATE_SHAPES:
                raise ValueError("Choose a supported initial-coordinate shape.")
        except ValueError as exc:
            messagebox.showerror("Invalid Stage", str(exc))
            return
        self.stages_tree.insert("", "end", values=(selector, mult, shape))

    def _edit_stage(self) -> None:
        selection = self.stages_tree.selection()
        if not selection:
            return
        item_id = selection[0]
        selector = self.stage_selector_var.get().strip()
        shape = self.stage_shape_var.get()
        try:
            if not selector:
                raise ValueError("Selector must be non-empty.")
            multiplier = float(self.stage_mult_var.get())
            if not math.isfinite(multiplier) or multiplier <= 0:
                raise ValueError("Noise multiplier must be finite and > 0.")
            if shape not in INITIAL_COORDINATE_SHAPES:
                raise ValueError("Choose a supported initial-coordinate shape.")
        except ValueError as exc:
            messagebox.showerror("Invalid Stage", str(exc))
            return
        self.stages_tree.item(item_id, values=(selector, multiplier, shape))

    def _delete_stage(self) -> None:
        for item_id in self.stages_tree.selection():
            self.stages_tree.delete(item_id)


    def _move_stage(self, delta: int) -> None:
        sel = self.stages_tree.selection()
        if not sel:
            return
        item_id = sel[0]
        idx = self.stages_tree.index(item_id)
        new_idx = max(0, min(len(self.stages_tree.get_children()) - 1, idx + delta))
        self.stages_tree.move(item_id, "", new_idx)


    def _get_optimisation_stages(
        self,
    ) -> tuple[tuple[str, float, InitialCoordinateShape], ...]:
        return tuple(
            (
                str(self.stages_tree.item(i, "values")[0]),
                float(self.stages_tree.item(i, "values")[1]),
                str(self.stages_tree.item(i, "values")[2]),
            )
            for i in self.stages_tree.get_children()
        )

    def _build_plot_tab(self) -> None:
        ttk.Checkbutton(self.tab_plot, text="Show Live Qt Plot (PLOT_LIVE)", variable=self.plot_live).grid(row=0, column=0, columnspan=3, sticky="w")

        ttk.Label(self.tab_plot, text="Save Image Path (optional):").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(self.tab_plot, textvariable=self.plot_image_path).grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Button(self.tab_plot, text="Browse...", command=self._browse_plot_path).grid(row=1, column=2, padx=(5, 0))
        self.tab_plot.columnconfigure(1, weight=1)

        # Conditionally active plot options
        self.plot_options_frame = ttk.LabelFrame(self.tab_plot, text="Plot Options", padding=8)
        self.plot_options_frame.grid(row=2, column=0, columnspan=3, sticky="ew", pady=10)
        self._add_row(self.plot_options_frame, 0, "Plot Axes (blank=default):", ttk.Entry(self.plot_options_frame, textvariable=self.plot_axes))
        self._add_row(self.plot_options_frame, 1, "Grid Size:", ttk.Entry(self.plot_options_frame, textvariable=self.plot_grid_size))
        self._add_row(self.plot_options_frame, 2, "Minimum Points:", ttk.Entry(self.plot_options_frame, textvariable=self.plot_min_points))
        self._add_row(self.plot_options_frame, 3, "Asymmetry Rebin:", ttk.Entry(self.plot_options_frame, textvariable=self.plot_asym_rebin))
        self._add_row(self.plot_options_frame, 4, "Asymmetry Time Min (ns):", ttk.Entry(self.plot_options_frame, textvariable=self.plot_t_min))
        self._add_row(self.plot_options_frame, 5, "Asymmetry Time Max (ns):", ttk.Entry(self.plot_options_frame, textvariable=self.plot_t_max))

    def _build_advanced_tab(self) -> None:
        self._add_row(
            self.tab_advanced, 0, "Steering Initial Design Offsets (dict):",
            ttk.Entry(self.tab_advanced, textvariable=self.steering_offsets),
        )
        ttk.Checkbutton(
            self.tab_advanced, text="Warm-start GP", variable=self.warm_start_gp
        ).grid(row=1, column=0, columnspan=2, sticky="w")
        self._add_row(
            self.tab_advanced, 2, "Warm-start Bounds Factor:",
            ttk.Entry(self.tab_advanced, textvariable=self.warm_start_bounds_factor),
        )
        ttk.Checkbutton(
            self.tab_advanced, text="Use Trust Region", variable=self.trust_region
        ).grid(row=3, column=0, columnspan=2, sticky="w")
        self._add_row(
            self.tab_advanced, 4, "Trust Region Length Scales:",
            ttk.Entry(self.tab_advanced, textvariable=self.trust_region_length_scales),
        )
        self._add_row(
            self.tab_advanced, 5, "Trust Region Minimum Fraction:",
            ttk.Entry(self.tab_advanced, textvariable=self.trust_region_min_fraction),
        )
        ttk.Checkbutton(
            self.tab_advanced, text="Report Optimum Uncertainty",
            variable=self.report_uncertainty,
        ).grid(row=6, column=0, columnspan=2, sticky="w")
        self._add_row(
            self.tab_advanced, 7, "Uncertainty Loss Fraction:",
            ttk.Entry(self.tab_advanced, textvariable=self.uncertainty_loss_fraction),
        )
        ttk.Checkbutton(
            self.tab_advanced, text="Report Conservative Bound",
            variable=self.report_conservative_bound,
        ).grid(row=8, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(
            self.tab_advanced,
            text="Use Plateau-Aware Final Position",
            variable=self.plateau_aware_final_position,
        ).grid(row=9, column=0, columnspan=2, sticky="w")
        self._add_row(
            self.tab_advanced, 10, "Output Filename Core:",
            ttk.Entry(self.tab_advanced, textvariable=self.output_basename),
        )
        ttk.Checkbutton(
            self.tab_advanced, text="Export Video", variable=self.export_video
        ).grid(row=11, column=0, columnspan=2, sticky="w")

    def _browse_plot_path(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG Image", "*.png")])
        if path:
            self.plot_image_path.set(path)

    # ---------- Conditional State Logic ----------
    def _bind_conditions(self) -> None:
        self.use_synthetic_data.trace_add("write", lambda *_: self._update_synthetic_and_dae())
        self.period_per_point.trace_add("write", lambda *_: self._update_synthetic_and_dae())
        self.verbose.trace_add("write", lambda *_: self._update_verbose())
        self.plot_live.trace_add("write", lambda *_: self._update_plot_options())
        self.plot_image_path.trace_add("write", lambda *_: self._update_plot_options())
        self.export_video.trace_add("write", lambda *_: self._update_plot_options())

    def _refresh_all_conditions(self) -> None:
        self._update_synthetic_and_dae()
        self._update_verbose()
        self._update_plot_options()

    def _update_synthetic_and_dae(self) -> None:
        is_synth = self.use_synthetic_data.get()
        # Disable/enable the entire Synthetic tab
        self.notebook.tab(self.tab_synthetic, state="normal" if is_synth else "disabled")
        # Enable/disable Live DAE frame
        set_children_state(self.dae_frame, enabled=not is_synth)
        # MAX_PERIODS only applies when Live DAE AND PERIOD_PER_POINT are active
        if not is_synth:
            self.max_periods_entry.configure(
                state="normal" if self.period_per_point.get() else "disabled"
            )

    def _update_verbose(self) -> None:
        self.min_est_entry.configure(state="normal" if self.verbose.get() == 2 else "disabled")

    def _update_plot_options(self) -> None:
        needs_plot = (
            self.plot_live.get()
            or bool(self.plot_image_path.get().strip())
            or self.export_video.get()
        )
        set_children_state(self.plot_options_frame, enabled=needs_plot)

    def _build_config_from_ui(self) -> SteeringConfig:
        mode = self.duration_mode.get()
        raw_dur = self.duration_value.get()
        duration = getattr(AcquisitionDuration, mode)(
            int(raw_dur) if mode != "seconds" else float(raw_dur)
        )

        aperture_raw = self.aperture_half_width.get().strip()
        aperture_half_width = float(aperture_raw) if aperture_raw else None

        plot_path = self.plot_image_path.get().strip() or None
        video_path = (
            str(output_path(
                self.output_basename.get().strip(), "video", ".mp4"
            ))
            if self.export_video.get()
            else None
        )
        plot_axes_raw = self.plot_axes.get().strip()
        plot_axes = tuple(ast.literal_eval(plot_axes_raw)) if plot_axes_raw else None
        steering_offsets = ast.literal_eval(self.steering_offsets.get())
        if not isinstance(steering_offsets, dict):
            raise ValueError("Steering initial design offsets must be a dictionary.")

        metric_cfg = MetricConfig(
            time_window_ns=(self.metric_t_min.get(), self.metric_t_max.get()),
            rebin=self.metric_rebin.get(),
            alpha=self.metric_alpha.get(),
            background_asymmetry=self.background_asym.get(),
            min_bin_counts=self.min_bin_counts.get(),
        )

        synthetic_cfg = SyntheticConfig(
            center=list(ast.literal_eval(self.center_str.get())),
            min_beam_sigma_mm=self.min_beam_sigma.get(),
            sample_half_width_mm=self.sample_half_width.get(),
            aperture_half_width_mm=aperture_half_width,
            steering_mm_per_unit=self.steering_mm_per_unit.get(),
            quad_defocus_rate=self.quad_defocus_rate.get(),
            kt_delta_us_inv=self.kt_delta.get(),
            initial_asymmetry=self.initial_asymmetry.get(),
            muon_lifetime_us=self.muon_lifetime.get(),
            counts_per_good_frame=self.counts_per_good_frame.get(),
            good_frames_per_second=self.good_frames_per_second.get(),
            bin_width_ns=self.bin_width_ns.get(),
            max_time_us=self.max_time_us.get(),
        )

        live_plot_cfg = LivePlotConfig(
            plot_live=self.plot_live.get(),
            axes=plot_axes,
            grid_size=self.plot_grid_size.get(),
            minimum_points=self.plot_min_points.get(),
            asymmetry_rebin=self.plot_asym_rebin.get(),
            asymmetry_time_window_ns=(self.plot_t_min.get(), self.plot_t_max.get()),
            image_path=plot_path,
            video_path=video_path,
        )

        # 4. Assemble top-level SteeringConfig
        cfg = SteeringConfig(
            use_synthetic_data=self.use_synthetic_data.get(),
            use_synthetic_motors=self.use_synthetic_motors.get(),
            max_periods=self.max_periods.get(),
            period_per_point=self.period_per_point.get(),
            benchmark_acq=self.benchmark_acq.get(),
            output_basename=self.output_basename.get().strip(),
            export_video=self.export_video.get(),
            instrument=self.instrument.get(),
            pv_df=self._get_pv_df(),
            accuracy_mode=None if self.accuracy_mode.get() == "none" else self.accuracy_mode.get(),
            accuracy_baseline=self.accuracy_baseline.get(),
            optimisation_stages=self._get_optimisation_stages(),
            move_timeout_seconds=self.move_timeout.get(),
            initial_edge_margin_fraction=self.initial_edge_margin.get(),
            steering_initial_design_offsets=steering_offsets,
            duration=duration,
            max_measurements=self.max_measurements.get(),
            initial_repeats=self.initial_repeats.get(),
            minimum_adaptive_points=self.minimum_adaptive_points.get(),
            minimum_consecutive_stopping_measurements=(
                self.minimum_consecutive_stopping_measurements.get()
            ),
            verbose=self.verbose.get(),
            minimum_estimate_points=self.min_estimate_points.get(),
            final_position=FINAL_POSITION_LABELS[self.final_position.get()],
            random_seed=self.random_seed.get(),
            warm_start_gp=self.warm_start_gp.get(),
            warm_start_bounds_factor=self.warm_start_bounds_factor.get(),
            trust_region=self.trust_region.get(),
            trust_region_length_scales=self.trust_region_length_scales.get(),
            trust_region_min_fraction=self.trust_region_min_fraction.get(),
            report_uncertainty=self.report_uncertainty.get(),
            plateau_aware_final_position=self.plateau_aware_final_position.get(),
            uncertainty_loss_fraction=self.uncertainty_loss_fraction.get(),
            report_conservative_bound=self.report_conservative_bound.get(),
            metric=metric_cfg,
            synthetic=synthetic_cfg,
            live_plot=live_plot_cfg,
        )

        # 5. Validate while the GUI is still open so the user can fix mistakes
        cfg.validate()
        return cfg

    def _load_config_into_ui(self, config: SteeringConfig) -> None:
        final_position_label = next(
            label
            for label, position in FINAL_POSITION_LABELS.items()
            if position == config.final_position
        )
        values = {
            "use_synthetic_data": config.use_synthetic_data,
            "use_synthetic_motors": config.use_synthetic_motors,
            "instrument": config.instrument,
            "period_per_point": config.period_per_point,
            "max_periods": config.max_periods,
            "benchmark_acq": config.benchmark_acq,
            "output_basename": config.output_basename,
            "duration_mode": config.duration.unit.value,
            "duration_value": config.duration.value,
            "accuracy_mode": config.accuracy_mode or "none",
            "accuracy_baseline": config.accuracy_baseline,
            "move_timeout": config.move_timeout_seconds,
            "initial_edge_margin": config.initial_edge_margin_fraction,
            "steering_offsets": repr(config.steering_initial_design_offsets),
            "max_measurements": config.max_measurements,
            "initial_repeats": config.initial_repeats,
            "minimum_adaptive_points": config.minimum_adaptive_points,
            "minimum_consecutive_stopping_measurements": (
                config.minimum_consecutive_stopping_measurements
            ),
            "verbose": config.verbose,
            "min_estimate_points": config.minimum_estimate_points,
            "final_position": final_position_label,
            "random_seed": config.random_seed,
            "warm_start_gp": config.warm_start_gp,
            "warm_start_bounds_factor": config.warm_start_bounds_factor,
            "trust_region": config.trust_region,
            "trust_region_length_scales": config.trust_region_length_scales,
            "trust_region_min_fraction": config.trust_region_min_fraction,
            "report_uncertainty": config.report_uncertainty,
            "plateau_aware_final_position": config.plateau_aware_final_position,
            "uncertainty_loss_fraction": config.uncertainty_loss_fraction,
            "report_conservative_bound": config.report_conservative_bound,
            "metric_t_min": config.metric.time_window_ns[0],
            "metric_t_max": config.metric.time_window_ns[1],
            "metric_rebin": config.metric.rebin,
            "metric_alpha": config.metric.alpha,
            "background_asym": config.metric.background_asymmetry,
            "min_bin_counts": config.metric.min_bin_counts,
            "center_str": repr(config.synthetic.center),
            "min_beam_sigma": config.synthetic.min_beam_sigma_mm,
            "sample_half_width": config.synthetic.sample_half_width_mm,
            "aperture_half_width": (
                "" if config.synthetic.aperture_half_width_mm is None
                else str(config.synthetic.aperture_half_width_mm)
            ),
            "steering_mm_per_unit": config.synthetic.steering_mm_per_unit,
            "quad_defocus_rate": config.synthetic.quad_defocus_rate,
            "kt_delta": config.synthetic.kt_delta_us_inv,
            "initial_asymmetry": config.synthetic.initial_asymmetry,
            "muon_lifetime": config.synthetic.muon_lifetime_us,
            "counts_per_good_frame": config.synthetic.counts_per_good_frame,
            "good_frames_per_second": config.synthetic.good_frames_per_second,
            "bin_width_ns": config.synthetic.bin_width_ns,
            "max_time_us": config.synthetic.max_time_us,
            "plot_live": config.live_plot.plot_live,
            "plot_image_path": config.live_plot.image_path or "",
            "export_video": (
                config.export_video or config.live_plot.video_path is not None
            ),
            "plot_axes": (
                "" if config.live_plot.axes is None
                else repr(config.live_plot.axes)
            ),
            "plot_grid_size": config.live_plot.grid_size,
            "plot_min_points": config.live_plot.minimum_points,
            "plot_asym_rebin": config.live_plot.asymmetry_rebin,
            "plot_t_min": config.live_plot.asymmetry_time_window_ns[0],
            "plot_t_max": config.live_plot.asymmetry_time_window_ns[1],
        }
        for variable_name, value in values.items():
            getattr(self, variable_name).set(value)

        for item_id in self.pv_tree.get_children():
            self.pv_tree.delete(item_id)
        for _, row in config.pv_df.iterrows():
            self.pv_tree.insert(
                "",
                "end",
                values=[
                    repr(row[column])
                    if column in ("group", "safe_bounds")
                    else row[column]
                    for column in SteeringConfig.PV_COLUMNS
                ],
            )

        for item_id in self.stages_tree.get_children():
            self.stages_tree.delete(item_id)
        for stage in config.optimisation_stages:
            shape = stage[2] if len(stage) == 3 else "gaussian"
            self.stages_tree.insert(
                "", "end", values=(stage[0], stage[1], shape)
            )
        stage_items = self.stages_tree.get_children()
        if stage_items:
            self.stages_tree.selection_set(stage_items[0])
            self._load_selected_stage()

        self._refresh_all_conditions()

    def _on_import_settings(self) -> None:
        path = filedialog.askopenfilename(
            title="Import Steering Settings",
            filetypes=[("JSON files", "*.json")],
        )
        if not path:
            return
        try:
            config = read_config_json(path)
            self._load_config_into_ui(config)
        except Exception as exc:
            messagebox.showerror("Settings Import Failed", str(exc), parent=self)
            return
        messagebox.showinfo(
            "Settings Imported", f"Loaded settings from:\n{path}", parent=self
        )

    def _on_export_settings(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export Steering Settings",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
        )
        if not path:
            return
        try:
            cfg = self._build_config_from_ui()
            write_config_json(cfg, path)
        except Exception as exc:
            messagebox.showerror("Settings Export Failed", str(exc), parent=self)
            return
        messagebox.showinfo(
            "Settings Exported", f"Saved settings to:\n{path}", parent=self
        )

    def _on_submit(self) -> None:
        try:
            cfg = self._build_config_from_ui()
        except Exception as exc:
            messagebox.showerror("Invalid Configuration", str(exc))
            return
        self._start_embedded_run(cfg)

    def _start_embedded_run(self, cfg: SteeringConfig) -> None:
        if cfg.export_video:
            cfg.live_plot.video_path = str(
                output_path(cfg.output_basename, "video", ".mp4")
            )
        settings_path = output_path(
            cfg.output_basename, "settings", ".json"
        )
        try:
            write_config_json(cfg, str(settings_path))
        except Exception as exc:
            messagebox.showerror("Settings Export Failed", str(exc), parent=self)
            return

        if (
            cfg.live_plot.plot_live
            or cfg.live_plot.image_path
            or cfg.live_plot.video_path
        ):
            png_path = cfg.live_plot.image_path or os.path.join(
                tempfile.gettempdir(), "musr_live_monitor.png"
            )
            cfg.live_plot.plot_live = False
            cfg.live_plot.image_path = png_path
        else:
            png_path = None

        try:
            plan = make_plan(cfg)
        except Exception as exc:
            messagebox.showerror("Plan Setup Failed", str(exc))
            return

        self.run_btn.configure(state="disabled")
        self.abort_btn.configure(state="normal")
        self.notebook.select(self.tab_monitor)
        console_log_path = output_path(
            cfg.output_basename, "console", ".log"
        )
        self.tab_monitor.start_monitoring(
            png_path, cfg.live_plot.video_path, str(console_log_path)
        )
        self._run_active = True
        self._close_when_run_finished = False
        with self._run_state_lock:
            self._cancel_requested = False
            self._run_engine_started = False

        def _worker() -> None:
            orig_stdout, orig_stderr = sys.stdout, sys.stderr
            sys.stdout = QueueStream(self.tab_monitor.log_queue, orig_stdout)
            sys.stderr = QueueStream(self.tab_monitor.log_queue, orig_stderr)

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            re = RunEngine(context_managers=[], loop=loop)
            self._re = re
            self._re_loop = loop
            try:
                with self._run_state_lock:
                    cancel_before_start = self._cancel_requested
                    if not cancel_before_start:
                        self._run_engine_started = True
                if cancel_before_start:
                    print("\n[CANCELLED] Optimisation cancelled before starting.\n")
                else:
                    re(plan)
            except RunEngineInterrupted:
                with self._run_state_lock:
                    cancelled = self._cancel_requested
                status = "CANCELLED" if cancelled else "ABORTED"
                print(f"\n[{status}] Optimisation stopped by user.\n")
            except asyncio.CancelledError:
                print("\n[CANCELLED] Optimisation cancelled.\n")
            except Exception as exc:
                print(f"\n[ERROR] Optimisation failed: {exc}\n", file=sys.stderr)
            finally:
                self._re = None
                self._re_loop = None
                try:
                    loop.call_soon_threadsafe(loop.stop)
                    re._th.join()
                    loop.close()
                finally:
                    with self._run_state_lock:
                        self._run_engine_started = False
                    sys.stdout, sys.stderr = orig_stdout, orig_stderr
                    self.after(0, self._on_run_finished)

        threading.Thread(target=_worker, daemon=True).start()


    def _on_cancel(self) -> None:
        if not self._run_active:
            self.destroy()
            return
        self._close_when_run_finished = True
        with self._run_state_lock:
            self._cancel_requested = True
        self._on_abort()


    def _on_abort(self) -> None:
        if not self._run_active:
            return
        with self._run_state_lock:
            engine_started = self._run_engine_started
            if not engine_started:
                self._cancel_requested = True
        if not engine_started:
            self.tab_monitor.append_text("\n[CANCELLED] Cancelling before the run starts...\n")
            return
        if self._re is None or self._re_loop is None or self._re_loop.is_closed():
            return
        self.abort_btn.configure(state="disabled")
        self.tab_monitor.append_text("\n[ABORTING] Requesting RunEngine abort...\n")
        self._re_loop.call_soon_threadsafe(self._re.abort, "Aborted from GUI")
        self.tab_monitor.stop_monitoring()


    def _on_run_finished(self) -> None:
        self.tab_monitor.stop_monitoring()
        self._run_active = False
        self.run_btn.configure(state="normal")
        self.abort_btn.configure(state="disabled")
        if self._close_when_run_finished:
            self.destroy()

# =========================== 2. LIVE GUI ===============================

class QueueStream:
    """Redirects stdout/stderr into a thread-safe queue (while still teeing to the real console)."""
    def __init__(self, msg_queue: queue.Queue[str], original_stream) -> None:
        self.msg_queue = msg_queue
        self.original_stream = original_stream

    def write(self, text: str) -> int:
        if text:
            self.msg_queue.put(text)
            if self.original_stream is not None:
                self.original_stream.write(text)
        return len(text)

    def flush(self) -> None:
        if self.original_stream is not None:
            self.original_stream.flush()


class RunMonitorTab(ttk.Frame):
    """Stacked live PNG plot and scrolling console output."""
    def __init__(self, parent: tk.Widget, poll_ms: int = 250) -> None:
        super().__init__(parent, padding=8)
        self.poll_ms = poll_ms
        self.image_path: str | None = None
        self._last_mtime = 0.0
        self._photo = None
        self._source_image: Image.Image | None = None
        self._polling = False
        self.video_path: str | None = None
        self._video_temp_dir: tempfile.TemporaryDirectory | None = None
        self._video_frames: list[str] = []
        self._video_recording_error: str | None = None
        self.console_log_path: str | None = None
        self.log_queue: queue.Queue[str] = queue.Queue()

        # Resizable split pane: Live Plot (top) | Console Output (bottom)
        paned = ttk.PanedWindow(self, orient="vertical")
        paned.pack(fill="both", expand=True)

        # Top pane: Live Plot
        plot_frame = ttk.LabelFrame(paned, text="Live Plot", padding=6)
        self.img_label = ttk.Label(plot_frame, text="Waiting for first plot update...", anchor="center")
        self.img_label.pack(fill="both", expand=True)
        paned.add(plot_frame, weight=4)

        # Bottom pane: Console Output
        console_frame = ttk.LabelFrame(paned, text="Console Output", padding=6)
        self.console = scrolledtext.ScrolledText(
            console_frame,
            wrap="word",
            state="disabled",
            font=("Consolas", 9),
            width=45,
            height=5,
        )
        self.console.pack(fill="both", expand=True)

        console_actions = ttk.Frame(console_frame)
        console_actions.pack(fill="x", pady=(6, 0))
        ttk.Button(
            console_actions, text="Save Log...", command=self._export_console_log
        ).pack(side="right", padx=(0, 5))
        ttk.Button(
            console_actions, text="Clear Console", command=self.clear_console
        ).pack(side="right")
        paned.add(console_frame, weight=1)
        self.img_label.bind("<Configure>", self._on_image_label_resize)

    def clear_console(self) -> None:
        self.console.configure(state="normal")
        self.console.delete("1.0", "end")
        self.console.configure(state="disabled")

    def append_text(self, text: str) -> None:
        self.console.configure(state="normal")
        self.console.insert("end", text)
        self.console.see("end")
        self.console.configure(state="disabled")

    def _export_console_log(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save Console Log",
            defaultextension=".log",
            filetypes=[("Log files", "*.log"), ("Text files", "*.txt")],
        )
        if not path:
            return
        self._flush_log_queue()
        self._save_console_log(path, show_success=True)

    def _save_console_log(self, path: str, *, show_success: bool = False) -> None:
        try:
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(self.console.get("1.0", "end-1c"))
        except OSError as exc:
            messagebox.showerror("Log Export Failed", str(exc), parent=self)
            return
        if show_success:
            messagebox.showinfo(
                "Log Exported", f"Saved console log to:\n{path}", parent=self
            )

    def start_monitoring(
        self,
        image_path: str | None,
        video_path: str | None = None,
        console_log_path: str | None = None,
    ) -> None:
        self.image_path = image_path
        self.video_path = video_path
        self.console_log_path = console_log_path
        if self._video_temp_dir is not None:
            self._video_temp_dir.cleanup()
        self._video_temp_dir = (
            tempfile.TemporaryDirectory(prefix="musr-plot-video-")
            if video_path
            else None
        )
        self._video_frames: list[str] = []
        self._video_recording_error: str | None = None
        self._last_mtime = 0.0
        self._photo = None
        self._source_image = None
        self.img_label.configure(
            image="",
            text="Waiting for first plot update..." if image_path else "Live plotting disabled for this run.",
        )
        self.clear_console()
        self._polling = True
        self._poll()

    def stop_monitoring(self) -> None:
        self._flush_log_queue()
        self._poll_image()
        self._polling = False
        if self.console_log_path is not None:
            self._save_console_log(self.console_log_path)
            self.console_log_path = None
        self._finish_video_export()

    def _poll(self) -> None:
        if not self._polling:
            return
        self._flush_log_queue()
        self._poll_image()
        self.after(self.poll_ms, self._poll)

    def _flush_log_queue(self) -> None:
        chunks: list[str] = []
        while True:
            try:
                chunks.append(self.log_queue.get_nowait())
            except queue.Empty:
                break
        if chunks:
            self.append_text("".join(chunks))

    def _on_image_label_resize(self, _event: tk.Event) -> None:
        self._render_image()

    def _render_image(self) -> None:
        if self._source_image is None:
            return
        max_w = self.img_label.winfo_width() - 12
        max_h = self.img_label.winfo_height() - 12
        if max_w <= 0 or max_h <= 0:
            return

        img = self._source_image.copy()
        img.thumbnail((max_w, max_h))
        self._photo = ImageTk.PhotoImage(img)
        self.img_label.configure(image=self._photo, text="")

    def _poll_image(self) -> None:
        if not self.image_path or not os.path.exists(self.image_path):
            return
        mtime = os.path.getmtime(self.image_path)
        if mtime <= self._last_mtime:
            return
        try:
            with Image.open(self.image_path) as img:
                self._source_image = img.copy()
        except OSError:
            # The plot may still be writing this image; retry on the next poll.
            return
        if self._video_temp_dir is not None and self._video_recording_error is None:
            frame_path = os.path.join(
                self._video_temp_dir.name,
                f"frame_{len(self._video_frames):06d}.png",
            )
            try:
                self._source_image.convert("RGB").save(frame_path)
                self._video_frames.append(frame_path)
            except OSError as exc:
                self._video_recording_error = str(exc)
        self._render_image()
        self._last_mtime = mtime

    def _finish_video_export(self) -> None:
        if self.video_path is None:
            return
        try:
            if self._video_recording_error is not None:
                raise OSError(self._video_recording_error)
            if not self._video_frames:
                raise ValueError(
                    "No live plot frames were captured. Check that the run "
                    "includes a multi-axis optimisation stage."
                )
            write_mp4(self._video_frames, self.video_path, fps=4)
        except Exception as exc:
            messagebox.showerror("Video Export Failed", str(exc), parent=self)
        else:
            messagebox.showinfo(
                "Video Exported", f"Saved live plot video to:\n{self.video_path}",
                parent=self,
            )
        finally:
            if self._video_temp_dir is not None:
                self._video_temp_dir.cleanup()
            self._video_temp_dir = None
            self._video_frames = []
            self._video_recording_error = None
            self.video_path = None

def main() -> None:
    app = SteeringConfigGUI()
    app.mainloop()


if __name__ == "__main__":
    main()