"""Windows-friendly MUSR steering entry point.

Run from the repository root::

    python -m musrbeamsteer.bluesky_v1.examples.windows_test

This imports the package module correctly when launched with ``-m`` and then
runs the configured Bluesky plan.
"""
from __future__ import annotations

import os

from musrbeamsteer.bluesky_v1.blueskysteercore import musr_steering_main as steering


def main():
    os.environ.setdefault("MPLBACKEND", "QtAgg")
    plan = steering.make_plan()
    from bluesky import RunEngine
    re = RunEngine({})
    return re(plan)


if __name__ == "__main__":
    main()