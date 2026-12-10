"""MP4 encoding for live-plot snapshots."""
from __future__ import annotations

import imageio.v2 as imageio
from PIL import Image

from ..blueskysteercore.musr_steering_main import LivePlotConfig
from ..gui.video_export import write_mp4


def test_write_mp4_encodes_all_plot_frames(tmp_path):
    frames = []
    for index, color in enumerate(("red", "green", "blue")):
        path = tmp_path / f"frame_{index:03d}.png"
        Image.new("RGB", (32, 32), color=color).save(path)
        frames.append(str(path))

    output_path = tmp_path / "live_plot.mp4"
    write_mp4(frames, str(output_path), fps=2)

    assert output_path.is_file()
    with imageio.get_reader(output_path) as reader:
        assert reader.count_frames() == 3
        assert reader.get_data(2).shape == (32, 32, 3)


def test_video_path_enables_plot_capture():
    assert LivePlotConfig(plot_live=False, video_path="plot.mp4").enabled
