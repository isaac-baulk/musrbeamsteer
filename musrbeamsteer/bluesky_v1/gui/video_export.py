"""MP4 writing for captured live-plot frames."""
from __future__ import annotations

from collections.abc import Sequence


def write_mp4(
    frame_paths: Sequence[str],
    output_path: str,
    *,
    fps: int = 4,
) -> None:
    """Encode ordered PNG frames into an MP4 file."""
    if not frame_paths:
        raise ValueError("At least one plot frame is required to create a video.")
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError("fps must be a positive integer.")

    import imageio.v2 as imageio

    with imageio.get_writer(output_path, fps=fps, codec="libx264") as writer:
        for frame_path in frame_paths:
            writer.append_data(imageio.imread(frame_path))
