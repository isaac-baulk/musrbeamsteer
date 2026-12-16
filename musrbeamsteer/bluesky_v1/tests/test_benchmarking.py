"""Shared output filename construction for benchmark artifacts."""

from ..blueskysteercore import benchmarking


def test_output_path_uses_shared_basename_and_role_suffix(tmp_path, monkeypatch):
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(benchmarking, "OUTPUT_DIR", output_dir)

    assert benchmarking.output_path("beam_test", "video", ".mp4") == (
        output_dir / "beam_test_video.mp4"
    )
    assert benchmarking.output_path("beam_test", "console", ".log") == (
        output_dir / "beam_test_console.log"
    )
    assert output_dir.is_dir()
