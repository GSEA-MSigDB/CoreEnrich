"""Phase progress events include timestamps, counts, and durations."""

from coreenrich import lea_io
from coreenrich.run_progress import open_phase, progress_tick, reset_run_progress


def test_phase_logs_timestamp_duration_and_counts(capsys):
    reset_run_progress()
    phase = open_phase("Cluster annotation", "2 clusters")
    progress_tick("Cluster_1", completed=1, total=2)
    progress_tick("Cluster_2", completed=2, total=2)
    phase.succeed()
    text = capsys.readouterr().err
    assert "phase start: Cluster annotation" in text
    assert "T" in text and text.strip().startswith("20")
    assert "Z " in text or "Z phase" in text
    assert "(1/2)" in text
    assert "(2/2)" in text
    assert "phase completed: Cluster annotation" in text
    assert "s)" in text
    reset_run_progress()


def test_log_timestamp_uses_utc(capsys, tmp_path):
    lea_io.clear_run_log()
    lea_io.begin_run_log(tmp_path)
    try:
        lea_io.log_timestamp("Model initialization")
        text = (tmp_path / lea_io.RUN_LOG_FILENAME).read_text(encoding="utf-8")
    finally:
        lea_io.clear_run_log()
    assert "Model initialization" in text
    assert "T" in text
    assert "Z " in text
