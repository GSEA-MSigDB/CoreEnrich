from coreenrich import lea_io


def test_begin_run_log_captures_diag_and_transcript(tmp_path):
    lea_io.clear_run_log()
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    log_path = lea_io.begin_run_log(output_dir)

    assert log_path == output_dir / lea_io.RUN_LOG_FILENAME
    lea_io.diag("diagnostic line")
    lea_io.transcript("model line")

    text = log_path.read_text(encoding="utf-8")
    assert "CoreEnrich run log" in text
    assert "diagnostic line" in text
    assert "model line" in text
    lea_io.clear_run_log()


def test_log_timestamp_writes_to_run_log(tmp_path):
    lea_io.clear_run_log()
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    log_path = lea_io.begin_run_log(output_dir)

    lea_io.log_timestamp("LERA main function.")

    text = log_path.read_text(encoding="utf-8")
    assert "LERA main function." in text
    lea_io.clear_run_log()
