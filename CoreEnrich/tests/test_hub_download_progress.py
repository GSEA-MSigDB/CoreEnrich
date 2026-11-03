from types import SimpleNamespace

from coreenrich.lea_gui import HubDownloadProgress


def _bar(events, **kwargs):
    class _QtBar(HubDownloadProgress):
        def __init__(self, **bar_kwargs):
            super().__init__(
                on_progress=lambda *args: events.append(args),
                **kwargs,
                **bar_kwargs,
            )

    return _QtBar


def test_xet_detects_custom_bar_as_aggregated_tqdm_class():
    events = []
    cls = _bar(events, authoritative_size=1000)
    assert callable(getattr(cls, "update_transfer", None))


def test_xet_transfer_bytes_move_the_bar_before_reconstruction():
    events = []
    bar = HubDownloadProgress(
        on_progress=lambda *args: events.append(args),
        authoritative_size=2_000_000,
        total=2_000_000,
        desc="file.gguf",
        unit="B",
        unit_scale=True,
        position=1,
        bar_format="{l_bar}{bar}|",
        leave=True,
    )
    assert events[-1][:2] == (0, 2_000_000)

    bar.update_transfer(250_000)
    overall_done, overall_total, part_done, part_total, phase = events[-1]
    assert overall_done == 250_000
    assert overall_total == 2_000_000
    assert part_done == 250_000
    assert part_total == 2_000_000
    assert phase == "Downloading"

    bar.update(80_000)
    overall_done, _, part_done, _, _ = events[-1]
    assert overall_done == 250_000
    assert part_done == 250_000


def test_http_chunk_update_and_transfer_do_not_double_count():
    events = []
    bar = HubDownloadProgress(
        on_progress=lambda *args: events.append(args),
        authoritative_size=1000,
        total=1000,
    )
    bar.update(400)
    bar.update_transfer(400)
    overall_done, overall_total, part_done, _, _ = events[-1]
    assert overall_done == 400
    assert overall_total == 1000
    assert part_done == 400


def test_first_transfer_after_init_is_not_throttled():
    events = []
    bar = HubDownloadProgress(
        on_progress=lambda *args: events.append(args),
        authoritative_size=1000,
        total=1000,
    )
    assert events[-1][0] == 0
    bar.update_transfer(64)
    assert events[-1][0] == 64


def test_http_retry_rollback_clamps_at_zero():
    events = []
    bar = HubDownloadProgress(
        on_progress=lambda *args: events.append(args),
        total=100,
    )
    bar.update(40)
    bar.update_transfer(40)
    bar.update(-40)
    bar.update_transfer(-40)
    assert bar.n == 0
    assert events[-1][0] == 0
    bar.update(-10)
    bar.update_transfer(-10)
    assert bar.n == 0
    assert events[-1][0] == 0


def test_tqdm_none_deltas_match_huggingface_helpers():
    events = []
    bar = HubDownloadProgress(
        on_progress=lambda *args: events.append(args),
        total=10,
    )
    bar.update(None)
    assert bar.n == 1
    bar.update_transfer(None)
    assert events[-1][0] == 1


def test_controlled_bar_keeps_network_bytes_when_reconstruction_lags():
    from coreenrich.model_download import _TransferSession, _controlled_tqdm

    events = []
    seen: list[int] = []
    session = _TransferSession(
        cancel_event=None,
        stall_seconds=30,
        on_log=lambda *_args: None,
        on_progress=lambda done, _total: seen.append(done),
    )

    class _QtBar(HubDownloadProgress):
        def __init__(self, **kwargs):
            super().__init__(
                on_progress=lambda *args: events.append(args),
                authoritative_size=1_000,
                **kwargs,
            )

    bar = _controlled_tqdm(_QtBar, session)(total=1_000)
    bar.update_transfer(400)
    bar.update(50)
    assert events[-1][0] == 400
    assert session.done == 400
    assert seen[-1] == 400


def test_xet_reporter_routes_transfer_through_custom_class():
    from huggingface_hub.utils._xet_progress_reporting import (
        XetDownloadProgressReporter,
    )

    events = []
    file_size = 5_000_000

    class _QtBar(HubDownloadProgress):
        def __init__(self, **kwargs):
            super().__init__(
                on_progress=lambda *args: events.append(args),
                authoritative_size=file_size,
                **kwargs,
            )

    report = SimpleNamespace(
        total_bytes_completed=0,
        total_transfer_bytes_completed=0,
        total_bytes=file_size,
        total_bytes_completion_rate=None,
        total_transfer_bytes_completion_rate=1_000_000.0,
    )
    with XetDownloadProgressReporter(
        reconstruction_desc="file.gguf: reconstructing file",
        transfer_desc="file.gguf: downloading bytes",
        total=file_size,
        log_level=20,
        name="huggingface_hub.xet_get",
        tqdm_class=_QtBar,
    ) as reporter:
        assert reporter.transfer_bar is reporter.reconstruction_bar
        report.total_transfer_bytes_completed = 1_250_000
        reporter.update_progress(report, None)
        overall_done, overall_total, part_done, _, phase = events[-1]
        assert overall_done == 1_250_000
        assert overall_total == file_size
        assert part_done == 1_250_000
        assert phase == "Downloading"

        report.total_bytes_completed = 400_000
        reporter.update_progress(report, None)
        overall_done, _, part_done, _, _ = events[-1]
        assert overall_done == 1_250_000
        assert part_done == 1_250_000

        report.total_bytes_completed = file_size
        report.total_transfer_bytes_completed = 1_300_000
        reporter.update_progress(report, None)
        overall_done, overall_total, part_done, _, _ = events[-1]
        assert overall_done == file_size
        assert overall_total == file_size
        assert part_done == file_size
