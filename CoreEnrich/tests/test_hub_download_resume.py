"""The installed Hub client does not keep a stable partial download."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from coreenrich.model_download import (
    DOWNLOAD_AGAIN_LABEL,
    DownloadCancelled,
    DownloadStalled,
    _RESTART_NOTE,
    user_message_for_error,
)


PAYLOAD = b"gguf-weights-for-resume-check"
REVISION = "a" * 40
ETAG = "b" * 64
REPO_ID = "owner/model"
FILENAME = "model.gguf"


class _HubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *_args: object) -> None:
        return

    def do_HEAD(self) -> None:  # noqa: N802
        self._send_meta(include_body=False)

    def do_GET(self) -> None:  # noqa: N802
        if not self.path.startswith(f"/{REPO_ID}/resolve/{REVISION}/"):
            self.send_error(404)
            return
        server = self.server
        assert isinstance(server, _HubServer)
        server.ranges.append(self.headers.get("Range"))
        if server.fail_gets > 0:
            server.fail_gets -= 1
            body = b"short"
            self._send_meta(include_body=True, body=body, size=len(body))
            return
        self._send_meta(include_body=True, body=PAYLOAD, size=len(PAYLOAD))

    def _send_meta(self, *, include_body: bool, body: bytes = b"", size: int | None = None) -> None:
        length = len(PAYLOAD) if size is None else size
        self.send_response(200)
        self.send_header("X-Repo-Commit", REVISION)
        self.send_header("ETag", f'"{ETAG}"')
        self.send_header("X-Linked-Etag", f'"{ETAG}"')
        self.send_header("X-Linked-Size", str(len(PAYLOAD)))
        self.send_header("Content-Length", str(length if include_body else len(PAYLOAD)))
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        if include_body:
            self.wfile.write(body)


class _HubServer(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _HubHandler)
        self.fail_gets = 0
        self.ranges: list[str | None] = []


@pytest.fixture()
def local_hub(monkeypatch: pytest.MonkeyPatch):
    server = _HubServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    yield server, endpoint
    server.shutdown()
    server.server_close()


def test_download_messages_do_not_promise_a_kept_partial():
    assert "resumed" not in user_message_for_error(DownloadCancelled("stop")).lower()
    assert "kept" not in user_message_for_error(DownloadStalled("stall")).lower()
    assert _RESTART_NOTE in user_message_for_error(DownloadCancelled("stop"))
    assert DOWNLOAD_AGAIN_LABEL == "Download again"
    assert "Resume" not in DOWNLOAD_AGAIN_LABEL


def test_hf_hub_download_does_not_continue_a_stable_partial(
    local_hub: tuple[_HubServer, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    version = tuple(int(part) for part in huggingface_hub.__version__.split(".")[:2])
    if version < (2, 4):
        pytest.skip(f"huggingface_hub {huggingface_hub.__version__} is older than 2.4")

    server, endpoint = local_hub
    server.fail_gets = 1
    monkeypatch.setenv("HF_HUB_ENABLE_HF_TRANSFER", "0")
    cache = tmp_path / "cache"

    with pytest.raises(Exception):
        huggingface_hub.hf_hub_download(
            repo_id=REPO_ID,
            filename=FILENAME,
            revision=REVISION,
            cache_dir=str(cache),
            endpoint=endpoint,
            token=False,
        )

    incompletes = list(cache.rglob("*.incomplete"))
    assert incompletes == []
    assert not (cache / "blobs").exists() or not any(
        path.name == f"{ETAG}.incomplete" for path in cache.rglob("*")
    )

    server.ranges.clear()
    server.fail_gets = 0
    downloaded = huggingface_hub.hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        revision=REVISION,
        cache_dir=str(cache),
        endpoint=endpoint,
        token=False,
    )
    assert Path(downloaded).read_bytes() == PAYLOAD
    assert server.ranges
    assert server.ranges[0] is None
