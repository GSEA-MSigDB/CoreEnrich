"""Hard ceilings for untrusted archives, XML, gzip, tables, and LLM calls."""

from __future__ import annotations

import gzip
import io
import operator
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ZIP_MAX_MEMBERS = 10_000
ZIP_MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
ZIP_MAX_RATIO = 100.0
ZIP_MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
GSEA_DISCOVERY_MAX_FILES = 10_000
GSEA_DISCOVERY_MAX_DEPTH = 64

XML_MAX_BYTES = 64 * 1024 * 1024
XML_MAX_ELEMENTS = 500_000
XML_MAX_DEPTH = 64

GZIP_MAX_OUTPUT_BYTES = 256 * 1024 * 1024

GMT_MAX_BYTES = 32 * 1024 * 1024
GMT_MAX_SETS = 5_000
GMT_MAX_MEMBERS_PER_SET = 10_000

GCT_MAX_BYTES = 256 * 1024 * 1024
GCT_MAX_ROWS = 50_000
GCT_MAX_COLS = 2_000
RNK_MAX_BYTES = 256 * 1024 * 1024
RNK_MAX_ROWS = 5_000_000

CLUSTER_MAX_HARD = 200
SENTENCE_SIM_MAX = 2_000
MATRIX_MAX_CELLS = 20_000_000
DIR_HASH_MAX_FILES = 10_000
DIR_HASH_MAX_BYTES = 512 * 1024 * 1024
DIR_HASH_MAX_DEPTH = 16
LERA_MIN_GCT_COVERAGE = 0.5
HUMANNET_MAX_EDGES = 2_000_000
HUMANNET_MAX_BYTES = 512 * 1024 * 1024

LLM_MAX_CALLS = 200
LLM_MAX_RUNTIME_SEC = 6 * 3600
LLM_MAX_TOTAL_TOKENS = 2_000_000
CANCEL_REQUEST_FILENAME = ".cancel-requested"

_CHUNK = 1024 * 1024
_ACTIVE_BUDGET: "RunBudget | None" = None


class ResourceLimitError(ValueError):
    """Raised when an input or run exceeds a configured resource ceiling."""


def checked_product(
    *dimensions: int,
    limit: int | None = None,
    label: str = "Matrix",
) -> int:
    """Return a dimension product after enforcing a dense-allocation ceiling."""
    try:
        parsed = [operator.index(value) for value in dimensions]
        parsed_limit = operator.index(MATRIX_MAX_CELLS if limit is None else limit)
    except TypeError as exc:
        raise ResourceLimitError(
            f"{label} dimensions and limit must be integers."
        ) from exc
    if not parsed:
        raise ResourceLimitError(f"{label} must have at least one dimension.")
    if any(value < 0 for value in parsed):
        raise ResourceLimitError(f"{label} dimensions must not be negative.")
    if parsed_limit < 1:
        raise ResourceLimitError(f"{label} cell limit must be positive.")

    product = 1
    for value in parsed:
        product *= value
    if product > parsed_limit:
        shape = " x ".join(f"{value:,}" for value in parsed)
        raise ResourceLimitError(
            f"{label} would materialize {product:,} cells ({shape}); maximum is "
            f"{parsed_limit:,}. Reduce the input dimensions."
        )
    return product


@dataclass
class RunBudget:
    max_calls: int = LLM_MAX_CALLS
    max_runtime_sec: float = LLM_MAX_RUNTIME_SEC
    max_total_tokens: int = LLM_MAX_TOTAL_TOKENS
    calls: int = 0
    total_tokens: int = 0
    elapsed_before_sec: float = 0.0
    started_at: float = field(default_factory=time.monotonic)
    cancel_path: Path | None = None
    on_change: Callable[["RunBudget"], None] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def elapsed_runtime_sec(self) -> float:
        return self.elapsed_before_sec + (time.monotonic() - self.started_at)

    def _notify(self) -> None:
        if self.on_change is not None:
            self.on_change(self)

    def _check_state(self) -> None:
        if self.cancel_path is not None and self.cancel_path.is_file():
            raise ResourceLimitError("Run cancellation was requested by the user.")
        if self.elapsed_runtime_sec > self.max_runtime_sec:
            raise ResourceLimitError(
                f"Run exceeded the {self.max_runtime_sec:.0f}s deadline."
            )

    def check_token_capacity(self, requested_tokens: int) -> None:
        self._check_state()
        requested = max(0, int(requested_tokens))
        if self.total_tokens + requested > self.max_total_tokens:
            raise ResourceLimitError(
                "The next model request could exceed the cumulative "
                f"{self.max_total_tokens} token budget."
            )

    @property
    def remaining_calls(self) -> int:
        return max(0, int(self.max_calls) - int(self.calls))

    def check_stage_capacity(self, stage: str, required_calls: int) -> None:
        """Require capacity for one already-materialized inference stage."""
        self._check_state()
        required = max(0, int(required_calls))
        remaining = self.remaining_calls
        if required > remaining:
            raise ResourceLimitError(
                f"Stage {stage!r} requires {required} model calls, but only "
                f"{remaining} calls remain."
            )

    def consume(self) -> None:
        self._check_state()
        if self.calls >= self.max_calls:
            raise ResourceLimitError(
                f"Run exceeded the maximum of {self.max_calls} model calls."
            )
        self.calls += 1
        self._notify()

    def record_usage(self, usage: dict | None) -> None:
        if not isinstance(usage, dict):
            return
        try:
            tokens = max(0, int(usage.get("total_tokens") or 0))
        except (TypeError, ValueError):
            tokens = 0
        self.total_tokens += tokens
        self._notify()
        if self.total_tokens > self.max_total_tokens:
            raise ResourceLimitError(
                f"Run exceeded the cumulative {self.max_total_tokens} token budget."
            )


def attach_run_budget(params=None, **kwargs) -> RunBudget:
    global _ACTIVE_BUDGET
    budget = RunBudget(**kwargs) if kwargs else RunBudget()
    _ACTIVE_BUDGET = budget
    if params is not None:
        params.run_budget = budget
    return budget


def clear_run_budget() -> None:
    global _ACTIVE_BUDGET
    _ACTIVE_BUDGET = None


def consume_llm_call() -> None:
    if _ACTIVE_BUDGET is not None:
        _ACTIVE_BUDGET.consume()


def check_run_budget() -> None:
    """Check cancellation and elapsed runtime without consuming an LLM call."""
    if _ACTIVE_BUDGET is not None:
        _ACTIVE_BUDGET._check_state()


def run_cancellation_event() -> threading.Event | None:
    """Event that is set when the active run's cancel file appears.

    Download code watches this event. ``check_run_budget`` only runs at model
    calls, so a multi-gigabyte download would otherwise ignore Stop until the
    process is killed.
    """
    budget = _ACTIVE_BUDGET
    if budget is None or budget.cancel_path is None:
        return None
    event = threading.Event()
    path = budget.cancel_path

    def _watch() -> None:
        while not event.wait(0.2):
            try:
                if path.is_file():
                    event.set()
                    return
            except OSError:
                return

    threading.Thread(target=_watch, name="run-cancel", daemon=True).start()
    return event


def ensure_llm_token_capacity(requested_tokens: int) -> None:
    if _ACTIVE_BUDGET is not None:
        _ACTIVE_BUDGET.check_token_capacity(requested_tokens)


def ensure_stage_call_capacity(stage: str, required_calls: int) -> None:
    """Check only the next stage after its pending jobs are materialized."""
    if _ACTIVE_BUDGET is not None:
        _ACTIVE_BUDGET.check_stage_capacity(stage, required_calls)


def record_llm_usage(usage: dict | None) -> None:
    if _ACTIVE_BUDGET is not None:
        _ACTIVE_BUDGET.record_usage(usage)


def clamp_cluster_max(value) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ResourceLimitError("cluster_max must be an integer.") from exc
    if parsed < 1:
        return 1
    return min(parsed, CLUSTER_MAX_HARD)


class BoundedTreeBuilder(ET.TreeBuilder):
    def __init__(self, *, max_depth: int = XML_MAX_DEPTH, max_elements: int = XML_MAX_ELEMENTS):
        super().__init__()
        self._depth = 0
        self._elements = 0
        self._max_depth = int(max_depth)
        self._max_elements = int(max_elements)

    def start(self, tag, attrs):
        self._depth += 1
        self._elements += 1
        if self._depth > self._max_depth:
            raise ResourceLimitError(
                f"XML exceeds maximum nesting depth ({self._max_depth})."
            )
        if self._elements > self._max_elements:
            raise ResourceLimitError(
                f"XML exceeds maximum element count ({self._max_elements})."
            )
        return super().start(tag, attrs)

    def end(self, tag):
        elem = super().end(tag)
        self._depth = max(0, self._depth - 1)
        return elem


def parse_xml_tree(
    source,
    *,
    max_bytes: int = XML_MAX_BYTES,
    max_depth: int = XML_MAX_DEPTH,
    max_elements: int = XML_MAX_ELEMENTS,
) -> ET.ElementTree:
    if hasattr(source, "read"):
        data = source.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ResourceLimitError(
                f"XML exceeds the {max_bytes} byte size limit."
            )
        source = io.BytesIO(data)
    else:
        path = Path(source)
        if path.stat().st_size > max_bytes:
            raise ResourceLimitError(
                f"XML file {path} exceeds the {max_bytes} byte size limit."
            )
    parser = ET.XMLParser(
        target=BoundedTreeBuilder(max_depth=max_depth, max_elements=max_elements)
    )
    return ET.parse(source, parser=parser)


def _zip_member_ratio(info: zipfile.ZipInfo) -> float:
    if info.is_dir() or info.filename.endswith("/"):
        return 0.0
    compressed = int(info.compress_size or 0)
    uncompressed = int(info.file_size or 0)
    if compressed <= 0:
        return 0.0
    return uncompressed / compressed


def enforce_zip_limits(
    zip_path: str | Path,
    *,
    max_archive_bytes: int = ZIP_MAX_ARCHIVE_BYTES,
    max_members: int = ZIP_MAX_MEMBERS,
    max_uncompressed: int = ZIP_MAX_UNCOMPRESSED_BYTES,
    max_ratio: float = ZIP_MAX_RATIO,
    max_depth: int = GSEA_DISCOVERY_MAX_DEPTH,
) -> zipfile.ZipFile:
    path = Path(zip_path)
    if path.stat().st_size > max_archive_bytes:
        raise ResourceLimitError(
            f"ZIP archive exceeds the {max_archive_bytes} byte size limit."
        )
    try:
        zf = zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as exc:
        raise OSError(f"Not a valid ZIP file: {path}") from exc
    try:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise ResourceLimitError(
                f"ZIP has {len(infos)} members; maximum is {max_members}."
            )
        total = 0
        for info in infos:
            depth = len(
                [
                    part
                    for part in info.filename.replace("\\", "/").split("/")
                    if part and part != "."
                ]
            )
            if depth > max_depth:
                raise ResourceLimitError(
                    f"ZIP member {info.filename!r} has depth {depth}; "
                    f"maximum is {max_depth}."
                )
            if info.is_dir() or info.filename.endswith("/"):
                continue
            ratio = _zip_member_ratio(info)
            if ratio > max_ratio:
                raise ResourceLimitError(
                    f"ZIP member {info.filename!r} compression ratio "
                    f"{ratio:.1f} exceeds {max_ratio}."
                )
            total += int(info.file_size or 0)
            if total > max_uncompressed:
                raise ResourceLimitError(
                    f"ZIP uncompressed size exceeds the {max_uncompressed} byte limit."
                )
    except Exception:
        zf.close()
        raise
    return zf


def extract_zip_limited(
    zip_path: str | Path,
    dest_dir: str | Path,
    *,
    is_unsafe_member,
    max_archive_bytes: int = ZIP_MAX_ARCHIVE_BYTES,
    max_members: int = ZIP_MAX_MEMBERS,
    max_uncompressed: int = ZIP_MAX_UNCOMPRESSED_BYTES,
    max_ratio: float = ZIP_MAX_RATIO,
    max_depth: int = GSEA_DISCOVERY_MAX_DEPTH,
) -> Path:
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    written_total = 0
    with enforce_zip_limits(
        zip_path,
        max_archive_bytes=max_archive_bytes,
        max_members=max_members,
        max_uncompressed=max_uncompressed,
        max_ratio=max_ratio,
        max_depth=max_depth,
    ) as zf:
        for info in zf.infolist():
            if is_unsafe_member(info.filename):
                raise OSError(
                    f"Refusing to extract unsafe ZIP member: {info.filename!r}"
                )
            target = (dest / info.filename.replace("\\", "/")).resolve()
            try:
                target.relative_to(dest)
            except ValueError as exc:
                raise OSError(
                    f"Refusing to extract ZIP member outside destination: {info.filename!r}"
                ) from exc
            if info.is_dir() or info.filename.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            remaining = max_uncompressed - written_total
            wrote = 0
            with zf.open(info) as src, open(target, "wb") as out:
                while True:
                    chunk = src.read(_CHUNK)
                    if not chunk:
                        break
                    wrote += len(chunk)
                    if wrote > remaining:
                        out.close()
                        target.unlink(missing_ok=True)
                        raise ResourceLimitError(
                            f"ZIP expanded size exceeds the {max_uncompressed} byte limit."
                        )
                    out.write(chunk)
            written_total += wrote
    return dest


def read_zip_member_limited(
    zip_path: str | Path,
    member: str,
    *,
    max_bytes: int = XML_MAX_BYTES,
) -> bytes:
    with zipfile.ZipFile(zip_path, "r") as zf:
        info = zf.getinfo(member)
        if int(info.file_size or 0) > max_bytes:
            raise ResourceLimitError(
                f"ZIP member {member!r} exceeds the {max_bytes} byte size limit."
            )
        buf = bytearray()
        with zf.open(info) as handle:
            while True:
                chunk = handle.read(_CHUNK)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise ResourceLimitError(
                        f"ZIP member {member!r} exceeds the {max_bytes} byte size limit."
                    )
        return bytes(buf)


def decompress_gzip_limited(
    gz_path: str | Path,
    dest_path: str | Path,
    *,
    max_bytes: int = GZIP_MAX_OUTPUT_BYTES,
) -> int:
    dest = Path(dest_path)
    written = 0
    try:
        with gzip.open(gz_path, "rb") as src, open(dest, "wb") as out:
            while True:
                chunk = src.read(_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise ResourceLimitError(
                        f"gzip output exceeds the {max_bytes} byte size limit."
                    )
                out.write(chunk)
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    return written


def enforce_file_size(path: str | Path, max_bytes: int, label: str) -> None:
    size = Path(path).stat().st_size
    if size > max_bytes:
        raise ResourceLimitError(
            f"{label} exceeds the {max_bytes} byte size limit ({size} bytes)."
        )
