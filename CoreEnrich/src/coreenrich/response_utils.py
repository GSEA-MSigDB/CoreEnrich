"""Response parsing utilities extracted from runtime.py.

Provides helpers to extract model-visible text and to split reasoning/response
regions (including handling <think> and <redacted_thinking> tags and common
untagged heuristics).
"""

from __future__ import annotations

import html
import re
from typing import Any



def _closed_reasoning_hits(s: str) -> list[tuple[int, int, str]]:
    """(start, end, inner) for every well-formed redacted_thinking / think block, in order."""
    p_any = re.compile(
        r"<\s*(?:redacted_thinking|think)\b[^>]*>(.*?)</\s*(?:redacted_thinking|think)\s*>",
        re.DOTALL | re.IGNORECASE,
    )
    hits: list[tuple[int, int, str]] = []
    for m in p_any.finditer(s):
        hits.append((m.start(), m.end(), m.group(1)))
    return hits


def _heuristic_split_untagged_reasoning(
    text: str, limit_pos: int | None = None
) -> tuple[str, str]:
    orig = text or ""
    s = orig.strip()
    if not s:
        return "", ""

    lower = s.lower()
    planning_cues = (
        "the user wants",
        "i need to",
        "i should",
        "let me",
        "here's a thinking process",
        "thinking process",
        "reasoning:",
        "analysis plan",
    )
    has_cue = lower.startswith(planning_cues) or "thinking process" in lower
    if not has_cue:
        return "", orig.strip()

    if limit_pos is not None and limit_pos > 0:
        pre = orig[:limit_pos].strip()
        if pre:
            pre_lower = pre.lower()
            if pre_lower.startswith(planning_cues) or "thinking process" in pre_lower:
                return pre, orig[limit_pos:].strip()

    split_markers = [
        re.compile(r"(?im)^final(?:\s+answer)?\s*:\s*"),
        re.compile(r"(?im)^answer\s*:\s*"),
        re.compile(r"(?im)^response\s*:\s*"),
        re.compile(r"(?im)^analysis\s*:\s*"),
        re.compile(r"(?im)^#{1,3}\s*(?:final answer|answer|response|summary)\s*$"),
        re.compile(r"(?im)^[A-Za-z0-9_.-]+\s+Summary:\s*$"),
    ]

    split_pos: int | None = None
    split_match_end: int | None = None
    for pat in split_markers:
        m = pat.search(orig)
        if not m:
            continue
        if limit_pos is not None and m.start() >= limit_pos:
            continue
        if split_pos is None or m.start() < split_pos:
            split_pos = m.start()
            split_match_end = m.end()

    if split_pos is not None and split_match_end is not None:
        reasoning = orig[:split_pos].strip()
        marker_line = orig[split_pos:split_match_end]
        if ":" in marker_line:
            response = orig[split_match_end:].strip()
        else:
            response = orig[split_pos:].strip()
        return reasoning, response

    paras = s.split("\n\n", 1)
    if len(paras) == 2:
        first_lower = paras[0].strip().lower()
        if first_lower.startswith(planning_cues) or "thinking process" in first_lower:
            return paras[0].strip(), paras[1].strip()

    return "", orig.strip()


def process_model_response(raw_text: str) -> dict:
    """Processes raw model output to extract reasoning and main response."""
    if not raw_text:
        return {"reasoning": "", "response": ""}

    raw_text = html.unescape(str(raw_text))

    red_open = re.compile(r"<\s*redacted_thinking\b[^>]*>", re.IGNORECASE)
    red_close = re.compile(r"<\s*/\s*redacted_thinking\b[^>]*>", re.IGNORECASE)
    t_open = re.compile(r"<\s*think\b[^>]*>", re.IGNORECASE)
    t_close = re.compile(r"<\s*/\s*think\b[^>]*>", re.IGNORECASE)
    red_ok = re.compile(
        r"<\s*redacted_thinking\b[^>]*>.*?</\s*redacted_thinking\b[^>]*>",
        re.DOTALL | re.IGNORECASE,
    )
    think_ok = re.compile(
        r"<\s*think\b[^>]*>.*?</\s*think\b[^>]*>", re.DOTALL | re.IGNORECASE
    )
    hits = _closed_reasoning_hits(raw_text)
    parts_with_pos: list[tuple[int, str]] = []
    for start, end, inner in hits:
        t = inner.strip()
        if t:
            parts_with_pos.append((start, t))

    response_body = red_ok.sub("", raw_text)
    response_body = think_ok.sub("", response_body)

    unclosed: list[tuple[int, str]] = []
    for o_re, c_re in ((red_open, red_close), (t_open, t_close)):
        last = None
        for m in o_re.finditer(raw_text):
            last = m
        if last is not None and not c_re.search(raw_text, last.end()):
            t = raw_text[last.end() :].strip()
            if t:
                unclosed.append((last.start(), t))
    if unclosed:
        start, trail = max(unclosed, key=lambda p: p[0])
        parts_with_pos.append((start, trail))
        # Cut at the unclosed tag itself. Searching for the inner text can
        # match an earlier copy of the same words and delete the answer.
        cut_at = None
        for o_re, c_re in ((red_open, red_close), (t_open, t_close)):
            last = None
            for match in o_re.finditer(response_body):
                last = match
            if last is not None and not c_re.search(response_body, last.end()):
                if cut_at is None or last.start() < cut_at:
                    cut_at = last.start()
        if cut_at is not None:
            response_body = response_body[:cut_at]

    parts_with_pos.sort(key=lambda p: p[0])
    reasoning = (
        "\n\n".join([p for _, p in parts_with_pos]).strip() if parts_with_pos else ""
    )
    cleaned_response = response_body.strip()

    earliest_tag_start = parts_with_pos[0][0] if parts_with_pos else None
    guessed_reasoning, _ = _heuristic_split_untagged_reasoning(
        raw_text, limit_pos=earliest_tag_start
    )
    if guessed_reasoning:
        gr = guessed_reasoning.strip()
        existing_blob = "\n\n".join([p for _, p in parts_with_pos])
        if gr and gr not in existing_blob:
            gidx = raw_text.find(gr)
            if gidx == -1:
                gidx = 0
            if parts_with_pos and gidx < parts_with_pos[0][0]:
                parts_with_pos.insert(0, (gidx, gr))
            else:
                parts_with_pos.append((gidx, gr))
            if cleaned_response.startswith(gr):
                cleaned_response = cleaned_response[len(gr) :].strip()
            elif gr in cleaned_response:
                cleaned_response = cleaned_response.replace(gr, "", 1).strip()
            parts_with_pos.sort(key=lambda p: p[0])
            reasoning = "\n\n".join([p for _, p in parts_with_pos]).strip()

    return {
        "reasoning": reasoning,
        "response": cleaned_response,
    }


def _coerce_content_to_text(content_obj) -> str:
    if content_obj is None:
        return ""
    if isinstance(content_obj, str):
        return content_obj
    if isinstance(content_obj, list):
        chunks: list[str] = []
        for item in content_obj:
            if isinstance(item, str):
                if item.strip():
                    chunks.append(item)
                continue
            if isinstance(item, dict):
                txt = item.get("text") or item.get("content") or ""
                if txt:
                    chunks.append(str(txt))
                continue
            txt = getattr(item, "text", None) or getattr(item, "content", None)
            if txt:
                chunks.append(str(txt))
        return "\n".join(chunks).strip()
    return str(content_obj)


def _collect_reasoning_strings(msg_obj) -> list[str]:
    out: list[str] = []
    for attr in ("reasoning", "reasoning_content", "encrypted_reasoning_content"):
        alt = getattr(msg_obj, attr, None)
        if alt:
            out.append(str(alt))

    content_obj = getattr(msg_obj, "content", None)
    if isinstance(content_obj, list):
        for item in content_obj:
            if isinstance(item, dict):
                t = str(item.get("type", "")).lower()
                if "reason" in t or "think" in t:
                    txt = item.get("text") or item.get("content") or ""
                    if txt:
                        out.append(str(txt))
                continue
            t = str(getattr(item, "type", "")).lower()
            if "reason" in t or "think" in t:
                txt = getattr(item, "text", None) or getattr(item, "content", None)
                if txt:
                    out.append(str(txt))

    return [x.strip() for x in out if str(x).strip()]


def extract_response_text(response_obj: Any, is_llamacpp: bool) -> str:
    """Extract raw response text from either llama.cpp or OpenAI response object."""
    if isinstance(response_obj, dict):
        choices = response_obj.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return ""
        message = choices[0].get("message") or {}
        if not isinstance(message, dict):
            return ""
        text = _coerce_content_to_text(message.get("content"))
        reasoning = "\n\n".join(
            str(message.get(key)).strip()
            for key in ("reasoning", "reasoning_content")
            if message.get(key)
        ).strip()
        if reasoning:
            return f"<think>{reasoning}</think>\n{text}" if text else (
                f"<think>{reasoning}</think>"
            )
        return text
    if is_llamacpp:
        return response_obj.choices[0].message.content or ""

    msg = response_obj.choices[0].message
    text = _coerce_content_to_text(getattr(msg, "content", None))
    reasoning_parts = _collect_reasoning_strings(msg)

    if reasoning_parts:
        reasoning_blob = "\n\n".join(reasoning_parts).strip()
        if text:
            return f"<think>{reasoning_blob}</think>\n{text}"
        return f"<think>{reasoning_blob}</think>"
    return text or ""


def extract_finish_reason(response_obj) -> str:
    """Return provider finish_reason when present (``stop``, ``length``, ...)."""
    if response_obj is None:
        return ""
    if isinstance(response_obj, dict):
        choices = response_obj.get("choices") or []
        if choices:
            first = choices[0]
            if isinstance(first, dict):
                return str(first.get("finish_reason") or "")
        return str(response_obj.get("finish_reason") or "")
    choices = getattr(response_obj, "choices", None) or []
    if choices:
        first = choices[0]
        if isinstance(first, dict):
            return str(first.get("finish_reason") or "")
        return str(getattr(first, "finish_reason", "") or "")
    return ""


def extract_refusal(response_obj) -> str:
    """Return an explicit provider refusal message when present."""
    if response_obj is None:
        return ""
    choices = (
        response_obj.get("choices") or []
        if isinstance(response_obj, dict)
        else getattr(response_obj, "choices", None) or []
    )
    if not choices:
        return ""
    first = choices[0]
    message = (
        first.get("message") or {}
        if isinstance(first, dict)
        else getattr(first, "message", None)
    )
    if isinstance(message, dict):
        refusal = message.get("refusal")
    else:
        refusal = getattr(message, "refusal", None)
    return _coerce_content_to_text(refusal).strip()


def extract_usage(response_obj) -> dict:
    """Return normalized provider token usage when it is available."""
    if response_obj is None:
        return {}
    usage = (
        response_obj.get("usage")
        if isinstance(response_obj, dict)
        else getattr(response_obj, "usage", None)
    )
    if usage is None:
        return {}
    if isinstance(usage, dict):
        raw = dict(usage)
    elif callable(getattr(usage, "model_dump", None)):
        raw = dict(usage.model_dump())
    else:
        raw = {
            name: getattr(usage, name)
            for name in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "input_tokens",
                "output_tokens",
            )
            if getattr(usage, name, None) is not None
        }
    normalized = {
        "prompt_tokens": raw.get("prompt_tokens", raw.get("input_tokens")),
        "completion_tokens": raw.get(
            "completion_tokens", raw.get("output_tokens")
        ),
        "total_tokens": raw.get("total_tokens"),
    }
    result: dict[str, int] = {}
    for key, value in normalized.items():
        if value is None:
            continue
        try:
            result[key] = int(value)
        except (TypeError, ValueError):
            continue
    if "total_tokens" not in result and (
        "prompt_tokens" in result or "completion_tokens" in result
    ):
        result["total_tokens"] = result.get("prompt_tokens", 0) + result.get(
            "completion_tokens", 0
        )
    return result


_INCOMPLETE_REASONS = frozenset(
    {
        "length",
        "max_tokens",
        "length_capped",
        "content_filter",
        "error",
        "abort",
        "cancelled",
        "empty",
    }
)
_LENGTH_REASONS = frozenset({"length", "max_tokens", "length_capped"})


def is_length_truncated(response_obj) -> bool:
    """True when generation stopped on the output token budget."""
    return extract_finish_reason(response_obj).strip().lower() in _LENGTH_REASONS


def mark_completion(processed: dict, response_obj) -> dict:
    """Stamp finish_reason, refusal, and incomplete onto a parsed response.

    Incomplete only for empty visible text, refusals, or explicit failure
    reasons (``length``, ``error``, …). llama-cpp-python reports ``stop`` or
    ``length`` on the last stream chunk; a missing reason is not treated as
    truncation.
    """
    finish_reason = extract_finish_reason(response_obj)
    refusal = extract_refusal(response_obj)
    processed["finish_reason"] = finish_reason or "missing"
    if refusal:
        processed["refusal"] = refusal
    if (
        refusal
        or finish_reason.strip().lower() in _INCOMPLETE_REASONS
        or not str(processed.get("response") or "").strip()
    ):
        processed["incomplete"] = True
    else:
        processed.pop("incomplete", None)
    return processed


def extract_summary_from_response(response_text: str, cluster_key: str) -> str:
    """Drop a leading "<cluster> Summary:" label from a summary response."""
    summary_prefix_pattern = rf"^{re.escape(cluster_key)}\s*Summary:\s*"
    return re.sub(
        summary_prefix_pattern, "", response_text, flags=re.IGNORECASE
    ).strip()


def extract_proposed_name(response_text: str) -> tuple[str, str]:
    """Split a trailing "Proposed Name:" line from an annotation summary.

    Returns ``(summary, proposed_name)``. ``proposed_name`` is empty when the
    response has no such line.
    """
    proposed_name = ""
    summary = response_text

    proposed_name_match = re.search(
        r"Proposed Name:\s*(.*)", response_text, re.IGNORECASE | re.DOTALL
    )
    if proposed_name_match:
        proposed_name = proposed_name_match.group(1).strip()
        summary = re.sub(
            r"Proposed Name:\s*.*", "", summary, flags=re.IGNORECASE | re.DOTALL
        ).strip()

    return summary, proposed_name
