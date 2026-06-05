"""Centralized sampling and backend compatibility policy for llama.cpp runtime paths."""

from __future__ import annotations


def _bounded_float(value, low: float | None = None, high: float | None = None):
    """Parse ``value`` as float and enforce optional inclusive bounds."""
    try:
        out = float(value)
    except Exception:
        return None
    if low is not None and out < low:
        return None
    if high is not None and out > high:
        return None
    return out


def get_bounded_temperature(
    model: str,
    temp: float | None = None,
    raw: dict | None = None,
) -> float:
    """Return validated temperature with model/backend defaults."""

    raw = raw or {}

    try:
        from coreenrich.model_catalog import (
            LLAMACPP_MODELS,
            resolve_model_name,
        )
    except Exception:
        LLAMACPP_MODELS = {}

        def resolve_model_name(x):
            return x

    model_config = LLAMACPP_MODELS.get(resolve_model_name(model)) or {}

    # Priority:
    # explicit raw setting > temp arg > model default > fallback
    temperature = raw.get("temperature", temp)

    if temperature is None:
        temperature = model_config.get("default_temperature", 0.7)

    temperature = _bounded_float(temperature, 0.0, 2.0)

    if temperature is None:
        temperature = 0.7

    settings = {
        "temperature": temperature,
    }

    return temperature
