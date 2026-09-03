from coreenrich.llama_fit import (
    TemporaryNctxError,
    clamp_context_to_budget,
    cpu_layer_count,
    estimate_fit_for_model,
    hardware_fit_fingerprint,
    iter_load_candidates,
    select_fallback_candidate,
)
import pytest


def test_hardware_fingerprint_uses_total_memory_not_available(monkeypatch):
    class _VM:
        def __init__(self, available, total):
            self.available = available
            self.total = total

    state = {"available": 80 * 1024 * 1024 * 1024, "total": 128 * 1024 * 1024 * 1024}
    monkeypatch.setattr(
        "coreenrich.llama_fit.psutil.virtual_memory",
        lambda: _VM(state["available"], state["total"]),
    )
    first = hardware_fit_fingerprint()
    state["available"] = 8 * 1024 * 1024 * 1024
    assert hardware_fit_fingerprint() == first
    state["total"] = 64 * 1024 * 1024 * 1024
    assert hardware_fit_fingerprint() != first


def test_cpu_layer_count_uses_model_layers_not_device_count():
    assert cpu_layer_count(n_gpu_layers=20, n_layers=32) == 12
    assert cpu_layer_count(n_gpu_layers=32, n_layers=32) == 0
    assert cpu_layer_count(n_gpu_layers=0, n_layers=16) == 16
    assert cpu_layer_count(n_gpu_layers=40, n_layers=32) == 0


def test_clamp_context_rejects_over_budget_minimum():
    assert clamp_context_to_budget(n_ctx_max=4096, train_ctx=8192, min_ctx=512) == 4096
    assert clamp_context_to_budget(n_ctx_max=100, train_ctx=8192, min_ctx=512) == 0
    assert clamp_context_to_budget(n_ctx_max=0, train_ctx=8192, min_ctx=512) == 0
    assert clamp_context_to_budget(n_ctx_max=2048, train_ctx=1024, min_ctx=512) == 1024


def test_iter_load_candidates_none_is_cpu_autofit():
    assert iter_load_candidates(None) == [
        {"n_gpu_layers": 0, "n_ctx": 0, "fit": True}
    ]


def test_iter_load_candidates_primary_then_lower_then_autofit():
    fit = {
        "n_gpu_layers": 16,
        "n_ctx": 4096,
        "candidates": [
            {"n_gpu_layers": 32, "n_ctx": 2048},
            {"n_gpu_layers": 16, "n_ctx": 4096},
            {"n_gpu_layers": 8, "n_ctx": 8192},
            {"n_gpu_layers": 4, "n_ctx": 0},
        ],
    }
    plans = iter_load_candidates(fit)
    assert plans[0] == {"n_gpu_layers": 16, "n_ctx": 4096}
    assert {"n_gpu_layers": 32, "n_ctx": 2048} not in plans
    assert {"n_gpu_layers": 4, "n_ctx": 0} not in plans
    assert {"n_gpu_layers": 8, "n_ctx": 8192} in plans
    assert plans[-1] == {"n_gpu_layers": 0, "n_ctx": 0, "fit": True}


def test_iter_load_candidates_gpu_only_rejects_cpu_fallback():
    fit = {
        "n_gpu_layers": 16,
        "n_ctx": 4096,
        "candidates": [
            {"n_gpu_layers": 16, "n_ctx": 4096},
            {"n_gpu_layers": 0, "n_ctx": 8192},
        ],
    }
    plans = iter_load_candidates(fit, model_compute="gpu_only")
    assert all(int(plan.get("n_gpu_layers") or 0) > 0 for plan in plans)
    with pytest.raises(TemporaryNctxError, match="gpu_only"):
        iter_load_candidates(None, model_compute="gpu_only")


def test_select_fallback_prefers_most_gpu_layers_that_fit_context():
    candidates = [
        {"n_gpu_layers": 12, "n_ctx": 2048},
        {"n_gpu_layers": 8, "n_ctx": 4096},
        {"n_gpu_layers": 4, "n_ctx": 8192},
        {"n_gpu_layers": 0, "n_ctx": 16384},
    ]
    assert select_fallback_candidate(
        candidates, required_nctx=3000, cur_layers=16
    ) == {"n_gpu_layers": 8, "n_ctx": 4096}


def test_select_fallback_rejects_insufficient_cpu_context():
    candidates = [{"n_gpu_layers": 0, "n_ctx": 1024}]
    with pytest.raises(TemporaryNctxError, match="exceeds CPU-only"):
        select_fallback_candidate(
            candidates,
            required_nctx=2048,
            cur_layers=8,
            raise_on_insufficient_cpu=True,
        )


def test_cpu_only_estimate_includes_candidate(monkeypatch):
    monkeypatch.setattr(
        "coreenrich.llama_fit._parse_model_metadata",
        lambda _path: (
            {"n_layers": 4, "n_embd": 8, "n_ctx_train": 2048, "model_size": 1000},
            [],
        ),
    )
    monkeypatch.setattr("coreenrich.llama_fit._get_system_vram_bytes", lambda: None)
    monkeypatch.setattr("coreenrich.llama_fit._get_vulkan_device_heaps", lambda: [])
    monkeypatch.setattr("coreenrich.llama_fit._get_metal_device_heaps", lambda: [])
    monkeypatch.setattr(
        "coreenrich.llama_fit._estimate_cpu_n_ctx",
        lambda *_args, **_kwargs: 1024,
    )
    fit = estimate_fit_for_model("unused.gguf")
    assert fit["n_gpu_layers"] == 0
    assert fit["n_ctx"] == 1024
    assert fit["candidates"] == [{"n_gpu_layers": 0, "n_ctx": 1024}]
