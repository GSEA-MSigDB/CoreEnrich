from coreenrich.llama_fit import (
    FIT_POLICY_VERSION,
    GPU_MIN_RUNTIME_RESERVE,
    GPU_RUNTIME_RESERVE_FRAC,
    MAX_GPU_LOAD_PLANS,
    TemporaryNctxError,
    _fit_fingerprint_matches,
    _gpu_effective_budget,
    align_context_capacity,
    align_context_request,
    clamp_context_to_budget,
    compute_and_log_fit_for_model,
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
    assert first.startswith(f"{FIT_POLICY_VERSION}:")
    state["available"] = 8 * 1024 * 1024 * 1024
    assert hardware_fit_fingerprint() == first
    state["total"] = 64 * 1024 * 1024 * 1024
    assert hardware_fit_fingerprint() != first


def test_alignment_policy_rejects_old_fit_cache():
    current = hardware_fit_fingerprint()
    stale = f"{FIT_POLICY_VERSION - 1}:{current.split(':', 1)[1]}"
    assert not _fit_fingerprint_matches({"hardware_fingerprint": stale})


def test_gpu_budget_reserves_generation_memory():
    gib = 1024 * 1024 * 1024
    device_bytes = 24 * gib

    budget = _gpu_effective_budget(
        device_bytes,
        safety_margin=0.06,
        overhead_frac=0.05,
        fixed_overhead=100 * 1024 * 1024,
    )

    expected_runtime_reserve = max(
        int(device_bytes * GPU_RUNTIME_RESERVE_FRAC),
        GPU_MIN_RUNTIME_RESERVE,
    )
    assert budget == (
        int(device_bytes * 0.94)
        - int(device_bytes * 0.05)
        - expected_runtime_reserve
    )
    assert budget < int(device_bytes * 0.89)


def test_cpu_layer_count_uses_model_layers_not_device_count():
    assert cpu_layer_count(n_gpu_layers=20, n_layers=32) == 13
    assert cpu_layer_count(n_gpu_layers=32, n_layers=32) == 1
    assert cpu_layer_count(n_gpu_layers=33, n_layers=32) == 0
    assert cpu_layer_count(n_gpu_layers=0, n_layers=16) == 16
    assert cpu_layer_count(n_gpu_layers=40, n_layers=32) == 0


def test_clamp_context_rejects_over_budget_minimum():
    assert clamp_context_to_budget(n_ctx_max=4096, train_ctx=8192, min_ctx=512) == 4096
    assert clamp_context_to_budget(n_ctx_max=4250, train_ctx=8192, min_ctx=512) == 4096
    assert clamp_context_to_budget(n_ctx_max=100, train_ctx=8192, min_ctx=512) == 0
    assert clamp_context_to_budget(n_ctx_max=0, train_ctx=8192, min_ctx=512) == 0
    assert clamp_context_to_budget(n_ctx_max=2048, train_ctx=1024, min_ctx=512) == 1024


def test_context_request_matches_llama_allocation_alignment():
    assert align_context_capacity(12517) == 12288
    assert align_context_request(12064) == 12288
    assert align_context_request(12288) == 12288


def test_iter_load_candidates_none_is_cpu_autofit():
    assert iter_load_candidates(None) == [
        {"n_gpu_layers": 0, "n_ctx": 0, "fit": True}
    ]


def test_iter_load_candidates_primary_then_smaller_context_and_layers():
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
    assert plans[1] == {"n_gpu_layers": 16, "n_ctx": 2048}
    assert {"n_gpu_layers": 32, "n_ctx": 2048} not in plans
    assert {"n_gpu_layers": 4, "n_ctx": 0} not in plans
    assert {"n_gpu_layers": 8, "n_ctx": 2048} in plans
    assert plans[-1] == {"n_gpu_layers": 0, "n_ctx": 2048}


def test_iter_load_candidates_reduces_context_and_bounds_gpu_probes():
    fit = {
        "n_gpu_layers": 49,
        "n_ctx": 8744,
        "candidates": [
            {"n_gpu_layers": layers, "n_ctx": 10000}
            for layers in range(48, -1, -1)
        ],
    }
    plans = iter_load_candidates(fit)
    gpu_plans = [plan for plan in plans if plan["n_gpu_layers"] > 0]

    assert len(gpu_plans) == MAX_GPU_LOAD_PLANS
    assert [plan["n_gpu_layers"] for plan in gpu_plans] == [
        49,
        49,
        48,
        47,
        45,
        41,
        33,
        17,
    ]
    assert gpu_plans[0]["n_ctx"] == 8744
    assert {plan["n_ctx"] for plan in plans[1:]} == {4352}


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


def test_cpu_only_estimate_does_not_cap_initial_context(monkeypatch):
    monkeypatch.setattr(
        "coreenrich.llama_fit._parse_model_metadata",
        lambda _path: (
            {
                "n_layers": 4,
                "n_embd": 8,
                "n_ctx_train": 32768,
                "model_size": 1000,
            },
            [],
        ),
    )
    monkeypatch.setattr("coreenrich.llama_fit._get_system_vram_bytes", lambda: None)
    monkeypatch.setattr("coreenrich.llama_fit._get_vulkan_device_heaps", lambda: [])
    monkeypatch.setattr("coreenrich.llama_fit._get_metal_device_heaps", lambda: [])
    monkeypatch.setattr(
        "coreenrich.llama_fit._estimate_cpu_n_ctx",
        lambda *_args, **_kwargs: 16000,
    )

    fit = estimate_fit_for_model("unused.gguf")

    assert fit["n_ctx"] == 16000
    assert fit["candidates"] == [{"n_gpu_layers": 0, "n_ctx": 16000}]


def test_gpu_fit_counts_output_before_repeating_layers(monkeypatch):
    tensors = [
        {"name": "blk.0.ffn.weight", "nbytes": 100, "shape": [8, 8]},
        {"name": "blk.1.ffn.weight", "nbytes": 200, "shape": [8, 8]},
        {"name": "token_embd.weight", "nbytes": 50, "shape": [8, 16]},
        {"name": "output_norm.weight", "nbytes": 10, "shape": [8]},
    ]
    monkeypatch.setattr(
        "coreenrich.llama_fit._parse_model_metadata",
        lambda _path: (
            {
                "n_layers": 2,
                "n_embd": 8,
                "n_ctx_train": 2048,
                "model_size": 360,
            },
            tensors,
        ),
    )
    gib = 1024 * 1024 * 1024
    monkeypatch.setattr(
        "coreenrich.llama_fit._get_vulkan_device_heaps",
        lambda: [{"index": 0, "size": 10 * gib, "name": "GPU"}],
    )
    monkeypatch.setattr("coreenrich.llama_fit._get_system_memory_bytes", lambda: None)

    fit = estimate_fit_for_model("unused.gguf", vram_bytes=10 * gib)
    by_layers = {c["n_gpu_layers"]: c for c in fit["candidates"]}

    assert by_layers[1]["per_device"][0]["weights"] == 60
    assert by_layers[1]["per_device"][0]["kv_per_token"] == 0
    assert by_layers[1]["cpu_weights"] == 350
    assert by_layers[2]["per_device"][0]["weights"] == 260
    assert by_layers[2]["per_device"][0]["kv_per_token"] == 32
    assert by_layers[2]["cpu_weights"] == 150
    assert by_layers[3]["per_device"][0]["weights"] == 360
    assert by_layers[3]["per_device"][0]["kv_per_token"] == 64
    assert by_layers[3]["cpu_weights"] == 50


def test_computed_fit_is_not_cached_before_constructor_validation(monkeypatch):
    estimated = {"n_gpu_layers": 8, "n_ctx": 4096, "candidates": []}
    monkeypatch.setattr(
        "coreenrich.llama_fit.estimate_fit_for_model",
        lambda _path: estimated,
    )
    monkeypatch.setattr(
        "coreenrich.llama_fit.set_cached_fit_for_model",
        lambda *_args, **_kwargs: pytest.fail("unvalidated fit was cached"),
    )

    assert compute_and_log_fit_for_model("owner/model", "unused.gguf") is estimated
