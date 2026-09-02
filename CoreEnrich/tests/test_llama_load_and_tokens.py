import pytest

from coreenrich.resource_limits import ResourceLimitError
from coreenrich.llama_fit import TemporaryNctxError
from coreenrich.runtime import (
    _ensure_nctx_for_required,
    _llamacpp_create_chat_completion_streaming,
    _query_and_process,
    construct_llama,
    generate_chat_response,
    swap_llama_transactional,
    try_construct_llama_plans,
)
from coreenrich.workflow import ExternalServiceError, ModelSetupError
from coreenrich.token_utils import (
    PROMPT_NCTX_OUTPUT_RESERVE,
    PROMPT_NCTX_TEMPLATE_OVERHEAD,
    InsufficientContextError,
    count_chat_prompt_tokens,
    count_tokens_with_model,
    output_token_budget,
    required_nctx_for_prompt_tokens,
)


class _FakeLlama:
    def __init__(self, model_path, **kwargs):
        if kwargs.get("n_gpu_layers", 0) > 10:
            raise MemoryError("simulated constructor OOM")
        self.model_path = model_path
        self.kwargs = kwargs
        self.closed = False

    def close(self):
        self.closed = True


class _TokenClient:
    def tokenize(self, data, add_bos=False):
        return list(range(len(data)))


class _TemplateTokenClient(_TokenClient):
    def __init__(self):
        self.template_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.template_kwargs = kwargs
        return (
            f"<system>{messages[0]['content']}</system>"
            f"<user>{messages[1]['content']}</user><assistant>"
        )


def test_count_tokens_prefers_loaded_tokenizer():
    client = _TokenClient()
    assert count_tokens_with_model("abcd", client=client) == 4
    counted = count_chat_prompt_tokens("sys", "user", client=client)
    assert counted == len(b"sys\nuser") + PROMPT_NCTX_TEMPLATE_OVERHEAD


def test_count_chat_tokens_uses_rendered_model_template():
    client = _TemplateTokenClient()
    counted = count_chat_prompt_tokens(
        "sys",
        "user",
        client=client,
        chat_template_kwargs={"enable_thinking": True},
    )
    rendered = b"<system>sys</system><user>user</user><assistant>"
    assert counted == len(rendered)
    assert client.template_kwargs["enable_thinking"] is True
    assert client.template_kwargs["add_generation_prompt"] is True


def test_required_nctx_and_output_budget():
    prompt_tokens = 1000 + PROMPT_NCTX_TEMPLATE_OVERHEAD
    assert required_nctx_for_prompt_tokens(prompt_tokens) == prompt_tokens + PROMPT_NCTX_OUTPUT_RESERVE
    assert output_token_budget(2048, prompt_tokens) == 2048 - prompt_tokens
    assert output_token_budget(1200, prompt_tokens) == 1200 - prompt_tokens
    with pytest.raises(InsufficientContextError, match="completion tokens"):
        output_token_budget(100, prompt_tokens)


def test_try_construct_walks_candidates_after_oom():
    fit = {
        "n_gpu_layers": 20,
        "n_ctx": 4096,
        "candidates": [
            {"n_gpu_layers": 20, "n_ctx": 4096},
            {"n_gpu_layers": 8, "n_ctx": 2048},
        ],
    }
    inst, plan = try_construct_llama_plans("m.gguf", fit, llama_cls=_FakeLlama)
    assert plan["n_gpu_layers"] == 8
    assert plan["n_ctx"] == 2048
    assert inst.kwargs["n_gpu_layers"] == 8


def test_construct_llama_sanitizes_unknown_kwargs():
    class StrictLlama:
        def __init__(self, model_path, **kwargs):
            if "verbose" in kwargs:
                raise TypeError("unexpected verbose")
            self.kwargs = kwargs
            self.model_path = model_path

    inst = construct_llama(
        "m.gguf", {"n_ctx": 1024, "n_gpu_layers": 2}, llama_cls=StrictLlama
    )
    assert inst.kwargs == {"n_ctx": 1024, "n_gpu_layers": 2}


def test_swap_keeps_old_instance_when_construct_fails():
    old = _FakeLlama("m.gguf", n_gpu_layers=4, n_ctx=1024)

    def boom(model_path, **kwargs):
        raise RuntimeError("construct failed")

    result, ok = swap_llama_transactional(
        old, "m.gguf", {"n_ctx": 2048, "n_gpu_layers": 2}, llama_cls=boom
    )
    assert ok is False
    assert result is old
    assert old.closed is False


def test_swap_closes_old_instance_on_success():
    old = _FakeLlama("m.gguf", n_gpu_layers=4, n_ctx=1024)
    new, ok = swap_llama_transactional(
        old,
        "m.gguf",
        {"n_gpu_layers": 2, "n_ctx": 512},
        llama_cls=_FakeLlama,
    )
    assert ok is True
    assert old.closed is True
    assert new is not old
    assert new.kwargs["n_ctx"] == 512


def test_ensure_nctx_recreates_with_viable_lower_layer_plan(monkeypatch):
    class Client:
        def __init__(self):
            self._current_fit = {"n_ctx": 1024, "n_gpu_layers": 16}
            self.recreate_kwargs = None

        def n_ctx(self):
            return 1024

        def recreate(self, **kwargs):
            self.recreate_kwargs = kwargs
            return True

    monkeypatch.setattr(
        "coreenrich.runtime.get_cached_fit_for_model",
        lambda _repo: {
            "n_ctx": 1024,
            "n_gpu_layers": 16,
            "candidates": [
                {"n_gpu_layers": 8, "n_ctx": 4096},
                {"n_gpu_layers": 0, "n_ctx": 8192},
            ],
        },
    )
    client = Client()
    assert _ensure_nctx_for_required(client, "owner/model", 3000) is True
    assert client.recreate_kwargs == {"n_gpu_layers": 8, "n_ctx": 4096}


def test_ensure_nctx_is_noop_when_current_context_is_sufficient(monkeypatch):
    class Client:
        _current_fit = {"n_ctx": 4096, "n_gpu_layers": 8}

        def n_ctx(self):
            return 4096

        def recreate(self, **kwargs):
            raise AssertionError(f"unexpected recreation: {kwargs}")

    monkeypatch.setattr(
        "coreenrich.runtime.get_cached_fit_for_model",
        lambda _repo: {
            "n_ctx": 4096,
            "n_gpu_layers": 8,
            "candidates": [{"n_gpu_layers": 0, "n_ctx": 8192}],
        },
    )
    assert _ensure_nctx_for_required(Client(), "owner/model", 2048) is False


def test_ensure_nctx_is_silent_noop_when_candidates_missing_but_context_fits(monkeypatch):
    class Client:
        _current_fit = {"n_ctx": 4096, "n_gpu_layers": 0}

        def n_ctx(self):
            return 4096

        def recreate(self, **kwargs):
            raise AssertionError(f"unexpected recreation: {kwargs}")

    monkeypatch.setattr(
        "coreenrich.runtime.get_cached_fit_for_model",
        lambda _repo: {"n_ctx": 4096, "n_gpu_layers": 0, "candidates": []},
    )
    logged = []
    monkeypatch.setattr("coreenrich.runtime.diag", logged.append)
    assert _ensure_nctx_for_required(Client(), "owner/model", 2048) is False
    assert logged == []


def test_ensure_nctx_raises_when_primary_cpu_plan_cannot_cover_prompt(monkeypatch):
    class Client:
        _current_fit = {"n_ctx": 1024, "n_gpu_layers": 0}

        def n_ctx(self):
            return 1024

        def recreate(self, **kwargs):
            raise AssertionError(f"unexpected recreation: {kwargs}")

    monkeypatch.setattr(
        "coreenrich.runtime.get_cached_fit_for_model",
        lambda _repo: {"n_ctx": 1024, "n_gpu_layers": 0, "candidates": []},
    )
    with pytest.raises(TemporaryNctxError, match="exceeds CPU-only"):
        _ensure_nctx_for_required(Client(), "owner/model", 4096)


def test_streaming_captures_length_finish_reason():
    class StreamClient:
        def create_chat_completion(self, **kwargs):
            return [
                {"choices": [{"delta": {"content": "hello"}}]},
                {"choices": [{"delta": {}, "finish_reason": "length"}]},
            ]

    resp = _llamacpp_create_chat_completion_streaming(
        StreamClient(), {}, stream_to_transcript=False
    )
    assert resp["choices"][0]["message"]["content"] == "hello"
    assert resp["choices"][0]["finish_reason"] == "length"


def test_generate_chat_response_sets_max_tokens_from_budget():
    class GenClient:
        def __init__(self):
            self.repo_id = None
            self._current_fit = {"n_ctx": 2048, "n_gpu_layers": 0}
            self.last_kwargs = None
            self.chat_template_kwargs = {"enable_thinking": True}

        def tokenize(self, data, add_bos=False):
            return list(range(10))

        def apply_chat_template(self, messages, **kwargs):
            return "<rendered-chat>"

        def n_ctx(self):
            return 2048

        def reset(self):
            pass

        def create_chat_completion(self, **kwargs):
            self.last_kwargs = kwargs
            return {
                "choices": [
                    {"message": {"content": "ok"}, "finish_reason": "stop"}
                ]
            }

    client = GenClient()
    generate_chat_response(
        client,
        model="phi4",
        system_prompt="s",
        user_prompt="u",
        seed=1,
        temp=0.1,
        is_llamacpp=True,
    )
    assert client.last_kwargs["max_tokens"] == 2048 - 10
    assert client.last_kwargs["chat_template_kwargs"] == {
        "enable_thinking": True
    }


def test_generate_chat_response_sets_hosted_completion_budget():
    class Completions:
        def __init__(self):
            self.last_kwargs = None

        def create(self, **kwargs):
            self.last_kwargs = kwargs
            return {
                "choices": [
                    {"message": {"content": "ok"}, "finish_reason": "stop"}
                ]
            }

    class HostedClient:
        def __init__(self):
            self.chat = type("Chat", (), {"completions": Completions()})()

    client = HostedClient()
    generate_chat_response(
        client,
        model="gpt-5.5",
        system_prompt="s",
        user_prompt="u",
        seed=1,
        temp=0.1,
        is_llamacpp=False,
    )

    assert (
        client.chat.completions.last_kwargs["max_completion_tokens"]
        == PROMPT_NCTX_OUTPUT_RESERVE
    )


def test_generate_chat_response_switches_candidate_when_output_window_is_below_reserve(
    monkeypatch,
):
    class GenClient:
        def __init__(self):
            self.repo_id = "owner/model"
            self._current_fit = {"n_ctx": 512, "n_gpu_layers": 16}
            self.last_kwargs = None
            self.chat_template_kwargs = {}

        def tokenize(self, data, add_bos=False):
            return list(range(10))

        def apply_chat_template(self, messages, **kwargs):
            return "<rendered-chat>"

        def n_ctx(self):
            return int(self._current_fit["n_ctx"])

        def reset(self):
            pass

        def recreate(self, **kwargs):
            self._current_fit.update(kwargs)
            return True

        def create_chat_completion(self, **kwargs):
            self.last_kwargs = kwargs
            return {
                "choices": [
                    {"message": {"content": "ok"}, "finish_reason": "stop"}
                ]
            }

    monkeypatch.setattr(
        "coreenrich.runtime.get_cached_fit_for_model",
        lambda _repo: {
            "n_ctx": 512,
            "n_gpu_layers": 16,
            "candidates": [
                {"n_gpu_layers": 8, "n_ctx": 4096},
                {"n_gpu_layers": 0, "n_ctx": 8192},
            ],
        },
    )
    client = GenClient()
    generate_chat_response(
        client,
        model="phi4",
        system_prompt="s",
        user_prompt="u",
        seed=1,
        temp=0.1,
        is_llamacpp=True,
    )
    assert client._current_fit["n_ctx"] == 4096
    assert client._current_fit["n_gpu_layers"] == 8
    assert client.last_kwargs["max_tokens"] == 4096 - 10


def test_generate_chat_response_retries_length_truncation_with_larger_nctx(
    monkeypatch,
):
    class GenClient:
        def __init__(self):
            self.repo_id = "owner/model"
            self._current_fit = {"n_ctx": 2048, "n_gpu_layers": 16}
            self.calls = []
            self.chat_template_kwargs = {}

        def tokenize(self, data, add_bos=False):
            return list(range(10))

        def apply_chat_template(self, messages, **kwargs):
            return "<rendered-chat>"

        def n_ctx(self):
            return int(self._current_fit["n_ctx"])

        def reset(self):
            pass

        def recreate(self, **kwargs):
            self._current_fit.update(kwargs)
            return True

        def create_chat_completion(self, **kwargs):
            self.calls.append(
                {
                    "n_ctx": self.n_ctx(),
                    "max_tokens": kwargs.get("max_tokens"),
                }
            )
            if self.n_ctx() < 8192:
                return {
                    "choices": [
                        {
                            "message": {"content": "partial"},
                            "finish_reason": "length",
                        }
                    ]
                }
            return {
                "choices": [
                    {
                        "message": {"content": "complete"},
                        "finish_reason": "stop",
                    }
                ]
            }

    monkeypatch.setattr(
        "coreenrich.runtime.get_cached_fit_for_model",
        lambda _repo: {
            "n_ctx": 2048,
            "n_gpu_layers": 16,
            "candidates": [
                {"n_gpu_layers": 8, "n_ctx": 4096},
                {"n_gpu_layers": 0, "n_ctx": 8192},
            ],
        },
    )
    client = GenClient()
    response = generate_chat_response(
        client,
        model="phi4",
        system_prompt="s",
        user_prompt="u",
        seed=1,
        temp=0.1,
        is_llamacpp=True,
    )
    assert [call["n_ctx"] for call in client.calls] == [2048, 4096, 8192]
    assert client.calls[0]["max_tokens"] == 2048 - 10
    assert client.calls[-1]["max_tokens"] == 8192 - 10
    assert response["choices"][0]["finish_reason"] == "stop"
    assert response["choices"][0]["message"]["content"] == "complete"


def test_query_marks_length_truncated(monkeypatch):
    def fake_gen(**kwargs):
        return {
            "choices": [
                {"message": {"content": "partial answer"}, "finish_reason": "length"}
            ]
        }

    monkeypatch.setattr(
        "coreenrich.runtime.generate_chat_response", fake_gen
    )
    processed, text = _query_and_process(
        client=None,
        model="gpt",
        is_llamacpp=True,
        exact_model="x",
        system_prompt="s",
        user_prompt="u",
        seed=1,
        temp=0.1,
    )
    assert processed["incomplete"] is True
    assert "partial answer" in processed["response"]
    assert "partial answer" in text


def test_query_marks_explicit_refusal_incomplete(monkeypatch):
    monkeypatch.setattr(
        "coreenrich.runtime.generate_chat_response",
        lambda **_kwargs: {
            "choices": [
                {
                    "message": {
                        "content": "I cannot complete this analysis.",
                        "refusal": "Policy refusal",
                    },
                    "finish_reason": "stop",
                }
            ]
        },
    )
    processed, _text = _query_and_process(
        client=None,
        model="gpt",
        is_llamacpp=False,
        exact_model="gpt",
        system_prompt="s",
        user_prompt="u",
        seed=1,
        temp=0.1,
    )
    assert processed["incomplete"] is True
    assert processed["refusal"] == "Policy refusal"


def test_query_maps_provider_and_native_failures_to_typed_boundaries(monkeypatch):
    def fail_generation(**_kwargs):
        raise RuntimeError("provider detail")

    monkeypatch.setattr(
        "coreenrich.runtime.generate_chat_response", fail_generation
    )
    common = dict(
        client=None,
        model="gpt",
        exact_model="model",
        system_prompt="s",
        user_prompt="u",
        seed=1,
        temp=0.1,
    )
    with pytest.raises(ExternalServiceError):
        _query_and_process(is_llamacpp=False, **common)
    with pytest.raises(ModelSetupError):
        _query_and_process(is_llamacpp=True, **common)


def test_query_preserves_resource_limit_failures(monkeypatch):
    def fail_generation(**_kwargs):
        raise ResourceLimitError("cancelled")

    monkeypatch.setattr(
        "coreenrich.runtime.generate_chat_response", fail_generation
    )
    with pytest.raises(ResourceLimitError, match="cancelled"):
        _query_and_process(
            client=None,
            model="gpt",
            is_llamacpp=False,
            exact_model="model",
            system_prompt="s",
            user_prompt="u",
            seed=1,
            temp=0.1,
        )
