import argparse
import json
import os

from coreenrich import lea_io, runtime
from coreenrich.option_specs import HF_TOKEN_ENV, OPENAI_KEY_ENV
from coreenrich.resource_limits import clear_run_budget


def test_run_params_to_dict_omits_secrets():
    params = argparse.Namespace(
        method="lea",
        zip="/data/study.zip",
        key="sk-secret",
        hf_token="hf_secret",
        nes=0.5,
        self_assess=False,
    )
    data = runtime.run_params_to_dict(params)
    assert data["method"] == "lea"
    assert data["zip"] == "/data/study.zip"
    assert data["nes"] == 0.5
    assert "key" not in data
    assert "hf_token" not in data


def test_save_run_params_writes_json(tmp_path):
    params = argparse.Namespace(
        method="lera",
        zip="/data/study.zip",
        gct="/data/expression.gct",
        key="",
        hf_token="",
        cluster_max=50,
    )
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    runtime.save_run_params(str(output_dir), params)

    path = output_dir / "params.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["method"] == "lera"
    assert data["gct"] == "/data/expression.gct"
    assert data["cluster_max"] == 50
    assert "key" not in data
    assert "hf_token" not in data


def test_begin_run_workspace_creates_params_and_run_log(tmp_path, monkeypatch):
    source = tmp_path / "study.zip"
    source.write_bytes(b"input")

    def _fake_setup_output_directory(method, path):
        run_dir = tmp_path / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        return str(run_dir)

    monkeypatch.setattr(runtime, "setup_output_directory", _fake_setup_output_directory)
    params = argparse.Namespace(method="lea", zip=str(source))
    output_dir = runtime.begin_run_workspace("lea", str(source), params)
    try:
        assert output_dir == str(tmp_path / "run")
        assert params.output_dir == output_dir
        assert (tmp_path / "run" / "params.json").is_file()
        assert (tmp_path / "run" / lea_io.RUN_LOG_FILENAME).is_file()
        assert not (tmp_path / "run" / "run-manifest.json").exists()
        assert "run_budget" not in json.loads(
            (tmp_path / "run" / "params.json").read_text(encoding="utf-8")
        )
    finally:
        lea_io.clear_run_log()
        clear_run_budget()
        runtime.release_run_directory_lease()


def test_resolve_runtime_secrets_from_env(monkeypatch):
    monkeypatch.setenv(OPENAI_KEY_ENV, "sk-from-env")
    monkeypatch.setenv(HF_TOKEN_ENV, "hf-from-env")
    params = argparse.Namespace(key="", hf_token="")
    runtime.resolve_runtime_secrets(params)
    assert params.key == "sk-from-env"
    assert params.hf_token == "hf-from-env"


def test_resolve_runtime_secrets_cli_wins(monkeypatch):
    monkeypatch.setenv(OPENAI_KEY_ENV, "sk-from-env")
    params = argparse.Namespace(key="sk-cli", hf_token="")
    runtime.resolve_runtime_secrets(params)
    assert params.key == "sk-cli"
