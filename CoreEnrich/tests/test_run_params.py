import argparse
import json

from coreenrich import runtime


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
