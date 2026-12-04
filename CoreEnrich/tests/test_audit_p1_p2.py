import argparse
import hashlib
import json
import sys
from pathlib import Path

import pytest

from coreenrich.gui_run import run_completed_successfully
from coreenrich.llama_fit import (
    apply_manual_fit_overrides,
    fit_cache_key_for_artifact,
    get_cached_fit_for_model,
    set_cached_fit_for_model,
)
from coreenrich.option_specs import (
    classify_gene_identifier,
    infer_organism_details,
    infer_organism_from_symbols,
)
from coreenrich.response_utils import process_model_response
from coreenrich.utils import (
    ANNOTATION_UNAVAILABLE,
    annotation_or_unavailable,
    clean_gene_summaries,
    gene_annotation_from_hit,
    get_gene_summaries,
    get_gene_summaries_for_params,
)
from coreenrich.workflow import (
    CONTROL_TOKEN_ENV,
    EXTERNAL_SERVICE_ERROR_EXIT_CODE,
    ExternalServiceError,
    InputValidationError,
    WorkflowError,
    preflight_method_inputs,
    required_data_transmission_services,
    validate_run_inputs,
    workflow_error_marker,
)


BUILD_SCRIPTS = Path(__file__).resolve().parents[1] / "build_scripts"
sys.path.insert(0, str(BUILD_SCRIPTS))
import release_integrity  # noqa: E402


def test_verify_file_digest_accepts_matching_hash(tmp_path):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"coreenrich-release")
    digest = hashlib.sha256(b"coreenrich-release").hexdigest()
    assert release_integrity.verify_file_digest(path, digest) == digest


def test_verify_file_digest_rejects_mismatch_and_latest_vulkan(tmp_path):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"coreenrich-release")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        release_integrity.verify_file_digest(path, "0" * 64)
    with pytest.raises(ValueError, match="not allowed"):
        release_integrity.require_vulkan_download_pin("", "", allow_file_pins=False)
    with pytest.raises(ValueError, match="not 'latest'"):
        release_integrity.require_vulkan_download_pin(
            "https://sdk.lunarg.com/sdk/download/latest/windows/vulkan-sdk.exe",
            "a" * 64,
        )
    url, digest = release_integrity.require_vulkan_download_pin("", "")
    assert url.endswith("vulkansdk-windows-X64-1.4.357.0.exe")
    assert "latest" not in url.lower()
    assert digest == "81f474711e9042f4cd22b31b2f7a8870db2e428b21586fb43dd80150be97310d"


def test_pinned_python_assets_have_sha256():
    x86 = release_integrity.pinned_python_asset("x86_64-apple-darwin")
    arm = release_integrity.pinned_python_asset("aarch64-apple-darwin")
    assert len(x86["sha256"]) == 64
    assert len(arm["sha256"]) == 64
    assert x86["filename"].endswith("x86_64-apple-darwin-install_only.tar.gz")
    assert arm["filename"].endswith("aarch64-apple-darwin-install_only.tar.gz")
    llama = release_integrity.pinned_llama_sdist()
    assert llama["version"] == "0.3.38"
    assert len(llama["sha256"]) == 64
    assert llama["url"].endswith(llama["filename"])


def test_validate_run_inputs_requires_zip_and_lera_gct(tmp_path):
    zip_path = tmp_path / "study.zip"
    zip_path.write_bytes(b"zip")
    with pytest.raises(WorkflowError, match="--zip"):
        validate_run_inputs(argparse.Namespace(method="lea", zip=""))
    with pytest.raises(WorkflowError, match="does not exist"):
        validate_run_inputs(argparse.Namespace(method="lea", zip=str(tmp_path / "missing.zip")))
    validate_run_inputs(argparse.Namespace(method="lea", zip=str(zip_path)))
    with pytest.raises(WorkflowError, match="--gct"):
        validate_run_inputs(argparse.Namespace(method="lera", zip=str(zip_path), gct=""))


def test_preflight_parses_gsea_pair_and_rejects_bad_numeric_bounds(tmp_path):
    edb = tmp_path / "run" / "edb"
    edb.mkdir(parents=True)
    (edb / "results.edb").write_text(
        '<EDB><DTG GENESET="C5#SET" NES="1.5" NP="0.01" FDR="0.1" '
        'HIT_INDICES="0 1" RANK_AT_ES="1" RANK_SCORE_AT_ES="0.5"/></EDB>',
        encoding="utf-8",
    )
    (edb / "rank.rnk").write_text("TP53\t2\nBAX\t1\n", encoding="utf-8")
    params = argparse.Namespace(
        method="lea",
        zip=str(tmp_path / "run"),
        pval=0.05,
        fdr=0.25,
        nes_mode="value",
        nes=0.5,
        nes_percentile=15,
        temp=0.01,
        cluster_max=10,
        seed=42,
        n_ctx=None,
        n_gpu_layers=None,
    )
    result = preflight_method_inputs(params)
    assert result["genes"] == ["TP53", "BAX"]
    assert result["filtered_set_count"] == 1

    params.fdr = 1.5
    with pytest.raises(InputValidationError, match="fdr"):
        preflight_method_inputs(params)


def test_data_transmission_follows_geneinfo_and_model(monkeypatch):
    openai_full = argparse.Namespace(model="gpt-5.5", geneinfo="full")
    assert required_data_transmission_services(openai_full) == (
        "OpenAI (analysis prompts and prior model output)",
        "MyGene.info (gene identifiers)",
    )
    local_none = argparse.Namespace(model="phi4", geneinfo="none")
    assert required_data_transmission_services(local_none) == ()
    local_short = argparse.Namespace(model="phi4", geneinfo="short")
    assert required_data_transmission_services(local_short) == (
        "MyGene.info (gene identifiers)",
    )
    token = "a" * 64
    monkeypatch.setenv(CONTROL_TOKEN_ENV, token)
    marker = workflow_error_marker(ExternalServiceError("MyGene.info unavailable"))
    assert marker.startswith(f"COREENRICH_CONTROL|{token}|")
    assert json.loads(marker.split("|", 2)[2])["exit_code"] == (
        EXTERNAL_SERVICE_ERROR_EXIT_CODE
    )


def test_geneinfo_none_skips_mygene_http(monkeypatch):
    import coreenrich.utils as utils

    monkeypatch.setattr(
        utils.requests,
        "post",
        lambda *_args, **_kwargs: pytest.fail("MyGene HTTP must not run"),
    )
    params = argparse.Namespace(geneinfo="none", organism="human")
    assert get_gene_summaries_for_params(["TP53"], params) == {"TP53": ""}
    assert params.annotation_provenance["status"] == "skipped"


def test_annotation_provenance_accumulates_partial_batches():
    import coreenrich.utils as utils

    params = argparse.Namespace()
    utils._record_annotation_provenance(
        params,
        {
            "status": "complete",
            "requested_genes": 2,
            "unavailable_genes": 0,
            "failures": [],
        },
    )
    utils._record_annotation_provenance(
        params,
        {
            "status": "partial",
            "requested_genes": 3,
            "unavailable_genes": 1,
            "failures": ["HTTP 503"],
        },
    )
    assert params.annotation_provenance["status"] == "partial"
    assert params.annotation_provenance["requested_genes"] == 5
    assert params.annotation_provenance["annotated_genes"] == 4
    assert params.annotation_provenance["unavailable_genes"] == 1
    assert params.annotation_provenance["failures"] == ["HTTP 503"]
    assert len(params.annotation_provenance["batches"]) == 2


def test_infer_organism_namespaces_and_ambiguity():
    assert infer_organism_from_symbols(["ENSRNOG00000000001", "ENSRNOG00000000002"]) == "rat"
    rat = infer_organism_details(["RGD:1234"])
    assert rat.organism == "rat"
    assert rat.confidence == "high"
    mouse = infer_organism_details(["ENSMUSG00000000001", "Tp53"])
    assert mouse.organism == "mouse"
    mixed = infer_organism_details(["ENSG00000000001", "ENSMUSG00000000001"])
    assert mixed.ambiguous is True
    assert infer_organism_from_symbols(["TP53", "TNF"]) == "human"
    assert infer_organism_from_symbols(["Tp53", "Stat3"]) == "mouse"
    assert infer_organism_from_symbols(["C9orf72", "C19orf12", "MALAT1"]) == "human"
    assert classify_gene_identifier("ENSG00000000001") == "human"
    assert classify_gene_identifier("ENSGALG00000000001") is None
    chicken = infer_organism_details(["ENSGALG00000000001"])
    assert chicken.ambiguous is True
    assert chicken.reason == "unrecognized Ensembl identifiers"


def test_process_model_response_keeps_all_think_blocks():
    parsed = process_model_response(
        "<think>first</think>\nAnswer A\n<think>second</think>\nAnswer B"
    )
    assert "first" in parsed["reasoning"]
    assert "second" in parsed["reasoning"]
    assert "Answer A" in parsed["response"]
    assert "Answer B" in parsed["response"]
    assert "<think>" not in parsed["response"]
    empty = process_model_response("")
    assert empty["response"] == ""
    assert empty["reasoning"] == ""


def test_gene_annotation_short_uses_name_not_summary():
    hit = {"name": "tumor protein p53", "summary": "A long functional summary."}
    assert gene_annotation_from_hit(hit, "short") == "tumor protein p53"
    assert "functional summary" in gene_annotation_from_hit(hit, "full")
    assert gene_annotation_from_hit(hit, "none") == ""
    name_only = {"name": "tumor protein p53"}
    assert gene_annotation_from_hit(name_only, "full") == ANNOTATION_UNAVAILABLE
    assert gene_annotation_from_hit({}, "short") == ANNOTATION_UNAVAILABLE
    assert annotation_or_unavailable({"TP53": "No Summary"}, "TP53") == (
        ANNOTATION_UNAVAILABLE
    )
    assert annotation_or_unavailable({"TP53": "real summary"}, "TP53") == (
        "real summary"
    )


def test_clean_gene_summaries_preserves_unavailable_sentinel():
    cleaned, *_ = clean_gene_summaries(
        {
            "TP53": ANNOTATION_UNAVAILABLE,
            "BAX": "BAX promotes apoptosis at the mitochondrion.",
        },
        threshold=0.8,
    )
    assert cleaned["TP53"] == ANNOTATION_UNAVAILABLE
    assert "apoptosis" in cleaned["BAX"]
    assert not cleaned["TP53"].endswith(". .")
    sentences, *_ = clean_gene_summaries(
        {
            "TP53": (
                "This gene encodes a protein. It binds DNA. "
                "Mutations cause disease."
            )
        },
        threshold=0.99,
    )
    assert sentences["TP53"] == (
        "This gene encodes a protein. It binds DNA. Mutations cause disease."
    )


def test_clean_gene_summaries_deduplicates_only_within_each_gene():
    cleaned, *_ = clean_gene_summaries(
        {
            "GENE_A": "Unique function A. Shared biological evidence.",
            "GENE_B": "Unique function B. Shared biological evidence.",
            "GENE_C": "Repeated evidence. Repeated evidence.",
        },
        threshold=0.8,
    )
    assert "Shared biological evidence." in cleaned["GENE_A"]
    assert "Shared biological evidence." in cleaned["GENE_B"]
    assert cleaned["GENE_C"] == "Repeated evidence."


def test_mygene_accepts_echoed_entrez_and_ensembl_queries(monkeypatch):
    captured: dict = {}

    class _Resp:
        status_code = 200

        def json(self):
            return [
                {"query": "7157", "notfound": True},
                {
                    "query": "7157",
                    "taxid": 9606,
                    "symbol": "TP53",
                    "summary": "tumor protein",
                },
                {
                    "query": "ENSG00000141510",
                    "taxid": 9606,
                    "summary": "ensembl hit",
                },
            ]

    def _post(url, data=None, headers=None, timeout=None):
        captured["data"] = data
        return _Resp()

    monkeypatch.setattr("coreenrich.utils.requests.post", _post)
    summaries = get_gene_summaries(["7157", "ENSG00000141510"], taxid=9606)
    assert "entrezgene" in captured["data"]["scopes"]
    assert "ensembl.gene" in captured["data"]["scopes"]
    assert summaries["7157"] == "tumor protein"
    assert summaries["ENSG00000141510"] == "ensembl hit"
    assert "Unknown" not in summaries


def test_mygene_rejects_hits_missing_requested_taxid(monkeypatch):
    class _Resp:
        status_code = 200

        def json(self):
            return [{"query": "TP53", "summary": "wrong species hit"}]

    monkeypatch.setattr(
        "coreenrich.utils.requests.post",
        lambda *_args, **_kwargs: _Resp(),
    )
    summaries = get_gene_summaries(["TP53"], taxid=9606)
    assert summaries["TP53"] == ANNOTATION_UNAVAILABLE


def test_session_fit_cache_survives_fingerprint_jitter(tmp_path, monkeypatch):
    import coreenrich.llama_fit as llama_fit

    llama_fit._SESSION_FIT_CACHE.clear()
    monkeypatch.setattr(llama_fit, "hardware_fit_fingerprint", lambda: "test:fp:1")
    monkeypatch.setattr(llama_fit, "default_user_fit_cache_path", lambda: tmp_path / "model_fit.json")
    key = fit_cache_key_for_artifact(
        "owner/model", "model.gguf", "a" * 40, "b" * 64
    )
    set_cached_fit_for_model(key, {"n_ctx": 2048, "n_gpu_layers": 12})
    monkeypatch.setattr(llama_fit, "hardware_fit_fingerprint", lambda: "other-host")
    hit = get_cached_fit_for_model(key)
    assert hit is not None
    assert hit["n_ctx"] == 2048


def test_fit_cache_reloads_disk_with_matching_fingerprint(tmp_path, monkeypatch):
    import coreenrich.llama_fit as llama_fit

    llama_fit._SESSION_FIT_CACHE.clear()
    monkeypatch.setattr(llama_fit, "hardware_fit_fingerprint", lambda: "test:fp:1")
    monkeypatch.setattr(llama_fit, "default_user_fit_cache_path", lambda: tmp_path / "model_fit.json")
    key = fit_cache_key_for_artifact(
        "owner/model", "model.gguf", "a" * 40, "b" * 64
    )
    set_cached_fit_for_model(key, {"n_ctx": 2048, "n_gpu_layers": 12})
    llama_fit._SESSION_FIT_CACHE.clear()
    hit = get_cached_fit_for_model(key)
    assert hit is not None
    assert hit["n_ctx"] == 2048
    monkeypatch.setattr(llama_fit, "hardware_fit_fingerprint", lambda: "other-host")
    llama_fit._SESSION_FIT_CACHE.clear()
    assert get_cached_fit_for_model(key) is None


def test_apply_manual_fit_overrides_cpu_and_nctx():
    fit = apply_manual_fit_overrides(
        {"n_gpu_layers": 20, "n_ctx": 1024},
        n_ctx=4096,
        model_compute="cpu_only",
    )
    assert fit["n_gpu_layers"] == 0
    assert fit["n_ctx"] == 4096
    gpu = apply_manual_fit_overrides({}, n_gpu_layers=8, model_compute="gpu_only")
    assert gpu["n_gpu_layers"] == 8


def test_run_success_requires_report_file(tmp_path):
    report = tmp_path / "LEA_Cluster_Analysis.html"
    report.write_text("ok", encoding="utf-8")
    assert run_completed_successfully(exit_code=0, crashed=False, report_path=report)
    assert not run_completed_successfully(exit_code=0, crashed=False, report_path=None)
    assert not run_completed_successfully(
        exit_code=0, crashed=False, report_path=tmp_path / "missing.html"
    )
    assert not run_completed_successfully(exit_code=0, crashed=True, report_path=report)
