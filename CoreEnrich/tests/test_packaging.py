"""Wheel/sdist metadata, package data, and public entry-point contracts."""

from __future__ import annotations

import ast
import importlib.metadata
import os
import subprocess
import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parent
SRC = PKG / "src"


def test_project_metadata_is_institutional():
    import tomllib

    with (PKG / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    assert project["name"] == "coreenrich"
    assert project["version"] == "0.9"
    assert project["requires-python"] == ">=3.11,<3.12"
    assert "CoreEnrich Project" not in project["description"]
    assert any(author.get("name") == "GSEA-MSigDB" for author in project["authors"])
    assert "Homepage" in project["urls"]
    assert "GSEA" in project["keywords"] or "GSEA" in str(project["keywords"])
    assert any("Bio-Informatics" in item for item in project["classifiers"])
    scripts = project["scripts"]
    for name in (
        "coreenrich",
        "coreenrich-runtime",
        "coreenrich-self-assess",
        "coreenrich-skill",
    ):
        assert name in scripts
    assert "coreenrich-gui" in project["gui-scripts"]
    assert project["readme"]["file"] == "README.md"
    assert (PKG / "LICENSE").is_file()
    assert (PKG / "LICENSE").read_bytes() == (REPO / "LICENSE").read_bytes()
    assert (PKG / "README.md").is_file()


def test_ci_package_smoke_uses_project_version():
    workflow = (REPO / ".github" / "workflows" / "pytest.yml").read_text(
        encoding="utf-8"
    )
    assert 'f"Version: {project_version}"' in workflow
    assert "coreenrich.__version__ == dist.version == project_version" in workflow
    assert workflow.count('tomllib.loads(Path("pyproject.toml").read_text())') == 2
    assert 'Parser().parsestr(meta_text)["Requires-Python"]' in workflow
    assert 'uv run --no-sync coreenrich --help' in workflow
    assert '--python "$(uv run --no-sync python -c' in workflow


def test_package_data_declares_tiktoken_vocab():
    import tomllib

    with (PKG / "pyproject.toml").open("rb") as handle:
        package_data = tomllib.load(handle)["tool"]["setuptools"]["package-data"]
    assert "data/tiktoken/*" in package_data["coreenrich"]
    vocab = SRC / "coreenrich" / "data" / "tiktoken" / "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
    assert vocab.is_file()


def test_module_entrypoint_exists():
    main = SRC / "coreenrich" / "__main__.py"
    assert main.is_file()
    tree = ast.parse(main.read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.ImportFrom) and node.module == "coreenrich.lea_gui"
        for node in tree.body
    )


@pytest.mark.skipif(
    os.environ.get("COREENRICH_RUN_BUILD_SMOKE") != "1",
    reason="Set COREENRICH_RUN_BUILD_SMOKE=1 to build wheel/sdist in-process",
)
def test_wheel_and_sdist_include_license_readme_tiktoken_and_entrypoints(tmp_path):
    dist_dir = tmp_path / "dist"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--outdir",
            str(dist_dir),
            "--no-isolation",
        ],
        cwd=str(PKG),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        # Fall back to uv build when the build module is unavailable.
        completed = subprocess.run(
            ["uv", "build", "--out-dir", str(dist_dir), "--no-build-isolation"],
            cwd=str(PKG),
            capture_output=True,
            text=True,
            check=False,
        )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    wheels = sorted(dist_dir.glob("*.whl"))
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    assert len(wheels) == 1
    assert len(sdists) == 1

    with zipfile.ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
        metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = archive.read(metadata_name).decode("utf-8")
        entry_name = next(
            name for name in names if name.endswith(".dist-info/entry_points.txt")
        )
        entry_points = archive.read(entry_name).decode("utf-8")
    assert any("coreenrich/data/tiktoken/" in name for name in names)
    assert "GSEA-MSigDB" in metadata
    assert {
        part.strip()
        for part in Parser().parsestr(metadata)["Requires-Python"].split(",")
    } == {">=3.11", "<3.12"}
    for needle in (
        "coreenrich =",
        "coreenrich-runtime =",
        "coreenrich-self-assess =",
        "coreenrich-skill =",
        "coreenrich-gui =",
    ):
        assert needle in entry_points

    with tarfile.open(sdists[0], "r:gz") as archive:
        sdist_names = set(archive.getnames())
    assert any(name.endswith("/LICENSE") for name in sdist_names)
    assert any(name.endswith("/README.md") for name in sdist_names)


def test_installed_distribution_exposes_public_entry_points():
    try:
        dist = importlib.metadata.distribution("coreenrich")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("coreenrich is not installed into this interpreter")
    names = {ep.name for ep in dist.entry_points}
    for name in (
        "coreenrich",
        "coreenrich-runtime",
        "coreenrich-self-assess",
        "coreenrich-skill",
        "coreenrich-gui",
    ):
        assert name in names
