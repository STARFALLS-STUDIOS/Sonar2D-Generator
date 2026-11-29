import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.13.1"
NOTEBOOK = ROOT / "Soñar2D Generator_AI_Colab.ipynb"


def test_project_identity_and_version_are_current():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'name = "sonar2d-generator"' in pyproject
    assert 'license = "GPL-3.0-only"' in pyproject
    assert 'License :: OSI Approved' not in pyproject
    assert f'version = "{VERSION}"' in pyproject
    package_init = (ROOT / "sonar2d_generator" / "__init__.py").read_text(encoding="utf-8")
    assert f'__version__ = "{VERSION}"' in package_init
    assert f"version: {VERSION}" in citation
    assert f"Soñar2D Generator v{VERSION}" in app


def test_colab_notebook_targets_the_real_repository_and_filename():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert 'https://github.com/STARFALLS-STUDIOS/Sonar2D-Generator.git' in sources
    assert "YOUR_USERNAME" not in sources
    assert "YOUR_REPO" not in sources
    assert ("MODEL_" + "LICENSES.md") not in sources
    assert notebook["metadata"]["colab"]["name"] == NOTEBOOK.name
    assert "launch(share=True" in sources  # Colab explicitly exposes its UI link.


def test_manifest_references_existing_release_files():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    for required in (
        "README.md", "LICENSE-CODE", "LICENSE-ASSETS", "NOTICE.md",
        "README-LICENSING.md", "CITATION.cff", "pyproject.toml",
        "Soñar2D*ipynb",
    ):
        assert required in manifest
    assert (ROOT / "Soñar2D Generator_AI_Colab.ipynb").is_file()
    assert "include LICENSE NOTICE.md" not in manifest


def test_no_dangling_removed_model_license_document_references():
    excluded = {"CHANGELOG.md"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.name in excluded:
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache", "build", "dist"} for part in path.parts):
            continue
        if path.suffix.lower() not in {".md", ".py", ".ipynb", ".txt", ".toml", ".yml", ".cff", ".in"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        assert ("MODEL_" + "LICENSES.md") not in text, f"Dangling model-license reference in {path.relative_to(ROOT)}"


def test_readme_relative_links_resolve():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith(("https://", "http://", "mailto:", "#")):
            continue
        target_path = target.split("#", 1)[0]
        if target_path:
            assert (ROOT / target_path).exists(), f"Broken README link: {target}"

def test_local_launcher_does_not_create_public_share_link_by_default():
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    main_block = app_source.split('if __name__ == "__main__":', 1)[1]
    assert "launch(share=True)" not in main_block
    assert "launch()" in main_block

