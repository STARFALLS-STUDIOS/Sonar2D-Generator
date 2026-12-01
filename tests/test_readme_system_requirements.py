from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_documents_core_and_optional_ai_system_requirements():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## System requirements" in readme
    for required in (
        "CPython 3.10–3.14",
        "GTK 4",
        "libadwaita",
        "8 GB RAM",
        "16 GB RAM",
        "50 GB",
        "Wan image-to-video and Wan Control",
        "16 GB or more dedicated GPU memory",
        "NVIDIA",
        "AMD",
        "Apple MPS",
        "OpenCL image processing",
        "Godot",
    ):
        assert required in readme


def test_readme_does_not_claim_cpu_support_for_wan_video():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## System requirements", 1)[1].split("## Official Linux executable package", 1)[0]
    assert "CPU inference is intentionally not used" in section
    assert "not a guarantee or universal minimum" in section
