from pathlib import Path

from optimizer_bias.validate_output import verify_research_output


def test_orcd_relu_output_is_complete() -> None:
    root = Path(__file__).resolve().parents[1] / "outputs" / "orcd-full-a100"
    if not root.is_dir():
        return
    assert verify_research_output(root) == []


def test_rejects_empty_directory(tmp_path: Path) -> None:
    errors = verify_research_output(tmp_path)
    assert any("missing artifact" in message for message in errors)
