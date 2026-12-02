"""Public release assembly checks the archive-derived results before publishing."""
import hashlib
import json

import pytest

from scripts import manuscript_release as release


@pytest.mark.parametrize("damage", ["missing image", "extra image", "changed pixels", "wrong table"])
def test_failed_replay_preserves_published_outputs(tmp_path, monkeypatch, damage):
    digest = hashlib.sha256(b"current figure").hexdigest()
    reference = tmp_path / "manuscript_figures.sha256"
    reference.write_text(f"{digest}  panel.png\n")
    tables = {"experiment": [["0.750"]]}
    (tmp_path / "manuscript_tables.json").write_text(json.dumps(tables))
    monkeypatch.setattr(release, "REFERENCE", reference)

    def render(root, analysis, figures):
        if damage != "missing image":
            (figures / "panel.png").write_bytes(b"other figure" if damage == "changed pixels" else b"current figure")
        if damage == "extra image":
            (figures / "obsolete.png").write_bytes(b"diagnostic")
        return {"experiment": [["0.751"]]} if damage == "wrong table" else tables

    monkeypatch.setattr(release, "rebuild", render)
    figures = tmp_path / "paper" / "figures"
    figures.mkdir(parents=True)
    (figures / "panel.png").write_bytes(b"previous release")
    with pytest.raises(ValueError, match="differ"):
        release.main(["--results-dir", str(tmp_path), "--verify-published"])
    assert (figures / "panel.png").read_bytes() == b"previous release"
    assert not (tmp_path / "paper" / "figure_sha256.json").exists()


def test_fresh_results_keep_observed_values(tmp_path, monkeypatch):
    reference = tmp_path / "manuscript_figures.sha256"
    reference.write_text("0" * 64 + "  panel.png\n")
    monkeypatch.setattr(release, "REFERENCE", reference)

    def render(root, analysis, figures):
        (figures / "panel.png").write_bytes(b"new measurement")
        return {"experiment": [["0.751"]]}

    monkeypatch.setattr(release, "rebuild", render)
    release.main(["--results-dir", str(tmp_path)])
    assert (tmp_path / "paper" / "figures" / "panel.png").read_bytes() == b"new measurement"
    assert json.loads((tmp_path / "paper" / "experimental_tables.json").read_text()) == {"experiment": [["0.751"]]}
