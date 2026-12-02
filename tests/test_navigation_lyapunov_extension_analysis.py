"""Small synthetic checks; no networks or experimental trajectories are run."""
import copy
from pathlib import Path

import numpy as np
import pytest

from rstlib.analysis import navigation_lyapunov_extension as analysis
from rstlib.core import navigation_storage as storage


def _rows(*, crossing=False, incompatible=False):
    rows = []
    settings = dict(trajectories=4, tangent_orientations=2, scored_steps=64)
    for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
        candidate = f"c{a}{b}"
        for seed in range(3):
            chi = np.array([(-.2 + .3*a + .02*b if crossing else -.5 + .1*a + .07*b)
                            + .001*seed + .0001*t for t in range(4)])
            beta = (np.full(4, .5 + .2*a) if incompatible else 1 + 2*chi)
            retention = chi - .03
            trajectories = [dict(trajectory=t, beta_hat=float(beta[t]), late_exponent=float(chi[t]),
                retention_exponent=float(retention[t]), fit=dict(numerical_resolved=True, family_adequate=True))
                for t in range(4)]
            point = dict(scored_steps=64, late_trajectory_exponents=chi.tolist(), late_exponent=float(chi.mean()),
                         late_standard_error=float(chi.std(ddof=1)/2), paired_orientation_spread=0., diagnostic_radius=.001)
            rows.append(dict(candidate_id=candidate, seed=seed, kappa_act=float(np.exp(a)), eta_G=float(np.exp(b)),
                status="measured", converged=True,
                sign_resolution="negative_diagnostic" if chi.mean() < 0 else "positive_diagnostic", settings=settings,
                late_exponent=float(chi.mean()), convergence=[point],
                matched_spectrum=dict(window_start=32, window_stop=64, trajectories=trajectories,
                                      pooled_fit=dict(beta_hat=float(beta.mean())))))
    return rows


def _plan(rows):
    return dict(contract=analysis.CONTRACT, recipe=rows[0]["settings"],
                protocol=dict(closure=dict(bootstrap_replicates=64, bootstrap_seed=8)),
                selected_origins=[{k: r[k] for k in ("candidate_id", "seed", "kappa_act", "eta_G")} for r in rows])


def _archive(path, rows, **plan_updates):
    path.mkdir()
    plan = _plan(rows)
    plan.update(plan_updates)
    identity = dict(plan=plan, sources={"synthetic": "test"})
    augmented = []
    for original in rows:
        row = copy.deepcopy(original)
        fields = {k: row[k] for k in ("candidate_id", "seed", "kappa_act", "eta_G")}
        provenance = dict(model_sha256="model", manifest_sha256="manifest")
        job_identity = dict(extension=identity, origin=provenance, **fields, measurement_model_sha256="measured_model")
        directory = path / "measurements" / f"{row['candidate_id']}_s{row['seed']}"
        directory.mkdir(parents=True)
        np.savez_compressed(directory / "tiny.npz", values=np.ones(2))
        state = dict(result=copy.deepcopy(row), _elapsed_seconds=0.,
                     _artifacts={"tiny.npz": storage._sha_file(directory / "tiny.npz")})
        storage.atomic_write_json_gz(directory / "terminal.json.gz",
            dict(identity_sha256=analysis._digest(job_identity), state_sha256=analysis._digest(state), state=state))
        row.update(measurement_identity=job_identity, source_model_sha256="model",
                   measurement_model_sha256="measured_model", origin_provenance=provenance,
                   model_unchanged=True, native_seed=row["seed"] + 90000000, elapsed_seconds=0.)
        augmented.append(row)
    for name, data in (("extension_identity", identity), ("plan", plan), ("results", augmented)):
        storage.atomic_write_json_gz(path / (name + ".json.gz"), data)
    storage.atomic_write_json_gz(path / "summary.json.gz", dict(status="complete", contract=analysis.CONTRACT,
        identity_sha256=analysis._digest(identity), plan_sha256=analysis._digest(plan), results_sha256=analysis._digest(augmented)))
    return augmented


def test_paired_joint_bootstrap_preserves_exact_linear_relation_without_boundary_claim():
    rows = _rows()
    report = analysis.closure_assessment(_plan(rows), rows)
    assert report["analyzed_paired_seeds"] == [0, 1, 2]
    assert report["status"] == "preliminary_finite_chart_diagnostics"
    assert report["boundary_reduction_status"] == "unresolved"
    assert report["zero_crossings"] == []
    cell, = report["finite_difference_cells"]
    assert abs(cell["determinant"]) < 1e-14
    for result in cell["slope_by_direction"].values():
        assert result["slope"] == pytest.approx(2.)
        assert result["slope_interval"] == pytest.approx([2., 2.])
    assert all(r["paired_networks"] == 3 for r in report["controls"])


def test_actual_cross_control_incompatibility_is_reported():
    rows = _rows(incompatible=True)
    report = analysis.closure_assessment(_plan(rows), rows)
    cell, = report["finite_difference_cells"]
    assert cell["status"] == "finite_cell_discrepancy"
    assert cell["determinant_interval"][0] > 0
    assert "curvature" in report["theorem_scope"]


def test_resolved_sign_bracket_reports_interpolation_without_certifying_theorem():
    rows = _rows(crossing=True)
    report = analysis.closure_assessment(_plan(rows), rows)
    assert report["zero_crossings"]
    assert all(c["interpolated_beta_at_zero_interval"] == pytest.approx([1., 1.]) for c in report["zero_crossings"])
    assert all(c["alignment_status"] == "within_declared_margin" for c in report["zero_crossings"])
    assert report["boundary_reduction_status"] == "unresolved"


def test_sampling_interval_does_not_override_unresolved_sign_diagnostics():
    rows = _rows(crossing=True)
    for row in rows:
        row["sign_resolution"] = "unresolved"
    report = analysis.closure_assessment(_plan(rows), rows)
    assert report["zero_crossings"] == []
    assert report["boundary_reduction_status"] == "unresolved"


def test_unresolved_network_excludes_whole_paired_seed_but_remains_reported():
    rows = _rows()
    rows[0]["converged"] = False
    report = analysis.closure_assessment(_plan(rows), rows)
    assert len(report["networks"]) == 12
    assert report["excluded_paired_seeds"] == [0]
    assert report["analyzed_paired_seeds"] == [1, 2]
    assert report["status"] == "unresolved"
    assert not report["networks"][0]["closure_eligible"]


def test_load_archive_verifies_all_chunk_hashes(tmp_path):
    source = tmp_path / "source"
    _archive(source, _rows())
    plan, rows, provenance = analysis.load_archive(source)
    assert len(rows) == len(plan["selected_origins"]) == 12
    assert len(provenance["terminal_sha256"]) == 12
    chunk = source / "measurements" / "c00_s0" / "tiny.npz"
    chunk.write_bytes(b"changed")
    with pytest.raises(storage.CheckpointIntegrityError, match="artifact checksum"):
        analysis.load_archive(source)


def test_paper_summary_counts_networks_before_filtering_and_pairs_eligibility_by_seed():
    rows = _rows()
    rows[0]["converged"] = False
    rows[1]["matched_spectrum"]["trajectories"][0]["fit"]["family_adequate"] = False
    for row in rows:
        row["convergence"][-1]["convergence_checks"] = {"disjoint_block_drift": row["converged"]}
    controls = sorted({r["candidate_id"] for r in rows})
    summary = analysis._paper_sample(rows, controls, 13)
    assert (summary["planned_networks"], summary["negative_late_estimates"]) == (13, 12)
    assert summary["final_check_pass_counts"] == {"disjoint_block_drift": 11}
    assert summary["converged_networks"] == 11
    assert summary["converged_with_adequate_spectra"] == 10
    assert summary["fully_qualified_paired_seeds"] == [2]
    ratios = [np.mean([r["late_exponent"]/r["retention_exponent"]
                        for r in row["matched_spectrum"]["trajectories"]]) for row in rows]
    assert summary["median_network_retention_ratio"] == pytest.approx(np.median(ratios))
    assert summary["converged_retention_ratio_range"] == pytest.approx([min(ratios[1:]), max(ratios[1:])])


def test_redigested_aggregate_cannot_change_terminal_result(tmp_path):
    source = tmp_path / "source"
    rows = _archive(source, _rows())
    rows[0]["late_exponent"] = 99.
    storage.atomic_write_json_gz(source / "results.json.gz", rows)
    summary = storage.read_json(source / "summary.json.gz")
    summary["results_sha256"] = analysis._digest(rows)
    storage.atomic_write_json_gz(source / "summary.json.gz", summary)
    with pytest.raises(storage.CheckpointIntegrityError, match="terminal receipt"):
        analysis.load_archive(source)


def test_analysis_refuses_measurement_output_and_unrelated_files(tmp_path, monkeypatch):
    source = tmp_path / "source"
    _archive(source, _rows())
    for output in (source, source.parent, source / "measurements", source / "measurements" / "plots", source / "other"):
        with pytest.raises(ValueError, match="disjoint"):
            analysis.analyze(source, output)
    output = tmp_path / "output"
    output.mkdir()
    (output / "keep.txt").write_text("unrelated")
    with pytest.raises(ValueError, match="empty output"):
        analysis.analyze(source, output)
    assert (output / "keep.txt").read_text() == "unrelated"


@pytest.mark.parametrize("relative", ["analysis", "analysis/closure"])
def test_analysis_accepts_dedicated_tree_without_changing_measurements(tmp_path, monkeypatch, relative):
    source = tmp_path / "source"
    _archive(source, _rows())
    original = {p: storage._sha_file(p) for p in source.rglob("*") if p.is_file()}
    monkeypatch.setattr(analysis, "_figures", lambda *args: [])
    output = source / relative
    first = analysis.analyze(source, output)
    assert analysis.analyze(source, output) == first
    assert storage.read_json(output / "lyapunov_extension_analysis_sources.json.gz")["status"] == "complete"
    assert all(storage._sha_file(path) == digest for path, digest in original.items())


def test_analysis_directory_symlink_cannot_target_measurement_files(tmp_path):
    source = tmp_path / "source"
    _archive(source, _rows())
    (source / "analysis").symlink_to(source / "measurements", target_is_directory=True)
    with pytest.raises(ValueError, match="disjoint"):
        analysis.analyze(source, source / "analysis")


@pytest.mark.parametrize("parent_kind", ["source", "development_evidence"])
def test_analysis_cannot_write_into_original_or_calibration_parent(tmp_path, parent_kind):
    source = tmp_path / "extension"
    parent = tmp_path / "original_parent"
    update = {parent_kind: str(parent) if parent_kind == "source" else dict(archive=str(parent))}
    _archive(source, _rows(), **update)
    with pytest.raises(ValueError, match="original parent archives"):
        analysis.analyze(source, parent / "plots")
    assert not parent.exists()


def test_report_only_export_and_repeat_are_owned(tmp_path, monkeypatch):
    source = tmp_path / "source"
    _archive(source, _rows())
    monkeypatch.setattr(analysis, "_figures", lambda *args: [])
    output = tmp_path / "output"
    first = analysis.analyze(source, output)
    second = analysis.analyze(source, output)
    assert first == second
    assert storage.read_json(output / "lyapunov_extension_analysis_sources.json.gz")["status"] == "complete"
    assert storage.read_json(output / "lyapunov_extension_analysis.json.gz")["optimizer_updates"] == 0


@pytest.mark.parametrize("settings", [{"bootstrap_replicates": True}, {"confidence_level": 1.},
    {"beta_boundary_tolerance": -1}, {"unknown": 1}])
def test_invalid_closure_settings(settings):
    with pytest.raises(ValueError):
        analysis.closure_settings(dict(closure=settings))
