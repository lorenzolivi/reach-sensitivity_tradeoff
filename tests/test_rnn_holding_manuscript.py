"""Reproduce the maintenance comparison using the controls actually nominated."""
from rstlib.analysis import rnn_holding_manuscript as paper
from rstlib.analysis.plot_rnn_response import kernel_contrasts
from rstlib.core.rnn_holding import campaign_seeds


def test_other_nominations_and_incomplete_reach_in_primary_only_run(tmp_path, monkeypatch):
    cfg = dict(seed=101, evaluation_seeds=1, control_values=[.003, .009, .027, .081],
               confidence=.95, bootstrap=20, command_block_steps=50, blocks_per_phase=16,
               command_hold_blocks=12, beta_resolution_floor=.01, epsilon_kl=.01, tau_min=10, tau_max=120000,
               kernel_taus=[1000, 3000], reach_primary_taus=[1000, 3000])
    seed, = campaign_seeds(cfg, "validation")
    selection = {s: dict(control_index=c, control_value=cfg["control_values"][c])
                 for s, c in (("rsb", 1), ("fisher", 2))}
    frozen = dict(selection=selection, command_budgets=dict(primary=dict(multiplier=1), secondary=None,
                                                           status="secondary_forecast_unresolved"))
    paper.write_json(tmp_path/"frozen_predictions.json", frozen)
    paper.write_json(tmp_path/"summary.json", dict(status="complete",
                     frozen_predictions_sha256=paper.digest(tmp_path/"frozen_predictions.json")))
    paper.write_json(tmp_path/"resolved_config.json", cfg)
    paper.write_json(tmp_path/"source_hashes.json", {})
    kernels = [dict(phase="validation", seed=seed, tau=tau, control_index=i, score=v)
               for tau in cfg["kernel_taus"] for i, v in enumerate([1., .2, .5, 0.])
               if (tau, i) != (3000, 2)]
    paper.write_csv(tmp_path/"kernel_curves.csv", kernels)
    paper.write_csv(tmp_path/"validation_origins.csv",
                    [dict(control_index=i, beta_hat=.1*i, seed=seed) for i in range(4)])
    paper.write_csv(tmp_path/"timeline.csv", [])
    paper.write_csv(tmp_path/"trials.csv", [])
    registered = dict(primary=dict(n_resolved=0), success_rates={}, contrasts={},
                      acquisition_ratio_summaries=[], secondary_kl_auc={},
                      training_safeguard_diagnostics=dict(groups=[], scope="unobserved"),
                      reach=kernel_contrasts(kernels, cfg, control_indices=(1, 2)))
    from rstlib.analysis import rnn_holding
    monkeypatch.setattr(rnn_holding, "analyze", lambda run_dir: registered)
    inputs = paper.Inputs(tmp_path)
    data = paper.build_analysis(inputs)
    assert [r["origin_beta"] for r in data["drift"]] == [.1, .2]
    assert data["reach"][0]["fisher_minus_rsb"] == .5 - .2
    assert data["reach"][1]["fisher_minus_rsb"] is None
    assert [item["n"] for item in data["summary"]["reach"]] == [1, 0]
    assert data["summary"]["persistence"] == {}
    assert "0 successful" in data["summary"]["persistence_scope"]
    assert list(data["budgets"]) == ["primary"]
    assert data["summary"]["secondary_budget_status"] == "secondary_forecast_unresolved"
    captured = {}
    def capture(fig, out, name, files):
        captured[name] = fig
        files.append(name)
    monkeypatch.setattr(paper, "save", capture)
    try:
        paper.render(inputs, data, tmp_path)
        legend = captured["exp2_control_legend.png"].legends[0]
        assert [t.get_text().split("=")[-1] for t in legend.get_texts()[:2]] == ["0.009$", "0.027$"]
        assert "exp2_tracking_secondary.png" not in captured
        assert len(captured["exp2_acquisition_times.png"].axes) == 1
    finally:
        for fig in captured.values():
            paper.plt.close(fig)
