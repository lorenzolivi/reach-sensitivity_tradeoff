"""Precision for the mean score of independently fitted navigation readouts.

The fitting streams and evaluation streams are crossed, not 24 independent
replicates.  Primary score bands condition on the realized set of readouts and
use independent evaluation streams as their sampling units.  Between-fit
variation is retained separately; it is not removed by averaging predictions.
"""

import math
from rstlib.core.navigation_observations import requested_prefixes

import numpy as np
from scipy.stats import t as student_t

from rstlib.experiments.navigation_audit_reach import summarize_scores




def summarize_fit_scores(taus, fit_scores, threshold, *, primary_tau=3000., alpha=.05):
    """Summarize individual scores, with axes fit x test stream x time constant.

    Primary bands describe the mean score of this *realized* set of fits. They
    do not provide repeated-fitting-stream coverage. The independent trained
    network is the replication unit in later development/validation analyses,
    whose network-seeded fitting streams also vary across that unit.

    A separate crossed standard-error diagnostic adds the variances of row
    and column means. In an additive crossed random-effects model this includes
    the interaction contribution twice rather than falsely treating cells as
    independent. Its Student interval is approximate (few fitting streams),
    and never supplies a prefix threshold gate.
    """
    values = np.asarray(fit_scores, dtype=float)
    if (values.ndim != 3 or values.shape[0] < 2 or values.shape[1] < 2
            or values.shape[2] != len(taus) or not np.isfinite(values).all()):
        raise ValueError("fit precision requires finite fit x stream x tau scores with >=2 fits and streams")
    n_fits, n_streams, _ = values.shape
    # Average *scores*. Averaging predictions first would evaluate a different
    # ensemble whose squared error is generally smaller.
    by_stream = values.mean(axis=0)
    by_fit = values.mean(axis=1)
    report = summarize_scores(taus, by_stream, threshold, primary_tau=primary_tau, alpha=alpha)
    fit_sd = by_fit.std(axis=0, ddof=1)
    fit_se = fit_sd / math.sqrt(n_fits)
    test_se = by_stream.std(axis=0, ddof=1) / math.sqrt(n_streams)
    crossed_se = np.sqrt(fit_se ** 2 + test_se ** 2)
    diagnostic_df = min(n_fits - 1, n_streams - 1)
    diagnostic_quantile = float(student_t.ppf(1 - alpha / 2, diagnostic_df))
    for j, row in enumerate(report["scores"]):
        diagnostic_radius = diagnostic_quantile * crossed_se[j]
        row.update(fit_mean_scores=by_fit[:, j].tolist(),
            between_fit_standard_deviation=float(fit_sd[j]),
            fit_mean_standard_error=float(fit_se[j]),
            conditional_test_standard_error=float(test_se[j]),
            approximate_crossed_standard_error=float(crossed_se[j]),
            approximate_crossed_pointwise_interval=[float(row["mean"] - diagnostic_radius),
                                                   float(row["mean"] + diagnostic_radius)])
    report.update(contract="navigation_mean_individual_fit_scores",
        n_fits=n_fits, n_test_streams=n_streams, fit_scores=values.tolist(),
        fit_mean_scores=by_fit.tolist(),
        score_aggregation="equal mean of individual readout scores over fits and shared evaluation streams; predictions are not ensembled",
        precision_scope="conditional on this frozen network and the realized fitted readouts; primary bands include evaluation-stream variation but exclude repeated-fitting-stream and training-seed variation",
        between_fit_scope="spread of fit-specific mean scores on shared evaluation streams; three fits do not establish a universal square-root-three reduction",
        crossed_uncertainty_diagnostic=dict(
            method="sqrt(var(fit means)/n_fits + var(test-stream means)/n_test_streams)",
            degrees_of_freedom=diagnostic_df,
            interval_method="approximate pointwise Student t with the smaller row/column degrees of freedom",
            scope="descriptive crossed random-effects diagnostic; interaction variance counted twice in expectation; not a primary threshold gate or guaranteed coverage statement"),
        requested_prefix_attainment=requested_prefixes(report["scores"]))
    return report
