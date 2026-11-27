"""Fixed-horizon Exp0 inference and exact, assumption-explicit sample planning."""

import math


REPLICATION_CONTRACT = "common_horizon_adverse_signs"
DEFAULT_SEED = 203609250
DEFAULT_REPLICAS = 32
REPLICA_SEED_STRIDE = 100000


def replica_seed(cfg, replica):
    return cfg["seed"] + replica * cfg.get("replica_seed_stride", 1)


def seed_ranges_overlap(first, second):
    def ranges(cfg):
        span = cfg["train_steps"] + 2*cfg["measurement_steps"] + max(cfg["response_times"])
        return [(replica_seed(cfg,r), replica_seed(cfg,r)+span) for r in range(cfg["replicas"])]
    return any(a <= d and c <= b for a,b in ranges(first) for c,d in ranges(second))


def primary_time(cfg):
    contract = cfg.get("inference_contract")
    if contract is None:
        return max(cfg["response_times"])
    if contract != REPLICATION_CONTRACT:
        raise ValueError("unknown decoupling inference contract")
    time = cfg["primary_response_time"]
    if time not in cfg["response_times"]:
        raise ValueError("common primary response time must be an archived observation")
    return time


def sign_p(positive, negative):
    n = positive + negative
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n)


def missing_sign_bounds(positive, negative, tied, missing):
    """Maximize the exact two-sided p over all positive/negative/tied assignments."""
    if any(not isinstance(x, int) or x < 0 for x in (positive, negative, tied, missing)):
        raise ValueError("sign counts must be nonnegative integers")
    maximum = max(sign_p(positive + p, negative + m)
                  for p in range(missing + 1) for m in range(missing - p + 1))
    return dict(n_positive=positive, n_negative=negative, n_tied=tied, n_missing=missing,
                n_planned=positive + negative + tied + missing,
                p_observed=sign_p(positive, negative), p_worst=maximum,
                minimum_positive_minus_negative=positive - negative - missing,
                scope="directional sign inference only; no bound on missing continuous effects")


def missing_sign_sensitivity(values):
    counts = [0, 0, 0, 0]
    for value in values:
        if value is None or not math.isfinite(value):
            counts[3] += 1
        elif math.isclose(value, 0., abs_tol=1e-12):
            counts[2] += 1
        else:
            counts[0 if value > 0 else 1] += 1
    return missing_sign_bounds(*counts)


def planning_table(candidates=(16, 20, 24, 32), probabilities=(.8, .9, .95),
                   reliability=.9, alpha=.05, family_size=3):
    """Exact marginal power; union-bound joint guarantee needs no cross-test independence.

    At the maximum tolerated missing count, all missing signs oppose the claim.
    Resolved, non-tied signs are iid Bernoulli(p) across seeds. These are
    planning assumptions, not estimates of failure probability or achieved power.
    """
    if not 0 < reliability <= 1 or not 0 < alpha < 1 or family_size < 1:
        raise ValueError("invalid planning declaration")
    output = []
    for n in candidates:
        required = math.ceil(reliability * n)
        missing = n - required
        accepting = [k for k in range(required + 1)
                     if k > n - k and sign_p(k, n - k) < alpha / family_size]
        for probability in probabilities:
            if not 0 < probability < 1:
                raise ValueError("planning sign probability must lie in (0,1)")
            power = sum(math.comb(required, k) * probability**k * (1 - probability)**(required - k)
                        for k in accepting)
            output.append(dict(replicas=n, required_resolved=required, adverse_missing=missing,
                               favorable_sign_probability=probability, marginal_power=power,
                               joint_power_lower_bound=max(0., 1 - family_size * (1 - power))))
    return output


def plan(cfg):
    rows = planning_table(candidates=tuple(sorted({16, 20, 24, 32, cfg["replicas"]})),
                          reliability=cfg["minimum_resolution_fraction"], alpha=cfg["alpha"])
    selected = next(r for r in rows if r["replicas"] == cfg["replicas"]
                    and r["favorable_sign_probability"] == .9)
    return dict(contract=REPLICATION_CONTRACT, common_primary_time=primary_time(cfg),
                planned_seeds=cfg["replicas"], selected_scenario=selected, scenarios=rows,
                target_joint_power=.8, meets_planning_target=selected["joint_power_lower_bound"] >= .8,
                maximum_optimizer_updates=cfg["budget"]["maximum_optimizer_updates"],
                assumptions="At least 90% resolved per contrast; iid non-tied signs across seeds; "
                "p=0.9 for each of three contrasts in the selected scenario. Missing signs are adverse. "
                "Bonferroni rejection implies Holm rejection; the union bound allows arbitrary "
                "dependence between contrasts. No power guarantee if these assumptions fail. "
                "The bound concerns the three sign tests, not the negative-route interval check, "
                "derivative qualification or Experiment 1 joint success.")
