"""Read-only completed longer-reach archives and their terminal receipts."""
from pathlib import Path

from rstlib.core import navigation_storage as storage
from rstlib.core.rnn_navigation import content_hash

CONTRACT = "saved_origin_longer_reach_extension_v1"


def load(source):
    source = Path(source).resolve()
    names = ("plan", "summary", "results", "reach_extension_identity")
    values = {name: storage.read_json(source/(name+".json.gz")) for name in names}
    plan, summary, rows, identity = (values[name] for name in names)
    if (plan.get("contract") != CONTRACT or summary.get("contract") != CONTRACT
            or summary.get("status") != "complete" or identity.get("plan") != plan
            or summary.get("plan_sha256") != content_hash(plan)
            or summary.get("results_sha256") != content_hash(rows)
            or summary.get("identity_sha256") != content_hash(identity)):
        raise storage.CheckpointIntegrityError("reach extension identity or summary differs")
    planned = {(r["candidate_id"], r["seed"]): r for r in plan["planned_origins"]}
    actual = [(r["candidate_id"], r["seed"]) for r in rows]
    selection = plan["settings"]["selection"]
    seeds = {s for _, s in planned}
    expected = {(c, s) for c in selection["candidate_ids"] for s in seeds}
    if (not planned or len(planned) != len(plan["planned_origins"]) or len(actual) != len(set(actual))
            or set(actual) != set(planned) or set(planned) != expected
            or (selection["seed_count"] is not None and len(seeds) != selection["seed_count"])
            or summary.get("planned_origins") != len(planned)):
        raise storage.CheckpointIntegrityError("reach extension omitted or duplicated planned cases")
    for row in rows:
        fields = planned[row["candidate_id"], row["seed"]]
        if (any(row.get(k) != v for k, v in fields.items()) or row.get("recipe") != plan["settings"]["readout"]
                or row.get("status") not in ("complete", "numerical_failure", "unavailable_parent_origin")):
            raise storage.CheckpointIntegrityError("reach extension case metadata or recipe differs")
        if row["status"] == "unavailable_parent_origin":
            if row.get("origin_model_sha256"):
                raise storage.CheckpointIntegrityError("available origin reported as unavailable")
        elif any(row.get(k) != row.get("origin_model_sha256") for k in ("model_sha256_before", "model_sha256_after")):
            raise storage.CheckpointIntegrityError("reach extension model identity differs")
        folder = source/"measurements"/f"{row['candidate_id']}_s{row['seed']}"
        receipt = storage.read_json(folder/"terminal.json.gz")
        expected = dict(reach_extension=identity, **fields)
        state = receipt["state"]
        if (receipt.get("identity_sha256") != content_hash(expected)
                or receipt.get("state_sha256") != content_hash(state)
                or any(row.get(k) != v for k, v in state.get("result", {}).items())
                or not state.get("result")):
            raise storage.CheckpointIntegrityError("reach extension result differs from committed measurement")
    return values
