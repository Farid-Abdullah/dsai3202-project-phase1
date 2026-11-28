"""same_input_check.py - does the deployment answer exactly as the registered model does?

    python3 phase2/project/same_input_check.py [--deployment blue]

Adapted from DSAI3202 Lab-10 project/same_input_check.py (Lecture 10, slide 21): the same fixed rows on both
sides, matched by id. Kept: the registered version is downloaded and loaded on this VM; the rows go to the
deployment you name; SAME needs every id matched, every probability within the tolerance, every label equal and
the endpoint naming the registered version. Changed: the 500 fixed rows are the hash-chosen TEST rows written by
the training job (evidence/phase2/deployment/inputs.json), so this VM does not need to read the lake; the job's
own answers from the reloaded saved model are compared as a third column; tolerance 1e-6 because score.py
rounds to 6 decimals (max rounding error 5e-7).
"""
import argparse
import json

import numpy as np
import pandas as pd

from p2_common import EVIDENCE, MODEL, Endpoint, deployed_version, load_fixed_inputs, local_model, save

TOLERANCE = 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deployment", default="blue")
    a = ap.parse_args()
    ep = Endpoint()
    version = deployed_version(ep.name, a.deployment)
    model = local_model(MODEL, version)
    cols = [str(c) for c in model.feature_names_in_]
    rows = load_fixed_inputs()["data"]
    X = pd.DataFrame([{c: r[c] for c in cols} for r in rows], columns=cols)
    for c in cols:
        if c != "category_l1":
            X[c] = pd.to_numeric(X[c]).astype(float)
    ids = [r["id"] for r in rows]
    local = pd.DataFrame({"id": ids, "p_local": model.predict_proba(X)[:, 1], "y_local": model.predict(X)})

    got, served = [], set()
    for s in range(0, len(rows), 100):
        status, body, by, _ = ep.post({"data": rows[s:s + 100]}, deployment=a.deployment)
        if status != 200:
            raise SystemExit(f"batch {s // 100 + 1}: HTTP {status} {body}")
        served.add(body["model"])
        got += [{"id": i, "p_endpoint": p, "y_endpoint": y}
                for i, p, y in zip(body["ids"], body["probabilities"], body["predictions"])]
    both = local.merge(pd.DataFrame(got), on="id", how="inner")
    job = json.loads((EVIDENCE / "expected.json").read_text())
    both = both.merge(pd.DataFrame({"id": job["ids"], "p_job": job["probabilities"]}), on="id", how="left")
    both["diff"] = (both.p_local - both.p_endpoint).abs()
    max_diff = float(both["diff"].max())
    agree = int((both.y_local == both.y_endpoint).sum())
    job_diff = float((both.p_local - both.p_job).abs().max())
    same = (len(both) == len(rows) and max_diff <= TOLERANCE and agree == len(both)
            and served == {f"{MODEL}:{version}"})
    print(both.head(8).to_string(index=False))
    print(f"matched by id        : {len(both)} of {len(rows)}")
    print(f"largest |difference| : {max_diff:.2e}   (tolerance {TOLERANCE:g}, score.py rounds to 6 decimals)")
    print(f"labels that agree    : {agree} of {len(both)}")
    print(f"local vs training job: {job_diff:.2e}  (same saved model, reloaded in the job)")
    print(f"answered by          : {sorted(served)}")
    print(f"RESULT: {'SAME - the deployment answers as the registered model does' if same else 'DIFFERENT'}")
    save(f"same_input_{a.deployment}.json", {
        "model": f"{MODEL}:{version}", "deployment": a.deployment, "rows": len(rows), "matched_by_id": len(both),
        "max_abs_diff": max_diff, "tolerance": TOLERANCE, "labels_agree": agree,
        "local_vs_job_max_abs_diff": job_diff, "endpoint_model": sorted(served),
        "result": "SAME" if same else "DIFFERENT", "rows_compared": both.head(20).to_dict("records")})


if __name__ == "__main__":
    main()
