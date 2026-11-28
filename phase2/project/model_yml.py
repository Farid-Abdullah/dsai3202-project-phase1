"""model_yml.py - write the registration file for one run, from what the run logged.

    python3 phase2/project/model_yml.py <job-name> <version>      # writes phase2/project/model-v<version>.yml

Adapted from DSAI3202 Lab-9 project/model_yml.py. Kept: nothing is typed by hand - the data hash, split id,
threshold and metrics come from the run's own MLflow params/metrics, and the data asset from the job's inputs;
registration refuses a run without retained-data lineage; path azureml://jobs/<run>/outputs/artifacts/paths/model/.
Changed: project tags (git commit, test metrics of model AND baseline, hypothesis verdict, limitations).
You still run `az ml model create`.
"""
import argparse
import json
import re
import subprocess

from aml_common import WEEK, connect


def az_json(*args):
    out = subprocess.run(["az", "ml", "job", "show", "-n", *args, "-o", "json"], capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout) if out.returncode == 0 and out.stdout.strip() else {}


def data_asset_of(run_id: str) -> str:
    path = str(((az_json(run_id).get("inputs") or {}).get("data") or {}).get("path") or "")
    m = re.search(r"azureml:([\w-]+):(\d+)$", path) or re.search(r"data/([\w-]+)/versions/(\d+)", path)
    return f"{m.group(1)}:{m.group(2)}" if m else "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("version")
    args = ap.parse_args()
    _, client = connect()
    run = client.get_run(args.run)
    p, m = run.data.params, run.data.metrics
    asset = data_asset_of(args.run)
    if asset == "unknown" or not p.get("data_sha256") or not p.get("split_id"):
        raise SystemExit("Run lacks retained data/split lineage. Recreate it with phase2/project/train.py before registering")
    if float(p.get("sample_frac", "0") or 0) > 0:
        raise SystemExit("This is a PILOT run (sample_frac > 0). Register the full run: 03_train.sh full")
    rnd = lambda k, d=4: str(round(m[k], d)) if k in m else "not logged"
    t = {
        "git_commit": p.get("git_commit", "unknown"),
        "training_run": args.run,
        "data_asset": asset,
        "data_sha256": p.get("data_sha256", ""),
        "feature_set": p.get("feature_set", ""),
        "feature_set_version": p.get("feature_set", "").split(":")[-1],
        "features": p.get("features", ""),
        "excluded_features": p.get("excluded_features", ""),
        "split_id": p.get("split_id", ""),
        "split_rule": p.get("split_rule", ""),
        "test_membership_sha256": p.get("test_membership_sha256", ""),
        "seed": p.get("seed", ""),
        "model": "xgboost in sklearn Pipeline (median imputer + missing indicators + one-hot), FixedThresholdClassifier",
        "hyperparameters": f"max_depth={int(m.get('best_max_depth', 0))}, n_trees={int(m.get('best_n_trees', 0))}, "
                           f"learning_rate={p.get('learning_rate')}, subsample=0.8, colsample_bytree=0.8",
        "threshold": rnd("threshold", 6),
        "test_roc_auc": rnd("test_xgboost_roc_auc"),
        "test_pr_auc": rnd("test_xgboost_pr_auc"),
        "test_f1": rnd("test_xgboost_f1"),
        "baseline_test_roc_auc": rnd("test_baseline_product_rate_roc_auc"),
        "test_auc_gain": rnd("test_auc_gain"),
        "auc_gain_ci95": f"[{rnd('auc_gain_ci95_low')}, {rnd('auc_gain_ci95_high')}]",
        "hypothesis_supported": str(bool(m.get("hypothesis_supported", 0))),
        "latency_p95_ms": rnd("latency_p95_ms", 2),
        "limitations": "Nov-2019 only; 14-16 Nov excluded (no purchases logged); input = computed features from "
                       "pipeline/04_features; tested on 25-30 Nov only",
        "stage": "candidate",
    }
    desc = f"Cart-to-purchase conversion (XGBoost) on {asset}, threshold {t['threshold']}. From run {args.run}."
    lines = ["$schema: https://azuremlschemas.azureedge.net/latest/model.schema.json",
             "name: cart-conversion", f"version: {args.version}", "type: mlflow_model",
             f"path: azureml://jobs/{args.run}/outputs/artifacts/paths/model/",
             f"description: {json.dumps(desc)}", "tags:"]
    lines += [f"  {k}: {json.dumps(str(v))}" for k, v in t.items()]
    out = WEEK / "project" / f"model-v{args.version}.yml"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out.relative_to(WEEK.parent)} - now run: az ml model create -f {out.relative_to(WEEK.parent)}")


if __name__ == "__main__":
    main()
