"""Train the cart-to-purchase conversion model - Phase-2 version.

Adapted from DSAI3202 Lab-9 project/train.py (itself Lab-8's). Kept from the labs:
  - the data folder from --data, verified against its retained manifest (snapshot_fingerprint) before use;
  - a fixed, logged split rule with membership hashes (ml_contract.py);
  - one scikit-learn Pipeline holding the fitted preprocessing AND the model;
  - the decision threshold stored INSIDE the model with FixedThresholdClassifier, so the endpoint decides
    exactly like this run (Lab 9);
  - single-row latency, MLflow params/metrics, mlflow.sklearn.log_model(pipe, "model"), outputs/splits.json
    and outputs/environment.json.
Changed for this project (marked  # P2):
  - target `purchased`, 16 numeric point-in-time features + category_l1 (one-hot), weekday excluded;
  - split by cart_date (train <= 20 Nov, val 21-24 Nov, test 25-30 Nov, 14-16 Nov excluded) instead of fractions;
  - the Phase-0 baseline (product purchase rate in the training days) is fitted and evaluated in the same job;
  - XGBoost replaces logreg/rf; its depth and number of trees are chosen on VALIDATION (early stopping), and the
    threshold is chosen on validation (max F1). The test days are scored once, at the end;
  - test evidence for the hypothesis: ROC-AUC gain with a user-clustered bootstrap CI, per-day results,
    error slices and representative errors;
  - 500 fixed test rows and the reloaded model's answers are saved for the Lab-10 style same-input check.

Local run on any folder of parquet files with a _manifest.json:
    python train.py --data ./some_folder --max_depths 4 --bootstrap 100
"""
import argparse
import importlib.metadata
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier                                                          # P2

from ml_contract import (CATEGORICAL, DEFAULT_RULE, EXCLUDED, KEY_COLS, NULLABLE, NUMERIC, TARGET,  # P2
                         fixed_rows, ids, snapshot_fingerprint, split_frame, split_manifest)

FEATURES = NUMERIC + CATEGORICAL


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the cart-conversion model.")
    p.add_argument("--data", required=True, help="folder of parquet files (mounted by the job)")
    p.add_argument("--feature_set", default="project_features_v1:1", help="where the columns come from")
    p.add_argument("--git_commit", default="unknown")                                          # P2
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_end", default=DEFAULT_RULE["train_end"])                           # P2
    p.add_argument("--val_end", default=DEFAULT_RULE["val_end"])                               # P2
    p.add_argument("--exclude_dates", default=",".join(DEFAULT_RULE["exclude_dates"]))         # P2
    p.add_argument("--max_depths", default="4,6,8", help="XGBoost depths tried on validation")  # P2
    p.add_argument("--learning_rate", type=float, default=0.1)
    p.add_argument("--n_estimators", type=int, default=1000, help="upper bound; early stopping picks the number")
    p.add_argument("--early_stopping", type=int, default=50)
    p.add_argument("--baseline_smoothing", type=float, default=20.0)                           # P2
    p.add_argument("--bootstrap", type=int, default=1000)                                      # P2
    p.add_argument("--sample_frac", type=float, default=0.0,
                   help="0 = all rows. >0 = PILOT on a hash-chosen share of whole sessions")
    p.add_argument("--latency_rows", type=int, default=200, help="single-row predictions to time")
    return p.parse_args()


# --------------------------------------------------------------------------
# 1. Load: every parquet file under the folder (Lab 9, unchanged except columns)
# --------------------------------------------------------------------------
def load_folder(folder: str) -> pd.DataFrame:
    files = sorted(Path(folder).rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {folder} - is the data asset path right?")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    missing = [c for c in FEATURES + KEY_COLS + ["user_id", "cart_date", TARGET] if c not in df.columns]
    if missing:
        raise SystemExit(f"columns missing from the data: {missing}")
    print(f"loaded {len(df):,} rows from {len(files)} parquet file(s)")
    return df


def to_model_frame(df: pd.DataFrame) -> pd.DataFrame:                                          # P2
    out = df.copy()
    for c in NUMERIC:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    out["category_l1"] = out["category_l1"].fillna("unknown").astype(str)
    out[TARGET] = out[TARGET].astype("int64")
    out["cart_date"] = pd.to_datetime(out["cart_date"]).dt.strftime("%Y-%m-%d")
    return out


# --------------------------------------------------------------------------
# 2. The baseline from Phase 0: how often THIS product is bought after a cart  # P2
# --------------------------------------------------------------------------
class ProductRateBaseline:
    """Product's cart-to-purchase rate in the TRAINING days, smoothed towards its category's rate with m
    pseudo-carts (and the category towards the global rate). Unseen product -> category rate."""

    def __init__(self, m=20.0):
        self.m = m

    def fit(self, df):
        self.global_ = float(df[TARGET].mean())
        c = df.groupby("category_l1")[TARGET].agg(["sum", "size"])
        self.cat_ = ((c["sum"] + self.m*self.global_) / (c["size"] + self.m)).to_dict()
        p = df.groupby("product_id").agg(s=(TARGET, "sum"), n=(TARGET, "size"), cat=("category_l1", "first"))
        prior = p["cat"].map(self.cat_).fillna(self.global_)
        self.prod_ = ((p["s"] + self.m*prior) / (p["n"] + self.m)).to_dict()
        return self

    def predict_proba(self, df):
        cat = df["category_l1"].map(self.cat_).fillna(self.global_)
        return df["product_id"].map(self.prod_).fillna(cat).to_numpy(dtype=float)


# --------------------------------------------------------------------------
# 3. Preprocessing, fitted on training rows only, and the model with its threshold inside
# --------------------------------------------------------------------------
def make_prep(scale: bool) -> ColumnTransformer:
    # Median imputation + a missing indicator: a null rate means "no earlier cart", which is informative.
    num = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:   # logistic regression reference only
        num += [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("scale", StandardScaler())]
    return ColumnTransformer([
        ("num", Pipeline(num), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100, sparse_output=False),
         CATEGORICAL),
    ])


def xgb(args, depth, n_estimators, early_stopping=None):
    return XGBClassifier(n_estimators=n_estimators, learning_rate=args.learning_rate, max_depth=depth,
                         subsample=0.8, colsample_bytree=0.8, min_child_weight=5, tree_method="hist",
                         eval_metric="auc", early_stopping_rounds=early_stopping,
                         random_state=args.seed, n_jobs=-1)


def time_single_rows(pipe, X, n):
    """Model-compute latency only (Lab 9); Lab 10 / 06 measures client-observed HTTP latency."""
    rows = X.iloc[: min(n, len(X))]
    pipe.predict(rows.iloc[[0]])
    ms = []
    for i in range(len(rows)):
        t0 = time.perf_counter()
        pipe.predict(rows.iloc[[i]])
        ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(ms)), float(np.percentile(ms, 95)), len(ms)


# --------------------------------------------------------------------------
# 4. Metrics (purchase = the positive class)  # P2
# --------------------------------------------------------------------------
def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2*prec[:-1]*rec[:-1] / np.clip(prec[:-1]+rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def scores(y, p, thr):
    y = np.asarray(y).astype(int); pred = (np.asarray(p) >= thr).astype(int)
    return {"roc_auc": auc(y, p),
            "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
            "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1-1e-6), labels=[0, 1])),
            "threshold": float(thr), "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "accuracy": float(accuracy_score(y, pred)), "rows": int(len(y)), "positive_rate": float(y.mean())}


class WeightedAUC:
    """AUC with row weights (ties count 1/2). Scores are grouped once, so each bootstrap rep is O(n)."""

    def __init__(self, y, p):
        self.y = np.asarray(y, float)
        uniq, self.inv = np.unique(p, return_inverse=True)
        self.k = len(uniq)

    def __call__(self, w):
        pos = np.bincount(self.inv, weights=w*self.y, minlength=self.k)
        neg = np.bincount(self.inv, weights=w*(1-self.y), minlength=self.k)
        below = np.cumsum(neg) - neg
        return float((pos*below).sum() + 0.5*(pos*neg).sum()) / (pos.sum()*neg.sum())


def bootstrap_gain(y, p_new, p_old, users, reps, seed):
    """Poisson bootstrap clustered by user: all rows of one user share one Poisson(1) weight."""
    rng = np.random.default_rng(seed)
    gi, uniq = pd.factorize(users)
    a, b = WeightedAUC(y, p_new), WeightedAUC(y, p_old)
    d = np.array([(lambda w: a(w) - b(w))(rng.poisson(1.0, len(uniq))[gi].astype(float)) for _ in range(reps)])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"reps": reps, "cluster": "user_id", "mean": float(d.mean()), "ci95_low": float(lo),
            "ci95_high": float(hi), "share_reps_gain_le_0": float((d <= 0).mean())}


def json_rows(frame, idlist):
    out = []
    for i, (_, r) in zip(idlist, frame[FEATURES].iterrows()):
        row = {"id": i}
        for c in FEATURES:
            v = r[c]
            row[c] = v if isinstance(v, str) else (None if pd.isna(v) else float(v))
        out.append(row)
    return out


def main() -> None:
    args = parse_args()
    assert not set(FEATURES) & EXCLUDED
    rule = {"exclude_dates": [d.strip() for d in args.exclude_dates.split(",") if d.strip()],
            "train_end": args.train_end, "val_end": args.val_end}
    data_hash = snapshot_fingerprint(args.data)          # refuse data that differs from its retained manifest
    df = to_model_frame(load_folder(args.data))
    n_loaded = len(df)
    if args.sample_frac > 0:                              # PILOT only: whole sessions, chosen by a hash
        h = pd.util.hash_pandas_object(df["user_session"].astype(str), index=False).to_numpy() % 10_000
        df = df[h < int(args.sample_frac * 10_000)].reset_index(drop=True)
        print(f"PILOT: sample_frac={args.sample_frac} -> {len(df):,} rows")
    train, val, test, excluded = split_frame(df, rule)
    splits = split_manifest((train, val, test, excluded), rule)
    splits["data_sha256"] = data_hash
    splits["sample_frac"] = args.sample_frac
    print("splits :", json.dumps(splits["counts"]))
    for n, part in [("train", train), ("val", val), ("test", test)]:
        if part[TARGET].nunique() < 2:
            raise SystemExit(f"split {n} is empty or has one class - check the dates")
    X_tr, y_tr = train[FEATURES], train[TARGET].to_numpy()
    X_va, y_va = val[FEATURES], val[TARGET].to_numpy()
    X_te, y_te = test[FEATURES], test[TARGET].to_numpy()

    mlflow.start_run()
    mlflow.log_params({
        "model": "xgboost", "feature_set": args.feature_set, "features": ",".join(FEATURES),
        "n_features": len(FEATURES), "excluded_features": "weekday",
        "data_sha256": data_hash, "split_id": splits["split_id"], "split_method": splits["method"],
        "split_rule": json.dumps(rule), "label_availability": splits["label_availability"],
        "val_membership_sha256": splits["membership_sha256"]["val"],
        "test_membership_sha256": splits["membership_sha256"]["test"],
        "seed": args.seed, "git_commit": args.git_commit, "sample_frac": args.sample_frac,
        "learning_rate": args.learning_rate, "max_depths_tried": args.max_depths,
        "early_stopping": args.early_stopping, "baseline_smoothing": args.baseline_smoothing,
        "n_rows_loaded": n_loaded, "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "n_excluded": len(excluded),
    })
    results = {}

    # -- baseline and references -------------------------------------------------------------
    base = ProductRateBaseline(args.baseline_smoothing).fit(train)
    pb_va, pb_te = base.predict_proba(val), base.predict_proba(test)
    thr_b = best_f1_threshold(y_va, pb_va)
    results["baseline_product_rate"] = {"val": scores(y_va, pb_va, thr_b), "test": scores(y_te, pb_te, thr_b)}
    results["majority_class"] = {"test": scores(y_te, np.full(len(y_te), float(y_tr.mean() >= .5)), .5)}
    lr = Pipeline([("prep", make_prep(True)), ("model", LogisticRegression(max_iter=500))]).fit(X_tr, y_tr)
    pl_va, pl_te = lr.predict_proba(X_va)[:, 1], lr.predict_proba(X_te)[:, 1]
    thr_l = best_f1_threshold(y_va, pl_va)
    results["logistic_regression"] = {"val": scores(y_va, pl_va, thr_l), "test": scores(y_te, pl_te, thr_l)}

    # -- choose depth and number of trees on VALIDATION ----------------------------------------
    prep = make_prep(False).fit(X_tr)
    A_tr, A_va = prep.transform(X_tr), prep.transform(X_va)
    trials = []
    for depth in [int(d) for d in args.max_depths.split(",")]:
        t0 = time.perf_counter()
        m = xgb(args, depth, args.n_estimators, args.early_stopping).fit(A_tr, y_tr, eval_set=[(A_va, y_va)],
                                                                          verbose=False)
        trials.append({"max_depth": depth, "n_trees": int(m.best_iteration) + 1,
                       "val_roc_auc": auc(y_va, m.predict_proba(A_va)[:, 1]),
                       "fit_seconds": round(time.perf_counter() - t0, 1)})
        print("trial  :", trials[-1])
        mlflow.log_metric(f"val_roc_auc_depth_{depth}", trials[-1]["val_roc_auc"])
    best = max(trials, key=lambda t: t["val_roc_auc"])

    # -- the selected model: ONE Pipeline, threshold inside (Lab 9) -----------------------------
    pipe = Pipeline([("prep", make_prep(False)),
                     ("model", FixedThresholdClassifier(xgb(args, best["max_depth"], best["n_trees"]),
                                                        threshold=0.5, response_method="predict_proba"))])
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    fit_seconds = time.perf_counter() - t0
    px_va = pipe.predict_proba(X_va)[:, 1]
    thr = best_f1_threshold(y_va, px_va)                  # chosen on validation
    pipe.set_params(model__threshold=thr)                 # the threshold travels with the model
    px_te = pipe.predict_proba(X_te)[:, 1]                # the ONE look at the test days
    results["xgboost"] = {"val": scores(y_va, px_va, thr), "test": scores(y_te, px_te, thr),
                          "chosen": best, "trials": trials}
    lat_mean, lat_p95, n_timed = time_single_rows(pipe, X_va, args.latency_rows)

    # -- hypothesis evidence on the untouched test days ------------------------------------------
    gain = results["xgboost"]["test"]["roc_auc"] - results["baseline_product_rate"]["test"]["roc_auc"]
    boot = bootstrap_gain(y_te, px_te, pb_te, test["user_id"].to_numpy(), args.bootstrap, args.seed)
    per_day = pd.DataFrame([{"cart_date": d, "rows": len(g), "positive_rate": round(g[TARGET].mean(), 4),
                             "baseline_auc": auc(g[TARGET], g.pb), "xgb_auc": auc(g[TARGET], g.px)}
                            for d, g in test.assign(pb=pb_te, px=px_te).groupby("cart_date")])
    per_day["auc_gain"] = per_day.xgb_auc - per_day.baseline_auc
    verdict = {"test_auc_gain": gain, "required_gain": 0.05,
               "c1_gain_at_least_0_05": bool(gain >= 0.05),
               "c2_ci95_excludes_zero": bool(boot["ci95_low"] > 0),
               "c3_gain_positive_every_test_day": bool((per_day.auc_gain.dropna() > 0).all()),
               "c3b_gain_at_least_0_05_every_test_day": bool((per_day.auc_gain.dropna() >= 0.05).all()),
               "black_friday_2019_11_29_in_test": bool((per_day.cart_date == "2019-11-29").any())}
    verdict["hypothesis_supported"] = bool(verdict["c1_gain_at_least_0_05"] and verdict["c2_ci95_excludes_zero"]
                                           and verdict["c3_gain_positive_every_test_day"])

    # -- error analysis ------------------------------------------------------------------------
    heavy = float(np.percentile(train["user_prior_events"], 99.9))
    seen = set(train["product_id"].unique())
    t = test.assign(pb=pb_te, px=px_te, pred=pipe.predict(X_te))
    slices = {"new_user (no earlier cart)": t.user_prior_carts == 0,
              "returning_user": t.user_prior_carts > 0,
              "product_unseen_in_train": ~t.product_id.isin(seen),
              "product_seen_in_train": t.product_id.isin(seen),
              f"heavy_user (user_prior_events > {heavy:.0f} = train p99.9)": t.user_prior_events > heavy,
              "without_heavy_users": t.user_prior_events <= heavy,
              "category_unknown": t.category_l1 == "unknown"}
    for c in [c for c in t.category_l1.value_counts().index if c != "unknown"][:5]:
        slices[f"category={c}"] = t.category_l1 == c
    slice_df = pd.DataFrame([{"slice": k, "rows": int(m.sum()), "positive_rate": round(t[m][TARGET].mean(), 4),
                              "baseline_auc": auc(t[m][TARGET], t[m].pb), "xgb_auc": auc(t[m][TARGET], t[m].px),
                              "xgb_f1": f1_score(t[m][TARGET], t[m].pred, zero_division=0),
                              "xgb_error_rate": float((t[m].pred != t[m][TARGET]).mean())}
                             for k, m in slices.items() if m.sum() > 0])
    cols = KEY_COLS + ["cart_date"] + FEATURES + [TARGET, "px", "pb"]
    errors = pd.concat([t[(t.pred == 1) & (t[TARGET] == 0)].nlargest(10, "px")[cols].assign(error="false_positive"),
                        t[(t.pred == 0) & (t[TARGET] == 1)].nsmallest(10, "px")[cols].assign(error="false_negative")])
    names = pipe.named_steps["prep"].get_feature_names_out()
    importance = pd.Series(pipe.named_steps["model"].estimator_.feature_importances_, index=names)

    # -- the model first (Lab 9), then the evidence ---------------------------------------------
    example = X_va.dropna().head(5)
    mlflow.sklearn.log_model(pipe, "model", input_example=example)
    run_id = mlflow.active_run().info.run_id
    try:
        saved = mlflow.sklearn.load_model(f"runs:/{run_id}/model")   # the SAVED model, reloaded
    except Exception:  # noqa: BLE001 - fall back to a local save/load round trip
        tmp = tempfile.mkdtemp(); mlflow.sklearn.save_model(pipe, f"{tmp}/m"); saved = mlflow.sklearn.load_model(f"{tmp}/m")

    out = Path("outputs"); (out / "consistency").mkdir(parents=True, exist_ok=True)
    fixed = fixed_rows(test, 500)
    fixed_ids = ids(fixed).tolist()
    p_saved = saved.predict_proba(fixed[FEATURES])[:, 1]
    (out / "consistency" / "inputs.json").write_text(json.dumps({"data": json_rows(fixed, fixed_ids)}))
    (out / "consistency" / "expected.json").write_text(json.dumps(
        {"ids": fixed_ids, "probabilities": [float(p) for p in p_saved],
         "predictions": [int(v) for v in saved.predict(fixed[FEATURES])], "threshold": thr,
         "source": f"runs:/{run_id}/model reloaded inside the training job"}))
    (out / "sample-request.json").write_text(json.dumps({"data": json_rows(fixed.head(3), fixed_ids[:3])}, indent=2))
    environment = {"python": platform.python_version(), "packages": {
        d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata.get("Name")}}
    (out / "environment.json").write_text(json.dumps(environment, indent=2))
    (out / "splits.json").write_text(json.dumps(splits, indent=2))
    (out / "metrics.json").write_text(json.dumps({"results": results, "bootstrap_auc_gain": boot,
                                                  "verdict": verdict, "heavy_user_cut": heavy}, indent=2))
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2))
    per_day.to_csv(out / "per_day_test.csv", index=False)
    slice_df.to_csv(out / "slices_test.csv", index=False)
    errors.to_csv(out / "representative_errors.csv", index=False)
    importance.sort_values(ascending=False).head(30).rename("gain").to_csv(out / "feature_importance.csv")
    for f in ["environment.json", "splits.json", "metrics.json", "verdict.json", "per_day_test.csv",
              "slices_test.csv", "representative_errors.csv", "feature_importance.csv", "sample-request.json"]:
        mlflow.log_artifact(str(out / f))

    metrics = {"threshold": thr, "fit_seconds": fit_seconds, "latency_ms_per_row": lat_mean,
               "latency_p95_ms": lat_p95, "best_max_depth": best["max_depth"], "best_n_trees": best["n_trees"],
               "test_auc_gain": gain, "auc_gain_ci95_low": boot["ci95_low"], "auc_gain_ci95_high": boot["ci95_high"],
               "hypothesis_supported": float(verdict["hypothesis_supported"])}
    for name, parts in results.items():
        for part in ("val", "test"):
            for k, v in parts.get(part, {}).items():
                if isinstance(v, float) and np.isfinite(v):
                    metrics[f"{part}_{name}_{k}"] = v
    mlflow.log_metrics(metrics)
    mlflow.end_run()

    print(f"model  : xgboost depth={best['max_depth']} trees={best['n_trees']} threshold={thr:.4f}  fit {fit_seconds:.1f}s")
    for k in ["majority_class", "baseline_product_rate", "logistic_regression", "xgboost"]:
        s = results[k]["test"]
        print(f"test {k:22s} ROC-AUC {s['roc_auc']:.4f}  PR-AUC {s['pr_auc']:.4f}  F1 {s['f1']:.4f}")
    print(f"AUC gain {gain:+.4f}  95% CI [{boot['ci95_low']:+.4f}, {boot['ci95_high']:+.4f}]  "
          f"hypothesis supported: {verdict['hypothesis_supported']}")
    print(per_day.to_string(index=False))
    print(f"latency_ms_per_row {lat_mean:.2f}   p95 {lat_p95:.2f}   ({n_timed} single-row predictions)")


if __name__ == "__main__":
    main()
