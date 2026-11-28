"""Evaluation contract for the cart-conversion project (Phase 2).

Adapted from DSAI3202 _common/ml_contract.py (Labs 8-12). Kept verbatim: snapshot_fingerprint() (verify the
retained bytes before training). Changed for this dataset: the row key is (user_session, product_id) instead of
(asin, reviewerID, unixReviewTime); the split is a fixed rule on cart_date with three excluded days instead of
fractions of review days; there is no deployment slice (Phase 2 needs train / validation / untouched test).
Copied into the job folder because Azure uploads code: . only.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY_COLS = ["user_session", "product_id"]
TARGET = "purchased"
METHOD = "cart-date-fixed-rule-v1"
NUMERIC = ["price", "brand_known", "hour_utc", "session_elapsed_sec", "session_views_before",
           "session_same_product_views_before", "session_carts_before", "user_prior_events",
           "user_prior_sessions", "user_prior_carts", "user_prior_purchases", "user_prior_purchase_per_cart",
           "user_days_since_first_seen", "product_prior_carts", "product_prior_purchases",
           "product_prior_conv_rate"]
NULLABLE = ["user_prior_purchase_per_cart", "product_prior_conv_rate"]   # null = no earlier cart (Features.md)
CATEGORICAL = ["category_l1"]
# weekday is NOT a predictor: Phase-1 EDA showed its correlation came from the 14-16 Nov logging gap.
EXCLUDED = {"weekday", "purchased", "user_id", "user_session", "product_id", "cart_ts", "cart_date"}
DEFAULT_RULE = {"exclude_dates": ["2019-11-14", "2019-11-15", "2019-11-16"],
                "train_end": "2019-11-20", "val_end": "2019-11-24"}


def snapshot_fingerprint(folder):
    """Verify retained bytes before training or evaluating them. (Lab 8-12, unchanged.)"""
    root = Path(folder)
    manifest = root/"_manifest.json"
    if not manifest.exists():
        raise ValueError("retained snapshot manifest missing: run phase2/project/retain_data.py and register a new data version")
    data = json.loads(manifest.read_text())
    actual = {str(p.relative_to(root)) for p in root.rglob("*.parquet")}
    if actual != {p["path"] for p in data["parts"]}:
        raise ValueError("snapshot part list differs from its retained manifest")
    for part in data["parts"]:
        p = root/part["path"]
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024*1024), b""):
                h.update(chunk)
        if h.hexdigest() != part["sha256"]:
            raise ValueError(f"snapshot bytes changed: {part['path']}")
    payload = {k: v for k, v in data.items() if k != "snapshot_sha256"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    if digest != data["snapshot_sha256"]:
        raise ValueError("snapshot manifest hash differs")
    return digest


def ids(frame):
    missing = set(KEY_COLS) - set(frame.columns)
    if missing:
        raise ValueError(f"row keys missing: {sorted(missing)}")
    return frame.user_session.astype(str) + "|" + frame.product_id.astype("int64").astype(str)


def membership_hash(frame):
    # Sorting makes this independent of file order and DataFrame row order.
    value = "\n".join(sorted(ids(frame))) + "\n"
    return hashlib.sha256(value.encode()).hexdigest()


def split_frame(frame, rule=None):
    """train = cart_date <= train_end, val = (train_end, val_end], test = after val_end; excluded days dropped.
    A rule on an immutable, retained table: the same rows land in the same part on every run."""
    rule = rule or DEFAULT_RULE
    keys = ids(frame)
    if keys.duplicated().any():
        raise ValueError("duplicate (user_session, product_id) keys: the feature table must have one row per first cart")
    d = pd.to_datetime(frame["cart_date"]).dt.strftime("%Y-%m-%d")
    keep = ~d.isin(rule["exclude_dates"])
    train = frame[keep & (d <= rule["train_end"])]
    val = frame[keep & (d > rule["train_end"]) & (d <= rule["val_end"])]
    test = frame[keep & (d > rule["val_end"])]
    excluded = frame[~keep]
    return train, val, test, excluded


def split_manifest(parts, rule=None):
    rule = rule or DEFAULT_RULE
    names = ["train", "val", "test", "excluded"]
    out = {"method": METHOD, "rule": rule, "counts": {}, "membership_sha256": {}, "days": {}}
    for n, p in zip(names, parts):
        out["counts"][n] = int(len(p))
        out["membership_sha256"][n] = membership_hash(p)
        g = p.groupby(pd.to_datetime(p["cart_date"]).dt.strftime("%Y-%m-%d"))[TARGET].agg(["size", "mean"])
        out["days"][n] = {k: {"rows": int(v["size"]), "positive_rate": round(float(v["mean"]), 4)}
                          for k, v in g.iterrows()}
    out["split_id"] = hashlib.sha256(json.dumps(
        {"method": METHOD, "rule": rule, "m": out["membership_sha256"]}, sort_keys=True).encode()).hexdigest()[:16]
    out["label_availability"] = "label = purchase later in the same session; features use only earlier events"
    return out


def fixed_rows(frame, n, salt="consistency-v1"):
    """n rows chosen by a hash of the row key: the same rows on every run (Lab-10 same_input_check idea)."""
    h = pd.util.hash_pandas_object(ids(frame) + "|" + salt, index=False).to_numpy()
    return frame.iloc[np.argsort(h, kind="stable")[:n]]
