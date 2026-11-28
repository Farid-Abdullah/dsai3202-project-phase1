"""score.py - the scoring contract for the cart-conversion model.

Adapted from DSAI3202 Lab-10 project/score.py. Kept: init() loads the MLflow model found under
AZUREML_MODEL_DIR and takes the column order from the model's feature_names_in_; run() refuses bad input with
the same numbered checks; predict() applies the threshold stored inside the model (Lab 9); ids are echoed back;
every answer names the model version. Changed (# P2): one text column (category_l1) and two nullable rates;
range checks; bad input answers a real HTTP 400 (Lab-10 stretch 2) instead of 200; probabilities rounded to 6
decimals (tolerance 1e-6 in same_input_check.py).

Request:  {"data": [{"id": "s1|42", "price": 165.8, "category_l1": "electronics", ...17 fields...}, ...]}
          The fields are COMPUTED features (pipeline/04_features, one row per first cart), not raw events.
Response: {"ids": [...], "predictions": [1, 0], "probabilities": [0.71, 0.12], "threshold": 0.41,
           "model": "cart-conversion:1", "n": 2}
Error:    HTTP 400 {"error": "...", "expected_columns": [...], "nullable": [...]}
"""
import json
import logging
import math
import os

import mlflow.sklearn
import pandas as pd

log = logging.getLogger("score")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log.setLevel(logging.INFO)

try:                                                                                   # P2: real 400s
    from azureml_inference_server_http.api.aml_response import AMLResponse
except Exception:  # noqa: BLE001 - local testing without the inference server
    AMLResponse = None

# Fallback only; the model's own feature_names_in_ wins in init().
FEATURES = ["price", "brand_known", "hour_utc", "session_elapsed_sec", "session_views_before",
            "session_same_product_views_before", "session_carts_before", "user_prior_events",
            "user_prior_sessions", "user_prior_carts", "user_prior_purchases", "user_prior_purchase_per_cart",
            "user_days_since_first_seen", "product_prior_carts", "product_prior_purchases",
            "product_prior_conv_rate", "category_l1"]
TEXT = {"category_l1"}                                                                 # P2
NULLABLE = {"user_prior_purchase_per_cart", "product_prior_conv_rate"}                 # P2: null = no earlier cart
NON_NEGATIVE = {"price", "session_elapsed_sec", "session_views_before", "session_same_product_views_before",
                "session_carts_before", "user_prior_events", "user_prior_sessions", "user_prior_carts",
                "user_prior_purchases", "user_days_since_first_seen", "product_prior_carts",
                "product_prior_purchases"}
MAX_ROWS = 1000

model = None
expected = FEATURES
model_label = "cart-conversion:?"


def _find_mlmodel(root):
    for dirpath, _dirs, files in os.walk(root):
        if "MLmodel" in files:
            return dirpath
    return None


def _label_from_path(root):
    """/var/azureml-app/azureml-models/<name>/<version>/... -> 'name:version'."""
    parts = [p for p in root.split(os.sep) if p]
    if "azureml-models" in parts:
        i = parts.index("azureml-models")
        if len(parts) > i + 2:
            return f"{parts[i + 1]}:{parts[i + 2]}"
    return "cart-conversion:?"


def init():
    global model, expected, model_label
    root = os.getenv("AZUREML_MODEL_DIR", ".")
    path = _find_mlmodel(root)
    if path is None:
        raise FileNotFoundError(f"no MLmodel file under AZUREML_MODEL_DIR={root}; contents: {os.listdir(root)}")
    model = mlflow.sklearn.load_model(path)
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        expected = [str(c) for c in names]
    model_label = os.getenv("MODEL_LABEL") or _label_from_path(root)
    log.info("init: loaded %s from %s; threshold %s; expects %s", model_label, path, _threshold(), expected)


def _threshold():
    return getattr(model.steps[-1][1], "threshold", None) if hasattr(model, "steps") else None


def _error(message, **extra):
    out = {"error": message, "expected_columns": expected, "nullable": sorted(NULLABLE), "model": model_label}
    out.update(extra)
    log.warning("rejected request: %s", message)
    if AMLResponse is not None:
        return AMLResponse(json.dumps(out), 400, json_str=True)
    return {**out, "_status": 400}


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def run(raw_data):
    # 1. Is there a body at all?
    if raw_data is None or not str(raw_data).strip():
        return _error('empty body: send {"data": [{...}, ...]}')
    # 2. Is it JSON?
    try:
        payload = json.loads(raw_data)
    except (ValueError, TypeError) as exc:
        return _error(f"body is not valid JSON: {exc}")
    # 3. Is it the shape we published?
    if not isinstance(payload, dict) or "data" not in payload:
        return _error("missing top-level key 'data'")
    rows = payload["data"]
    if not isinstance(rows, list) or len(rows) == 0:
        return _error("'data' must be a non-empty list of objects")
    if len(rows) > MAX_ROWS:
        return _error(f"too many rows: {len(rows)} (max {MAX_ROWS} per request); split the request",
                      rows_received=len(rows), max_rows=MAX_ROWS)
    if not all(isinstance(r, dict) for r in rows):
        return _error("every item in 'data' must be an object of feature: value")
    # 4. Are all the columns there?
    missing = [c for c in expected if any(c not in r for r in rows)]
    if missing:
        return _error(f"missing field(s): {', '.join(missing)}", missing=missing)
    # 5. Right types and ranges? (# P2: text column, nullable rates, ranges; True/False are NOT numbers)
    bad = []
    for i, r in enumerate(rows):
        for c in expected:
            v = r[c]
            if c in TEXT:
                if not isinstance(v, str):
                    bad.append(f"row {i}: {c} expected text, got {v!r}")
            elif v is None:
                if c not in NULLABLE:
                    bad.append(f"row {i}: {c} is null (only {', '.join(sorted(NULLABLE))} may be null)")
            elif not _number(v):
                bad.append(f"row {i}: {c} expected a number, got {v!r}")
            elif c in NON_NEGATIVE and v < 0:
                bad.append(f"row {i}: {c} must be >= 0, got {v}")
            elif c == "brand_known" and v not in (0, 1):
                bad.append(f"row {i}: brand_known must be 0 or 1, got {v}")
            elif c == "hour_utc" and not 0 <= v <= 23:
                bad.append(f"row {i}: hour_utc must be 0..23, got {v}")
        if len(bad) >= 10:
            break
    if bad:
        return _error("wrong type or value: " + "; ".join(bad[:10]), wrong=bad[:10])
    df = pd.DataFrame([{c: r[c] for c in expected} for r in rows], columns=expected)
    for c in expected:
        if c not in TEXT:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    # 6. Predict. predict() applies the threshold stored inside the model (Lab-9),
    #    so the endpoint decides exactly like the training run. If this raises, the gateway answers 424.
    try:
        preds = model.predict(df)
        probs = model.predict_proba(df)[:, 1]
    except Exception as exc:  # noqa: BLE001
        log.exception("predict failed")
        raise RuntimeError("model prediction failed; inspect deployment logs") from exc
    out = {"ids": [r.get("id", i) for i, r in enumerate(rows)],
           "predictions": [int(p) for p in preds],
           "probabilities": [round(float(p), 6) for p in probs],
           "threshold": _threshold(), "model": model_label, "n": int(len(rows))}
    log.info("scored n=%d positives=%d model=%s", out["n"], sum(out["predictions"]), model_label)
    return out
