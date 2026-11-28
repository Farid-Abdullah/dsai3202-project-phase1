"""check_deployment.py - functional checks: valid and invalid inputs, saved with the answering model.

    python3 phase2/project/check_deployment.py [--deployment blue]

Adapted from DSAI3202 Lab-10 project/check_deployment.py and its bad-requests/ files (missing field, wrong type,
empty body, too many rows). Added for the project contract: not-JSON, no 'data' key, null in a non-nullable field,
negative price, hour out of range, and three VALID edge cases (nullable rates null, an unseen category, 3 rows).
Writes evidence/phase2/deployment/functional.json: every request, status, response and the model version.
"""
import argparse
import json

from p2_common import MODEL, Endpoint, deployed_version, load_fixed_inputs, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deployment", default="blue")
    a = ap.parse_args()
    ep = Endpoint()
    version = deployed_version(ep.name, a.deployment)
    want = f"{MODEL}:{version}"
    rows = load_fixed_inputs()["data"]
    row = dict(rows[0])
    cases = [
        ("valid_3_rows", {"data": rows[:3]}, 200),
        ("valid_nullable_rates_null", {"data": [dict(row, id="nulls", user_prior_purchase_per_cart=None,
                                                     product_prior_conv_rate=None)]}, 200),
        ("valid_unseen_category", {"data": [dict(row, id="newcat", category_l1="never-seen-category")]}, 200),
        ("empty_body", b"", 400),
        ("not_json", b"price=12", 400),
        ("no_data_key", {"rows": rows[:1]}, 400),
        ("missing_field", {"data": [{k: v for k, v in row.items() if k != "price"}]}, 400),
        ("wrong_type", {"data": [dict(row, price="cheap", session_views_before="many")]}, 400),
        ("null_not_allowed", {"data": [dict(row, user_prior_carts=None)]}, 400),
        ("negative_price", {"data": [dict(row, price=-5.0)]}, 400),
        ("hour_out_of_range", {"data": [dict(row, hour_utc=27)]}, 400),
        ("too_many_rows", {"data": [dict(row, id=f"r{i}") for i in range(1001)]}, 400),
    ]
    out, passed = [], 0
    for name, body, expect in cases:
        raw = isinstance(body, bytes)
        status, resp, by, ms = ep.post(body, raw=raw, deployment=a.deployment)
        # Managed endpoints relabel a non-200 answer from score.py as 424 "Model Error" and keep score.py's
        # own status in the header ms-azureml-model-error-statuscode (Azure ML troubleshooting docs).
        if expect == 400 and status == 424 and ep.model_status == "400":
            status = 400
        ok = status == expect and isinstance(resp, dict) and (
            ("error" in resp) if expect == 400 else (resp.get("model") == want and len(resp.get("predictions", [])) > 0))
        passed += ok
        shown = body.decode() if raw else (body if name != "too_many_rows" else {"data": f"<{len(body['data'])} rows>"})
        out.append({"case": name, "expected_status": expect, "status": status, "pass": ok, "served_by": by, "gateway_status": 424 if ep.model_status else status,
                    "score_py_status": ep.model_status or status,
                    "client_ms": round(ms, 1), "request": shown, "response": resp})
        print(f"{'✅' if ok else '❌'} {name:26s} HTTP {status}  {json.dumps(resp)[:120]}")
    save(f"functional_{a.deployment}.json", {"endpoint": ep.uri, "deployment": a.deployment, "expected_model": want,
                                             "passed": passed == len(cases), "cases": out})
    print(f"{passed}/{len(cases)} functional checks passed (model {want})")


if __name__ == "__main__":
    main()
