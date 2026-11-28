# Phase 2 runbook: export → retain → train → register → deploy → verify

The files and commands run for phase2 were adapted from lab 8, 9 and 10. Evidence should land in `evidence/phase2/`.


| # | Where | Command | Lab it follows | Wait |
|---|---|---|---|---|
| 1 | VM | `source phase2/scripts/00_env.sh` | bootstrap.sh + `.env` | 1–5 min first time |
| 2 | Databricks | run `pipeline/07_training_snapshot` | Lab 7's Parquet conversion | 5–10 min |
| 3 | VM | `bash phase2/scripts/01_register_envs.sh` | Lab 8 3.2, Lab 10 2.2 | seconds |
| 4 | VM | `bash phase2/scripts/02_retain_data.sh <export folder>` | Lab 8 2.2 (`retain_data.py`) | 1–3 min |
| 5 | VM | `bash phase2/scripts/03_train.sh pilot` | Lab 9 2.3 (pilot) | 15–25 min (image build) |
| 6 | VM | `bash phase2/scripts/03_train.sh full` | Lab 8 3.4 | 15–40 min |
| 7 | VM | `bash phase2/scripts/04_register_model.sh` | Lab 9 4.1 (`model_yml.py`) | seconds |
| 8 | VM | `bash phase2/scripts/05_deploy.sh` | Lab 10 2.3–2.4 | 10–20 min |
| 9 | VM | `bash phase2/scripts/06_verify.sh` | Lab 10 3.2, 3.3, 4.2 | 2–3 min |
| 10 | VM + portal | second SSH window: `source phase2/scripts/00_env.sh && cd phase2/project && python3 -m uvicorn webapp:app --host 0.0.0.0 --port 8080`; portal → vm-titanic-lab2 → Networking → inbound rule `AllowWebApp` (TCP 8080, Allow); open `http://<VM public IP>:8080` | Lab 10 3.5 (web page) | 1–2 min |
| 11 | VM + portal | Ctrl+C the web page; portal → delete rule `AllowWebApp`; `bash phase2/scripts/07_cleanup.sh` (deletes the endpoint only) | Lab 10 4.5 | 1–5 min |

**Redeploy later** (assessment window, presentation): `source phase2/scripts/00_env.sh`, then steps 8 and 9, and step 10 for the web page. The model version, data asset, environments and retained snapshot are kept, so the same service comes back.

**Note on step 5/6:** `03_train.sh` downloads the job's outputs with `project/download_run.py` (MLflow), because `az ml job download --all` fails in this CLI version (`BatchGetResolvedUrisDto ... 'values'`).


## Which lab file each Phase-2 file comes from

| Phase-2 file | Adapted from | What changed |
|---|---|---|
| `pipeline/07_training_snapshot.py` | (new; Lab-7 conversion role) | Delta version → plain Parquet, `mode("error")`, `_source.json` |
| `project/retain_data.py` | Lab-8 `retain_data.py` | source = the export above; prefix `project_snapshots/`; asset `cart-features` |
| `project/ml_contract.py` | `_common/ml_contract.py` | `snapshot_fingerprint` unchanged; key = (user_session, product_id); fixed date rule |
| `project/train.py` | Lab-9 `train.py` | baseline + XGBoost, depth/trees/threshold chosen on validation, test once, bootstrap CI, slices |
| `project/conda.yml`, `environment.yml`, `job.yml` | Lab-8 same files | + `xgboost-cpu==2.1.1`; project inputs |
| `project/model_yml.py`, `aml_common.py` | Lab-9 same files | project tags (commit, baseline + model test metrics, verdict, limitations) |
| `project/score.py` | Lab-10 `score.py` | text column, 2 nullable rates, range checks, HTTP 400 (Lab-10 stretch 2) |
| `deploy/*.yml` | Lab-10 `deploy/*.yml` | + `xgboost-cpu`; model `cart-conversion`; blue only |
| `project/check_deployment.py` | Lab-10 `check_deployment.py` + `bad-requests/` | 9 invalid + 3 valid cases |
| `project/same_input_check.py`, `p2_common.py` | Lab-10 same files, `lab10_common.py` | 500 fixed test rows from the job; tolerance 1e-6 |
| `project/latency_check.py` | Lab-10 `send_100.sh` | sequential single-row requests, same 1,000 ms p95 target |
| `project/webapp.py` | Lab-10 `webapp.py` | 17 fields grouped (cart / session / shopper / product) with their feature names, category picker, empty rates sent as null, real test carts as examples, 424 errors shown |
| `project/download_run.py` | (new) | downloads a job's outputs through MLflow instead of the failing `az ml job download` |

