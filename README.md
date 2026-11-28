# Cart-to-purchase conversion on Azure — Phases 1 and 2

Phase 1: ingestion, ETL and point-in-time features (Databricks, ADLS, Unity Catalog). Phase 2: training, validation, registration and a managed online endpoint (Azure ML). **Result:** the hypothesis is **supported** — XGBoost reaches test ROC-AUC **0.743** vs **0.613** for the product-rate baseline (gain +0.131, 95% CI [+0.128, +0.133]), and the gain holds on every test day including Black Friday. Submitted commit: tag `phase2-submission` (see [Submission](#submission)).

DSAI3202 Cloud Computing, Fall 2026 · Farid Abdul Rehman (60304642) · Instructor: Dr. Elyor Kodirov

## Project and hypothesis

- **Problem and user:** when a shopper adds a product to the cart, predict the probability that they buy that product in the same session. E-commerce marketing/CRM teams can target likely abandoners with offers and avoid discounting shoppers who would buy anyway.
- **Prediction target:** `purchased` (binary). One row per `(user_session, product_id)` at its first `cart` event; `purchased = 1` if a `purchase` of the same product follows in the same session.
- **Hypothesis (H1):** behavioural features of the current session and the shopper's earlier activity predict conversion better than a baseline that only knows how often the product is usually bought. XGBoost reaches a test ROC-AUC at least **0.05** above the baseline, the 95% bootstrap CI of the difference excludes zero, and the gain holds on each test day including Black Friday (29 Nov).
- **Baseline and metric:** each cart scored with the product's cart-to-purchase rate in the training period (category rate for unseen products); majority class and logistic regression reported for reference. Metrics: ROC-AUC and PR-AUC (imbalanced classes), F1/accuracy at a validation-chosen threshold.
- **Outcome (Phase 2):** supported on all three criteria — see [Model and evaluation](#model-and-evaluation).
- **Approved changes:** none to the topic, dataset or hypothesis. Clarification: Phase 0 mentioned the "October csv" once in the pipeline sketch; the dataset section and split use **November 2019 only**, which is what Phase 1 implements. Phase 0 planned "Parquet partitions"; Phase 1 uses Delta (Parquet files plus a transaction log) for atomic publishes and versioning.

## Dataset and architecture

- **Source:** [eCommerce behavior data from multi category store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) (REES46 Open CDP, M. Kechinov). Free to use with credit to Kaggle and the REES46 Marketing Platform. File `2019-Nov.csv`: CSV, **9,006,762,395 bytes uncompressed** (2,874,125,107 bytes as the Kaggle zip), **67,501,979 events**.
- **Raw version and source receipt:** `raw/rees46/2019-Nov/sha256=addd9a27ed99/2019-Nov.csv`, SHA-256 `addd9a27ed99abdece368019ebfba19568972c7fcbe949db3484aab8a3bcffec`, downloaded 2026-11-14 11:26 UTC. Manifest: [`evidence/ingestion/source-manifest.json`](evidence/ingestion/source-manifest.json) (bytes, hash, row count, header, Kaggle listing, transport-archive hash). The folder name is derived from the content hash, so the same file always lands in the same place and a new version gets a new folder.
- **Upload verified:** the Azure copy was streamed back and re-hashed: same 9,006,762,395 bytes and same SHA-256 ([`raw-verify.json`](evidence/ingestion/raw-verify.json)).
- **Repeat-ingestion evidence:** the second run skipped the file (`Number of File Transfers Skipped: 1`, `Completed: 0`), and the before/after receipts (name, bytes, ETag, last-modified) are identical: [`receipts-before.tsv`](evidence/ingestion/receipts-before.tsv), [`receipts-after.tsv`](evidence/ingestion/receipts-after.tsv), [`retry-proof.txt`](evidence/ingestion/retry-proof.txt) → `RETRY PROOF: PASS`.
- **Storage layout:** raw version → landing copy → per-run bronze/rejects/staging → published silver (`project_silver_events`) → feature snapshot (`project_features_v1`). Full tree: [`docs/Data_contract.md`](docs/Data_contract.md#storage-layout-lake-amazonlake60304642). All project data sits under `rees46/` and `project/` prefixes, separate from the course-lab data in the same lake.
- **Schema, keys and assumptions:** [data contract](docs/Data_contract.md).
- **Catalog and lineage:** two Unity Catalog external Delta tables with table/column comments and version properties; lineage from Kaggle archive hash to feature version in [`docs/Data_contract.md#lineage`](docs/Data_contract.md#lineage). Screenshots (Catalog Explorer overview and lineage, job runs): [`evidence/screenshots/`](evidence/screenshots/).

```mermaid
flowchart LR
  K[Kaggle<br/>2019-Nov.csv.zip] -->|kaggle CLI| VM[Azure VM<br/>ingest.sh: extract,<br/>SHA-256, manifest]
  VM -->|AzCopy --overwrite=false| RAW[(ADLS Gen2<br/>raw/rees46/2019-Nov/sha256=…)]
  VM -->|AzCopy, hash-verified| LAND[(ADLS Gen2<br/>processed/project/landing)]
  LAND --> C
  subgraph J[Azure Databricks · Lakeflow Job · one cluster]
    C[01_clean] --> V[02_validate<br/>quality gate] --> P[03_publish] --> F[04_features]
  end
  C --> RUN[(processed/project/runs/run_id=…<br/>bronze, rejects, staging)]
  P --> S[(project_silver_events<br/>Delta · Unity Catalog)]
  F --> FT[(project_features_v1<br/>Delta · Unity Catalog)]
  V --> Q[(curated/project/quality<br/>gate / success / comparison JSON)]
  F --> Q
  FT -->|07_training_snapshot<br/>VERSION AS OF 5| EX[(curated/project/features_v1_export<br/>plain Parquet)]
  EX -->|retain_data.py<br/>SHA-256 per part| SN[(curated/project_snapshots/&lt;sha256&gt;)]
  subgraph AML[Azure ML workspace mlwdsai320260304642]
    DA[data asset<br/>cart-features:1] --> JOB[command job<br/>serverless · train.py]
    JOB --> REG[model registry<br/>cart-conversion:1]
    REG --> EP[managed online endpoint<br/>epdsai320260304642 · blue]
  end
  SN --> DA
  EP --> CL[client: VM / instructor<br/>HTTPS + key]
```

| Service | Role |
|---|---|
| Azure VM (Lab-2 Ubuntu VM) | runs the batch ingestion inside Azure: download, extract, hash, upload, read-back verification |
| ADLS Gen2 (storage account with hierarchical namespace, Qatar Central) | stores raw, landing, run folders, Delta tables and evidence JSON |
| AzCopy + Azure CLI | moves files with the student's Entra identity; no keys |
| Azure Databricks (all-purpose cluster from the course policy) | runs Spark for cleaning, validation, publishing and features |
| Lakeflow Jobs | orders the four tasks; `Run if = All succeeded` stops publication after a failed gate |
| Unity Catalog | names the tables, stores comments/properties, enforces access, shows lineage |
| Azure Machine Learning (workspace `mlwdsai320260304642`) | data asset, environments, serverless training job, MLflow tracking, model registry, managed online endpoint (Phase 2) |

## Run the pipeline

1. **Versions.** Repository: the submitted commit is the latest commit on `main` (tag `phase1-submission`). Databricks Runtime: 18.x Photon, Scala 2.13 (from the Delta history; cluster `dsai3202-project-60304642`, course policy `dsai3202-lab5`, 2 workers, 60-minute auto-termination). VM: Ubuntu, Python 3, Azure CLI, AzCopy 10, `kaggle`, `azure-storage-blob`, `azure-identity` (installed by `ingest.sh preflight`).
2. **Azure resources and permissions** (all reused from the course labs; nothing new was granted):
   - lake `amazonlake60304642` in the assigned resource group; your Entra account has **Storage Blob Data Contributor** on it;
   - Unity Catalog `dsai3202_databricks`, schema `s_60304642`; Databricks can read/write the `processed` and `curated` external locations and create external tables there. It has **no grant on `raw`** — by design the compute cannot change the preserved originals, so ingestion also writes a hash-verified landing copy into `processed`.
   - a Kaggle API token in `~/.kaggle/access_token` on the VM (never committed).
3. **Ingest (VM):**
   ```bash
   source ~/.config/dsai3202/lab3.env          # RG, SA (lake), subscription from Lab-3
   az login --use-device-code                  # if not signed in
   bash ingest/ingest.sh all                   # preflight, download, extract, manifest, upload, verify, retry, landing
   ```
   Each step can also run alone (`bash ingest/ingest.sh verify`) and is safe to repeat. Evidence goes to `evidence/ingestion/`.
4. **Import and configure the job (Databricks):** import `pipeline/*.py` into one workspace folder (e.g. `project/`). Create a job with four notebook tasks `clean → validate → publish → features`, each `depends on` the previous one with `Run if = All succeeded`, 0 retries, on one existing cluster, max concurrent runs 1, no schedule. Template: [`pipeline/job-export.json`](pipeline/job-export.json); actual job export (if present): [`evidence/job-export.json`](pipeline/job-export.json).

   | Parameter | Value | Meaning |
   |---|---|---|
   | lake | `amazonlake60304642` | storage account |
   | catalog / schema | `dsai3202_databricks` / `s_60304642` | Unity Catalog names |
   | run_id | `{{job.run_id}}` | names this run's folders and reports |
   | input | `full` or `test_bad` | preserved source or the separate broken test input |
   | source_container | `processed` | read the landing copy (Databricks has no raw grant) |
   | compare_to | empty or a successful run ID | proves SAME CONTENT against that run |

5. **Success run:** *Run now*. Expect `BALANCED`, `QUALITY GATE PASSED`, `PUBLISHED`, `FEATURES PUBLISHED`.
6. **Safe rerun:** *Run now with different parameters*, `compare_to = <first run ID>`. `04_features` prints `SAME CONTENT` for silver and features (row count + sum of a 64-bit hash of every full row, compared to the first run).
7. **Controlled failure:** run `pipeline/05_make_test_input` once (50,000 source rows, every 20th corrupted in five ways → `processed/project/test_inputs/bad_v1/`). Then *Run now with different parameters*, `input = test_bad`. Expected: `clean` succeeds and quarantines 2,500 rows; `validate` fails with `QUALITY GATE FAILED: reject_rate` (5% > 1%); `publish` and `features` do not run; published table versions are unchanged (check `DESCRIBE HISTORY`).
8. **EDA:** run `pipeline/06_eda` by hand (full published data). Figures for this README: `python3 docs/make_figures.py`.
9. **Phase 2 (Azure ML):** follow [`phase2/PHASE2.md`](phase2/PHASE2.md) — export a pinned feature version in Databricks (`pipeline/07_training_snapshot`), then on the VM `source phase2/scripts/00_env.sh` and run `phase2/scripts/01_…07_` in order. Details and outputs in [Traceability and deployment](#traceability-and-deployment).

## Results and features

| Run | Run ID | Input version | Output version/path | Result and evidence |
| --- | --- | --- | --- | --- |
| Success | `497911063048649` | landing copy of `sha256=addd9a27ed99` | silver v14, features v2 | `BALANCED`, gate passed — [reports](evidence/runs/) |
| Safe rerun | `926454798811512` (`compare_to = 497911063048649`) | same retained input | silver v29, features v5 | `SAME CONTENT`: silver 67,401,450 rows, hash sum 119548456377832550261777 in both runs; features 2,053,770 rows, hash sum 15462745383628156087548 in both — [comparison.json](evidence/runs/) |
| Controlled failure | `674607781896911` (`input = test_bad`) | `test_inputs/bad_v1` (separate, 50,000 rows) | none published | 50,000 = 47,488 accepted + 2,500 rejected + 12 duplicates; `FAIL reject_rate 5.0000% (limit 1%)` → `QUALITY GATE FAILED: reject_rate`; publish and features not run; silver stays v29, features v5 — [gate.json](evidence/runs/) |

- **Row accounting** (success run `497911063048649`, `clean.json`): **67,501,979 read = 67,401,450 accepted + 10 invalid + 100,519 duplicate copies** (in 57,553 duplicate groups). Reject reasons are disjoint (first failed rule wins: `malformed_row`, `bad_timestamp`, `bad_event_type`, `missing_key`, `bad_price`); the full file had only `missing_key` = 10 (empty `user_session`). Rows read equal the manifest's 67,501,979 (`complete` rule). Published silver: 67,401,450 rows. Gate profile: 63,554,512 views, 2,930,008 carts, 916,930 purchases; all events 2019-11-01 00:00:00 .. 2019-11-30 23:59:59 UTC; category_code missing 32.45%, brand missing 13.66%, zero price 187,987 rows (0.28%).
- **Quality policy** (`pipeline/02_validate.py`, `POLICY` in `00_common`):

  | Rule | Policy | Rationale |
  |---|---|---|
  | rows read = accepted + invalid + duplicate copies | FAIL | every input row accounted for |
  | rows read = manifest `data_rows` | FAIL | detects truncated download/read |
  | reject rate ≤ 1% | FAIL | a jump means the source or its format changed; silently dropping more would bias the data |
  | only and all of view/cart/purchase | FAIL | the target is built from them |
  | all events in November 2019 UTC | FAIL | protects the time-based split |
  | no null keys in staging | FAIL | joins need user, session, product |
  | category missing ≤ 40%, brand missing ≤ 20% | WARN | known gaps (~32%, ~14%); a big change needs a look |
  | zero prices | WARN (counted) | kept; studied in EDA |
  | invalid rows | QUARANTINE | saved with reason in the run's `rejects/`, never published |

- **EDA** (full population of published silver v29 / features v5, no sampling; notebook export [`evidence/eda/06_eda.html`](evidence/eda/06_eda.html), numbers [`evidence/eda/eda_summary.json`](evidence/eda/eda_summary.json), plots in [`evidence/eda/`](evidence/eda/)):
  - **Population:** 67,401,450 events, 3,696,117 users, 13,776,050 sessions, 190,662 products, 14 top-level categories, 4,201 brands; 63,554,512 views (94.3%), 2,930,008 carts (4.3%), 916,930 purchases (1.4%).
  - **Missing values:** only `category_code` (32.4%) and `brand` (13.7%); all key, time and price fields complete after cleaning.
  - **Price:** median 165.77, IQR 69.24–360.37, p99 1,661.12, max 2,574.07 (the maximum looks like a cap in the source); 187,987 zero-price events (0.28%) kept and flagged. Log-price is roughly bell-shaped ([plot](evidence/eda/price_distribution.png)).
  - **Activity skew:** median 5 events per user, p90 45, p99 189, max 22,925; the top 0.1% of users produce 3.9% of all events — likely bots or scrapers.
  - **Daily volume** (figure below): a large sale on **15–17 Nov** (views jump from ~2M to ~6M per day); Black Friday (29 Nov) is only a small bump. **Purchases are missing from about 14 Nov to 16 Nov** while views and carts continue, and the cart count steps up from ~20k to ~70k per day on **8 Nov** while purchases stay flat.

    ![Daily views, carts and purchases with the 14-16 Nov purchase gap shaded](docs/figures/daily_events.png)
  - **Target:** 2,053,770 first-cart rows, 34.7% purchased. Conversion is highest for electronics (~0.39), peaks around 12:00 UTC (~0.43) and is lowest around 01:00 UTC (~0.13), and falls as views before the cart rise (0.43 with no earlier view → 0.27 at 20+) (figure below). By day it is ~0.52 until 7 Nov, ~0.43 from 8–13 Nov, near **0 on 15 Nov**, and ~0.46 afterwards.

    ![Conversion by category (sorted), hour, cart date (gap shaded) and views before the cart; all axes from zero](docs/figures/conversion_breakdowns.png)

    *Figures redrawn after the Phase-1 feedback (labelled y-axes, sorted category bars, conversion axes from zero, 14-16 Nov marked); the original notebook exports stay in [`evidence/eda/`](evidence/eda/).*
  - **Correlations with the target** (Pearson, full table): `user_prior_purchase_per_cart` 0.29 (null for 40% of rows), `weekday` −0.24, `user_prior_purchases` 0.16, `product_prior_purchases` 0.11, `product_prior_carts` 0.11, `user_prior_carts` 0.10; session-so-far views are weakly negative (−0.06); `hour_utc` is near 0 linearly although the hourly curve above is strongly non-linear.
- **Modeling readiness:** the pipeline output is complete and reproducible, but the EDA changes the Phase-2 plan in four ways.
  1. **Purchase-logging gap (≈14–16 Nov):** carts in these days look like non-purchases only because purchases were not recorded, so their labels are wrong. Phase 2 excludes carts from 14–16 Nov from training and evaluation (and reports this), and a future gate rule will WARN on days with carts but zero purchases.
  2. **The strong `weekday` correlation is mostly this artefact** (14–16 Nov are Thursday–Saturday); it will be re-checked after the exclusion and dropped if it does not hold.
  3. **Cart-logging step on 8 Nov** shifts the base rate (~0.52 → ~0.43). The time-ordered split keeps this out of the test window; the product-rate baseline is fit on the training period only.
  4. **Heavy users:** the top 0.1% of users are kept for now; Phase 2 compares results with and without them. Class balance (34.7% positive) is moderate, so ROC-AUC plus PR-AUC remain appropriate; nulls in the two rate features need imputation or a missing indicator fit on training data. The Phase-0 test claim about Black Friday still holds as a test-day check, but the main sale in this data is 15–17 Nov.
- **Features:** 18 features in four groups (cart context, session-so-far, user history, product history), all computed from events strictly before the cart. Full table with type, definition, availability and missing-value policy: [`docs/Features.md`](docs/Features.md). Feature rows: **2,053,770** (one per session-product first cart), **713,140 purchased (34.7%)**, 1,340,630 not purchased. Purchases without an earlier cart of the same product in the session (excluded from the target): **144,744 of 857,884** purchase pairs (16.9%).
- **Version numbers:** Delta counts metadata commits too. In each publish the data write is one commit, followed by the table/column comments and properties (13 commits for silver, 2 for features), so run 1 ends at silver v14 and features v2. Each run records the final version it read and wrote in `success.json`.
- **Saved feature version:** Delta table `dsai3202_databricks.s_60304642.project_features_v1` at `curated/project/features_v1`, property `project.feature_version = 1`, Delta version recorded per run in `success.json`; reproducible from `pipeline/04_features.py` + the silver version.
- **Leakage risks and planned split:** see [`docs/Features.md#leakage-risks-and-how-they-are-handled`](docs/Features.md#leakage-risks-and-how-they-are-handled). Phase 2 splits by `cart_date` in time order and fits all learned preprocessing on the training period only.

## Model and evaluation

**Question tested (H1):** do session and user-history features predict purchase-after-cart better than knowing how often the product is usually bought? Pass = test ROC-AUC gain ≥ 0.05 over the baseline, a 95% CI that excludes zero, and a gain on every test day including Black Friday.

### Data, split and leakage control

| | Rule | Rows | Purchased |
|---|---|---|---|
| Train | `cart_date` 1–13 and 17–20 Nov | 840,899 | 48.4% |
| Validation | 21–24 Nov | 189,694 | 46.0% |
| **Test (untouched)** | **25–30 Nov** (incl. Black Friday 29 Nov) | **318,147** | 45.7% |
| Excluded | 14–16 Nov — purchases were not logged (Phase-1 EDA), so these labels are wrong | 705,030 | 10.5% (vs ~46% on normal days) |
| **Total** | = Phase-1 feature table, Delta version 5 | **2,053,770** | |

- **Time-ordered split, not random**: the model is used on future carts, and the Phase-1 features count a user's and a product's history, so random rows would put "future" sessions in training. The rule lives in [`ml_contract.py`](phase2/project/ml_contract.py) and runs on the retained, hash-checked snapshot; the job logs a SHA-256 of each part's sorted row keys (`split_id ad8b6293fc6dccee`, [`splits.json`](evidence/phase2/training/splits.json)), so the exact membership can be re-proved.
- **Point-in-time features only**: every feature uses events strictly before the cart (Phase 1, [`docs/Features.md`](docs/Features.md)). Identifiers, `cart_ts`/`cart_date` and the label are never inputs.
- **`weekday` dropped**: its −0.24 correlation came from the 14–16 Nov gap (Phase-1 finding 2), and each weekday occurs only ~4 times in one month, so it would learn calendar events rather than behaviour.
- **Learned preprocessing fits on training rows only**: median imputation (+ missing-value indicators, because a null rate means "no earlier cart") and one-hot `category_l1` sit inside the same scikit-learn `Pipeline` as the model, fitted on the training days.
- **No sampling**: all rows are used. The pilot run (job `amusing_heart_m4fwpv2bgz`) used a hash-chosen 10% of sessions only to test the job end to end; it is not registered.

### Models

| Model | Role | Why |
|---|---|---|
| Majority class | floor | what "always no" scores |
| **Product purchase rate in the training days** (smoothed towards the category rate with 20 pseudo-carts; unseen product → category rate) | **baseline (Phase 0)** | what a shop knows without any behaviour data |
| Logistic regression (log1p + scaling) | reference | is a linear model enough? |
| **XGBoost** (hist, learning rate 0.1, subsample 0.8, colsample 0.8) | **candidate** | count features are skewed and interact (e.g. many earlier views *and* no earlier purchase); trees handle missing values and thresholds without manual binning; fast enough to serve one row in ~4 ms |

**Model choices used validation only:** depth ∈ {4, 6, 8} with early stopping on validation AUC (50 rounds). All three reached validation AUC 0.7406–0.7407, so the result does not hinge on tuning; depth 6 with 214 trees won and is also the smallest. The decision threshold **0.3756** maximises validation F1 and is stored **inside** the model (`FixedThresholdClassifier`, as in Lab 9), so the endpoint decides exactly like the evaluated run. The test days were scored once, after these choices.

### Results on the untouched test days (25–30 Nov, 318,147 carts)

![Test ROC-AUC and PR-AUC for majority class, baseline, logistic regression and XGBoost](docs/figures/test_model_comparison.png)

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | Log loss |
|---|---|---|---|---|---|---|---|
| Majority class | 0.500 | 0.457 | 0.000 | – | 0.000 | 0.543 | – |
| Baseline: product rate | 0.613 | 0.555 | 0.628 | 0.463 | 0.977 | 0.472 | 0.672 |
| Logistic regression | 0.736 | 0.710 | 0.666 | 0.577 | 0.787 | 0.639 | 0.605 |
| **XGBoost (registered)** | **0.743** | **0.721** | **0.668** | **0.578** | **0.792** | **0.641** | **0.592** |

ROC-AUC (ranking quality, the hypothesis metric) and PR-AUC suit a 46%-positive target where the business acts on a ranked list; F1/precision/recall describe the yes/no decision at the stored threshold. Full numbers: [`metrics.json`](evidence/phase2/training/metrics.json).

![Baseline and XGBoost ROC-AUC on each test day](docs/figures/test_auc_by_day.png)

### Hypothesis outcome: supported

| Criterion | Result | |
|---|---|---|
| Test ROC-AUC gain ≥ 0.05 | **+0.131** (0.743 − 0.613) | ✅ |
| 95% CI of the gain excludes zero | **[+0.128, +0.133]**, 1,000 Poisson bootstrap replicates **clustered by user** (rows of one user move together), 0 of 1,000 ≤ 0 | ✅ |
| Gain on every test day, incl. Black Friday | +0.122 to +0.136; **29 Nov +0.129** on the busiest test day (63,508 carts) | ✅ |

Source: [`verdict.json`](evidence/phase2/training/verdict.json), [`per_day_test.csv`](evidence/phase2/training/per_day_test.csv).
**Honest reading:** logistic regression is only 0.007 AUC behind XGBoost, so most of the gain comes from the **behaviour features**, not from the algorithm. The top XGBoost features by gain are `user_prior_purchases` (0.34) and `user_prior_purchase_per_cart` (0.14) ([`feature_importance.csv`](evidence/phase2/training/feature_importance.csv)) — a shopper's own purchase history is the strongest signal.

### Error analysis

![Baseline and XGBoost ROC-AUC per slice of the test days](docs/figures/test_slices.png)

- **Relevant slice — new users** (no earlier cart, 34% of test carts): XGBoost AUC **0.643** vs **0.764** for returning users, error rate 41% vs 33%. With no history, the model falls back on session and product signals, which are weak. This is the slice where a marketing team should trust the score least ([`slices_test.csv`](evidence/phase2/training/slices_test.csv)).
- **Products unseen in training** (5%): the baseline collapses to the category rate (AUC 0.512), XGBoost keeps 0.734 because it uses the running product counters and the user.
- **Heavy users** (top 0.1% by earlier events, possible bots, 1,246 carts) score *better* (0.840); removing them changes overall AUC by < 0.001 (0.7429 vs 0.7434), so keeping them (Phase-1 open question 4) does not drive the result.
- **Representative errors** ([`representative_errors.csv`](evidence/phase2/training/representative_errors.csv), 10 most confident of each kind): *false positives* (p ≈ 0.95–0.97) are loyal repeat buyers (20–40 earlier purchases, 70–85% of their carts bought, mostly electronics) who did not buy this time — the model over-trusts history. *False negatives* (p ≈ 0.03–0.04) are users with earlier carts but **zero** purchases, mostly carting around 02:00 UTC, who bought anyway.

### Limitations

- One month (Nov 2019); history features start on 1 Nov, so early-month rows have short histories. Behaviour in other months is untested.
- Excluding 14–16 Nov removes **34% of all carts**, i.e. the peak-sale days: the model never learned or was tested on sale-day behaviour.
- The 8 Nov cart-logging step changes the base rate (~0.52 → ~0.45); all three splits are after it except the first week of training.
- The input is computed features (one row per first cart), not raw clicks: a caller needs the Phase-1 feature logic to use the endpoint.
- The threshold maximises F1; a campaign with a fixed budget would pick its own cut-off from the probabilities.

## Traceability and deployment

### Lineage: from the Kaggle file to the deployed answer

| Asset | Identifier | Evidence |
|---|---|---|
| Source file | `2019-Nov.csv`, SHA-256 `addd9a27…` | Phase 1, [`source-manifest.json`](evidence/ingestion/source-manifest.json) |
| Feature table | `project_features_v1`, **Delta version 5**, feature set v1 | Phase 1 rerun `926454798811512` |
| Export (plain Parquet) | `curated/project/features_v1_export/delta_v5/` + `_source.json`, written with `mode("error")` | [`pipeline/07_training_snapshot.py`](pipeline/07_training_snapshot.py) |
| **Retained snapshot** | `curated/project_snapshots/bf8afb48…2246ba/features/` — folder named after the SHA-256 of its manifest; 8 parts, each with its SHA-256; never overwritten | [`retained_manifest.json`](evidence/phase2/data/retained_manifest.json) |
| **Data asset** | `cart-features:1` → that folder (tags: Delta version, rows, snapshot hash) | [`data-asset.yml`](phase2/project/data-asset.yml) |
| Code | commit **`744c2e0`** (logged as `git_commit` by the job) | – |
| Environments | `cart-env:1` (training), `cart-inference-env:1` (serving): same pins — Python 3.11.9, scikit-learn 1.5.2, xgboost 2.1.1, pandas 2.2.3, MLflow 2.17.2 | [`conda.yml`](phase2/project/conda.yml), [`inference-conda.yml`](phase2/deploy/inference-conda.yml), [`environment.json`](evidence/phase2/training/environment.json) |
| **Training run** | Azure ML job **`tidy_tree_drlxg7v6xr`** (experiment `cart-conversion-phase2`, serverless), seed 42; verifies the snapshot hash before training | [`std_log_full.txt`](evidence/phase2/training/std_log_full.txt) |
| **Registered model** | **`cart-conversion:1`** (`mlflow_model`): the fitted preprocessing + XGBoost + threshold in one Pipeline. Tags: commit, run, data asset and hash, feature set, split id, test membership hash, seed, hyper-parameters, threshold, test metrics of model **and** baseline, CI, verdict, limitations | [`model-v1.yml`](evidence/phase2/training/model-v1.yml) |
| **Deployed version** | endpoint **`epdsai320260304642`**, deployment **`blue`** = `cart-conversion:1`, 100% traffic | [`deployment_blue.json`](evidence/phase2/deployment/deployment_blue.json), [`init_log_line.txt`](evidence/phase2/deployment/init_log_line.txt) |

The registration file is generated from what the run logged (`model_yml.py`, as in Lab 9), not typed by hand. A versioned name always points at retained bytes: `train.py` refuses to run if any part's hash differs from the manifest.

### Input contract

`POST https://epdsai320260304642.qatarcentral.inference.ml.azure.com/score`, headers `Authorization: Bearer <key>` and `Content-Type: application/json`.

- **Accepts computed features, not raw events**: one object per cart = the 17 model fields of [`docs/Features.md`](docs/Features.md), plus an optional `id` that is echoed back. 1–1,000 objects per request.
- **Types**: `category_l1` text (unseen categories are accepted); all other fields JSON numbers; only `user_prior_purchase_per_cart` and `product_prior_conv_rate` may be `null` (= no earlier cart). Counts and `price` ≥ 0, `brand_known` 0/1, `hour_utc` 0–23. `true`/`false` are not numbers.
- **Output (HTTP 200)**: `{"ids": [...], "predictions": [0|1], "probabilities": [P(purchase), 6 decimals], "threshold": 0.3756, "model": "cart-conversion:1", "n": k}`.
- **Errors**: `score.py` answers 400 with `{"error": "...", "expected_columns": [...], "nullable": [...]}`. The managed endpoint gateway relabels any non-200 answer as **HTTP 424** and keeps the 400 in the response header `ms-azureml-model-error-statuscode`; the JSON body is unchanged. Larger batches: split into ≤ 1,000 rows.

```json
{"data": [{"id": "my-cart-1", "price": 163.17, "brand_known": 1, "hour_utc": 17, "session_elapsed_sec": 409,
  "session_views_before": 6, "session_same_product_views_before": 1, "session_carts_before": 2,
  "user_prior_events": 169, "user_prior_sessions": 15, "user_prior_carts": 35, "user_prior_purchases": 29,
  "user_prior_purchase_per_cart": 0.83, "user_days_since_first_seen": 2.28, "product_prior_carts": 46901,
  "product_prior_purchases": 14984, "product_prior_conv_rate": 0.32, "category_l1": "electronics"}]}
```

Ready-made valid requests: [`sample-request.json`](evidence/phase2/deployment/sample-request.json) (3 test carts) and [`inputs.json`](evidence/phase2/deployment/inputs.json) (500).

**Getting the features for a cart.** For any cart in the dataset, read its row from the published table: `SELECT * FROM dsai3202_databricks.s_60304642.project_features_v1 VERSION AS OF 5 WHERE user_session = '…' AND product_id = …` and drop `user_session, product_id, user_id, cart_ts, cart_date, weekday, purchased`. For new events, run `pipeline/04_features` over the events up to the cart: each field is a count, rate or time difference over strictly earlier events (definitions in `docs/Features.md`).

### Deployment configuration and repeatable setup

Managed online endpoint, key auth; deployment `blue`: `cart-conversion:1`, `score.py`, `cart-inference-env:1`, **1 × Standard_DS2_v2**, request timeout 10 s, 2 concurrent requests per instance ([`blue.yml`](phase2/deploy/blue.yml), [`endpoint.yml`](phase2/deploy/endpoint.yml)). From the course VM with the Lab-3 identity:

```bash
git clone https://github.com/Farid-Abdullah/dsai3202-project-phase1.git && cd dsai3202-project-phase1
source phase2/scripts/00_env.sh                 # names, az defaults, VM packages
bash phase2/scripts/01_register_envs.sh         # cart-env:1, cart-inference-env:1
# Databricks: run pipeline/07_training_snapshot (widgets lake, schema) -> prints the export folder
bash phase2/scripts/02_retain_data.sh project/features_v1_export/delta_v5   # retained snapshot + cart-features:1
bash phase2/scripts/03_train.sh full            # training job (download outputs: phase2/project/download_run.py)
bash phase2/scripts/04_register_model.sh        # cart-conversion:<n> from the run's logged values
bash phase2/scripts/05_deploy.sh                # endpoint + blue (≈ 8 min)
bash phase2/scripts/06_verify.sh                # section III checks
```

**Web page (Lab 10 step 3.5, by hand):** in a second SSH window `source phase2/scripts/00_env.sh && cd phase2/project && python3 -m uvicorn webapp:app --host 0.0.0.0 --port 8080`; in the portal add the inbound port rule `AllowWebApp` on `vm-titanic-lab2` (TCP 8080, Allow); open `http://<VM public IP>:8080`. Afterwards Ctrl+C and delete the rule.

**Access:** the instructor needs Reader on resource group `rg-dsai3202-farid-60304642` to see the workspace, and the scoring URI + key (`az ml online-endpoint get-credentials -n epdsai320260304642`), shared privately — never committed.
**Redeploy** (assessment window, presentation): `source phase2/scripts/00_env.sh && bash phase2/scripts/05_deploy.sh 1 && bash phase2/scripts/06_verify.sh` — the model, data asset, environments and snapshot are kept, so the same version comes back.

## Verification and resource use

All checks call the live endpoint from the course VM; inputs, outputs and the answering model version are saved in [`evidence/phase2/deployment/`](evidence/phase2/deployment/).

| Check | Method | Result |
|---|---|---|
| **Functional** | 3 valid requests (3 rows; nullable rates `null`; unseen category) and 9 invalid ones (empty body, not JSON, no `data` key, missing field, wrong type, `null` in a non-nullable field, negative price, hour 27, 1,001 rows) | **12/12 pass**; every answer names `cart-conversion:1`; invalid ones get a specific `error` ([`functional_blue.json`](evidence/phase2/deployment/functional_blue.json)) |
| **Offline = deployed** | The same 500 fixed test rows (chosen by a hash of the row key) scored by the registered model downloaded to the VM and by the endpoint, **matched by id**; tolerance **1e-6** because `score.py` rounds to 6 decimals (max rounding error 5e-7) | **SAME**: 500/500 matched, max \|diff\| **4.97e-7**, 500/500 labels equal; the VM's copy also equals the training job's own reload (diff 0) ([`same_input_blue.json`](evidence/phase2/deployment/same_input_blue.json)) |
| **Web front end** | `phase2/project/webapp.py` (adapted from Lab 10 `webapp.py`) runs on the VM on port 8080: a form with the 17 features grouped as cart / session / shopper / product, prefilled with real test carts. The browser sends the form to the VM, which adds the key and calls the endpoint, so the key never reaches the browser | Answers show the purchase probability against the threshold, the label, the model version and the deployment; invalid values show the endpoint's own error; every call is logged in [`webapp.json`](evidence/phase2/deployment/webapp.json) |
| **Performance** | Target **p95 ≤ 1,000 ms** client-observed for one cart per request (same target as Lab 10); 200 sequential requests from the VM, plus 100-row batches | **p50 29.7 ms, p95 39.8 ms, p99 48.1 ms, 0 failures**; 100-row batch 35.6 ms ≈ **2,800 carts/s** ([`latency.json`](evidence/phase2/deployment/latency.json)). Model compute alone: 4.3 ms p95 in the job |

![Endpoint Test tab in Azure ML studio answering the sample request](evidence/phase2/deployment/test_tab.png)

![Web page on the VM answering a real test cart through the endpoint](evidence/phase2/deployment/webapp.png)

**Cost/performance choice:** one **Standard_DS2_v2** instance ($0.137 per hour in Qatar Central, Lab 10 price list) instead of the DS3_v2 Azure suggests. Measured p95 is 40 ms against a 1,000 ms target and a 100-row batch takes 36 ms, so a larger VM would add cost (DS3_v2 is about twice the price) without a user-visible gain. Training ran on **serverless** compute (no cluster to forget; the full job ran ~4 min, the pilot 2 min) and the depth search ran inside one job instead of a 12-trial sweep.
**Cleanup:** `bash phase2/scripts/07_cleanup.sh` deletes only the endpoint (the only hourly cost; ≈ $3.30 per day if left running) and keeps model versions, data asset, environments, snapshot and job history. Delete the `AllowWebApp` port rule after using the web page, stop the VM and terminate the Databricks cluster. Planned: keep the endpoint during the D2L assessment window, delete it, and redeploy (≈ 8 min) for the presentation.

## Submission

- **Submitted commit:** tag `phase2-submission` on `main`.
- **Presentation:** PowerPoint in `docs/` (added before submission).
- **Evidence:** [`evidence/phase2/`](evidence/phase2/) (training, data, deployment); Phase 1 evidence unchanged in `evidence/`.

## Resource use and contributions

- **Cost/performance choices:**
  - *Ingest inside Azure, not from a laptop:* the VM downloaded the 2.68 GB archive from Kaggle in 3 min 18 s (14.5 MB/s) and uploaded the 9.0 GB CSV to the lake in **0.70 min**; reading it back for the hash check took 130 s. A home connection would need hours for the same upload.
  - *Scan the 9 GB CSV once:* `01_clean` saves every row with its verdict as run-scoped Parquet (`bronze_checked`) and derives rejects, duplicates and staging from that, instead of re-parsing the CSV three times. Measured: the full four-task chain over 67.5M rows took **9 min 31 s** (run 1) and **8 min 45 s** (rerun) on the 2-worker course cluster.
  - *One existing all-purpose cluster for all four tasks* instead of a new job cluster per task (each cold start took several minutes in this workspace); 60-minute auto-termination.
- **Cleanup and restart:** terminate the Databricks cluster; stop the VM (`Stopped (deallocated)`); keep the lake, tables and run folders for Phase 2. Large local files on the VM live in `~/project-ingest/` (outside the repo) and can be deleted after ingestion. Restart: start the VM/cluster and rerun from step 3 or 5; all steps are idempotent or create a new run folder.
- **Contributions:** individual project — Farid Abdul Rehman: all ingestion, pipeline, modelling, Azure ML runs, deployment, verification, analysis and documentation (Phases 1 and 2).
- **Reused code:** adapted from DSAI3202 Lab-3 (download → hash/manifest → AzCopy with `--overwrite=false` → read-back verify → retry receipts), Lab-5 (validation rules with disjoint reasons, balanced counts, Delta) and Lab-6 (prepare → validate → publish job, per-run folders with `mode("error")`, gate JSON, table publish pattern with `insertInto`, `VERSION AS OF`). Changes for this dataset: CSV with text-first parsing and `try_cast`, event-level dedupe without a natural key, reject-rate and manifest-completeness stop rules, a separate corrupted test input, sessionised target and point-in-time window features, hash fingerprints instead of `exceptAll` for 67M-row comparisons.
- **Reused code, Phase 2** (each file names its source in its docstring; full table in [`phase2/PHASE2.md`](phase2/PHASE2.md)):

  | Phase-2 file | Adapted from | Main changes |
  |---|---|---|
  | `phase2/project/retain_data.py` | Lab 8 `retain_data.py` | source = Delta-version export with `_source.json`; prefix `project_snapshots/`; asset `cart-features` |
  | `phase2/project/ml_contract.py` | `_common/ml_contract.py` | `snapshot_fingerprint` unchanged; row key (user_session, product_id); fixed date rule with excluded days |
  | `phase2/project/train.py` | Lab 9 `train.py` | product-rate baseline, XGBoost with validation early stopping, threshold on validation, one test evaluation, clustered bootstrap CI, per-day results, slices, consistency rows |
  | `phase2/project/{conda,environment,job}.yml` | Lab 8 | + `xgboost-cpu==2.1.1`; project inputs |
  | `phase2/project/{model_yml,aml_common}.py` | Lab 9 | project tags (commit, model + baseline test metrics, verdict, limitations) |
  | `phase2/project/score.py`, `phase2/deploy/*.yml` | Lab 10 | text field, 2 nullable fields, range checks, HTTP 400 (Lab 10 stretch 2); blue only |
  | `phase2/project/webapp.py` | Lab 10 `webapp.py` (port rule added by hand, as in step 3.5) | 17 fields grouped with their feature names, category picker, empty rates sent as null, real test carts as examples, 424 errors shown |
  | `phase2/project/{check_deployment,same_input_check,latency_check,p2_common}.py` | Lab 10 `check_deployment.py`, `same_input_check.py`, `send_100.sh`, `lab10_common.py` | 12 cases; 500 fixed test rows written by the job; tolerance 1e-6; 424 gateway handling |
  | `pipeline/07_training_snapshot.py`, `phase2/project/download_run.py`, `docs/make_figures.py` | new | Delta→Parquet export; MLflow download (CLI bug workaround); README figures redrawn from the saved EDA and training outputs |

  **Differences from the labs, on purpose:** no feature store (optional in Phase 2; the feature list is fixed in `ml_contract.py`); the depth search runs inside one job instead of a Lab-9 sweep; one deployment (`blue`) instead of blue/green; bad input returns 400 (Lab 10 returns 200).

## AI use

**Phase 1:** Claude (Anthropic). Full record of requests, responses and my changes: [evidence/AI_Use_Record_Phase1.pdf](evidence/AI_Use_Record_Phase1.pdf).

**Phase 2:** Claude (Anthropic). Full record of requests, responses and my changes: [evidence/AI_Use_Record_Phase2.pdf](evidence/AI_Use_Record_Phase2.pdf)

All numbers in this README come from the saved evidence files.