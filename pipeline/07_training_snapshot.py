# Databricks notebook source
# MAGIC %md
# MAGIC # 07_training_snapshot - export one feature version as plain Parquet for Azure ML (Phase 2)
# MAGIC
# MAGIC **Why this notebook exists.** Labs 8-10 train from a folder of plain Parquet files. `project_features_v1`
# MAGIC is a Delta table: its folder also holds files from older versions, so copying the folder would mix versions.
# MAGIC This notebook reads ONE pinned Delta version (`VERSION AS OF`) and writes it once as plain Parquet with
# MAGIC `mode("error")` (an existing export is never replaced), plus `_source.json` (table, version, fingerprint).
# MAGIC In the labs this role was played by Lab-7's conversion to `curated/features_v1_ts`.
# MAGIC Next step, on the VM: `python3 phase2/project/retain_data.py $SA <folder printed below>` (Lab-8 pattern).
# MAGIC
# MAGIC Widgets: `lake`, `schema` (same values as the Phase-1 job) and optionally `features_version` (empty = latest).

# COMMAND ----------

# MAGIC %run ./00_common

# COMMAND ----------

dbutils.widgets.text("features_version", "")
fv_widget = dbutils.widgets.get("features_version").strip()

latest = int(spark.sql(f"DESCRIBE HISTORY {FEATURES_TABLE}").agg(F.max("version")).first()[0])
FV = int(fv_widget) if fv_widget else latest
EXPORT = uri("curated", f"project/features_v{FEATURE_VERSION}_export/delta_v{FV}")
print(f"{FEATURES_TABLE}: latest Delta version {latest}, exporting version {FV} to {EXPORT}")

src = table_version(FEATURES_TABLE, FV)
fp = fingerprint(src)
print("fingerprint of the Delta version:", fp)

# COMMAND ----------

if exists(f"{EXPORT}/_source.json"):
    print("Export already exists - verifying it instead of writing again.")
else:
    src.repartition(8).write.mode("error").parquet(EXPORT)   # refuses an existing folder

back = spark.read.parquet(EXPORT)
assert fingerprint(back) == fp, "read-back fingerprint differs from the Delta version"

source = {"source_table": FEATURES_TABLE, "source_path": FEATURES_PATH, "source_delta_version": FV,
          "feature_set_version": FEATURE_VERSION, "fingerprint": fp, "columns": back.columns,
          "exported_by_run": RUN_ID, "verified_utc": datetime.datetime.utcnow().isoformat() + "Z"}
if not exists(f"{EXPORT}/_source.json"):
    write_json(f"{EXPORT}/_source.json", source)

print("\nEXPORT VERIFIED:", fp["rows"], "rows from Delta version", FV)
print("On the VM run:\n  python3 phase2/project/retain_data.py $SA", EXPORT.split(".dfs.core.windows.net/", 1)[1])
