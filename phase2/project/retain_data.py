"""Retain the exact exported feature bytes before registering the Phase-2 data asset.

python3 phase2/project/retain_data.py $SA project/features_v1_export/delta_v<V>
Reads the export written by pipeline/07_training_snapshot (Parquet parts + _source.json), hashes/copies the
parts into a content-addressed folder curated/project_snapshots/<sha256>/features/, writes its _manifest.json
and phase2/project/data-asset.yml. Never overwrites an existing snapshot. A rerun verifies it rather than
replacing it.

Adapted from DSAI3202 Lab-8 project/retain_data.py. Kept: the hash/copy/verify logic and refusal rules,
unchanged. Changed: the source is the Phase-1 feature export (_source.json in the lake) instead of
Lab-07/.source; the destination prefix is curated/project_snapshots; the asset is cart-features.
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) not in (3, 4):
        raise SystemExit("usage: python3 phase2/project/retain_data.py <lake-account> <export-folder> [data-version]")
    from adlfs import AzureBlobFileSystem
    from azure.identity import AzureCliCredential
    import pyarrow.parquet as pq
    lake, export = sys.argv[1], sys.argv[2].strip("/")
    version = sys.argv[3] if len(sys.argv) == 4 else "1"
    folder = "curated/" + export.removeprefix("curated/")
    fs = AzureBlobFileSystem(account_name=lake, credential=AzureCliCredential())
    if not fs.exists(folder + "/_source.json"):
        raise SystemExit(f"{folder}/_source.json missing: run pipeline/07_training_snapshot in Databricks first")
    source = json.loads(fs.cat_file(folder + "/_source.json"))
    files = sorted(p for p in fs.find(folder) if p.endswith(".parquet"))
    if not files:
        raise SystemExit("export is missing or empty")
    with tempfile.TemporaryDirectory(prefix="p2-retain-") as tmp:
        cached, parts = [], []
        for i, remote in enumerate(files):
            rel = remote.removeprefix(folder+"/")
            local = Path(tmp)/rel; local.parent.mkdir(parents=True, exist_ok=True)
            fs.get_file(remote, str(local))
            rows = pq.ParquetFile(local).metadata.num_rows
            parts.append({"path": rel, "sha256": sha(local), "rows": rows, "bytes": local.stat().st_size})
            cached.append(local)
            print(f"hashed {i+1}/{len(files)}: {rel} ({rows:,} rows)")
        rows = sum(p["rows"] for p in parts)
        if rows != int(source["fingerprint"]["rows"]):
            raise SystemExit("exported row count differs from _source.json; rerun 07_training_snapshot")
        provenance = {"format": 1, "source_table": source["source_table"],
                      "source_delta_version": source["source_delta_version"],
                      "feature_set_version": source["feature_set_version"],
                      "source_fingerprint": source["fingerprint"], "export_path": folder,
                      "parts": parts, "rows": rows}
        digest = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
        dst = f"curated/project_snapshots/{digest}/features"
        marker = dst+"/_manifest.json"
        if fs.exists(marker):
            old = json.loads(fs.cat_file(marker))
            if old != {**provenance, "snapshot_sha256": digest}:
                raise SystemExit("Existing snapshot manifest differs; refusing to overwrite it")
            actual = {p.removeprefix(dst+"/") for p in fs.find(dst) if p.endswith(".parquet")}
            if actual != {p["path"] for p in parts}:
                raise SystemExit("Retained snapshot part list differs; refusing to reuse it")
            for part in parts:
                h = hashlib.sha256()
                with fs.open(dst+"/"+part["path"], "rb") as f:
                    for chunk in iter(lambda: f.read(1024*1024), b""):
                        h.update(chunk)
                if h.hexdigest() != part["sha256"]:
                    raise SystemExit("Retained snapshot was modified; do not reuse its asset version")
            print("verified existing retained snapshot")
        else:
            existing = {p.removeprefix(dst+"/") for p in fs.find(dst)} if fs.exists(dst) else set()
            if existing - {p["path"] for p in parts}:
                raise SystemExit("Incomplete destination contains unexpected files; refusing to modify it")
            for local, part in zip(cached, parts):
                remote = dst+"/"+part["path"]
                if fs.exists(remote):
                    h = hashlib.sha256()
                    with fs.open(remote, "rb") as f:
                        for chunk in iter(lambda: f.read(1024*1024), b""):
                            h.update(chunk)
                    if h.hexdigest() != part["sha256"]:
                        raise SystemExit("Incomplete destination has different bytes; refusing to overwrite it")
                else:
                    fs.put_file(str(local), remote)
            fs.pipe_file(marker, json.dumps({**provenance, "snapshot_sha256": digest}, indent=2).encode())
        uri = f"abfss://curated@{lake}.dfs.core.windows.net/project_snapshots/{digest}/features/"
        yaml = (f"$schema: https://azuremlschemas.azureedge.net/latest/data.schema.json\n"
                f"name: cart-features\nversion: {version}\ntype: uri_folder\n"
                f"description: Retained copy of {source['source_table']} at Delta version "
                f"{source['source_delta_version']} (feature set v{source['feature_set_version']})\n"
                f"path: {uri}\ntags:\n  snapshot_sha256: {digest}\n"
                f"  source_table: {source['source_table']}\n"
                f"  source_delta_version: \"{source['source_delta_version']}\"\n"
                f"  feature_set_version: \"{source['feature_set_version']}\"\n"
                f"  rows: \"{rows}\"\n")
        (HERE/"data-asset.yml").write_text(yaml)
        (HERE.parent/".data_source.json").write_text(json.dumps({**provenance, "snapshot_sha256": digest, "path": uri}, indent=2)+"\n")
        print(f"retained {rows:,} rows; snapshot SHA-256 {digest}")
        print("wrote phase2/project/data-asset.yml; next: az ml data create -f phase2/project/data-asset.yml")


if __name__ == "__main__":
    main()
