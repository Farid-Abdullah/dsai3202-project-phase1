"""Shared by check_deployment.py, same_input_check.py and latency_check.py.

Adapted from DSAI3202 Lab-10 project/lab10_common.py: az(), local_model() (download the registered version
once, load it with MLflow) and Endpoint (URI + key + one POST). Changed: names come from the environment set by
phase2/scripts/00_env.sh instead of the lab handoff; post() also returns HTTP errors (score.py answers 400) and
the client-observed time.
"""
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

WEEK = pathlib.Path(__file__).resolve().parent.parent          # phase2/
EVIDENCE = WEEK.parent / "evidence" / "phase2" / "deployment"
MODEL = os.environ.get("MODEL", "cart-conversion")


def az(*args, timeout=300) -> str:
    r = subprocess.run(["az", *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        sys.exit(f"az {' '.join(args[:3])} failed: {r.stderr.strip()[:300]}")
    return r.stdout.strip()


def deployed_version(ep: str, deployment: str = "blue") -> str:
    m = az("ml", "online-deployment", "show", "-n", deployment, "-e", ep, "--query", "model", "-o", "tsv")
    return m.rstrip("/").split("/")[-1].split(":")[-1]


def local_model(name: str, version: str):
    """Download the registered version once (phase2/model-v<version>/), then load it with MLflow (Lab 10)."""
    import mlflow.sklearn
    dl = WEEK / f"model-v{version}"
    if not list(dl.rglob("MLmodel")):
        print(f"downloading {name}:{version} from the registry (once) ...")
        az("ml", "model", "download", "-n", name, "-v", str(version), "--download-path", str(dl), timeout=900)
    mlmodel = next(dl.rglob("MLmodel"), None)
    if mlmodel is None:
        sys.exit(f"no MLmodel file under {dl}. Delete the folder and run again: rm -rf {dl}")
    return mlflow.sklearn.load_model(str(mlmodel.parent))


def save(name: str, obj) -> pathlib.Path:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    p = EVIDENCE / name
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


def load_fixed_inputs():
    f = EVIDENCE / "inputs.json"
    if not f.exists():
        sys.exit(f"{f} missing: run bash phase2/scripts/04_register_model.sh first (it copies the job's fixed rows)")
    return json.loads(f.read_text())


class Endpoint:
    def __init__(self):
        self.name = os.environ.get("EP") or sys.exit("EP is empty: source phase2/scripts/00_env.sh")
        self.uri = az("ml", "online-endpoint", "show", "-n", self.name, "--query", "scoring_uri", "-o", "tsv")
        self.key = az("ml", "online-endpoint", "get-credentials", "-n", self.name, "--query", "primaryKey", "-o", "tsv")

    def post(self, body, raw=False, deployment="", timeout=90):
        """Returns (status, body, served_by, ms). body is parsed JSON when possible."""
        data = body if raw else json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        if deployment:
            headers["azureml-model-deployment"] = deployment
        req = urllib.request.Request(self.uri, data=data, headers=headers, method="POST")
        self.model_status = ""
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                status, text, by = r.status, r.read().decode(), r.headers.get("azureml-model-deployment", "")
        except urllib.error.HTTPError as e:
            status, text, by = e.code, e.read().decode(errors="replace"), e.headers.get("azureml-model-deployment", "")
            self.model_status = e.headers.get("ms-azureml-model-error-statuscode", "")
        ms = (time.perf_counter() - t0) * 1000
        try:
            out = json.loads(text)
            if isinstance(out, str):          # a double-encoded body (Lab-10 note)
                out = json.loads(out)
        except ValueError:
            out = text
        return status, out, by, ms
