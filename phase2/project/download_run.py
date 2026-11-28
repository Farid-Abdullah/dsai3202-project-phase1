"""Download everything a job logged (outputs/, model/, user_logs/) to phase2/runs/<job>/ via MLflow.
Workaround for the az ml CLI bug in 'az ml job download' (BatchGetResolvedUrisDto 'values')."""
import sys
import mlflow.artifacts
from aml_common import WEEK, connect

connect()
job = sys.argv[1]
dst = WEEK / "runs" / job
dst.mkdir(parents=True, exist_ok=True)
mlflow.artifacts.download_artifacts(run_id=job, dst_path=str(dst))
print("downloaded to", dst)
