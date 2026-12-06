# runs RentScope locally without docker: MLflow server, trains the models if needed, then the api and the app
#   python run.py      ->  app: http://localhost:8501   api docs: http://localhost:8000/docs
#                          MLflow: http://localhost:5050   (Ctrl+C stops everything)
# MLflow is optional: without it (pip install mlflow) the api serves models/ directly
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
MLFLOW_URI = "http://127.0.0.1:5050"
# keys from .env (TWOGIS_API_KEY is used by the api for address search)
if (ROOT / ".env").exists():
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
os.environ.setdefault("MLFLOW_TRACKING_URI", MLFLOW_URI)

procs = []


def up(url):
    try:
        return requests.get(url, timeout=2).ok
    except requests.RequestException:
        return False


# 1. MLflow tracking server + model registry (sqlite file + artifact folder in mlflow_data/)
try:
    import mlflow  # noqa: F401
    has_mlflow = True
except ImportError:
    has_mlflow = False
    print("MLflow is not installed -> running without it (pip install mlflow==3.18.0 to enable)")
first_time = has_mlflow and not (ROOT / "mlflow_data" / "mlflow.db").exists()
if has_mlflow and not up(MLFLOW_URI + "/health"):
    (ROOT / "mlflow_data").mkdir(exist_ok=True)
    print("starting MLflow ...")
    procs.append(subprocess.Popen([sys.executable, "-m", "mlflow", "server", "--host", "127.0.0.1", "--port", "5050",
                                   "--backend-store-uri", "sqlite:///mlflow_data/mlflow.db",
                                   "--artifacts-destination", "mlflow_data/artifacts"], cwd=ROOT))
    for _ in range(60):
        if up(MLFLOW_URI + "/health"):
            break
        time.sleep(1)
    else:
        print("MLflow did not start -> the api will use models/")

# 2. train when there are no models yet, or on the first MLflow start (so the registry has a champion)
if first_time or not all((ROOT / "models" / m / "model.joblib").exists() for m in ["daily", "monthly"]):
    print("training the models (about a minute)")
    subprocess.run([sys.executable, "src/train.py", "--no-compare"], cwd=ROOT, check=True)

# 3. api and app
procs.append(subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", "8000"], cwd=ROOT))
for _ in range(60):
    if up("http://127.0.0.1:8000/"):
        break
    time.sleep(1)
# headless: skip streamlit's first-run "Email:" question, which otherwise blocks the app from starting
procs.append(subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/app.py", "--server.port", "8501",
                               "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT))
print("\napp: http://localhost:8501   api docs: http://localhost:8000/docs"
      + ("   MLflow: http://localhost:5050" if has_mlflow else "") + "   (Ctrl+C to stop)\n")
try:
    for p in procs:
        p.wait()
except KeyboardInterrupt:
    for p in procs:
        p.terminate()
