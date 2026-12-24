# starts everything without docker: MLflow, the api and the app
# usage: python run.py       app: http://localhost:8501   api: http://localhost:8000/docs   MLflow: http://localhost:5050
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent


def start(command):
    return subprocess.Popen([sys.executable, "-m"] + command.split(), cwd=ROOT)


def wait_for(url):
    for _ in range(60):
        try:
            if requests.get(url, timeout=2).ok:
                return
        except requests.exceptions.RequestException:
            pass
        time.sleep(1)
    print("no answer from", url)


# keys from .env (the 2GIS key is used to search addresses)
if (ROOT / ".env").exists():
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip()

(ROOT / "mlflow_data").mkdir(exist_ok=True)
servers = [start("mlflow server --host 127.0.0.1 --port 5050 "
                 "--backend-store-uri sqlite:///mlflow_data/mlflow.db --artifacts-destination mlflow_data/artifacts")]
wait_for("http://127.0.0.1:5050/health")

# models/ is not in git, so the first start has to train them (about 1 minute)
if not (ROOT / "models" / "monthly" / "model.joblib").exists():
    subprocess.run([sys.executable, "src/train.py"], cwd=ROOT, check=True)

servers.append(start("uvicorn api.main:app --port 8000"))
wait_for("http://127.0.0.1:8000/")
servers.append(start("streamlit run app/app.py --server.port 8501 --server.headless true "
                     "--browser.gatherUsageStats false"))
print("\napp: http://localhost:8501   api: http://localhost:8000/docs   MLflow: http://localhost:5050"
      "\nCtrl+C to stop\n")
try:
    servers[-1].wait()
except KeyboardInterrupt:
    pass
for server in servers:
    server.terminate()
