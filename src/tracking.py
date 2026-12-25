# MLflow: saves every training run and keeps the model versions
# the api uses the version with the alias "champion". A new version becomes the champion only if its
# test error is not worse than the old one by more than 0.5 (smaller differences are just noise)
# the project also works without MLflow, then the api takes the model from models/
import os
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parent.parent
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
ALLOWED_DIFFERENCE = 0.5


def is_running():
    try:
        import mlflow  # not installed in the docker image
        return requests.get(f"{TRACKING_URI}/health", timeout=2).ok
    except (ImportError, requests.exceptions.RequestException):
        return False


def get_champion(client, name):
    from mlflow.exceptions import MlflowException
    try:
        return client.get_model_version_by_alias(name, "champion")
    except MlflowException:        # no champion yet
        return None


def log_model(group, folder, params, meta):
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("rentscope-almaty")
    client = MlflowClient()
    name = f"rentscope-{group}"
    mape = meta["test_scores"]["MAPE %"]

    with mlflow.start_run(run_name=f"{group} {meta['trained_at']}") as run:
        mlflow.log_params(params)
        mlflow.log_param("group", group)
        mlflow.log_param("snapshot", meta["snapshot"])
        mlflow.log_param("n_train", meta["n_train"])
        mlflow.log_metric("test_mape", mape)
        mlflow.log_metric("test_mae", meta["test_scores"]["MAE ₸"])
        mlflow.log_metric("test_rmse", meta["test_scores"]["RMSE ₸"])
        mlflow.log_metric("test_r2_log", meta["test_scores"]["R² (log)"])
        for k, v in meta["limits_pct"].items():
            mlflow.log_metric(f"limit_{k}_pct", v)
        mlflow.log_artifacts(str(folder), artifact_path="engine")     # all files that the api needs

    # register the new version
    if not client.search_registered_models(f"name = '{name}'"):
        client.create_registered_model(name)
    version = client.create_model_version(name, f"{run.info.artifact_uri}/engine", run.info.run_id)
    client.set_model_version_tag(name, version.version, "test_mape", mape)

    champion = get_champion(client, name)
    if champion is None or mape <= float(champion.tags["test_mape"]) + ALLOWED_DIFFERENCE:
        client.set_registered_model_alias(name, "champion", version.version)
        print(f"MLflow: {name} version {version.version} is the new champion")
    else:
        print(f"MLflow: {name} version {version.version} is worse than the champion, not used")


def download_champion(group):
    # returns the folder with the champion model and its version, or None if MLflow is not used
    if not is_running():
        return None
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(TRACKING_URI)
    champion = get_champion(MlflowClient(), f"rentscope-{group}")
    if champion is None:
        return None
    folder = PROJECT / "mlflow_data" / "serving" / group / f"v{champion.version}"
    if not (folder / "engine" / "meta.json").exists():
        folder.mkdir(parents=True, exist_ok=True)
        mlflow.artifacts.download_artifacts(run_id=champion.run_id, artifact_path="engine", dst_path=str(folder))
    return folder / "engine", champion.version
