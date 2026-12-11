# MLflow: experiment tracking + model registry (optional: everything works without it)
#
# src/train.py logs one run per market to the experiment "rentscope-almaty":
#   params    XGBoost settings, snapshot, feature set, data size
#   metrics   test and out-of-fold scores, verdict thresholds, the tourist-feature comparison
#   artifacts engine/ = model.joblib + meta.json + listings.csv (everything the api needs), plots
#   model     the sklearn pipeline, registered as rentscope-daily / rentscope-monthly
# promotion: the new version gets the alias "champion" (the one the api serves) only if its test MAPE is not
# worse than the current champion's by more than PROMOTE_TOLERANCE_PP (else it is registered but not served).
# The api (api/main.py) loads the champion of each market from MLflow and falls back to models/.
#
# server (started by run.py):  mlflow server --port 5050 --backend-store-uri sqlite:///mlflow_data/mlflow.db
#                                            --artifacts-destination mlflow_data/artifacts
import os
import shutil
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parent.parent
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
EXPERIMENT = "rentscope-almaty"
ALIAS = "champion"
PROMOTE_TOLERANCE_PP = 0.5      # ~ the fold-to-fold spread of CV MAPE (notebooks 03-04): smaller = noise
CACHE = PROJECT / "mlflow_data" / "serving"     # champion files downloaded for the api

os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")     # do not hang when the server is off
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")


def model_name(market):
    return f"rentscope-{market}"


def available(uri=TRACKING_URI):
    # mlflow installed and the tracking server answers
    try:
        import mlflow  # noqa: F401
    except ImportError:
        return False
    if not uri.startswith("http"):
        return True
    try:
        return requests.get(uri.rstrip("/") + "/health", timeout=2).ok
    except requests.RequestException:
        return False


def log_market(market, out_dir, params, meta, ablation_rows, input_example, model, promote="auto"):
    """Log one trained market to MLflow, register it, maybe promote it. Returns a short status line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    name = model_name(market)
    test, oof = meta["test_scores"], meta["oof_scores"]

    with mlflow.start_run(run_name=f"{market} · snapshot {meta['snapshot']}") as run:
        mlflow.set_tags({"market": market, "snapshot": meta["snapshot"], "model": meta["model"]})
        mlflow.log_params({**params, "market": market, "snapshot": meta["snapshot"],
                           "n_features": len(meta["numeric"]) + len(meta["categorical"]),
                           "n_train": meta["n_train"], "n_buildings": meta["n_buildings"],
                           "verdict_quantiles": "2.5 / 20 / 80 %"})
        clean = lambda k: k.replace(" ", "_").replace("%", "pct").replace("₸", "tenge").replace("²", "2") \
            .replace("(", "").replace(")", "")
        mlflow.log_metrics({f"test_{clean(k)}": v for k, v in test.items() if k != "n features"})
        mlflow.log_metrics({f"oof_{clean(k)}": v for k, v in oof.items()})
        mlflow.log_metrics({f"threshold_{k}_pct": v for k, v in meta["thresholds_pct"].items()})
        mlflow.log_metrics({f"verdict_share_{k.replace(' ', '_')}": v / sum(meta["verdict_counts"].values()) * 100
                            for k, v in meta["verdict_counts"].items()})
        for r in ablation_rows:                                   # with / without tourist features (same test set)
            tag = {"card + location + PM2.5": "base", "card + location + PM2.5 + tourist": "osm",
                   "card + location + PM2.5 + tourist + 2GIS": "osm_2gis",
                   "card + location + PM2.5 + tourist + 2GIS + text": "osm_2gis_text"}.get(r["features"], "other")
            mlflow.log_metric(f"ablation_test_MAPE_pct_{tag}", r["MAPE %"])

        # everything the api needs, so a registered version can be served without models/
        mlflow.log_artifacts(str(out_dir), artifact_path="engine")

        # verdict counts as a picture for the run page
        fig, ax = plt.subplots(figsize=(5, 3))
        vc = meta["verdict_counts"]
        order = [v for v in ["suspicious", "good deal", "fair price", "overpriced"] if v in vc]
        ax.bar(order, [vc[v] for v in order], color=["#7b3294", "#1a9850", "#4575b4", "#d73027"][:len(order)])
        ax.set_title(f"{market}: verdicts (out-of-fold)")
        mlflow.log_figure(fig, "verdicts.png")
        plt.close(fig)

        info = mlflow.sklearn.log_model(model, name="model", input_example=input_example,
                                        serialization_format="cloudpickle", registered_model_name=name)
        version = info.registered_model_version

    mape = test["MAPE %"]
    client.update_model_version(name, version, description=f"test MAPE {mape:.2f}%, snapshot {meta['snapshot']}, "
                                                            f"trained {meta['trained_at']}")
    client.set_model_version_tag(name, version, "test_mape", f"{mape:.4f}")
    try:
        champ = client.get_model_version_by_alias(name, ALIAS)
        champ_mape = float(champ.tags.get("test_mape", "inf"))
    except Exception:                                                     # no champion yet
        champ, champ_mape = None, float("inf")
    ok = promote == "yes" or (promote == "auto" and mape <= champ_mape + PROMOTE_TOLERANCE_PP)
    if ok:
        client.set_registered_model_alias(name, ALIAS, version)
        was = f" (was v{champ.version}, {champ_mape:.2f}%)" if champ else ""
        return f"MLflow: {name} v{version} registered and promoted to '{ALIAS}'{was}"
    return (f"MLflow: {name} v{version} registered, NOT promoted: test MAPE {mape:.2f}% vs champion "
            f"v{champ.version} {champ_mape:.2f}% (+{PROMOTE_TOLERANCE_PP} pp allowed)")


def fetch_champions(markets):
    """Download the champion files of each market for the api. Returns {market: (dir, version)}; {} if off."""
    if not available():
        return {}
    import mlflow
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    out = {}
    for m in markets:
        try:
            v = client.get_model_version_by_alias(model_name(m), ALIAS)
        except Exception:
            continue
        dst = CACHE / m / f"v{v.version}"
        if not (dst / "engine" / "model.joblib").exists():
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True)
            mlflow.artifacts.download_artifacts(run_id=v.run_id, artifact_path="engine", dst_path=str(dst))
        out[m] = (dst / "engine", int(v.version))
    return out
