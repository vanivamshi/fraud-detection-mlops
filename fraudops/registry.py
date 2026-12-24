"""Model versions in MLflow. The alias `champion` marks the live model."""
import os
import tempfile
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException

from .data import ROOT
from .models import FraudModel

NAME = "fraud"


def client():
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT}/mlflow.db")
    mlflow.set_tracking_uri(uri)
    c = mlflow.MlflowClient()
    if c.get_experiment_by_name(NAME) is None:
        c.create_experiment(NAME, artifact_location=os.environ.get("FRAUDOPS_ARTIFACTS", (ROOT / "mlartifacts").as_uri()))
    mlflow.set_experiment(NAME)
    try:
        c.get_registered_model(NAME)
    except MlflowException:
        c.create_registered_model(NAME)
    return c


def register(model, metrics=None, tags=None):
    """Store a model and return its version number. It does not go live."""
    c = client()
    with mlflow.start_run(run_name=model.kind) as run, tempfile.TemporaryDirectory() as d:
        model.save(d)
        mlflow.log_artifacts(d, "model")
        mlflow.log_params({"kind": model.kind, **{k: v for k, v in model.info.items() if not isinstance(v, (dict, list))}})
        mlflow.log_metrics(metrics or {})
    v = c.create_model_version(NAME, f"{run.info.artifact_uri}/model", run.info.run_id, tags=tags or {})
    return int(v.version)


def champion_version():
    try:
        return int(client().get_model_version_by_alias(NAME, "champion").version)
    except MlflowException:
        return None


def load(version=None):
    c, version = client(), version or champion_version()
    if version is None:
        raise LookupError("no live model yet")
    src = c.get_model_version(NAME, str(version)).source
    return FraudModel.load(Path(mlflow.artifacts.download_artifacts(src))), version


def promote(version):
    """Make a version live and remember which one it replaced."""
    c, old = client(), champion_version()
    if old is not None and old != version:
        c.set_model_version_tag(NAME, str(version), "replaced", str(old))
    c.set_registered_model_alias(NAME, "champion", str(version))


def previous_version():
    v = champion_version()
    old = client().get_model_version(NAME, str(v)).tags.get("replaced") if v else None
    return int(old) if old else None


def rollback():
    """Put the previous live model back and return its version."""
    c, bad, old = client(), champion_version(), previous_version()
    if old is None:
        raise LookupError("no earlier live model to return to")
    c.set_registered_model_alias(NAME, "champion", str(old))
    c.set_model_version_tag(NAME, str(bad), "rolled_back", "true")
    return old
