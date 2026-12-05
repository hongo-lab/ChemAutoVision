import sys
from types import SimpleNamespace

from model_explanation.cam_tracking import (
    CAM_MLFLOW_EXPERIMENT_ID,
    log_cam_run,
)


class _RunContext:
    def __enter__(self):
        return SimpleNamespace(info=SimpleNamespace(run_id="cam-run"))

    def __exit__(self, exc_type, exc, traceback):
        return False


class _FakeMlflow:
    def __init__(self):
        self.experiment_ids = []

    def set_tracking_uri(self, tracking_uri):
        self.tracking_uri = tracking_uri

    def get_experiment(self, experiment_id):
        self.experiment_ids.append(experiment_id)
        return SimpleNamespace(experiment_id=experiment_id)

    def start_run(self, *, experiment_id, run_name):
        self.experiment_ids.append(experiment_id)
        self.run_name = run_name
        return _RunContext()

    def log_params(self, params):
        self.params = params

    def log_metrics(self, metrics):
        self.metrics = metrics

    def set_tags(self, tags):
        self.tags = tags

    def log_artifact(self, artifact):
        raise AssertionError(f"unexpected artifact: {artifact}")


def test_log_cam_run_uses_only_fixed_classification_experiment(monkeypatch):
    mlflow = _FakeMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)

    run_id = log_cam_run(
        run_name="scorecam_BBBP_positive",
        params={"task_type": "classification"},
        metrics={"n_generated": 1},
        tracking_uri="../mlruns",
    )

    assert run_id == "cam-run"
    assert mlflow.experiment_ids == [
        CAM_MLFLOW_EXPERIMENT_ID,
        CAM_MLFLOW_EXPERIMENT_ID,
    ]
