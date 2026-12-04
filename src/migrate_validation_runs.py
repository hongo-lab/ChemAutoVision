"""Promote saved-model validation runs to canonical test-evaluation records.

The migration is intentionally idempotent.  It rebuilds the evaluation CSVs
from FINISHED MLflow validation runs, preserves the original training run as
``source_run_id``, and emits a deterministic manifest for comparing a local
checkout with the compute server.  Without ``--apply`` it performs validation
and writes only the manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import unquote, urlparse

from evaluate import (
    RESULT_COLUMNS,
    SELECTED_COLUMNS,
    TEST_RESULT_COLUMNS,
    REPO_ROOT,
    _clean,
)


MIGRATION_SCHEMA_VERSION = "2"
DEFAULT_VALIDATION_EXPERIMENT_ID = "645489900222138469"
DEFAULT_TASKS = ("BBBP", "hERG")
EXPECTED_BATCHES = (8, 16, 32, 64)
EXPECTED_TRAINING_SEEDS = (10, 42, 99)
EXPECTED_SPLITS = ("random", "balanced_scaffold")


def _file_store_root(tracking_uri: str | os.PathLike[str]) -> Path | None:
    """Return the local MLflow file-store root, if the URI is file based."""

    text = os.fspath(tracking_uri)
    if os.name == "nt" and re.match(r"^[A-Za-z]:[\\/]", text):
        return Path(text).resolve()
    parsed = urlparse(text)
    if parsed.scheme not in ("", "file"):
        return None
    if parsed.scheme == "file":
        path_text = unquote(parsed.path)
        if os.name == "nt" and re.match(r"^/[A-Za-z]:/", path_text):
            path_text = path_text[1:]
        return Path(path_text).resolve()
    return Path(text).resolve()


def repair_run_uuid_compatibility(
    tracking_uri: str | os.PathLike[str], experiment_id: str
) -> int:
    """Restore the legacy ``run_uuid`` alias required by older MLflow clients.

    Some MLflow version combinations rewrite ``meta.yaml`` with ``run_id`` but
    without its deprecated ``run_uuid`` alias. Older readers then fail before
    they can list any run in that experiment. The two values identify the same
    run, so restoring the alias is lossless.
    """

    root = _file_store_root(tracking_uri)
    if root is None:
        return 0
    experiment_dir = root / str(experiment_id)
    if not experiment_dir.is_dir():
        return 0
    repaired = 0
    for meta_path in sorted(experiment_dir.glob("*/meta.yaml")):
        text = meta_path.read_text(encoding="utf-8")
        if re.search(r"(?m)^run_uuid\s*:", text):
            continue
        match = re.search(r"(?m)^run_id\s*:\s*['\"]?([^'\"\s]+)", text)
        run_id = match.group(1) if match else meta_path.parent.name
        suffix = "" if text.endswith("\n") else "\n"
        temporary = meta_path.with_name("meta.yaml.tmp")
        temporary.write_text(
            f"{text}{suffix}run_uuid: {run_id}\n", encoding="utf-8"
        )
        os.replace(temporary, meta_path)
        repaired += 1
    return repaired


def _metric_value(run: Any, name: str) -> object:
    value = dict(run.data.metrics).get(name, "")
    return value if value != "" else ""


def _candidate_key(row: Mapping[str, object]) -> tuple[str, str, int, int]:
    return (
        str(row["target"]),
        str(row["split_type"]),
        int(row["training_seed"]),
        int(row["batch_size"]),
    )


def _evaluation_key(run: Any) -> str:
    tags = dict(run.data.tags)
    explicit = _clean(tags.get("evaluation_key"))
    if explicit:
        return explicit
    prediction_path = _clean(tags.get("val_prediction_path"))
    if prediction_path:
        return Path(prediction_path).stem
    material = "|".join(
        (
            str(run.info.run_id),
            _clean(tags.get("target")),
            _clean(tags.get("split_type")),
            _clean(tags.get("training_seed")),
        )
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]


def validation_row_from_run(run: Any) -> dict[str, object]:
    tags = dict(run.data.tags)
    params = dict(run.data.params)
    run_id = str(run.info.run_id)
    source_run_id = _clean(tags.get("source_run_id"))
    target = _clean(tags.get("target"))
    dataset = _clean(params.get("dataset")) or _clean(tags.get("dataset")) or target
    task_type = _clean(tags.get("task_type")) or "classification"
    return {
        "evaluation_key": _evaluation_key(run),
        "run_id": run_id,
        "source_run_id": source_run_id,
        "evaluation_run_id": run_id,
        "status": "FINISHED",
        "error": "",
        "family": "chem_autovision",
        "model_type": "ChemAutoVision",
        "task_type": task_type,
        "label_scheme": _clean(params.get("label_scheme")),
        "dataset": dataset,
        "target": target,
        "split_type": _clean(tags.get("split_type")) or _clean(params.get("split_type")),
        "split_seed": _clean(tags.get("split_seed")) or _clean(params.get("split_seed")),
        "training_seed": _clean(tags.get("training_seed"))
        or _clean(params.get("training_seed")),
        "batch_size": _clean(params.get("batch_size")),
        "model_path": _clean(tags.get("model_path")),
        "dataset_path": _clean(tags.get("val_dataset_path")),
        "dataset_sha256": _clean(tags.get("val_dataset_sha256")),
        "sample_count": _clean(tags.get("val_sample_count")),
        "data_augmentation": _clean(tags.get("data_augmentation")),
        "prediction_path": _clean(tags.get("val_prediction_path")),
        "val_roc_auc": _metric_value(run, "val_roc_auc"),
        "val_accuracy": _metric_value(run, "val_accuracy"),
        "val_precision": _metric_value(run, "val_precision"),
        "val_recall": _metric_value(run, "val_recall"),
        "val_f1": _metric_value(run, "val_f1"),
        "val_mcc": _metric_value(run, "val_mcc"),
        "val_rmse": _metric_value(run, "val_rmse"),
        "val_mse": _metric_value(run, "val_mse"),
        "val_mae": _metric_value(run, "val_mae"),
        "val_r2": _metric_value(run, "val_r2"),
        "val_inference_time_sec": _metric_value(run, "val_inference_time_sec"),
        "validation_metric_source": _clean(tags.get("validation_metric_source"))
        or "evaluate.py",
    }


def selected_row_from_run(run: Any, validation_row: Mapping[str, object]) -> dict[str, object]:
    tags = dict(run.data.tags)
    row = dict(validation_row)
    row.update(
        {
            "selection_group": _clean(tags.get("selection_group")),
            "selection_metric": _clean(tags.get("selection_metric")),
            "selection_metric_value": _clean(tags.get("selection_metric_value")),
            "selection_rank": _clean(tags.get("selection_rank")) or "1",
        }
    )
    return row


def test_row_from_run(run: Any, selected_row: Mapping[str, object]) -> dict[str, object]:
    tags = dict(run.data.tags)
    row = {name: selected_row.get(name, "") for name in TEST_RESULT_COLUMNS}
    row.update(
        {
            "status": "FINISHED",
            "error": "",
            "dataset_path": _clean(tags.get("test_dataset_path")),
            "dataset_sha256": _clean(tags.get("test_dataset_sha256")),
            "sample_count": _clean(tags.get("test_sample_count")),
            "prediction_path": _clean(tags.get("test_prediction_path")),
        }
    )
    for name in TEST_RESULT_COLUMNS:
        if name.startswith("test_"):
            row[name] = _metric_value(run, name)
    return row


def discover_validation_runs(
    client: Any, experiment_id: str, tasks: Sequence[str]
) -> list[Any]:
    runs = client.search_runs(
        experiment_ids=[str(experiment_id)],
        order_by=["attributes.start_time DESC"],
    )
    selected: list[Any] = []
    for run in runs:
        tags = dict(run.data.tags)
        if _clean(getattr(run.info, "status", "")).upper() != "FINISHED":
            continue
        if _clean(tags.get("model_type")) != "ChemAutoVision":
            continue
        if _clean(tags.get("target")) not in tasks:
            continue
        selected.append(run)
    return selected


def validate_matrix(rows: Sequence[Mapping[str, object]], tasks: Sequence[str]) -> None:
    by_key: dict[tuple[str, str, int, int], Mapping[str, object]] = {}
    for row in rows:
        key = _candidate_key(row)
        if key in by_key:
            raise ValueError(f"duplicate validation condition: {key}")
        by_key[key] = row
    expected = {
        (task, split, seed, batch)
        for task in tasks
        for split in EXPECTED_SPLITS
        for seed in EXPECTED_TRAINING_SEEDS
        for batch in EXPECTED_BATCHES
    }
    missing = sorted(expected.difference(by_key))
    extra = sorted(set(by_key).difference(expected))
    if missing or extra:
        raise ValueError(f"invalid validation matrix; missing={missing}, extra={extra}")


def _portable_model_path(raw_path: object) -> str:
    text = str(raw_path).replace("\\", "/")
    for prefix in ("/chemAutoVision/", "/workspace/ChemAutoVision/"):
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def resolve_model_path(raw_path: object, repo_root: Path = REPO_ROOT) -> Path:
    raw = Path(str(raw_path))
    portable = Path(_portable_model_path(raw_path))
    candidates = [raw, repo_root / portable]
    if not raw.is_absolute():
        candidates.extend((repo_root / raw, repo_root / "src" / raw))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"selected model not found: {raw_path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text_sha256(path: Path) -> str:
    # Universal-newline decoding makes Windows and Linux checkouts comparable.
    text = path.read_text(encoding="utf-8")
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def build_manifest(
    selected_rows: Sequence[Mapping[str, object]], runs_by_id: Mapping[str, Any]
) -> dict[str, object]:
    entries: list[dict[str, object]] = []
    for row in sorted(selected_rows, key=_candidate_key):
        run_id = str(row["run_id"])
        run = runs_by_id[run_id]
        tags = dict(run.data.tags)
        model_path = resolve_model_path(row["model_path"])
        metrics = dict(run.data.metrics)
        entries.append(
            {
                "target": row["target"],
                "split_type": row["split_type"],
                "training_seed": int(row["training_seed"]),
                "batch_size": int(row["batch_size"]),
                "run_id": run_id,
                "source_run_id": row.get("source_run_id", ""),
                "model_path": _portable_model_path(row["model_path"]),
                "model_sha256": _sha256(model_path),
                "selection_metric": row.get("selection_metric", ""),
                "selection_metric_value": row.get("selection_metric_value", ""),
                "val_dataset_sha256": _clean(tags.get("val_dataset_sha256")),
                "val_sample_count": _clean(tags.get("val_sample_count")),
                "test_dataset_sha256": _clean(tags.get("test_dataset_sha256")),
                "test_sample_count": _clean(tags.get("test_sample_count")),
                "val_metrics": {
                    name: metrics[name]
                    for name in sorted(metrics)
                    if name.startswith("val_")
                },
                "test_metrics": {
                    name: metrics[name]
                    for name in sorted(metrics)
                    if name.startswith("test_")
                },
            }
        )
    payload: dict[str, object] = {
        "schema_version": MIGRATION_SCHEMA_VERSION,
        "code_sha256": {
            "evaluate.py": _text_sha256(Path(__file__).with_name("evaluate.py")),
            "migrate_validation_runs.py": _text_sha256(Path(__file__)),
        },
        "entries": entries,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in columns})
    os.replace(temporary, path)


def _backup(path: Path, stamp: str) -> Path | None:
    if not path.is_file():
        return None
    backup = path.with_name(f"{path.name}.bak.{stamp}")
    shutil.copy2(path, backup)
    return backup


def normalize_mlflow_metadata(client: Any, rows: Sequence[Mapping[str, object]]) -> None:
    for row in rows:
        run_id = str(row["run_id"])
        tags = {
            "canonical_run_role": "validation_evaluation",
            "evaluation_kind": "saved_model_validation",
            "metadata_schema_version": MIGRATION_SCHEMA_VERSION,
            "family": "chem_autovision",
            "source_run_id": str(row.get("source_run_id", "")),
            "model_type": "ChemAutoVision",
            "target": str(row["target"]),
            "split_type": str(row["split_type"]),
            "training_seed": str(row["training_seed"]),
        }
        for name, value in tags.items():
            if value:
                client.set_tag(run_id, name, value)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default=str(REPO_ROOT / "mlruns"))
    parser.add_argument(
        "--validation-experiment-id", default=DEFAULT_VALIDATION_EXPERIMENT_ID
    )
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results" / "evaluation")
    parser.add_argument("--task_name", action="append", choices=DEFAULT_TASKS)
    parser.add_argument("--expected-selected", type=int, default=12)
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument("--compare-manifest", type=Path)
    parser.add_argument(
        "--repair-run-uuid",
        action="store_true",
        help=(
            "restore only the legacy run_uuid alias in local MLflow metadata "
            "and exit without changing CSVs, tags, metrics, or artifacts"
        ),
    )
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    tasks = tuple(args.task_name or DEFAULT_TASKS)
    results_dir = args.results_dir.resolve()
    manifest_path = (
        args.manifest_path.resolve()
        if args.manifest_path
        else results_dir / "validation_run_manifest.json"
    )

    if args.repair_run_uuid:
        repaired = repair_run_uuid_compatibility(
            args.tracking_uri, args.validation_experiment_id
        )
        print(f"restored run_uuid compatibility for {repaired} runs")
        print("no CSVs, MLflow tags, metrics, or artifacts were changed")
        return 0

    import mlflow
    from mlflow.tracking import MlflowClient

    # Repair the local file store before MLflow tries to enumerate its runs.
    # This is only a mutation in explicit --apply mode; dry-run remains read-only.
    if args.apply:
        repaired = repair_run_uuid_compatibility(
            args.tracking_uri, args.validation_experiment_id
        )
        if repaired:
            print(f"restored run_uuid compatibility for {repaired} runs")

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    runs = discover_validation_runs(client, args.validation_experiment_id, tasks)
    rows = [validation_row_from_run(run) for run in runs]
    rows.sort(key=_candidate_key)
    validate_matrix(rows, tasks)
    runs_by_id = {str(run.info.run_id): run for run in runs}

    selected_rows = [
        selected_row_from_run(runs_by_id[str(row["run_id"])], row)
        for row in rows
        if _clean(runs_by_id[str(row["run_id"])].data.tags.get("selected_for_test"))
        == "true"
    ]
    if len(selected_rows) != args.expected_selected:
        raise ValueError(
            f"expected {args.expected_selected} selected runs, got {len(selected_rows)}"
        )
    test_rows = [
        test_row_from_run(runs_by_id[str(row["run_id"])], row)
        for row in selected_rows
        if any(
            name.startswith("test_")
            for name in runs_by_id[str(row["run_id"])].data.metrics
        )
    ]

    manifest = build_manifest(selected_rows, runs_by_id)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if args.compare_manifest:
        other = json.loads(args.compare_manifest.read_text(encoding="utf-8"))
        if other.get("manifest_sha256") != manifest["manifest_sha256"]:
            raise ValueError(
                "manifest mismatch: "
                f"current={manifest['manifest_sha256']} "
                f"other={other.get('manifest_sha256')}"
            )

    if args.apply:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        outputs = (
            (results_dir / "validation_metrics.csv", RESULT_COLUMNS, rows),
            (results_dir / "selected_models.csv", SELECTED_COLUMNS, selected_rows),
            (results_dir / "test_metrics.csv", TEST_RESULT_COLUMNS, test_rows),
        )
        for path, columns, output_rows in outputs:
            backup = _backup(path, stamp)
            if backup:
                print(f"backup: {backup}")
            _write_csv(path, columns, output_rows)
            print(f"wrote {len(output_rows)} rows: {path}")
        normalize_mlflow_metadata(client, rows)
        repaired = repair_run_uuid_compatibility(
            args.tracking_uri, args.validation_experiment_id
        )
        if repaired:
            print(f"restored run_uuid compatibility for {repaired} runs")
        print(f"normalized MLflow metadata for {len(rows)} runs")
    else:
        print("dry-run: no CSV or MLflow metadata was changed")

    print(f"manifest: {manifest_path}")
    print(f"manifest_sha256={manifest['manifest_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
