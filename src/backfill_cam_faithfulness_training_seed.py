"""Add training seeds to existing CAM faithfulness metadata by source run ID."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_CSV = REPO_ROOT / "results" / "evaluation" / "test_metrics.csv"
DEFAULT_FAITHFULNESS_DIR = REPO_ROOT / "results" / "cam" / "faithfulness"


def load_training_seed_map(results_csv: Path) -> dict[str, int]:
    """Build an unambiguous source-run-to-training-seed mapping."""
    frame = pd.read_csv(results_csv)
    required = {"source_run_id", "training_seed"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"results CSV is missing columns: {sorted(missing)}")

    selected = frame.loc[:, ["source_run_id", "training_seed"]].copy()
    selected["source_run_id"] = selected["source_run_id"].astype(str).str.strip()
    selected["training_seed"] = pd.to_numeric(
        selected["training_seed"], errors="coerce"
    )
    if selected["source_run_id"].eq("").any():
        raise ValueError("results CSV contains an empty source_run_id")
    if selected["training_seed"].isna().any():
        bad_runs = selected.loc[
            selected["training_seed"].isna(), "source_run_id"
        ].tolist()
        raise ValueError(f"training_seed is missing or invalid for runs: {bad_runs}")
    non_integer = selected["training_seed"].mod(1).ne(0)
    if non_integer.any():
        bad_runs = selected.loc[non_integer, "source_run_id"].tolist()
        raise ValueError(f"training_seed is not an integer for runs: {bad_runs}")

    conflicts = selected.groupby("source_run_id")["training_seed"].nunique()
    conflicts = conflicts[conflicts > 1]
    if not conflicts.empty:
        raise ValueError(
            f"conflicting training seeds for source runs: {conflicts.index.tolist()}"
        )
    return {
        str(row.source_run_id): int(row.training_seed)
        for row in selected.drop_duplicates("source_run_id").itertuples(index=False)
    }


def metadata_updates(
    faithfulness_dir: Path, seed_map: dict[str, int]
) -> list[tuple[Path, dict[str, object]]]:
    """Validate all metadata first, then return the required updates."""
    if not faithfulness_dir.is_dir():
        raise FileNotFoundError(
            f"faithfulness directory not found: {faithfulness_dir}"
        )
    metadata_paths = sorted(faithfulness_dir.glob("*/random/*/*.meta.json"))
    if not metadata_paths:
        raise ValueError(f"no random baseline metadata found in {faithfulness_dir}")

    updates: list[tuple[Path, dict[str, object]]] = []
    for path in metadata_paths:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        run_id = str(metadata.get("source_run_id", "")).strip()
        directory_run_id = path.relative_to(faithfulness_dir).parts[0]
        if run_id != directory_run_id:
            raise ValueError(
                f"source_run_id does not match its directory in {path}: {run_id!r}"
            )
        if run_id not in seed_map:
            raise ValueError(f"no training seed found for source run {run_id} ({path})")
        training_seed = seed_map[run_id]
        existing = metadata.get("training_seed")
        if existing is not None and existing != training_seed:
            raise ValueError(
                f"training_seed conflict in {path}: {existing} != {training_seed}"
            )
        if existing == training_seed:
            continue

        updated: dict[str, object] = {}
        for key, value in metadata.items():
            updated[key] = value
            if key == "source_run_id":
                updated["training_seed"] = training_seed
        if "training_seed" not in updated:
            updated["training_seed"] = training_seed
        updates.append((path, updated))
    return updates


def _write_json_atomically(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument(
        "--faithfulness-dir", type=Path, default=DEFAULT_FAITHFULNESS_DIR
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    seed_map = load_training_seed_map(args.results_csv)
    updates = metadata_updates(args.faithfulness_dir, seed_map)
    if not args.dry_run:
        for path, metadata in updates:
            _write_json_atomically(path, metadata)
    action = "would update" if args.dry_run else "updated"
    print(
        f"{action} {len(updates)} metadata files using "
        f"{len(seed_map)} source run IDs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
