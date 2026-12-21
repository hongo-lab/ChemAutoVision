"""Plot dataset-level deletion/insertion faithfulness curves.

Each output figure contains one row of three panels in the fixed order
GradCAM, LayerCAM, and ScoreCAM. ``by_model`` figures summarize molecules for
one split and training seed. ``by_split`` figures first summarize each model,
then average the three seed-level curves with equal model weight. Constant or
no-signal CAMs are excluded. Solid lines show CAM ordering and dashed lines
show repeated random-order baselines for the same evaluated molecules.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "results" / "cam" / "faithfulness_foreground"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "cam" / "faithfulness_plots_foreground"
CAM_METHODS = ("gradcam", "layercam", "scorecam")
METHOD_LABELS = {
    "gradcam": "GradCAM",
    "layercam": "LayerCAM",
    "scorecam": "ScoreCAM",
}
EXPECTED_TRAINING_SEEDS = (10, 42, 99)
OUTCOME_GROUPS = ("all", "tp", "fp")


@dataclass(frozen=True)
class CurveSummary:
    """Molecule-weighted curve summary for one dataset and CAM method."""

    ratios: np.ndarray
    deletion_mean: np.ndarray
    deletion_std: np.ndarray
    insertion_mean: np.ndarray
    insertion_std: np.ndarray
    random_deletion_mean: np.ndarray
    random_insertion_mean: np.ndarray
    deletion_auc_mean: float
    insertion_auc_mean: float
    random_deletion_auc_mean: float
    random_insertion_auc_mean: float
    n_molecules: int
    n_random_trials: int
    n_runs: int


@dataclass(frozen=True)
class SplitCurveSummary:
    """Equal-model-weight summary across training seeds for one split."""

    ratios: np.ndarray
    model_summaries: tuple[CurveSummary, ...]
    deletion_mean: np.ndarray
    deletion_std: np.ndarray
    insertion_mean: np.ndarray
    insertion_std: np.ndarray
    random_deletion_mean: np.ndarray
    random_deletion_std: np.ndarray
    random_insertion_mean: np.ndarray
    random_insertion_std: np.ndarray
    deletion_auc_mean: float
    insertion_auc_mean: float
    random_deletion_auc_mean: float
    random_insertion_auc_mean: float


def _metadata_for_run(run_dir: Path, target_class: str) -> dict[str, object]:
    metadata_files = sorted((run_dir / "random" / target_class).glob("*.meta.json"))
    if len(metadata_files) != 1:
        raise ValueError(
            f"expected one random-baseline metadata file in "
            f"{run_dir / 'random' / target_class}, found {len(metadata_files)}"
        )
    metadata = json.loads(metadata_files[0].read_text(encoding="utf-8"))
    if metadata.get("source_run_id") != run_dir.name:
        raise ValueError(f"source_run_id does not match directory: {metadata_files[0]}")
    if metadata.get("target_class") != target_class:
        raise ValueError(f"target_class does not match requested value: {metadata_files[0]}")
    if metadata.get("perturbation_domain") != "foreground":
        raise ValueError(f"expected foreground perturbation metadata: {metadata_files[0]}")
    return metadata


def _dataset_for_run(run_dir: Path, target_class: str) -> str:
    metadata = _metadata_for_run(run_dir, target_class)
    dataset = str(metadata.get("dataset", "")).strip()
    if not dataset:
        raise ValueError(f"dataset is missing for source run {run_dir.name}")
    return dataset


def group_runs_by_split_and_seed(
    run_dirs: Sequence[Path], target_class: str
) -> dict[str, dict[int, Path]]:
    """Index run directories by split type and training seed."""
    grouped: dict[str, dict[int, Path]] = {}
    for run_dir in run_dirs:
        metadata = _metadata_for_run(run_dir, target_class)
        split_type = str(metadata.get("split_type", "")).strip()
        training_seed = metadata.get("training_seed")
        if not split_type:
            raise ValueError(f"split_type is missing for source run {run_dir.name}")
        if not isinstance(training_seed, int):
            raise ValueError(f"training_seed is missing for source run {run_dir.name}")
        split_runs = grouped.setdefault(split_type, {})
        if training_seed in split_runs:
            raise ValueError(
                f"duplicate {split_type} training seed {training_seed}: "
                f"{split_runs[training_seed].name}, {run_dir.name}"
            )
        split_runs[training_seed] = run_dir
    return grouped


def discover_dataset_runs(
    input_dir: Path, target_class: str
) -> dict[str, list[Path]]:
    """Return source-run directories grouped by dataset name."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"faithfulness input directory not found: {input_dir}")
    grouped: dict[str, list[Path]] = {}
    for run_dir in sorted(path for path in input_dir.iterdir() if path.is_dir()):
        dataset = _dataset_for_run(run_dir, target_class)
        grouped.setdefault(dataset, []).append(run_dir)
    if not grouped:
        raise ValueError(f"no source-run directories found in {input_dir}")
    return grouped


def _prediction_outcome_from_row(row: dict[str, str]) -> str:
    """Read or reconstruct a binary prediction outcome from a result row."""
    stored = row.get("prediction_outcome", "").upper()
    if stored in {"TP", "FP", "TN", "FN"}:
        return stored
    try:
        probability = float(row["positive_probability"])
        truth = int(float(row["ground_truth"]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "TP/FP grouping requires prediction_outcome or both "
            "positive_probability and ground_truth"
        ) from error
    if truth not in (0, 1):
        raise ValueError(f"ground_truth must be 0 or 1, got {truth}")
    predicted = int(probability >= 0.5)
    return {
        (1, 1): "TP",
        (1, 0): "FP",
        (0, 1): "FN",
        (0, 0): "TN",
    }[(predicted, truth)]


def summarize_method_curves(
    run_dirs: Sequence[Path],
    method: str,
    target_class: str,
    outcome_group: str = "all",
) -> CurveSummary:
    """Pool saved molecule curves and calculate mean, SD, and mean AUC."""
    if method not in CAM_METHODS:
        raise ValueError(f"unsupported CAM method: {method}")
    if outcome_group not in OUTCOME_GROUPS:
        raise ValueError(f"unsupported outcome group: {outcome_group}")
    deletion_parts: list[np.ndarray] = []
    insertion_parts: list[np.ndarray] = []
    random_deletion_parts: list[np.ndarray] = []
    random_insertion_parts: list[np.ndarray] = []
    reference_ratios: np.ndarray | None = None

    for run_dir in run_dirs:
        result_dir = run_dir / method / target_class
        ratios = np.load(result_dir / "test_ratios.npy", allow_pickle=False)
        deletion = np.load(
            result_dir / "test_deletion_scores.npy", allow_pickle=False
        )
        insertion = np.load(
            result_dir / "test_insertion_scores.npy", allow_pickle=False
        )
        if ratios.ndim != 1 or len(ratios) < 2:
            raise ValueError(f"invalid ratios in {result_dir}")
        expected_shape = (deletion.shape[0], len(ratios))
        if deletion.ndim != 2 or deletion.shape != expected_shape:
            raise ValueError(f"invalid deletion curve shape in {result_dir}")
        if insertion.shape != deletion.shape:
            raise ValueError(f"deletion/insertion shapes differ in {result_dir}")
        if not (
            np.isfinite(ratios).all()
            and np.isfinite(deletion).all()
            and np.isfinite(insertion).all()
        ):
            raise ValueError(f"non-finite curve values in {result_dir}")
        if reference_ratios is None:
            reference_ratios = ratios
        elif not np.array_equal(reference_ratios, ratios):
            raise ValueError(f"ratio grid differs between source runs: {result_dir}")

        results_path = result_dir / "test_results.csv"
        with results_path.open(encoding="utf-8", newline="") as handle:
            result_rows = list(csv.DictReader(handle))
        all_evaluated = [row for row in result_rows if row["status"] == "evaluated"]
        if len(all_evaluated) != len(deletion):
            raise ValueError(
                f"evaluated result rows do not match curve count in {result_dir}"
            )
        selected_rows = all_evaluated
        if target_class == "positive":
            selected_rows = [
                row
                for row in selected_rows
                if float(row["positive_probability"]) >= 0.5
            ]
        if outcome_group != "all":
            expected = outcome_group.upper()
            selected_rows = [
                row
                for row in selected_rows
                if _prediction_outcome_from_row(row) == expected
            ]
        evaluated_rows = [int(row["row_number"]) for row in selected_rows]
        curve_indices = np.asarray(
            [
                int(float(row.get("curve_index", index)))
                for index, row in enumerate(selected_rows)
            ],
            dtype=int,
        )

        random_dir = run_dir / "random" / target_class
        random_files = sorted(random_dir.glob("*_curves.npz"))
        if len(random_files) != 1:
            raise ValueError(
                f"expected one random curve file in {random_dir}, "
                f"found {len(random_files)}"
            )
        with np.load(random_files[0], allow_pickle=False) as random_data:
            random_ratios = random_data["ratios"]
            random_row_numbers = random_data["row_numbers"]
            random_deletion = random_data["deletion_scores"]
            random_insertion = random_data["insertion_scores"]
        if not np.array_equal(ratios, random_ratios):
            raise ValueError(f"CAM/random ratio grids differ in {result_dir}")
        if (
            random_deletion.ndim != 3
            or random_insertion.shape != random_deletion.shape
            or random_deletion.shape[0] != len(random_row_numbers)
            or random_deletion.shape[2] != len(ratios)
        ):
            raise ValueError(f"invalid random curve shape in {random_files[0]}")
        if not (
            np.isfinite(random_deletion).all()
            and np.isfinite(random_insertion).all()
        ):
            raise ValueError(f"non-finite random curve values in {random_files[0]}")
        random_index = {
            int(row_number): index
            for index, row_number in enumerate(random_row_numbers)
        }
        try:
            selected_indices = np.asarray(
                [random_index[row_number] for row_number in evaluated_rows], dtype=int
            )
        except KeyError as error:
            raise ValueError(
                f"evaluated row {error.args[0]} is absent from {random_files[0]}"
            ) from error

        deletion_parts.append(deletion[curve_indices])
        insertion_parts.append(insertion[curve_indices])
        random_deletion_parts.append(
            random_deletion[selected_indices].reshape(-1, len(ratios))
        )
        random_insertion_parts.append(
            random_insertion[selected_indices].reshape(-1, len(ratios))
        )

    if reference_ratios is None:
        raise ValueError("no source runs were supplied")
    deletion_all = np.concatenate(deletion_parts, axis=0)
    insertion_all = np.concatenate(insertion_parts, axis=0)
    random_deletion_all = np.concatenate(random_deletion_parts, axis=0)
    random_insertion_all = np.concatenate(random_insertion_parts, axis=0)
    if len(deletion_all) == 0:
        raise ValueError(f"no evaluated curves found for {method}/{target_class}")

    # Sample SD matches the uncertainty convention used in the example figure.
    ddof = 1 if len(deletion_all) > 1 else 0
    deletion_auc = np.trapz(deletion_all, reference_ratios, axis=1)
    insertion_auc = np.trapz(insertion_all, reference_ratios, axis=1)
    random_deletion_auc = np.trapz(
        random_deletion_all, reference_ratios, axis=1
    )
    random_insertion_auc = np.trapz(
        random_insertion_all, reference_ratios, axis=1
    )
    return CurveSummary(
        ratios=reference_ratios,
        deletion_mean=deletion_all.mean(axis=0),
        deletion_std=deletion_all.std(axis=0, ddof=ddof),
        insertion_mean=insertion_all.mean(axis=0),
        insertion_std=insertion_all.std(axis=0, ddof=ddof),
        random_deletion_mean=random_deletion_all.mean(axis=0),
        random_insertion_mean=random_insertion_all.mean(axis=0),
        deletion_auc_mean=float(deletion_auc.mean()),
        insertion_auc_mean=float(insertion_auc.mean()),
        random_deletion_auc_mean=float(random_deletion_auc.mean()),
        random_insertion_auc_mean=float(random_insertion_auc.mean()),
        n_molecules=len(deletion_all),
        n_random_trials=len(random_deletion_all),
        n_runs=len(run_dirs),
    )


def summarize_split_method_curves(
    run_dirs: Sequence[Path],
    method: str,
    target_class: str,
    outcome_group: str = "all",
) -> SplitCurveSummary:
    """Average seed-level model summaries with equal model weight."""
    model_summaries = tuple(
        summarize_method_curves([run_dir], method, target_class, outcome_group)
        for run_dir in run_dirs
    )
    if not model_summaries:
        raise ValueError("no source runs were supplied")
    ratios = model_summaries[0].ratios
    if any(not np.array_equal(ratios, item.ratios) for item in model_summaries[1:]):
        raise ValueError("ratio grid differs between training seeds")
    ddof = 1 if len(model_summaries) > 1 else 0

    def curve_stats(attribute: str) -> tuple[np.ndarray, np.ndarray]:
        curves = np.stack(
            [getattr(item, attribute) for item in model_summaries], axis=0
        )
        return curves.mean(axis=0), curves.std(axis=0, ddof=ddof)

    deletion_mean, deletion_std = curve_stats("deletion_mean")
    insertion_mean, insertion_std = curve_stats("insertion_mean")
    random_deletion_mean, random_deletion_std = curve_stats(
        "random_deletion_mean"
    )
    random_insertion_mean, random_insertion_std = curve_stats(
        "random_insertion_mean"
    )
    return SplitCurveSummary(
        ratios=ratios,
        model_summaries=model_summaries,
        deletion_mean=deletion_mean,
        deletion_std=deletion_std,
        insertion_mean=insertion_mean,
        insertion_std=insertion_std,
        random_deletion_mean=random_deletion_mean,
        random_deletion_std=random_deletion_std,
        random_insertion_mean=random_insertion_mean,
        random_insertion_std=random_insertion_std,
        deletion_auc_mean=float(
            np.mean([item.deletion_auc_mean for item in model_summaries])
        ),
        insertion_auc_mean=float(
            np.mean([item.insertion_auc_mean for item in model_summaries])
        ),
        random_deletion_auc_mean=float(
            np.mean([item.random_deletion_auc_mean for item in model_summaries])
        ),
        random_insertion_auc_mean=float(
            np.mean([item.random_insertion_auc_mean for item in model_summaries])
        ),
    )
def _safe_filename(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return normalized.strip("._") or "dataset"


def plot_dataset(
    dataset: str,
    run_dirs: Sequence[Path],
    *,
    target_class: str,
    output_path: Path,
    dpi: int,
    figure_title: str | None = None,
    outcome_group: str = "all",
) -> None:
    """Write one three-panel molecule-level figure for one source model."""
    import matplotlib

    # This is a file-producing script and must also work on headless servers.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summaries = {
        method: summarize_method_curves(
            run_dirs, method, target_class, outcome_group
        )
        for method in CAM_METHODS
    }
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    colors = {"deletion": "#e41a1c", "insertion": "#1976b9"}

    for axis, method in zip(axes, CAM_METHODS):
        summary = summaries[method]
        x = summary.ratios
        deletion_lower = np.clip(summary.deletion_mean - summary.deletion_std, 0, 1)
        deletion_upper = np.clip(summary.deletion_mean + summary.deletion_std, 0, 1)
        insertion_lower = np.clip(summary.insertion_mean - summary.insertion_std, 0, 1)
        insertion_upper = np.clip(summary.insertion_mean + summary.insertion_std, 0, 1)

        axis.fill_between(
            x, deletion_lower, deletion_upper, color=colors["deletion"], alpha=0.17
        )
        axis.fill_between(
            x, insertion_lower, insertion_upper, color=colors["insertion"], alpha=0.17
        )
        axis.plot(
            x,
            summary.deletion_mean,
            color=colors["deletion"],
            linewidth=1.7,
            label=f"Deletion (mean AUC={summary.deletion_auc_mean:.3f})",
        )
        axis.plot(
            x,
            summary.random_deletion_mean,
            color=colors["deletion"],
            linewidth=1.4,
            linestyle="--",
            label=(
                "Random deletion "
                f"(mean AUC={summary.random_deletion_auc_mean:.3f})"
            ),
        )
        axis.plot(
            x,
            summary.insertion_mean,
            color=colors["insertion"],
            linewidth=1.7,
            label=f"Insertion (mean AUC={summary.insertion_auc_mean:.3f})",
        )
        axis.plot(
            x,
            summary.random_insertion_mean,
            color=colors["insertion"],
            linewidth=1.4,
            linestyle="--",
            label=(
                "Random insertion "
                f"(mean AUC={summary.random_insertion_auc_mean:.3f})"
            ),
        )
        axis.set_title(
            f"{dataset} / {METHOD_LABELS[method]} (N={summary.n_molecules})"
        )
        axis.set_xlabel("Ratio of foreground pixels masked / revealed")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
        axis.legend(loc="best", fontsize=7.5, frameon=True)

    axes[0].set_ylabel("Target-class score (mean ± 1 SD)")
    figure.suptitle(
        figure_title or f"{dataset} faithfulness — target: {target_class}",
        fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def plot_split(
    dataset: str,
    split_type: str,
    seed_runs: dict[int, Path],
    *,
    target_class: str,
    output_path: Path,
    dpi: int,
    outcome_group: str = "all",
) -> None:
    """Write one equal-seed-weight three-panel figure for a data split."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = sorted(seed_runs)
    run_dirs = [seed_runs[seed] for seed in seeds]
    summaries = {
        method: summarize_split_method_curves(
            run_dirs, method, target_class, outcome_group
        )
        for method in CAM_METHODS
    }
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    colors = {"deletion": "#e41a1c", "insertion": "#1976b9"}

    for axis, method in zip(axes, CAM_METHODS):
        summary = summaries[method]
        x = summary.ratios
        for model_summary in summary.model_summaries:
            axis.plot(
                x,
                model_summary.deletion_mean,
                color=colors["deletion"],
                linewidth=0.8,
                alpha=0.22,
            )
            axis.plot(
                x,
                model_summary.insertion_mean,
                color=colors["insertion"],
                linewidth=0.8,
                alpha=0.22,
            )
            axis.plot(
                x,
                model_summary.random_deletion_mean,
                color=colors["deletion"],
                linewidth=0.7,
                linestyle="--",
                alpha=0.18,
            )
            axis.plot(
                x,
                model_summary.random_insertion_mean,
                color=colors["insertion"],
                linewidth=0.7,
                linestyle="--",
                alpha=0.18,
            )

        axis.fill_between(
            x,
            np.clip(summary.deletion_mean - summary.deletion_std, 0, 1),
            np.clip(summary.deletion_mean + summary.deletion_std, 0, 1),
            color=colors["deletion"],
            alpha=0.17,
        )
        axis.fill_between(
            x,
            np.clip(summary.insertion_mean - summary.insertion_std, 0, 1),
            np.clip(summary.insertion_mean + summary.insertion_std, 0, 1),
            color=colors["insertion"],
            alpha=0.17,
        )
        axis.plot(
            x,
            summary.deletion_mean,
            color=colors["deletion"],
            linewidth=2.0,
            label=f"Deletion (seed-mean AUC={summary.deletion_auc_mean:.3f})",
        )
        axis.plot(
            x,
            summary.random_deletion_mean,
            color=colors["deletion"],
            linewidth=1.6,
            linestyle="--",
            label=(
                "Random deletion "
                f"(seed-mean AUC={summary.random_deletion_auc_mean:.3f})"
            ),
        )
        axis.plot(
            x,
            summary.insertion_mean,
            color=colors["insertion"],
            linewidth=2.0,
            label=f"Insertion (seed-mean AUC={summary.insertion_auc_mean:.3f})",
        )
        axis.plot(
            x,
            summary.random_insertion_mean,
            color=colors["insertion"],
            linewidth=1.6,
            linestyle="--",
            label=(
                "Random insertion "
                f"(seed-mean AUC={summary.random_insertion_auc_mean:.3f})"
            ),
        )
        axis.set_title(
            f"{dataset} / {METHOD_LABELS[method]} ({len(seeds)} seeds)"
        )
        axis.set_xlabel("Ratio of foreground pixels masked / revealed")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
        axis.legend(loc="best", fontsize=7.3, frameon=True)

    axes[0].set_ylabel("Target-class score (seed mean ± 1 SD)")
    seed_text = ", ".join(map(str, seeds))
    figure.suptitle(
        f"{dataset} / {split_type}"
        f"{' / ' + outcome_group.upper() if outcome_group != 'all' else ''}"
        f" — seeds: {seed_text} — target: {target_class}",
        fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--target-class", choices=("positive", "predicted"), default="positive"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="Dataset names to plot. By default, all discovered datasets are used.",
    )
    parser.add_argument("--format", choices=("png", "pdf", "svg"), default="png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--view",
        choices=("all", "by_model", "by_split"),
        default="all",
        help="Select individual-model figures, split summaries, or both.",
    )
    parser.add_argument(
        "--outcome-groups",
        nargs="+",
        choices=OUTCOME_GROUPS,
        default=None,
        help=(
            "Plot all evaluated predicted-positive molecules and/or their TP/FP "
            "subgroups. TP/FP require prediction_outcome in the result CSV."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dpi < 1:
        raise ValueError("--dpi must be at least 1")
    grouped = discover_dataset_runs(args.input_dir, args.target_class)
    outcome_groups = args.outcome_groups or (
        list(OUTCOME_GROUPS) if args.target_class == "positive" else ["all"]
    )
    datasets = args.datasets or sorted(grouped, key=str.casefold)
    unknown = sorted(set(datasets) - set(grouped))
    if unknown:
        raise ValueError(
            f"requested datasets not found: {unknown}; available: {sorted(grouped)}"
        )

    for dataset in datasets:
        split_runs = group_runs_by_split_and_seed(
            grouped[dataset], args.target_class
        )
        for split_type, seed_runs in sorted(split_runs.items()):
            actual_seeds = tuple(sorted(seed_runs))
            if actual_seeds != EXPECTED_TRAINING_SEEDS:
                raise ValueError(
                    f"{dataset}/{split_type} has training seeds {actual_seeds}; "
                    f"expected {EXPECTED_TRAINING_SEEDS}"
                )
            dataset_name = _safe_filename(dataset)
            split_name = _safe_filename(split_type)
            for outcome_group in dict.fromkeys(outcome_groups):
                outcome_suffix = "" if outcome_group == "all" else f"_{outcome_group}"
                outcome_title = (
                    "" if outcome_group == "all" else f" / {outcome_group.upper()}"
                )
                if args.view in ("all", "by_model"):
                    for seed, run_dir in sorted(seed_runs.items()):
                        output_path = (
                            args.output_dir
                            / "by_model"
                            / dataset_name
                            / (
                                f"{dataset_name}_{split_name}_seed{seed}_"
                                f"{args.target_class}{outcome_suffix}.{args.format}"
                            )
                        )
                        plot_dataset(
                            dataset,
                            [run_dir],
                            target_class=args.target_class,
                            output_path=output_path,
                            dpi=args.dpi,
                            figure_title=(
                                f"{dataset} / {split_type} / seed {seed}{outcome_title} — "
                                f"target: {args.target_class}"
                            ),
                            outcome_group=outcome_group,
                        )
                        print(f"saved {output_path}")
                if args.view in ("all", "by_split"):
                    output_path = (
                        args.output_dir
                        / "by_split"
                        / dataset_name
                        / (
                            f"{dataset_name}_{split_name}_{args.target_class}"
                            f"{outcome_suffix}.{args.format}"
                        )
                    )
                    plot_split(
                        dataset,
                        split_type,
                        seed_runs,
                        target_class=args.target_class,
                        output_path=output_path,
                        dpi=args.dpi,
                        outcome_group=outcome_group,
                    )
                    print(f"saved {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
