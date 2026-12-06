from pathlib import Path

from model_explanation.cam_io import heatmap_directory, heatmap_path


def test_heatmap_path_uses_results_hierarchy():
    directory = heatmap_directory(
        Path("results/cam"),
        "BBBP",
        "balanced_scaffold",
        42,
        "source-run",
        "gradcam",
        "positive",
    )

    assert directory == Path(
        "results/cam/BBBP/balanced_scaffold_seed42/source-run/gradcam/positive"
    )
    assert heatmap_path(Path("data/images/1563.png"), directory) == (
        directory / "1563.npy"
    )


def test_random_split_directory_is_named_random():
    directory = heatmap_directory(
        Path("results/cam"),
        "BBBP",
        "random",
        None,
        "source-run",
        "scorecam",
        "negative",
    )

    assert directory == Path(
        "results/cam/BBBP/random/source-run/scorecam/negative"
    )
