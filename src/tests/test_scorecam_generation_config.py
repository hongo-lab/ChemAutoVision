import json

import pytest

from generate_cam_heatmaps import (
    SCORECAM_CONFIG_FILENAME,
    _ensure_scorecam_generation_config,
)


def test_scorecam_config_is_written_and_same_settings_are_reusable(tmp_path):
    output_directory = tmp_path / "scorecam" / "positive"
    config = {
        "implementation_version": 2,
        "score_space": "logit",
        "target_layer_name": "conv5_block3_out",
    }

    path = _ensure_scorecam_generation_config(output_directory, config)
    assert path.name == SCORECAM_CONFIG_FILENAME
    assert json.loads(path.read_text(encoding="utf-8")) == config
    assert _ensure_scorecam_generation_config(output_directory, config) == path


def test_scorecam_config_rejects_settings_mismatch(tmp_path):
    output_directory = tmp_path / "scorecam" / "positive"
    _ensure_scorecam_generation_config(output_directory, {"score_space": "logit"})

    with pytest.raises(RuntimeError, match="do not match"):
        _ensure_scorecam_generation_config(
            output_directory, {"score_space": "probability_legacy"}
        )


def test_scorecam_config_rejects_unversioned_existing_artifacts(tmp_path):
    output_directory = tmp_path / "scorecam" / "positive"
    output_directory.mkdir(parents=True)
    (output_directory / "molecule.npy").write_bytes(b"legacy")

    with pytest.raises(RuntimeError, match="no generation configuration"):
        _ensure_scorecam_generation_config(output_directory, {"score_space": "logit"})
