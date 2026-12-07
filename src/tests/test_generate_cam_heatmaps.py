import sys
from types import SimpleNamespace

import pytest

from generate_cam_heatmaps import _require_tensorflow_gpu


def test_cam_generation_refuses_cpu_fallback(monkeypatch):
    fake_tensorflow = SimpleNamespace(
        config=SimpleNamespace(list_physical_devices=lambda device_type: []),
        test=SimpleNamespace(is_built_with_cuda=lambda: True),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tensorflow)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    with pytest.raises(RuntimeError, match="refusing to run CAM generation on the CPU"):
        _require_tensorflow_gpu()


def test_cam_generation_accepts_visible_gpu(monkeypatch):
    gpu = object()
    fake_tensorflow = SimpleNamespace(
        config=SimpleNamespace(list_physical_devices=lambda device_type: [gpu]),
        test=SimpleNamespace(is_built_with_cuda=lambda: True),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tensorflow)

    assert _require_tensorflow_gpu() == [gpu]
