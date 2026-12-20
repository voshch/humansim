from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from arena_humansim.local_planner.robot.base import load_checkpoint


class _MakesDirectory:
    def __init__(self, path: Path) -> None:
        self._path = path

    def __reduce__(self) -> tuple:
        return os.mkdir, (str(self._path),)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_legacy_format_with_pinned_hash_keeps_its_tensors(tmp_path: Path) -> None:
    path = tmp_path / "legacy.pt"
    weights = {"a": torch.arange(6, dtype=torch.float32).reshape(2, 3), "b": torch.tensor([1.5], dtype=torch.float64)}
    torch.save(weights, path, _use_new_zipfile_serialization=False)

    loaded = load_checkpoint(str(path), torch.device("cpu"), _sha256(path))

    assert loaded.keys() == weights.keys()
    for name, tensor in weights.items():
        assert loaded[name].dtype == tensor.dtype
        assert torch.equal(loaded[name], tensor)


def test_zip_format_loads_whatever_its_hash(tmp_path: Path) -> None:
    path = tmp_path / "zip.pt"
    torch.save({"a": torch.ones(3)}, path)

    assert torch.equal(load_checkpoint(str(path), torch.device("cpu"), "0" * 64)["a"], torch.ones(3))


@pytest.mark.parametrize("zip_format", [True, False])
def test_unpinned_file_never_runs_pickled_code(tmp_path: Path, zip_format: bool) -> None:
    path = tmp_path / "foreign.pt"
    marker = tmp_path / "executed"
    torch.save({"a": _MakesDirectory(marker)}, path, _use_new_zipfile_serialization=zip_format)

    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(str(path), torch.device("cpu"), "0" * 64)

    assert not marker.exists()
