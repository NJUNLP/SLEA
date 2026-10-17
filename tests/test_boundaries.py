from pathlib import Path
import subprocess
import sys

import pytest
import torch

from slea.artifacts import Cache, file_identity, write_json
from slea import memit_write, pipeline


def test_symlinked_cache_directory_never_writes_target(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "artifacts").symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        Cache(cache / "artifacts", {"n": 2})
    assert list(source.iterdir()) == []


def test_symlinked_metadata_and_temporary_file_are_rejected(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    asset = source / "asset"
    asset.write_text("original")
    alias = tmp_path / "identities"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        file_identity(asset, alias)
    target = tmp_path / "result.json"
    target.with_name(target.name + ".tmp").symlink_to(asset)
    with pytest.raises(ValueError, match="symbolic link"):
        write_json(target, {"value": 1})
    assert asset.read_text() == "original"


def test_failed_weight_restoration_raises(monkeypatch):
    model = torch.nn.Linear(2, 2, bias=False)
    original = {"weight": model.weight.detach().clone()}
    with torch.no_grad():
        model.weight.add_(1)
    monkeypatch.setattr(memit_write, "restore_weights", lambda model, snap: None)
    with pytest.raises(RuntimeError, match="not restored"):
        pipeline.restore_and_verify(model, original)


def test_cli_import_does_not_initialize_huggingface():
    script = "import sys; import slea.run; assert 'transformers' not in sys.modules; assert 'huggingface_hub' not in sys.modules"
    subprocess.run([sys.executable, "-B", "-c", script], check=True)
