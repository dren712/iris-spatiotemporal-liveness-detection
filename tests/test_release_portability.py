"""Public release orchestration checks with synthetic files only."""
import importlib.util
import json
import sys
from pathlib import Path
import pytest


def load_training_script(monkeypatch):
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec=importlib.util.spec_from_file_location('release_training_script',scripts/'train_phase4.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fresh_snapshot_does_not_require_private_history(tmp_path,monkeypatch):
    module=load_training_script(monkeypatch)
    monkeypatch.setattr(module,'ROOT',tmp_path)
    (tmp_path/'outputs').mkdir()
    raw=tmp_path/'input.bin';raw.write_bytes(b'synthetic fixture')
    inventory=tmp_path/'outputs/dataset_inventory.csv'
    inventory.write_text(f'video_path\n{raw}\n')
    saved=module.snapshot_protected()
    assert saved[str(raw)]==module.digest(raw)
    assert saved[str(inventory)]==module.digest(inventory)


def test_protected_change_is_detected(tmp_path,monkeypatch):
    module=load_training_script(monkeypatch)
    monkeypatch.setattr(module,'OUT',tmp_path)
    raw=tmp_path/'input.bin';raw.write_bytes(b'original synthetic fixture')
    (tmp_path/'protected_files_before.json').write_text(json.dumps({str(raw):module.digest(raw)}))
    assert module.assert_protected()==1
    raw.write_bytes(b'changed')
    with pytest.raises(RuntimeError,match='Protected files changed'):
        module.assert_protected()
