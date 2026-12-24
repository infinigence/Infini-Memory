"""Atomic JSON publication tolerates brief Windows sharing violations."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multimodal_memory.evaluation import artifacts


def test_write_json_retries_transient_permission_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "manifest.json"
    target.write_text("{}\n")
    real_replace, failures = Path.replace, [2]

    def flaky_replace(self: Path, other: Path) -> Path:
        if failures[0]:
            failures[0] -= 1
            raise PermissionError("target held open by another process")
        return real_replace(self, other)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    monkeypatch.setattr(artifacts.time, "sleep", lambda _: None)
    artifacts.write_json(target, {"complete": True})
    assert json.loads(target.read_text()) == {"complete": True}
    assert failures == [0]
    assert not target.with_suffix(".tmp").exists()


def test_persistent_permission_error_is_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def always_locked(self: Path, other: Path) -> Path:
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "replace", always_locked)
    monkeypatch.setattr(artifacts.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        artifacts.replace_with_retry(tmp_path / "a", tmp_path / "b", attempts=3)
