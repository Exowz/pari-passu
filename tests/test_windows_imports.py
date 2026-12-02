"""Check that the code imports without fcntl, as on Windows, and how locks behave."""

import subprocess
import sys
from pathlib import Path

import pytest

import ofrl.locks as locks

ROOT = Path(__file__).resolve().parents[1]

# Blocking fcntl in sys.modules makes `import fcntl` fail, as it does on Windows.
WITHOUT_FCNTL = """
import sys
sys.modules["fcntl"] = None
sys.path.insert(0, "scripts")
import ofrl.evaluate, ofrl.queue, ofrl.train, ofrl.tune
import record_replays, summarise_evaluation, summarise_training, export_training_games
print("imported")
"""


def test_modules_and_scripts_import_without_fcntl() -> None:
    result = subprocess.run(
        [sys.executable, "-c", WITHOUT_FCNTL],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("imported")


def test_lock_is_skipped_on_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(locks.sys, "platform", "win32")
    path = tmp_path / "x.lock"
    with path.open("a") as first, path.open("a") as second:
        locks.lock_file(first, blocking=False)
        locks.lock_file(second, blocking=False)


@pytest.mark.skipif(sys.platform == "win32", reason="locks are skipped on Windows")
def test_non_blocking_lock_reports_a_held_lock(tmp_path: Path) -> None:
    path = tmp_path / "x.lock"
    with path.open("a") as first, path.open("a") as second:
        locks.lock_file(first, blocking=False)
        with pytest.raises(BlockingIOError):
            locks.lock_file(second, blocking=False)
