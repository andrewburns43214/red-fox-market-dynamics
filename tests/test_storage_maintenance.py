from datetime import datetime, timedelta, timezone
import importlib.util
import os
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "ops" / "redfox-storage-maintenance.py"
SPEC = importlib.util.spec_from_file_location("redfox_storage_maintenance", MODULE_PATH)
maintenance = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(maintenance)


def test_removes_only_stale_favorite_shadow_atomic_temps(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    authoritative = data / "red_fox_favorite_shadow.csv"
    authoritative.write_text("authoritative", encoding="utf-8")
    stale = data / ".red_fox_favorite_shadow.csv.abandoned.tmp"
    stale.write_bytes(b"x" * 17)
    fresh = data / ".red_fox_favorite_shadow.csv.active.tmp"
    fresh.write_bytes(b"y" * 19)
    unrelated = data / ".performance_favorites.csv.abandoned.tmp"
    unrelated.write_bytes(b"z" * 23)

    now = datetime(2026, 11, 23, tzinfo=timezone.utc)
    old = (now - timedelta(hours=1)).timestamp()
    os.utime(stale, (old, old))

    result = maintenance.remove_stale_atomic_temps(data, now=now)

    assert result == {"files": 1, "bytes": 17}
    assert authoritative.read_text(encoding="utf-8") == "authoritative"
    assert not stale.exists()
    assert fresh.exists()
    assert unrelated.exists()


def test_chrome_cleanup_keeps_active_fresh_and_unrelated_directories(tmp_path):
    managed = tmp_path / "tmp"
    managed.mkdir()
    proc = tmp_path / "proc"
    pid = proc / "123"
    pid.mkdir(parents=True)
    now = datetime.now(timezone.utc)
    old = (now - timedelta(days=3)).timestamp()
    retained = []
    for name in ("expired", "active", "fresh"):
        p = managed / f".org.chromium.Chromium.scoped_dir.{name}"
        p.mkdir()
        if name != "fresh":
            os.utime(p, (old, old))
        if name == "active":
            (pid / "cmdline").write_bytes(os.fsencode(f"--user-data-dir={p}") + b"\x00")
        if name != "expired":
            retained.append(p)
    other = managed / "historical-archive"
    other.mkdir()
    os.utime(other, (old, old))
    assert maintenance.reap_browser_profiles(managed, now=now, proc=proc) == 1
    assert all(p.exists() for p in [other, *retained])
