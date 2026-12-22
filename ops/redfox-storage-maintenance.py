"""Bound Red Fox hot storage and reclaim crash debris."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from publication_coverage import CoverageStore
from snapshot_store import compact_snapshot_history, snapshot_lock


FAVORITE_SHADOW_TEMP_GLOB = '.red_fox_favorite_shadow.csv.*.tmp'
STALE_ATOMIC_TEMP_MINUTES = 15
BROWSER_TEMP = re.compile(r"\.(?:org\.chromium\.Chromium\.scoped_dir\.\w+|com\.google\.Chrome\.\w+)")


def remove_stale_atomic_temps(data, *, now=None, minimum_age_minutes=STALE_ATOMIC_TEMP_MINUTES):
    """Remove abandoned Favorite-shadow commits without touching live ledgers.

    The performance worker is terminated by a watchdog when it overruns.  A
    termination can bypass Python cleanup and strand a full CSV copy.  Only the
    UUID-named atomic-write files are eligible here, and a grace period keeps a
    currently running writer out of scope.
    """
    data = Path(data).resolve()
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    cutoff = current.timestamp() - (float(minimum_age_minutes) * 60)
    removed = 0
    removed_bytes = 0
    for temporary in data.glob(FAVORITE_SHADOW_TEMP_GLOB):
        if not temporary.is_file() or temporary.parent.resolve() != data:
            continue
        stat = temporary.stat()
        if stat.st_mtime > cutoff:
            continue
        temporary.unlink(missing_ok=True)
        removed += 1
        removed_bytes += stat.st_size
    return {'files': removed, 'bytes': removed_bytes}


def reap_browser_profiles(directory, *, now=None, proc=Path("/proc")):
    """Remove old scraper-owned Chrome scratch directories outside publication."""
    directory = Path(directory).resolve()
    if not directory.is_dir() or not proc.is_dir():
        return 0
    cutoff = (now or datetime.now(timezone.utc)).timestamp() - 2 * 86400
    prefix = os.fsencode(str(directory) + os.sep)
    in_use = set()
    for process in proc.iterdir():
        if not process.name.isdigit():
            continue
        try:
            for argument in (process / "cmdline").read_bytes().split(b"\0"):
                if prefix in argument:
                    in_use.add(os.fsdecode(argument.split(prefix, 1)[1].split(b"/", 1)[0]))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    removed = 0
    with os.scandir(directory) as entries:
        for entry in entries:
            if (not BROWSER_TEMP.fullmatch(entry.name) or entry.name in in_use
                    or not entry.is_dir(follow_symlinks=False)):
                continue
            try:
                if entry.stat(follow_symlinks=False).st_mtime >= cutoff:
                    continue
                lock = Path(entry.path) / "SingletonLock"
                if lock.is_symlink():
                    pid = os.readlink(lock).rsplit("-", 1)[-1]
                    if pid.isdigit() and (proc / pid).exists():
                        continue
                shutil.rmtree(entry.path)
                removed += 1
            except FileNotFoundError:
                continue
    return removed


def parse_time(value):
    try:
        return datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except (TypeError, ValueError):
        return None


def compact_jsonl(path, timestamp_getter, cutoff, *, key_getter=None, max_bytes=128 * 1024 * 1024):
    """Stream-retain recent audit data; optionally keep only the latest key."""
    if not path.exists() or path.stat().st_size <= max_bytes:
        return 0
    temporary = path.with_name(f'.{path.name}.{__import__("os").getpid()}.compact.tmp')
    latest = {} if key_getter else None
    kept = 0
    try:
        with path.open(encoding='utf-8') as source, temporary.open('w', encoding='utf-8') as target:
            for line in source:
                try:
                    entry = json.loads(line)
                    captured = parse_time(timestamp_getter(entry))
                except (TypeError, ValueError):
                    continue
                if not captured or captured < cutoff:
                    continue
                if latest is not None:
                    key = key_getter(entry)
                    if key:
                        latest[key] = entry
                else:
                    target.write(json.dumps(entry, sort_keys=True, default=str, separators=(',', ':')) + '\n')
                    kept += 1
        if latest is not None:
            with temporary.open('w', encoding='utf-8') as target:
                for entry in latest.values():
                    target.write(json.dumps(entry, sort_keys=True, default=str, separators=(',', ':')) + '\n')
            kept = len(latest)
        temporary.replace(path)
        return kept
    finally:
        temporary.unlink(missing_ok=True)


def maintain(root, *, compact_snapshots=False, vacuum_coverage=False):
    data = root / 'data'
    stale_atomic_temps = remove_stale_atomic_temps(data)
    snapshot = data / 'snapshots.csv'
    with snapshot_lock(snapshot):
        pass
    cutoff = datetime.now(timezone.utc) - timedelta(days=14)
    private = data / 'prop_projection'
    projection_time = lambda row: row.get('projection', {}).get('generated_at') or row.get('projection', {}).get('commence_time')
    projection_key = lambda row: f"{row.get('projection', {}).get('sport')}:{row.get('projection', {}).get('event_id')}"
    ledgers = {
        'projections': compact_jsonl(private / 'projection_ledger.jsonl', projection_time, cutoff, key_getter=projection_key),
        'shadow': compact_jsonl(private / 'projection_v2_shadow_ledger.jsonl', projection_time, cutoff, key_getter=projection_key),
        'observations': compact_jsonl(private / 'observations.jsonl', lambda row: row.get('captured_at'), cutoff),
    }
    store = CoverageStore(data)
    store.prune()
    if vacuum_coverage and store.path.exists():
        with sqlite3.connect(store.path, timeout=120) as db:
            db.execute('VACUUM')
    snapshots = None
    compact_bytes = int(os.environ.get("REDFOX_SNAPSHOT_COMPACT_BYTES", str(96 * 1024 * 1024)))
    if compact_snapshots or (snapshot.exists() and snapshot.stat().st_size > compact_bytes):
        snapshots = compact_snapshot_history(snapshot)
    return {
        'stale_atomic_temps': stale_atomic_temps,
        'ledgers': ledgers,
        'snapshots': snapshots,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/opt/red-fox-market-dynamics')
    parser.add_argument('--compact-snapshots', action='store_true')
    parser.add_argument('--vacuum-coverage', action='store_true')
    parser.add_argument('--reap-browser-profiles', action='store_true')
    args = parser.parse_args()
    if args.reap_browser_profiles:
        result = {
            "stale_browser_profiles": reap_browser_profiles(Path(args.root) / "tmp"),
            "stale_atomic_temps": remove_stale_atomic_temps(Path(args.root) / "data"),
        }
    else:
        result = maintain(Path(args.root), compact_snapshots=args.compact_snapshots, vacuum_coverage=args.vacuum_coverage)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
