"""Atomic, first-write-wins final-score evidence shared by both workers."""

import hashlib
from pathlib import Path

import pandas as pd

from snapshot_store import atomic_snapshot, snapshot_lock


COLUMNS = [
    "game_id", "team1", "team1_score", "team2", "team2_score",
    "resolved_at_utc", "score_source", "score_provider_event_id", "score_evidence_hash",
]


def evidence_hash(row):
    fields = ("game_id", "team1", "team1_score", "team2", "team2_score", "score_source", "score_provider_event_id")
    return hashlib.sha256("|".join(str(row.get(field, "")) for field in fields).encode()).hexdigest()


def append_final_scores(path: Path, rows: list[dict]) -> int:
    if not rows:
        return 0
    with snapshot_lock(path) as locked:
        old = (
            pd.read_csv(locked, dtype=str, keep_default_na=False).reindex(columns=COLUMNS, fill_value="")
            if locked.is_file() and locked.stat().st_size else pd.DataFrame(columns=COLUMNS)
        )
        new = pd.DataFrame(rows).reindex(columns=COLUMNS, fill_value="")
        new = new.loc[~new["game_id"].isin(old["game_id"])].drop_duplicates("game_id", keep="first")
        # Recheck provider uniqueness after locking. Another worker may have
        # recorded this provider event since the network request was issued.
        provider_keys = ["score_source", "score_provider_event_id"]
        seen = set(old[provider_keys].itertuples(index=False, name=None))
        new = new.loc[[not str(source).startswith("verified_scoreboard:") or (source, event) not in seen
                       for source, event in new[provider_keys].itertuples(index=False, name=None)]]
        if new.empty:
            return 0
        old.loc[old["score_source"].eq(""), "score_source"] = "legacy_final_scores_history"
        combined = pd.concat([old, new], ignore_index=True)
        missing_hash = combined["score_evidence_hash"].eq("")
        combined.loc[missing_hash, "score_evidence_hash"] = combined.loc[missing_hash].apply(evidence_hash, axis=1)
        with atomic_snapshot(locked) as temporary:
            combined.to_csv(temporary, index=False)
        return len(new)
