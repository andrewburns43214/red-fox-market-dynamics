"""Publish a small live-score view while preserving the final pregame board record."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse
import hashlib
import io
import json
import re

import pandas as pd
import requests
from anomaly_board import quote_change
from live_score_fallback import DISPLAY_SCORE_PROVIDERS, fetch_display_scores
from mlb_fixtures import match_fixture, read_context, score_payload
from red_fox_favorite import (
    FAVORITE_COLUMNS,
    RULE_INVALIDATED_FAVORITE_REASONS,
    RULE_INVALIDATED_FAVORITES,
    VISIBILITY_INVALIDATED_FAVORITES,
    favorite_side_quote,
    cfb_spread_favorite,
    nba_public_favorite,
    mlb_static_favorite,
)
from team_aliases import normalize_team_name
from snapshot_store import atomic_snapshot, snapshot_lock
from nhl_release_config import OFFICIAL_HANDOFF, official_nhl_favorite
import nba_public_experiment as nba_experiment
from manual_favorites import HANDOFF as MANUAL_HANDOFF
import ufc_bout_integrity as ufc


DATA = Path("data")
OUT = DATA / "live_recent.csv"
SCORE_COVERAGE_OUT = DATA / "live_score_coverage.json"
BOARD = DATA / "anomaly_board.csv"
SNAPSHOTS = DATA / "snapshots.csv"
FAVORITE_CANDIDATES = DATA / "red_fox_favorite_freeze_candidates.csv"
MARKET_CANDIDATES = DATA / "live_recent_market_candidates.csv"
HANDOFF_TRACKING_COLUMNS = {
    "sport", "game_id", "market_display", "recorded_at", "favorite_state",
    "favorite_rule_version", "favorite_side", "entry_observed_at",
    "first_qualified_line", "supporting_evidence",
}
FINAL_RETENTION_HOURS = 10
UNRESOLVED_RETENTION_HOURS = 8
SCORE_STALE_MINUTES = 3
EMPTY_COLUMNS = [
    "sport", "game_id", "game", "kickoff_iso", "market_display", "flagged_side", "reaction", "path",
    "score_away", "score_home", "score_status", "score_state", "score_provider", "score_provider_event_id",
    "score_match_state", "score_updated_at_utc", "score_completed_at_utc", "frozen_at_utc",
    "state_as_of_utc", "final_pregame_state_at_utc", "freeze_method",
    "red_fox_favorite", "favorite_side", "favorite_pathway", "favorite_rule_version",
    "favorite_first_qualified_at", "favorite_final_qualified_at", "favorite_state",
    "favorite_final_market_read", "favorite_final_market_rank",
    "favorite_supporting_evidence", "favorite_whipsaw_state", "favorite_cross_market_state",
    "favorite_snapshot_id", "favorite_reason",
    "favorite_shadow_freeze_side", "favorite_shadow_freeze_eligible", "favorite_shadow_freeze_reason",
    "favorite_originally_qualified", "favorite_late_invalidated",
    "favorite_late_invalidated_at", "favorite_late_invalidated_reason",
    "classification_correction", "classification_corrected_at_utc",
    "classification_correction_reason", "classification_original_publication",
]
CLASSIFICATION_CORRECTIONS = {
    ("ncaaf", "34827209", "MONEYLINE"): {
        "side_prefix": "south carolina",
        "recorded_at": "2026-10-24T23:18:37.807937+00:00",
        "first_qualified_at": "2026-10-20T03:50:09.703470+00:00",
        "pathway": "low_ticket_high_money_contrarian",
        "rule_version": "red_fox_favorite_v8",
        "reason": (
            "Retroactive system correction: South Carolina retained a six-point spread move and "
            "confirmed plus-to-minus moneyline move while low ticket share developed concentrated "
            "money support; the former 45% money cutoff incorrectly removed the Favorite."
        ),
    },
    ("ncaaf", "34708267", "SPREAD"): {
        "side_prefix": "pittsburgh",
        "recorded_at": "2026-10-03T02:55:00+00:00",
        "rule_version": "red_fox_favorite_v7",
        "reason": (
            "Retroactive system-miss correction: Pittsburgh moved from +6 to +2.5 "
            "on lower support with confirming Moneyline movement. The former NCAAF "
            "whipsaw gate rejected the fully retained move even after it had stabilized."
        ),
    },
    ("ncaaf", "34708269", "SPREAD"): {
        "side_prefix": "northwestern",
        "recorded_at": "2026-10-03T02:55:00+00:00",
        "rule_version": "red_fox_favorite_v7",
        "reason": (
            "Retroactive system-miss correction: Northwestern moved from +5.5 to +2.5 "
            "on lower support with confirming Moneyline movement. The former NCAAF "
            "whipsaw churn ceiling over-penalized a materially intact final market move."
        ),
    },
    ("nfl", "34118231", "SPREAD"): {
        "side_prefix": "ari cardinals",
        "recorded_at": "2026-09-13T20:45:00+00:00",
        "rule_version": "red_fox_favorite_v2",
        "reason": (
            "Retroactive system-miss correction: Arizona satisfied the corrected extended "
            "NFL-underdog Favorite pathway before kickoff, but the former shared 40% "
            "tickets/money ceiling incorrectly demoted the market as splits updated."
        ),
    },
    ("nfl", "34118180", "SPREAD"): {
        "side_prefix": "atl falcons",
        "recorded_at": "2026-09-25T02:20:00+00:00",
        "rule_version": "red_fox_favorite_v3",
        "reason": (
            "Retroactive system-miss correction: Atlanta qualified at +4.5, briefly "
            "retracted, then fully recovered to +4.5 and held through the final pregame "
            "state. The former whipsaw counter and scrape-gap checks prevented the "
            "confirmed recovery from restoring the archived Favorite."
        ),
    },
    ("nhl", "34799236", "MONEYLINE"): {
        "side_prefix": "stl blues",
        "recorded_at": "2026-10-13T23:40:10+00:00",
        "first_qualified_at": "2026-10-13T12:07:38.971349+00:00",
        "original_publication": "qualified_then_dropped",
        "pathway": "low_support_contrarian",
        "rule_version": "red_fox_favorite_nhl_v1",
        "reason": (
            "Audited continuity correction: St. Louis qualified before kickoff and the "
            "final paired market strengthened from -105 to -125. A non-adverse pathway "
            "transition incorrectly removed the Favorite at the kickoff handoff."
        ),
    },
}
SCOREBOARD_URLS = {
    "nfl": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
    "nba": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
    "ncaaf": "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard",
    "ncaab": "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard",
    "mlb": "https://site.api.espn.com/apis/site/v2/sports/baseball/mlb/scoreboard",
    "nhl": "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard",
}

# ESPN occasionally spells an MLB city out where the sportsbook uses its three
# letter abbreviation. Keep these score-feed-only aliases explicit.
SCOREBOARD_TEAM_ALIASES = {
    # DraftKings uses the university name while ESPN brands the athletics
    # program as "App State".  Normalize the provider spelling to the same
    # canonical identity used by team_aliases.py.
    "app state": "appalachian st",
    "chi white sox": "chicago white sox",
    "chi cubs": "chicago cubs",
    "la angels": "los angeles angels",
    "la chargers": "los angeles chargers",
    "la rams": "los angeles rams",
    "ny giants": "new york giants",
    "ny jets": "new york jets",
    "ny mets": "new york mets",
    "ny yankees": "new york yankees",
    # Score-feed-only college identities observed in the live inventory.
    "central connecticut": "central connecticut state",
    "ccsu": "central connecticut state",
    "mississippi valley": "mississippi valley st",
    "mvsu": "mississippi valley st",
    "southern university": "southern",
    "ulm": "ul monroe",
    "uic": "illinois chicago",
}
COMPOUND_NICKNAMES = (
    "blue jackets", "blue jays", "golden knights", "maple leafs",
    "red sox", "red wings", "trail blazers", "white sox",
)


def game_key(value: object, sport: str) -> str:
    value = str(value or "").replace(" vs. ", " @ ").replace(" vs ", " @ ")
    if " @ " not in value:
        return re.sub(r"[^a-z0-9]+", "", value.lower())
    away, home = value.split(" @ ", 1)
    away_key = normalize_team_name(away, sport)
    home_key = normalize_team_name(home, sport)
    away_key = SCOREBOARD_TEAM_ALIASES.get(away_key, away_key)
    home_key = SCOREBOARD_TEAM_ALIASES.get(home_key, home_key)
    return "@".join((away_key, home_key))


def team_signature(value: object, sport: str) -> str:
    """Return a narrow nickname signature for a paired-match fallback only."""
    normalized = normalize_team_name(str(value or ""), sport)
    normalized = SCOREBOARD_TEAM_ALIASES.get(normalized, normalized)
    for nickname in COMPOUND_NICKNAMES:
        if normalized.endswith(nickname):
            return nickname
    return normalized.rsplit(" ", 1)[-1]


def signature_game_key(value: object, sport: str) -> str:
    value = str(value or "").replace(" vs. ", " @ ").replace(" vs ", " @ ")
    if " @ " not in value:
        return ""
    away, home = value.split(" @ ", 1)
    return "@".join((team_signature(away, sport), team_signature(home, sport)))


def provider_team_names(team: dict, sport: str) -> set[str]:
    """Return only provider-authored team identities for exact paired matching."""
    names = {
        str(team.get(field, "")).strip()
        for field in ("displayName", "location", "shortDisplayName", "abbreviation")
    }
    normalized = {normalize_team_name(name, sport) for name in names if name}
    return {SCOREBOARD_TEAM_ALIASES.get(name, name) for name in normalized}


def provider_game_keys(away_team: dict, home_team: dict, sport: str) -> set[str]:
    return {
        f"{away}@{home}"
        for away in provider_team_names(away_team, sport)
        for home in provider_team_names(home_team, sport)
        if away and home
    }


def fetch_scoreboard(sport: str, now: datetime, *, dates=None, timeout=12) -> tuple[dict, str]:
    if sport == "mlb":
        scores = read_context(DATA, now)
        return (scores, "available") if scores is not None else ({}, "unavailable")
    base = SCOREBOARD_URLS.get(sport)
    if not base:
        return {}, "unsupported"
    extra = "&groups=80&limit=500" if sport == "ncaaf" else "&groups=50&limit=500" if sport == "ncaab" else "&limit=500"
    games: dict[str, list[dict[str, str]]] = {}
    fetched = False
    seen_events: set[str] = set()
    for day in (dates if dates is not None else (now - timedelta(days=1), now)):
        try:
            response = requests.get(f"{base}?dates={day:%Y%m%d}{extra}", timeout=timeout)
            response.raise_for_status()
            events = response.json().get("events", [])
            fetched = True
        except Exception as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            reason = f"HTTP {status}" if status is not None else type(error).__name__
            print(f"[live-recent] {sport} scoreboard unavailable: {reason}")
            continue
        for event in events:
            event_id = str(event.get("id", ""))
            if event_id and event_id in seen_events:
                continue
            if event_id:
                seen_events.add(event_id)
            competition = (event.get("competitions") or [{}])[0]
            competitors = competition.get("competitors") or []
            away = next((item for item in competitors if item.get("homeAway") == "away"), {})
            home = next((item for item in competitors if item.get("homeAway") == "home"), {})
            away_team = away.get("team") or {}
            home_team = home.get("team") or {}
            away_name = away_team.get("displayName", "")
            home_name = home_team.get("displayName", "")
            status = event.get("status") or {}
            status_type = status.get("type") or {}
            detail = status_type.get("shortDetail") or status_type.get("detail") or "In progress"
            item = {
                "score_away": str(away.get("score", "-")),
                "score_home": str(home.get("score", "-")),
                "score_status": detail,
                "score_state": str(status_type.get("state", "in")),
                "score_status_code": str(status_type.get("name", "")),
                "event_time": str(event.get("date", "")),
                "score_provider": "espn",
                "score_provider_event_id": event_id,
            }
            matchup = f"{away_name} @ {home_name}"
            # Exact canonical names are primary. Provider location/short-name/
            # abbreviation pairs safely cover FBS/FCS mascot and acronym drift.
            keys = {game_key(matchup, sport), signature_game_key(matchup, sport)}
            keys.update(provider_game_keys(away_team, home_team, sport))
            for key in keys:
                if key:
                    games.setdefault(key, []).append(item)
            if sport == "ncaab" and competition.get("neutralSite") is True:
                # Neutral-site home/away can be reversed between providers.
                # Index exact team-pair aliases only and keep score orientation
                # aligned with the display row, not the ESPN designation.
                reverse = dict(item, score_away=item["score_home"], score_home=item["score_away"])
                for key in provider_game_keys(home_team, away_team, sport):
                    games.setdefault("neutral:" + key, []).append(reverse)
    return games, "available" if fetched else "unavailable"


def scoreboard(sport: str, now: datetime) -> dict:
    """Backward-compatible score map used by existing diagnostics."""
    return fetch_scoreboard(sport, now)[0]


def match_live_score(scores, sport, matchup, kickoff):
    if pd.isna(kickoff):
        return None
    if sport == "mlb":
        return score_payload(match_fixture(scores, matchup, kickoff))
    key = game_key(matchup, sport)
    ordered = scores.get(key, [])
    if not ordered and sport == "ncaab":
        neutral = [
            item for item in scores.get("neutral:" + key, [])
            if pd.notna(when := pd.to_datetime(item.get("event_time"), errors="coerce", utc=True))
            and abs(when - kickoff) <= pd.Timedelta(minutes=90)
        ]
        if neutral:
            return neutral[0] if len(neutral) == 1 else None
    candidates = ordered or scores.get(signature_game_key(matchup, sport), [])
    return min(candidates, key=lambda item: abs(pd.to_datetime(item["event_time"], errors="coerce", utc=True) - kickoff)) if candidates else None


def exact_scores(scores, row):
    sport = row["sport"]
    key = game_key(row["game"], sport)
    return scores.get(key) or scores.get("neutral:" + key) or scores.get(signature_game_key(row["game"], sport), [])


def index_display_scores(games, sport, now):
    key_for = signature_game_key if sport == "nhl" else game_key
    scores = {}
    for away, home, item in games:
        when = pd.to_datetime(item["event_time"], errors="coerce", utc=True)
        if pd.isna(when) or when > now:
            continue
        away_names = away if isinstance(away, tuple) else (away,)
        home_names = home if isinstance(home, tuple) else (home,)
        for away_name in filter(None, away_names):
            for home_name in filter(None, home_names):
                key = key_for(f"{away_name} @ {home_name}", sport)
                scores.setdefault(key, {})[item["score_provider_event_id"]] = (when, item)
    return scores


def match_display_score(scores, sport, matchup, kickoff, *, allow_reversed=False, max_minutes=60):
    key_for = signature_game_key if sport == "nhl" else game_key
    key = key_for(matchup, sport)
    candidates = [
        item for when, item in scores.get(key, {}).values()
        if abs(when - kickoff) <= pd.Timedelta(minutes=max_minutes)
    ]
    if candidates or sport != "ncaab" or not allow_reversed or "@" not in key:
        return candidates[0] if len(candidates) == 1 else None
    # NCAA and the sportsbook can disagree on the order of tournament teams.
    # Use both exact identities for display and orient the score to the card.
    # Settlement still requires the ordered provider match.
    away, home = key.split("@", 1)
    reversed_games = [
        item for when, item in scores.get(f"{home}@{away}", {}).values()
        if abs(when - kickoff) <= pd.Timedelta(minutes=max_minutes)
    ]
    if len(reversed_games) != 1:
        return None
    item = reversed_games[0]
    return dict(item, score_away=item["score_home"], score_home=item["score_away"])


def verified_favorite_finals(favorites, history, now):
    """Recover finals for pending automatic Favorites from the fixture-checked feeds."""
    if favorites.empty:
        return []
    known_ids = set(history.get("game_id", []))
    pending = favorites.loc[
        favorites["favorite_qualified"].eq("yes") & favorites["grade"].eq("")
        & favorites["favorite_origin"].ne("manual")
        & favorites["sport"].isin(DISPLAY_SCORE_PROVIDERS)
        & ~favorites["event_id"].isin(known_ids)
    ].copy()
    pending["kickoff"] = pd.to_datetime(pending["scheduled_start"], errors="coerce", utc=True, format="mixed")
    pending = pending.loc[pending["kickoff"].between(now - timedelta(days=14), now - timedelta(hours=1))]
    results = []
    for sport, group in pending.groupby("sport"):
        dates = sorted(set(group["kickoff"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")))
        games, _ = fetch_display_scores(sport, dates)
        scores = index_display_scores(games, sport, now)
        for event_id, references in group.groupby("event_id"):
            matchups = references["game"].unique()
            starts = references["kickoff"].unique()
            if not event_id or len(matchups) != 1 or len(starts) != 1 or " @ " not in matchups[0]:
                continue
            score = match_display_score(scores, sport, matchups[0], starts[0])
            if not score or score["score_state"] != "post":
                continue
            away, home = matchups[0].split(" @ ", 1)
            results.append({
                "game_id": event_id, "team1": away, "team1_score": score["score_away"],
                "team2": home, "team2_score": score["score_home"], "resolved_at_utc": now.isoformat(),
                "score_source": "verified_scoreboard:" + score["score_provider"],
                "score_provider_event_id": score["score_provider_event_id"],
            })
    provider_keys = ["score_source", "score_provider_event_id"]
    if not results:
        return results
    verified = pd.DataFrame(results).drop_duplicates(provider_keys, keep=False)
    if set(provider_keys).issubset(history):
        seen = set(history[provider_keys].itertuples(index=False, name=None))
        verified = verified.loc[[(source, event) not in seen for source, event in verified[provider_keys].itertuples(index=False, name=None)]]
    return verified.to_dict("records")


def read_csv_or_empty(path: Path, *, usecols=None) -> pd.DataFrame:
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False, usecols=usecols) if path.exists() and path.stat().st_size else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def ensure_output_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the frozen export schema stable across pre-feature retained rows."""
    result = frame.copy()
    for column in EMPTY_COLUMNS:
        if column not in result.columns:
            result[column] = "false" if column == "red_fox_favorite" else ""
    return result


def market_type(side: object) -> str:
    value = str(side or "").strip().lower()
    if value.startswith(("over ", "under ")):
        return "TOTAL"
    return "SPREAD" if re.search(r"\s[+-]\d+(?:\.\d+)?(?:\s|$)", value) else "MONEYLINE"


def bootstrap_started_records(now: datetime) -> pd.DataFrame:
    """Recover the active window if an earlier pregame handoff was interrupted."""
    snapshots = read_csv_or_empty(SNAPSHOTS)
    if snapshots.empty:
        return pd.DataFrame()
    snapshots["_kickoff"] = pd.to_datetime(snapshots.get("dk_start_iso", ""), errors="coerce", utc=True)
    snapshots["_seen"] = pd.to_datetime(snapshots.get("timestamp", ""), errors="coerce", utc=True)
    window = snapshots[snapshots["_kickoff"].notna() & (snapshots["_kickoff"] <= now) & (snapshots["_kickoff"] >= now - timedelta(hours=10))].copy()
    window = window[window["_seen"] <= window["_kickoff"]].copy()
    if window.empty:
        return pd.DataFrame()
    window["market_display"] = window["side"].map(market_type)
    market_keys = ["sport", "game_id", "market_display"]
    latest_seen = window.groupby(market_keys)["_seen"].transform("max")
    paired = window.loc[window["_seen"].eq(latest_seen)].copy()
    paired["_split_gap"] = (pd.to_numeric(paired["money_pct"], errors="coerce") - pd.to_numeric(paired["bets_pct"], errors="coerce")).abs()
    latest = paired.sort_values("_split_gap", ascending=False).drop_duplicates(market_keys, keep="first").copy()
    pair_map = {}
    for key, sides in paired.groupby(market_keys, sort=False):
        pair_map[tuple(str(value) for value in key)] = json.dumps([
            {
                "flagged_side": side.get("side", ""), "bets_pct": side.get("bets_pct", ""),
                "money_pct": side.get("money_pct", ""), "open_line": side.get("open_line", ""),
                "current_line": side.get("current_line", ""), "reaction": "Observed",
                "path": "Pregame snapshot", "anomaly_chips": "Observed pregame market",
            }
            for _, side in sides.iterrows()
        ], separators=(",", ":"))
    latest["market_sides"] = latest.apply(
        lambda row: pair_map.get(tuple(str(row.get(column, "")) for column in market_keys), "[]"), axis=1
    )
    latest = latest.rename(columns={"side": "flagged_side", "dk_start_iso": "kickoff_iso"})
    latest["reaction"] = "Observed"
    latest["path"] = "Pregame snapshot"
    latest["reason"] = "Frozen from the final available pregame snapshot."
    latest["frozen_at_utc"] = now.isoformat()
    latest["state_as_of_utc"] = latest["_seen"].map(lambda value: value.isoformat() if pd.notna(value) else "")
    latest["final_pregame_state_at_utc"] = latest["state_as_of_utc"]
    # This recovery path has raw market data only.  It is useful for the live
    # score screen but never reconstructs Red Fox classifications.
    latest["freeze_method"] = "raw_snapshot_recovery_no_classification"
    return latest


def update_market_candidates(rows: pd.DataFrame, path: Path = MARKET_CANDIDATES, as_of=None, *, ufc_proofs=None) -> pd.DataFrame:
    """Retain a compact, paired all-market handoff for Live & Recent."""
    existing = read_csv_or_empty(path)
    if rows is None or rows.empty:
        return existing
    work = rows.copy()
    required = {"sport", "game_id", "game", "market_display", "side", "bets_pct", "money_pct", "open_line", "current_line", "dk_start_iso"}
    if not required.issubset(work.columns):
        return existing
    now = pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    work["_kickoff"] = pd.to_datetime(work["dk_start_iso"], errors="coerce", utc=True)
    seen_values = work["timestamp"] if "timestamp" in work else pd.Series(now, index=work.index)
    work["_seen"] = pd.to_datetime(seen_values, errors="coerce", utc=True)
    proofs = ufc_proofs or {}
    verified = work["sport"].eq("ufc") & work["game_id"].astype(str).isin(
        vendor for vendor, proof in proofs.items() if proof["phase"] == "pre"
    )
    work = work[work["_kickoff"].notna() & work["_seen"].notna() & ((work["_seen"] <= work["_kickoff"]) | verified)].copy()
    if proofs:
        for index in work.index[work["sport"].eq("ufc")]:
            if not verified.loc[index]:
                work = work.drop(index)
                continue
            work.at[index, "_ufc_market_proof"] = json.dumps(proofs[str(work.at[index, "game_id"])], separators=(",", ":"))
    if work.empty:
        return existing
    keys = ["sport", "game_id", "market_display"]
    # Callers normally provide one synchronized capture, but selecting the
    # latest timestamp here makes the handoff safe for a raw-history backfill.
    latest_seen = work.groupby(keys)["_seen"].transform("max")
    work = work.loc[work["_seen"].eq(latest_seen)].copy()
    records = []
    for _, sides in work.groupby(keys, sort=False):
        if sides["side"].astype(str).nunique() != 2:
            continue
        representative = sides.assign(
            _gap=(pd.to_numeric(sides["money_pct"], errors="coerce") - pd.to_numeric(sides["bets_pct"], errors="coerce")).abs()
        ).sort_values("_gap", ascending=False).iloc[0].copy()
        representative["flagged_side"] = representative.get("side", "")
        representative["kickoff_iso"] = representative.get("dk_start_iso", "")
        representative["reaction"] = "Observed"
        representative["path"] = "Pregame snapshot"
        representative["reason"] = "Frozen from the final available paired pregame market."
        representative["state_as_of_utc"] = representative["_seen"].isoformat()
        representative["final_pregame_state_at_utc"] = representative["state_as_of_utc"]
        representative["freeze_method"] = "paired_raw_market_handoff_no_classification"
        representative["red_fox_favorite"] = "false"
        representative["favorite_state"] = "not_qualified"
        representative["market_sides"] = json.dumps([
            {
                "flagged_side": side.get("side", ""), "bets_pct": side.get("bets_pct", ""),
                "money_pct": side.get("money_pct", ""), "open_line": side.get("open_line", ""),
                "current_line": side.get("current_line", ""), "reaction": "Observed",
                "path": "Pregame snapshot", "anomaly_chips": "Observed pregame market",
            }
            for _, side in sides.iterrows()
        ], separators=(",", ":"))
        records.append(representative.drop(labels=["_gap", "_kickoff", "_seen"], errors="ignore"))
    if not records:
        return existing
    current = pd.DataFrame(records)
    updated = current if existing.empty else pd.concat([existing, current], ignore_index=True, sort=False)
    updated["_state"] = pd.to_datetime(updated.get("state_as_of_utc", ""), errors="coerce", utc=True)
    updated["_kickoff"] = pd.to_datetime(updated.get("kickoff_iso", ""), errors="coerce", utc=True)
    # The handoff only bridges the pregame board into the short Live & Recent
    # window. Prune old candidates so this compact safety cache stays bounded.
    cutoff = now - pd.Timedelta(hours=12)
    verified = updated.get("_ufc_market_proof", pd.Series("", index=updated.index)).fillna("").ne("")
    updated = updated[updated["_kickoff"].isna() | (updated["_kickoff"] >= cutoff) | (verified & (updated["_state"] >= cutoff))].copy()
    updated = updated.sort_values("_state", kind="mergesort").drop_duplicates(keys, keep="last")
    updated = updated.drop(columns=["_state", "_kickoff"], errors="ignore")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    updated.to_csv(temporary, index=False)
    temporary.replace(path)
    return updated


def _text(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip()


def utc_series(values: object, index: pd.Index) -> pd.Series:
    """Return an explicitly UTC-aware Series, including all-NaT inputs."""
    source = values if isinstance(values, pd.Series) else pd.Series(values, index=index)
    parsed = pd.Series(pd.to_datetime(source, errors="coerce", utc=True), index=index)
    if not isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_localize("UTC")
    return parsed


def final_pregame_states(previous: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Return started rows whose published source state is valid at kickoff."""
    if previous.empty or "kickoff_iso" not in previous:
        return pd.DataFrame()
    prior = previous.copy()
    prior["_kickoff"] = utc_series(prior["kickoff_iso"], prior.index)
    prior["_state_at"] = utc_series(prior.get("state_as_of_utc", ""), prior.index)
    started = prior[
        prior["_kickoff"].notna()
        & (prior["_kickoff"] <= now)
        & prior["_state_at"].notna()
        & (prior["_state_at"] <= prior["_kickoff"])
    ].copy()
    if started.empty:
        return started.drop(columns=["_kickoff", "_state_at"], errors="ignore")
    started["frozen_at_utc"] = now.isoformat()
    started["final_pregame_state_at_utc"] = started["_state_at"].map(lambda value: value.isoformat())
    started["freeze_method"] = "published_state_latest_at_or_before_start"
    return started.drop(columns=["_kickoff", "_state_at"])


def _favorite_side_identity(value: object) -> str:
    text = re.sub(r"\s@\s[+-]\d+(?:\.\d+)?\s*$", "", str(value or "").strip())
    text = re.sub(r"\s[+-]\d+(?:\.\d+)?(?:\s.*)?$", "", text)
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _market_movement_value(value: object, market: object) -> float | None:
    numbers = re.findall(r"(?<![A-Za-z0-9])([+-]\d+(?:\.\d+)?)", str(value or ""))
    if not numbers:
        return None
    try:
        return float(numbers[-1] if str(market).upper() == "MONEYLINE" else numbers[0])
    except ValueError:
        return None


def _confirm_favorite_with_final_raw_market(candidate: pd.Series, raw: pd.Series | None) -> dict | None:
    """Return final side evidence when a retained Favorite did not move adversely."""
    if (raw is None or official_nhl_favorite(candidate) or mlb_static_favorite(candidate) or nba_experiment.is_experiment(candidate)
            or str(candidate.get("favorite_late_invalidated", "")).lower() in {"1", "true", "yes"}):
        return None
    try:
        sides = [item for item in json.loads(str(raw.get("market_sides", "")) or "[]") if isinstance(item, dict)]
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    from red_fox_favorite import _freshness_failure, _truthy

    kickoff = pd.to_datetime(candidate.get("kickoff_iso"), utc=True, errors="coerce")
    state_at = pd.to_datetime(raw.get("state_as_of_utc"), utc=True, errors="coerce")
    if pd.isna(kickoff) or pd.isna(state_at) or state_at > kickoff:
        return None
    if str(raw.get("data_badge", "")).upper() == "RETAINED":
        return None
    evidence = raw.copy()
    evidence["source_latest_at"] = state_at.isoformat()
    if _freshness_failure(evidence, candidate, kickoff):
        return None
    favorite_identity = _favorite_side_identity(candidate.get("favorite_side", ""))
    if nba_public_favorite(candidate):
        support = _favorite_side_identity(raw.get("supported_side", ""))
        matching = [item for item in sides if _favorite_side_identity(item.get("flagged_side")) == favorite_identity]
        if (len(matching) != 1
                or support not in {"", favorite_identity}
                or any(_truthy(raw.get(field)) for field in ("cross_market_mismatch", "cross_market_opener_mismatch_verified"))):
            return None
    side = next(
        (item for item in sides if _favorite_side_identity(item.get("flagged_side", "")) == favorite_identity),
        None,
    )
    if side is None:
        return None
    market = str(candidate.get("market_display", "")).upper()
    previous = _market_movement_value(favorite_side_quote(candidate), market)
    current = _market_movement_value(side.get("current_line", ""), market)
    # In side-relative sportsbook notation, an increasing number is adverse:
    # -105 -> -125 and +3.5 -> +2.5 strengthen; the reverse weakens.
    if previous is None or current is None or quote_change(previous, current, market) > 0:
        return None
    return side


def _merge_final_raw_confirmation(candidate: pd.Series, raw: pd.Series, side: dict) -> pd.Series:
    merged = candidate.copy()
    for column in ("market_sides", "state_as_of_utc", "final_pregame_state_at_utc"):
        value = raw.get(column, "")
        if str(value).strip():
            merged[column] = value
    merged["current_line"] = side.get("current_line", merged.get("current_line", ""))
    merged["bets_pct"] = side.get("bets_pct", merged.get("bets_pct", ""))
    merged["money_pct"] = side.get("money_pct", merged.get("money_pct", ""))
    if not nba_public_favorite(candidate):
        merged["supported_side"] = merged.get("favorite_side", "")
        merged["read_anchor_side"] = merged.get("favorite_side", "")
        merged["directional_lean_side"] = merged.get("favorite_side", "")
    merged["red_fox_favorite"] = "true"
    merged["favorite_state"] = "qualified"
    merged["favorite_reason"] = "Previously qualified Favorite confirmed by the final paired market without an adverse move."
    try:
        evidence = json.loads(str(merged.get("favorite_supporting_evidence", "")) or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        evidence = {}
    evidence.update({
        "bets_pct": side.get("bets_pct", ""),
        "money_pct": side.get("money_pct", ""),
        "current_line": side.get("current_line", ""),
        "final_raw_confirmation": True,
    })
    merged["favorite_supporting_evidence"] = json.dumps(evidence, separators=(",", ":"))
    return merged


def _cfb_lock_proved(candidate: pd.Series, scoped: pd.DataFrame, kickoff: pd.Timestamp) -> bool:
    if scoped.empty or pd.isna(kickoff):
        return False
    latest = scoped.iloc[-1]
    return (
        latest.get("favorite_state") == "qualified"
        and latest["_recorded_at"] >= kickoff - pd.Timedelta(minutes=20)
        and latest.get("favorite_rule_version") == candidate.get("favorite_rule_version")
        and _favorite_side_identity(latest.get("favorite_side")) == _favorite_side_identity(candidate.get("favorite_side"))
    )


def favorite_handoff_states(
    candidates: pd.DataFrame,
    now: datetime,
    tracking: pd.DataFrame | None = None,
    market_candidates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Freeze previously qualified Favorites even if the live board drops them.

    Qualification is an auditable event, while board presence depends on a
    short source-freshness window.  Keeping those concepts separate prevents a
    single missed scrape from erasing the Favorite at kickoff.
    """
    if candidates.empty:
        return pd.DataFrame()
    candidates = apply_favorite_exclusions(candidates)
    if "favorite_rule_version" in candidates:
        candidates = candidates.loc[~candidates.apply(official_nhl_favorite, axis=1)
                                    & candidates["favorite_rule_version"].ne(nba_experiment.VERSION)]
    favorite = candidates[
        candidates.get("red_fox_favorite", pd.Series("false", index=candidates.index))
        .astype(str).str.lower().isin({"1", "true", "yes"})
    ].copy()
    kickoff = utc_series(favorite.get("kickoff_iso", ""), favorite.index)
    favorite = favorite.loc[kickoff.notna() & kickoff.le(now)]
    raw_lookup: dict[tuple[str, str, str], pd.Series] = {}
    if market_candidates is not None and not market_candidates.empty:
        raw = market_candidates.copy()
        raw["_state_at"] = utc_series(raw.get("state_as_of_utc", ""), raw.index)
        raw = raw.sort_values("_state_at", kind="mergesort")
        raw_lookup = {
            tuple(str(row.get(column, "")) for column in ("sport", "game_id", "market_display")): row
            for _, row in raw.iterrows()
        }
    raw_confirmed: set[tuple[str, str, str]] = set()
    if tracking is not None and not tracking.empty and not favorite.empty:
        history = tracking.copy()
        history["_recorded_at"] = utc_series(history.get("recorded_at", ""), history.index)
        identity_columns = ["sport", "game_id", "market_display"]
        canonical_keys = history.reindex(columns=identity_columns).fillna("").astype(str)
        history["_key"] = list(canonical_keys.itertuples(index=False, name=None))
        by_market = dict(tuple(history.groupby("_key", sort=False)))
        missing_history = history.iloc[0:0]
        keep = []
        for _, candidate in favorite.iterrows():
            kickoff = pd.to_datetime(candidate.get("kickoff_iso", ""), errors="coerce", utc=True)
            key = tuple(str(candidate.get(column, "")) for column in identity_columns)
            scoped = by_market.get(key, missing_history)
            if pd.notna(kickoff):
                scoped = scoped[scoped["_recorded_at"].notna() & (scoped["_recorded_at"] <= kickoff)]
            scoped = scoped.sort_values("_recorded_at", kind="mergesort")
            latest_qualified = scoped.empty or str(scoped.iloc[-1].get("favorite_state", "")) == "qualified"
            raw_row = raw_lookup.get(key)
            confirmed_side = (None if latest_qualified or cfb_spread_favorite(candidate)
                              else _confirm_favorite_with_final_raw_market(candidate, raw_row))
            if confirmed_side is not None and raw_row is not None:
                favorite.loc[candidate.name] = _merge_final_raw_confirmation(candidate, raw_row, confirmed_side)
                raw_confirmed.add(key)
            # A threshold or classification falloff cannot erase an already
            # qualified Favorite when the final paired market still confirms
            # the same side. Explicit invalidations and adverse moves remain.
            if cfb_spread_favorite(candidate):
                latest_qualified = _cfb_lock_proved(candidate, scoped, kickoff)
            keep.append(latest_qualified or confirmed_side is not None)
        favorite = favorite.loc[pd.Series(keep, index=favorite.index)]
    elif not favorite.empty:
        favorite = favorite.loc[~favorite.apply(cfb_spread_favorite, axis=1)]
    frozen = final_pregame_states(favorite, now)
    if not frozen.empty:
        frozen["freeze_method"] = "favorite_tracking_last_qualified_at_or_before_start"
        if raw_confirmed:
            confirmed = pd.Series([
                tuple(str(row.get(column, "")) for column in ("sport", "game_id", "market_display")) in raw_confirmed
                for _, row in frozen.iterrows()
            ], index=frozen.index)
            frozen.loc[confirmed, "freeze_method"] = "favorite_confirmed_by_final_paired_market"
        invalidated = frozen.get("favorite_late_invalidated", pd.Series("false", index=frozen.index)).astype(str).str.lower().isin({"1", "true", "yes"})
        frozen.loc[invalidated, "red_fox_favorite"] = "false"
        frozen.loc[invalidated, "favorite_state"] = "late_invalidated"
        reasons = frozen.get("favorite_late_invalidated_reason", pd.Series("", index=frozen.index))
        frozen.loc[invalidated, "favorite_reason"] = reasons.loc[invalidated]
    return frozen


def suppress_stale_retained_favorites(
    frame: pd.DataFrame, tracking: pd.DataFrame | None
) -> pd.DataFrame:
    """Remove Favorite badges already frozen before a later pregame falloff.

    ``live_recent.csv`` is intentionally retained across worker runs.  Without
    this reconciliation, fixing the handoff selector prevents new bad freezes
    but leaves an older stale Favorite badge customer-visible until retention
    expires.
    """
    if frame.empty:
        return frame
    required = {"sport", "game_id", "market_display", "kickoff_iso"}
    if not required.issubset(frame.columns):
        return frame
    if tracking is None or "recorded_at" not in tracking:
        tracking = pd.DataFrame(columns=[*required, "recorded_at"])

    result = frame.copy()
    favorite = result.get(
        "red_fox_favorite", pd.Series("false", index=result.index)
    ).astype(str).str.lower().isin({"1", "true", "yes"})
    # Every frozen Favorite must agree with the latest explicit pre-kickoff
    # tracking state.  A card first frozen from the published board can become
    # stale just as an archive handoff can; limiting reconciliation to one
    # freeze_method leaves that older badge customer-visible.
    candidates = result.index[favorite]
    if candidates.empty:
        return result

    history = tracking.copy()
    history["_recorded_at"] = utc_series(history["recorded_at"], history.index)
    for index in candidates:
        row = result.loc[index]
        if row.get("freeze_method") in {ufc.HANDOFF, MANUAL_HANDOFF, nba_experiment.HANDOFF} or (official_nhl_favorite(row) and row.get("freeze_method") == OFFICIAL_HANDOFF):
            continue
        kickoff = pd.to_datetime(row.get("kickoff_iso", ""), errors="coerce", utc=True)
        scoped = history
        for column in ("sport", "game_id", "market_display"):
            scoped = scoped[
                scoped.get(column, pd.Series("", index=scoped.index)).astype(str)
                .eq(str(row.get(column, "")))
            ]
        if pd.notna(kickoff):
            scoped = scoped[scoped["_recorded_at"].notna() & (scoped["_recorded_at"] <= kickoff)]
        scoped = scoped.sort_values("_recorded_at", kind="mergesort")
        extra = cfb_spread_favorite(row)
        if extra:
            if _cfb_lock_proved(row, scoped, kickoff):
                continue
        elif scoped.empty or str(scoped.iloc[-1].get("favorite_state", "")) == "qualified":
            continue
        result.at[index, "red_fox_favorite"] = "false"
        result.at[index, "favorite_state"] = "not_qualified"
        result.at[index, "favorite_reason"] = (
            "CFB spread Favorite withheld at handoff without matching T-20 requalification."
            if extra else "Favorite removed: a later explicit pregame falloff superseded the archived qualified snapshot."
        )
    return result


def apply_favorite_exclusions(frame: pd.DataFrame) -> pd.DataFrame:
    """Prevent audited invalid Favorites from re-entering frozen displays."""
    if frame.empty or not all(column in frame for column in ("sport", "game_id", "market_display")):
        return frame
    result = frame.copy()
    visibility_invalid = pd.Series(
        [
            (str(row.get("sport", "")).lower(), str(row.get("game_id", "")), str(row.get("market_display", "")).upper())
            in VISIBILITY_INVALIDATED_FAVORITES
            for _, row in result.iterrows()
        ],
        index=result.index,
    )
    rule_invalid = pd.Series(
        [
            (str(row.get("sport", "")).lower(), str(row.get("game_id", "")), str(row.get("market_display", "")).upper())
            in RULE_INVALIDATED_FAVORITES
            for _, row in result.iterrows()
        ],
        index=result.index,
    )
    invalid = visibility_invalid | rule_invalid
    for column in FAVORITE_COLUMNS:
        if column in result:
            result.loc[invalid, column] = ""
    if "red_fox_favorite" in result:
        result.loc[invalid, "red_fox_favorite"] = "false"
    if "favorite_state" in result:
        result.loc[invalid, "favorite_state"] = "not_qualified"
    if "favorite_reason" in result:
        result.loc[visibility_invalid, "favorite_reason"] = "Favorite removed: audited final-hour visibility failure."
        for index in result.index[rule_invalid]:
            key = (
                str(result.at[index, "sport"]).lower(),
                str(result.at[index, "game_id"]),
                str(result.at[index, "market_display"]).upper(),
            )
            result.at[index, "favorite_reason"] = RULE_INVALIDATED_FAVORITE_REASONS[key]
    return result


def apply_classification_corrections(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply bounded, disclosed corrections to retained pregame source states.

    Corrections never alter the source timestamp, line, splits, or market path.
    They only repair the classification fields and carry explicit provenance so
    the result cannot be mistaken for an originally published designation.
    """
    result = ensure_output_columns(frame)
    if result.empty or not {"sport", "game_id", "market_display", "market_sides"}.issubset(result.columns):
        return result
    for index, row in result.iterrows():
        key = (
            str(row.get("sport", "")).strip().lower(),
            str(row.get("game_id", "")).strip(),
            str(row.get("market_display", "")).strip().upper(),
        )
        correction = CLASSIFICATION_CORRECTIONS.get(key)
        if not correction:
            continue
        try:
            sides = [item for item in json.loads(str(row.get("market_sides", "")) or "[]") if isinstance(item, dict)]
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        side = next(
            (
                item for item in sides
                if str(item.get("flagged_side", "")).strip().lower().startswith(correction["side_prefix"])
            ),
            None,
        )
        if side is None:
            continue
        supported = str(side.get("flagged_side", "")).strip()
        source_at = str(row.get("final_pregame_state_at_utc", "")).strip() or str(row.get("state_as_of_utc", "")).strip()
        side.update({
            "reaction": "Contrarian",
            "kpi_eligible": True,
            "action_type": "CONTRARIAN CANDIDATE",
            "action_side": supported,
        })
        evidence = {
            "retroactive_system_correction": True,
            "reaction": "Contrarian",
            "path": str(side.get("path", "")),
            "bets_pct": side.get("bets_pct", ""),
            "money_pct": side.get("money_pct", ""),
            "open_line": str(side.get("open_line", "")),
            "current_line": str(side.get("current_line", "")),
            "source_state_at": source_at,
        }
        result.at[index, "market_sides"] = json.dumps(sides, separators=(",", ":"))
        result.at[index, "read_anchor_side"] = supported
        result.at[index, "supported_side"] = supported
        result.at[index, "directional_lean_side"] = supported
        result.at[index, "red_fox_favorite"] = "true"
        result.at[index, "favorite_side"] = supported
        result.at[index, "favorite_pathway"] = correction.get("pathway", "low_support_contrarian")
        result.at[index, "favorite_rule_version"] = correction["rule_version"]
        result.at[index, "favorite_first_qualified_at"] = correction.get("first_qualified_at", source_at)
        result.at[index, "favorite_final_qualified_at"] = source_at
        result.at[index, "favorite_state"] = "qualified_retroactive_system_correction"
        result.at[index, "favorite_final_market_read"] = "Contrarian"
        result.at[index, "favorite_supporting_evidence"] = json.dumps(evidence, separators=(",", ":"))
        result.at[index, "favorite_reason"] = correction["reason"]
        original_publication = correction.get("original_publication", "missed")
        result.at[index, "favorite_originally_qualified"] = "true" if original_publication == "qualified_then_dropped" else "false"
        result.at[index, "classification_correction"] = "true"
        result.at[index, "classification_corrected_at_utc"] = correction["recorded_at"]
        result.at[index, "classification_correction_reason"] = correction["reason"]
        result.at[index, "classification_original_publication"] = original_publication
        result.at[index, "freeze_method"] = "retroactive_system_correction_from_retained_pregame_state"
    return result


def expire_started_board_rows(now: datetime, grace_minutes: int = 5) -> int:
    """Atomically remove started games from the pregame board.

    The full board publisher can take several minutes on a large Saturday
    slate.  Its kickoff gate must not depend on that expensive rebuild reaching
    the final write.  The one-minute Live & Recent worker calls this only after
    it has had an opportunity to freeze the existing board rows.
    """
    try:
        original = BOARD.read_bytes()
        board = pd.read_csv(io.BytesIO(original), dtype=str, keep_default_na=False)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return 0
    if board.empty or "kickoff_iso" not in board.columns:
        return 0
    kickoff = utc_series(board["kickoff_iso"], board.index)
    cutoff = pd.Timestamp(now) - pd.Timedelta(minutes=grace_minutes)
    keep = kickoff.isna() | (kickoff > cutoff)
    if ufc.settings()[0] and "sport" in board:
        bouts, notices = ufc.load_context(DATA)
        # The provider can publish while this worker is running. Measure
        # freshness after the read, not against the worker's earlier start.
        observed_at = pd.Timestamp.now(tz="UTC")
        for index, row in board.loc[board["sport"].eq("ufc")].iterrows():
            keep.loc[index] = ufc.is_pregame(row, bouts, notices, observed_at)
    removed = int((~keep).sum())
    if not removed:
        return 0
    temporary = BOARD.with_name("." + BOARD.name + ".kickoff.tmp")
    board.loc[keep].to_csv(temporary, index=False)
    # Do not let the one-minute worker replace a newer full-board publication
    # that landed after this worker read the file.
    try:
        if BOARD.read_bytes() != original:
            temporary.unlink(missing_ok=True)
            print("[live-recent] skipped board expiry because a newer publication arrived")
            return 0
    except OSError:
        temporary.unlink(missing_ok=True)
        return 0
    temporary.replace(BOARD)
    # Kickoff expiry is an authorized post-publication subset mutation. Keep
    # the coverage hash synchronized and record exactly what changed so the
    # health monitor can distinguish it from an unexplained file rewrite.
    coverage_path = DATA / "publication_coverage.json"
    try:
        coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
        original_hash = hashlib.sha256(original).hexdigest()
        if coverage.get("board_sha256") == original_hash:
            coverage["board_sha256"] = hashlib.sha256(BOARD.read_bytes()).hexdigest()
            coverage["post_publish_expiry"] = {
                "expired_at": pd.Timestamp(now).isoformat(),
                "removed_rows": removed,
                "source_board_sha256": original_hash,
            }
            coverage_temp = coverage_path.with_name("." + coverage_path.name + ".expiry.tmp")
            coverage_temp.write_text(json.dumps(coverage, indent=2), encoding="utf-8")
            coverage_temp.replace(coverage_path)
    except (OSError, ValueError, TypeError):
        pass
    print(f"[live-recent] removed {removed} started rows from the pregame board")
    return removed


def write_score_coverage(live: pd.DataFrame, now: datetime) -> dict:
    games = live.drop_duplicates([column for column in ("sport", "game_id", "game") if column in live]).copy()
    state = games.get("score_state", pd.Series("", index=games.index)).astype(str).str.lower()
    matches = games.get("score_match_state", pd.Series("", index=games.index))
    awaiting = state.eq("pre") & matches.eq("matched")
    active = games.loc[~(state.eq("post") | awaiting)].copy()
    match = active.get("score_match_state", pd.Series("unmatched", index=active.index)).astype(str).str.lower()
    updated = pd.to_datetime(active.get("score_updated_at_utc", ""), errors="coerce", utc=True)
    stale = match.eq("matched") & (updated.isna() | (updated < pd.Timestamp(now) - pd.Timedelta(minutes=SCORE_STALE_MINUTES)))
    has_score = (
        active.get("score_away", pd.Series("", index=active.index)).astype(str).ne("-")
        & active.get("score_home", pd.Series("", index=active.index)).astype(str).ne("-")
    )
    payload = {
        "generated_at_utc": now.isoformat(),
        "retention": {"final_hours": FINAL_RETENTION_HOURS, "unresolved_hours": UNRESOLVED_RETENTION_HOURS},
        "active_live_games": int(len(active)),
        "awaiting_kickoff": int(awaiting.sum()),
        "matched": int(match.eq("matched").sum()),
        "receiving_score": int((match.eq("matched") & has_score & ~stale).sum()),
        "unmatched": int(match.eq("unmatched").sum()),
        "stale": int(stale.sum()),
        "provider_unavailable": int(match.eq("provider_unavailable").sum()),
        "unsupported": int(match.eq("unsupported").sum()),
        "games": [
            {
                "sport": _text(row.get("sport")), "game_id": _text(row.get("game_id")),
                "game": _text(row.get("game")), "state": _text(row.get("score_state")),
                "coverage": _text(row.get("score_match_state")),
                "provider_event_id": _text(row.get("score_provider_event_id")),
                "updated_at_utc": _text(row.get("score_updated_at_utc")),
            }
            for _, row in active.iterrows()
        ],
    }
    SCORE_COVERAGE_OUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = SCORE_COVERAGE_OUT.with_name("." + SCORE_COVERAGE_OUT.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(SCORE_COVERAGE_OUT)
    print(
        "[live-recent] score coverage: "
        f"{payload['matched']}/{payload['active_live_games']} matched, "
        f"{payload['receiving_score']}/{payload['active_live_games']} current, "
        f"{payload['unmatched']} unmatched, {payload['stale']} stale, "
        f"{payload['provider_unavailable']} provider unavailable, "
        f"{payload['unsupported']} unsupported"
    )
    return payload


def main(scores_only: bool = False) -> None:
    # The board publisher and minute score timer both freeze the prior board.
    # If the timer already holds this lock it has access to that same board.
    try:
        with snapshot_lock(OUT, timeout=4):
            _build(scores_only)
    except TimeoutError as error:
        print(f"[live-recent] refresh deferred: {error}", flush=True)


def _build(scores_only: bool) -> None:
    now = datetime.now(timezone.utc)
    tracking = read_csv_or_empty(DATA / "red_fox_favorite_tracking.csv", usecols=HANDOFF_TRACKING_COLUMNS.__contains__)
    existing = suppress_stale_retained_favorites(read_csv_or_empty(OUT), tracking)
    # The one-minute worker also reads the already-published pregame board so
    # a record is frozen at kickoff instead of waiting for the next snapshot run.
    previous = read_csv_or_empty(BOARD)
    enabled, since = ufc.settings()
    cutoff = since if enabled else pd.NaT
    bouts, notices = ufc.load_context(DATA) if pd.notna(since) else ({}, {})
    rows = []
    if not existing.empty:
        rows.append(existing)
    if not previous.empty and "kickoff_iso" in previous:
        started = final_pregame_states(ufc.unverified_rows(previous, cutoff), now)
        if not started.empty:
            rows.append(started)
    market_candidates = read_csv_or_empty(MARKET_CANDIDATES)
    candidates = read_csv_or_empty(FAVORITE_CANDIDATES)
    if not candidates.empty:
        favorite_started = favorite_handoff_states(ufc.unverified_rows(candidates, cutoff), now, tracking, market_candidates)
        if not favorite_started.empty:
            rows.append(favorite_started)
    if not market_candidates.empty:
        market_started = final_pregame_states(ufc.unverified_rows(market_candidates, cutoff), now)
        if not market_started.empty:
            market_started["freeze_method"] = "paired_raw_market_handoff_no_classification"
            rows.append(market_started)
    if bouts:
        recorded_quotes = ufc.favorite_quotes(DATA, bouts)
        verified_candidates = pd.concat([candidates, recorded_quotes], ignore_index=True, sort=False)
        for source, favorite in ((verified_candidates, True), (market_candidates, False)):
            handoffs = ufc.handoff_rows(source, tracking, bouts, notices, pd.Timestamp(now), favorite=favorite)
            if not handoffs.empty:
                rows.append(handoffs)
    from nhl_official_release import read_official_games, reconcile_official_handoffs

    live = pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame(columns=EMPTY_COLUMNS)
    try:
        official_games = read_official_games(DATA)
    except (OSError, ValueError) as exc:
        print(f"[nhl-official] handoff state unavailable: {type(exc).__name__}: {exc}", flush=True)
        official_games = {}
    live = reconcile_official_handoffs(live, candidates, official_games, now)
    live = nba_experiment.reconcile(live, candidates, DATA, now)
    from manual_favorites import freeze_overrides, manual_score

    live = freeze_overrides(live, market_candidates, DATA, bouts, notices, now)
    if live.empty:
        recovered = ufc.unverified_rows(bootstrap_started_records(now), cutoff)
        if recovered.empty:
            empty = pd.DataFrame(columns=EMPTY_COLUMNS)
            with atomic_snapshot(OUT) as temporary:
                empty.to_csv(temporary, index=False)
            write_score_coverage(empty, now)
            return
        live = recovered
    live = apply_favorite_exclusions(ensure_output_columns(live))
    live = suppress_stale_retained_favorites(live, tracking)
    # Compare in one timezone-free representation; CSVs can contain a mix of
    # offset-aware and legacy naive kickoff values.
    kickoff_values = live["kickoff_iso"] if "kickoff_iso" in live.columns else pd.Series(pd.NaT, index=live.index)
    kickoff_parsed = pd.to_datetime(kickoff_values, errors="coerce", utc=True)
    live["_kickoff"] = kickoff_parsed.dt.tz_localize(None) if isinstance(kickoff_parsed, pd.Series) else pd.Series(pd.NaT, index=live.index)
    # Keep this as a short look-in, not a results archive. Final games stay
    # available for the rest of the day; an unresolved live status gets a small safety window.
    state = live.get("score_state", pd.Series("", index=live.index)).astype(str).str.lower()
    now_naive = pd.Timestamp(now).tz_localize(None)
    cutoff_final = now_naive - pd.Timedelta(hours=FINAL_RETENTION_HOURS)
    cutoff_unresolved = now_naive - pd.Timedelta(hours=UNRESOLVED_RETENTION_HOURS)
    final = state.eq("post")
    live = live[live["_kickoff"].notna() & (((final) & (live["_kickoff"] >= cutoff_final)) | ((~final) & (live["_kickoff"] >= cutoff_unresolved)))].copy()
    key_columns = [column for column in ("sport", "game_id", "market_display") if column in live]
    if key_columns:
        # Within a market, a retained Favorite qualification outranks a
        # descriptive non-Favorite freeze. Among equal classifications retain
        # the earliest immutable kickoff freeze rather than a later timer pass.
        live["_favorite_priority"] = live.get(
            "red_fox_favorite", pd.Series("false", index=live.index)
        ).astype(str).str.lower().isin({"1", "true", "yes"}).astype(int)
        live = live.sort_values(
            ["_favorite_priority", "frozen_at_utc"],
            ascending=[True, False], na_position="last",
        ).drop_duplicates(key_columns, keep="last")
        live = live.drop(columns=["_favorite_priority"])
    live = apply_classification_corrections(live)
    for index, row in live.loc[live["sport"].eq("nba")].iterrows():
        if reason := nba_experiment.published_correction_reason(row):
            live.at[index, "red_fox_favorite"] = "false"
            live.at[index, "favorite_state"] = "rule_invalidated"
            live.at[index, "favorite_reason"] = reason
    if scores_only:
        for sport, indices in live.groupby("sport").groups.items():
            sport_key = str(sport).lower()
            fallback_supported = sport_key in DISPLAY_SCORE_PROVIDERS
            if fallback_supported:
                dates = sorted(kickoff_parsed.loc[indices].dt.tz_convert("America/New_York").dt.date.dropna().unique())
                scores, provider_state = fetch_scoreboard(sport_key, now, dates=dates, timeout=4)
            else:
                scores, provider_state = fetch_scoreboard(sport_key, now)
            display_scores = None
            display_available = False
            for index in indices:
                matchup = live.at[index, "game"]
                kickoff = pd.to_datetime(live.at[index, "kickoff_iso"], errors="coerce", utc=True)
                row = live.loc[index]
                if row.get("freeze_method") in {ufc.HANDOFF, ufc.CONTEXT}:
                    bout = bouts.get(row.get("score_provider_event_id"))
                    if bout and bout["phase"] in {"live", "final", "void"} and ufc.matchup(matchup) == tuple(bout["pair"]):
                        for column, value in ufc.score_payload(bout).items():
                            live.at[index, column] = value
                    continue
                is_manual = row.get("favorite_origin") == "manual"
                score = manual_score(row, scores, DATA, now) if is_manual else match_live_score(scores, sport_key, matchup, kickoff)
                has_score = score and all(str(score.get(column, "")).isdigit() for column in ("score_away", "score_home"))
                if fallback_supported and (score is None or score.get("score_state") == "pre"
                                           or (not has_score and score.get("score_state") == "in")):
                    if row.get("score_state") == "post" and row.get("score_provider") == "espn":
                        continue
                    if display_scores is None:
                        games, display_available = fetch_display_scores(sport_key, [day.isoformat() for day in dates])
                        display_scores = index_display_scores(games, sport_key, now)
                    score = match_display_score(display_scores, sport_key, matchup, kickoff, allow_reversed=not is_manual)
                    if score is None and row.get("score_provider") == DISPLAY_SCORE_PROVIDERS[sport_key]:
                        live.at[index, "score_match_state"] = "unmatched" if display_available else "provider_unavailable"
                        continue
                # A temporary absence or a provider reverting to a non-final
                # state must not erase a final already verified for this card.
                if row.get("score_state") == "post" and (not score or score.get("score_state") != "post"):
                    continue
                if row.get("score_state") == "in" and score and score.get("score_state") == "pre":
                    continue
                if score:
                    previous_state = _text(live.at[index, "score_state"] if "score_state" in live else "").lower()
                    for column, value in score.items():
                        if column == "score_status_code" and not is_manual:
                            continue
                        live.at[index, column] = value
                    live.at[index, "score_match_state"] = "matched"
                    live.at[index, "score_updated_at_utc"] = score.get("score_updated_at_utc") or now.isoformat()
                    if str(score.get("score_state", "")).lower() == "post" and previous_state != "post":
                        live.at[index, "score_completed_at_utc"] = now.isoformat()
                else:
                    if provider_state == "available" or display_available or sport_key == "mlb":
                        live.at[index, "score_away"] = "-"
                        live.at[index, "score_home"] = "-"
                        live.at[index, "score_status"] = "Live score unavailable"
                        live.at[index, "score_state"] = "unknown"
                        live.at[index, "score_match_state"] = "unmatched" if provider_state == "available" or display_available else "provider_unavailable"
                        if sport_key == "mlb":
                            for column in ("score_provider", "score_provider_event_id", "score_completed_at_utc", "score_updated_at_utc", "event_time"):
                                live.at[index, column] = ""
                    else:
                        # Preserve the last known score through a transient source
                        # failure. Coverage marks it unavailable/stale explicitly.
                        live.at[index, "score_match_state"] = "unsupported" if provider_state == "unsupported" else "provider_unavailable"
                        if not _text(live.at[index, "score_status"] if "score_status" in live else ""):
                            live.at[index, "score_status"] = "Score unavailable"
    live = live.drop(columns=["_kickoff"], errors="ignore").sort_values("kickoff_iso", ascending=False)
    with atomic_snapshot(OUT) as temporary:
        live.to_csv(temporary, index=False)
    # Freeze first, then remove.  This preserves the exact final published
    # pregame classification while making board expiry independent of the
    # slower anomaly rebuild completing successfully.
    expire_started_board_rows(now)
    write_score_coverage(live, now)
    print(f"[live-recent] wrote {len(live)} frozen pregame records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores-only", action="store_true", help="Refresh scores without touching frozen board records")
    main(parser.parse_args().scores_only)
