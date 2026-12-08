"""Durable internal discovery/exclusion journal. No scoring or public row writes."""
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import uuid

import pandas as pd
from dk_discovery import SUPPORTED_MARKETS, inventory_html

KEYS = ["sport", "game_id", "market_display"]


def active_sports(now):
    # Match the runner's host-local `date` season switches. The football
    # publication horizon itself remains explicitly America/New_York.
    mmdd = int(pd.Timestamp(now).to_pydatetime().astimezone().strftime("%m%d"))
    ranges = {"nfl": (801, 225), "ncaaf": (801, 201), "mlb": (301, 1115),
              "nba": (1001, 715), "nhl": (920, 715), "ncaab": (1001, 415)}
    return {"ufc"} | {sport for sport, (start, end) in ranges.items()
                       if (start <= mmdd <= end if start <= end else mmdd >= start or mmdd <= end)}


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def keys(frame):
    return set(frame[KEYS].fillna("").astype(str).itertuples(index=False, name=None)) if len(frame) else set()


class CoverageStore:
    def __init__(self, data_dir):
        self.root = Path(data_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "publication_coverage.sqlite3"
        with self.connect() as db:
            # Archive readers must not stall the next sport's journal writes.
            # WAL persists in the database and is changed only for old stores.
            if db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                db.execute("PRAGMA journal_mode=WAL")
            db.executescript('''
                CREATE TABLE IF NOT EXISTS markets (sport TEXT, game_id TEXT, market_display TEXT,
                    payload TEXT NOT NULL, PRIMARY KEY(sport, game_id, market_display));
                CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, kind TEXT, sport TEXT,
                    started_at TEXT, finished_at TEXT, state TEXT, detail TEXT);
                CREATE TABLE IF NOT EXISTS pages (run_id TEXT, page INTEGER, sha256 TEXT,
                    url TEXT, captured_at TEXT, html_gzip BLOB, PRIMARY KEY(run_id,page,sha256));
                CREATE TABLE IF NOT EXISTS transitions (run_id TEXT, sport TEXT, game_id TEXT,
                    market_display TEXT, recorded_at TEXT, state TEXT, payload TEXT);
                CREATE INDEX IF NOT EXISTS transitions_market ON transitions(sport,game_id,market_display);
                CREATE INDEX IF NOT EXISTS transitions_clock ON transitions(recorded_at);
                CREATE TABLE IF NOT EXISTS maintenance (key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS scrape_audit_state (
                    sport TEXT NOT NULL, game_id TEXT NOT NULL, market_display TEXT NOT NULL,
                    phase TEXT NOT NULL, signature TEXT NOT NULL, seen_day TEXT NOT NULL,
                    PRIMARY KEY (sport,game_id,market_display,phase)
                ) WITHOUT ROWID;
            ''')

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def prune(self, now=None, interval_hours=24):
        """Bound raw evidence without changing the latest market inventory."""
        now = now or datetime.now(timezone.utc)
        with self.connect() as db:
            previous = db.execute("SELECT value FROM maintenance WHERE key='last_prune'").fetchone()
            if previous:
                try:
                    if now - datetime.fromisoformat(previous[0]) < timedelta(hours=interval_hours):
                        return False
                except ValueError:
                    pass
            db.execute("DELETE FROM pages WHERE captured_at < ?", ((now - timedelta(hours=48)).isoformat(),))
            db.execute("DELETE FROM transitions WHERE recorded_at < ?", ((now - timedelta(days=14)).isoformat(),))
            db.execute("DELETE FROM runs WHERE started_at < ?", ((now - timedelta(days=14)).isoformat(),))
            db.execute("DELETE FROM scrape_audit_state WHERE seen_day < ?", ((now - timedelta(days=14)).date().isoformat(),))
            db.execute("INSERT OR REPLACE INTO maintenance VALUES ('last_prune', ?)", (now.isoformat(),))
            db.execute("PRAGMA optimize")
        return True

    def begin(self, kind, sport="", now=None):
        run_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?)", (run_id, kind, sport, now or utcnow(), "", "RUNNING", ""))
        return run_id

    def finish(self, run_id, state, detail=""):
        with self.connect() as db:
            db.execute("UPDATE runs SET finished_at=?, state=?, detail=? WHERE run_id=?", (utcnow(), state, detail, run_id))

    def inventory(self):
        with self.connect() as db:
            return [json.loads(r[0]) for r in db.execute("SELECT payload FROM markets")]

    def update(self, records, run_id, state):
        now = utcnow()
        with self.connect() as db:
            for record in records:
                key = tuple(str(record.get(k, "")) for k in KEYS)
                old = db.execute("SELECT payload FROM markets WHERE sport=? AND game_id=? AND market_display=?", key).fetchone()
                previous = json.loads(old[0]) if old else {}
                payload = dict(previous)
                payload.update(record)
                payload.setdefault("first_discovered_at", now)
                encoded = json.dumps(payload, default=str, sort_keys=True)
                db.execute("INSERT OR REPLACE INTO markets VALUES (?,?,?,?)", (*key, encoded))
                # Retain actual state changes, not another full historical slate
                # solely because a scrape/publication clock or run ID advanced.
                state_fields = ("state", "validation_state", "capture_exclusion_reason", "published", "publication_eligible", "in_window_scope")
                changed = any(previous.get(field) != payload.get(field) for field in state_fields)
                if state in {"DISCOVERED", "VALIDATED"}:
                    # A scrape temporarily resets validation while it parses.
                    # Compare each phase to its own last receipt. Keep real
                    # phase changes without logging a reset on every capture.
                    receipt_fields = ("game", "dk_start_iso", "identity_verified", "league_identified",
                                      "discovery_basis", "validation_state", "capture_exclusion_reason")
                    signature = json.dumps([payload.get(field) for field in receipt_fields], sort_keys=True, default=str)
                    receipt = (*key, state)
                    prior = db.execute(
                        "SELECT signature,seen_day FROM scrape_audit_state WHERE (sport,game_id,market_display,phase)=(?,?,?,?)",
                        receipt,
                    ).fetchone()
                    changed = prior is None or prior[0] != signature
                    if changed or prior[1] != now[:10]:
                        db.execute("INSERT OR REPLACE INTO scrape_audit_state VALUES (?,?,?,?,?,?)",
                                   (*receipt, signature, now[:10]))
                if not old or changed:
                    db.execute("INSERT INTO transitions VALUES (?,?,?,?,?,?,?)", (run_id, *key, now, state, encoded))


class ScrapeCoverage:
    def __init__(self, data_dir, sport):
        self.store = CoverageStore(data_dir)
        self.sport = sport
        self.run_id = self.store.begin("SCRAPE", sport)
        self.capture_run_id = self.store.begin("CAPTURE", sport)
        self.discovered = {}

    def page(self, number, url, html):
        now = utcnow()
        raw = html.encode("utf-8")
        with self.store.connect() as db:
            db.execute("INSERT OR IGNORE INTO pages VALUES (?,?,?,?,?,?)", (
                self.run_id, number, hashlib.sha256(raw).hexdigest(), url, now, gzip.compress(raw)))
        inventory = inventory_html(html, self.sport, now, source=url)
        records = inventory.to_dict("records")
        for record in records:
            record.update(last_discovered_at=now, discovery_run_id=self.run_id,
                          capture_exclusion_reason="RAW_MARKET_PARSE_FAILED" if record["identity_verified"] else "UNRESOLVED_EVENT_IDENTITY",
                          validation_state="NOT_VALIDATED")
            self.discovered[tuple(str(record[k]) for k in KEYS)] = record
        self.store.update(records, self.run_id, "DISCOVERED")

    def validation(self, rows):
        from main import infer_market_type
        updates = {}
        for row in rows:
            market = infer_market_type(row.get("side", ""), row.get("current") or row.get("current_line", ""))
            key = (self.sport, str(row.get("game_id", "")), market)
            if key not in self.discovered:
                continue
            record = dict(self.discovered[key])
            record.update(validation_state=row.get("_validation_state", "VALIDATED"),
                          capture_exclusion_reason=row.get("_capture_exclusion_reason", ""))
            # A rejection on either side wins; partial validity cannot erase it.
            if key not in updates or record["capture_exclusion_reason"]:
                updates[key] = record
        self.store.update(list(updates.values()), self.run_id, "VALIDATED")

    def finish(self, state):
        if state == "COMPLETE" and (not self.discovered or any(
            not r.get("league_identified") or not r.get("identity_verified") or r.get("market_display") not in SUPPORTED_MARKETS
            for r in self.discovered.values())):
            state = "DISCOVERY_INCOMPLETE"
        self.store.finish(self.run_id, state, "market_inventory_v2" if state == "COMPLETE" else "")

    def captured(self, state="COMPLETE", detail=""):
        self.store.finish(self.capture_run_id, state, detail)


class PublicationCoverage:
    def __init__(self, data_dir, now):
        self.store = CoverageStore(data_dir)
        self.now = pd.Timestamp(now)
        self.run_id = self.store.begin("PUBLICATION", now=self.now.isoformat())
        self.reasons = {}
        self.last_captures = {}
        self.last_pairs = {}
        self.gate_ready = set()
        self.retained_parse_failed_keys = set()

    def seed(self, snapshots):
        """Bootstrap retained captures without claiming a complete DK census."""
        records = snapshots.fillna("").copy()
        for key, group in records.groupby(KEYS, dropna=False):
            self.last_captures[key] = str(group.timestamp.max())
        known = {tuple(r.get(k, "") for k in KEYS) for r in self.store.inventory()}
        latest = records.sort_values("timestamp").drop_duplicates(KEYS, keep="last")
        seed = []
        for row in latest.to_dict("records"):
            key = tuple(str(row.get(k, "")) for k in KEYS)
            if key not in known:
                seed.append({k: row.get(k, "") for k in KEYS + ["game", "dk_start_iso"]} |
                            {"discovery_basis": "CAPTURED_ONLY_NOT_SOURCE_CENSUS", "identity_verified": bool(key[1]),
                             "capture_exclusion_reason": "", "validation_state": "LEGACY_CAPTURE"})
        self.store.update(seed, self.run_id, "BOOTSTRAPPED_CAPTURE")

    def stage(self, before, after, reason):
        for key in keys(before) - keys(after):
            self.reasons.setdefault(key, reason)

    def pairs(self, paired):
        for key, group in paired.groupby(KEYS, dropna=False):
            self.last_pairs[key] = str(group.timestamp.max())

    def recent_empty_sports(self, max_age_minutes=25):
        """Return sports whose latest scrape completed with an empty inventory."""
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT sport,state,started_at FROM runs WHERE kind='SCRAPE' ORDER BY started_at"
            ).fetchall()
        latest = {sport: (state, started_at) for sport, state, started_at in rows}
        empty = set()
        for sport, (state, started_at) in latest.items():
            captured = pd.to_datetime(started_at, utc=True, errors="coerce")
            age = (self.now - captured).total_seconds() / 60 if pd.notna(captured) else None
            if state == "EMPTY_COMPLETE" and age is not None and -1 <= age <= max_age_minutes:
                empty.add(sport)
        return empty

    def validated(self, frame, allow_retained_parse_failed_sports=None):
        retained_sports = set(allow_retained_parse_failed_sports or ())
        blocked = {tuple(str(r.get(k, "")) for k in KEYS): r["capture_exclusion_reason"]
                   for r in self.store.inventory() if r.get("capture_exclusion_reason")}
        for key, reason in blocked.items():
            if reason == "RAW_MARKET_PARSE_FAILED" and key[0] in retained_sports:
                self.retained_parse_failed_keys.add(key)
                continue
            self.reasons[key] = reason
        return frame.loc[[
            tuple(str(row[k]) for k in KEYS) not in self.reasons
            for row in frame.to_dict("records")
        ]].copy()

    def publish(self, board, board_path, window_filter):
        published = keys(board)
        inventory = list(self.store.inventory())
        with self.store.connect() as db:
            recent_cfb = db.execute("""SELECT run_id,state,started_at,finished_at,detail FROM runs
                WHERE kind='SCRAPE' AND sport='ncaaf' AND state!='RUNNING'
                ORDER BY started_at DESC LIMIT 2""").fetchall()
        # Two complete, independently dated source inventories are required.
        # A missing market on a partial scrape remains a capture problem.
        cfb_absence_start = None
        if len(recent_cfb) == 2 and all(state == "COMPLETE" and detail == "market_inventory_v2"
                and self.now - pd.Timedelta(minutes=30) <= pd.Timestamp(started) <= pd.Timestamp(finished) <= self.now
                for _, state, started, finished, detail in recent_cfb):
            cfb_absence_start = pd.Timestamp(recent_cfb[-1][2])
        delayed_ncaab = {}
        if {"sport", "kickoff_iso", "state_as_of_utc"}.issubset(board.columns):
            for row in board.loc[board["sport"].eq("ncaab")].to_dict("records"):
                start = pd.to_datetime(row["kickoff_iso"], errors="coerce", utc=True)
                seen = pd.to_datetime(row["state_as_of_utc"], errors="coerce", utc=True)
                if (pd.notna(start) and pd.notna(seen)
                        and self.now < start and self.now - pd.Timedelta(minutes=10) <= seen <= self.now
                        and str(row.get("data_badge", "")).lower() != "retained"):
                    delayed_ncaab[tuple(str(row.get(k, "")) for k in KEYS)] = (start, seen)
        # Publication windows are vectorized by contract. Calling the filter
        # once per discovered market rebuilt pandas objects thousands of times
        # and consumed nearly half of the live publisher's watchdog budget.
        probes = pd.DataFrame([
            {
                "_coverage_position": position,
                "sport": str(item.get("sport", "")),
                "dk_start_iso": item.get("dk_start_iso", ""),
            }
            for position, item in enumerate(inventory)
        ])
        if probes.empty:
            in_window_positions = set()
            kickoffs = pd.Series(dtype="datetime64[ns, UTC]")
        else:
            windowed = window_filter(probes, now=self.now)
            in_window_positions = set(windowed.get("_coverage_position", pd.Series(dtype=int)))
            kickoffs = pd.to_datetime(probes["dk_start_iso"], utc=True, errors="coerce")
        enabled_sports = active_sports(self.now)
        records = []
        for position, item in enumerate(inventory):
            key = tuple(str(item.get(k, "")) for k in KEYS)
            kickoff = kickoffs.iloc[position] if position < len(kickoffs) else pd.NaT
            effective_kickoff = kickoff
            if key in delayed_ncaab and pd.notna(kickoff) and not item.get("capture_exclusion_reason"):
                revised, seen = delayed_ncaab[key]
                if kickoff <= self.now - pd.Timedelta(minutes=5) and kickoff < seen < revised <= kickoff + pd.Timedelta(hours=2):
                    effective_kickoff = revised
            supported = key[0] in {"nfl", "ncaaf", "nba", "ncaab", "mlb", "nhl", "ufc"} and key[2] in {"MONEYLINE", "SPREAD", "TOTAL"}
            in_window = position in in_window_positions
            pregame = bool(pd.notna(effective_kickoff) and effective_kickoff > self.now - pd.Timedelta(minutes=5))
            # The board may display quotes briefly after scheduled kickoff.
            # Missing CFB quotes after that cutoff are no longer pregame gaps.
            if key[0] == "ncaaf" and key not in published and pd.notna(effective_kickoff) and effective_kickoff <= self.now:
                pregame = False
            enabled = key[0] in enabled_sports
            league_verified = item.get("discovery_basis") != "RAW_DK_HEADER" or item.get("league_identified") is True
            target = supported and enabled and league_verified and in_window and pregame
            if not league_verified:
                state = "SPORT_LEAGUE_NOT_VERIFIED"
            elif not supported:
                state = "NORMALIZATION_FAILED"
            elif pd.isna(kickoff):
                state = "KICKOFF_UNKNOWN"
            elif not in_window:
                state = "OUTSIDE_PUBLICATION_WINDOW"
            elif not pregame:
                state = "STARTED"
            elif not enabled:
                state = "SPORT_DISABLED_BY_SEASON"
            elif item.get("capture_exclusion_reason") and key not in self.retained_parse_failed_keys:
                state = item["capture_exclusion_reason"]
            elif key in published:
                state = "PUBLISHED"
            else:
                state = self.reasons.get(key, "STALE_CAPTURE" if key in self.last_captures else "CAPTURE_UNAVAILABLE")
                if key in self.gate_ready:
                    state = "UNEXPLAINED_PUBLICATION_GAP"
                elif cfb_absence_start is not None and key[0] == "ncaaf" and item.get("identity_verified") is True and state == "STALE_CAPTURE":
                    captured = pd.to_datetime(self.last_captures.get(key, item.get("last_capture_at")), utc=True, errors="coerce")
                    discovered = pd.to_datetime(item.get("last_discovered_at"), utc=True, errors="coerce")
                    if pd.notna(captured) and captured < cfb_absence_start and (pd.isna(discovered) or discovered < cfb_absence_start):
                        state = "SOURCE_MARKET_NOT_LISTED"
            record = {**item, "state": state, "in_window_scope": target,
                      "publication_eligible": key in self.gate_ready, "published": key in published,
                      "last_capture_at": self.last_captures.get(key, item.get("last_capture_at", "")),
                      "last_complete_pair_at": self.last_pairs.get(key, item.get("last_complete_pair_at", "")),
                      "publication_run_id": self.run_id, "as_of": self.now.isoformat()}
            if pd.notna(effective_kickoff) and effective_kickoff != kickoff:
                record["publication_kickoff_iso"] = effective_kickoff.isoformat()
            if state == "SOURCE_MARKET_NOT_LISTED" or "source_absence_runs" in item:
                record["source_absence_runs"] = (
                    ",".join(run for run, *_ in recent_cfb) if state == "SOURCE_MARKET_NOT_LISTED" else ""
                )
            records.append(record)
        frame = pd.DataFrame(records)
        if not frame.empty:
            capture = pd.to_datetime(frame["last_capture_at"], utc=True, errors="coerce")
            pair_capture = pd.to_datetime(frame["last_complete_pair_at"], utc=True, errors="coerce")
            frame["capture_age_minutes"] = (self.now - capture).dt.total_seconds() / 60
            frame["complete_pair_age_minutes"] = (self.now - pair_capture).dt.total_seconds() / 60
            frame = frame.where(pd.notna(frame), None)
            records = frame.to_dict("records")
        self.store.update(records, self.run_id, "PUBLICATION_ACCOUNTED")
        summary = {"run_id": self.run_id, "as_of": self.now.isoformat(), "board_sha256": hashlib.sha256(Path(board_path).read_bytes()).hexdigest(), "sports": {}}
        # Keep the last verified schedule context visible for the few seconds
        # between this atomic board publish and the schedule refresh. Remove
        # placeholders for sports that now have real market rows.
        prior_path = self.store.root / "publication_coverage.json"
        try:
            previous = json.loads(prior_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            previous = {}
        board_sports = set(board["sport"].astype(str)) if "sport" in board else set()
        summary["scheduled_without_markets"] = [
            item for item in previous.get("scheduled_without_markets", [])
            if isinstance(item, dict) and item.get("sport") not in board_sports
            and pd.to_datetime(item.get("kickoff_iso"), utc=True, errors="coerce") > self.now
        ]
        summary["schedule_checked_at"] = previous.get("schedule_checked_at", "")
        summary["schedule_fetch_errors"] = previous.get("schedule_fetch_errors", {})
        for sport in ["nfl", "ncaaf", "ALL"]:
            subset = [r for r in records if sport == "ALL" or r["sport"] == sport]
            scoped = [r for r in subset if r["in_window_scope"]]
            reasons = {}
            for row in scoped:
                if row["state"] != "PUBLISHED":
                    reasons[row["state"]] = reasons.get(row["state"], 0) + 1
            summary["sports"][sport] = dict(discovered=len(subset), outside_publication_window=sum(r["state"] == "OUTSIDE_PUBLICATION_WINDOW" for r in subset),
                eligible_in_window=len(scoped), gate_eligible=sum(r["publication_eligible"] for r in scoped),
                published=sum(r["state"] == "PUBLISHED" for r in scoped), excluded_by_reason=reasons)
        with self.store.connect() as db:
            latest = db.execute("SELECT sport,state,started_at FROM runs WHERE kind='SCRAPE' ORDER BY started_at").fetchall()
        scrape_states = {s: {"state": state, "started_at": started} for s, state, started in latest}
        summary["latest_scrapes"] = scrape_states
        expected = active_sports(self.now)
        summary["expected_active_sports"] = sorted(expected)
        summary["source_census_complete"] = expected.issubset(scrape_states) and all(
            scrape_states[s]["state"] in {"COMPLETE", "EMPTY_COMPLETE"}
            and -1 <= (self.now - pd.Timestamp(scrape_states[s]["started_at"])).total_seconds() / 60 <= 25
            for s in expected)
        summary["unexplained_gaps"] = sum(r["state"] == "UNEXPLAINED_PUBLICATION_GAP" for r in records)
        summary["publication_conflicts"] = sum(r["published"] and r["state"] != "PUBLISHED" for r in records)
        for filename, content in [("publication_coverage.csv", frame.to_csv(index=False)), ("publication_coverage.json", json.dumps(summary, indent=2))]:
            temp = self.store.root / ("." + filename + ".tmp")
            temp.write_text(content, encoding="utf-8")
            temp.replace(self.store.root / filename)
        self.store.finish(self.run_id, "COMPLETE", json.dumps(summary, sort_keys=True))
        return summary
