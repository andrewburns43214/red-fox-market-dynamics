import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from game_identity import clean_name, game_identity, match_games, team_identity
from main import (
    _retain_validated_snapshot_rows,
    infer_market_type,
    normalize_side_key,
    validate_snapshot_rows,
)
from publication_coverage import CoverageStore, PublicationCoverage, ScrapeCoverage, keys


def test_archiver_read_snapshot_does_not_block_capture_journal(tmp_path):
    store = CoverageStore(tmp_path)
    with closing(sqlite3.connect(store.path, timeout=0)) as observer:
        observer.execute("BEGIN")
        assert observer.execute("SELECT count(*) FROM runs").fetchone() == (0,)
        capture = ScrapeCoverage(tmp_path, "ufc")
        capture.captured()
        assert observer.execute("SELECT count(*) FROM runs").fetchone() == (0,)
    with closing(store.connect()) as writer:
        assert writer.execute("SELECT state FROM runs WHERE kind='CAPTURE'").fetchone() == ("COMPLETE",)


def test_cfb_kickoff_coverage_does_not_count_expired_missing_quotes(tmp_path):
    now = pd.Timestamp("2026-11-28T20:43:00Z")
    store = CoverageStore(tmp_path)
    store.update([dict(sport="ncaaf", game_id=event, market_display="MONEYLINE", dk_start_iso=kickoff)
                  for event, kickoff in (("started", "2026-11-28T20:40:00Z"),
                                         ("pregame", "2026-11-28T20:50:00Z"),
                                         ("still_displayed", "2026-11-28T20:40:00Z"))],
                 "legacy", "CAPTURED")
    board = pd.DataFrame([dict(sport="ncaaf", game_id="still_displayed", market_display="MONEYLINE")])
    path = tmp_path / "anomaly_board.csv"
    board.to_csv(path, index=False)
    publication = PublicationCoverage(tmp_path, now)
    publication.last_captures = {("ncaaf", e, "MONEYLINE"): "2026-11-28T20:20:00Z"
                                 for e in ("started", "pregame")}
    summary = publication.publish(board, path, filter_publication_eligible_markets)
    assert summary["sports"]["ncaaf"]["excluded_by_reason"] == {"STALE_CAPTURE": 1}
    assert summary["sports"]["ncaaf"]["published"] == 1
    assert summary["publication_conflicts"] == 0


def test_coverage_accounts_for_fresh_ncaab_reschedule_only(tmp_path):
    now = pd.Timestamp("2026-11-24T22:38:52Z")
    publication = PublicationCoverage(tmp_path, now)
    inventory = [dict(
        sport="ncaab", game_id=gid, market_display="SPREAD",
        dk_start_iso="2026-11-24T22:30:00Z",
    ) for gid in ("revised", "stale")]
    publication.store.update(inventory, publication.run_id, "CAPTURED")
    board = pd.DataFrame([dict(
        sport="ncaab", game_id=gid, market_display="SPREAD",
        kickoff_iso="2026-11-24T23:00:00Z", state_as_of_utc=seen, data_badge="Clean",
    ) for gid, seen in (("revised", "2026-11-24T22:38:47Z"), ("stale", "2026-11-24T22:29:00Z"))])
    path = tmp_path / "anomaly_board.csv"
    board.to_csv(path, index=False)
    summary = publication.publish(board, path, lambda rows, **_: rows)
    assert summary["publication_conflicts"] == 1
    coverage = pd.read_csv(tmp_path / "publication_coverage.csv").set_index("game_id")
    assert coverage.loc["revised", "state"] == "PUBLISHED"
    assert coverage.loc["stale", "state"] == "STARTED"
from refresh_anomaly_board import filter_publication_eligible_markets, latest_synchronized_market_rows
from coverage_monitor import check, runner_status

NOW = pd.Timestamp("2026-09-05T18:00:00Z")
KICK = "2026-09-06T02:00:00Z"


@pytest.mark.parametrize("favorite,price,opponent,opponent_price", [
    ("South Carolina", "-100000", "Kent State", "+5000"),
    ("Utah", "-100000", "Idaho", "+5000"),
    ("Delaware", "-50000", "Merrimack", "+4000"),
    ("Iowa", "-100000", "Northern Illinois", "+5000"),
])
def test_exact_extreme_moneyline_patterns_preserve_both_sides(favorite, price, opponent, opponent_price):
    rows = []
    for side, odds in [(favorite, price), (opponent, opponent_price)]:
        market = infer_market_type(side, f"{side} @ {odds}")
        assert market == "MONEYLINE"
        rows.append(dict(sport="ncaaf", game_id="1", market_display=market, side=side,
                         side_key=normalize_side_key("ncaaf", market, side), timestamp=NOW))
    assert len(latest_synchronized_market_rows(pd.DataFrame(rows))) == 2
    assert latest_synchronized_market_rows(pd.DataFrame(rows[:1])).empty


def test_mlb_snapshot_validates_only_the_source_kickoff_dates(monkeypatch):
    captured = {}
    def kickoff_map(sport, games, dates, expected_kickoffs=None):
        captured.update(sport=sport, games=games, dates=dates, expected_kickoffs=expected_kickoffs)
        return {}
    monkeypatch.setattr("main.get_espn_kickoff_map", kickoff_map)
    rows = [dict(game="NY Yankees @ BOS Red Sox", game_id="1", side=side,
                 current=f"{side} @ {odds}", dk_start_iso="2026-09-19T00:10:00Z",
                 _source_league_verified=True)
            for side, odds in (("NY Yankees", "-120"), ("BOS Red Sox", "+105"))]
    validate_snapshot_rows(rows, "mlb")
    assert captured["sport"] == "mlb"
    assert captured["dates"] == ["20260917", "20260918", "20260919"]
    assert captured["expected_kickoffs"] == {"NY Yankees @ BOS Red Sox": "2026-09-19T00:10:00+00:00"}


@pytest.mark.parametrize("odds", ["0", "-99", "+99999999999", "-100000oops", "-100000.1"])
def test_extreme_price_fix_does_not_accept_malformed_odds(odds):
    assert infer_market_type("Utah", f"Utah @ {odds}") == ""


@pytest.mark.parametrize("variant", ["Hawaii", "Hawai'i", "Hawai‘i", "Hawaiʻi", "HAW", "Hawaii Rainbow Warriors"])
def test_hawaii_variants_have_one_identity(variant):
    assert team_identity(variant, "ncaaf") == ("hawaii", "IDENTIFIED")


@pytest.mark.parametrize("left,right,sport", [
    ("Nevada-Las Vegas", "UNLV Rebels", "ncaaf"),
    ("Ohio St.", "Ohio State", "ncaaf"),
    ("LSU", "Louisiana State", "ncaaf"),
    ("UConn", "Connecticut", "ncaaf"),
    ("W. Mich", "Western Michigan", "ncaaf"),
    ("N. Illinois", "Northern Illinois", "ncaaf"),
    ("Miami (FL)", "Miami Hurricanes", "ncaaf"),
    ("Miami (OH)", "Miami RedHawks", "ncaaf"),
    ("USC", "USC Trojans", "ncaaf"),
    ("USC", "Southern California", "ncaaf"),
    ("KC Chiefs", "Kansas City Chiefs", "nfl"),
    ("LV Raiders", "Las Vegas Raiders", "nfl"),
    ("NY Jets", "New York Jets", "nfl"),
    ("CHI Cubs", "Chicago Cubs", "mlb"),
    ("CHI White Sox", "Chicago White Sox", "mlb"),
])
def test_explicit_aliases(left, right, sport):
    assert team_identity(left, sport) == team_identity(right, sport)


@pytest.mark.parametrize("a,b", [("Miami (FL)", "Miami (OH)"), ("Nevada", "UNLV"),
                                   ("Northern Illinois", "Southern Illinois"), ("North Carolina", "North Carolina State"),
                                   ("Michigan", "Michigan State")])
def test_distinct_schools_never_merge(a, b):
    assert team_identity(a, "ncaaf")[0] != team_identity(b, "ncaaf")[0]


def test_usc_is_southern_california_and_never_south_carolina():
    assert team_identity("USC", "ncaaf") == ("southern california", "IDENTIFIED")
    assert team_identity("USC Trojans", "ncaaf") == ("southern california", "IDENTIFIED")
    assert team_identity("South Carolina", "ncaaf") == ("south carolina", "IDENTIFIED")
    assert team_identity("USC", "ncaaf")[0] != team_identity("South Carolina", "ncaaf")[0]


def test_oregon_usc_matches_espn_southern_california_event():
    game = "Oregon @ USC"
    usc_event = dict(id="34226058", date=KICK, competitions=[dict(competitors=[
        dict(homeAway="away", team=dict(
            displayName="Oregon Ducks", shortDisplayName="Oregon", location="Oregon", abbreviation="ORE")),
        dict(homeAway="home", team=dict(
            displayName="USC Trojans", shortDisplayName="USC", location="USC", abbreviation="USC")),
    ])])
    result = match_games(
        [game],
        [usc_event],
        "ncaaf",
    )

    assert game_identity(game, "ncaaf") == (("oregon", "southern california"), "IDENTIFIED")
    assert result[game] == KICK
    assert result.states[game] == "ESPN_MATCHED"


def event(eid="1", away="UNLV Rebels", home="Hawai‘i Rainbow Warriors"):
    return dict(id=eid, date=KICK, competitions=[dict(competitors=[
        dict(homeAway="away", team=dict(displayName=away, shortDisplayName=away)),
        dict(homeAway="home", team=dict(displayName=home, shortDisplayName=home))])])


def test_exact_name_matching_and_ambiguity_have_explicit_states():
    games = ["Nevada Las Vegas @ Hawaii", "Nevada @ Hawaii", "Miami @ Hawaii"]
    result = match_games(games, [event()], "ncaaf")
    assert result[games[0]] == KICK
    assert result.states[games[1]] == "ESPN_UNMATCHED"
    assert result.states[games[2]] == "AMBIGUOUS_TEAM_IDENTITY"
    collision = match_games(games[:1], [event("1"), event("2")], "ncaaf")
    assert collision.states[games[0]] == "ESPN_AMBIGUOUS"
    assert not collision[games[0]]


def test_repeated_mlb_series_is_disambiguated_by_kickoff():
    game = "NY Yankees @ BOS Red Sox"
    first = event("one", away="NY Yankees", home="BOS Red Sox")
    second = event("two", away="NY Yankees", home="BOS Red Sox")
    first["date"] = "2026-09-18T23:10:00Z"
    second["date"] = "2026-09-19T23:10:00Z"

    result = match_games(
        [game],
        [first, second],
        "mlb",
        expected_kickoffs={game: "2026-09-19T23:10:00Z"},
    )

    assert result[game] == "2026-09-19T23:10:00Z"
    assert result.states[game] == "ESPN_MATCHED"


def test_shared_tokens_cannot_match_the_wrong_directional_school():
    result = match_games(["Northern Illinois @ Ohio State"],
                         [event(away="Southern Illinois", home="Ohio State")], "ncaaf")
    assert result.states["Northern Illinois @ Ohio State"] == "ESPN_UNMATCHED"


def dk_rows(game="UNLV @ Hawaii"):
    return [dict(sport="ncaaf", game_id="123", game=game, side=f"{side} 50.5",
                 current=f"{side} 50.5 @ -110", bets_pct=50, money_pct=50,
                 dk_start_iso=KICK, _source_league_verified=True) for side in ["Over", "Under"]]


def test_espn_outage_retains_valid_dk_but_ambiguous_names_are_quarantined(monkeypatch):
    monkeypatch.setattr("main.get_espn_kickoff_map", lambda *args: {})
    valid = dk_rows()
    accepted, _ = validate_snapshot_rows(valid, "ncaaf")
    assert len(accepted) == 2
    assert all(r["_validation_state"] == "ESPN_UNMATCHED" for r in accepted)
    ambiguous = dk_rows("Miami @ Hawaii")
    accepted, _ = validate_snapshot_rows(ambiguous, "ncaaf")
    assert not accepted
    assert all(r["_capture_exclusion_reason"] == "AMBIGUOUS_TEAM_IDENTITY" for r in ambiguous)
    invalid = dk_rows(); invalid[0]["game_id"] = ""
    assert len(validate_snapshot_rows(invalid, "ncaaf")[0]) == 1
    assert invalid[0]["_capture_exclusion_reason"] == "UNRESOLVED_EVENT_IDENTITY"


def test_espn_match_accepts_rows_when_provider_league_form_is_missing(monkeypatch):
    rows = dk_rows()
    for row in rows:
        row["_source_league_verified"] = False
    monkeypatch.setattr(
        "main.get_espn_kickoff_map",
        lambda sport, games: {game: KICK for game in games},
    )

    accepted, note = validate_snapshot_rows(rows, "ncaaf")

    assert _retain_validated_snapshot_rows(rows, accepted) == rows
    assert "accepted 2" in note
    assert all(not row["_capture_exclusion_reason"] for row in rows)


def test_snapshot_command_fails_when_every_discovered_row_is_rejected(monkeypatch):
    import main

    rows = dk_rows()
    monkeypatch.setattr(main, "get_splits", lambda *args, **kwargs: {"records": rows})
    monkeypatch.setattr(main, "validate_snapshot_rows", lambda raw, sport: ([], "all rejected"))

    class Coverage:
        def validation(self, raw):
            assert raw == rows

    with pytest.raises(RuntimeError, match="rejected ncaaf snapshot"):
        main._cmd_snapshot(SimpleNamespace(sport="ncaaf", debug=False), Coverage())


def header(gid="123", when="9/5, 10:00PM"):
    return f'''<select name="tb_eg"><option selected value="NCAA Football">CFB</option></select>
    <div class="tb-se"><div class="tb-se-title"><a href="/event/{gid}">UNLV @ Hawai'i</a><span>{when}</span></div>
    <div class="tb-se-head"><div>Total</div><div>Odds</div></div></div>'''


def test_every_raw_in_window_market_is_published_or_explicitly_excluded(tmp_path):
    scrape = ScrapeCoverage(tmp_path, "ncaaf")
    scrape.page(1, "https://example.test/dk", header())
    scrape.page(2, "https://example.test/dk?page=2", header("future", "9/20, 10:00PM"))
    rows = dk_rows()
    scrape.validation(rows)
    scrape.finish("COMPLETE")
    publication = PublicationCoverage(tmp_path, NOW)
    publication.reasons[("ncaaf", "123", "TOTAL")] = "INSUFFICIENT_HISTORY"
    board_path = tmp_path / "anomaly_board.csv"
    board_path.write_text("sport,game_id,market_display\n")
    summary = publication.publish(pd.DataFrame(), board_path, filter_publication_eligible_markets)
    assert summary["sports"]["ncaaf"]["eligible_in_window"] == 1
    assert summary["sports"]["ncaaf"]["excluded_by_reason"] == {"INSUFFICIENT_HISTORY": 1}
    assert summary["sports"]["ncaaf"]["outside_publication_window"] == 1
    # A later valid capture can publish the same discovered identity without
    # either weakening history or expanding the future-game horizon.
    later = PublicationCoverage(tmp_path, NOW)
    board = pd.DataFrame([dict(sport="ncaaf", game_id="123", market_display="TOTAL")])
    later.gate_ready = keys(board)
    board.to_csv(board_path, index=False)
    summary = later.publish(board, board_path, filter_publication_eligible_markets)
    assert summary["sports"]["ncaaf"]["published"] == 1
    assert summary["sports"]["ncaaf"]["excluded_by_reason"] == {}
    assert len(CoverageStore(tmp_path).inventory()) == 2


def test_stale_discovery_remains_durable_and_is_not_published(tmp_path):
    scrape = ScrapeCoverage(tmp_path, "ncaaf")
    scrape.page(1, "https://example.test/dk", header())
    scrape.validation(dk_rows()); scrape.finish("COMPLETE")
    publication = PublicationCoverage(tmp_path, NOW)
    key = ("ncaaf", "123", "TOTAL")
    publication.last_captures[key] = "2026-09-05T17:40:00Z"
    publication.reasons[key] = "STALE_CAPTURE"
    path = tmp_path / "anomaly_board.csv"; path.write_text("sport,game_id,market_display\n")
    summary = publication.publish(pd.DataFrame(), path, filter_publication_eligible_markets)
    assert summary["sports"]["ncaaf"]["excluded_by_reason"] == {"STALE_CAPTURE": 1}
    stored = CoverageStore(tmp_path).inventory()[0]
    assert stored["capture_age_minutes"] == 20
    assert stored["state"] == "STALE_CAPTURE"
    assert not stored["published"]


def test_grouped_market_headings_refresh_kickoff_without_split_parser(tmp_path):
    from dk_discovery import inventory_html

    html = '''<select name="tb_eg"><option selected>NCAA Basketball</option></select>
    <div class="tb-se"><div class="tb-se-title"><a href="/event/35095954">Tennessee @ Louisville</a>
    <span>Fri 11/27 · 9:00 PM ET</span></div><div class="tb-se-head"><div>Selection</div><div>Odds</div></div>
    <div class="tb-market-wrap"><div><div>Moneyline</div></div><div><div>Spread</div></div>
    <div><div>Total</div></div></div></div>'''
    now = pd.Timestamp("2026-11-28T00:04:27Z")
    publication = PublicationCoverage(tmp_path, now)
    board = inventory_html(html, "ncaab", now)
    assert set(board.dk_start_iso) == {"2026-11-28T02:00:00+00:00"}
    assert set(board.market_display) == {"MONEYLINE", "SPREAD", "TOTAL"}
    for market in ("SPREAD", "TOTAL"):
        publication.store.update([dict(sport="ncaab", game_id="35095954", market_display=market,
                                       dk_start_iso="2026-11-27T17:00:00Z")], publication.run_id, "CAPTURED")
    publication.store.update(board.to_dict("records"), publication.run_id, "DISCOVERED")
    publication.gate_ready = keys(board)
    path = tmp_path / "anomaly_board.csv"
    board.to_csv(path, index=False)
    result = publication.publish(board, path, filter_publication_eligible_markets)
    assert result["publication_conflicts"] == 0
    assert result["sports"]["ALL"]["published"] == 3


def test_football_source_absence_needs_two_complete_inventory_runs(tmp_path):
    publication = PublicationCoverage(tmp_path, NOW)
    key = ("ncaaf", "123", "TOTAL")
    market = dict(zip(("sport", "game_id", "market_display"), key)) | {
        "dk_start_iso": KICK, "identity_verified": True, "last_discovered_at": "2026-09-05T17:30:00Z",
    }
    publication.store.update([market], publication.run_id, "DISCOVERED")
    publication.last_captures[key] = "2026-09-05T17:35:00Z"
    publication.reasons[key] = "STALE_CAPTURE"
    path = tmp_path / "anomaly_board.csv"
    path.write_text("sport,game_id,market_display\n")
    earlier = publication.store.begin("SCRAPE", "ncaaf", "2026-09-05T17:42:00Z")
    recent = publication.store.begin("SCRAPE", "ncaaf", "2026-09-05T17:52:00Z")
    with publication.store.connect() as db:
        db.executemany("UPDATE runs SET state=?, finished_at=?, detail=? WHERE run_id=?", (
            ("COMPLETE", "2026-09-05T17:44:00Z", "market_inventory_v2", earlier),
            ("PAGINATION_INCOMPLETE", "2026-09-05T17:54:00Z", "", recent),
        ))
    def exclusions():
        report = publication.publish(pd.DataFrame(), path, filter_publication_eligible_markets)
        return report["sports"]["ncaaf"]["excluded_by_reason"]

    assert exclusions() == {"STALE_CAPTURE": 1}
    with publication.store.connect() as db:
        db.execute("UPDATE runs SET state='COMPLETE', detail='market_inventory_v2' WHERE run_id=?", (recent,))
    assert exclusions() == {"SOURCE_MARKET_NOT_LISTED": 1}
    row = publication.store.inventory()[0]
    assert not row["published"] and set(row["source_absence_runs"].split(",")) == {earlier, recent}
    publication.store.update([market | {"last_discovered_at": "2026-09-05T17:53:00Z"}], recent, "DISCOVERED")
    assert exclusions() == {"STALE_CAPTURE": 1}


def test_unparsed_raw_headers_and_interrupted_scrapes_survive(tmp_path):
    scrape = ScrapeCoverage(tmp_path, "ncaaf")
    scrape.page(1, "https://example.test/dk", header())
    inventory = CoverageStore(tmp_path).inventory()
    assert inventory[0]["capture_exclusion_reason"] == "RAW_MARKET_PARSE_FAILED"
    with scrape.store.connect() as db:
        assert db.execute("SELECT state FROM runs").fetchone()[0] == "RUNNING"
        assert db.execute("SELECT count(*) FROM pages").fetchone()[0] == 1


def test_monitor_missing_evidence_is_not_success(tmp_path):
    result, healthy = check(tmp_path)
    assert not healthy
    assert result["issues"] == ["COVERAGE_EVIDENCE_UNAVAILABLE"]


def test_monitor_flags_empty_regular_season_football_source(tmp_path):
    scrape = ScrapeCoverage(tmp_path, "ncaaf")
    scrape.finish("EMPTY_COMPLETE")
    board_path = tmp_path / "anomaly_board.csv"
    board_path.write_text("sport,game_id,market_display\n")
    PublicationCoverage(tmp_path, NOW).publish(pd.DataFrame(), board_path, filter_publication_eligible_markets)
    result, healthy = check(tmp_path, now=NOW.to_pydatetime())
    assert not healthy
    assert "ncaaf:SOURCE_EMPTY" in result["issues"]


def test_actual_publication_pipeline_accounts_for_all_in_window_markets(tmp_path, monkeypatch):
    import refresh_anomaly_board as refresh
    monkeypatch.setattr(refresh, "DATA", tmp_path)
    monkeypatch.setattr(refresh, "update_action_ledger", lambda *args: 0)
    monkeypatch.setattr(refresh, "apply_recorded_signals", lambda frame, *args: frame)
    monkeypatch.setattr(refresh, "rebuild_action_results", lambda *args: 0)
    records = []
    for gid, times, kick in [
        ("ready", ["17:55:00", "17:59:00"], KICK),
        ("stale", ["17:35:00", "17:40:00"], KICK),
        ("new", ["17:59:00"], KICK),
        ("future", ["17:55:00", "17:59:00"], "2026-09-20T02:00:00Z"),
    ]:
        for time in times:
            for row in dk_rows():
                records.append({**row, "game_id": gid, "timestamp": f"2026-09-05T{time}Z",
                                "current_line": row["current"], "open_line": row["current"], "dk_start_iso": kick})
    pd.DataFrame(records).to_csv(tmp_path / "snapshots.csv", index=False)
    coverage = PublicationCoverage(tmp_path, NOW)
    refresh._refresh(coverage)
    board = pd.read_csv(tmp_path / "anomaly_board.csv")
    assert set(board.game_id) == {"ready"}
    summary = json.loads((tmp_path / "publication_coverage.json").read_text())
    stats = summary["sports"]["ncaaf"]
    assert stats["eligible_in_window"] == 3
    assert stats["published"] == 1
    assert stats["excluded_by_reason"] == {"INSUFFICIENT_HISTORY": 1, "STALE_CAPTURE": 1}
    assert stats["outside_publication_window"] == 1
    assert summary["unexplained_gaps"] == 0
    # Version mismatch is detected independently of the source census warning.
    (tmp_path / "anomaly_board.csv").write_text("changed")
    result, healthy = check(tmp_path, now=NOW.to_pydatetime())
    assert not healthy and "COVERAGE_EXPORT_VERSION_MISMATCH" in result["issues"]


def test_empty_first_run_still_accounts_for_raw_discoveries(tmp_path, monkeypatch):
    import refresh_anomaly_board as refresh
    scrape = ScrapeCoverage(tmp_path, "ncaaf")
    scrape.page(1, "https://example.test/dk", header())
    monkeypatch.setattr(refresh, "DATA", tmp_path)
    monkeypatch.setattr(refresh, "update_action_ledger", lambda *args: 0)
    monkeypatch.setattr(refresh, "apply_recorded_signals", lambda frame, *args: frame)
    monkeypatch.setattr(refresh, "rebuild_action_results", lambda *args: 0)
    refresh._refresh(PublicationCoverage(tmp_path, NOW))
    summary = json.loads((tmp_path / "publication_coverage.json").read_text())
    assert summary["sports"]["ncaaf"]["excluded_by_reason"] == {"RAW_MARKET_PARSE_FAILED": 1}
    assert json.loads((tmp_path / "freshness.json").read_text())["board_market_count"] == 0


def test_scraper_preserves_discovery_when_split_parsing_produces_no_rows(tmp_path, monkeypatch):
    import dk_headless
    monkeypatch.setattr(dk_headless, "fetch_server_rendered_html", lambda *args: header())
    monkeypatch.setattr(dk_headless, "fetch_rendered_html", lambda *args, **kwargs: header())
    observer = ScrapeCoverage(tmp_path, "ncaaf")
    result = dk_headless.get_splits("https://example.test/dk", "ncaaf", coverage=observer)
    assert not result["records"]
    assert len(CoverageStore(tmp_path).inventory()) == 1
    with observer.store.connect() as db:
        assert db.execute("SELECT state FROM runs WHERE kind='SCRAPE'").fetchone()[0] == "RAW_MARKET_PARSE_FAILED"


@pytest.mark.parametrize("kickoff,inside", [("2026-11-09T04:59:59Z", True), ("2026-11-09T05:00:00Z", False)])
def test_dst_fix_does_not_publish_a_ninth_local_date(kickoff, inside):
    probe = pd.DataFrame([dict(sport="ncaaf", dk_start_iso=kickoff)])
    assert bool(len(filter_publication_eligible_markets(probe, now="2026-11-01T12:00:00-05:00"))) == inside


def test_wrong_side_identity_is_quarantined_without_deleting_valid_other_markets(monkeypatch):
    monkeypatch.setattr("main.get_espn_kickoff_map", lambda *args: {})
    valid = dk_rows()
    bad = dict(valid[0], side="Nevada", current="Nevada @ -150")
    accepted, _ = validate_snapshot_rows([*valid, bad], "ncaaf")
    assert accepted == valid
    assert bad["_capture_exclusion_reason"] == "SIDE_IDENTITY_MISMATCH"


def test_monitor_can_certify_a_fresh_complete_consistent_run(tmp_path):
    store = CoverageStore(tmp_path)
    # A timed-out historical run is recovered once a newer run in the same
    # stream completes; it must not poison health forever.
    store.begin("PUBLICATION", now=(NOW - pd.Timedelta(hours=1)).isoformat())
    for sport in ["mlb", "nfl", "ncaaf", "ufc"]:
        run_id = store.begin("SCRAPE", sport, now=NOW.isoformat())
        store.finish(run_id, "COMPLETE")
    store.update([dict(sport="ncaaf", game_id="123", market_display="TOTAL", game="UNLV @ Hawaii",
                       dk_start_iso=KICK, discovery_basis="RAW_DK_HEADER", league_identified=True,
                       capture_exclusion_reason="")], run_id, "CAPTURED")
    publication = PublicationCoverage(tmp_path, NOW)
    board = pd.DataFrame([dict(sport="ncaaf", game_id="123", market_display="TOTAL")])
    path = tmp_path / "anomaly_board.csv"; board.to_csv(path, index=False)
    publication.gate_ready = keys(board)
    publication.publish(board, path, filter_publication_eligible_markets)
    result, healthy = check(tmp_path, now=NOW.to_pydatetime())
    assert healthy, result["issues"]
    (tmp_path / "freshness.json").write_text('{"board_source_state":"PARTIAL_RETAINED"}')
    result, healthy = check(tmp_path, now=NOW.to_pydatetime())
    assert healthy
    assert "RETAINED_SOURCE_MARKETS" in result["issues"]
    assert result["warnings"] == ["RETAINED_SOURCE_MARKETS"]
    assert runner_status(result, healthy) == 0

    coverage_path = tmp_path / "publication_coverage.json"
    coverage = json.loads(coverage_path.read_text())
    football = coverage["sports"]["ncaaf"]
    football["eligible_in_window"] += 2
    football["excluded_by_reason"].update(STALE_CAPTURE=1, CAPTURE_UNAVAILABLE=1)
    coverage_path.write_text(json.dumps(coverage))
    result, healthy = check(tmp_path, now=NOW.to_pydatetime())
    assert not healthy
    assert {"ncaaf:STALE_IN_WINDOW_MARKETS", "ncaaf:UNAVAILABLE_IN_WINDOW_MARKETS"} <= set(result["issues"])
    assert runner_status(result, healthy) == 2

    path.write_text("unexpected contents")
    result, healthy = check(tmp_path, now=NOW.to_pydatetime())
    assert "COVERAGE_EXPORT_VERSION_MISMATCH" in result["issues"]
    assert runner_status(result, healthy) == 1


def test_unchanged_publication_does_not_duplicate_historical_state_transitions(tmp_path):
    store = CoverageStore(tmp_path)
    row = dict(sport="ncaaf", game_id="123", market_display="TOTAL", state="STALE_CAPTURE",
               published=False, publication_eligible=False, in_window_scope=True)
    store.update([row], "first", "PUBLICATION_ACCOUNTED")
    store.update([{**row, "as_of": "later"}], "second", "PUBLICATION_ACCOUNTED")
    store.update([{**row, "state": "PUBLISHED", "published": True}], "third", "PUBLICATION_ACCOUNTED")
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM transitions").fetchone()[0] == 2


def test_unchanged_scrape_does_not_duplicate_historical_state_transitions(tmp_path):
    store = CoverageStore(tmp_path)
    row = dict(sport="nfl", game_id="123", market_display="SPREAD", state="DISCOVERED",
               validation_state="NOT_VALIDATED", capture_exclusion_reason="RAW_MARKET_PARSE_FAILED")
    store.update([row], "first", "DISCOVERED")
    store.update([{**row, "last_discovered_at": "later", "discovery_run_id": "second"}], "second", "DISCOVERED")
    store.update([{**row, "validation_state": "VALIDATED", "capture_exclusion_reason": ""}], "second", "VALIDATED")
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM transitions").fetchone()[0] == 2


def test_repeated_scrape_phases_only_keep_actual_changes(tmp_path):
    store = CoverageStore(tmp_path)
    row = dict(sport="nfl", game_id="123", market_display="SPREAD", validation_state="NOT_VALIDATED",
               capture_exclusion_reason="RAW_MARKET_PARSE_FAILED", identity_verified=True)
    good = dict(row, validation_state="VALIDATED", capture_exclusion_reason="")
    for capture in ("first", "second", "third"):
        store.update([dict(row, discovery_run_id=capture)], capture, "DISCOVERED")
        store.update([good], capture, "VALIDATED")
    assert store.inventory()[0]["validation_state"] == "VALIDATED"
    store.update([row], "changed", "DISCOVERED")
    store.update([dict(row, validation_state="REJECTED")], "changed", "VALIDATED")
    with store.connect() as db:
        assert db.execute("SELECT run_id,state FROM transitions ORDER BY rowid").fetchall() == [
            ("first", "DISCOVERED"), ("first", "VALIDATED"), ("changed", "VALIDATED"),
        ]
