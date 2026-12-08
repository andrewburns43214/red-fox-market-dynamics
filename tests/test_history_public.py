import csv
import gzip
from datetime import datetime, timedelta, timezone
import json

from history_blocks import merge
from history_comparisons import aligned_game, cross_evidence, features, rebuild, recorded_split_context
from history_monitor import GIB, forecast
from history_public import History, build, decision_window, distance, line_price, query_features, usable_sides
from history_store import connect, store_outcome, utc


def side(name, price=-110, line=3):
    return {"side": name, "line": line, "price": price, "open_line": 4,
            "open_price": -110, "tickets": 25, "money": 20, "line_toward": 1,
            "price_toward_implied": 0}


def test_nearest_scores_market_evidence_not_results_and_limits_market_types():
    query = side("home")
    closer = side("away") | {"result": "loss"}
    wider = side("away") | {"tickets": 41, "money": 35, "result": "win"}
    assert distance(query, closer, "nfl", "SPREAD")[0] < distance(query, wider, "nfl", "SPREAD")[0]
    assert distance(query, closer | {"result": "win"}, "nfl", "SPREAD") == distance(query, closer, "nfl", "SPREAD")
    assert distance(side("over"), side("under"), "mlb", "TOTAL") is None
    assert line_price("+6 (-110)", "SPREAD") == (6, -110)
    assert line_price("O 8.5 (+111)", "TOTAL") == (8.5, 111)
    assert line_price("-155", "MONEYLINE") == (None, -155)
    assert decision_window(32) == 30 and decision_window(7000) is None
    assert decision_window(571.6) == 600 and decision_window(1000) == 960


def test_observed_trajectory_preserves_verified_turn_quotes():
    for market, name, quotes, opening, expected in (
        ("SPREAD", "away", [(4.5, -110), (2.5, -119), (3.5, -112)], (4.5, -110), (2.5, -119)),
        ("TOTAL", "over", [(154, -110), (157, -102), (155, -114)], (154, -110), (157, -102)),
        ("MONEYLINE", "away", [(None, 154), (None, 125), (None, 139)], (None, 154), (None, 125)),
    ):
        history = [side(name, price, line) | {"captured_at": f"2026-11-27T15:{i}0:00+00:00",
                                             "open_line": opening[0], "open_price": opening[1]}
                   for i, (line, price) in enumerate(quotes)]
        value = features(history, history[-1], market)
        assert value["trajectory"] == "retraced"
        assert value["path_turns"] == [{"line": expected[0], "price": expected[1],
                                         "captured_at": history[1]["captured_at"]}]
        assert features([history[0], history[0]], history[0], market)["path_turns"] == []


def test_manifest_availability_depends_on_usable_grade_and_side(tmp_path):
    capped = {"tickets": 0, "money": 0, "context": {"data_badge": "Split Risk"}}
    sides = [
        {"comparison": {"closest": {"graded": 0}, "broader": {"graded": 1, "roi": -100}}},
        {"comparison": {"closest": {"graded": 0, "matched": 12}}, **capped},
    ]
    assert usable_sides({"markets": {"MONEYLINE": {"sides": sides}}}, ("MONEYLINE",)) == {"MONEYLINE": [True, False]}
    with connect(tmp_path) as db:
        report = History(db).comparison(capped, "nhl", "event", "TOTAL", {"window": 600, "observed": "2026-11-27"})
        assert "capped" in report["reason"]


def test_joint_matching_uses_aligned_secondary_quotes_and_distinguishes_no_data():
    at = utc("2026-11-27T19:30:00Z")
    prior = utc("2026-11-27T19:20:00Z")
    stale = utc("2026-11-27T18:59:00Z")
    later = utc("2026-11-27T19:31:00Z")
    start = utc("2026-11-27T20:00:00Z")

    def pair(clock, market, current, line):
        return tuple(side(name, price, line * sign if line else None) | {
            "captured_at": clock, "scheduled_at": start, "open_line": None if market == "MONEYLINE" else
            (45 if market == "TOTAL" else line * sign + sign), "open_price": opening,
        } for name, price, sign, opening in current)

    names = (("a", 120, 1, 145), ("b", -140, -1, -170))
    tape = {
        "MONEYLINE": [(stale, pair(stale, "MONEYLINE", names, None)), (prior, pair(prior, "MONEYLINE", names, None)),
                      (later, pair(later, "MONEYLINE", (("a", 160, 1, 145), ("b", -190, -1, -170)), None))],
        "TOTAL": [(prior, pair(prior, "TOTAL", (("over", -110, 1, -110), ("under", -110, 1, -110)), 47))],
    }
    base = side("a") | {"stance": "toward", "trajectory": "retraced"}
    q = dict(base)
    aligned_game(tape, {m: [obs for obs, _ in rows] for m, rows in tape.items()}, "SPREAD", at, start, [q])
    assert set(q["game_context"]) == {"MONEYLINE", "TOTAL"}
    assert q["game_context"]["MONEYLINE"]["price"] == 120
    peer = q["game_context"]["MONEYLINE"]
    disagree = q | {"game_context": q["game_context"] | {
        "MONEYLINE": peer | {"stance": "against", "trajectory": "against",
                            "sustained_toward": False, "price_toward_implied": -.06}}}
    assert distance(q, q, "nfl", "SPREAD")[0] < distance(q, disagree, "nfl", "SPREAD")[0]
    assert not distance(q, disagree, "nfl", "SPREAD")[1]
    assert distance(q, base, "nfl", "SPREAD")[1]
    total = side("over") | {"stance": "toward"}
    aligned_game(tape, {m: [obs for obs, _ in rows] for m, rows in tape.items()}, "TOTAL", at, start, [total])
    assert total["context_reference"] == "b"
    assert total["game_context"]["MONEYLINE"]["side"] == "b"
    capped = side("a") | {"tickets": 100, "money": 0, "captured_at": stale}
    latest = side("a") | {"captured_at": prior}
    vector = features([capped, latest], latest, "SPREAD")
    assert vector["opening_money"] is None and vector["opening_tickets"] is None


def test_report_uses_individual_prices_asof_results_and_unique_fixtures(tmp_path):
    with connect(tmp_path) as db:
        ranked = []
        for event, scores, price, provider, observed in (
            ("one", (14, 10), 150, "1", "2026-10-20T00:00:00Z"),
            ("duplicate", (14, 10), -110, "1", "2026-10-20T00:00:00Z"),
            ("two", (20, 7), -150, "2", "2026-10-20T00:00:00Z"),
            ("three", (17, 20), -100, "3", "2026-10-20T00:00:00Z"),
            ("future", (14, 10), -110, "4", "2026-12-30T00:00:00Z"),
        ):
            game = f"Away {event} @ Home {event}"
            store_outcome(db, "nfl", event, "verified", "verified",
                          {"provider_event_id": provider, "observed_at": observed,
                           "matchup": game, "score_away": scores[0], "score_home": scores[1]})
            ranked.append((0, event, {"sport": "nfl", "matchup": game, "scheduled_at": "2026-10-19T00:00:00Z",
                                    "entry_at": "2026-10-18T23:30:00Z"}, side(f"away {event}", price, -3),
                           True, (("Ticket share", 0, 1),)))
        # Give the first side a win, the second a loss, and the third a push at its recorded line.
        ranked[2][3]["line"] = -15
        ranked[3][3]["line"] = 3
        result = History(db).report(ranked, "SPREAD", utc("2026-11-27T00:00:00Z"))
        assert (result["matched"], result["graded"], result["win"], result["loss"], result["push"]) == (4, 3, 1, 1, 1)
        assert result["unresolved"] == 1 and result["units"] == .5 and result["roi"] == 16.67
        assert result["odds"] == 106
        assert [example["grade"] for example in result["examples"]] == ["win", "loss", "push"]


def board_row(now):
    observed = utc(now - timedelta(minutes=4))
    sides = [{"flagged_side": name, "source_latest_at": observed, "open_line": opening,
              "current_line": current, "bets_pct": pct, "money_pct": pct, "data_badge": "Clean"}
             for name, opening, current, pct in (
                 ("NY Giants -6", "-6.5 (-110)", "-6 (-115)", 80),
                 ("IND Colts +6", "+6.5 (-110)", "+6 (-105)", 20),
             )]
    return {"sport": "nfl", "game_id": "test", "game": "NY Giants @ IND Colts", "market_display": "SPREAD",
            "source_latest_at": observed, "kickoff_iso": utc(now + timedelta(minutes=26)),
            "market_sides": json.dumps(sides), "red_fox_favorite": "true", "favorite_side": "IND Colts +6"}


def write_csv(path, row):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)


def test_board_side_identity_and_frozen_context_does_not_recompute(tmp_path):
    now = datetime(2026, 11, 27, 20, tzinfo=timezone.utc)
    data = tmp_path / "data"
    data.mkdir()
    output = tmp_path / "public"
    row = board_row(now)
    with connect(tmp_path / "db") as db:
        setup = query_features(db, {"SPREAD": row}, row, False, now)
        assert [value["name"] for value in setup["sides"]] == ["NY Giants", "IND Colts"]
        assert [value["favorite"] for value in setup["sides"]] == [False, True]
        assert setup["sides"][1]["opening_money"] is None
        write_csv(data / "anomaly_board.csv", row)
        assert build(db, tmp_path, output, tmp_path / "disabled", now)["games"] == 1
        game = output / "nfl--test.json"
        write_csv(data / "live_recent.csv", row | {"frozen_at_utc": row["kickoff_iso"]})
        first = now + timedelta(minutes=45)
        assert build(db, tmp_path, output, tmp_path / "disabled", first)["frozen"] == 1
        frozen = game.read_bytes()
        new = row | {"favorite_side": "", "frozen_at_utc": row["kickoff_iso"]}
        write_csv(data / "live_recent.csv", new)
        assert build(db, tmp_path, output, tmp_path / "disabled", first + timedelta(hours=2))["frozen"] == 0
        assert game.read_bytes() == frozen


def test_frozen_one_side_requires_the_exact_paired_archived_quote(tmp_path):
    now = datetime(2026, 11, 27, 20, tzinfo=timezone.utc)
    row = board_row(now)
    shown = json.loads(row["market_sides"])[1:]
    row["market_sides"] = json.dumps(shown)
    capture, schedule = row["source_latest_at"], row["kickoff_iso"]
    with connect(tmp_path) as db:
        assert query_features(db, {}, row, True, now) is None
        merge(db, [("nfl", "test", "SPREAD", capture, side, schedule, line, price, opener, -110, split, split, "{}")
                   for side, line, price, opener, split in (
                           ("ny giants", -6, -115, -6.5, 80), ("indianapolis colts", 6, -105, 6.5, 20))])
        setup = query_features(db, {}, row, True, now)
        assert [(item["name"], item["price"]) for item in setup["sides"]] == [
            ("NY Giants", -115), ("IND Colts", -105)]
        legacy = board_row(now)
        old_sides = [dict(item, source_latest_at=None) for item in json.loads(legacy["market_sides"])]
        old_sides[0]["current_line"], old_sides[1]["current_line"] = "NY Giants -6 @ -115", "IND Colts +6 @ -105"
        old_sides[0]["open_line"], old_sides[1]["open_line"] = "NY Giants -6.5 @ -110", "IND Colts +6.5 @ -110"
        legacy.update(source_latest_at="", market_sides=json.dumps(old_sides), frozen_at_utc=schedule)
        assert query_features(db, {}, legacy, True, now)["observed"] == capture
        old_sides[1]["money_pct"] = 21
        assert query_features(db, {}, legacy | {"market_sides": json.dumps(old_sides)}, True, now) is None
        shown[0]["current_line"] = "+6 (-107)"
        assert query_features(db, {}, row | {"market_sides": json.dumps(shown)}, True, now) is None


def test_split_audit_context_is_exact_side_and_point_in_time(tmp_path):
    with connect(tmp_path) as db:
        before = utc("2026-11-27T19:30:00Z")
        for known, category in (("19:25", "ticket_only"), ("19:35", "both")):
            stamp = utc("2026-11-27T" + known + ":00Z")
            document = {"review_state": "cleared", "decision_evidence": json.dumps({
                "split_breach": category, "phase": "reinstatement", "selected_side": "IND Colts +6",
                "source_observed_at": stamp,
            })}
            db.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?)",
                       ("nfl", "test", "SPREAD", stamp, "red_fox_favorite_review", stamp, json.dumps(document)))
        assert recorded_split_context(db, "nfl", "test", "SPREAD", before) == {
            "indianapolis colts": {"split_breach": "ticket_only", "phase": "reinstatement"}}
        quote = {"open_line": None, "line": None, "open_price": 150, "price": 120}
        assert cross_evidence("MONEYLINE", quote, [quote | {"price": 130}])["sustained_toward"] is True
        assert cross_evidence("MONEYLINE", quote, [quote | {"price": 150}])["sustained_toward"] is False
        assert cross_evidence("MONEYLINE", quote)["sustained_toward"] is None


def test_storage_forecast_requires_sustained_daily_trend():
    points = {str(day): (30 - day / 50) * GIB for day in range(33)}
    assert forecast({"10": 21 * GIB}, 21 * GIB) is None
    assert abs(forecast(points, 20 * GIB) - 250) < .01


def test_storage_monitor_only_sends_for_actionable_pressure(tmp_path, monkeypatch):
    import history_monitor as monitor

    state = tmp_path / "private"
    state.mkdir()
    sent = []
    usage = {"free": 19.77 * GIB}
    monkeypatch.setattr(monitor.shutil, "disk_usage", lambda _: type("Disk", (), usage))
    monkeypatch.setattr(monitor, "collection_issue", lambda *args: None)
    monkeypatch.setattr(monitor, "failed", lambda *_: False)
    monkeypatch.setattr(monitor, "age", lambda *_: 0)
    monkeypatch.setattr(monitor, "command", lambda *_: "disabled")
    monkeypatch.setattr(monitor, "json_messages", lambda *_: [])
    monkeypatch.setattr(monitor, "deliver", lambda *args: sent.append(args[1]))
    now = 1796729790
    monitor.monitor(tmp_path, state, now)
    assert sent == []
    usage["free"] = 17.5 * GIB
    for delta in (0, 900, 1800, 2700):
        monitor.monitor(tmp_path, state, now + delta)
    assert sent == []
    monitor.monitor(tmp_path, state, now + 3600)
    assert len(sent) == 1 and "Optional historical indexing is on hold" in sent[0]
    usage["free"] = 15 * GIB
    monitor.monitor(tmp_path, state, now + 4500)
    assert len(sent) == 2 and "production reserve has been reached" in sent[1]


def test_replaced_ufc_opponent_cannot_grade_an_older_quote(tmp_path):
    with connect(tmp_path) as db:
        before = utc("2026-11-27T00:00:00Z")
        old_side = side("First Fighter", -110)
        row = {"sport": "ufc", "matchup": "First Fighter vs Old Opponent",
               "scheduled_at": utc("2026-11-20T20:00:00Z"), "entry_at": utc("2026-11-20T19:30:00Z"),
               "sides": [old_side, side("Old Opponent", -110)]}
        store_outcome(db, "ufc", "bout", "verified", "verified", {
            "provider_event_id": "replacement", "observed_at": "2026-11-20T23:00:00Z",
            "matchup": "First Fighter vs New Opponent", "winner": "First Fighter",
        })
        report = History(db).report([(0, "bout", row, old_side, True, ())], "MONEYLINE", before)
        assert (report["matched"], report["graded"], report["unresolved"]) == (1, 0, 1)


def test_new_outcome_and_correction_update_future_cohorts_with_historical_cutoff(tmp_path):
    game = "NY Giants @ IND Colts"
    quote = side("indianapolis colts", -125, 3)
    ranked = [(0, "past", {"sport": "nfl", "matchup": game, "scheduled_at": "2026-11-26T20:00:00Z",
                          "entry_at": "2026-11-26T19:30:00Z"}, quote, True, ())]
    stamps = [utc("2026-11-27T" + hour + ":00:00Z") for hour in ("00", "01", "02")]
    with connect(tmp_path) as db:
        assert History(db).report(ranked, "SPREAD", stamps[0])["graded"] == 0
        for stamp, home in zip(stamps, (21, 14, 21)):
            store_outcome(db, "nfl", "past", "provider", "verified", {
                "provider_event_id": "1", "observed_at": stamp, "matchup": game,
                "score_away": 20, "score_home": home,
            }, correction=True)
        history = History(db)
        assert [history.report(ranked, "SPREAD", stamp)["roi"] for stamp in stamps] == [80.0, -100.0, 80.0]


def test_verified_result_enters_next_publication_without_new_board_capture(tmp_path):
    now = datetime(2026, 11, 27, 20, tzinfo=timezone.utc)
    prior, output = now - timedelta(days=1), tmp_path / "public"
    entry, start = utc(prior - timedelta(minutes=30)), utc(prior)
    data = tmp_path / "data"
    data.mkdir()
    current = board_row(now)
    write_csv(data / "anomaly_board.csv", current)
    with connect(tmp_path / "db") as db:
        db.execute("INSERT INTO fixtures VALUES (?,?,?,?,?,?)",
                   ("nfl", "past", "First Team @ Second Team", entry, entry, start))
        merge(db, [("nfl", "past", "SPREAD", entry, team, start, line, price, opening, -110, pct, pct, "{}")
                   for team, line, price, opening, pct in (
                       ("first team", -6, -115, -6.5, 80), ("second team", 6, -105, 6.5, 20))])
        rebuild(db, now, 12)
        path = output / "nfl--test.json"

        def colts_result():
            data = json.loads(path.read_bytes())
            return data["markets"]["SPREAD"]["sides"][1]["comparison"]["closest"]

        build(db, tmp_path, output, tmp_path / "disabled", now)
        assert colts_result()["graded"] == 0 and colts_result()["matched"] == 1
        assert json.loads((output / "index.json").read_bytes())["sides"]["nfl--test"]["SPREAD"] == [False, False]
        store_outcome(db, "nfl", "past", "verified", "verified", {
            "provider_event_id": "unique", "observed_at": utc(now + timedelta(minutes=1)),
            "matchup": "First Team @ Second Team", "score_away": 20, "score_home": 16})
        rebuild(db, now + timedelta(minutes=2), 12)
        build(db, tmp_path, output, tmp_path / "disabled", now + timedelta(minutes=2))
        assert colts_result()["graded"] == 1 and colts_result()["roi"] == 95.24
        saved = json.loads(path.read_bytes())["markets"]["SPREAD"]["sides"][1]["comparison"]
        ledger = json.loads(gzip.decompress((output / (saved["ledger"] + ".json.gz")).read_bytes()))
        assert ledger["rows"][ledger["groups"]["closest"][0]]["side"]["price"] == -105
        assert json.loads((output / "index.json").read_bytes())["sides"]["nfl--test"]["SPREAD"] == [True, True]


def test_expired_publication_budget_keeps_fresh_cached_capture(tmp_path):
    now = datetime(2026, 11, 27, 20, tzinfo=timezone.utc)
    data, output = tmp_path / "data", tmp_path / "public"
    data.mkdir()
    row = board_row(now)
    write_csv(data / "anomaly_board.csv", row)
    with connect(tmp_path / "db") as db:
        build(db, tmp_path, output, tmp_path / "disabled", now)
        old = (output / "nfl--test.json").read_bytes()
        write_csv(data / "anomaly_board.csv", row | {"favorite_side": ""})
        partial = build(db, tmp_path, output, tmp_path / "disabled", now, budget=0)
        assert partial["games"] == 1 and partial["deferred"] == 1
        assert json.loads((output / "index.json").read_bytes())["pending"] == {"nfl--test": ["SPREAD"]}
        assert (output / "nfl--test.json").read_bytes() == old
        completed = build(db, tmp_path, output, tmp_path / "disabled", now)
        assert completed["games"] == 1 and not completed["deferred"]
        assert (output / "nfl--test.json").read_bytes() != old


def test_delayed_board_keeps_only_the_identical_still_pregame_cached_quote(tmp_path):
    now = datetime(2026, 11, 27, 20, tzinfo=timezone.utc)
    data, output = tmp_path / "data", tmp_path / "public"
    data.mkdir()
    row = board_row(now) | {"kickoff_iso": utc(now + timedelta(hours=2))}
    source = data / "anomaly_board.csv"
    write_csv(source, row)
    with connect(tmp_path / "db") as db:
        build(db, tmp_path, output, tmp_path / "disabled", now)
        path = output / "nfl--test.json"
        original = path.read_bytes()
        later = now + timedelta(minutes=40)
        assert build(db, tmp_path, output, tmp_path / "disabled", later)["games"] == 1
        assert path.read_bytes() == original
        row["market_sides"] = row["market_sides"].replace("+6 (-105)", "+6 (-108)")
        write_csv(source, row)
        assert build(db, tmp_path, output, tmp_path / "disabled", later)["games"] == 0


def test_active_manifest_keeps_fetchable_version_when_next_payload_freezes_only_spread(tmp_path, monkeypatch):
    now = datetime(2026, 11, 27, 20, tzinfo=timezone.utc)
    data, output = tmp_path / "data", tmp_path / "public"
    data.mkdir()
    row = board_row(now)
    write_csv(data / "anomaly_board.csv", row)

    def setup(frozen):
        keys = ("SPREAD",) if frozen else ("SPREAD", "MONEYLINE", "TOTAL")
        return {"sport": "nfl", "event": "test", "game": row["game"], "frozen": frozen,
                "markets": {market: {"observed": row["source_latest_at"], "scheduled": row["kickoff_iso"],
                                      "sides": [{"comparison": {"closest": {"graded": 1}}} for _ in (0, 1)]}
                            for market in keys}}

    monkeypatch.setattr("history_public.render_fixture", lambda db, history, key, group, now, frozen: setup(frozen))
    with connect(tmp_path) as db:
        build(db, tmp_path, output, tmp_path / "disabled", now)
        index = output / "index.json"
        first = json.loads(index.read_bytes())
        old_alias = output / (first["payloads"]["nfl--test"] + ".json")
        old_bytes = old_alias.read_bytes()
        write_csv(data / "live_recent.csv", row | {"frozen_at_utc": row["kickoff_iso"]})
        assert build(db, tmp_path, output, tmp_path / "disabled", now + timedelta(minutes=30))["frozen"] == 1
        second = json.loads(index.read_bytes())
        assert second["frozen_games"] == ["nfl--test"]
        assert second["sides"]["nfl--test"] == {"SPREAD": [True, True]}
        assert second["payloads"]["nfl--test"] != first["payloads"]["nfl--test"]
        assert old_alias.read_bytes() == old_bytes
        new_alias = output / (second["payloads"]["nfl--test"] + ".json")
        assert set(json.loads(new_alias.read_bytes())["markets"]) == {"SPREAD"}


def test_no_grade_status_distinguishes_backfill_from_missing_evidence_and_no_matches():
    from history_public import availability_for_side

    assert availability_for_side({"comparison": {"pending": True}}, False) == "backfill"
    assert availability_for_side({"comparison": {"reason": "Capped splits"}}, False) == "source_limited"
    assert availability_for_side({"comparison": {"broader": {"matched": 2, "graded": 0}}}, False) == "unverified"
    assert availability_for_side({"comparison": {"broader": {"matched": 0, "graded": 0}}}, False) == "insufficient"


def test_later_verified_market_extends_frozen_game_without_changing_existing_markets(tmp_path):
    now = datetime(2026, 11, 27, 20, tzinfo=timezone.utc)
    data, output = tmp_path / "data", tmp_path / "public"
    data.mkdir()
    spread = board_row(now)
    start = datetime.fromisoformat(spread["kickoff_iso"])
    spread.update(frozen_at_utc=utc(start), state_as_of_utc=spread["source_latest_at"])
    source = data / "live_recent.csv"
    write_csv(source, spread)
    path = output / "nfl--test.json"
    with connect(tmp_path) as db:
        build(db, tmp_path, output, tmp_path / "disabled", start)
        initial = json.loads(path.read_bytes())

        def raw_market(name, offset, capture):
            scheduled = utc(start + timedelta(minutes=5))
            sides = [
                dict(flagged_side=team, current_line=line, open_line=line, bets_pct=split, money_pct=split)
                for team, line, split in offset
            ]
            return spread | {"market_display": name, "kickoff_iso": scheduled, "frozen_at_utc": scheduled,
                             "source_latest_at": "", "state_as_of_utc": capture, "market_sides": json.dumps(sides)}

        early, late = utc(start - timedelta(minutes=5)), utc(start + timedelta(minutes=1))
        moneyline = raw_market("MONEYLINE", [("NY Giants", "-150", 70), ("IND Colts", "+130", 30)], early)
        total = raw_market("TOTAL", [("Over", "O 42 (-110)", 60), ("Under", "U 42 (-110)", 40)], late)
        merge(db, [("nfl", "test", market, capture, name, moneyline["kickoff_iso"], line, odds, line, odds, pct, pct, "{}")
                   for market, capture, name, line, odds, pct in (
                       ("MONEYLINE", early, "ny giants", None, -150, 70),
                       ("MONEYLINE", early, "indianapolis colts", None, 130, 30),
                       ("TOTAL", late, "over", 42, -110, 60), ("TOTAL", late, "under", 42, -110, 40))])
        with source.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=spread)
            writer.writeheader()
            writer.writerows([spread, moneyline, total])
        final_time = start + timedelta(minutes=10)
        assert build(db, tmp_path, output, tmp_path / "disabled", final_time)["updated"] == 1
        frozen = json.loads(path.read_bytes())
        assert frozen["markets"]["SPREAD"] == initial["markets"]["SPREAD"]
        assert frozen["markets"]["MONEYLINE"]["observed"] == early
        assert "TOTAL" not in frozen["markets"]
        assert build(db, tmp_path, output, tmp_path / "disabled", final_time)["updated"] == 0
