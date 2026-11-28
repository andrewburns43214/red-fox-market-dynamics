import json

import pandas as pd
import pytest

import nba_public_experiment as experiment
from audit_directional_integrity import audit
from performance_ledger import update_performance_ledger
from red_fox_favorite import apply_red_fox_favorites, update_favorite_tracking
from tests.test_red_fox_favorite import market, side


KICKOFF = "2026-11-29T01:00:00Z"
ACTIVATION = "2026-11-28T22:01:00Z"


def capture(data, at, price=-145, opponent=125, *, quote_at=None, mismatch=False, retrace=False, legacy=False):
    common = dict(reaction="Watch", direction="LIMITED", path="Held", source_latest_at=quote_at or at)
    quotes = [side("Away", f"{opponent:+}", bets=25, money=40, **common),
              side("Home", f"{price:+}", open_line="-165", bets=75, money=60, return_toward_open=retrace, **common)]
    ml = market("nba", "MONEYLINE", quotes, supported_side="", game_id="experiment")
    ml.update(kickoff_iso=KICKOFF, state_as_of_utc=quote_at or at, cross_market_mismatch=mismatch)
    board = apply_red_fox_favorites(pd.DataFrame([ml]), as_of=at, nov24_goalies={})
    if legacy:
        board["_favorite_legacy_qualified"] = "true"
    return update_favorite_tracking(board, data, as_of=at, nba_config=(False, True))


def read(data, file):
    return pd.read_csv(data / file, dtype=str, keep_default_na=False)


def test_experiment_confirms_prefers_entry_and_settles_once(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(experiment, "settings", lambda: (True, experiment.utc(ACTIVATION)))
    first = "2026-11-28T22:10:00Z"
    assert capture(data, first).iloc[0].red_fox_favorite == "false"
    assert capture(data, "2026-11-28T22:16:00Z", quote_at=first).iloc[0].red_fox_favorite == "false"
    assert capture(data, "2026-11-28T22:20:00Z").iloc[0].favorite_rule_version == experiment.VERSION
    monkeypatch.setattr(experiment, "settings", lambda: (False, experiment.utc(ACTIVATION)))
    assert capture(data, "2026-11-29T00:31:00Z", -174, 150, retrace=True).iloc[0].red_fox_favorite == "true"
    last = capture(data, "2026-11-29T00:52:00Z", -179, 155, retrace=True)
    last.at[0, "supported_side"] = "Away"
    assert audit(last)["favorites_on_different_supported_side"] == 0
    archived = read(data, "red_fox_favorite_freeze_candidates.csv")
    frozen = experiment.reconcile(last, archived, data, pd.Timestamp("2026-11-29T01:01:00Z"))
    assert len(frozen) == 1 and frozen.iloc[0].freeze_method == experiment.HANDOFF
    assert json.loads(frozen.iloc[0].favorite_supporting_evidence)["entry_line"] == "-145"
    frozen.to_csv(data / "live_recent.csv", index=False)
    pd.DataFrame([dict(game_id="experiment", team1="Home", team2="Away", team1_score=109, team2_score=106)]).to_csv(
        data / "final_scores_history.csv", index=False)
    update_performance_ledger(data)
    update_performance_ledger(data)
    ledger = read(data, "performance_ledger.csv")
    assert len(ledger) == 1 and ledger.iloc[0].grade == "W" and float(ledger.iloc[0].decision_price) == -145
    assert float(ledger.iloc[0].closing_price) == -179


@pytest.mark.parametrize("mode", ["legacy", "preactivation", "cross_conflict", "missing_close", "adverse_close"])
def test_experiment_blocks_unsafe_promotions_and_handoffs(tmp_path, monkeypatch, mode):
    data = tmp_path / "data"
    monkeypatch.setattr(experiment, "settings", lambda: (True, experiment.utc(ACTIVATION)))
    if mode in {"legacy", "preactivation"}:
        initial = "2026-11-28T22:00:00Z" if mode == "preactivation" else "2026-11-28T22:10:00Z"
        capture(data, initial, legacy=mode == "legacy")
        later = capture(data, "2026-11-28T22:20:00Z", legacy=mode == "legacy")
        assert later.iloc[0].red_fox_favorite != "true"
        return
    capture(data, "2026-11-28T22:10:00Z")
    initial = capture(data, "2026-11-28T22:20:00Z")
    assert initial.iloc[0].favorite_rule_version == experiment.VERSION
    if mode != "missing_close":
        initial = capture(data, "2026-11-29T00:52:00Z", -133 if mode == "adverse_close" else -179,
                          110 if mode == "adverse_close" else 155, mismatch=mode == "cross_conflict", retrace=True)
        assert initial.iloc[0].red_fox_favorite == "false"
    archived = read(data, "red_fox_favorite_freeze_candidates.csv")
    result = experiment.reconcile(initial, archived, data, pd.Timestamp(KICKOFF))
    assert not result.get("freeze_method", pd.Series(dtype=str)).eq(experiment.HANDOFF).any()


def test_follow_has_priority_even_when_both_paths_could_start(tmp_path, monkeypatch):
    from tests.test_nba_controlled_release import fixture

    data = tmp_path / "data"
    monkeypatch.setattr(experiment, "settings", lambda: (True, "2026-11-24T22:00:00.000000+00:00"))
    for at in ("2026-11-24T22:10:00Z", "2026-11-24T22:20:00Z"):
        raw = fixture(at, price=-125)
        pair = json.loads(raw.at[1, "market_sides"])
        pair[0].update(bets_pct=30, money_pct=45)
        pair[1]["open_line"] = "-135"
        raw.at[1, "market_sides"] = json.dumps(pair)
        result = update_favorite_tracking(raw, data, as_of=at, nba_config=(True, True))
    assert result.iloc[1].favorite_rule_version == "red_fox_favorite_nba_public_neutral_v1"
    assert not experiment.state_path(data).exists()


def test_unverified_capture_cannot_remove_an_existing_experiment(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(experiment, "settings", lambda: (True, experiment.utc(ACTIVATION)))
    capture(data, "2026-11-28T22:10:00Z")
    capture(data, "2026-11-28T22:20:00Z")
    capture(data, "2026-11-28T22:40:00Z", quote_at="2026-11-28T22:20:00Z")
    assert read(data, "red_fox_favorite_tracking.csv").iloc[-1].favorite_state == "qualified"
