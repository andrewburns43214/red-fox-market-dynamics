import json
from pathlib import Path

import pandas as pd
import pytest

from red_fox_favorite import CONFIG, NOV24_VERSION, apply_red_fox_favorites, update_favorite_tracking
from build_live_recent import ensure_output_columns
from audit_directional_integrity import audit as audit_directional_integrity


def side(name, current, *, bets=35, money=30, reaction="Contrarian", direction="TOWARD",
         observations=4, clean=True, kpi=True, action_type="CONTRARIAN CANDIDATE",
         action_side=None, path="One-Way", line_move=1.0, price_move=3.0, context="",
         active_worsening=False, open_line=None, evidence_role="", key_number_pinned="",
         return_toward_open=False, line_dir_changes=0, material_direction_changes=0,
         whipsaw_retention=1.0, whipsaw_confirmation=True, whipsaw_confirmation_minutes=10,
         max_excursion=1.0, source_latest_at=""):
    return {
        "flagged_side": name, "bets_pct": bets, "money_pct": money,
        "open_line": open_line or current, "current_line": current, "reaction": reaction,
        "response_direction": direction, "observation_count": observations,
        "data_badge": "Clean" if clean else "Thin", "kpi_eligible": kpi,
        "action_type": action_type, "action_side": action_side or name, "path": path,
        "line_move_abs": line_move, "price_move_pct": price_move,
        "context_chips": context, "whipsaw_recovered": "Whipsaw Recovered" in context,
        "active_worsening_reversal": active_worsening,
        "evidence_role": evidence_role, "key_number_pinned": key_number_pinned,
        "return_toward_open": return_toward_open, "line_dir_changes": line_dir_changes,
        "material_direction_changes": material_direction_changes,
        "whipsaw_retention_ratio": whipsaw_retention,
        "whipsaw_confirmation_ready": whipsaw_confirmation,
        "whipsaw_confirmation_minutes": whipsaw_confirmation_minutes,
        "max_excursion": max_excursion, "move_abs": line_move,
        "source_latest_at": source_latest_at,
    }


def market(sport, market_name, sides, *, game_id="1", game="Away @ Home", rank=1, supported_side=None):
    if supported_side is None:
        supported_side = sides[0]["flagged_side"]
    return {
        "sport": sport, "game_id": game_id, "game": game, "market_display": market_name,
        "board_rank": rank, "current_line": sides[0]["current_line"],
        "market_sides": json.dumps(sides), "supported_side": supported_side,
    }


def pair_for(candidate, opponent=None):
    opponent = opponent or side("Opponent -4.5", "-4.5 (-110)", bets=65, money=70,
                                reaction="Watch", direction="AGAINST", kpi=False,
                                action_type="OBSERVE ONLY")
    return [candidate, opponent]


def result(rows):
    return apply_red_fox_favorites(pd.DataFrame(rows), as_of="2026-09-06T20:00:00Z")


def is_favorite(frame, index=0):
    return frame.iloc[index].red_fox_favorite == "true"


def track_fresh_capture(frame, data_dir, *, as_of, **options):
    """Provide selected quote timestamps for synthetic source collections."""
    frame = frame.copy()
    for index, row in frame.iterrows():
        sides = json.loads(row["market_sides"])
        for record in sides:
            if not record.get("source_latest_at"):
                record["source_latest_at"] = as_of
        frame.at[index, "market_sides"] = json.dumps(sides)
    return update_favorite_tracking(frame, data_dir, as_of=as_of, **options)


@pytest.mark.parametrize("sport", ["nba", "ncaab"])
def test_nov24_one_point_exception_requires_two_fresh_confirmations(sport, tmp_path):
    def capture(at, ml_direction="TOWARD"):
        spread = side("Away +3.5", "+3.5 (-110)", open_line="+4.5 (-110)",
                      reaction="Watch", kpi=False, source_latest_at=at)
        moneyline = side("Away", "+130", open_line="+150", direction=ml_direction,
                         price_move=3.5, source_latest_at=at)
        rows = [
            market(sport, "SPREAD", pair_for(spread), supported_side=""),
            market(sport, "MONEYLINE", pair_for(moneyline), supported_side="Away"),
        ]
        for row in rows:
            row["kickoff_iso"] = "2026-11-25T01:00:00Z"
            row["state_as_of_utc"] = at
        return apply_red_fox_favorites(pd.DataFrame(rows), as_of=at, nov24_goalies={})

    first = "2026-11-24T22:00:00Z"
    second = "2026-11-24T22:12:00Z"
    assert not is_favorite(capture(first, "AGAINST"))
    provisional = update_favorite_tracking(capture(first), tmp_path, as_of=first)
    assert not is_favorite(provisional)
    assert provisional.iloc[0].supported_side == ""
    official = update_favorite_tracking(capture(second), tmp_path, as_of=second)
    assert is_favorite(official)
    assert official.iloc[0].favorite_rule_version == NOV24_VERSION
    assert official.iloc[0].favorite_side == "Away +3.5"


def test_nov24_nhl_requires_confirmed_goalies_and_higher_money(tmp_path):
    def capture(at, goalies, *, money=65, cache_at=None):
        away = side("Away", "-115", open_line="+105", bets=35, money=money,
                    reaction="Watch", kpi=False, price_move=4.0, source_latest_at=at)
        home = side("Home", "-105", bets=65, money=100-money,
                    reaction="Watch", direction="AGAINST", kpi=False)
        row = market("nhl", "MONEYLINE", [away, home], supported_side="")
        row.update(kickoff_iso="2026-11-25T01:00:00Z", state_as_of_utc=at)
        cache = {"20261124": {"observed_at": cache_at or at, "games": {"away @ home": goalies}}}
        return apply_red_fox_favorites(pd.DataFrame([row]), as_of=at, nov24_goalies=cache)

    first = "2026-11-24T22:00:00Z"
    second = "2026-11-24T22:16:00Z"
    assert not is_favorite(capture(first, []))
    assert not is_favorite(capture(first, ["Goalie A", "Goalie B"], money=49))
    assert not is_favorite(capture(second, ["Goalie A", "Goalie B"], cache_at=first))
    assert not is_favorite(update_favorite_tracking(capture(first, ["Goalie A", "Goalie B"]), tmp_path, as_of=first))
    official = update_favorite_tracking(capture(second, ["Goalie A", "Goalie B"]), tmp_path, as_of=second)
    assert is_favorite(official)
    assert official.iloc[0].favorite_rule_version == NOV24_VERSION
    assert official.iloc[0].supported_side == "Away"


def active_primary_moneyline(sport, candidate, opponent=None, **kwargs):
    row = market(sport, "MONEYLINE", pair_for(candidate, opponent), **kwargs)
    row["kickoff_iso"] = (
        "2026-09-07T20:00:00Z" if sport == "ufc" else "2026-09-07T12:00:00Z"
    )
    return row


def ncaaf_candidate(name="Away +4", current="+4 (-110)", opened="+5.5 (-110)", **kwargs):
    context = kwargs.pop("context", "Market Move")
    return side(
        name, current, open_line=opened, line_move=1.5,
        context=context, **kwargs,
    )


def ncaaf_moneyline(game_id="ncaaf-policy", team="Away", direction="TOWARD"):
    return market("ncaaf", "MONEYLINE", [
        side(team, "+135", open_line="+155", price_move=3.0, direction=direction),
        side("Home", "-155", open_line="-180", bets=65, money=70,
             reaction="Watch", direction="AGAINST", kpi=False, price_move=3.0),
    ], game_id=game_id, rank=2, supported_side=team)


def test_ncaaf_requires_confirmed_one_and_a_half_point_move_but_nfl_is_unchanged():
    weak = side("Away +4", "+4 (-110)", open_line="+5 (-110)", line_move=1.0)
    ncaaf = result([market("ncaaf", "SPREAD", pair_for(weak), supported_side="Away +4")])
    assert not is_favorite(ncaaf)
    assert ncaaf.iloc[0]._favorite_legacy_qualified == "true"
    assert "1.5-point move" in ncaaf.iloc[0].favorite_reason

    nfl = result([market("nfl", "SPREAD", pair_for(weak), supported_side="Away +4")])
    assert is_favorite(nfl)
    assert nfl.iloc[0].favorite_rule_version == "red_fox_favorite_v5"

    strong_ncaaf = result([market(
        "ncaaf", "SPREAD", pair_for(ncaaf_candidate()), supported_side="Away +4",
    )])
    assert is_favorite(strong_ncaaf)
    assert strong_ncaaf.iloc[0].favorite_rule_version == "red_fox_favorite_v8"


def test_ncaaf_short_spread_requires_affirmative_moneyline_confirmation():
    candidate = ncaaf_candidate("Away +3", "+3 (-110)", "+4.5 (-110)")
    spread = market("ncaaf", "SPREAD", pair_for(candidate), game_id="ncaaf-policy", supported_side="Away +3")
    unconfirmed = result([spread])
    assert not is_favorite(unconfirmed)
    assert "Moneyline/cross-market confirmation" in unconfirmed.iloc[0].favorite_reason

    confirmed = result([spread, ncaaf_moneyline()])
    assert is_favorite(confirmed)
    assert confirmed.iloc[0].favorite_cross_market_state == "confirmation"


def test_ncaaf_low_ticket_concentrated_money_continues_with_confirmed_move():
    spread = market("ncaaf", "SPREAD", [
        side(
            "South Carolina -2.5", "-2.5 (-110)", open_line="+3.5 (-115)",
            bets=30, money=51, line_move=6.0, context="Market Move",
        ),
        side(
            "Tennessee +2.5", "+2.5 (-110)", bets=70, money=49,
            reaction="Watch", direction="AGAINST", kpi=False,
            action_type="OBSERVE ONLY",
        ),
    ], game_id="sharp-money-cfb", supported_side="South Carolina -2.5")
    moneyline = market("ncaaf", "MONEYLINE", [
        side(
            "South Carolina", "-135", open_line="+130", bets=30, money=51,
            price_move=14.0, context="Market Move",
        ),
        side(
            "Tennessee", "+114", open_line="-155", bets=70, money=49,
            reaction="Watch", direction="AGAINST", kpi=False,
            action_type="OBSERVE ONLY",
        ),
    ], game_id="sharp-money-cfb", rank=2, supported_side="South Carolina")

    frame = result([spread, moneyline])

    assert frame.loc[frame.market_display.eq("MONEYLINE"), "red_fox_favorite"].iloc[0] == "true"
    assert frame.loc[frame.market_display.eq("SPREAD"), "red_fox_favorite"].iloc[0] == "false"
    assert frame.loc[frame.market_display.eq("MONEYLINE"), "favorite_pathway"].iloc[0] == (
        "low_ticket_high_money_contrarian"
    )
    assert frame.loc[frame.market_display.eq("MONEYLINE"), "favorite_rule_version"].iloc[0] == (
        "red_fox_favorite_v8"
    )


def test_ncaaf_concentrated_money_lane_requires_confirmation_and_stays_capped():
    candidate = side(
        "Away -4", "-4 (-110)", open_line="+2 (-110)", bets=30, money=51,
        line_move=6.0, context="Market Move",
    )
    opponent = side(
        "Home +4", "+4 (-110)", bets=70, money=49, reaction="Watch",
        direction="AGAINST", kpi=False, action_type="OBSERVE ONLY",
    )
    spread = market(
        "ncaaf", "SPREAD", [candidate, opponent],
        game_id="sharp-money-guard", supported_side="Away -4",
    )
    neutral_ml = market("ncaaf", "MONEYLINE", [
        side("Away", "-150", open_line="-145", bets=30, money=51, price_move=1.0, direction="LIMITED"),
        side("Home", "+130", bets=70, money=49, reaction="Watch", direction="LIMITED",
             kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="sharp-money-guard", rank=2, supported_side="Away")
    assert not is_favorite(result([spread, neutral_ml]), 0)

    over_cap = dict(spread)
    over_cap["market_sides"] = json.dumps([
        side(
            "Away -4", "-4 (-110)", open_line="+2 (-110)", bets=30, money=66,
            line_move=6.0, context="Market Move",
        ),
        side(
            "Home +4", "+4 (-110)", bets=70, money=34, reaction="Watch",
            direction="AGAINST", kpi=False, action_type="OBSERVE ONLY",
        ),
    ])
    confirming_ml = ncaaf_moneyline(game_id="sharp-money-guard", team="Away")
    assert not is_favorite(result([over_cap, confirming_ml]), 0)


def test_ncaaf_moneyline_expression_cannot_bypass_the_spread_move_gate():
    moneyline = market("ncaaf", "MONEYLINE", [
        side("Home", "-140", open_line="-110", bets=30, money=25, price_move=5.0),
        side("Away", "+120", bets=70, money=75, reaction="Watch", direction="AGAINST", kpi=False),
    ], game_id="ncaaf-ml", supported_side="Home")
    weak_spread = market("ncaaf", "SPREAD", [
        side("Home -2.5", "-2.5 (-110)", open_line="-2 (-110)", bets=30, money=25),
        side("Away +2.5", "+2.5 (-110)", bets=70, money=75, reaction="Watch", direction="AGAINST", kpi=False),
    ], game_id="ncaaf-ml", rank=2, supported_side="Home -2.5")
    weak = result([moneyline, weak_spread])
    assert weak.loc[weak.market_display.eq("MONEYLINE"), "red_fox_favorite"].iloc[0] == "false"

    strong_spread = market("ncaaf", "SPREAD", [
        ncaaf_candidate("Home -2.5", "-2.5 (-110)", "-1 (-110)", bets=30, money=25),
        side("Away +2.5", "+2.5 (-110)", bets=70, money=75, reaction="Watch", direction="AGAINST", kpi=False),
    ], game_id="ncaaf-ml", rank=2, supported_side="Home -2.5")
    strong = result([moneyline, strong_spread])
    assert strong.loc[strong.market_display.eq("MONEYLINE"), "red_fox_favorite"].iloc[0] == "true"


def test_ncaaf_key_number_exception_requires_cross_market_confirmation():
    candidate = side("Away +2.5", "+2.5 (-110)", open_line="+3.5 (-110)", line_move=1.0)
    candidate["key_numbers_crossed"] = "K3"
    spread = market("ncaaf", "SPREAD", pair_for(candidate), game_id="ncaaf-policy", supported_side="Away +2.5")
    assert not is_favorite(result([spread]))
    confirmed = result([spread, ncaaf_moneyline()])
    assert is_favorite(confirmed)
    assert confirmed.iloc[0]._ncaaf_market_move_status == "key_number_exception"


def test_ncaaf_stale_open_is_rejected_defensively():
    candidate = ncaaf_candidate()
    candidate["open_observed_at"] = "2026-08-20T20:00:00Z"
    spread = market("ncaaf", "SPREAD", pair_for(candidate), supported_side="Away +4")
    spread["kickoff_iso"] = "2026-09-06T21:00:00Z"
    frame = result([spread])
    assert not is_favorite(frame)
    assert frame.iloc[0]._ncaaf_market_move_status == "stale_open"


def test_ncaaf_requires_two_qualifying_observations_ten_minutes_apart(tmp_path):
    spread = market("ncaaf", "SPREAD", pair_for(ncaaf_candidate()), supported_side="Away +4")
    spread["kickoff_iso"] = "2026-09-06T23:00:00Z"
    states = []
    for captured in ("2026-09-06T20:00:00Z", "2026-09-06T20:05:00Z", "2026-09-06T20:10:00Z"):
        raw = apply_red_fox_favorites(pd.DataFrame([spread]), as_of=captured)
        published = track_fresh_capture(raw, tmp_path, as_of=captured)
        states.append(published.iloc[0].red_fox_favorite)
    assert states == ["false", "false", "true"]
    shadow = pd.read_csv(tmp_path / "red_fox_favorite_shadow.csv", dtype=str, keep_default_na=False)
    last = shadow.iloc[-1]
    assert last["legacy_candidate_decision"] == "accepted"
    assert last["new_candidate_decision"] == "accepted"
    assert last["ncaaf_move_gate_passed"] == "true"
    assert last["ncaaf_market_move_status"] == "confirmed"
    assert last["legacy_split_45_passed"] == "true"
    assert last["shadow_split_40_passed"] == "true"
    assert last["strict_whipsaw_shadow_passed"] == "true"


def test_ncaaf_active_favorite_must_requalify_at_t20(tmp_path):
    spread = market("ncaaf", "SPREAD", pair_for(ncaaf_candidate()), supported_side="Away +4")
    spread["kickoff_iso"] = "2026-09-06T21:00:00Z"
    for captured in ("2026-09-06T19:00:00Z", "2026-09-06T19:10:00Z"):
        published = track_fresh_capture(
            apply_red_fox_favorites(pd.DataFrame([spread]), as_of=captured), tmp_path, as_of=captured,
        )
    assert published.iloc[0].red_fox_favorite == "true"

    adverse = dict(spread)
    candidate = ncaaf_candidate(current="+4.5 (-110)", opened="+5.5 (-110)")
    adverse["market_sides"] = json.dumps(pair_for(candidate))
    adverse["supported_side"] = "Away +4"
    raw = apply_red_fox_favorites(pd.DataFrame([adverse]), as_of="2026-09-06T20:40:00Z")
    locked = track_fresh_capture(raw, tmp_path, as_of="2026-09-06T20:40:00Z")
    assert locked.iloc[0].red_fox_favorite == "false"
    assert locked.iloc[0].favorite_late_invalidated == "true"
    assert "T−20 requalification failed" in locked.iloc[0].favorite_reason


def test_ncaaf_unresolved_whipsaw_is_rejected_but_recovered_move_can_qualify():
    active = ncaaf_candidate(path="Whipsaw", whipsaw_retention=0.9)
    assert not is_favorite(result([market("ncaaf", "SPREAD", pair_for(active), supported_side="Away +4")]))
    recovered = ncaaf_candidate(path="Whipsaw", context="Market Move | Whipsaw Recovered")
    assert is_favorite(result([market("ncaaf", "SPREAD", pair_for(recovered), supported_side="Away +4")]))


def test_ncaaf_mature_partial_whipsaw_can_qualify_without_opening_the_faucet():
    stable = ncaaf_candidate(
        path="Whipsaw", whipsaw_retention=0.8, material_direction_changes=6,
        whipsaw_confirmation_minutes=30,
    )
    qualified = result([market("ncaaf", "SPREAD", pair_for(stable), supported_side="Away +4")])
    assert is_favorite(qualified)
    assert qualified.iloc[0]._ncaaf_market_move_status == "stable_partial_whipsaw"

    for change in (
        {"whipsaw_retention": 0.799},
        {"material_direction_changes": 7},
        {"whipsaw_confirmation_minutes": 29.9},
        {"return_toward_open": True},
    ):
        candidate = ncaaf_candidate(path="Whipsaw", **change)
        rejected = result([market("ncaaf", "SPREAD", pair_for(candidate), supported_side="Away +4")])
        assert not is_favorite(rejected)


def cfb_whipsaw_juice_capture(at, *, price=-112, short_hold=True, money=45, market_risk="",
                               ml_direction="TOWARD", handicap=2.5, proof=True):
    picked = side(f"Away +{handicap:g}", f"+{handicap:g} ({price})", open_line="+3.5 (-115)",
                  bets=38, money=money, path="Whipsaw", line_move=3.5-handicap,
                  material_direction_changes=2, whipsaw_confirmation=not short_hold,
                  whipsaw_confirmation_minutes=0 if short_hold else 75,
                  source_latest_at=at, context="K3" + market_risk)
    picked["key_numbers_crossed"] = "3"
    if proof:
        picked["cfb_whipsaw_retention_minutes"] = 75
    other = side(f"Home -{handicap:g}", f"-{handicap:g} (-108)", bets=62, money=100-money,
                 reaction="Watch", kpi=False, source_latest_at=at)
    spread = market("ncaaf", "SPREAD", [picked, other], supported_side=picked["flagged_side"], game_id="cfb-juice")
    ml = ncaaf_moneyline(game_id="cfb-juice", direction=ml_direction)
    for quote in (spread, ml):
        quote["kickoff_iso"] = "2026-11-28T21:15:00Z"
        quote["state_as_of_utc"] = at
        sides = json.loads(quote["market_sides"])
        for value in sides:
            value["source_latest_at"] = at
        quote["market_sides"] = json.dumps(sides)
    return apply_red_fox_favorites(pd.DataFrame([spread, ml]), as_of=at, nov24_goalies={})


def test_cfb_whipsaw_retention_clock_keeps_favorable_juice_and_resets_on_adverse_juice_or_new_line():
    from anomaly_board import _build_history_points, _whipsaw_confirmation, HOLD_MOVE_BY_MARKET

    quotes = [(0, "Away +3.5 @ -115"), (5, "Away +2.5 @ -105"), (45, "Away +2.5 @ -112"),
              (55, "Away +2.5 @ -105"), (65, "Away +2 @ -112")]
    start = pd.Timestamp("2026-11-28T18:00:00Z")
    rows = pd.DataFrame([dict(timestamp=start + pd.Timedelta(minutes=minute), current_line=quote)
                         for minute, quote in quotes])
    points = _build_history_points(rows, "SPREAD")
    hold = HOLD_MOVE_BY_MARKET["SPREAD"]
    side = {"side": "Away +2.5"}
    assert _whipsaw_confirmation(points[:3], "SPREAD", side, hold) == (False, 0.0)
    assert _whipsaw_confirmation(points[:3], "SPREAD", side, hold, ignore_favorable_juice=True) == (True, 40.0)
    for index in (4, 5):
        assert _whipsaw_confirmation(points[:index], "SPREAD", side, hold, ignore_favorable_juice=True) == (False, 0.0)


def test_cfb_favorable_juice_hold_is_reserved_for_a_confirmed_favorite(tmp_path):
    at = "2026-11-28T18:10:00Z"
    raw = cfb_whipsaw_juice_capture(at)
    assert not is_favorite(raw)
    assert not is_favorite(update_favorite_tracking(raw, tmp_path / "unconfirmed", as_of=at))
    for at in ("2026-11-28T17:50:00Z", "2026-11-28T18:00:00Z"):
        confirmed = update_favorite_tracking(cfb_whipsaw_juice_capture(at, price=-105, short_hold=False),
                                              tmp_path, as_of=at)
    assert is_favorite(confirmed)
    for at in ("2026-11-28T18:10:00Z", "2026-11-28T18:20:00Z", "2026-11-28T18:30:00Z"):
        held = update_favorite_tracking(cfb_whipsaw_juice_capture(at), tmp_path, as_of=at)
        assert is_favorite(held)
        assert "retained after favorable juice" in held.iloc[0].favorite_reason
    proof = pd.read_csv(tmp_path/"red_fox_favorite_tracking.csv", dtype=str, keep_default_na=False)
    assert proof.first_qualified_line.unique().tolist() == ["+2.5 (-105)"]
    assert proof.current_line.iloc[-1] == "+2.5 (-112)"
    assert proof.entry_observed_at.nunique() == 1
    # Favorable juice must not save a later, independently disqualifying split.
    for at in ("2026-11-28T18:40:00Z", "2026-11-28T18:50:00Z"):
        held = update_favorite_tracking(cfb_whipsaw_juice_capture(at, money=62), tmp_path, as_of=at)
    assert not is_favorite(held)


@pytest.mark.parametrize("failure", [dict(price=-101), dict(proof=False), dict(ml_direction="AGAINST"), dict(market_risk=" | Feed Risk")])
def test_cfb_favorable_juice_hold_preserves_removal_protections(tmp_path, failure):
    for at in ("2026-11-28T17:50:00Z", "2026-11-28T18:00:00Z"):
        confirmed = update_favorite_tracking(cfb_whipsaw_juice_capture(at, price=-105, short_hold=False),
                                              tmp_path, as_of=at)
    assert is_favorite(confirmed)
    for at in ("2026-11-28T18:10:00Z", "2026-11-28T18:20:00Z"):
        held = update_favorite_tracking(cfb_whipsaw_juice_capture(at, **failure), tmp_path, as_of=at)
    assert not is_favorite(held)


@pytest.mark.parametrize("shifted_kickoff", [False, True])
def test_cfb_cannot_promote_a_raw_candidate_after_kickoff(tmp_path, shifted_kickoff):
    kickoff = "2026-11-28T21:15:00Z"
    observed = "2026-11-28T21:16:00Z"
    at = "2026-11-28T21:17:00Z"
    frame = cfb_whipsaw_juice_capture(observed, short_hold=False)
    assert is_favorite(frame)
    if shifted_kickoff:
        frame["kickoff_iso"] = "2026-11-28T21:20:00Z"
        pd.DataFrame([{
            "sport": "ncaaf", "game_id": "cfb-juice", "kickoff_iso": kickoff,
            "frozen_at_utc": "2026-11-28T21:15:05Z",
        }]).to_csv(tmp_path / "live_recent.csv", index=False)
    board = update_favorite_tracking(frame, tmp_path, as_of=at)
    assert not is_favorite(board)
    assert "after kickoff handoff" in board.iloc[0].favorite_reason
    assert not (tmp_path / "red_fox_favorite_tracking.csv").exists()
    assert not (tmp_path / "red_fox_favorite_freeze_candidates.csv").exists()


def test_cfb_kickoff_handoff_preserves_the_verified_pregame_candidate(tmp_path):
    files = ["red_fox_favorite_tracking.csv", "red_fox_favorite_freeze_candidates.csv",
             "red_fox_favorite_shadow.csv"]
    for at in ("2026-11-28T19:00:00Z", "2026-11-28T19:10:00Z"):
        board = update_favorite_tracking(cfb_whipsaw_juice_capture(at, price=-105, short_hold=False),
                                         tmp_path, as_of=at)
    assert is_favorite(board)
    saved = {name: (tmp_path / name).read_bytes() for name in files}
    at = "2026-11-28T21:16:00Z"
    board = update_favorite_tracking(cfb_whipsaw_juice_capture(at, money=62), tmp_path, as_of=at)
    assert is_favorite(board)
    assert board.iloc[0].favorite_review_state == "locked_at_start"
    assert all((tmp_path / name).read_bytes() == saved[name] for name in files)


def test_owner_override_publishes_only_san_jose_state_spread(tmp_path: Path):
    candidate = side(
        "San Jose State +2.5", "+2.5 (-102)", open_line="+3 (-115)",
        bets=31, money=17, path="Whipsaw", line_move=0.5,
    )
    pressure = side(
        "Hawaii -2.5", "-2.5 (-118)", open_line="-3 (-105)",
        bets=69, money=83, reaction="Freeze", direction="AGAINST",
        kpi=False, action_type="FADE CANDIDATE", path="Whipsaw",
    )
    row = market(
        "ncaaf", "SPREAD", [candidate, pressure], game_id="34708335",
        game="San Jose State @ Hawaii", supported_side="San Jose State +2.5",
    )
    row["kickoff_iso"] = "2026-10-04T03:59:00Z"
    evaluated = apply_red_fox_favorites(pd.DataFrame([row]), as_of="2026-10-04T03:43:00Z")
    published = update_favorite_tracking(evaluated, tmp_path, as_of="2026-10-04T03:43:00Z")
    assert is_favorite(published)
    assert published.iloc[0].favorite_side == "San Jose State +2.5"
    assert published.iloc[0].favorite_pathway == "manual_event_override"
    assert published.iloc[0].favorite_review_state == "applied_override"


def test_seahawks_cardinals_injury_override_is_event_scoped():
    candidate = side("Arizona Cardinals +4.5", "+4.5 (-110)")
    game = market("nfl", "SPREAD", pair_for(candidate), game="Seattle Seahawks @ Arizona Cardinals")
    game["kickoff_iso"] = "2026-09-20T20:00:00Z"
    excluded = result([game])
    assert not is_favorite(excluded)
    assert "Darnold injury" in excluded.iloc[0].favorite_reason
    assert excluded.iloc[0].supported_side == "Arizona Cardinals +4.5"

    later = dict(game, kickoff_iso="2026-11-01T20:00:00Z")
    assert is_favorite(result([later]))


def test_injury_override_cannot_be_restored_by_visibility_lock(tmp_path: Path):
    candidate = side("Arizona Cardinals +3.5", "+3.5 (-110)")
    original = market("nfl", "SPREAD", pair_for(candidate), game_id="34118115")
    original["kickoff_iso"] = "2026-09-20T20:25:00Z"
    for captured in ("2026-09-17T02:00:00Z", "2026-09-17T02:10:00Z"):
        update_favorite_tracking(
            apply_red_fox_favorites(pd.DataFrame([original]), as_of=captured),
            tmp_path, as_of=captured,
        )
    corrected = dict(original, game="SEA Seahawks @ ARI Cardinals")
    raw = apply_red_fox_favorites(pd.DataFrame([corrected]), as_of="2026-09-17T02:20:00Z")
    assert raw.iloc[0].red_fox_favorite == "false"
    published = update_favorite_tracking(raw, tmp_path, as_of="2026-09-17T02:20:00Z")
    assert published.iloc[0].red_fox_favorite == "false"
    assert published.iloc[0].supported_side == "Arizona Cardinals +3.5"
    assert "Darnold injury" in published.iloc[0].favorite_reason


@pytest.mark.parametrize("name,current", [("Dog +1", "+1 (-110)"), ("Dog +8", "+8 (-110)"),
                                            ("Small favorite -2.5", "-2.5 (-110)")])
def test_spread_contrarian_paths_and_boundaries_qualify(name, current):
    assert is_favorite(result([market("nfl", "SPREAD", pair_for(side(name, current)))]))


@pytest.mark.parametrize("current", ["PK (-110)", "+10.5 (-110)", "-9 (-110)"])
def test_spread_outside_v1_range_is_rejected(current):
    assert not is_favorite(result([market("nfl", "SPREAD", pair_for(side("Candidate " + current.split()[0], current)))]))


def test_nfl_positive_spread_exception_qualifies_through_plus_ten_only_with_strict_support_and_move():
    arizona = side(
        "Arizona +9.5", "+9.5 (-110)", bets=35, money=38,
        open_line="+10.5 (-110)", line_move=1.0,
    )
    assert is_favorite(result([market("nfl", "SPREAD", pair_for(arizona), supported_side="Arizona +9.5")]))

    for change in (
        {"bets_pct": 41}, {"money_pct": 50}, {"line_move_abs": 0.5},
        {"active_worsening_reversal": True},
    ):
        blocked = dict(arizona, **change)
        assert not is_favorite(result([market("nfl", "SPREAD", pair_for(blocked), supported_side="Arizona +9.5")]))
    assert not is_favorite(result([market("ncaaf", "SPREAD", pair_for(arizona), supported_side="Arizona +9.5")]))
    assert not is_favorite(result([market("nfl", "SPREAD", pair_for(arizona), supported_side="Opponent -4.5")]))


def test_nfl_extended_dog_remains_eligible_when_money_is_minoritarian_but_above_legacy_low_support_cap():
    arizona = side(
        "Arizona +8.5", "+8.5 (-110)", bets=37, money=46,
        open_line="+10.5 (-110)", line_move=2.0,
    )
    assert is_favorite(result([
        market("nfl", "SPREAD", pair_for(arizona), supported_side="Arizona +8.5")
    ]))


def test_nfl_positive_spread_exception_accepts_a_crossing_of_key_ten():
    arizona = side(
        "Arizona +9.5", "+9.5 (-110)", bets=35, money=38,
        open_line="+10 (-110)", line_move=0.5,
    )
    arizona["key_numbers_crossed"] = "K10"
    assert is_favorite(result([market("nfl", "SPREAD", pair_for(arizona), supported_side="Arizona +9.5")]))



def nfl_extended_capture(opening, current, ml, *, bets=27, money=12, keys="K10", **spread_options):
    candidate = side(
        f"Away {current:+g}", f"{current:+g} (-105)", bets=bets, money=money,
        open_line=f"{opening:+g} (-112)", line_move=abs(opening - current), **spread_options,
    )
    candidate["key_numbers_crossed"] = keys
    rows = [market("nfl", "SPREAD", pair_for(candidate, side(
        f"Home {-current:+g}", f"{-current:+g} (-115)", bets=100-bets, money=100-money,
        reaction="Watch", direction="AGAINST", kpi=False,
    )))]
    if ml is not None:
        direction, points = ml
        rows.append(market("nfl", "MONEYLINE", [
            side("Away", "+350", reaction="Watch", direction=direction, price_move=points, kpi=False),
            side("Home", "-450", reaction="Watch", direction="LIMITED", kpi=False),
        ]))
    return pd.DataFrame([dict(row, kickoff_iso="2026-09-06T21:00:00Z") for row in rows])


def track_nfl_extended(board, tmp_path, *times):
    for clock in times:
        at = "2026-09-06T" + clock + ":00Z"
        final = track_fresh_capture(apply_red_fox_favorites(board, as_of=at), tmp_path, as_of=at)
    return final


@pytest.mark.parametrize("opening,current,ml,expected", [
    (10, 9.5, None, False),
    (10, 9.5, ("AGAINST", 0.84), False),
    (10, 9.5, ("TOWARD", 2.49), False),
    (10, 9.5, ("TOWARD", 2.5), True),
    (10.5, 10, ("TOWARD", 3), True),
    (9.5, 9, ("TOWARD", 3), False),
    (9.5, 8.5, ("LIMITED", 0), True),
    (9.5, 8.5, ("AGAINST", 3), False),
    (8.5, 9.5, ("TOWARD", 3), False),
    (10.5, 10.5, ("TOWARD", 3), False),
    (3.5, 3, ("LIMITED", 0), True),
])
def test_nfl_extended_promotion_uses_current_spread_and_same_side_moneyline(tmp_path, opening, current, ml, expected):
    board = nfl_extended_capture(opening, current, ml)
    assert not is_favorite(track_nfl_extended(board, tmp_path, "18:00"))
    assert is_favorite(track_nfl_extended(board, tmp_path, "18:10")) is expected


def test_extended_promotion_requires_two_captures_under_revised_gate(tmp_path, monkeypatch):
    import red_fox_favorite as rf

    weak = nfl_extended_capture(10, 9.5, ("LIMITED", 0))
    # Seed the pending receipt written by the pre-release code.
    original = rf._apply_visibility_lock
    with monkeypatch.context() as patch:
        patch.setattr(rf, "_apply_visibility_lock",
                      lambda *args, **options: original(*args, **options, nfl_extended_promotion=False))
        assert not is_favorite(track_nfl_extended(weak, tmp_path, "18:00"))
    supported = nfl_extended_capture(10, 9.5, ("TOWARD", 3))
    assert not is_favorite(track_nfl_extended(supported, tmp_path, "18:10"))
    assert is_favorite(track_nfl_extended(supported, tmp_path, "18:20"))


def test_extended_promotion_gate_preserves_retention_and_checks_raw_reinstatement_and_whipsaw_restoration(tmp_path):
    neutral = ("LIMITED", 0)
    confirmed = ("TOWARD", 3)
    initial = nfl_extended_capture(10, 9.5, confirmed)
    assert is_favorite(track_nfl_extended(initial, tmp_path, "17:00", "17:10"))
    assert is_favorite(track_nfl_extended(nfl_extended_capture(10, 9.5, neutral), tmp_path, "17:20", "17:30"))

    removed = nfl_extended_capture(10, 9.5, neutral, bets=60, money=65)
    assert not is_favorite(track_nfl_extended(removed, tmp_path, "17:40", "17:50"))
    assert not is_favorite(track_nfl_extended(nfl_extended_capture(10, 9.5, neutral), tmp_path, "18:00", "18:10"))

    recovered = dict(path="Whipsaw", material_direction_changes=5, whipsaw_retention=1.0,
                     whipsaw_confirmation=True, whipsaw_confirmation_minutes=20)
    weak_recovery = nfl_extended_capture(10, 9.5, neutral, **recovered)
    assert not is_favorite(track_nfl_extended(weak_recovery, tmp_path, "18:20", "18:30"))
    strong_recovery = nfl_extended_capture(10, 9.5, confirmed, **recovered)
    assert not is_favorite(apply_red_fox_favorites(strong_recovery))
    applied = track_nfl_extended(strong_recovery, tmp_path, "18:40", "18:50")
    assert is_favorite(applied)
    assert "fully returned and held" in applied.iloc[0].favorite_reason


def test_extended_half_point_does_not_bypass_closing_window_material_move_gate(tmp_path):
    confirmed = nfl_extended_capture(10, 9.5, ("TOWARD", 3))
    checked = track_nfl_extended(confirmed, tmp_path, "20:25", "20:35")
    assert not is_favorite(checked)


def test_nfl_positive_spread_exception_is_blocked_by_moneyline_contradiction():
    arizona = side(
        "Arizona +9.5", "+9.5 (-110)", bets=35, money=38,
        open_line="+10.5 (-110)", line_move=1.0,
    )
    spread = market("nfl", "SPREAD", pair_for(arizona), game_id="az-lac", supported_side="Arizona +9.5")
    moneyline = market("nfl", "MONEYLINE", [
        side("Arizona", "+320", bets=35, money=38, reaction="Watch", direction="AGAINST", kpi=False, price_move=3),
        side("LA Chargers", "-400", bets=65, money=62, reaction="Follow", direction="TOWARD", kpi=False, price_move=3),
    ], game_id="az-lac", rank=2, supported_side="LA Chargers")
    assert not is_favorite(result([spread, moneyline]))


@pytest.mark.parametrize("sport", ["mlb", "nhl", "ufc"])
@pytest.mark.parametrize("price", [-165, 120])
def test_primary_moneyline_sports_and_boundaries_qualify(sport, price):
    candidate = side(
        "Candidate", f"{price:+d}",
        price_move=5.1 if sport == "mlb" and price > 0 else 3.1,
        open_line="+150" if sport == "mlb" and price > 0 else None,
    )
    opponent = side("Opponent", f"{-price:+d}", bets=65, money=70, reaction="Watch",
                    direction="AGAINST", kpi=False, action_type="OBSERVE ONLY")
    row = market(sport, "MONEYLINE", [candidate, opponent])
    if sport in {"ufc", "nhl"}:
        row["kickoff_iso"] = (
            "2026-09-07T20:00:00Z" if sport == "ufc" else "2026-09-07T12:00:00Z"
        )
    assert is_favorite(result([row]))


@pytest.mark.parametrize("price", [-166, 121, 125, 126])
def test_moneyline_outside_final_v1_range_is_rejected(price):
    candidate = side("Candidate", f"{price:+d}")
    opponent = side("Opponent", "+100", bets=65, money=70, reaction="Watch", direction="LIMITED", kpi=False)
    assert not is_favorite(result([market("mlb", "MONEYLINE", [candidate, opponent])]))


def florida_state_path_b(*, active_worsening=False, pressure_reaction="Freeze", pressure_direction="AGAINST"):
    candidate = side(
        "Florida State +3", "+3 (-115)", open_line="+3 (-110)", bets=23, money=25,
        reaction="Watch", direction="LIMITED", kpi=False, action_type="OBSERVE ONLY",
        path="Held", line_move=0, price_move=1.107, context="K3 | Whipsaw Recovered",
        active_worsening=active_worsening, evidence_role="Resistance Side", key_number_pinned="K3",
    )
    pressure = side(
        "SMU -3", "-3 (-105)", open_line="-3 (-110)", bets=81, money=75,
        reaction=pressure_reaction, direction=pressure_direction, kpi=False,
        action_type="OBSERVE ONLY", path="Held", line_move=0, price_move=1.162,
        context="K3 | Public Pressure | Whipsaw Recovered", evidence_role="Pressure Side",
        key_number_pinned="K3",
    )
    return candidate, pressure


def test_florida_state_key_three_recovered_freeze_without_confirmed_supported_side_is_not_favorite():
    candidate, pressure = florida_state_path_b()
    assert pressure["kpi_eligible"] is False
    assert pressure["action_type"] == "OBSERVE ONLY"
    assert pressure["key_number_pinned"] == "K3"
    frame = result([market("ncaaf", "SPREAD", [candidate, pressure], game_id="smu-fsu",
                           game="SMU @ Florida State", supported_side="")])
    assert not is_favorite(frame)


def test_freeze_resistance_path_qualifies_when_engine_confirms_the_fade_side():
    candidate, pressure = florida_state_path_b()
    candidate.update({
        "flagged_side": "Florida State +3.5", "action_side": "Florida State +3.5",
        "open_line": "+5 (-110)", "current_line": "+3.5 (-115)",
        "response_direction": "TOWARD", "line_move_abs": 1.5,
        "context_chips": "Market Move | Whipsaw Recovered",
    })
    pressure["kpi_eligible"] = True
    pressure["action_type"] = "FADE CANDIDATE"
    pressure["action_side"] = "Florida State +3.5"
    frame = result([market("ncaaf", "SPREAD", [candidate, pressure], game_id="smu-fsu",
                           game="SMU @ Florida State", supported_side="Florida State +3.5")])
    assert is_favorite(frame)
    assert frame.iloc[0].favorite_pathway == "low_support_freeze"
    assert frame.iloc[0].favorite_side == "Florida State +3.5"


def test_positive_secondary_moneyline_is_confirmation_only_when_team_gets_points():
    ml = market("nfl", "MONEYLINE", pair_for(side("Away", "+124")))
    spread = market("nfl", "SPREAD", pair_for(side("Away +3", "+3 (-110)")), rank=2)
    frame = result([ml, spread])
    assert not is_favorite(frame, 0)
    assert is_favorite(frame, 1)
    assert frame.iloc[1].favorite_side == "Away +3"


def test_ufc_freeze_path_is_not_favorite_eligible_but_movement_backed_contrarian_remains_eligible():
    protected = side("Underdog", "+110", bets=19, money=10, reaction="Watch", direction="LIMITED",
                     kpi=False, action_type="OBSERVE ONLY", path="Held", line_move=0, price_move=0)
    pressure = side("Favorite", "-130", bets=81, money=90, reaction="Freeze", direction="LIMITED",
                    action_type="FADE CANDIDATE", action_side="Underdog", path="Held",
                    evidence_role="Pressure Side", line_move=0, price_move=0)
    frozen = market("ufc", "MONEYLINE", [protected, pressure], supported_side="Underdog")
    frozen["kickoff_iso"] = "2026-09-07T20:00:00Z"
    assert not is_favorite(result([frozen]))
    contrarian = side("Underdog", "+110", bets=19, money=10, reaction="Contrarian",
                      direction="TOWARD", price_move=3.0)
    assert is_favorite(result([active_primary_moneyline(
        "ufc", contrarian, supported_side="Underdog",
    )]))


def test_ufc_and_nhl_require_strict_move_active_window_and_low_support_pathway():
    weak_ufc = side("UFC candidate", "+105", price_move=2.99)
    weak = active_primary_moneyline("ufc", weak_ufc, supported_side="UFC candidate")
    frame = result([weak])
    assert not is_favorite(frame)
    assert "3 implied-probability points" in frame.iloc[0].favorite_reason

    weak_nhl = side("NHL candidate", "+105", price_move=2.49)
    assert not is_favorite(result([active_primary_moneyline(
        "nhl", weak_nhl, supported_side="NHL candidate",
    )]))

    early = active_primary_moneyline(
        "ufc", side("Early fighter", "+105", price_move=3.5), supported_side="Early fighter",
    )
    early["kickoff_iso"] = "2026-09-08T20:01:00Z"
    frame = result([early])
    assert not is_favorite(frame)
    assert "T-36 hours" in frame.iloc[0].favorite_reason

    moderate = side("Moderate team", "-120", bets=52, money=50, reaction="Follow", price_move=5.0)
    assert not is_favorite(result([active_primary_moneyline(
        "nhl", moderate, supported_side="Moderate team",
    )]))


def test_nhl_freeze_without_movement_remains_watch_only():
    protected = side(
        "NY Rangers", "+114", bets=8, money=4, reaction="Watch", direction="LIMITED",
        kpi=False, action_type="OBSERVE ONLY", path="Held", line_move=0, price_move=0,
        evidence_role="Resistance Side",
    )
    pressure = side(
        "BOS Bruins", "-135", bets=92, money=96, reaction="Freeze", direction="LIMITED",
        action_type="FADE CANDIDATE", action_side="NY Rangers", path="Held",
        line_move=0, price_move=0, evidence_role="Pressure Side",
    )
    row = market("nhl", "MONEYLINE", [pressure, protected], supported_side="NY Rangers")
    row["kickoff_iso"] = "2026-09-07T12:00:00Z"
    frame = result([row])
    assert not is_favorite(frame)
    assert "low-support, movement-backed Contrarian pathway" in frame.iloc[0].favorite_reason


def test_ufc_and_nhl_apply_strict_recovered_whipsaw_limits():
    for sport in ("ufc", "nhl"):
        weak_retention = side(
            "Candidate", "+105", price_move=4.0, path="Whipsaw",
            context="Whipsaw Recovered", whipsaw_retention=0.79,
        )
        assert not is_favorite(result([active_primary_moneyline(
            sport, weak_retention, supported_side="Candidate",
        )]))
        too_many_turns = side(
            "Candidate", "+105", price_move=4.0, path="Whipsaw",
            context="Whipsaw Recovered", whipsaw_retention=0.9,
            material_direction_changes=3,
        )
        assert not is_favorite(result([active_primary_moneyline(
            sport, too_many_turns, supported_side="Candidate",
        )]))
        recovered = side(
            "Candidate", "+105", price_move=4.0, path="Whipsaw",
            context="Whipsaw Recovered", whipsaw_retention=0.8,
            material_direction_changes=2,
        )
        assert is_favorite(result([active_primary_moneyline(
            sport, recovered, supported_side="Candidate",
        )]))


@pytest.mark.parametrize("candidate_change,pressure_change", [
    ({"return_toward_open": True}, {}),
    ({}, {"return_toward_open": True}),
    ({"line_dir_changes": 5}, {}),
    ({}, {"line_dir_changes": 5}),
])
def test_freeze_favorite_rejects_retracement_and_excessive_price_churn(candidate_change, pressure_change):
    candidate = side("Underdog", "+110", bets=19, money=10, reaction="Watch", direction="LIMITED",
                     kpi=False, action_type="OBSERVE ONLY", path="Held", line_move=0, price_move=0,
                     evidence_role="Resistance Side", **candidate_change)
    pressure = side("Favorite", "-130", bets=81, money=90, reaction="Freeze", direction="LIMITED",
                    action_type="FADE CANDIDATE", action_side="Underdog", path="Held",
                    line_move=0, price_move=0, evidence_role="Pressure Side", **pressure_change)
    assert not is_favorite(result([market("mlb", "MONEYLINE", [candidate, pressure], supported_side="Underdog")]))


def test_freeze_favorite_requires_strong_pressure_and_persistent_resistance():
    candidate = side("Underdog", "-105", bets=19, money=10, reaction="Watch", direction="LIMITED",
                     kpi=False, action_type="OBSERVE ONLY", path="", line_move=0, price_move=2.6,
                     evidence_role="Resistance Side", open_line="+110")
    pressure = side("Favorite", "-130", bets=81, money=90, reaction="Freeze", direction="AGAINST",
                    action_type="FADE CANDIDATE", action_side="Underdog", path="",
                    line_move=0, price_move=2.6, evidence_role="Pressure Side")
    assert is_favorite(result([market("mlb", "MONEYLINE", [candidate, pressure], supported_side="Underdog")]))
    weak_pressure = dict(pressure, bets_pct=79)
    assert not is_favorite(result([market("mlb", "MONEYLINE", [candidate, weak_pressure], supported_side="Underdog")]))
    small_move = dict(pressure, price_move_pct=2.4)
    assert not is_favorite(result([market("mlb", "MONEYLINE", [candidate, small_move], supported_side="Underdog")]))


def test_non_ncaaf_tracking_remains_v5_and_history_is_append_only(tmp_path):
    assert CONFIG.version == "red_fox_favorite_v5"
    assert CONFIG.ncaaf_version == "red_fox_favorite_v8"
    assert CONFIG.ufc_version == "red_fox_favorite_ufc_v1"
    assert CONFIG.nhl_version == "red_fox_favorite_nhl_v1"
    legacy = result([market("mlb", "MONEYLINE", pair_for(side("Away", "+115", open_line="+150", price_move=6.0)))])
    update_favorite_tracking(legacy, tmp_path, as_of="2026-09-06T20:00:00Z")
    newly_ineligible = legacy.copy()
    newly_ineligible["red_fox_favorite"] = "false"
    newly_ineligible["favorite_state"] = "not_qualified"
    update_favorite_tracking(newly_ineligible, tmp_path, as_of="2026-09-06T20:01:00Z")
    ledger = pd.read_csv(tmp_path / "red_fox_favorite_tracking.csv", dtype=str, keep_default_na=False)
    assert ledger.favorite_state.tolist() == ["qualified", "not_qualified"]
    assert ledger.favorite_rule_version.tolist() == ["red_fox_favorite_v5", "red_fox_favorite_v5"]
    shadow = pd.read_csv(tmp_path / "red_fox_favorite_shadow.csv", dtype=str, keep_default_na=False)
    assert shadow.candidate_decision.tolist() == ["accepted", "rejected"]
    assert shadow.candidate_side.tolist() == ["Away", "Away"]
    assert shadow.minutes_before_start.tolist() == ["", ""]


def test_mlb_plus_money_requires_crossing_minus_or_five_probability_points():
    weak = side("WAS Nationals", "+108", open_line="+123", price_move=3.24)
    assert not is_favorite(result([market("mlb", "MONEYLINE", pair_for(weak), supported_side="WAS Nationals")]))

    strong = side("Large move dog", "+115", open_line="+150", price_move=6.09)
    assert is_favorite(result([market("mlb", "MONEYLINE", pair_for(strong), supported_side="Large move dog")]))

    crossed = side("Crossed favorite", "-101", open_line="+123", price_move=5.41)
    assert is_favorite(result([market("mlb", "MONEYLINE", pair_for(crossed), supported_side="Crossed favorite")]))

    partial_retrace = side(
        "Partial retrace", "-108", open_line="+109", price_move=4.06,
        path="Whipsaw", whipsaw_retention=0.8,
    )
    assert not is_favorite(result([
        market("mlb", "MONEYLINE", pair_for(partial_retrace), supported_side="Partial retrace")
    ]))

    recovered = side(
        "Recovered move", "-104", open_line="+111", price_move=3.59,
        path="Whipsaw", context="Whipsaw Recovered",
    )
    assert is_favorite(result([
        market("mlb", "MONEYLINE", pair_for(recovered), supported_side="Recovered move")
    ]))

    same_shape_nhl = side("NHL underdog", "+108", open_line="+123", price_move=3.24)
    assert is_favorite(result([active_primary_moneyline(
        "nhl", same_shape_nhl, supported_side="NHL underdog",
    )]))


def test_similar_splits_without_resistance_or_protection_do_not_qualify():
    candidate, pressure = florida_state_path_b(pressure_reaction="Follow", pressure_direction="TOWARD")
    candidate["response_direction"] = "AGAINST"
    assert not is_favorite(result([market("nfl", "SPREAD", [candidate, pressure])]))


def test_path_b_active_destructive_reversal_does_not_qualify():
    candidate, pressure = florida_state_path_b(active_worsening=True)
    assert not is_favorite(result([market("ncaaf", "SPREAD", [candidate, pressure])]))


def test_path_b_material_moneyline_contradiction_does_not_qualify():
    candidate, pressure = florida_state_path_b()
    spread = market("ncaaf", "SPREAD", [candidate, pressure], game_id="smu-fsu", game="SMU @ Florida State")
    moneyline = market("ncaaf", "MONEYLINE", [
        side("Florida State", "+120", bets=23, money=25, reaction="Watch", direction="AGAINST", kpi=False, price_move=3.0),
        side("SMU", "-140", bets=77, money=75, reaction="Follow", direction="TOWARD", kpi=False, price_move=3.0),
    ], game_id="smu-fsu", game="SMU @ Florida State", rank=2)
    assert not is_favorite(result([spread, moneyline]))


def test_moderate_support_movement_without_directional_market_read_is_not_favorite():
    candidate = side("Confirming side -3", "-3 (-110)", bets=55, money=52,
                     reaction="Watch", direction="TOWARD", kpi=False, line_move=1.0)
    opponent = side("Other side +3", "+3 (-110)", bets=45, money=48,
                    reaction="Watch", direction="AGAINST", kpi=False)
    frame = result([market("ncaaf", "SPREAD", [candidate, opponent], supported_side="")])
    assert not is_favorite(frame)


def test_favorite_requires_supported_side_to_match_the_qualified_side():
    candidate = side("Away +3", "+3 (-110)")
    opponent = side("Home -3", "-3 (-110)", bets=65, money=70, reaction="Watch",
                    direction="AGAINST", kpi=False, action_type="OBSERVE ONLY")
    assert not is_favorite(result([market("nfl", "SPREAD", [candidate, opponent], supported_side="")]))
    assert not is_favorite(result([market("nfl", "SPREAD", [candidate, opponent], supported_side="Home -3")]))
    assert is_favorite(result([market("nfl", "SPREAD", [candidate, opponent], supported_side="Away +3")]))


def test_directional_integrity_audit_reports_favorite_without_green_side():
    candidate = side("Away +3", "+3 (-110)")
    opponent = side("Home -3", "-3 (-110)", bets=65, money=70, reaction="Watch",
                    direction="AGAINST", kpi=False, action_type="OBSERVE ONLY")
    legacy = pd.DataFrame([market("nfl", "SPREAD", [candidate, opponent], supported_side="")])
    legacy["red_fox_favorite"] = "true"
    legacy["favorite_side"] = "Away +3"
    report = audit_directional_integrity(legacy)
    assert report["red_fox_favorites"] == 1
    assert report["favorites_without_supported_side"] == 1
    assert report["favorites_on_different_supported_side"] == 0
    assert report["anomalies"][0]["issue"] == "Favorite has no confirmed supported side"


def test_directional_integrity_audit_accepts_an_empty_board():
    report = audit_directional_integrity(pd.DataFrame(columns=["market_display", "market_sides"]))
    assert report["published_markets"] == 0
    assert report["red_fox_favorites"] == 0
    assert not report["anomalies"]


def test_heavy_public_follow_and_nonmeaningful_move_do_not_qualify():
    heavy = side("Public side -3", "-3 (-110)", bets=75, money=80, reaction="Follow", kpi=True)
    other = side("Other +3", "+3 (-110)", bets=25, money=20, reaction="Watch", direction="AGAINST", kpi=False)
    assert not is_favorite(result([market("ncaaf", "SPREAD", [heavy, other])]))
    moderate = side("Balanced -3", "-3 (-110)", bets=55, money=55, reaction="Watch",
                    direction="TOWARD", kpi=False, line_move=0.25, price_move=1.0)
    other = side("Balanced +3", "+3 (-110)", bets=45, money=45, reaction="Watch", direction="LIMITED", kpi=False)
    assert not is_favorite(result([market("nba", "SPREAD", [moderate, other])]))


def test_secondary_moneyline_uses_spread_size_gate_and_routes_point_receivers_to_spread():
    ml = market("nfl", "MONEYLINE", pair_for(side("Away", "+120")))
    spread4 = market("nfl", "SPREAD", pair_for(side("Away +4", "+4 (-110)")), rank=2)
    routed = result([ml, spread4])
    assert not is_favorite(routed, 0)
    assert is_favorite(routed, 1)
    spread45 = market("nfl", "SPREAD", pair_for(side("Away +4.5", "+4.5 (-110)")), rank=2)
    assert not is_favorite(result([ml, spread45]), 0)


def test_secondary_moneyline_can_remain_favorite_when_team_is_laying_points():
    ml = market("ncaab", "MONEYLINE", pair_for(side("Home", "-120")))
    spread = market(
        "ncaab", "SPREAD",
        pair_for(side("Home -2", "-2 (-110)", open_line="-0.5 (-110)", line_move=1.5)),
        rank=2,
    )
    frame = result([ml, spread])
    assert is_favorite(frame, 0)
    assert not is_favorite(frame, 1)
    assert frame.iloc[0].favorite_rule_version == "red_fox_favorite_basketball_v2"


@pytest.mark.parametrize("sport", ["nba", "ncaab"])
def test_basketball_point_receiver_is_recorded_once_on_the_spread(sport):
    spread = market(sport, "SPREAD", [
        side("Away +2.5", "+2.5 (-110)", open_line="+4 (-110)", line_move=1.5),
        side("Home -2.5", "-2.5 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id=f"{sport}-dog", supported_side="Away +2.5")
    moneyline = market(sport, "MONEYLINE", [
        side("Away", "+115", open_line="+130", price_move=3.0),
        side("Home", "-135", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id=f"{sport}-dog", rank=2, supported_side="Away")

    frame = result([spread, moneyline])

    assert frame.red_fox_favorite.tolist() == ["true", "false"]
    assert "receiving points" in frame.iloc[0].favorite_reason
    assert frame.red_fox_favorite.map(lambda value: value == "true").sum() == 1


@pytest.mark.parametrize("sport", ["nba", "ncaab"])
def test_basketball_team_laying_points_is_recorded_once_on_moneyline(sport):
    moneyline = market(sport, "MONEYLINE", [
        side("Home", "-140", open_line="-120", price_move=3.0),
        side("Away", "+120", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id=f"{sport}-favorite", supported_side="Home")
    spread = market(sport, "SPREAD", [
        side("Home -2.5", "-2.5 (-110)", open_line="-1 (-110)", line_move=1.5),
        side("Away +2.5", "+2.5 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id=f"{sport}-favorite", rank=2, supported_side="Home -2.5")

    frame = result([moneyline, spread])

    assert frame.red_fox_favorite.tolist() == ["true", "false"]
    assert "laying points" in frame.iloc[0].favorite_reason
    assert frame.red_fox_favorite.map(lambda value: value == "true").sum() == 1


def test_basketball_short_favorite_moneyline_can_qualify_without_spread_movement():
    moneyline = market("nba", "MONEYLINE", [
        side("Home", "-135", open_line="-115", price_move=3.0),
        side("Away", "+115", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-short", supported_side="Home")
    spread = market("nba", "SPREAD", [
        side("Home -1.5", "-1.5 (-110)", line_move=0),
        side("Away +1.5", "+1.5 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-short", rank=2, supported_side="Home -1.5")

    frame = result([moneyline, spread])

    assert frame.red_fox_favorite.tolist() == ["true", "false"]
    assert "no spread movement is required" in frame.iloc[0].favorite_reason


def test_basketball_spread_signal_translates_without_second_full_moneyline_gate():
    moneyline = market("nba", "MONEYLINE", [
        side("Home", "-140", open_line="-135", price_move=1.0,
             reaction="Watch", kpi=False, action_type="OBSERVE ONLY"),
        side("Away", "+120", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-translate", supported_side="Home")
    spread = market("nba", "SPREAD", [
        side("Home -2.5", "-2.5 (-110)", open_line="-1 (-110)", line_move=1.5),
        side("Away +2.5", "+2.5 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-translate", rank=2, supported_side="Home -2.5")

    frame = result([moneyline, spread])

    assert frame.red_fox_favorite.tolist() == ["true", "false"]
    assert frame.iloc[0].favorite_side == "Home"
    assert "1.5-point-or-greater spread signal" in frame.iloc[0].favorite_reason


def test_basketball_short_favorite_exception_keeps_meaningful_moneyline_threshold():
    moneyline = market("nba", "MONEYLINE", [
        side("Home", "-130", open_line="-125", price_move=1.0),
        side("Away", "+110", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-short-weak", supported_side="Home")
    spread = market("nba", "SPREAD", [
        side("Home -1.5", "-1.5 (-110)", line_move=0),
        side("Away +1.5", "+1.5 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-short-weak", rank=2, supported_side="Home -1.5")

    frame = result([moneyline, spread])

    assert frame.red_fox_favorite.tolist() == ["false", "false"]
    assert "2.5 implied-probability points" in frame.iloc[0].favorite_reason


def test_basketball_spread_and_price_windows_exclude_heavy_extremes():
    dog_ml = market("nba", "MONEYLINE", [
        side("Dog", "+300", open_line="+330", price_move=1.0),
        side("Favorite", "-400", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-dog-window", rank=2, supported_side="Dog")
    dog_eight = market("nba", "SPREAD", [
        side("Dog +8", "+8 (-110)", open_line="+9.5 (-110)", line_move=1.5),
        side("Favorite -8", "-8 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-dog-window", supported_side="Dog +8")
    assert is_favorite(result([dog_eight, dog_ml]), 0)

    dog_too_large = dict(dog_eight)
    dog_too_large["market_sides"] = json.dumps([
        side("Dog +8.5", "+8.5 (-110)", open_line="+10 (-110)", line_move=1.5),
        side("Favorite -8.5", "-8.5 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ])
    dog_too_large["supported_side"] = "Dog +8.5"
    assert not is_favorite(result([dog_too_large, dog_ml]), 0)

    expensive_ml = market("nba", "MONEYLINE", [
        side("Home", "-170", open_line="-160", price_move=1.0),
        side("Away", "+145", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-price-window", supported_side="Home")
    favorite_spread = market("nba", "SPREAD", [
        side("Home -4", "-4 (-110)", open_line="-2.5 (-110)", line_move=1.5),
        side("Away +4", "+4 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-price-window", rank=2, supported_side="Home -4")
    assert result([expensive_ml, favorite_spread]).red_fox_favorite.eq("false").all()


def test_basketball_uses_normal_two_capture_protection_against_one_cycle_falloff(tmp_path):
    kickoff = "2026-09-07T20:00:00Z"
    confirming_ml = market("nba", "MONEYLINE", [
        side("Away", "+135", open_line="+145", price_move=1.0),
        side("Home", "-155", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-stable", rank=2, supported_side="Away")
    qualifying_spread = market("nba", "SPREAD", [
        side("Away +3", "+3 (-110)", open_line="+4.5 (-110)", line_move=1.5),
        side("Home -3", "-3 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-stable", supported_side="Away +3")
    for row in (qualifying_spread, confirming_ml):
        row["kickoff_iso"] = kickoff

    for captured in ("2026-09-06T18:00:00Z", "2026-09-06T18:15:00Z"):
        board = apply_red_fox_favorites(pd.DataFrame([qualifying_spread, confirming_ml]), as_of=captured)
        published = track_fresh_capture(board, tmp_path, as_of=captured)
    assert published.loc[published.market_display.eq("SPREAD"), "red_fox_favorite"].iloc[0] == "true"

    weak_spread = dict(qualifying_spread)
    weak_spread["market_sides"] = json.dumps([
        side("Away +3.5", "+3.5 (-110)", open_line="+4.5 (-110)", line_move=1.0),
        side("Home -3.5", "-3.5 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ])
    weak_spread["supported_side"] = "Away +3.5"
    board = apply_red_fox_favorites(
        pd.DataFrame([weak_spread, confirming_ml]), as_of="2026-09-06T18:30:00Z",
    )
    published = track_fresh_capture(board, tmp_path, as_of="2026-09-06T18:30:00Z")

    assert published.loc[published.market_display.eq("SPREAD"), "red_fox_favorite"].iloc[0] == "true"
    assert "single nonqualifying capture" in published.loc[
        published.market_display.eq("SPREAD"), "favorite_reason"
    ].iloc[0]


def test_basketball_requires_full_spread_move_and_moneyline_confirmation():
    weak_spread = market("nba", "SPREAD", [
        side("Away +3", "+3 (-110)", open_line="+4 (-110)", line_move=1.0),
        side("Home -3", "-3 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-gates", supported_side="Away +3")
    moneyline = market("nba", "MONEYLINE", [
        side("Away", "+125", open_line="+145", price_move=3.0),
        side("Home", "-145", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ], game_id="nba-gates", rank=2, supported_side="Away")
    weak = result([weak_spread, moneyline])
    assert not is_favorite(weak, 0)
    assert "1.5-point spread move" in weak.iloc[0].favorite_reason

    strong_spread = dict(weak_spread)
    strong_spread["market_sides"] = json.dumps([
        side("Away +2.5", "+2.5 (-110)", open_line="+4 (-110)", line_move=1.5),
        side("Home -2.5", "-2.5 (-110)", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ])
    strong_spread["supported_side"] = "Away +2.5"
    unsupported_ml = dict(moneyline)
    unsupported_ml["market_sides"] = json.dumps([
        side("Away", "+125", open_line="+145", price_move=3.0, direction="LIMITED"),
        side("Home", "-145", bets=65, money=70, reaction="Watch",
             direction="AGAINST", kpi=False, action_type="OBSERVE ONLY"),
    ])
    no_confirmation = result([strong_spread, unsupported_ml])
    assert not is_favorite(no_confirmation, 0)
    assert "confirming moneyline support" in no_confirmation.iloc[0].favorite_reason


def test_confirmed_short_football_favorite_uses_moneyline_instead_of_spread():
    jaguars_ml = side(
        "JAX Jaguars", "-162", open_line="-118", bets=25, money=19,
        path="Whipsaw", price_move=7.704, return_toward_open=True,
        line_dir_changes=6, material_direction_changes=1,
        whipsaw_retention=0.9307, whipsaw_confirmation_minutes=30.029,
        max_excursion=8.278,
    )
    patriots_ml = side(
        "NE Patriots", "+136", bets=75, money=81, reaction="Freeze",
        direction="AGAINST", kpi=False, action_type="OBSERVE ONLY",
        path="Whipsaw", price_move=8.122,
    )
    jaguars_spread = side(
        "JAX Jaguars -3", "-3 (-105)", open_line="-1.5 (-105)",
        bets=27, money=21, line_move=1.5,
    )
    patriots_spread = side(
        "NE Patriots +3", "+3 (-115)", bets=73, money=79,
        reaction="Freeze", direction="AGAINST", kpi=False,
        action_type="OBSERVE ONLY",
    )
    frame = result([
        market("nfl", "MONEYLINE", [jaguars_ml, patriots_ml], game_id="jags", supported_side="JAX Jaguars"),
        market("nfl", "SPREAD", [jaguars_spread, patriots_spread], game_id="jags", rank=2,
               supported_side="JAX Jaguars -3"),
    ])

    assert frame.loc[frame.market_display.eq("MONEYLINE"), "red_fox_favorite"].iloc[0] == "true"
    assert frame.loc[frame.market_display.eq("MONEYLINE"), "favorite_side"].iloc[0] == "JAX Jaguars"
    assert frame.loc[frame.market_display.eq("MONEYLINE"), "favorite_cross_market_state"].iloc[0] == "confirmation"
    assert frame.loc[frame.market_display.eq("SPREAD"), "red_fox_favorite"].iloc[0] == "false"
    assert "safer win condition" in frame.loc[frame.market_display.eq("MONEYLINE"), "favorite_reason"].iloc[0]


def test_short_football_favorite_keeps_spread_when_moneyline_is_outside_price_band():
    favorite_ml = side("Home", "-166", bets=25, money=19)
    dog_ml = side("Away", "+140", bets=75, money=81, reaction="Watch", direction="AGAINST", kpi=False)
    favorite_spread = side("Home -3", "-3 (-110)", open_line="-1.5 (-110)", bets=27, money=21, line_move=1.5)
    dog_spread = side("Away +3", "+3 (-110)", bets=73, money=79, reaction="Watch", direction="AGAINST", kpi=False)
    frame = result([
        market("nfl", "MONEYLINE", [favorite_ml, dog_ml], game_id="expensive", supported_side="Home"),
        market("nfl", "SPREAD", [favorite_spread, dog_spread], game_id="expensive", rank=2, supported_side="Home -3"),
    ])

    assert frame.loc[frame.market_display.eq("MONEYLINE"), "red_fox_favorite"].iloc[0] == "false"
    assert frame.loc[frame.market_display.eq("SPREAD"), "red_fox_favorite"].iloc[0] == "true"


def test_confirmed_market_translation_is_atomic_inside_closing_review_window(tmp_path: Path):
    kickoff = "2026-09-06T21:00:00Z"
    spread = market("nfl", "SPREAD", [
        side("Home -3", "-3 (-105)", open_line="-1.5 (-105)", bets=27, money=21, line_move=1.5),
        side("Away +3", "+3 (-115)", bets=73, money=79, reaction="Watch", direction="AGAINST", kpi=False),
    ], game_id="atomic", supported_side="Home -3")
    confirming_only_ml = market("nfl", "MONEYLINE", [
        side("Home", "-162", open_line="-118", bets=25, money=19, reaction="Watch", kpi=False, price_move=7.7),
        side("Away", "+136", bets=75, money=81, reaction="Watch", direction="AGAINST", kpi=False),
    ], game_id="atomic", rank=2, supported_side="Home")
    for row in (spread, confirming_only_ml):
        row["kickoff_iso"] = kickoff

    for captured in ("2026-09-06T19:20:00Z", "2026-09-06T19:30:00Z"):
        initial = apply_red_fox_favorites(pd.DataFrame([spread, confirming_only_ml]), as_of=captured)
        published = track_fresh_capture(initial, tmp_path, as_of=captured)
    assert published.loc[published.market_display.eq("SPREAD"), "red_fox_favorite"].iloc[0] == "true"

    qualifying_ml = dict(confirming_only_ml)
    qualifying_ml["market_sides"] = json.dumps([
        side(
            "Home", "-162", open_line="-118", bets=25, money=19,
            path="Whipsaw", price_move=7.7, return_toward_open=True,
            line_dir_changes=6, material_direction_changes=1,
            whipsaw_retention=0.93, whipsaw_confirmation_minutes=30,
            max_excursion=8.2,
        ),
        side("Away", "+136", bets=75, money=81, reaction="Watch", direction="AGAINST", kpi=False),
    ])
    translated = apply_red_fox_favorites(
        pd.DataFrame([spread, qualifying_ml]), as_of="2026-09-06T20:30:00Z",
    )
    published = track_fresh_capture(translated, tmp_path, as_of="2026-09-06T20:30:00Z")

    assert published.loc[published.market_display.eq("MONEYLINE"), "red_fox_favorite"].iloc[0] == "true"
    assert published.loc[published.market_display.eq("SPREAD"), "red_fox_favorite"].iloc[0] == "false"


def test_negative_money_football_favorite_requires_strong_cross_market_final_state():
    texas_ml = market("ncaaf", "MONEYLINE", [
        side("Texas", "-142", bets=39, money=45, path="Whipsaw", line_dir_changes=13,
             return_toward_open=True),
        side("Ohio State", "+105", bets=61, money=55, reaction="Watch", direction="AGAINST", kpi=False),
    ], game_id="texas", game="Ohio State @ Texas", supported_side="Texas")
    texas_spread = market("ncaaf", "SPREAD", [
        side("Texas -2.5", "-2.5 (-112)", bets=49, money=60, path="Whipsaw", line_dir_changes=13,
             return_toward_open=True),
        side("Ohio State +2.5", "+2.5 (-108)", bets=51, money=40, reaction="Watch", direction="AGAINST", kpi=False),
    ], game_id="texas", game="Ohio State @ Texas", rank=2, supported_side="Texas -2.5")
    assert not is_favorite(result([texas_ml, texas_spread]), 0)

    houston_ml = market("nfl", "MONEYLINE", [
        side("HOU Texans", "-110", bets=24, money=27),
        side("BUF Bills", "+100", bets=76, money=73, reaction="Watch", direction="AGAINST", kpi=False),
    ], game_id="houston", game="BUF Bills @ HOU Texans", supported_side="HOU Texans")
    houston_spread = market("nfl", "SPREAD", [
        side("HOU Texans -1.5", "-1.5 (+102)", bets=24, money=28),
        side("BUF Bills +1.5", "+1.5 (-122)", bets=76, money=72, reaction="Watch", direction="AGAINST", kpi=False),
    ], game_id="houston", game="BUF Bills @ HOU Texans", rank=2, supported_side="HOU Texans -1.5")
    assert is_favorite(result([houston_ml, houston_spread]), 0)


def test_ncaaf_unresolved_whipsaw_does_not_qualify_even_when_point_taking():
    candidate = side("Appalachian State +6.5", "+6.5 (-108)", bets=41, money=19, path="Whipsaw")
    opponent = side("East Carolina -6.5", "-6.5 (-112)", bets=59, money=81,
                    reaction="Watch", direction="AGAINST", kpi=False)
    assert not is_favorite(result([market("ncaaf", "SPREAD", [candidate, opponent],
                                          game="Appalachian State @ East Carolina")]))


def test_positive_secondary_moneyline_is_not_published_at_pickem():
    ml = market("nba", "MONEYLINE", pair_for(side("Away", "+105")))
    spread = market("nba", "SPREAD", pair_for(side("Away PK", "PK (-110)")), rank=2)
    frame = result([ml, spread])
    assert not is_favorite(frame, 0)
    assert not is_favorite(frame, 1)


@pytest.mark.parametrize("direction,price_move,expected,state", [
    ("TOWARD", 3.0, True, "confirmation"),
    ("LIMITED", 1.0, True, "neutral"),
    ("AGAINST", 3.0, False, ""),
])
def test_corresponding_moneyline_confirmation_neutral_and_contradiction(direction, price_move, expected, state):
    spread = market("nfl", "SPREAD", pair_for(side("Away +3", "+3 (-110)")))
    away_ml = side("Away", "+120", bets=35, money=30, reaction="Watch", direction=direction,
                   kpi=False, price_move=price_move)
    home_ml = side("Home", "-140", bets=65, money=70, reaction="Watch", direction="LIMITED", kpi=False)
    ml = market("nfl", "MONEYLINE", [away_ml, home_ml], rank=2)
    frame = result([spread, ml])
    assert is_favorite(frame, 0) is expected
    assert frame.iloc[0].favorite_cross_market_state == state


def test_corresponding_moneyline_can_confirm_outside_its_own_favorite_range():
    spread = market(
        "ncaab", "SPREAD",
        pair_for(side("Away +4", "+4 (-110)", open_line="+5.5 (-110)", line_move=1.5)),
    )
    ml = market("ncaab", "MONEYLINE", [
        side("Away", "+180", direction="TOWARD", price_move=3.0),
        side("Home", "-220", bets=65, money=70, reaction="Watch", direction="AGAINST", kpi=False),
    ], rank=2)
    frame = result([spread, ml])
    assert is_favorite(frame, 0)
    assert frame.iloc[0].favorite_cross_market_state == "confirmation"
    assert not is_favorite(frame, 1)


def test_path_aware_whipsaw_allows_intact_or_recovered_but_not_erased_move():
    intact = side("Away +6", "+6 (-110)", path="Whipsaw", direction="TOWARD")
    assert is_favorite(result([market("nfl", "SPREAD", pair_for(intact))]))
    recovered = side("Away +6", "+6 (-110)", path="One-Way", context="Whipsaw Recovered")
    assert is_favorite(result([market("nfl", "SPREAD", pair_for(recovered))]))
    erased = side("Away +7", "+7 (-110)", path="Whipsaw", direction="LIMITED")
    assert not is_favorite(result([market("nfl", "SPREAD", pair_for(erased))]))
    worsening = side("Away +6", "+6 (-110)", path="Whipsaw", direction="TOWARD", active_worsening=True)
    assert not is_favorite(result([market("nfl", "SPREAD", pair_for(worsening))]))


@pytest.mark.parametrize("change", [
    {"whipsaw_retention_ratio": 0.649},
    {"material_direction_changes": 4},
    {"whipsaw_confirmation_ready": False},
    {"whipsaw_confirmation_minutes": 9.9},
])
def test_partial_whipsaw_requires_retention_limited_churn_and_confirmation(change):
    candidate = side("Away +6", "+6 (-110)", path="Whipsaw", direction="TOWARD")
    candidate.update(change)
    assert not is_favorite(result([market("nfl", "SPREAD", pair_for(candidate))]))


def test_partial_whipsaw_can_retrace_when_most_of_the_move_remains_and_holds():
    candidate = side(
        "Away +6", "+6 (-110)", path="Whipsaw", direction="TOWARD",
        return_toward_open=True, whipsaw_retention=0.9,
        material_direction_changes=1, whipsaw_confirmation_minutes=30,
    )
    assert is_favorite(result([market("nfl", "SPREAD", pair_for(candidate))]))


def test_recovered_whipsaw_remains_eligible_but_return_to_open_is_universally_disqualifying():
    recovered = side("Away +6", "+6 (-110)", context="Whipsaw Recovered")
    assert is_favorite(result([market("nfl", "SPREAD", pair_for(recovered))]))
    recovered["return_toward_open"] = True
    assert not is_favorite(result([market("nfl", "SPREAD", pair_for(recovered))]))


def test_nfl_freeze_relaxation_is_shadow_only_and_requires_all_shadow_gates(tmp_path: Path):
    candidate = side(
        "New Orleans +7", "+7 (-110)", bets=23, money=17, reaction="Watch",
        direction="LIMITED", kpi=False, action_type="OBSERVE ONLY", path="Held", line_move=0,
        key_number_pinned="K7", evidence_role="Resistance Side",
    )
    pressure = side(
        "Detroit -7", "-7 (-110)", bets=77, money=83, reaction="Freeze",
        direction="LIMITED", kpi=False, action_type="OBSERVE ONLY", path="Held", line_move=0,
        key_number_pinned="K7", evidence_role="Pressure Side",
    )
    row = market("nfl", "SPREAD", [candidate, pressure], supported_side="")
    frame = result([row])
    assert not is_favorite(frame)
    assert frame.iloc[0].favorite_shadow_freeze_eligible == "true"
    assert frame.iloc[0].favorite_shadow_freeze_side == "New Orleans +7"
    update_favorite_tracking(frame, tmp_path, as_of="2026-09-06T20:00:00Z")
    shadow = pd.read_csv(tmp_path / "red_fox_favorite_shadow.csv", dtype=str, keep_default_na=False)
    assert shadow.iloc[0].candidate_decision == "shadow_eligible"
    assert shadow.iloc[0].shadow_cohort == "nfl_freeze_75_79"

    for change in ({"bets_pct": 74}, {"money_pct": 79}, {"key_number_pinned": ""}):
        changed_pressure = dict(pressure, **change)
        blocked = result([market("nfl", "SPREAD", [candidate, changed_pressure], supported_side="")])
        assert blocked.iloc[0].favorite_shadow_freeze_eligible != "true"

    spread = market("nfl", "SPREAD", [candidate, pressure], game_id="no-det", supported_side="")
    moneyline = market("nfl", "MONEYLINE", [
        side("New Orleans", "+240", bets=23, money=17, reaction="Watch", direction="AGAINST", kpi=False, price_move=3),
        side("Detroit", "-290", bets=77, money=83, reaction="Follow", direction="TOWARD", kpi=False, price_move=3),
    ], game_id="no-det", rank=2, supported_side="Detroit")
    contradicted = result([spread, moneyline])
    assert contradicted.iloc[0].favorite_shadow_freeze_eligible != "true"


@pytest.mark.parametrize("changes", [
    {"clean": False}, {"observations": 2}, {"context": "Market Lag"},
])
def test_data_quality_history_and_market_lag_block(changes):
    candidate = side("Away +3", "+3 (-110)", **changes)
    assert not is_favorite(result([market("nfl", "SPREAD", pair_for(candidate))]))


def test_totals_are_never_favorite_eligible():
    assert not is_favorite(result([market("nfl", "TOTAL", pair_for(side("Under 45", "U 45 (-110)")))]))


def test_rank_and_row_order_are_unchanged():
    normal = market("nfl", "TOTAL", pair_for(side("Under 45", "U 45 (-110)")), game_id="1", rank=1)
    favorite = market("mlb", "MONEYLINE", pair_for(side("Away", "+120")), game_id="2", rank=8)
    frame = result([normal, favorite])
    assert frame.board_rank.tolist() == [1, 8]
    assert frame.game_id.tolist() == ["1", "2"]


def test_tracking_persists_first_qualification_and_records_subsequent_snapshots(tmp_path: Path):
    frame = result([market("mlb", "MONEYLINE", pair_for(side("Away", "-105", open_line="+120", price_move=5.0)))])
    first = update_favorite_tracking(frame, tmp_path, as_of="2026-09-06T20:00:00Z")
    later = apply_red_fox_favorites(frame.drop(columns=[column for column in frame if column.startswith("favorite_") or column == "red_fox_favorite"]), as_of="2026-09-06T20:01:00Z")
    second = update_favorite_tracking(later, tmp_path, as_of="2026-09-06T20:01:00Z")
    assert second.iloc[0].favorite_first_qualified_at == first.iloc[0].favorite_first_qualified_at
    ledger = pd.read_csv(tmp_path / "red_fox_favorite_tracking.csv", dtype=str)
    assert len(ledger) == 2
    assert set(ledger.favorite_rule_version) == {CONFIG.version}


def test_tracking_retains_full_favorite_handoff_candidate_after_board_disappearance(tmp_path: Path):
    source = market("ncaaf", "SPREAD", pair_for(ncaaf_candidate(
        "Florida Atlantic +4", "+4 (-108)", "+5.5 (-108)", bets=20, money=19,
    )),
                    game_id="34603696", game="Navy @ Florida Atlantic")
    # Keep this handoff test outside the final-hour visibility lock; final-hour
    # behavior has dedicated coverage below.
    source["kickoff_iso"] = "2026-09-13T00:35:00Z"
    source["state_as_of_utc"] = "2026-09-12T23:11:03Z"
    qualified = result([source])
    track_fresh_capture(qualified, tmp_path, as_of="2026-09-12T23:01:50Z")
    qualified = apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-12T23:11:50Z")
    track_fresh_capture(qualified, tmp_path, as_of="2026-09-12T23:11:50Z")
    track_fresh_capture(pd.DataFrame(columns=qualified.columns), tmp_path, as_of="2026-09-12T23:21:43Z")
    candidates = pd.read_csv(tmp_path / "red_fox_favorite_freeze_candidates.csv", dtype=str, keep_default_na=False)
    assert len(candidates) == 1
    assert candidates.iloc[0].favorite_side == "Florida Atlantic +4"
    assert candidates.iloc[0].state_as_of_utc == "2026-09-12T23:11:03Z"


def test_tracking_records_when_a_current_market_loses_favorite_status(tmp_path: Path):
    qualified = result([market("mlb", "MONEYLINE", pair_for(side("Away", "-105", open_line="+120", price_move=5.0)))])
    update_favorite_tracking(qualified, tmp_path, as_of="2026-09-06T20:00:00Z")
    lost = qualified.copy()
    lost["red_fox_favorite"] = "false"
    lost["favorite_state"] = "not_qualified"
    lost["_favorite_gate_reason"] = "Candidate did not match the exact confirmed Supported Side."
    update_favorite_tracking(lost, tmp_path, as_of="2026-09-06T20:01:00Z")
    ledger = pd.read_csv(tmp_path / "red_fox_favorite_tracking.csv", dtype=str)
    assert ledger.favorite_state.tolist() == ["qualified", "not_qualified"]
    assert ledger.iloc[-1].disappearance_reason == "current qualification gates no longer satisfied"
    assert "exact confirmed Supported Side" in ledger.iloc[-1].transition_reason


@pytest.mark.parametrize("sport", ["ufc", "nhl"])
def test_ufc_and_nhl_require_two_qualifying_observations_fifteen_minutes_apart(
    tmp_path: Path, sport: str,
):
    candidate = side("Candidate", "+105", open_line="+125", price_move=4.0)
    source = active_primary_moneyline(sport, candidate, game_id=f"{sport}-persistent", supported_side="Candidate")
    source["kickoff_iso"] = "2026-09-06T23:00:00Z"
    states = []
    for captured in ("2026-09-06T20:00:00Z", "2026-09-06T20:10:00Z", "2026-09-06T20:15:00Z"):
        raw = apply_red_fox_favorites(pd.DataFrame([source]), as_of=captured)
        published = track_fresh_capture(raw, tmp_path, as_of=captured)
        states.append(published.iloc[0].red_fox_favorite)
    assert states == ["false", "false", "true"]
    assert published.iloc[0].favorite_rule_version == (
        CONFIG.ufc_version if sport == "ufc" else CONFIG.nhl_version
    )


def test_ufc_kickoff_handoff_does_not_create_a_false_falloff(tmp_path: Path):
    candidate = side("Candidate", "+105", open_line="+125", price_move=4.0)
    source = active_primary_moneyline("ufc", candidate, game_id="ufc-started", supported_side="Candidate")
    source["kickoff_iso"] = "2026-09-06T21:00:00Z"
    for captured in ("2026-09-06T19:00:00Z", "2026-09-06T19:15:00Z"):
        published = track_fresh_capture(
            apply_red_fox_favorites(pd.DataFrame([source]), as_of=captured),
            tmp_path, as_of=captured,
        )
    assert published.iloc[0].red_fox_favorite == "true"

    after_start = track_fresh_capture(
        apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-06T21:01:00Z"),
        tmp_path, as_of="2026-09-06T21:01:00Z",
    )
    assert after_start.iloc[0].red_fox_favorite == "true"
    assert after_start.iloc[0].favorite_review_state == "locked_at_start"

    empty = after_start.iloc[0:0].copy()
    track_fresh_capture(empty, tmp_path, as_of="2026-09-06T21:06:00Z")
    tracking = pd.read_csv(tmp_path / "red_fox_favorite_tracking.csv", dtype=str, keep_default_na=False)
    assert tracking.iloc[-1].favorite_state == "qualified"
    assert not tracking.favorite_state.eq("not_qualified").any()


def test_ufc_single_soft_failure_is_held_but_second_failure_removes_with_exact_reason(tmp_path: Path):
    candidate = side("Candidate", "+105", open_line="+125", price_move=4.0)
    source = active_primary_moneyline("ufc", candidate, game_id="ufc-soft", supported_side="Candidate")
    source["kickoff_iso"] = "2026-09-06T23:00:00Z"
    for captured in ("2026-09-06T20:00:00Z", "2026-09-06T20:15:00Z"):
        track_fresh_capture(
            apply_red_fox_favorites(pd.DataFrame([source]), as_of=captured),
            tmp_path, as_of=captured,
        )

    unconfirmed = dict(source, supported_side="")
    first = track_fresh_capture(
        apply_red_fox_favorites(pd.DataFrame([unconfirmed]), as_of="2026-09-06T20:25:00Z"),
        tmp_path, as_of="2026-09-06T20:25:00Z",
    )
    assert first.iloc[0].red_fox_favorite == "true"
    assert first.iloc[0].favorite_review_state == "pending_removal"

    second = track_fresh_capture(
        apply_red_fox_favorites(pd.DataFrame([unconfirmed]), as_of="2026-09-06T20:40:00Z"),
        tmp_path, as_of="2026-09-06T20:40:00Z",
    )
    assert second.iloc[0].red_fox_favorite == "false"
    tracking = pd.read_csv(tmp_path / "red_fox_favorite_tracking.csv", dtype=str, keep_default_na=False)
    assert "no exact currently confirmed Supported Side" in tracking.iloc[-1].disappearance_reason


@pytest.mark.parametrize("sport,risk", [("ufc", "Weight Miss"), ("nhl", "Goalie Unconfirmed")])
def test_ufc_and_nhl_hard_risk_removes_immediately(tmp_path: Path, sport: str, risk: str):
    candidate = side("Candidate", "+105", open_line="+125", price_move=4.0)
    source = active_primary_moneyline(sport, candidate, game_id=f"{sport}-risk", supported_side="Candidate")
    source["kickoff_iso"] = "2026-09-06T23:00:00Z"
    for captured in ("2026-09-06T20:00:00Z", "2026-09-06T20:15:00Z"):
        track_fresh_capture(
            apply_red_fox_favorites(pd.DataFrame([source]), as_of=captured),
            tmp_path, as_of=captured,
        )

    risky_candidate = dict(candidate, context_chips=risk)
    risky = active_primary_moneyline(
        sport, risky_candidate, game_id=f"{sport}-risk", supported_side="Candidate",
    )
    risky["kickoff_iso"] = source["kickoff_iso"]
    removed = track_fresh_capture(
        apply_red_fox_favorites(pd.DataFrame([risky]), as_of="2026-09-06T20:20:00Z"),
        tmp_path, as_of="2026-09-06T20:20:00Z",
    )
    assert removed.iloc[0].red_fox_favorite == "false"
    assert risk in removed.iloc[0].favorite_reason


def test_ufc_t30_requalification_rejects_adverse_probability_move(tmp_path: Path):
    candidate = side("Candidate", "+100", open_line="+130", price_move=6.5)
    source = active_primary_moneyline("ufc", candidate, game_id="ufc-lock", supported_side="Candidate")
    source["kickoff_iso"] = "2026-09-06T21:00:00Z"
    for captured in ("2026-09-06T19:00:00Z", "2026-09-06T19:15:00Z"):
        track_fresh_capture(
            apply_red_fox_favorites(pd.DataFrame([source]), as_of=captured),
            tmp_path, as_of=captured,
        )

    adverse_candidate = side("Candidate", "+108", open_line="+130", price_move=4.6)
    adverse = active_primary_moneyline(
        "ufc", adverse_candidate, game_id="ufc-lock", supported_side="Candidate",
    )
    adverse["kickoff_iso"] = source["kickoff_iso"]
    raw = apply_red_fox_favorites(pd.DataFrame([adverse]), as_of="2026-09-06T20:35:00Z")
    assert raw.iloc[0].red_fox_favorite == "true"
    locked = track_fresh_capture(raw, tmp_path, as_of="2026-09-06T20:35:00Z")
    assert locked.iloc[0].red_fox_favorite == "false"
    assert locked.iloc[0].favorite_late_invalidated == "true"
    assert "implied probability moved" in locked.iloc[0].favorite_late_invalidated_reason


def test_visibility_invalidated_jacksonville_state_is_not_a_favorite():
    source = market(
        "ncaaf", "SPREAD",
        pair_for(side("Jacksonville State +1.5", "+1.5 (-105)", bets=34, money=24)),
        game_id="34603681", game="Jacksonville State @ Ohio",
    )
    assert not is_favorite(result([source]))


def test_new_favorite_requires_two_consecutive_scrapes(tmp_path: Path):
    source = market("ncaaf", "SPREAD", pair_for(ncaaf_candidate(bets=30, money=20)))
    source["kickoff_iso"] = "2026-09-06T21:00:00Z"
    qualified = apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-06T20:10:00Z")
    locked = update_favorite_tracking(qualified, tmp_path, as_of="2026-09-06T20:10:00Z")
    assert locked.iloc[0].red_fox_favorite == "false"
    assert "second consecutive" in locked.iloc[0].favorite_reason


def test_established_favorite_requires_two_nonqualifying_scrapes_before_t40(tmp_path: Path):
    source = market("ncaaf", "SPREAD", pair_for(ncaaf_candidate(bets=30, money=20)))
    source["kickoff_iso"] = "2026-09-06T21:00:00Z"
    for captured in ("2026-09-06T19:20:00Z", "2026-09-06T19:30:00Z"):
        qualified = apply_red_fox_favorites(pd.DataFrame([source]), as_of=captured)
        track_fresh_capture(qualified, tmp_path, as_of=captured)
    lost = apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-06T19:40:00Z")
    lost["red_fox_favorite"] = "false"
    lost["favorite_state"] = "not_qualified"
    held = track_fresh_capture(lost, tmp_path, as_of="2026-09-06T19:40:00Z")
    assert held.iloc[0].red_fox_favorite == "true"
    assert held.iloc[0].favorite_review_state == "pending_removal"
    tracking = pd.read_csv(tmp_path / "red_fox_favorite_tracking.csv", dtype=str, keep_default_na=False)
    assert tracking.iloc[-1].favorite_state == "qualified"
    recovered = track_fresh_capture(
        apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-06T19:50:00Z"),
        tmp_path, as_of="2026-09-06T19:50:00Z",
    )
    assert recovered.iloc[0].red_fox_favorite == "true"
    second_loss = lost.copy()
    removed = track_fresh_capture(second_loss, tmp_path, as_of="2026-09-06T20:00:00Z")
    assert removed.iloc[0].red_fox_favorite == "true"
    removed = track_fresh_capture(second_loss, tmp_path, as_of="2026-09-06T20:10:00Z")
    assert removed.iloc[0].red_fox_favorite == "false"


def test_missing_market_remains_held_until_existing_freshness_veto(tmp_path: Path):
    source = market("ncaaf", "SPREAD", pair_for(ncaaf_candidate(bets=30, money=20)))
    source["kickoff_iso"] = "2026-09-06T21:00:00Z"
    for captured in ("2026-09-06T19:20:00Z", "2026-09-06T19:30:00Z"):
        qualified = apply_red_fox_favorites(pd.DataFrame([source]), as_of=captured)
        track_fresh_capture(qualified, tmp_path, as_of=captured)
    empty = pd.DataFrame(columns=apply_red_fox_favorites(pd.DataFrame([source])).columns)
    held = track_fresh_capture(empty, tmp_path, as_of="2026-09-06T19:40:00Z")
    assert len(held) == 1
    assert held.iloc[0].red_fox_favorite == "true"
    retried = track_fresh_capture(empty, tmp_path, as_of="2026-09-06T19:50:00Z")
    assert retried.iloc[0].red_fox_favorite == "true"
    removed = track_fresh_capture(empty, tmp_path, as_of="2026-09-06T20:01:00Z")
    assert removed.empty


def test_review_window_keeps_confirmed_favorite_from_nonmaterial_falloff(tmp_path: Path):
    source = market("nfl", "SPREAD", pair_for(side("Away +3", "+3 (-110)", bets=30, money=20)))
    source["kickoff_iso"] = "2026-09-06T21:00:00Z"
    for captured in ("2026-09-06T19:40:00Z", "2026-09-06T19:50:00Z"):
        qualified = apply_red_fox_favorites(pd.DataFrame([source]), as_of=captured)
        track_fresh_capture(qualified, tmp_path, as_of=captured)
    lost = apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-06T20:30:00Z")
    lost["red_fox_favorite"] = "false"
    lost["favorite_state"] = "not_qualified"
    locked = track_fresh_capture(lost, tmp_path, as_of="2026-09-06T20:30:00Z")
    assert locked.iloc[0].red_fox_favorite == "true"
    assert locked.iloc[0].favorite_state == "qualified"


def test_review_window_rejects_nonmaterial_requalification(tmp_path: Path):
    source = market("nfl", "SPREAD", pair_for(side("Away +3", "+3 (-110)", bets=30, money=20)))
    source["kickoff_iso"] = "2026-09-06T21:00:00Z"
    first = apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-06T19:40:00Z")
    update_favorite_tracking(first, tmp_path, as_of="2026-09-06T19:40:00Z")
    lost = first.copy()
    lost["red_fox_favorite"] = "false"
    lost["favorite_state"] = "not_qualified"
    update_favorite_tracking(lost, tmp_path, as_of="2026-09-06T19:50:00Z")
    returned = apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-06T19:54:00Z")
    update_favorite_tracking(returned, tmp_path, as_of="2026-09-06T19:54:00Z")
    final_hour = apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-06T20:25:00Z")
    locked = update_favorite_tracking(final_hour, tmp_path, as_of="2026-09-06T20:25:00Z")
    assert locked.iloc[0].red_fox_favorite == "false"


def test_material_addition_can_confirm_between_t40_and_t20(tmp_path: Path):
    candidate = ncaaf_candidate(bets=25, money=20)
    source = market("ncaaf", "SPREAD", pair_for(candidate))
    source["kickoff_iso"] = "2026-09-06T21:00:00Z"
    first = apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-06T20:25:00Z")
    pending = track_fresh_capture(first, tmp_path, as_of="2026-09-06T20:25:00Z")
    assert pending.iloc[0].red_fox_favorite == "false"
    assert pending.iloc[0].favorite_review_state == "pending_addition"
    second = apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-06T20:35:00Z")
    applied = track_fresh_capture(second, tmp_path, as_of="2026-09-06T20:35:00Z")
    assert applied.iloc[0].red_fox_favorite == "true"
    assert applied.iloc[0].favorite_review_state == "applied_addition"


def test_prior_favorite_restores_after_full_stable_whipsaw_recovery_inside_t20(tmp_path: Path):
    original_side = side(
        "ATL Falcons +4.5", "+4.5 (-105)", bets=30, money=30,
        open_line="+6.5 (-105)", line_move=2.0,
    )
    original = market(
        "nfl", "SPREAD", pair_for(original_side), game_id="34118180",
        game="ATL Falcons @ GB Packers",
    )
    original["kickoff_iso"] = "2026-09-25T00:15:00Z"
    for captured in ("2026-09-24T20:22:00Z", "2026-09-24T20:32:00Z"):
        track_fresh_capture(
            apply_red_fox_favorites(pd.DataFrame([original]), as_of=captured),
            tmp_path, as_of=captured,
        )

    retraced_side = side(
        "ATL Falcons +5.5", "+5.5 (-115)", bets=31, money=31,
        open_line="+6.5 (-105)", path="Whipsaw", direction="TOWARD",
        line_move=1.0, material_direction_changes=4, whipsaw_retention=0.5,
        return_toward_open=True,
    )
    retraced = market(
        "nfl", "SPREAD", pair_for(retraced_side), game_id="34118180",
        game="ATL Falcons @ GB Packers", supported_side="ATL Falcons +5.5",
    )
    retraced["kickoff_iso"] = original["kickoff_iso"]
    for captured in ("2026-09-24T21:52:00Z", "2026-09-24T22:02:00Z"):
        raw = apply_red_fox_favorites(pd.DataFrame([retraced]), as_of=captured)
        reviewed = track_fresh_capture(raw, tmp_path, as_of=captured)
    assert reviewed.iloc[0].red_fox_favorite == "false"

    restored_side = side(
        "ATL Falcons +4.5", "+4.5 (-108)", bets=31, money=35,
        open_line="+6.5 (-105)", path="Whipsaw", direction="TOWARD",
        line_move=2.0, material_direction_changes=5, whipsaw_retention=1.0,
        whipsaw_confirmation=True, whipsaw_confirmation_minutes=20,
    )
    restored = market(
        "nfl", "SPREAD", pair_for(restored_side), game_id="34118180",
        game="ATL Falcons @ GB Packers", supported_side="ATL Falcons +4.5",
    )
    restored["kickoff_iso"] = original["kickoff_iso"]
    assert apply_red_fox_favorites(pd.DataFrame([restored]), as_of="2026-09-24T23:52:00Z").iloc[0].red_fox_favorite == "false"

    first = track_fresh_capture(
        apply_red_fox_favorites(pd.DataFrame([restored]), as_of="2026-09-24T23:52:00Z"),
        tmp_path, as_of="2026-09-24T23:52:00Z",
    )
    assert first.iloc[0].red_fox_favorite == "false"
    assert first.iloc[0].favorite_review_state == "pending_addition"
    second = track_fresh_capture(
        apply_red_fox_favorites(pd.DataFrame([restored]), as_of="2026-09-25T00:02:00Z"),
        tmp_path, as_of="2026-09-25T00:02:00Z",
    )
    assert second.iloc[0].red_fox_favorite == "true"
    assert second.iloc[0].favorite_review_state == "applied_addition"
    assert "fully returned and held" in second.iloc[0].favorite_reason


def test_material_removal_requires_two_scrapes_between_t40_and_t20(tmp_path: Path):
    original_side = ncaaf_candidate(bets=25, money=20)
    original = market("ncaaf", "SPREAD", pair_for(original_side))
    original["kickoff_iso"] = "2026-09-06T21:00:00Z"
    for captured in ("2026-09-06T19:30:00Z", "2026-09-06T19:40:00Z"):
        qualified = apply_red_fox_favorites(pd.DataFrame([original]), as_of=captured)
        track_fresh_capture(qualified, tmp_path, as_of=captured)
    moved_side = side("Away +4.5", "+4.5 (-110)", bets=40, money=40, open_line="+4.5 (-110)")
    moved = market("ncaaf", "SPREAD", pair_for(moved_side), supported_side="Away +4.5")
    moved["kickoff_iso"] = "2026-09-06T21:00:00Z"
    for captured, expected in (("2026-09-06T20:25:00Z", "true"), ("2026-09-06T20:35:00Z", "false")):
        raw = apply_red_fox_favorites(pd.DataFrame([moved]), as_of=captured)
        raw["red_fox_favorite"] = "false"
        raw["favorite_state"] = "not_qualified"
        reviewed = track_fresh_capture(raw, tmp_path, as_of=captured)
        assert reviewed.iloc[0].red_fox_favorite == expected


def test_t20_hard_supported_side_flip_suppresses_display_and_preserves_archive(tmp_path: Path):
    candidate = ncaaf_candidate(bets=25, money=20)
    source = market("ncaaf", "SPREAD", pair_for(candidate))
    source["kickoff_iso"] = "2026-09-06T21:00:00Z"
    for captured in ("2026-09-06T19:30:00Z", "2026-09-06T19:40:00Z"):
        qualified = apply_red_fox_favorites(pd.DataFrame([source]), as_of=captured)
        track_fresh_capture(qualified, tmp_path, as_of=captured)
    lost = apply_red_fox_favorites(pd.DataFrame([source]), as_of="2026-09-06T20:45:00Z")
    lost["red_fox_favorite"] = "false"
    lost["favorite_state"] = "not_qualified"
    # A confirmed opposite supported side overrides the ordinary T-20 lock.
    lost["supported_side"] = "Opponent -4.5"
    locked = track_fresh_capture(lost, tmp_path, as_of="2026-09-06T20:45:00Z")
    assert locked.iloc[0].red_fox_favorite == "false"
    assert locked.iloc[0].favorite_state == "not_qualified"
    assert locked.iloc[0].favorite_late_invalidated == "true"
    assert locked.iloc[0].favorite_review_state == "late_invalidated"
    archived = pd.read_csv(tmp_path / "red_fox_favorite_freeze_candidates.csv", dtype=str, keep_default_na=False)
    assert archived.iloc[0].red_fox_favorite == "true"
    assert archived.iloc[0].favorite_originally_qualified == "true"
    assert archived.iloc[0].favorite_late_invalidated == "true"


def test_t20_destructive_line_reversal_suppresses_even_if_raw_rules_still_qualify(tmp_path: Path):
    original_side = ncaaf_candidate("Away +3.5", "+3.5 (-110)", "+5 (-110)", bets=25, money=20)
    original = market("ncaaf", "SPREAD", pair_for(original_side), game_id="destructive")
    original["kickoff_iso"] = "2026-09-06T21:00:00Z"
    for captured in ("2026-09-06T19:30:00Z", "2026-09-06T19:40:00Z"):
        track_fresh_capture(apply_red_fox_favorites(pd.DataFrame([original]), as_of=captured), tmp_path, as_of=captured)

    reversed_side = ncaaf_candidate("Away +4", "+4 (-110)", "+5.5 (-110)", bets=25, money=20)
    reversed_row = market(
        "ncaaf", "SPREAD", pair_for(reversed_side), game_id="destructive", supported_side="Away +4",
    )
    reversed_row["kickoff_iso"] = "2026-09-06T21:00:00Z"
    raw = apply_red_fox_favorites(pd.DataFrame([reversed_row]), as_of="2026-09-06T20:45:00Z")
    assert raw.iloc[0].red_fox_favorite == "true"
    suppressed = track_fresh_capture(raw, tmp_path, as_of="2026-09-06T20:45:00Z")
    assert suppressed.iloc[0].red_fox_favorite == "false"
    assert suppressed.iloc[0].favorite_late_invalidated == "true"
    assert "moved 0.5 against" in suppressed.iloc[0].favorite_late_invalidated_reason


def test_t20_full_return_to_active_game_week_opener_is_hard_removal(tmp_path: Path):
    original_side = side("NY Jets +6.5", "+6.5 (+100)", bets=27, money=17, open_line="+7 (+100)")
    original = market("nfl", "SPREAD", pair_for(original_side), game_id="jets")
    original["kickoff_iso"] = "2026-09-27T17:05:00Z"
    for captured in ("2026-09-27T15:30:00Z", "2026-09-27T15:40:00Z"):
        track_fresh_capture(
            apply_red_fox_favorites(pd.DataFrame([original]), as_of=captured), tmp_path, as_of=captured
        )

    returned_side = side(
        "NY Jets +7", "+7 (-115)", bets=27, money=20, open_line="+7 (+100)",
        path="Whipsaw", direction="LIMITED", return_toward_open=True, active_worsening=True,
    )
    returned = market("nfl", "SPREAD", pair_for(returned_side), game_id="jets", supported_side="NY Jets +7")
    returned["kickoff_iso"] = "2026-09-27T17:05:00Z"
    returned["return_toward_open"] = "true"
    returned["active_worsening_reversal"] = "true"
    reviewed = track_fresh_capture(
        apply_red_fox_favorites(pd.DataFrame([returned]), as_of="2026-09-27T16:52:00Z"),
        tmp_path, as_of="2026-09-27T16:52:00Z",
    )

    assert reviewed.iloc[0].red_fox_favorite == "false"
    assert reviewed.iloc[0].favorite_late_invalidated == "true"
    assert "active game-week market" in reviewed.iloc[0].favorite_late_invalidated_reason


def test_whipsaw_freshness_is_stricter_than_normal_market_freshness(tmp_path: Path):
    normal_side = side(
        "Away +3", "+3 (-110)", bets=25, money=20, open_line="+4.5 (-110)",
        source_latest_at="2026-09-06T20:20:00Z",
    )
    normal = market("nfl", "SPREAD", pair_for(normal_side), game_id="normal")
    normal["kickoff_iso"] = "2026-09-06T21:00:00Z"
    normal_result = update_favorite_tracking(
        apply_red_fox_favorites(pd.DataFrame([normal]), as_of="2026-09-06T20:45:00Z"),
        tmp_path / "normal", as_of="2026-09-06T20:45:00Z",
    )
    assert normal_result.iloc[0].favorite_review_state == "pending_addition"
    assert normal_result.iloc[0].favorite_late_invalidated != "true"

    whipsaw_side = side(
        "Away +3", "+3 (-110)", bets=25, money=20, open_line="+4.5 (-110)", path="Whipsaw",
        source_latest_at="2026-09-06T20:20:00Z",
    )
    whipsaw = market("nfl", "SPREAD", pair_for(whipsaw_side), game_id="whipsaw")
    whipsaw["kickoff_iso"] = "2026-09-06T21:00:00Z"
    stale = update_favorite_tracking(
        apply_red_fox_favorites(pd.DataFrame([whipsaw]), as_of="2026-09-06T20:45:00Z"),
        tmp_path / "whipsaw", as_of="2026-09-06T20:45:00Z",
    )
    assert stale.iloc[0].red_fox_favorite == "false"
    assert stale.iloc[0].favorite_late_invalidated == "true"
    assert "maximum 20" in stale.iloc[0].favorite_late_invalidated_reason


def test_customer_badge_and_sort_contract_preserve_active_market_semantics():
    board = (Path(__file__).resolve().parents[1] / "site" / "board.html").read_text(encoding="utf-8")
    assert 'src="assets/red-fox-favorite.png" alt="${alt}"' in board
    assert "const favorite=isRedFoxFavorite(r);" in board
    assert "if(isRedFoxFavorite(r)) tr.classList.add('favorite-row');" in board
    assert "selected=rows.find(row=>String(row.market_display||'').toUpperCase()===requested)||favoriteRows[0]||rows[0]" in board
    assert "const BOARD_SORTS={FAVORITES:'Red Fox Favorites'" in board
    assert "let boardSortMode='FAVORITES';" in board
    assert "liveRecentSort==='FAVORITES'" in board
    assert '<option value="FAVORITES">Red Fox Favorites &amp; Time</option>' in board
    assert ".favorite-plane-spacer{display:block;height:32px" in board
    assert ".favorite-plane-spacer{display:none!important}" in board
    assert ".red-fox-favorite-badge{width:108px;height:36px;max-width:calc(100% - 42px)}" in board
    assert ".live-game-badges .red-fox-favorite-badge { width:108px; height:32px; }" in board
    assert ".live-game-badges .red-fox-favorite-badge{width:108px;height:32px;max-width:calc(100% - 42px)}" in board


def test_live_recent_legacy_rows_receive_the_favorite_schema_without_backfill():
    legacy = pd.DataFrame([{"sport": "mlb", "game_id": "old", "market_display": "MONEYLINE"}])
    output = ensure_output_columns(legacy)
    assert output.iloc[0].red_fox_favorite == "false"
    for column in ("favorite_side", "favorite_pathway", "favorite_first_qualified_at",
                   "favorite_final_market_read", "favorite_snapshot_id"):
        assert column in output
        assert output.iloc[0][column] == ""

def cfb_extra_capture(at, *, high=False, current=None, open_line=None, ml="TOWARD",
                      money=None, ticket=None, sport="ncaaf", supported="", context="", game_id="extra"):
    current = current if current is not None else (14.5 if high else -4.5)
    open_line = open_line if open_line is not None else current + 2
    bets = ticket if ticket is not None else (28 if high else 72)
    money = money if money is not None else (44 if high else 58)
    home = side(f"Home {current:+g}", f"{current:+g} (-104)", bets=bets, money=money,
                reaction="Watch" if high else "Follow", open_line=f"{open_line:+g} (-112)",
                context=context, line_move=abs(open_line-current), source_latest_at=at)
    away = side(f"Away {-current:+g}", f"{-current:+g} (-116)", reaction="Watch",
                open_line=f"{-open_line:+g} (-108)", bets=100-bets, money=100-money, direction="AGAINST",
                source_latest_at=at)
    sp = market(sport, "SPREAD", [away, home], game_id=game_id, supported_side=supported)
    sp["open_observed_at"] = "2026-11-23T18:00:00Z"
    rows = [sp]
    if ml:
        mh = side("Home", "-110", open_line="+105", reaction="Watch", direction=ml,
                  source_latest_at=at, price_move=2.5)
        ma = side("Away", "-110", open_line="-115", reaction="Watch", direction="LIMITED",
                  source_latest_at=at)
        rows.append(market(sport, "MONEYLINE", [ma, mh], game_id=game_id, supported_side=""))
    for row in rows:
        row.update(kickoff_iso="2026-11-25T01:00:00Z", state_as_of_utc=at)
    return apply_red_fox_favorites(pd.DataFrame(rows), as_of=at)


def cfb_extra_history(at, *, break_hold=False, quote=14.5):
    observed = pd.Timestamp(at)
    rows = []
    for minutes, value in ((40, quote + .5), (30, quote + 2 if break_hold else quote + .5), (10, quote), (0, quote)):
        for name, handicap in (("Home", value), ("Away", -value)):
            rows.append(dict(sport="ncaaf", game_id="extra", market_display="SPREAD",
                             timestamp=observed-pd.Timedelta(minutes=minutes),
                             side=f"{name} {handicap:+g}", current_line=f"{handicap:+g} (-104)"))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("high", [False, True])
def test_cfb_extra_pathway_confirmation_lock_handoff_and_grade(tmp_path, high):
    from build_live_recent import favorite_handoff_states
    from performance_ledger import _attach_results, _frozen_records
    from red_fox_favorite import CFB_HIGH_MONEY, CFB_PUBLIC_FOLLOW, CFB_SPREAD_VERSIONS, favorite_side_quote

    path = CFB_HIGH_MONEY if high else CFB_PUBLIC_FOLLOW
    first = "2026-11-24T22:30:00Z"
    confirmed = "2026-11-24T22:40:00Z"
    lock = "2026-11-25T00:45:00Z"
    def run(at, enabled):
        return update_favorite_tracking(cfb_extra_capture(at, high=high, ml=None if high else "TOWARD"),
            tmp_path, as_of=at, market_history=cfb_extra_history(at), cfb_enabled=enabled)
    assert not is_favorite(run(first, frozenset()))
    assert run(first, frozenset({path})).iloc[0].favorite_review_state == "pending_addition"
    board = run(confirmed, frozenset({path}))
    assert is_favorite(board)
    assert board.iloc[0].favorite_pathway == path
    assert board.iloc[0].favorite_rule_version == CFB_SPREAD_VERSIONS[path]
    assert board.iloc[0].supported_side == ""
    assert favorite_side_quote(board.iloc[0]) == ("+14.5 (-104)" if high else "-4.5 (-104)")
    # Turning off new promotions still allows this official row to requalify.
    assert is_favorite(run(lock, frozenset()))
    data = lambda f: pd.read_csv(tmp_path / f, dtype=str, keep_default_na=False)
    frozen = favorite_handoff_states(data("red_fox_favorite_freeze_candidates.csv"),
                                    pd.Timestamp("2026-11-25T01:05:00Z"), data("red_fox_favorite_tracking.csv"))
    ledger = pd.DataFrame(_frozen_records(frozen, data("red_fox_favorite_tracking.csv"), "replay"))
    assert ledger.iloc[0].favorite_qualified == "yes"
    assert ledger.iloc[0].supported_side == ""
    assert float(ledger.iloc[0].decision_line) == (14.5 if high else -4.5)
    assert float(ledger.iloc[0].decision_price) == -104
    scores = pd.DataFrame([dict(game_id="extra", team1="Home", team2="Away", team1_score="28", team2_score="21")])
    assert _attach_results(ledger, scores).iloc[0].grade == "W"


@pytest.mark.parametrize("high,case", [
    (False, {"ml":"LIMITED"}), (False, {"ml":"AGAINST"}), (False, {"ticket":69}),
    (False, {"money":54}), (False, {"current":-8.5}), (False, {"open_line":-3.5}),
    (True, {"ml":"AGAINST"}), (True, {"ticket":36}), (True, {"money":42}),
    (True, {"current":21.5}), (True, {"context":"Split Cap"}), (True, {"supported":"Away"}),
    (True, {"break_hold":True}), (True, {"sport":"nfl"}),
])
def test_cfb_extra_pathways_reject_disqualifying_cases(tmp_path, high, case):
    from red_fox_favorite import CFB_HIGH_MONEY, CFB_PUBLIC_FOLLOW
    path=CFB_HIGH_MONEY if high else CFB_PUBLIC_FOLLOW
    broken=case.get("break_hold",False)
    kwargs={k:v for k,v in case.items() if k!="break_hold"}
    for at in ("2026-11-24T22:00:00Z", "2026-11-24T22:12:00Z"):
        board=cfb_extra_capture(at, high=high, **kwargs)
        result=update_favorite_tracking(board,tmp_path,as_of=at,market_history=cfb_extra_history(at,break_hold=broken),
                                        cfb_enabled=frozenset({path}))
        assert not result["favorite_pathway"].eq(path).any()
        assert result.iloc[0].favorite_review_state != "pending_addition"


def test_cfb_extra_closing_failure_is_not_restored_at_handoff(tmp_path):
    from build_live_recent import favorite_handoff_states
    from red_fox_favorite import CFB_PUBLIC_FOLLOW

    enabled=frozenset({CFB_PUBLIC_FOLLOW})
    for at in ("2026-11-24T22:00:00Z", "2026-11-24T22:10:00Z"):
        state=update_favorite_tracking(cfb_extra_capture(at),tmp_path,as_of=at,cfb_enabled=enabled)
    assert is_favorite(state)
    at="2026-11-25T00:42:00Z"
    state=update_favorite_tracking(cfb_extra_capture(at,ml="LIMITED"),tmp_path,as_of=at,cfb_enabled=enabled)
    assert not is_favorite(state)
    assert state.iloc[0].favorite_late_invalidated == "true"
    data=lambda f:pd.read_csv(tmp_path/f,dtype=str,keep_default_na=False)
    assert favorite_handoff_states(data("red_fox_favorite_freeze_candidates.csv"),
        pd.Timestamp("2026-11-25T01:02:00Z"),data("red_fox_favorite_tracking.csv")).empty


def test_cfb_extra_cannot_switch_to_opponent_after_falloff(tmp_path):
    from red_fox_favorite import CFB_PUBLIC_FOLLOW

    enabled = frozenset({CFB_PUBLIC_FOLLOW})
    for at in ("2026-11-24T22:00:00Z", "2026-11-24T22:10:00Z"):
        board = update_favorite_tracking(cfb_extra_capture(at), tmp_path, at, cfb_enabled=enabled)
    assert is_favorite(board)

    for at in ("2026-11-24T22:20:00Z", "2026-11-24T22:30:00Z"):
        board = update_favorite_tracking(cfb_extra_capture(at, ml="LIMITED"), tmp_path, at, cfb_enabled=enabled)
    assert not is_favorite(board)

    for at in ("2026-11-24T22:40:00Z", "2026-11-24T22:50:00Z"):
        opponent = cfb_extra_capture(at)
        opponent["market_sides"] = opponent["market_sides"].str.replace(
            r"\b(Home|Away)\b", lambda name: {"Home": "Away", "Away": "Home"}[name.group()], regex=True
        )
        board = update_favorite_tracking(opponent, tmp_path, at, cfb_enabled=enabled)
        assert not is_favorite(board)
        assert board.iloc[0].favorite_review_state != "pending_addition"

    for at in ("2026-11-24T23:00:00Z", "2026-11-24T23:10:00Z"):
        board = update_favorite_tracking(cfb_extra_capture(at), tmp_path, at, cfb_enabled=enabled)
    assert is_favorite(board)


@pytest.mark.parametrize("handicap,high", [(8,False),(-8,False),(21,True),(-21,True),(2.5,True)])
def test_cfb_extra_threshold_edges_and_independent_switches(tmp_path, handicap, high):
    from red_fox_favorite import CFB_HIGH_MONEY, CFB_PUBLIC_FOLLOW
    pathway = CFB_HIGH_MONEY if high else CFB_PUBLIC_FOLLOW
    other = CFB_PUBLIC_FOLLOW if high else CFB_HIGH_MONEY
    for at in ("2026-11-24T22:00:00Z","2026-11-24T22:10:00Z"):
        board = cfb_extra_capture(at, high=high, current=handicap, open_line=handicap+2,
                                  ticket=35 if high else 70, money=50 if high else 55,
                                  ml="LIMITED" if high else "TOWARD")
        history=cfb_extra_history(at,quote=handicap)
        assert not is_favorite(update_favorite_tracking(board,tmp_path/"other",at,market_history=history,
                                                       cfb_enabled=frozenset({other})))
        actual=update_favorite_tracking(board,tmp_path/"actual",at,market_history=history,cfb_enabled=frozenset({pathway}))
    assert actual.iloc[0].favorite_pathway == pathway
    assert audit_directional_integrity(actual)["favorites_without_supported_side"] == 0


def test_cfb_extra_does_not_displace_active_legacy_moneyline(tmp_path):
    from red_fox_favorite import CFB_PUBLIC_FOLLOW
    first="2026-11-24T22:00:00Z"
    second="2026-11-24T22:12:00Z"
    for at in (first,second):
        board=cfb_extra_capture(at)
        board.loc[1,["red_fox_favorite","favorite_side","favorite_pathway","favorite_state"]] = [
            "true","Home","low_support_contrarian","qualified"]
        result=update_favorite_tracking(board,tmp_path,at,cfb_enabled=frozenset({CFB_PUBLIC_FOLLOW}))
    assert not is_favorite(result)
    assert is_favorite(result,1)
    later="2026-11-24T22:23:00Z"
    current=update_favorite_tracking(cfb_extra_capture(later),tmp_path,later,
                                      cfb_enabled=frozenset({CFB_PUBLIC_FOLLOW}))
    assert current.iloc[0].favorite_review_state != "pending_addition"
    assert is_favorite(current,1)


def test_cfb_extra_handoff_requires_a_verified_closing_review(tmp_path):
    from build_live_recent import favorite_handoff_states
    from red_fox_favorite import CFB_PUBLIC_FOLLOW

    enabled = frozenset({CFB_PUBLIC_FOLLOW})
    for at in ("2026-11-24T22:00:00Z", "2026-11-24T22:10:00Z"):
        result = update_favorite_tracking(cfb_extra_capture(at), tmp_path, at, cfb_enabled=enabled)
    assert is_favorite(result)
    read = lambda f: pd.read_csv(tmp_path / f, dtype=str, keep_default_na=False)
    frozen = favorite_handoff_states(read("red_fox_favorite_freeze_candidates.csv"),
        pd.Timestamp("2026-11-25T01:05:00Z"), read("red_fox_favorite_tracking.csv"))
    assert frozen.empty

@pytest.mark.parametrize("outcome,grade,units", [("winner", "W", "1.05"), ("push", "Push", "0"), ("void", "Void", "0")])
def test_ufc_verified_bout_preserves_v1_entry_and_settles_once(tmp_path, outcome, grade, units):
    import ufc_bout_integrity as ufc
    from performance_ledger import update_performance_ledger

    scheduled = "2026-12-05T23:00:00Z"
    bout_id = "401000001"
    pair = ["fighteralpha", "fighterbeta"]
    athlete_ids = ["1001", "1002"]
    pre = dict(id=bout_id, card_id="600001", card_at=scheduled, pair=pair, athlete_ids=athlete_ids,
               phase="pre", risks=[])
    game = "Fighter Alpha vs Fighter Beta"

    def capture(at, quote, *, capture_at=None):
        state = pd.Timestamp(at)
        source = pd.Timestamp(capture_at or at)
        quote_rows = pd.DataFrame([
            dict(sport="ufc", game_id="9001", game=game, market_display="MONEYLINE", side=name,
                 dk_start_iso=scheduled, timestamp=source)
            for name in ("Fighter Alpha", "Fighter Beta")
        ])
        _, proofs = ufc.filter_markets(quote_rows, {bout_id: dict(pre, observed=state.isoformat())}, {}, state)
        assert set(proofs) == {"9001"}
        away = side("Fighter Alpha", quote, open_line="+130", price_move=4.0, source_latest_at=source.isoformat())
        home = side("Fighter Beta", "-125", bets=65, money=70, reaction="Watch", direction="AGAINST",
                    kpi=False, source_latest_at=source.isoformat())
        row = market("ufc", "MONEYLINE", [home, away], game_id="9001", game=game, supported_side="Fighter Alpha")
        row.update(kickoff_iso=scheduled, state_as_of_utc=source.isoformat())
        annotated = ufc.annotate_board(pd.DataFrame([row]), proofs)
        raw = apply_red_fox_favorites(annotated, as_of=at)
        return update_favorite_tracking(raw, tmp_path / "data", as_of=at)

    assert not is_favorite(capture("2026-12-05T22:40:00Z", "+105"))
    # A reread of the initial quote has no confirmation value.
    assert not is_favorite(capture("2026-12-05T22:55:00Z", "+105", capture_at="2026-12-05T22:40:00Z"))
    # The card's original schedule elapsed while this bout stayed in pregame.
    approved = capture("2026-12-05T23:01:00Z", "+105")
    assert is_favorite(approved)
    assert approved.iloc[0].favorite_rule_version == CONFIG.ufc_version
    closed = capture("2026-12-05T23:20:00Z", "+100")
    assert is_favorite(closed)

    data = tmp_path / "data"
    archive = pd.read_csv(data / "red_fox_favorite_freeze_candidates.csv", dtype=str, keep_default_na=False)
    tracking = pd.read_csv(data / "red_fox_favorite_tracking.csv", dtype=str, keep_default_na=False)
    complete = dict(pre, start="2026-12-05T23:31:00Z", phase="void" if outcome == "void" else "final",
                    observed="2026-12-05T23:48:00Z", kind=outcome, winner="Fighter Alpha", loser="Fighter Beta", result=outcome)
    when = pd.Timestamp("2026-12-05T23:48:00Z")
    if outcome != "void":
        missing_start = dict(complete, start="")
        assert ufc.handoff_rows(archive, tracking, {bout_id: missing_start}, {}, when).empty
        after_bell = dict(complete, start="2026-12-05T23:19:00Z")
        assert ufc.handoff_rows(archive, tracking, {bout_id: after_bell}, {}, when).empty
    if outcome != "void":
        # Simulate the provider briefly reporting scheduled after the bell.
        # The last valid pre-bout capture still hands off at its own close.
        capture("2026-12-05T23:33:00Z", "+101")
        archive = ufc.favorite_quotes(data, {bout_id: complete})
        tracking = pd.read_csv(data / "red_fox_favorite_tracking.csv", dtype=str, keep_default_na=False)
    frozen = ufc.handoff_rows(archive, tracking, {bout_id: complete}, {}, when)
    assert frozen.freeze_method.tolist() == [ufc.HANDOFF]
    assert frozen.favorite_side.tolist() == ["Fighter Alpha"]
    frozen.to_csv(data / "live_recent.csv", index=False)
    root = ufc.cache_dir(data)
    root.mkdir(parents=True, exist_ok=True)
    (root / "bouts.json").write_text(json.dumps({"bouts": {bout_id: complete}}), encoding="utf-8")
    update_performance_ledger(data, [data / "live_recent.csv", data / "live_recent.csv"])
    update_performance_ledger(data)
    ledger = pd.read_csv(data / "performance_ledger.csv", dtype=str, keep_default_na=False)
    assert len(ledger) == 1
    assert ledger.iloc[0].favorite_qualified == "yes"
    assert ledger.iloc[0].grade == grade
    assert ledger.iloc[0].decision_price == "+105"
    assert ledger.iloc[0].closing_price == "+100"
    assert ledger.iloc[0].net_profit_units == units
