"""Prospective NBA public-favorite experiment and its private quote journal."""

import json
import re
from datetime import timedelta
from pathlib import Path

import pandas as pd

from history_store import atomic_text, packed, utc

PATHWAY = "nba_public_eased_favorable_retention"
VERSION = "red_fox_favorite_nba_public_eased_retention_experiment_v1"
HANDOFF = "nba_public_eased_retention_verified_handoff"
CONTROL = Path("/etc/redfox-nba-public-experiment.json")
LIMIT = 10
MIN_PRICE = -220
PRICE_CAP_REASON = "NBA pilot price was more expensive than the -220 limit."
CONFLICT_REASON = (
    "NBA pilot veto: heavy public support persisted as the moneyline moved sharply "
    "toward the opponent and near even, with the spread or its price also favoring the opponent."
)
PUBLISHED_CORRECTIONS = {
    ("35102241", "PHI 76ers"): (
        "Owner-approved NBA pilot correction after tipoff, based on the original pregame entry. "
        "Philadelphia -158 to -110 with 81% tickets and 75% money, Atlanta +133 to -108, "
        "and unchanged Philadelphia -1.5 with juice moving toward Atlanta."
    ),
    ("35162755", "LA Lakers"): (
        "Owner-approved NBA pilot correction after settlement. The Lakers entered at -217 and "
        "closed at -243. The prior favorable-retention branch bypassed the -220 limit. "
        "The original entry and loss are preserved for audit."
    ),
}


def is_experiment(row):
    return (row is not None and row.get("sport") == "nba" and row.get("market_display") == "MONEYLINE"
            and row.get("favorite_pathway") == PATHWAY and row.get("favorite_rule_version") == VERSION)


def settings():
    try:
        row = json.loads(CONTROL.read_text(encoding="utf-8"))
        return row["enabled"] is True, utc(row["activated_at"])
    except (OSError, ValueError, TypeError, KeyError):
        return False, None


def clock(value):
    return pd.to_datetime(value, utc=True, errors="coerce")


def minutes(newer, older):
    return (clock(newer) - clock(older)).total_seconds() / 60


def prob(price):
    return (-price / (100 - price) if price < 0 else 100 / (100 + price)) if price and abs(price) >= 100 else None


def probabilities(quote):
    ours, theirs = prob(quote["price"]), prob(quote["opponent_price"])
    if ours is None or theirs is None or not .985 <= ours + theirs <= 1.20:
        return None, None
    return ours, ours / (ours + theirs)


def price_allowed(quote):
    price = quote.get("price")
    return price is not None and MIN_PRICE <= price <= -100


def public_profile(quote, fair):
    splits = quote["tickets"], quote["money"], quote["opponent_tickets"], quote["opponent_money"]
    return (fair is not None and fair > .5 and all(x is not None and 0 <= x <= 100 for x in splits)
            and 99 <= splits[0] + splits[2] <= 101 and 99 <= splits[1] + splits[3] <= 101
            and splits[:2] != (100, 100) and splits[0] >= 70 and splits[1] >= 55)


def _spread_quote(value):
    from anomaly_board import _parse_quote_text

    text = re.sub(r"\s+\(([+-]?\d{3,4})\)$", r" @ \1", str(value or "").strip())
    return _parse_quote_text(text, "SPREAD")


def public_opposition_conflict(quote, fair):
    """Require paired, same-capture evidence of large opposing moves at a near-even price."""
    if fair > .52 or quote["tickets"] < 75 or quote["money"] < 65:
        return False
    from anomaly_board import _parse_quote_text
    from red_fox_favorite import _side_identity

    moneyline = quote["paired_moneyline"]
    opposing = [row for row in moneyline if _side_identity(row.get("flagged_side")) != quote["side"]]
    if len(opposing) != 1:
        return False
    opponent = _side_identity(opposing[0].get("flagged_side"))
    opponent_open = prob(_parse_quote_text(str(opposing[0].get("open_line") or ""), "MONEYLINE").get("odds"))
    opened = prob(quote["open_price"])
    if opponent_open is None or opened is None or not .985 <= (total := opponent_open + opened) <= 1.20:
        return False
    if opened / total - fair < .05 - 1e-10 or prob(quote["opponent_price"]) - opponent_open < .05 - 1e-10:
        return False

    spread = quote.get("paired_spread", [])
    pair = {_side_identity(row.get("flagged_side")): row for row in spread}
    if len(spread) != 2 or set(pair) != {quote["side"], opponent}:
        return False
    rows = (pair[quote["side"]], pair[opponent])
    if any(row.get("data_badge") != "Clean" or utc(row.get("source_latest_at")) != quote["at"] for row in rows):
        return False
    opened_side, opened_opp = [_spread_quote(row.get("open_line")) for row in rows]
    current_side, current_opp = [_spread_quote(row.get("current_line")) for row in rows]
    a, b, c, d = (row.get("value") for row in (opened_side, opened_opp, current_side, current_opp))
    if None in (a, b, c, d) or a != -b or c != -d:
        return False
    if c - a >= .5:
        return True
    if c != a:
        return False
    a, b, c, d = (prob(row.get("odds")) for row in (opened_side, opened_opp, current_side, current_opp))
    return None not in (a, b, c, d) and c < a and d > b


def assessment(state, quote, data_issue, opposition):
    raw, fair = probabilities(quote)
    profile = public_profile(quote, fair)
    entry = state.get("entry")
    eligible, adverse_peak = False, False
    if entry and profile:
        start, start_fair = probabilities(entry)
        peak = state.get("peak")
        adverse_peak = bool(peak and peak[0] - raw >= .01 - 1e-10 and peak[1] - fair >= .01 - 1e-10)
        eligible = not adverse_peak and raw - start >= .005 - 1e-10 and fair > start_fair + 1e-10
    opener_flags = ("Unrecovered Whipsaw failed the intact-move exception.", "Movement retraced toward the opener.")
    if data_issue and not (eligible and data_issue in opener_flags):
        return data_issue, True
    if opposition:
        return opposition, True
    if quote["price"] is not None and quote["price"] < MIN_PRICE:
        return PRICE_CAP_REASON, False
    if profile and public_opposition_conflict(quote, fair):
        return CONFLICT_REASON, True
    if adverse_peak:
        return "Paired moneyline gave back at least one raw and no-vig point from its verified peak.", False
    if eligible:
        peak = state.get("peak", (raw, fair))
        if raw >= peak[0] and fair >= peak[1]:
            state["peak"] = (raw, fair)
        return "", False
    if not profile:
        return "Paired favorite identity or public split requirements failed.", False
    if not price_allowed(quote):
        return "Public easing price outside −220 to −100.", False
    opened = prob(quote["open_price"])
    if opened is None or raw - opened > -.005 + 1e-10:
        return "Moneyline easing below 0.5 implied points without verified favorable retention.", False
    return "", False


def published_correction_reason(row):
    """Identify specific previously published pilot entries withdrawn by the owner."""
    if (row.get("sport") != "nba" or (row.get("market_display") or row.get("market")) != "MONEYLINE"
            or row.get("favorite_rule_version") != VERSION or row.get("favorite_pathway") != PATHWAY):
        return ""
    return PUBLISHED_CORRECTIONS.get(
        (str(row.get("game_id") or row.get("event_id")), row.get("favorite_side") or row.get("side")), ""
    )


def advance(state, quote, remaining, issue, hard, new_allowed):
    at = quote["at"]
    if at <= state.get("last", "") or remaining <= 0:
        return ""
    entry = state.get("entry")
    if state.get("removed"):
        if not (new_allowed and not state["hard_removal"] and not issue and 40 < remaining <= 180
                and quote["side"] == entry["side"]):
            return ""
        for key in ("entry", "removed", "hard_removal", "reviewed", "failure", "peak"):
            state.pop(key, None)
        state["bound_side"] = quote["side"]
        entry = None
    if not entry and (not new_allowed or not 40 < remaining <= 180):
        return ""
    state["last"] = at
    state["last_quote"] = quote
    if entry:
        a, b = prob(entry["price"]), prob(quote["price"])
        if remaining <= 40 and b is not None and a - b >= .01 - 1e-10:
            issue, hard = "Material adverse moneyline move from entry inside T−40.", True
        previous = state.get("failure")
        if issue:
            if (hard or issue == PRICE_CAP_REASON or remaining <= 30
                    or (remaining > 40 and previous and 5 <= minutes(at, previous) <= 25)):
                state.update(removed=issue, hard_removal=hard)
                return "removed"
            if previous is None or minutes(at, previous) > 25:
                state["failure"] = at
        else:
            state.pop("failure", None)
            if remaining <= 30:
                state["reviewed"] = at
        return ""
    if issue:
        return "confirmation_failed" if state.pop("pending", None) else ""
    previous = state.get("pending")
    if previous and previous["side"] == quote["side"] and 5 <= minutes(at, previous["at"]) <= 25:
        state["entry"] = quote
        state.pop("pending")
        return "confirmed"
    if not previous or previous["side"] != quote["side"] or minutes(at, previous["at"]) > 25:
        state["pending"] = quote
        return "first"
    return ""


def observation(game, now, bound_side=""):
    import red_fox_favorite as rf

    moneyline = game.loc[game["market_display"].eq("MONEYLINE")]
    if len(moneyline) != 1:
        return None
    index = moneyline.index[0]
    row = moneyline.iloc[0]
    pair = rf._sides(row)
    if len(pair) != 2:
        return None
    times = {utc(q.get("source_latest_at")) for q in pair}
    if len(times) != 1 or not (at := next(iter(times))) or not 0 <= minutes(now, at) <= 12:
        return None
    identities = [rf._side_identity(q.get("flagged_side")) for q in pair]
    if not all(identities) or len(set(identities)) != 2:
        return None
    participants = str(row.get("game", "")).split(" @ ")
    if len(participants) != 2 or set(identities) != {rf._side_identity(team) for team in participants}:
        return None
    prices = [rf._line_value(q.get("current_line"), "MONEYLINE") for q in pair]
    if bound_side:
        if bound_side not in identities:
            return None
        selected = identities.index(bound_side)
    else:
        selected = max(range(2), key=lambda i: prob(prices[i]) or 0)
    side, other = pair[selected], pair[1 - selected]
    quote = dict(at=at, side=identities[selected], label=side["flagged_side"], price=prices[selected],
                 entry_line=side.get("current_line"), open_price=rf._line_value(side.get("open_line"), "MONEYLINE"),
                 opponent_price=prices[1 - selected], tickets=rf._number(side.get("bets_pct")),
                 money=rf._number(side.get("money_pct")), opponent_tickets=rf._number(other.get("bets_pct")),
                 opponent_money=rf._number(other.get("money_pct")), paired_moneyline=pair)
    opposition = "Verified cross-market contradiction." if rf._nba_cross_mismatch(game) else ""
    spread = game.loc[game["market_display"].eq("SPREAD")]
    if len(spread) == 1:
        spread = spread.iloc[0]
        support = rf._side_identity(spread.get("supported_side"))
        spread_pair = rf._sides(spread)
        quote["paired_spread"] = spread_pair
        if support and support != quote["side"] and any(
                rf._side_identity(q.get("flagged_side")) == support and q.get("reaction") in {"Contrarian", "Follow"}
                and rf._truthy(q.get("kpi_eligible")) and not rf._quality_failure(q) for q in spread_pair):
            opposition = opposition or "Verified opposing spread signal."
    return index, row, quote, rf._quality_failure(side), opposition


def state_path(data_dir):
    return Path(data_dir).parent / "var" / "nba-public-experiment" / "state.json"


def read_state(data_dir):
    try:
        games = json.loads(state_path(data_dir).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(games, dict) or any(not isinstance(game, dict) for game in games.values()):
        raise ValueError("NBA experiment journal must map fixtures to evidence")
    return games


def project(board, tracking, data_dir, now):
    import red_fox_favorite as rf

    enabled, activation = settings()
    if (not enabled and not state_path(data_dir).exists()) or board.empty:
        return board
    now = clock(now)
    nba = board.loc[board["sport"].eq("nba")]
    if nba.empty:
        return board
    board = board.copy()
    games = read_state(data_dir)
    if not activation:
        # Keep confirmed games assessable if the switch file is unavailable.
        # No new pending or confirmed selections can be created in this state.
        activation = next((game.get("activated_at") for game in games.values() if game.get("activated_at")), None)
        if not activation:
            return board
    # One distinct game ever consumes one slot, even after a removal.
    count = sum(bool(g.get("events") and any(e["stage"] == "confirmed" for e in g["events"])) for g in games.values())
    before_review = now < clock(activation) + timedelta(days=30)
    occupied = set()
    if not tracking.empty:
        qualified = tracking.loc[tracking["sport"].eq("nba") & tracking["favorite_state"].eq("qualified")]
        occupied = {str(row["game_id"]) for _, row in qualified.iterrows() if not is_experiment(row)}
    changed = False
    for event, group in nba.groupby("game_id", sort=True):
        event = str(event)
        game = games.get(event, {})
        state = game.get("state", {})
        if event in occupied or group["red_fox_favorite"].map(rf._truthy).any():
            continue
        # Keep existing Moneyline Follow first, including its first capture.
        if not state.get("entry") and (group["favorite_review_state"].eq("pending_addition").any()
                or group["_favorite_legacy_qualified"].map(rf._truthy).any()):
            continue
        allowed = enabled and before_review and count < LIMIT
        if not state.get("entry") and not allowed:
            if state.pop("pending", None):
                changed = True
            continue
        current = observation(group, now, (state.get("entry") or {}).get("side") or state.get("bound_side", ""))
        if current is None:
            if state.get("entry") and not state.get("removed"):
                board.loc[group.index[group["market_display"].eq("MONEYLINE")], "_nba_experiment_waiting"] = "true"
            continue
        index, row, quote, data_risk, opposition = current
        if rf._manual_favorite_exclusion(row) or ("nba", event, "MONEYLINE") in rf.VISIBILITY_INVALIDATED_FAVORITES:
            continue
        kickoff = utc(row.get("kickoff_iso"))
        if not kickoff or quote["at"] <= activation or now >= clock(kickoff):
            continue
        if game and game["kickoff"] != kickoff:
            if state.get("entry"):
                state.update(removed="Scheduled start changed after confirmation.", hard_removal=True)
                changed = True
                continue
            game, state = {}, {}
        remaining = minutes(kickoff, quote["at"])
        if quote["at"] > state.get("last", ""):
            if state.get("pending", {}).get("at", activation) <= activation:
                state.pop("pending", None)
            # Reinstatement is a fresh two-capture qualification, with the
            # original directional binding and a fresh verified re-entry.
            scoring = {} if state.get("removed") else state
            issue, hard = assessment(scoring, quote, data_risk, opposition)
            stage = advance(state, quote, remaining, issue, hard, allowed and minutes(kickoff, now) > 40)
            if not game and stage:
                game = games[event] = dict(kickoff=kickoff, state=state, events=[], activated_at=activation)
            if game:
                changed = True
                if stage or state.get("entry"):
                    first = not any(x["stage"] == "confirmed" for x in game["events"])
                    game["events"].append(dict(stage=stage or ("failed_capture" if issue else "verified_capture"),
                                               reason=state.get("removed") or issue,
                                               quote=quote, observed_at=utc(now)))
                    if stage == "confirmed" and first:
                        count += 1
        entry = state.get("entry")
        if not entry:
            continue
        if state.get("removed"):
            rf._late_invalidate_favorite(board, index, state["removed"], utc(now))
            board.at[index, "favorite_review_reason"] = state["removed"]
            continue
        if state.get("last") != quote["at"]:
            continue
        evidence = dict(entry_line=entry["entry_line"], entry_source_at=entry["at"],
                        source_state_at=quote["at"], t30_verified_at=state.get("reviewed", ""),
                        experimental=True, activated_at=activation, current_line=quote["entry_line"],
                        open_line=quote["open_price"], bets_pct=quote["tickets"], money_pct=quote["money"])
        values = dict(red_fox_favorite="true", favorite_side=quote["label"], favorite_pathway=PATHWAY, favorite_rule_version=VERSION,
                      favorite_first_qualified_at=entry["at"], favorite_final_qualified_at=quote["at"], favorite_state="qualified",
                      favorite_originally_qualified="true", favorite_snapshot_id=rf._snapshot_id(row, quote["at"]),
                      favorite_supporting_evidence=packed(evidence), favorite_reason="Experimental NBA Public Favorite · favorable retention",
                      state_as_of_utc=quote["at"])
        for column, value in values.items():
            board.at[index, column] = value
    if changed:
        path = state_path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with atomic_text(path, packed(games)):
            pass
    return board


def reconcile(live, candidates, data_dir, now):
    from red_fox_favorite import _side_identity, _truthy

    if "favorite_rule_version" not in live and (candidates.empty or "favorite_rule_version" not in candidates
                                                or not candidates["favorite_rule_version"].eq(VERSION).any()):
        return live
    versions = live.get("favorite_rule_version", pd.Series("", index=live.index)).eq(VERSION)
    frozen = versions & live.get("freeze_method", pd.Series("", index=live.index)).eq(HANDOFF)
    result = live.loc[~versions | frozen].copy()
    if candidates.empty or "favorite_rule_version" not in candidates:
        return result
    try:
        games = read_state(data_dir)
    except (OSError, ValueError) as error:
        print(f"[nba-experiment] New handoffs held: {type(error).__name__}", flush=True)
        return result
    occupied = set(result.loc[result["sport"].eq("nba") & result["red_fox_favorite"].astype(str).str.lower().eq("true"),
                              "game_id"].astype(str)) if not result.empty else set()
    additions = []
    for row in candidates.loc[candidates["favorite_rule_version"].eq(VERSION)].to_dict("records"):
        event = str(row["game_id"])
        if event in occupied or event not in games:
            continue
        game = games[event]
        state = game["state"]
        entry, final = state.get("entry"), state.get("last_quote")
        if not entry or not final or state.get("removed") or not state.get("reviewed") or clock(now) < clock(game["kickoff"]):
            continue
        if not price_allowed(entry) or not price_allowed(final):
            continue
        try:
            evidence = json.loads(row["favorite_supporting_evidence"])
        except (KeyError, TypeError, ValueError):
            continue
        if (not _truthy(row.get("red_fox_favorite")) or _truthy(row.get("favorite_late_invalidated"))
                or _side_identity(row.get("favorite_side")) != entry["side"]
                or utc(row["kickoff_iso"]) != game["kickoff"] or not 0 < minutes(game["kickoff"], final["at"]) <= 12
                or not 0 < minutes(game["kickoff"], state["reviewed"]) <= 30
                or evidence.get("source_state_at") != final["at"] or evidence.get("entry_source_at") != entry["at"]
                or evidence.get("entry_line") != entry["entry_line"] or evidence.get("t30_verified_at") != state["reviewed"]):
            continue
        row.update(freeze_method=HANDOFF, frozen_at_utc=utc(now), final_pregame_state_at_utc=final["at"])
        additions.append(row)
        occupied.add(event)
    return pd.concat([result, pd.DataFrame(additions)], ignore_index=True, sort=False) if additions else result
