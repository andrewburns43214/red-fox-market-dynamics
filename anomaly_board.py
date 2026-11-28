import json
import math
import re
from datetime import datetime, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd


KEY_NUMBERS_BY_SPORT = {
    "nfl": [3, 7, 10, 14, 17],
    "ncaaf": [3, 7, 10, 14, 17, 21],
}

MEANINGFUL_MOVE_BY_MARKET = {
    "SPREAD": 0.5,
    "TOTAL": 1.0,
    "MONEYLINE": 15.0,
}

HOLD_MOVE_BY_MARKET = {
    "SPREAD": 0.25,
    "TOTAL": 0.5,
    "MONEYLINE": 1.0,
}

MEANINGFUL_PRICE_MOVE_PCT = 2.5
HOLD_PRICE_MOVE_PCT = 1.0
MARKET_MOVE_PRICE_PCT = 3.0
MARKET_MOVE_LINE_BY_SPORT = {
    "nfl": {"SPREAD": 1.0, "TOTAL": 1.5},
    "ncaaf": {"SPREAD": 1.5, "TOTAL": 1.5},
    "cfb": {"SPREAD": 1.5, "TOTAL": 1.5},
    "nba": {"SPREAD": 1.5, "TOTAL": 2.0},
    "ncaab": {"SPREAD": 1.5, "TOTAL": 2.0},
    "cbb": {"SPREAD": 1.5, "TOTAL": 2.0},
    "mlb": {"SPREAD": 1.0, "TOTAL": 1.0},
    "nhl": {"SPREAD": 0.5, "TOTAL": 0.5},
    "ufc": {"SPREAD": 1.5, "TOTAL": 1.5},
}
HEAVY_FAVORITE_ODDS = -300
EXTREME_UNDERDOG_ODDS = 300
PARLAY_RISK_ODDS = -200
EXPENSIVE_POINT_PRICE_ODDS = -125
HIGH_SPREAD_BY_SPORT = {
    "nfl": 10.0,
    "ncaaf": 21.0,
    "nba": 12.0,
    "ncaab": 15.0,
}
LATE_WINDOW_HOURS_BY_SPORT = {
    "nfl": 6.0,
    "ncaaf": 6.0,
    "cfb": 6.0,
}
MIN_CANDIDATE_OBSERVATIONS = 3
MIN_FREEZE_FADE_OBSERVATIONS = 4
WHIPSAW_RECOVERY_MIN_OBSERVATIONS = 4
WHIPSAW_RECOVERY_MIN_HOURS = 2.0
ROLE_PRESSURE_MIN_BOTH = 55.0
ROLE_PRESSURE_CONCENTRATION = 70.0


def build_anomaly_outputs(latest_side_df, history_df, l2_df=None, as_of=None):
    latest_side_df = (latest_side_df if latest_side_df is not None else pd.DataFrame()).copy()
    history_df = (history_df if history_df is not None else pd.DataFrame()).copy()
    l2_df = (l2_df if l2_df is not None else pd.DataFrame()).copy()

    if latest_side_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    as_of = _coerce_ts(as_of) or datetime.now(timezone.utc)

    latest_side_df["market_display"] = latest_side_df.get("market_display", "").fillna("").astype(str).str.upper()
    latest_side_df["sport"] = latest_side_df.get("sport", "").fillna("").astype(str).str.lower()
    latest_side_df["game_id"] = latest_side_df.get("game_id", "").fillna("").astype(str)
    latest_side_df["side_key"] = latest_side_df.get("side_key", latest_side_df.get("side", "")).fillna("").astype(str)

    if not history_df.empty:
        history_df["timestamp"] = pd.to_datetime(history_df.get("timestamp"), errors="coerce", utc=True, format="mixed")
        history_df = history_df.dropna(subset=["timestamp"]).copy()
        history_df["market_display"] = history_df.get("market_display", "").fillna("").astype(str).str.upper()
        history_df["sport"] = history_df.get("sport", "").fillna("").astype(str).str.lower()
        history_df["game_id"] = history_df.get("game_id", "").fillna("").astype(str)
        history_df["side_key"] = history_df.get("side_key", history_df.get("side", "")).fillna("").astype(str)

        # Timeline history is only needed for markets represented in the current board.
        # Filtering before the group-by prevents old, unrelated snapshots from delaying
        # the live report without shortening any displayed market's timeline.
        history_key_cols = ["sport", "game_id", "market_display", "side_key"]
        candidate_keys = latest_side_df[history_key_cols].drop_duplicates()
        history_df = history_df.merge(candidate_keys, on=history_key_cols, how="inner")
        # A two-sided market must build both price paths from the same complete
        # captures.  Otherwise a side-specific first observation can make one
        # total appear to have two opening numbers.  Preserve one-sided inputs
        # for diagnostic/unit paths; only markets represented by two current
        # sides require paired historical captures.
        market_id_cols = ["sport", "game_id", "market_display"]
        market_keys = [*market_id_cols, "timestamp"]
        expected_sides = (
            latest_side_df.groupby(market_id_cols, dropna=False)["side_key"].nunique()
            .reset_index(name="expected_side_count")
        )
        complete_captures = (
            history_df.groupby(market_keys, dropna=False)["side_key"].nunique()
            .reset_index(name="side_count")
            .merge(expected_sides, on=market_id_cols, how="left")
        )
        valid_captures = complete_captures[
            (complete_captures["expected_side_count"] < 2)
            | (complete_captures["side_count"] >= complete_captures["expected_side_count"])
        ][market_keys]
        history_df = history_df.merge(valid_captures, on=market_keys, how="inner")

    if not l2_df.empty:
        l2_df["timestamp"] = pd.to_datetime(l2_df.get("timestamp"), errors="coerce", utc=True, format="mixed")
        l2_df = l2_df.dropna(subset=["timestamp"]).copy()
        l2_df["sport"] = l2_df.get("sport", "").fillna("").astype(str).str.lower()
        l2_df["market"] = l2_df.get("market", "").fillna("").astype(str).str.upper()
        l2_df["side_norm"] = l2_df.get("side", "").fillna("").astype(str).map(_normalize_side_label)
        active_keys = set(latest_side_df.get("canonical_key", pd.Series(dtype=str)).fillna("").astype(str))
        l2_df = l2_df[l2_df.get("canonical_key", "").fillna("").astype(str).isin(active_keys)].copy()

    history_groups = {}
    if not history_df.empty:
        for group_key, group in history_df.groupby(["sport", "game_id", "market_display", "side_key"], dropna=False):
            history_groups[group_key] = group.sort_values("timestamp", kind="mergesort")

    board_rows = []
    event_rows = []
    pair_cols = ["sport", "game_id", "market_display"]

    for pair_key, pair_df in latest_side_df.groupby(pair_cols, dropna=False):
        pair_rows = []
        for _, side_row in pair_df.iterrows():
            latest_key = (
                str(side_row.get("sport", "")).lower(),
                str(side_row.get("game_id", "")),
                str(side_row.get("market_display", "")).upper(),
                str(side_row.get("side_key", "")),
            )
            hist = history_groups.get(latest_key)
            evaluation = _evaluate_side(side_row, hist, pair_df, l2_df, as_of)
            if evaluation is None:
                continue
            pair_rows.append(evaluation)
            event_rows.extend(evaluation.pop("_event_rows"))
        board_rows.extend(pair_rows)

    board_df = pd.DataFrame(board_rows)
    events_df = pd.DataFrame(event_rows)

    if board_df.empty:
        return board_df, events_df

    board_df = _assign_pair_evidence_roles(board_df)

    board_df = board_df.sort_values(
        ["anomaly_sort", "maturity_sort", "severity_sort", "kickoff_sort", "game", "market_display"],
        ascending=[True, True, False, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    board_df["board_rank"] = range(1, len(board_df) + 1)
    # The one-side-per-market publisher uses maturity and kickoff to preserve
    # the same ordering rationale in the final public board.

    if not events_df.empty:
        events_df = events_df.sort_values(
            ["sport", "game_id", "market_display", "flagged_side", "timestamp"],
            ascending=[True, True, True, True, True],
            kind="mergesort",
        ).reset_index(drop=True)

    return board_df, events_df


def _assign_pair_evidence_roles(board_df):
    """Describe qualifying pressure and any opposing resistance response.

    Role assignment runs after classification and uses only already-observed
    split/response evidence.  It must not vote in classification, scoring,
    board rank, or directional-lean decisions.
    """
    work = board_df.copy()
    work["evidence_role"] = ""
    work["evidence_polarity"] = "neutral"
    keys = ["sport", "game_id", "market_display"]
    for _, indices in work.groupby(keys, dropna=False, sort=False).groups.items():
        group_indices = list(indices)
        pressure_indices = [index for index in group_indices if _qualifies_for_pressure_role(work.loc[index])]
        if len(pressure_indices) != 1:
            continue
        pressure_index = pressure_indices[0]
        work.at[pressure_index, "evidence_role"] = "Pressure Side"
        work.at[pressure_index, "evidence_polarity"] = "adverse"
        counterparts = [index for index in group_indices if index != pressure_index]
        if len(counterparts) == 1 and _qualifies_for_resistance_role(work.loc[pressure_index]):
            work.at[counterparts[0], "evidence_role"] = "Resistance Side"
            work.at[counterparts[0], "evidence_polarity"] = "supportive"
    return work


def _qualifies_for_pressure_role(side):
    """Use symmetric split concentration without creating a new signal."""
    context = {part.strip() for part in str(side.get("context_chips", "")).split("|") if part.strip()}
    if "Split Cap" in context or "Heavy Favorite" in context:
        return False
    bets_pct = _num(side.get("bets_pct"))
    money_pct = _num(side.get("money_pct"))
    return (
        bets_pct >= ROLE_PRESSURE_MIN_BOTH
        and money_pct >= ROLE_PRESSURE_MIN_BOTH
        and max(bets_pct, money_pct) >= ROLE_PRESSURE_CONCENTRATION
    )


def _qualifies_for_resistance_role(pressure_side):
    """Require adverse or held evidence; pressure alone is insufficient."""
    response = str(pressure_side.get("response_direction", "")).strip().upper()
    reaction = str(pressure_side.get("reaction", "")).strip()
    path = str(pressure_side.get("path", "")).strip()
    if reaction == "Freeze":
        return True
    if response == "AGAINST":
        return True
    # An active reversal can finish near open without establishing durable
    # resistance.  Recovered reversals are relabeled before this role pass.
    return path == "Held"


def select_market_leaders(board_df):
    """Publish one evidence-leading side for each game and market.

    The board is an at-a-glance market list; the timeline remains the place to
    compare both sides.  A previously recorded signal takes precedence so a
    valid signal is not hidden by a later, less notable live update.
    """
    if board_df is None or board_df.empty:
        return pd.DataFrame() if board_df is None else board_df.copy()

    keys = ["sport", "game_id", "market_display"]
    work = _assign_pair_evidence_roles(board_df)
    for column in keys:
        if column not in work.columns:
            work[column] = ""
    current_reaction = work.get("reaction", pd.Series("Watch", index=work.index))
    # Recorded signals are immutable timeline evidence, not the current public
    # market read.  Using them as the board's primary state can make a Watch
    # chip render beside a Contrarian rationale, which is misleading.
    effective_reaction = current_reaction.fillna("Watch")
    context = work.get("context_chips", pd.Series("", index=work.index)).fillna("").astype(str)
    market_move = context.str.contains(r"(?:^|\|)\s*Market Move\s*(?:\||$)", regex=True)
    price_risk = context.str.contains(r"(?:^|\|)\s*Price Risk\s*(?:\||$)", regex=True)
    unreliable_move = context.str.contains(r"Split Cap|Heavy Favorite", regex=True)
    # Current independently material movement ranks above a held public split.
    # Capped split and heavy-favorite markets remain downranked as context only.
    work["_signal_rank"] = effective_reaction.map({"Contrarian": 0, "Freeze": 3, "Follow": 4, "Watch": 5}).fillna(6).astype(float)
    # Keep a high-spread or extreme-price Contrarian visible, but let an
    # otherwise comparable clean Contrarian lead the board.
    work.loc[price_risk & (effective_reaction == "Contrarian"), "_signal_rank"] = 0.5
    work.loc[market_move & ~unreliable_move & (effective_reaction != "Contrarian"), "_signal_rank"] = 2
    # An extreme price is useful movement context, but a clean market move is
    # more comparable across the board. Keep confirmed Contrarian evidence in
    # its own class rather than erasing it because of the attached price risk.
    work.loc[market_move & price_risk & ~unreliable_move & (effective_reaction == "Watch"), "_signal_rank"] = 2.5
    anomaly_sort = work.get("anomaly_sort", pd.Series(99, index=work.index))
    severity_sort = work.get("severity_sort", pd.Series(0, index=work.index))
    maturity_sort = work.get("maturity_sort", pd.Series(0, index=work.index))
    kickoff_sort = work.get("kickoff_sort", pd.Series("", index=work.index))
    work["_anomaly_sort"] = pd.to_numeric(anomaly_sort, errors="coerce").fillna(99)
    work["_severity_sort"] = pd.to_numeric(severity_sort, errors="coerce").fillna(0)
    work["_maturity_sort"] = pd.to_numeric(maturity_sort, errors="coerce").fillna(0)
    work["_kickoff_sort"] = kickoff_sort.fillna("").astype(str)

    work = work.sort_values(
        ["_signal_rank", "_anomaly_sort", "_maturity_sort", "_severity_sort", "_kickoff_sort", "flagged_side"],
        ascending=[True, True, True, False, True, True],
        kind="mergesort",
    )
    # A published board row remains one ranked market, but carries an exact
    # two-side snapshot so the UI never has to invent the opposing price,
    # split, or signal context from a single-side leader.
    side_fields = [
        "flagged_side", "bets_pct", "money_pct", "open_line", "current_line",
        "reaction", "recorded_reaction", "path", "context_chips", "anomaly_chips", "data_badge",
        "broader_market_comparison", "line_dir_changes", "return_toward_open",
        "material_direction_changes", "whipsaw_retention_ratio", "whipsaw_confirmation_ready",
        "whipsaw_confirmation_minutes", "cfb_whipsaw_retention_minutes", "max_excursion", "move_abs", "path_min", "path_max",
        "observed_path", "line_move_abs", "price_move_pct", "observation_count", "key_numbers_crossed",
        "source_latest_at",
        "active_worsening_reversal",
        "action_side", "action_type", "kpi_eligible", "evidence_role", "evidence_polarity",
        "response_direction", "whipsaw_recovered", "key_number_pinned", "severity_sort",
    ]
    available_side_fields = [field for field in side_fields if field in work.columns]
    side_payload = (
        work.groupby(keys, dropna=False, sort=False)[available_side_fields]
        .apply(lambda group: json.dumps(group.fillna("").to_dict("records"), separators=(",", ":")))
        .rename("market_sides")
        .reset_index()
    )
    leaders = work.drop_duplicates(keys, keep="first").copy()
    leaders = leaders.merge(side_payload, on=keys, how="left", validate="one_to_one")
    semantics = leaders.apply(_market_read_semantics, axis=1, result_type="expand")
    leaders[["read_anchor_side", "supported_side"]] = semantics
    # Compatibility alias for historical consumers.  ``supported_side`` is
    # the sole authoritative directional contract; an anchor is descriptive.
    leaders["directional_lean_side"] = leaders["supported_side"]
    # The board consumes this prebuilt market-level explanation verbatim.  Keep
    # narrative logic beside the evaluated evidence rather than duplicating it
    # in the browser, where only partial facts are available.
    leaders["market_rationale"] = leaders.apply(_market_rationale, axis=1)
    leaders = leaders.sort_values(
        ["_signal_rank", "_anomaly_sort", "_maturity_sort", "_severity_sort", "_kickoff_sort", "game", "market_display"],
        ascending=[True, True, True, False, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    leaders["board_rank"] = range(1, len(leaders) + 1)
    return leaders.drop(columns=["_signal_rank", "_anomaly_sort", "_maturity_sort", "_severity_sort", "_kickoff_sort"], errors="ignore")


def _market_read_semantics(leader):
    """Return (descriptive anchor, confirmed supported side).

    Contrarian and Follow are inherently directional.  Freeze is directional
    only when the evaluator has emitted an eligible FADE CANDIDATE.  Watch and
    every path/context/evidence chip are non-directional.  Evaluate every side
    so a descriptive Freeze cannot mask a confirmed read on its counterpart.
    """
    try:
        sides = json.loads(str(leader.get("market_sides", "[]")))
    except (TypeError, json.JSONDecodeError):
        sides = []
    if not sides:
        return "", ""
    pressure = next((side for side in sides if str(side.get("evidence_role", "")) == "Pressure Side"), None)
    resistance = next((side for side in sides if str(side.get("evidence_role", "")) == "Resistance Side"), None)
    base_anchor = min(sides, key=_rationale_side_rank)
    supported = _confirmed_supported_side(sides, str(leader.get("market_display", "")))
    if pressure is not None and resistance is not None:
        anchor_side = str(resistance.get("flagged_side", "")).strip()
        return anchor_side, supported

    anchor_side = str(base_anchor.get("flagged_side", "")).strip()
    return anchor_side, supported


def _confirmed_supported_side(sides, market):
    """Resolve independent directional evidence to one exact published side."""
    labels = [str(side.get("flagged_side", "")).strip() for side in sides]
    by_identity = {_market_side_identity(label, market): label for label in labels if label}
    candidates = []
    for side in sides:
        reaction = str(side.get("reaction") or "Watch").strip()
        if reaction in {"Contrarian", "Follow"}:
            candidates.append(str(side.get("flagged_side", "")).strip())
        elif reaction == "Freeze":
            eligible = str(side.get("kpi_eligible", "")).strip().lower() == "true"
            action_type = str(side.get("action_type", "")).strip().upper()
            if eligible and action_type == "FADE CANDIDATE":
                candidates.append(str(side.get("action_side", "")).strip())

    identities = {
        _market_side_identity(candidate, market)
        for candidate in candidates
        if _market_side_identity(candidate, market) in by_identity
    }
    if len(identities) != 1:
        return ""
    return by_identity[next(iter(identities))]


def _market_side_identity(value, market):
    text = str(value or "").strip()
    if str(market or "").strip().upper() == "TOTAL":
        if re.match(r"^(?:under|u\b)", text, re.IGNORECASE):
            return "under"
        if re.match(r"^(?:over|o\b)", text, re.IGNORECASE):
            return "over"
        return ""
    team = re.sub(r"\s[+-]\d+(?:\.\d+)?(?:\s.*)?$", "", text)
    return re.sub(r"[^a-z0-9]+", "", team.lower())


def _market_rationale(leader):
    """Build one factual, whole-market rationale from the paired side payload.

    Classification remains side-level.  This layer only explains the paired
    relationship in primary-read -> exact behavior -> context/risk order.
    """
    try:
        sides = json.loads(str(leader.get("market_sides", "[]")))
    except (TypeError, json.JSONDecodeError):
        sides = []
    if len(sides) < 2:
        return str(leader.get("reason", "Market evidence is still loading.")).strip()

    market = str(leader.get("market_display", "")).upper()
    sides = sides[:2]
    strongest = min(sides, key=_rationale_side_rank)
    # Watch is explicitly non-directional. Its explanation should still lead
    # with the most informative factual movement, rather than whichever paired
    # side happened to sort first in the source payload.
    if str(strongest.get("reaction") or "Watch").strip() == "Watch":
        strongest = _watch_rationale_side(sides, market, strongest)
    other = next((side for side in sides if side is not strongest), sides[1])
    primary = str(strongest.get("reaction") or "Watch").strip()
    context = _rationale_context(strongest)
    other_context = _rationale_context(other)
    strongest_name = _rationale_side_name(strongest, market)
    other_name = _rationale_side_name(other, market)
    strongest_support = _rationale_support(strongest)
    other_support = _rationale_support(other)

    if "Split Cap" in context or "Split Cap" in other_context:
        sentence = (
            f"{_rationale_transition(strongest_name, strongest.get('open_line'), strongest.get('current_line'))}, "
            "but the source returned a capped 0%/100% split, so this market is shown for price context only."
        )
        if "Whipsaw" in context or "Whipsaw" in other_context:
            sentence += " Its price path also reversed, adding Whipsaw risk."
        return sentence
    has_heavy_favorite = "Heavy Favorite" in context or "Heavy Favorite" in other_context
    if has_heavy_favorite and not str(leader.get("supported_side", "")).strip():
        return (
            f"{_rationale_transition(strongest_name, strongest.get('open_line'), strongest.get('current_line'))}. "
            "A heavy moneyline favorite has concentrated tickets; that may be parlay-driven, so the split remains context only."
        )

    if primary == "Contrarian":
        sentence = _rationale_contrarian(strongest, other, market, strongest_name, other_name, other_support)
    elif primary == "Freeze":
        response = str(strongest.get("response_direction", "")).upper()
        if response == "AGAINST":
            sentence = (
                f"{strongest_name} has {strongest_support}, but its number held while the attached price moved against that pressure. "
                f"{other_name} is the resistance side and evidence anchor."
            )
        else:
            sentence = (
                f"{strongest_name} has {strongest_support}, but heavy pressure produced no meaningful favorable response. "
                f"{other_name} is the resistance side and evidence anchor."
            )
    elif primary == "Follow":
        sentence = _rationale_follow(strongest, market, strongest_name, strongest_support)
    else:
        sentence = _rationale_watch(strongest, other, market, strongest_name, other_name, strongest_support, other_support, context)

    recovered_whipsaw = "Whipsaw Recovered" in context or "Whipsaw Recovered" in other_context
    has_whipsaw = "Whipsaw" in context or "Whipsaw" in other_context
    if has_whipsaw and recovered_whipsaw and "whipsaw" not in sentence.lower() and "reversed" not in sentence.lower():
        sentence += " The path reversed earlier and has partly recovered, but the mixed path still carries Whipsaw risk."
    elif has_whipsaw and "whipsaw" not in sentence.lower() and "reversed" not in sentence.lower():
        sentence += " The path later reversed, adding Whipsaw risk."
    elif recovered_whipsaw:
        sentence += " An earlier reversal has since made a durable reset under continued split pressure."
    if "Late" in context:
        sentence += " The move first appeared inside the closing window."
    if "Market Lag" in context:
        broader = str(strongest.get("broader_market_comparison", "")).strip()
        sentence += " " + (broader if broader else "The broader market moved while DraftKings remained near open.")
    keys = _rationale_key_numbers(strongest)
    if keys:
        sentence += f" It crossed or touched key number{'s' if len(keys) > 1 else ''} {', '.join(keys)}."
    if "Price Risk" in context:
        sentence += " Price risk limits how much weight to place on the move alone."
    if has_heavy_favorite:
        sentence += " Heavy-favorite concentration remains risk context and does not create the supported side."
    if str(strongest.get("data_badge", "")).upper() == "THIN":
        sentence += " Only two valid snapshots are available, so the read is preliminary."
    return _finish_sentence(sentence)


def _rationale_context(side):
    context = {value.strip() for value in str(side.get("context_chips", "")).split("|") if value.strip()}
    path = str(side.get("path", "")).strip()
    if path:
        context.add(path)
    return context


def _rationale_side_rank(side):
    primary = str(side.get("reaction") or "Watch").strip()
    primary_rank = {"Contrarian": 0, "Freeze": 1, "Follow": 2, "Watch": 3}.get(primary, 4)
    context = _rationale_context(side)
    context_rank = 9
    # Public Pressure is adverse context for the side receiving it.  It must
    # never improve that side's evidence rank merely by existing as a tag.
    for index, label in enumerate(["Market Lag", "Whipsaw", "Juice Move", "Low Bets / High $", "Developing Read", "Market Move", "Ticket-led"]):
        if label in context or str(side.get("path", "")) == label:
            context_rank = index
            break
    return primary_rank, context_rank, -float(side.get("severity_sort") or 0)


def _watch_rationale_side(sides, market, fallback):
    """Select the most informative factual movement for neutral Watch copy.

    This affects prose only. It neither assigns a signal nor changes the
    read-anchor/directional-lean fields used by the board.
    """
    def rank(side):
        moved, toward, magnitude = _rationale_movement(side, market)
        support = _num(side.get("bets_pct")) + _num(side.get("money_pct"))
        return (int(moved), int(toward), magnitude, support)

    return max(sides, key=rank, default=fallback)


def _rationale_movement(side, market):
    """Return (measurable, toward_this_side, magnitude) for display prose."""
    open_line = str(side.get("open_line", "")).strip()
    current_line = str(side.get("current_line", "")).strip()
    open_number = _num(_rationale_line_number(open_line))
    current_number = _num(_rationale_line_number(current_line))
    open_odds = _num(_rationale_odds(open_line))
    current_odds = _num(_rationale_odds(current_line))

    # Standalone moneyline prices are not parenthesized.
    if market == "MONEYLINE":
        open_odds = _num(open_line)
        current_odds = _num(current_line)
        if not (math.isfinite(open_odds) and math.isfinite(current_odds)):
            return False, False, 0.0
        delta = _implied_probability(current_odds) - _implied_probability(open_odds)
        return not math.isclose(delta, 0.0, abs_tol=1e-9), delta > 0, abs(delta)

    if math.isfinite(open_number) and math.isfinite(current_number) and not math.isclose(open_number, current_number, abs_tol=1e-9):
        delta = current_number - open_number
        if market == "TOTAL":
            toward = delta > 0 if "over" in str(side.get("flagged_side", "")).lower() else delta < 0
        else:
            toward = delta < 0
        return True, toward, abs(delta)
    if math.isfinite(open_odds) and math.isfinite(current_odds):
        delta = _implied_probability(current_odds) - _implied_probability(open_odds)
        return not math.isclose(delta, 0.0, abs_tol=1e-9), delta > 0, abs(delta)
    return False, False, 0.0


def _implied_probability(odds):
    return -odds / (-odds + 100) if odds < 0 else 100 / (odds + 100)


def _rationale_side_name(side, market):
    name = str(side.get("flagged_side", "")).strip()
    if market == "TOTAL":
        return name or "the total side"
    return re.sub(r"\s*\([^)]*\)\s*$", "", name) or "the listed side"


def _rationale_support(side):
    return f"{_rationale_pct(side.get('bets_pct'))} bets / {_rationale_pct(side.get('money_pct'))} money"


def _rationale_pct(value):
    number = _num(value)
    return f"{number:.0f}%" if math.isfinite(number) else "—"


def _rationale_line_number(line):
    text = str(line or "")
    match = re.search(r"(?:^|\s)[OU]\s*([+-]?\d+(?:\.\d+)?)", text, re.I)
    if match:
        return match.group(1)
    match = re.search(r"([+-]?\d+(?:\.\d+)?)", text)
    return match.group(1) if match else ""


def _rationale_base_line(line):
    return re.sub(r"\s*\([^)]*\)\s*$", "", str(line or "")).strip()


def _rationale_odds(line):
    match = re.search(r"\(([-+]\d+)\)\s*$", str(line or ""))
    return match.group(1) if match else ""


def _rationale_transition(subject, open_line, current_line):
    """Describe a line faithfully without claiming a stationary price moved."""
    open_text, current_text = str(open_line or "").strip(), str(current_line or "").strip()
    if open_text == current_text:
        return f"{subject} held at {_rationale_base_line(current_text) or current_text}"
    return f"{subject} moved {open_text} → {current_text}"


def _rationale_contrarian(side, other, market, side_name, other_name, other_support):
    open_line, current_line = str(side.get("open_line", "")), str(side.get("current_line", ""))
    base_open, base_current = _rationale_base_line(open_line), _rationale_base_line(current_line)
    old_odds, new_odds = _rationale_odds(open_line), _rationale_odds(current_line)
    if str(side.get("path", "")) == "Juice Move" and base_open == base_current:
        return f"Despite {other_support} on {other_name}, price/juice moved {old_odds} → {new_odds} toward {side_name}, against the heavier-supported side."
    if market == "TOTAL":
        start, end = _rationale_line_number(open_line), _rationale_line_number(current_line)
        try:
            verb = "fell" if float(end) < float(start) else "rose" if float(end) > float(start) else "held"
        except (TypeError, ValueError):
            verb = "moved"
        return f"Despite {other_support} on {other_name}, the line moved {start} → {end} toward {side_name}, against the heavier-supported side."
    if market == "MONEYLINE":
        return f"Despite {other_support} on {other_name}, the moneyline price moved {open_line} → {current_line} toward {side_name}, against the heavier-supported side."
    return f"Despite {other_support} on {other_name}, the line moved {open_line} → {current_line} toward {side_name}, against the heavier-supported side."


def _rationale_follow(side, market, side_name, support):
    open_line, current_line = str(side.get("open_line", "")), str(side.get("current_line", ""))
    base_open, base_current = _rationale_base_line(open_line), _rationale_base_line(current_line)
    old_odds, new_odds = _rationale_odds(open_line), _rationale_odds(current_line)
    if open_line == current_line:
        return f"{side_name} has {support} and held at {_rationale_base_line(current_line) or current_line}; no price movement is implied."
    if str(side.get("path", "")) == "Juice Move" and base_open == base_current:
        return f"{side_name} has {support}, and price/juice moved {old_odds} → {new_odds} in the same direction."
    if market == "TOTAL":
        start, end = _rationale_line_number(open_line), _rationale_line_number(current_line)
        try:
            verb = "rose" if float(end) > float(start) else "fell" if float(end) < float(start) else "held"
        except (TypeError, ValueError):
            verb = "moved"
        return f"{side_name} has {support}, and the line moved {start} → {end} in the same direction."
    if market == "MONEYLINE":
        return f"{side_name} has {support}, and the moneyline price moved {open_line} → {current_line} in the same direction."
    return f"{side_name} has {support}, and the line moved {open_line} → {current_line} in the same direction."


def _rationale_watch(side, other, market, side_name, other_name, side_support, other_support, context):
    path = str(side.get("path", "")).strip()
    open_line, current_line = str(side.get("open_line", "")), str(side.get("current_line", ""))
    moved, toward, magnitude = _rationale_movement(side, market)
    bets_pct, money_pct = _num(side.get("bets_pct")), _num(side.get("money_pct"))
    base_open, base_current = _rationale_base_line(open_line), _rationale_base_line(current_line)
    old_odds, new_odds = _rationale_odds(open_line), _rationale_odds(current_line)
    point_moved = base_open != base_current
    if (
        market in {"SPREAD", "TOTAL"}
        and point_moved and moved and toward and magnitude > 0
        and 35 < bets_pct < 70 and money_pct >= 55
    ):
        start, end = _rationale_line_number(open_line), _rationale_line_number(current_line)
        return (
            f"{side_name} moved {magnitude:.1f} points from {start} to {end} with {side_support}, "
            f"but its {bets_pct:.0f}% share of bets is below the 70% required for Follow, so the market remains Watch."
        )
    if (
        market in {"SPREAD", "TOTAL"}
        and base_open == base_current
        and old_odds and new_odds and old_odds != new_odds
        and moved and toward
        and 35 < bets_pct < 70 and money_pct >= 55
    ):
        market_name = "spread" if market == "SPREAD" else "total"
        held_number = _rationale_line_number(current_line) if market == "TOTAL" else base_current
        return (
            f"{side_name} has {side_support}. The {market_name} held at {held_number} while the attached price "
            f"moved {old_odds} → {new_odds} toward that side. This is a modest response, and its {bets_pct:.0f}% "
            "share of bets is below the 70% required for Follow, so the market remains Watch."
        )
    if open_line == current_line and path not in {"Whipsaw", "Juice Move"}:
        return f"{side_name} has {side_support} versus {other_name} at {other_support}, and held at {_rationale_base_line(current_line) or current_line}."
    if "Whipsaw" in context or path == "Whipsaw":
        if market == "TOTAL":
            end = _rationale_line_number(current_line)
            return f"The total reversed direction and returned near {end}, leaving neither side with sustained control."
        return f"{side_name} and {other_name} traded through a reversal, leaving neither side with sustained control."
    if "Juice Move" in context or path == "Juice Move":
        base_open, base_current = _rationale_base_line(open_line), _rationale_base_line(current_line)
        old_odds, new_odds = _rationale_odds(open_line), _rationale_odds(current_line)
        if base_open == base_current:
            return f"{side_name} stayed {base_current} while price/juice moved {old_odds} → {new_odds}."
        return f"{side_name} moved {open_line} → {current_line}, with price/juice doing most of the work."
    if "Low Bets / High $" in context:
        return f"Only {_rationale_pct(side.get('bets_pct'))} of tickets are on {side_name}, but {_rationale_pct(side.get('money_pct'))} of money is there; the market moved {open_line} → {current_line}. The split conflict keeps the market on Watch."
    if "Developing Read" in context:
        return f"{side_name} has {side_support} and the market moved {open_line} → {current_line}, but remains below the confirmed threshold."
    if "Ticket-led" in context:
        return f"{side_name} has {side_support}; ticket support exceeds money support, so the move has not earned a confirmed read."
    if "Public Pressure" in context:
        return f"{side_name} has concentrated support at {side_support}, but the market has not produced a meaningful confirming move."
    if "Market Move" in context:
        return f"{side_name} moved {open_line} → {current_line}; the change is material, but the current split does not create a confirmed directional read."
    if open_line != current_line:
        return f"{side_name} moved {open_line} → {current_line}, but the available split and movement do not yet establish a confirmed direction."
    return f"{side_name} has {side_support} versus {other_name} at {other_support}, but the market remains near the opener without a meaningful response."


def _rationale_key_numbers(side):
    raw = str(side.get("key_numbers_crossed", "")).strip()
    if raw:
        return [value.strip().lstrip("K") for value in raw.split("|") if value.strip()]
    fallback = str(side.get("context_chips", ""))
    return re.findall(r"\bK(\d+)\b", fallback)


def _evaluate_side(latest_row, history_rows, pair_df, l2_df, as_of):
    market = str(latest_row.get("market_display", "")).upper()
    sport = str(latest_row.get("sport", "")).lower()
    if market not in MEANINGFUL_MOVE_BY_MARKET:
        return None

    points = _build_history_points(history_rows, market)
    observation_count = len(points)
    if observation_count < 2:
        return None

    line_move_threshold = MEANINGFUL_MOVE_BY_MARKET[market]
    line_hold_threshold = HOLD_MOVE_BY_MARKET[market]
    move_threshold = MEANINGFUL_PRICE_MOVE_PCT if market == "MONEYLINE" else line_move_threshold
    hold_threshold = HOLD_PRICE_MOVE_PCT if market == "MONEYLINE" else line_hold_threshold
    open_value = points[0]["value"]
    current_value = points[-1]["value"]
    high_spread = market == "SPREAD" and abs(current_value) >= HIGH_SPREAD_BY_SPORT.get(sport, float("inf"))
    if high_spread:
        # A half-point around a 25-plus-point college spread is common noise;
        # require a full point before it can qualify through line movement.
        line_move_threshold = max(line_move_threshold, 1.0)
    line_move_abs = abs(quote_change(open_value, current_value, market))
    price_move_pct = _price_move_abs(points)
    move_abs = _movement_abs(points, market)

    dir_changes = _count_direction_changes(points, market)
    material_dir_changes = _count_material_direction_changes(points, market, move_threshold)
    max_excursion = _max_excursion(points, market)
    path_min = min(_motion_value(point, market) for point in points)
    path_max = max(_motion_value(point, market) for point in points)
    line_moved = line_move_abs >= line_move_threshold
    juice_moved = price_move_pct >= MEANINGFUL_PRICE_MOVE_PCT
    meaningful_move = move_abs >= move_threshold if market == "MONEYLINE" else line_moved or juice_moved
    developing_move = (
        move_abs >= move_threshold / 2
        if market == "MONEYLINE"
        else line_move_abs >= line_move_threshold / 2 or price_move_pct >= MEANINGFUL_PRICE_MOVE_PCT / 2
    )
    kickoff_ts = (_history_timestamp(latest_row.get("_sort_time")) or _history_timestamp(latest_row.get("_game_time"))
                  or _history_timestamp(latest_row.get("dk_start_iso")))
    hours_to_kickoff = (kickoff_ts - as_of).total_seconds() / 3600 if kickoff_ts else None
    late_move = _is_late_move(points, market, move_threshold, hours_to_kickoff, sport)
    raw_whipsaw = dir_changes >= 1 and max_excursion >= move_threshold
    held = move_abs <= hold_threshold if market == "MONEYLINE" else (
        line_move_abs <= line_hold_threshold and price_move_pct <= HOLD_PRICE_MOVE_PCT
    )
    number_held = held if market == "MONEYLINE" else line_move_abs <= line_hold_threshold
    path_held = number_held and not juice_moved
    one_way = (not raw_whipsaw) and meaningful_move
    # Market Move is deliberately stricter than a split-backed signal. It only
    # describes a material change still present from the opening observation.
    market_move = _is_current_market_move(
        sport, market, line_move_abs, price_move_pct,
    )
    whipsaw = raw_whipsaw
    path_label = ""
    if whipsaw:
        path_label = "Whipsaw"
    elif juice_moved and not line_moved:
        path_label = "Juice Move"
    elif path_held:
        path_label = "Held"
    elif late_move:
        path_label = "Late"
    elif one_way:
        path_label = "One-Way"

    bets_pct = _num(latest_row.get("bets_pct"))
    money_pct = _num(latest_row.get("money_pct"))
    split_capped = _is_split_capped(bets_pct, money_pct)
    current_odds = points[-1].get("odds")
    heavy_favorite = market == "MONEYLINE" and current_odds is not None and current_odds <= HEAVY_FAVORITE_ODDS
    # Ticket concentration on a short favorite is commonly parlay-driven. It is
    # useful board context, but should not promote a split-only alert by itself.
    parlay_risk = market == "MONEYLINE" and current_odds is not None and current_odds <= PARLAY_RISK_ODDS and bets_pct >= 80
    favorite_risk = heavy_favorite or parlay_risk
    split_alert_eligible = not split_capped and not favorite_risk
    # A side can still be meaningfully low-support when tickets are in the low
    # forties but money is materially lower. Avoid erasing a valid move on a
    # one-point ticket-share change.
    # NFL underdogs between +8 and +10 remain a minority-supported side when
    # tickets are at most 40% and money is still below 50%.  Treating the
    # generic 45% money boundary as absolute created a classification gap for
    # clean moves through key ten (for example +10.5 to +8.5): the move became
    # stronger while a small split update demoted the side to Watch.
    extended_nfl_dog_support = (
        sport == "nfl"
        and market == "SPREAD"
        and 8 < current_value <= 10
        and bets_pct <= 40
        and money_pct < 50
    )
    low_support = (bets_pct <= 45 and money_pct <= 45) or extended_nfl_dog_support
    very_low_support = bets_pct <= 35 and money_pct <= 40
    ticket_heavy = bets_pct >= 70
    public_support = ticket_heavy and money_pct >= 55
    ticket_led = split_alert_eligible and ticket_heavy and money_pct < 55
    extreme_public = split_alert_eligible and public_support and bets_pct >= 80
    low_bets_high_money = split_alert_eligible and bets_pct <= 35 and money_pct >= 60

    line_response, price_response = _signed_side_response(points, market, latest_row)
    meaningful_toward = (
        price_response >= MEANINGFUL_PRICE_MOVE_PCT
        if market == "MONEYLINE"
        else line_response >= line_move_threshold or price_response >= MEANINGFUL_PRICE_MOVE_PCT
    )
    adverse_response = (
        price_response < -HOLD_PRICE_MOVE_PCT
        if market == "MONEYLINE"
        else line_response < -line_hold_threshold
        or (abs(line_response) <= 1e-9 and price_response < -HOLD_PRICE_MOVE_PCT)
    )
    limited_favorable_response = not meaningful_toward
    move_toward_side = line_response > 0 or (
        abs(line_response) <= 1e-9 and price_response > 0
    )
    whipsaw_recovered = raw_whipsaw and _whipsaw_has_recovered(
        points, market, bets_pct, money_pct, line_hold_threshold,
    )
    whipsaw = raw_whipsaw and not whipsaw_recovered
    whipsaw_retention_ratio = move_abs / max_excursion if max_excursion > 0 else 1.0
    whipsaw_confirmation_ready, whipsaw_confirmation_minutes = _whipsaw_confirmation(
        points, market, latest_row, line_hold_threshold,
    )
    cfb_whipsaw_retention_minutes = None
    if whipsaw and sport in {"ncaaf", "cfb"} and market == "SPREAD":
        _, cfb_whipsaw_retention_minutes = _whipsaw_confirmation(
            points, market, latest_row, line_hold_threshold, ignore_favorable_juice=True,
        )
    last_line_response, last_price_response = _signed_side_response(points[-2:], market, latest_row)
    active_worsening_reversal = whipsaw and (
        last_price_response < -HOLD_PRICE_MOVE_PCT
        if market == "MONEYLINE"
        else last_line_response < -line_hold_threshold
        or (abs(last_line_response) <= 1e-9 and last_price_response < -HOLD_PRICE_MOVE_PCT)
    )
    if whipsaw_recovered and path_label == "Whipsaw":
        if juice_moved and not line_moved:
            path_label = "Juice Move"
        elif path_held:
            path_label = "Held"
        elif late_move:
            path_label = "Late"
        elif meaningful_move:
            path_label = "One-Way"
        else:
            path_label = ""
    key_numbers_crossed = _key_numbers_crossed(sport, market, points)
    key_number = key_numbers_crossed[0] if key_numbers_crossed else ""
    key_number_pinned = _current_key_number(sport, market, points)
    broader = _broader_market_context(latest_row, l2_df, market, move_threshold, hold_threshold)
    stale_dk = broader["stale_dk"]

    reaction = ""
    if split_alert_eligible and low_support and move_toward_side and meaningful_move:
        reaction = "Contrarian"
    elif split_alert_eligible and public_support and limited_favorable_response:
        reaction = "Freeze"
    elif split_alert_eligible and public_support and move_toward_side and meaningful_move:
        reaction = "Follow"

    # Every active market has a primary state; secondary path/context signals add detail.
    if not reaction:
        reaction = "Watch"
    developing_read = (
        reaction == "Watch"
        and split_alert_eligible
        and (low_support or public_support)
        and move_toward_side
        and developing_move
    )

    focus_basis = _focus_basis(
        reaction, low_bets_high_money, ticket_led, split_capped, favorite_risk,
    )
    chips = [chip for chip in [reaction, path_label] if chip]
    context_chips = []
    if split_capped:
        context_chips.append("Split Cap")
    if favorite_risk:
        context_chips.append("Heavy Favorite")
    # Preserve every key crossed/touched for the board and rationale.  The
    # first key remains available separately for legacy action gating only.
    context_chips.extend(key_numbers_crossed)
    if late_move and path_label != "Late":
        # A reversal or juice move can still have developed late. Keep both
        # facts rather than forcing path labels to be mutually exclusive.
        context_chips.append("Late")
    if stale_dk:
        context_chips.append("Market Lag")
    if public_support and not split_capped and not favorite_risk:
        context_chips.append("Public Pressure")
    if whipsaw_recovered:
        context_chips.append("Whipsaw Recovered")
    if developing_read:
        context_chips.append("Developing Read")
    if market_move:
        context_chips.append("Market Move")
    price_risk_note = _price_risk_note(reaction, market, sport, current_value, current_odds)
    if price_risk_note:
        context_chips.append("Price Risk")
    if low_bets_high_money:
        context_chips.append("Low Bets / High $")
    if ticket_led:
        context_chips.append("Ticket-led")

    data_badge = _data_badge(points, latest_row, split_capped)
    path_summary = _path_summary(points)
    first_seen = _first_anomaly_seen(
        points, reaction, path_label, stale_dk, market, latest_row,
        move_threshold, line_move_threshold, hold_threshold, split_alert_eligible,
    )
    return_to_open = _return_toward_open(points, market)
    reason = _reason_line(
        reaction=reaction,
        path_label=path_label,
        stale_dk=stale_dk,
        low_support=low_support,
        public_support=public_support,
        ticket_led=ticket_led,
        low_bets_high_money=low_bets_high_money,
        move_abs=move_abs,
        move_threshold=move_threshold,
        held=held,
        broader_summary=broader["summary"],
        split_capped=split_capped,
        favorite_risk=favorite_risk,
        price_move_pct=price_move_pct,
        developing_read=developing_read,
        market_move=market_move,
        bets_pct=bets_pct,
        money_pct=money_pct,
        adverse_response=adverse_response,
        key_number_pinned=key_number_pinned,
    )
    market_move_note = _market_move_note(sport, market, line_move_abs, price_move_pct) if market_move else ""
    if market_move_note:
        reason = market_move_note if reaction == "Watch" else _append_sentence(reason, market_move_note)
    if price_risk_note:
        reason = _append_sentence(reason, price_risk_note)
    reason = _finish_sentence(reason)

    flagged_side = str(latest_row.get("side", "")).strip() or str(latest_row.get("side_key", "")).strip()
    action = _action_fields(
        reaction=reaction,
        flagged_side=flagged_side,
        latest_row=latest_row,
        pair_df=pair_df,
        observation_count=observation_count,
        key_number=key_number,
        stale_dk=stale_dk,
        split_capped=split_capped,
        favorite_risk=favorite_risk,
        price_risk_note=price_risk_note,
        bets_pct=bets_pct,
        money_pct=money_pct,
        whipsaw=whipsaw,
        key_number_pinned=key_number_pinned,
        actionable_resistance=held or adverse_response,
    )
    kickoff_label = _format_kickoff(kickoff_ts)
    maturity_sort = 1 if hours_to_kickoff is not None and hours_to_kickoff > 48 else 0
    rank_reason = _rank_reason(
        reaction, path_label, stale_dk, split_capped, favorite_risk, hours_to_kickoff, market_move,
        price_risk=bool(price_risk_note),
    )
    severity = _severity_score(
        reaction=reaction,
        whipsaw=whipsaw,
        extreme_public=extreme_public,
        move_abs=_movement_severity(market, line_move_abs, price_move_pct),
        max_excursion=_movement_severity(market, _line_max_excursion(points, market), _price_max_excursion(points)),
        stale_dk=stale_dk,
        low_bets_high_money=low_bets_high_money,
        very_low_support=very_low_support and split_alert_eligible,
        adverse_response=adverse_response,
        key_number_pinned=bool(key_number_pinned and reaction == "Freeze"),
    )

    event_fields = {
        "sport": sport, "game_id": str(latest_row.get("game_id", "")),
        "canonical_key": str(latest_row.get("canonical_key", "")), "game": str(latest_row.get("game", "")),
        "market_display": market, "flagged_side": flagged_side, "focus_basis": focus_basis,
        **action,
    }
    event_context = {
        "reaction": reaction, "path": path_label, "first_anomaly_seen": first_seen,
        "max_excursion": round(max_excursion, 3), "return_toward_open": return_to_open,
        "broader_market_comparison": broader["summary"], "key_number_note": key_number,
        "key_numbers_crossed": " | ".join(key_numbers_crossed),
    }
    event_rows = []
    for index, point in enumerate(points):
        event_rows.append({
            **event_fields,
            "timestamp": point["timestamp"].isoformat(),
            "step_index": index + 1,
            "observation_count": observation_count,
            "line_value": point["value"],
            "line_display": point["display"],
            "price_odds": point.get("odds", ""),
            "implied_pct": point.get("implied_pct", ""),
            "bets_pct": point["bets_pct"],
            "money_pct": point["money_pct"],
            "is_open": index == 0,
            "is_current": index == (observation_count - 1),
            **event_context,
        })

    return {
        "sport": sport,
        "game_id": str(latest_row.get("game_id", "")),
        "canonical_key": str(latest_row.get("canonical_key", "")),
        "kickoff_time": kickoff_label,
        "kickoff_sort": kickoff_ts.isoformat() if kickoff_ts else "",
        "kickoff_iso": kickoff_ts.isoformat() if kickoff_ts else "",
        "game": str(latest_row.get("game", "")),
        "market_display": market,
        "flagged_side": flagged_side,
        "focus_basis": focus_basis,
        **action,
        "reaction": reaction,
        "path": path_label,
        "context_chips": " | ".join(context_chips),
        "anomaly_chips": " | ".join(chips + context_chips),
        "bets_pct": round(bets_pct, 1),
        "money_pct": round(money_pct, 1),
        "open_line": points[0]["display"],
        "current_line": points[-1]["display"],
        "path_summary": path_summary,
        "reason": reason,
        "data_badge": data_badge,
        "observation_count": observation_count,
        "open_observed_at": points[0]["timestamp"].isoformat(),
        "source_latest_at": points[-1]["timestamp"].isoformat(),
        "first_anomaly_seen": first_seen,
        "max_excursion": round(max_excursion, 3),
        "return_toward_open": return_to_open,
        "broader_market_comparison": broader["summary"],
        "key_number_note": key_number,
        "key_numbers_crossed": " | ".join(key_numbers_crossed),
        "open_line_value": round(open_value, 3),
        "current_line_value": round(current_value, 3),
        "move_abs": round(move_abs, 3),
        "line_move_abs": round(line_move_abs, 3),
        "price_move_pct": round(price_move_pct, 3),
        "line_response": round(line_response, 3),
        "price_response_pct": round(price_response, 3),
        "response_direction": "AGAINST" if adverse_response else ("TOWARD" if meaningful_toward else "LIMITED"),
        "whipsaw_recovered": whipsaw_recovered,
        "active_worsening_reversal": active_worsening_reversal,
        "material_direction_changes": material_dir_changes,
        "whipsaw_retention_ratio": round(whipsaw_retention_ratio, 4),
        "whipsaw_confirmation_ready": whipsaw_confirmation_ready,
        "whipsaw_confirmation_minutes": round(whipsaw_confirmation_minutes, 3),
        "cfb_whipsaw_retention_minutes": cfb_whipsaw_retention_minutes,
        "key_number_pinned": key_number_pinned,
        "movement_unit": "implied probability points" if market == "MONEYLINE" else "line points",
        "line_dir_changes": dir_changes,
        "path_min": round(path_min, 3),
        "path_max": round(path_max, 3),
        "observed_path": json.dumps([point["display"] for point in points]),
        "rank_reason": rank_reason,
        "anomaly_sort": _sort_rank(reaction, whipsaw, extreme_public, stale_dk, split_capped, favorite_risk, developing_read, market_move, bool(price_risk_note)),
        "maturity_sort": maturity_sort,
        "severity_sort": severity,
        "_event_rows": event_rows,
    }


def _build_history_points(history_rows, market):
    if history_rows is None or history_rows.empty:
        return []

    if not {"current_line", "timestamp"}.issubset(history_rows.columns):
        return []

    # Most quotes repeat prices and share capture timestamps with other markets.
    # Iterate only the columns used here and keep the final quote at each instant.
    latest_by_timestamp = {}
    for line, captured, bets, money in history_rows.reindex(
            columns=["current_line", "timestamp", "bets_pct", "money_pct"], fill_value=0
    ).itertuples(index=False, name=None):
        parsed = _parse_snapshot_value(line, market)
        timestamp = _history_timestamp(captured)
        if parsed["value"] is None or timestamp is None:
            continue
        latest_by_timestamp[timestamp] = {
            "timestamp": timestamp,
            "value": parsed["value"],
            "display": parsed["display"],
            "base_display": parsed.get("base_display", parsed["display"]),
            "odds": parsed.get("odds"),
            "implied_pct": parsed.get("implied_pct"),
            "bets_pct": _num(bets),
            "money_pct": _num(money),
        }
    return [latest_by_timestamp[timestamp] for timestamp in sorted(latest_by_timestamp)]


@lru_cache(maxsize=8192)
def _history_timestamp(captured):
    return _coerce_ts(captured)


def _parse_snapshot_value(raw_line, market):
    text = str(raw_line or "").strip()
    return _parse_quote_text(text, market)


@lru_cache(maxsize=16384)
def _parse_quote_text(text, market):
    if not text:
        return {"value": None, "display": ""}

    odds = _extract_last_number(text)
    implied_pct = _american_to_implied_pct(odds)

    if market == "MONEYLINE":
        if odds is None:
            return {"value": None, "display": ""}
        return {
            "value": float(odds),
            "display": _format_odds(odds),
            "base_display": _format_odds(odds),
            "odds": odds,
            "implied_pct": implied_pct,
        }

    if market == "TOTAL":
        line_val = _extract_total_value(text)
        if line_val is None:
            return {"value": None, "display": ""}
        return {
            "value": float(line_val),
            "display": _format_line_with_odds(_format_total_display(text, line_val), odds),
            "base_display": _format_total_display(text, line_val),
            "odds": odds,
            "implied_pct": implied_pct,
        }

    line_val = _extract_spread_value(text)
    if line_val is None:
        return {"value": None, "display": ""}
    return {
        "value": float(line_val),
        "display": _format_line_with_odds(_format_spread_display(line_val), odds),
        "base_display": _format_spread_display(line_val),
        "odds": odds,
        "implied_pct": implied_pct,
    }


def _extract_last_number(text):
    import re

    match = re.search(r"@\s*([+-]?\d+)\s*$", text)
    if match:
        return int(match.group(1))
    match = re.search(r"([+-]?\d+)\s*$", text)
    if match:
        return int(match.group(1))
    return None


def _extract_total_value(text):
    import re

    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if match:
        return float(match.group(1))
    return None


def _extract_spread_value(text):
    import re

    match = re.search(r"([+-]\d+(?:\.\d+)?)\s*@\s*[+-]?\d+\s*$", text)
    if match:
        return float(match.group(1))
    match = re.search(r"([+-]\d+(?:\.\d+)?)", text)
    if match:
        return float(match.group(1))
    return None


def _motion_value(point, market):
    if market == "MONEYLINE" and point.get("implied_pct") is not None:
        return point["implied_pct"]
    return point["value"]


def _movement_abs(points, market):
    return abs(_motion_value(points[-1], market) - _motion_value(points[0], market))


def quote_change(previous: float | None, current: float | None, market: str) -> float:
    """Signed line change, using a continuous American-cent scale at even money."""
    if previous is None or current is None:
        return 0
    if market == "MONEYLINE" and previous * current < 0:
        # Both -100 and +100 price the same 50% probability. Remove the
        # 200-cent notation gap while preserving exact same-sign tick distances.
        return current - previous - (200 if current > 0 else -200)
    return current - previous


def _line_max_excursion(points, market):
    if not points:
        return 0.0
    open_value = points[0]["value"]
    return max(abs(quote_change(open_value, point["value"], market)) for point in points)


def _price_move_abs(points):
    if not points or points[0].get("implied_pct") is None or points[-1].get("implied_pct") is None:
        return 0.0
    return abs(points[-1]["implied_pct"] - points[0]["implied_pct"])


def _price_max_excursion(points):
    if not points or points[0].get("implied_pct") is None:
        return 0.0
    open_price = points[0]["implied_pct"]
    values = [abs(point["implied_pct"] - open_price) for point in points if point.get("implied_pct") is not None]
    return max(values, default=0.0)


def _movement_severity(market, line_move_abs, price_move_pct):
    if market == "MONEYLINE":
        return price_move_pct
    return max(
        line_move_abs / MEANINGFUL_MOVE_BY_MARKET[market],
        price_move_pct / MEANINGFUL_PRICE_MOVE_PCT,
    )


def _market_move_line_threshold(sport, market):
    return MARKET_MOVE_LINE_BY_SPORT.get(sport, {}).get(
        market, MEANINGFUL_MOVE_BY_MARKET[market]
    )


def _is_current_market_move(sport, market, line_move_abs, price_move_pct):
    if market == "MONEYLINE":
        return price_move_pct >= MARKET_MOVE_PRICE_PCT
    return (
        line_move_abs >= _market_move_line_threshold(sport, market)
        or price_move_pct >= MARKET_MOVE_PRICE_PCT
    )


def _market_move_note(sport, market, line_move_abs, price_move_pct):
    if market == "MONEYLINE":
        return f"Market Move: moneyline price changed {price_move_pct:.1f} implied points from open to current"
    if line_move_abs >= _market_move_line_threshold(sport, market):
        return f"Market Move: line changed {line_move_abs:g} points from open to current"
    return f"Market Move: attached price changed {price_move_pct:.1f} implied points while the line stayed below its movement threshold"


def _count_direction_changes(points, market):
    if len(points) < 3:
        return 0
    deltas = []
    for left, right in zip(points, points[1:]):
        delta = _motion_value(right, market) - _motion_value(left, market)
        if math.isclose(delta, 0.0, abs_tol=1e-9):
            continue
        deltas.append(1 if delta > 0 else -1)
    changes = 0
    for left, right in zip(deltas, deltas[1:]):
        if left != right:
            changes += 1
    return changes


def _count_material_direction_changes(points, market, threshold):
    """Count reversals only when both adjoining legs clear the material threshold."""
    if len(points) < 3:
        return 0
    values = [_motion_value(point, market) for point in points]
    legs = []
    leg_start = values[0]
    prior = values[0]
    direction = 0
    for value in values[1:]:
        delta = value - prior
        step = 0 if math.isclose(delta, 0.0, abs_tol=1e-9) else (1 if delta > 0 else -1)
        if step and direction and step != direction:
            legs.append(prior - leg_start)
            leg_start = prior
        if step:
            direction = step
        prior = value
    legs.append(values[-1] - leg_start)
    return sum(
        1 for left, right in zip(legs, legs[1:])
        if left * right < 0 and abs(left) >= threshold and abs(right) >= threshold
    )


def _whipsaw_confirmation(points, market, latest_row, line_hold_threshold, *, ignore_favorable_juice=False):
    """Require ten durable minutes after the latest material price change.

    Measuring only the interval between the two newest scrapes makes the flag
    oscillate when a nominal ten-minute job arrives a few seconds early.  It
    also treats the capture that restores a move as confirmation of itself.
    Start the clock over at every material line/price change and keep the flag
    true once the resulting state has actually held for ten minutes.
    """
    if len(points) < 2:
        return False, 0.0
    stable_since = points[0]["timestamp"]
    for left, right in zip(points, points[1:]):
        line_response, price_response = _signed_side_response([left, right], market, latest_row)
        material_change = (
            abs(price_response) > HOLD_PRICE_MOVE_PCT
            if market == "MONEYLINE"
            else abs(line_response) > line_hold_threshold
            or (abs(line_response) <= 1e-9 and abs(price_response) > HOLD_PRICE_MOVE_PCT)
        )
        if ignore_favorable_juice:
            # A separate clock for confirmed CFB spread retention. Any new
            # handicap or unverifiable attached price breaks this evidence.
            material_change = (
                abs(line_response) > 1e-9
                or any(point.get("odds") is None or abs(point["odds"]) < 100 for point in (left, right))
                or price_response < -HOLD_PRICE_MOVE_PCT
            )
        if material_change:
            stable_since = right["timestamp"]
    minutes = (points[-1]["timestamp"] - stable_since).total_seconds() / 60.0
    return minutes >= 10.0, minutes


def _max_excursion(points, market):
    if not points:
        return 0.0
    open_value = _motion_value(points[0], market)
    return max(abs(_motion_value(point, market) - open_value) for point in points)


def _move_toward_side(points, market, latest_row):
    if len(points) < 2:
        return False
    open_value = points[0]["value"]
    current_value = points[-1]["value"]

    if market == "MONEYLINE":
        return _motion_value(points[-1], market) > _motion_value(points[0], market)

    if math.isclose(current_value, open_value, abs_tol=1e-9):
        open_price = points[0].get("implied_pct")
        current_price = points[-1].get("implied_pct")
        if open_price is not None and current_price is not None:
            return current_price > open_price

    if market == "TOTAL":
        side_text = str(latest_row.get("side", "")).lower()
        if "over" in side_text:
            return current_value > open_value
        if "under" in side_text:
            return current_value < open_value
        return False

    return current_value < open_value


def _signed_side_response(points, market, latest_row):
    """Return signed (line, price) response from this side's perspective.

    Positive values confirm the side, negative values resist it.  Keeping the
    sign is essential for Freeze: price moving against a pressured side is
    stronger resistance evidence, not a failure of an absolute hold test.
    """
    if len(points) < 2:
        return 0.0, 0.0
    open_value = points[0]["value"]
    current_value = points[-1]["value"]
    price_response = 0.0
    if points[0].get("implied_pct") is not None and points[-1].get("implied_pct") is not None:
        price_response = points[-1]["implied_pct"] - points[0]["implied_pct"]
    if market == "MONEYLINE":
        return price_response, price_response
    delta = current_value - open_value
    if market == "TOTAL":
        side_text = str(latest_row.get("side", "")).lower()
        line_response = delta if "over" in side_text else -delta if "under" in side_text else 0.0
    else:
        # Side-specific spreads become more expensive when their signed number
        # decreases: +3 -> +2.5 and -3 -> -3.5 are both moves toward the side.
        line_response = -delta
    return line_response, price_response


def _whipsaw_has_recovered(points, market, bets_pct, money_pct, line_hold_threshold):
    """Return true after a durable post-reversal reset under consistent splits."""
    if len(points) < WHIPSAW_RECOVERY_MIN_OBSERVATIONS + 2:
        return False
    last_dir = 0
    last_change_index = None
    for index, (left, right) in enumerate(zip(points, points[1:]), start=1):
        delta = _motion_value(right, market) - _motion_value(left, market)
        if math.isclose(delta, 0.0, abs_tol=1e-9):
            continue
        current_dir = 1 if delta > 0 else -1
        if last_dir and current_dir != last_dir:
            last_change_index = index
        last_dir = current_dir
    if last_change_index is None:
        return False
    recovery = points[last_change_index:]
    if len(recovery) < WHIPSAW_RECOVERY_MIN_OBSERVATIONS:
        return False
    elapsed = (recovery[-1]["timestamp"] - recovery[0]["timestamp"]).total_seconds() / 3600
    if elapsed < WHIPSAW_RECOVERY_MIN_HOURS:
        return False

    if market == "MONEYLINE":
        values = [point.get("implied_pct") for point in recovery if point.get("implied_pct") is not None]
        stable = bool(values) and max(values) - min(values) <= HOLD_PRICE_MOVE_PCT
    else:
        values = [point["value"] for point in recovery]
        stable = max(values) - min(values) <= line_hold_threshold
    if not stable:
        return False

    public_side = bets_pct >= 70 and money_pct >= 55
    low_side = bets_pct <= 45 and money_pct <= 45
    if not public_side and not low_side:
        return False
    consistent = 0
    for point in recovery:
        point_public = point["bets_pct"] >= 70 and point["money_pct"] >= 55
        point_low = point["bets_pct"] <= 45 and point["money_pct"] <= 45
        consistent += int(point_public if public_side else point_low)
    return consistent / len(recovery) >= 0.75


def _current_key_number(sport, market, points):
    if market != "SPREAD" or not points:
        return ""
    current = abs(points[-1]["value"])
    for key in KEY_NUMBERS_BY_SPORT.get(sport, []):
        if math.isclose(current, key, abs_tol=1e-9):
            return f"K{int(key)}"
    return ""


def _is_late_move(points, market, move_threshold, hours_to_kickoff, sport):
    """Label a move late only when it occurs in the actual closing window."""
    if (
        hours_to_kickoff is None
        or hours_to_kickoff < 0
        or hours_to_kickoff > LATE_WINDOW_HOURS_BY_SPORT.get(sport, 3.0)
    ):
        return False
    if len(points) < 3:
        return False
    open_value = _motion_value(points[0], market)
    target_index = None
    for index, point in enumerate(points[1:], start=1):
        if abs(_motion_value(point, market) - open_value) >= move_threshold:
            target_index = index
            break
    if target_index is None:
        return False
    return (target_index / max(1, len(points) - 1)) >= 0.67


def _key_numbers_crossed(sport, market, points):
    if market != "SPREAD":
        return []
    keys = KEY_NUMBERS_BY_SPORT.get(sport, [])
    if not keys:
        return []
    values = [abs(point["value"]) for point in points]
    crossed = []
    for key in keys:
        for left, right in zip(values, values[1:]):
            lo, hi = sorted([left, right])
            if math.isclose(left, key, abs_tol=1e-9) or math.isclose(right, key, abs_tol=1e-9):
                crossed.append(f"K{int(key)}")
                break
            if lo < key < hi:
                crossed.append(f"K{int(key)}")
                break
    return crossed


def _key_number_chip(sport, market, points):
    """Compatibility helper for logic that only needs to know one key exists."""
    keys = _key_numbers_crossed(sport, market, points)
    return keys[0] if keys else ""


def _broader_market_context(latest_row, l2_df, market, move_threshold, hold_threshold):
    if l2_df is None or l2_df.empty:
        return {"stale_dk": False, "summary": ""}

    canonical_key = str(latest_row.get("canonical_key", "")).strip()
    side_norm = _normalize_side_label(latest_row.get("side_key", latest_row.get("side", "")))
    if not canonical_key or not side_norm:
        return {"stale_dk": False, "summary": ""}

    subset = l2_df[
        (l2_df["canonical_key"].fillna("").astype(str) == canonical_key) &
        (l2_df["market"].fillna("").astype(str).str.upper() == market) &
        (l2_df["side_norm"] == side_norm)
    ].copy()

    if subset.empty:
        return {"stale_dk": False, "summary": ""}

    metric_col = "odds_american" if market == "MONEYLINE" else "line"
    subset[metric_col] = pd.to_numeric(subset[metric_col], errors="coerce")
    if market == "MONEYLINE":
        subset["movement_value"] = subset[metric_col].map(_american_to_implied_pct)
    else:
        subset["movement_value"] = subset[metric_col]
    subset = subset.dropna(subset=["movement_value"])
    if subset.empty:
        return {"stale_dk": False, "summary": ""}

    values = subset["movement_value"].tolist()
    market_range = max(values) - min(values)
    market_start = float(subset.sort_values("timestamp").iloc[0]["movement_value"])
    market_end = float(subset.sort_values("timestamp").iloc[-1]["movement_value"])

    dk_open_parsed = _parse_snapshot_value(latest_row.get("open_line", ""), market)
    dk_current_parsed = _parse_snapshot_value(latest_row.get("current_line", ""), market)
    dk_open = dk_open_parsed["implied_pct"] if market == "MONEYLINE" else dk_open_parsed["value"]
    dk_current = dk_current_parsed["implied_pct"] if market == "MONEYLINE" else dk_current_parsed["value"]
    if dk_open is None or dk_current is None:
        return {"stale_dk": False, "summary": ""}

    dk_move = abs(dk_current - dk_open)
    stale = dk_move <= hold_threshold and abs(market_end - market_start) >= move_threshold and market_range >= move_threshold

    if market == "MONEYLINE":
        summary = f"Broader market price moved {market_start:.1f}% to {market_end:.1f}% while the observed price held near {dk_current_parsed['display']}"
    else:
        summary = f"Broader market moved {market_start:g} to {market_end:g} while the observed price held near {dk_current:g}"

    return {"stale_dk": stale, "summary": summary if stale else ""}


def _path_summary(points):
    prices_changed = len({point.get("odds") for point in points if point.get("odds") is not None}) > 1
    displays = [point["display"] if prices_changed else point.get("base_display", point["display"]) for point in points]
    if len(displays) <= 4:
        chosen = displays
    else:
        chosen = [displays[0], displays[1], displays[-2], displays[-1]]
    compact = []
    for display in chosen:
        if not compact or compact[-1] != display:
            compact.append(display)
    return " -> ".join(compact[:4])


def _first_anomaly_seen(points, reaction, path_label, stale_dk, market, latest_row, move_threshold, line_move_threshold, hold_threshold, split_alert_eligible):
    open_value = points[0]["value"]
    open_price = points[0].get("implied_pct")
    path_changes = 0
    last_dir = 0
    for index, point in enumerate(points[1:], start=1):
        delta = _motion_value(point, market) - _motion_value(points[index - 1], market)
        if not math.isclose(delta, 0.0, abs_tol=1e-9):
            cur_dir = 1 if delta > 0 else -1
            if last_dir and cur_dir != last_dir:
                path_changes += 1
            last_dir = cur_dir
        line_move_abs = abs(quote_change(open_value, point["value"], market))
        price_move_abs = abs(point.get("implied_pct", open_price) - open_price) if open_price is not None and point.get("implied_pct") is not None else 0.0
        move_abs = abs(_motion_value(point, market) - _motion_value(points[0], market))
        meaningful_move = move_abs >= move_threshold if market == "MONEYLINE" else (
            line_move_abs >= line_move_threshold or price_move_abs >= MEANINGFUL_PRICE_MOVE_PCT
        )
        held = move_abs <= hold_threshold if market == "MONEYLINE" else (
            line_move_abs <= HOLD_MOVE_BY_MARKET[market] and price_move_abs <= HOLD_PRICE_MOVE_PCT
        )
        # Direction depends only on the opening observation and this point.
        # Slicing the growing prefix copied the full history on every pass,
        # turning long-running markets into quadratic work and eventually
        # pushing the entire board publisher beyond its watchdog.
        toward_side = _move_toward_side((points[0], point), market, latest_row)
        bets_pct = points[index]["bets_pct"]
        money_pct = points[index]["money_pct"]
        capped = _is_split_capped(bets_pct, money_pct)
        if not split_alert_eligible or capped:
            continue
        if reaction == "Contrarian" and bets_pct <= 45 and money_pct <= 45 and toward_side and meaningful_move:
            return point["timestamp"].isoformat()
        if reaction == "Freeze" and bets_pct >= 70 and money_pct >= 55 and not (toward_side and meaningful_move):
            return point["timestamp"].isoformat()
        if reaction == "Follow" and bets_pct >= 70 and money_pct >= 55 and toward_side and meaningful_move:
            return point["timestamp"].isoformat()
        if path_label == "Whipsaw" and path_changes >= 1 and move_abs >= move_threshold:
            return point["timestamp"].isoformat()
        if path_label == "Juice Move" and price_move_abs >= MEANINGFUL_PRICE_MOVE_PCT:
            return point["timestamp"].isoformat()
        if stale_dk and move_abs <= hold_threshold:
            return point["timestamp"].isoformat()
    return points[-1]["timestamp"].isoformat()


def _return_toward_open(points, market):
    if len(points) < 3:
        return False
    open_value = _motion_value(points[0], market)
    current_value = _motion_value(points[-1], market)
    best_excursion = max(abs(_motion_value(point, market) - open_value) for point in points[:-1])
    return abs(current_value - open_value) < best_excursion


def _reason_line(reaction, path_label, stale_dk, low_support, public_support, ticket_led, low_bets_high_money, move_abs, move_threshold, held, broader_summary, split_capped, favorite_risk, price_move_pct, developing_read=False, market_move=False, bets_pct=0.0, money_pct=0.0, adverse_response=False, key_number_pinned=""):
    if split_capped:
        if price_move_pct >= MEANINGFUL_PRICE_MOVE_PCT:
            return f"Price moved {price_move_pct:.1f} implied points, but a capped 0%/100% split is excluded from alert ranking"
        return "A capped 0%/100% split is shown for context but excluded from alert ranking"
    if favorite_risk:
        return "Short moneyline favorite is shown as context; ticket concentration may be parlay-biased"
    if reaction == "Contrarian":
        if path_label == "Whipsaw":
            return "Line improved for the weak side, then gave some back"
        if low_bets_high_money:
            return "Weak ticket support still drew a meaningful move with sharp-money shape"
        return "Low-support side still drew a meaningful move toward it"
    if reaction == "Freeze":
        if stale_dk and broader_summary:
            return broader_summary
        if adverse_response:
            key_text = f" at key number {str(key_number_pinned).lstrip('K')}" if key_number_pinned else ""
            return f"{bets_pct:.0f}% bets and {money_pct:.0f}% money stayed on the observed side while its number held{key_text} and price moved against the pressure"
        if held:
            return f"{bets_pct:.0f}% bets and {money_pct:.0f}% money stayed on the observed side while its number held near open"
        return f"{bets_pct:.0f}% bets and {money_pct:.0f}% money stayed on the observed side without a meaningful favorable response"
    if reaction == "Follow":
        if path_label == "Late":
            return "Public side finally got a late move toward it"
        if path_label == "Juice Move":
            return "Strong ticket and money support matched a meaningful price move"
        return "Strong ticket and money support matched the move direction"
    if stale_dk and broader_summary:
        return broader_summary
    if developing_read:
        return "Split support and direction agree, but the move is below the confirmed signal threshold"
    if path_label == "Whipsaw":
        return "Line reversed direction after a meaningful excursion"
    if path_label == "Juice Move":
        return f"Point line held while price moved {price_move_pct:.1f} implied points"
    if low_bets_high_money and held:
        return f"{bets_pct:.0f}% bets versus {money_pct:.0f}% money held near open; the split is notable but has no confirming move"
    if ticket_led and held:
        return "High ticket share had weak money support and the line held"
    if ticket_led:
        return "High ticket share had weak money support"
    if public_support:
        return "High tickets and money are present, but the market was neither held nor meaningfully aligned"
    if low_support and move_abs >= move_threshold:
        return "Low-support side moved more than expected"
    return "Path shape stood out versus the split support"


def _append_sentence(base, detail):
    """Combine independent rationale notes without run-on punctuation."""
    base = str(base or "").strip().rstrip(".")
    detail = str(detail or "").strip()
    if not detail:
        return base
    return f"{base}. {detail}"


def _finish_sentence(value):
    """Keep board rationale copy readable even when there is only one clause."""
    text = str(value or "").strip()
    if not text or text.endswith((".", "!", "?")):
        return text
    return f"{text}."


def _focus_basis(reaction, low_bets_high_money, ticket_led, split_capped, favorite_risk):
    if split_capped:
        return "Split unavailable; price tracking only"
    if favorite_risk:
        return "Short favorite; context only"
    if reaction == "Freeze":
        return "High-split pressure side; market resisted"
    if reaction == "Contrarian":
        return "Low-support side; price moved toward it"
    if reaction == "Follow":
        return "High-split side; price moved with it"
    if low_bets_high_money:
        return "Low tickets, high money"
    if ticket_led:
        return "Ticket-led side"
    return "Observed side"


def _action_fields(
    reaction,
    flagged_side,
    latest_row,
    pair_df,
    observation_count,
    key_number,
    stale_dk,
    split_capped,
    favorite_risk,
    price_risk_note,
    bets_pct,
    money_pct,
    whipsaw=False,
    key_number_pinned="",
    actionable_resistance=False,
):
    """Keep observed evidence distinct from KPI-eligible action candidates."""
    observed_line = str(latest_row.get("current_line", "")).strip()
    base = {
        "action_side": "",
        "action_line": "",
        "action_type": "OBSERVE ONLY",
        "action_basis": "Evidence only; no reportable action candidate.",
        "kpi_eligible": False,
    }
    if split_capped or favorite_risk:
        return base

    if reaction == "Contrarian" and observation_count >= MIN_CANDIDATE_OBSERVATIONS:
        return {
            "action_side": flagged_side,
            "action_line": observed_line,
            "action_type": "CONTRARIAN CANDIDATE",
            "action_basis": "Low-support side received a sustained move toward it.",
            "kpi_eligible": True,
        }

    if reaction != "Freeze":
        return base

    if observation_count < MIN_FREEZE_FADE_OBSERVATIONS:
        base["action_basis"] = "Freeze needs four timestamped observations before it can be tracked as a fade candidate."
        return base
    if whipsaw:
        base["action_basis"] = "An active recent Whipsaw keeps this Freeze descriptive rather than actionable."
        return base
    if key_number_pinned:
        base["action_basis"] = "Freeze is pinned at a key number; treat it as evidence only."
        return base
    if not actionable_resistance:
        base["action_basis"] = "Freeze is descriptive: the response was limited, but not held or adverse enough for a directional fade."
        return base
    if stale_dk:
        base["action_basis"] = "DraftKings appears stale versus the broader market; do not grade this as a public fade."
        return base
    if bets_pct < 80 or money_pct < 60:
        base["action_basis"] = "Freeze pressure is not strong enough for a reportable public-fade candidate."
        return base

    counterpart = _counterpart_row(pair_df, latest_row)
    if counterpart is None:
        base["action_basis"] = "No verified opposing market side is available to grade."
        return base
    action_side = str(counterpart.get("side", "")).strip() or str(counterpart.get("side_key", "")).strip()
    action_line = str(counterpart.get("current_line", "")).strip()
    if not action_side or not action_line:
        base["action_basis"] = "The opposing market side is incomplete, so this Freeze remains evidence only."
        return base
    basis = "Sustained high public pressure held away from a key number; grade the opposing side as a public-fade candidate."
    if price_risk_note:
        basis = f"{basis} {price_risk_note}"
    return {
        "action_side": action_side,
        "action_line": action_line,
        "action_type": "FADE CANDIDATE",
        "action_basis": basis,
        "kpi_eligible": True,
    }


def _counterpart_row(pair_df, latest_row):
    if pair_df is None or pair_df.empty:
        return None
    side_key = str(latest_row.get("side_key", "")).strip()
    candidates = pair_df[pair_df.get("side_key", pd.Series(dtype=str)).fillna("").astype(str).str.strip() != side_key]
    if len(candidates) != 1:
        return None
    return candidates.iloc[0]


def _price_risk_note(reaction, market, sport, current_value, current_odds):
    """Add pricing or large-spread context without manufacturing an alert."""
    if market == "MONEYLINE" and current_odds is not None and (
        current_odds <= HEAVY_FAVORITE_ODDS or current_odds >= EXTREME_UNDERDOG_ODDS
    ):
        return f"Price Risk: the current {int(current_odds):+d} moneyline is an extreme price; any movement is context, not a standalone signal."
    if market == "SPREAD" and abs(current_value) >= HIGH_SPREAD_BY_SPORT.get(sport, float("inf")):
        return f"Price Risk: at this {abs(current_value):g}-point spread, small line changes are less reliable; require at least a full-point move to confirm a split-based directional read."
    if reaction != "Freeze":
        return ""
    if market in {"SPREAD", "TOTAL"} and current_odds is not None and current_odds <= EXPENSIVE_POINT_PRICE_ODDS:
        return f"Price Risk: the attached {int(current_odds):+d} juice is expensive for a held high-split side."
    return ""


def _data_badge(points, latest_row, split_capped=False):
    if len(points) < 2:
        return "Feed Risk"
    open_ok = _parse_snapshot_value(latest_row.get("open_line", ""), str(latest_row.get("market_display", "")).upper())["value"] is not None
    current_ok = _parse_snapshot_value(latest_row.get("current_line", ""), str(latest_row.get("market_display", "")).upper())["value"] is not None
    if not open_ok or not current_ok:
        return "Feed Risk"
    if split_capped:
        return "Split Risk"
    if len(points) >= 3:
        return "Clean"
    return "Thin"


def _severity_score(reaction, whipsaw, extreme_public, move_abs, max_excursion, stale_dk, low_bets_high_money, very_low_support, adverse_response=False, key_number_pinned=False):
    score = move_abs + max_excursion
    if reaction == "Contrarian":
        score += 5
    if reaction == "Freeze":
        score += 4
    if whipsaw:
        score += 4
    if stale_dk:
        score += 3
    if extreme_public:
        score += 2
    if low_bets_high_money:
        score += 2
    if very_low_support:
        score += 1
    if reaction == "Freeze" and adverse_response:
        score += 2
    if reaction == "Freeze" and key_number_pinned:
        score += 1
    return round(score, 3)


def _sort_rank(reaction, whipsaw, extreme_public, stale_dk, split_capped=False, favorite_risk=False, developing_read=False, market_move=False, price_risk=False):
    if split_capped and not stale_dk:
        return 8
    if favorite_risk and not stale_dk:
        return 8
    if reaction == "Contrarian" and whipsaw:
        return 0
    if reaction == "Freeze" and extreme_public:
        return 1
    if reaction == "Contrarian":
        return 2
    if reaction == "Freeze":
        return 3
    if stale_dk:
        return 4
    if whipsaw:
        return 5
    if reaction == "Follow":
        return 6
    if developing_read:
        return 6.5
    if market_move:
        return 6.9 if price_risk else 6.75
    return 7


def _normalize_side_label(text):
    value = str(text or "").strip().lower()
    for token in ["team:", "over ", "under "]:
        if value.startswith(token):
            value = value[len(token):]
    value = value.replace("st.", "st")
    value = value.replace("@", " ")
    value = " ".join(value.split())
    return value


def _format_spread_display(value):
    return f"{value:+g}"


def _format_total_display(text, value):
    upper = str(text or "").strip().lower()
    if upper.startswith("over"):
        return f"O {value:g}"
    if upper.startswith("under"):
        return f"U {value:g}"
    return f"{value:g}"


def _format_line_with_odds(line_display, odds):
    if odds is None:
        return line_display
    return f"{line_display} ({_format_odds(odds)})"


def _format_odds(value):
    number = int(round(float(value)))
    return f"{number:+d}"


def _american_to_implied_pct(odds):
    if odds is None:
        return None
    odds = float(odds)
    if math.isclose(odds, 0.0, abs_tol=1e-9):
        return None
    if odds < 0:
        return round((-odds / (-odds + 100)) * 100, 4)
    return round((100 / (odds + 100)) * 100, 4)


def _is_split_capped(bets_pct, money_pct):
    return bets_pct <= 0 or bets_pct >= 100 or money_pct <= 0 or money_pct >= 100


def _rank_reason(reaction, path_label, stale_dk, split_capped, favorite_risk, hours_to_kickoff, market_move=False, price_risk=False):
    if split_capped:
        return "Split cap: a 0% or 100% source value cannot earn an alert rank."
    if favorite_risk:
        return "Heavy favorite: short-price ticket concentration is downranked for parlay risk."
    if stale_dk:
        return "Market lag: the broader market moved while the observed price held."
    if reaction == "Contrarian":
        base = "Contrarian: low support paired with a move toward the side."
    elif reaction == "Freeze":
        base = "Freeze: pressure did not earn a meaningful favorable response; held or adverse pricing is resistance evidence."
    elif reaction == "Follow":
        base = "Follow: strong tickets and money moved with the side."
    elif path_label == "Whipsaw":
        base = "Whipsaw: the observed price path materially reversed."
    elif path_label == "Juice Move":
        base = "Juice move: the point line held while the price changed materially."
    elif market_move:
        base = "Market move: the number changed meaningfully, independent of the current split."
    else:
        base = "Watch: surfaced for a notable split, path, or price change, but it is not a directional candidate."
    if price_risk and market_move:
        base = f"{base} Price risk: the caution condition reduces priority."
    if hours_to_kickoff is not None and hours_to_kickoff > 48:
        return f"{base} Early market: ranked after closer games within the same signal class."
    return base


def _format_kickoff(ts):
    if ts is None:
        return ""
    return ts.astimezone(ZoneInfo("America/New_York")).strftime("%b %d %I:%M %p")


def _coerce_ts(value):
    if value is None or value == "":
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return value.to_pydatetime()
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        ts = pd.to_datetime(value, errors="coerce", utc=True)
    except Exception:
        return None
    if pd.isna(ts):
        return None
    return ts.to_pydatetime()


def _num(value):
    try:
        if value is None or value == "":
            return 0.0
        return float(value)
    except Exception:
        return 0.0
