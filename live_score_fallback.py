"""Independent score sources for the Live & Recent display."""

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path

import requests


DISPLAY_SCORE_PROVIDERS = {
    "nba": "balldontlie", "nfl": "balldontlie_nfl", "nhl": "nhl",
    "ncaab": "ncaa", "ncaaf": "ncaa",
}
BALLDONTLIE_CREDENTIAL = Path("/etc/redfox-team-intelligence/credentials/balldontlie")
NCAA_SCOREBOARD_HASH = "4bcb5e6432fa9da365c0c19af01b1f9015cc7eb5c21e7af2dba308784a166df7"
NCAA_TEAM_NAMES = {
    "ark-pine-bluff": "Arkansas-Pine Bluff",
    "central-ark": "Central Arkansas",
    "charleston-so": "Charleston Southern",
    "col-of-charleston": "Charleston",
    "eastern-ill": "Eastern Illinois",
    "eastern-ky": "Eastern Kentucky",
    "eastern-wash": "Eastern Washington",
    "fla-atlantic": "Florida Atlantic",
    "fgcu": "Florida Gulf Coast",
    "ga-southern": "Georgia Southern",
    "iu-indy": "IU Indianapolis",
    "northern-ky": "Northern Kentucky",
    "northern-ariz": "Northern Arizona",
    "northern-colo": "Northern Colorado",
    "northern-ill": "Northern Illinois",
    "southern-ill": "Southern Illinois",
    "stephen-f-austin": "Stephen F. Austin",
    "south-fla": "South Florida",
    "umes": "MD Eastern Shore",
    "utrgv": "UT Rio Grande Valley",
    "western-ill": "Western Illinois",
    "western-caro": "Western Carolina",
    "western-ky": "Western Kentucky",
    "western-mich": "Western Michigan",
}


def _json(url, **kwargs):
    response = requests.get(url, timeout=(2, 4), **kwargs)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Unexpected scoreboard response")
    return payload


def _game(provider, event_id, start, state, status, away, home):
    if not event_id or not start or type(away) is not int or type(home) is not int:
        return None
    if min(away, home) < 0 or (state == "post" and away == home and provider != "balldontlie_nfl"):
        return None
    return {
        "score_provider": provider, "score_provider_event_id": str(event_id),
        "event_time": start, "score_state": state, "score_status": status,
        "score_away": str(away), "score_home": str(home),
    }


def _balldontlie(sport, dates):
    token = BALLDONTLIE_CREDENTIAL.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError("Missing scoreboard credential")
    if sport == "nfl":
        # NFL's date filter keys by UTC, including the following date for ET night games.
        dates = sorted(set(dates) | {(date.fromisoformat(day) + timedelta(days=1)).isoformat() for day in dates})
    data = _json(f"https://api.balldontlie.io/{sport}/v1/games",
                 params={"dates[]": dates, "per_page": 100},
                 headers={"Authorization": token})["data"]
    for game in data:
        status = str(game.get("status") or "")
        if sport == "nfl":
            phase = game.get("status_state")
            if phase == "final":
                state, status = "post", "Final"
            elif phase == "in_progress":
                state, status = "in", status or "In progress"
            else:
                continue
        elif status.startswith("Final"):
            state = "post"
        elif (game.get("period") or 0) > 0 and ("Qtr" in status or "OT" in status or status == "Halftime"):
            state = "in"
            status = str(game.get("time") or status)
        else:
            continue
        start = game.get("date" if sport == "nfl" else "datetime")
        quote = _game(DISPLAY_SCORE_PROVIDERS[sport], game.get("id"), start, state, status,
                      game.get("visitor_team_score"), game.get("home_team_score"))
        if quote:
            yield ((game.get("visitor_team") or {}).get("full_name"),
                   (game.get("home_team") or {}).get("full_name"), quote)


def _nhl(day):
    games = _json(f"https://api-web.nhle.com/v1/score/{day}")["games"]
    for game in games:
        phase = game.get("gameState")
        period = game.get("periodDescriptor") or {}
        clock = game.get("clock") or {}
        if phase in {"FINAL", "OFF"}:
            state, status = "post", "Final"
        elif phase in {"LIVE", "CRIT"}:
            state = "in"
            label = (f"P{period['number']}" if period.get("number") else "") if period.get("periodType") == "REG" else period.get("periodType", "")
            status = "Intermission" if clock.get("inIntermission") else " ".join(
                value for value in (str(clock.get("timeRemaining") or ""), label) if value
            ) or "In progress"
        else:
            continue
        away, home = game.get("awayTeam") or {}, game.get("homeTeam") or {}
        quote = _game("nhl", game.get("id"), game.get("startTimeUTC"), state, status,
                      away.get("score"), home.get("score"))
        if quote:
            yield ((away.get("name") or {}).get("default"), (home.get("name") or {}).get("default"), quote)


def _ncaa(sport, day):
    date = datetime.fromisoformat(day).date()
    code, division = ("MFB", 11) if sport == "ncaaf" else ("MBB", 1)
    def compact(payload):
        return json.dumps(payload, separators=(",", ":"))

    games = _json("https://sdataprod.ncaa.com/", params={
        "meta": "GetContests_web", "queryName": "GetContests_web",
        "extensions": compact({"persistedQuery": {"version": 1, "sha256Hash": NCAA_SCOREBOARD_HASH}}),
        "variables": compact({"sportCode": code, "division": division,
                              "seasonYear": date.year - (date.month < 7),
                              "contestDate": date.strftime("%m/%d/%Y"), "week": None}),
    })["data"]["contests"]
    for game in games:
        phase = game.get("gameState")
        epoch = game.get("startTimeEpoch")
        if phase not in {"P", "F", "I"} or type(epoch) is not int or not game.get("hasStartTime"):
            continue
        teams = game.get("teams") or []
        away = [team for team in teams if team.get("isHome") is False]
        home = [team for team in teams if team.get("isHome") is True]
        if len(away) != 1 or len(home) != 1:
            continue
        away, home = away[0], home[0]
        start = datetime.fromtimestamp(epoch, timezone.utc).isoformat()
        if phase == "P" and game.get("contestId"):
            yield _ncaa_names(away), _ncaa_names(home), {
                "score_provider": "ncaa", "score_provider_event_id": str(game["contestId"]),
                "event_time": start, "score_state": "pre", "score_status": "Awaiting kickoff",
                "score_away": "-", "score_home": "-",
            }
            continue
        status = " ".join(
            str(value) for value in (game.get("contestClock"), game.get("currentPeriod")) if value
        ) or "In progress"
        quote = _game("ncaa", game.get("contestId"), start,
                      "post" if phase == "F" else "in", "Final" if phase == "F" else status,
                      away.get("score"), home.get("score"))
        if quote:
            yield _ncaa_names(away), _ncaa_names(home), quote


def _ncaa_names(team):
    slug = team.get("seoname") or ""
    name = slug.replace("-", " ")
    if name.endswith(" st"):
        name = name[:-3] + " state"
    return team.get("nameShort"), name, NCAA_TEAM_NAMES.get(slug)


def fetch_display_scores(sport, dates):
    """Return score observations and explicit NCAA pregame status with per-date recovery."""
    if sport not in DISPLAY_SCORE_PROVIDERS or not dates:
        return [], False
    games, available = [], False
    batches_dates = sport in {"nba", "nfl"}
    for query in [dates] if batches_dates else dates:
        try:
            if batches_dates:
                games.extend(_balldontlie(sport, query))
            elif sport == "nhl":
                games.extend(_nhl(query))
            else:
                games.extend(_ncaa(sport, query))
            available = True
        except (requests.RequestException, OSError, ValueError, TypeError, KeyError) as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            reason = f"HTTP {status}" if status is not None else type(error).__name__
            print(f"[live-recent] {DISPLAY_SCORE_PROVIDERS[sport]} scores unavailable: {reason}")
    return games, available
