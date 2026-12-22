import pandas as pd

from build_live_recent import index_display_scores, match_display_score
from live_score_fallback import _game, _ncaa_names
from performance_ledger import _scores_from_frozen
import live_score_fallback


def test_college_score_requires_ordered_participants_unique_event_and_nearby_start():
    start = pd.Timestamp("2026-12-03T00:00:00Z")
    now = start + pd.Timedelta(hours=1)
    away = _ncaa_names({"nameShort": "Ohio St.", "seoname": "ohio-st"})
    home = _ncaa_names({"nameShort": "Nebraska", "seoname": "nebraska"})
    score = _game("ncaa", 1, start.isoformat(), "in", "2nd", 55, 50)
    scores = index_display_scores([(away, home, score)] * 2, "ncaab", now)
    match = match_display_score(scores, "ncaab", "Ohio State @ Nebraska", start)
    assert (match["score_away"], match["score_home"]) == ("55", "50")
    assert match_display_score(scores, "ncaab", "Nebraska @ Ohio State", start) is None
    assert match_display_score(scores, "ncaab", "Ohio State @ Nebraska", start + pd.Timedelta(days=1)) is None
    ambiguous = index_display_scores(
        [(away, home, score), (away, home, dict(score, score_provider_event_id="2"))], "ncaab", now
    )
    assert match_display_score(ambiguous, "ncaab", "Ohio State @ Nebraska", start) is None


def test_alternate_display_result_does_not_grade_an_official_selection():
    row = {"game_id": "abc", "game": "Ohio State @ Nebraska", "sport": "ncaab",
           "score_state": "post", "score_away": "65", "score_home": "64"}
    display = pd.DataFrame([dict(row, score_provider="ncaa")])
    assert _scores_from_frozen(display).empty
    official = pd.concat([pd.DataFrame([dict(row, score_provider="espn")]), display])
    assert _scores_from_frozen(official)["score_provider"].tolist() == ["espn"]


def test_ncaa_school_aliases_match_real_fixture_names():
    start = pd.Timestamp("2026-12-17T00:00:00Z")
    now = start + pd.Timedelta(hours=3)
    fixtures = [
        ("charleston-so", "north-florida", "Charleston Southern @ North Florida"),
        ("western-caro", "furman", "Western Carolina @ Furman"),
        ("stephen-f-austin", "utrgv", "Stephen F. Austin @ UT Rio Grande Valley"),
        ("abilene-christian", "fgcu", "Abilene Christian @ Florida Gulf Coast"),
        ("charleston-so", "iu-indy", "Charleston Southern @ IU Indianapolis"),
    ]
    for event, (away, home, matchup) in enumerate(fixtures, 1):
        quote = _game("ncaa", event, start.isoformat(), "post", "Final", 75, 80)
        scores = index_display_scores([(_ncaa_names({"seoname": away}), _ncaa_names({"seoname": home}), quote)],
                                      "ncaab", now)
        assert match_display_score(scores, "ncaab", matchup, start) == quote


def test_reversed_ncaa_fixture_is_display_only_and_scores_follow_team():
    start = pd.Timestamp("2026-12-22T17:00:00Z")
    quote = _game("ncaa", "6654158", start.isoformat(), "in", "2nd", 58, 53)
    games = [("Tulane", _ncaa_names({"seoname": "western-ky"}), quote)]
    scores = index_display_scores(games, "ncaab", start + pd.Timedelta(hours=1))
    matchup = "Western Kentucky @ Tulane"
    assert match_display_score(scores, "ncaab", matchup, start) is None
    display = match_display_score(scores, "ncaab", matchup, start, allow_reversed=True)
    assert (display["score_away"], display["score_home"]) == ("53", "58")
    assert match_display_score(scores, "ncaab", matchup, start + pd.Timedelta(days=1), allow_reversed=True) is None


def test_ncaa_scheduled_bowl_has_identity_and_no_invented_score(monkeypatch):
    start = pd.Timestamp("2026-12-22T18:30:00Z")
    payload = {"data": {"contests": [{
        "contestId": 6679722, "gameState": "P", "hasStartTime": True, "startTimeEpoch": int(start.timestamp()),
        "teams": [{"isHome": False, "seoname": "delaware"}, {"isHome": True, "seoname": "miami-oh"}],
    }]}}
    monkeypatch.setattr(live_score_fallback, "_json", lambda *args, **kw: payload)
    games, available = live_score_fallback.fetch_display_scores("ncaaf", ["2026-12-22"])
    assert available
    index = index_display_scores(games, "ncaaf", start + pd.Timedelta(minutes=1))
    score = match_display_score(index, "ncaaf", "Delaware @ Miami OH", start)
    assert (score["score_state"], score["score_status"], score["score_away"], score["score_home"]) == (
        "pre", "Awaiting kickoff", "-", "-",
    )
    frozen = pd.DataFrame([dict(score, sport="ncaaf", game="Delaware @ Miami OH", game_id="352")])
    assert _scores_from_frozen(frozen).empty


def test_nfl_fallback_matches_after_midnight_utc_and_skips_unplayed_games(tmp_path, monkeypatch):
    token = tmp_path / "credential"
    token.write_text("test-only", encoding="utf-8")
    monkeypatch.setattr(live_score_fallback, "BALLDONTLIE_CREDENTIAL", token)
    start = pd.Timestamp("2026-12-04T01:15:00Z")
    game = {"id": 1, "date": start.isoformat(), "status_state": "final",
            "home_team_score": 10, "visitor_team_score": 17,
            "visitor_team": {"full_name": "Kansas City Chiefs"}, "home_team": {"full_name": "Los Angeles Rams"}}

    def scoreboard(url, **kwargs):
        assert kwargs["params"]["dates[]"] == ["2026-12-03", "2026-12-04"]
        return {"data": [game, dict(game, id=2, status_state="scheduled")]}

    monkeypatch.setattr(live_score_fallback, "_json", scoreboard)
    rows, available = live_score_fallback.fetch_display_scores("nfl", ["2026-12-03"])
    assert available and len(rows) == 1
    index = index_display_scores(rows, "nfl", start + pd.Timedelta(hours=4))
    score = match_display_score(index, "nfl", "KC Chiefs @ LA Rams", start)
    assert (score["score_away"], score["score_home"], score["score_state"]) == ("17", "10", "post")
