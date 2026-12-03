import pandas as pd

from build_live_recent import index_display_scores, match_display_score
from live_score_fallback import _game, _ncaa_names
from performance_ledger import _scores_from_frozen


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
