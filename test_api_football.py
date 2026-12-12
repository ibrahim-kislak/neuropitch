"""API-Football istemcisi için mock tabanlı (kotadan yemeyen) birim testleri."""

from __future__ import annotations

import math
import os
from unittest.mock import patch

from goal_2_3_agent import api_football


def test_missing_api_key_returns_clean_error() -> None:
    api_football.clear_api_cache()
    with patch.dict(os.environ, {}, clear=True):
        with patch.object(api_football, "_load_env_file", lambda: None):
            with patch(
                "goal_2_3_agent.espn_stats.get_espn_fixtures",
                return_value={"status": "error", "error": "offline", "fixtures": []},
            ):
                res = api_football.get_candidate_fixtures("2026-11-28", "2026-11-28", [39, 203])
    assert res["status"] == "error"
    assert "API_FOOTBALL_KEY" in res["error"]


def test_standings_cache_reuses_same_league_request() -> None:
    api_football.clear_api_cache()
    mock_standings_response = [
        {
            "league": {
                "id": 203,
                "standings": [
                    [
                        {
                            "rank": 1,
                            "points": 30,
                            "form": "WWWDW",
                            "team": {"id": 645, "name": "Galatasaray"},
                            "home": {"played": 5, "goals": {"for": 10, "against": 4}},
                            "away": {"played": 5, "goals": {"for": 8, "against": 5}},
                        },
                        {
                            "rank": 2,
                            "points": 27,
                            "form": "WDWWW",
                            "team": {"id": 611, "name": "Fenerbahce"},
                            "home": {"played": 5, "goals": {"for": 8, "against": 5}},
                            "away": {"played": 5, "goals": {"for": 6, "against": 6}},
                        },
                    ]
                ],
            }
        }
    ]

    with patch.object(
        api_football, "_api_request", return_value=(mock_standings_response, None)
    ) as mock_req:
        gs = api_football.get_team_standings_and_goals(league_id=203, team_id=645, season=2026)
        fb = api_football.get_team_standings_and_goals(league_id=203, team_id=611, season=2026)

    # İki farklı takım için yalnızca 1 API isteği atılmalı
    assert mock_req.call_count == 1
    assert gs["status"] == "ok" and gs["cache_hit"] is False
    assert fb["status"] == "ok" and fb["cache_hit"] is True
    assert math.isclose(gs["home_gf_avg"], 2.0, abs_tol=1e-4)
    assert math.isclose(gs["league_home_gf"], 1.8, abs_tol=1e-4)  # (10+8)/10
    assert math.isclose(fb["away_ga_avg"], 1.2, abs_tol=1e-4)  # 6/5


def test_get_recent_matches_and_cache() -> None:
    api_football.clear_api_cache()
    mock_matches = [
        {
            "fixture": {"date": "2026-11-22T17:00:00+00:00"},
            "teams": {"home": {"name": "A"}, "away": {"name": "B"}},
            "goals": {"home": 2, "away": 1},
        },
        {
            "fixture": {"date": "2026-11-15T17:00:00+00:00"},
            "teams": {"home": {"name": "C"}, "away": {"name": "A"}},
            "goals": {"home": 1, "away": 1},
        },
    ]

    with patch.object(api_football, "_api_request", return_value=(mock_matches, None)) as mock_req:
        first = api_football.get_recent_matches(team_id=645, count=10)
        second = api_football.get_recent_matches(team_id=645, count=10)

    assert mock_req.call_count == 1
    assert first["status"] == "ok" and first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert first["recent_total_goals"] == [3, 2]


def test_get_candidate_fixtures_filters_target_leagues() -> None:
    api_football.clear_api_cache()
    mock_fixtures = [
        {
            "fixture": {"id": 1, "date": "2026-11-28T16:00:00Z", "referee": "Ref A", "status": {"short": "NS"}},
            "league": {"id": 39, "name": "Premier League", "country": "England", "season": 2026},
            "teams": {"home": {"id": 42, "name": "Arsenal"}, "away": {"id": 40, "name": "Liverpool"}},
        },
        {
            "fixture": {"id": 2, "date": "2026-11-28T16:00:00Z", "referee": "Ref B", "status": {"short": "NS"}},
            "league": {"id": 999, "name": "Other League", "country": "X", "season": 2026},
            "teams": {"home": {"id": 1, "name": "X"}, "away": {"id": 2, "name": "Y"}},
        },
    ]

    with patch.object(api_football, "_api_request", return_value=(mock_fixtures, None)) as mock_req:
        res = api_football.get_candidate_fixtures("2026-11-28", "2026-11-28", [39, 203])

    assert mock_req.call_count == 1
    assert res["status"] == "ok"
    assert res["total_fixtures"] == 1
    assert res["fixtures"][0]["home_team"] == "Arsenal"


def test_get_matches_stats_bundle_aborts_early_on_free_plan_error() -> None:
    api_football.clear_api_cache()
    err_msg = "API-Football API hatası: {'plan': 'Free plans do not have access to this season.'}"
    fake_espn_stats = {
        "status": "ok",
        "data_source": "espn_live (eng.1)",
        "league_name": "Premier League",
        "home_home_gf": 1.6,
        "home_home_ga": 1.0,
        "away_away_gf": 1.2,
        "away_away_ga": 1.4,
        "league_home_gf": 1.58,
        "league_away_gf": 1.28,
        "home_rest_days": 7,
        "away_rest_days": 6,
        "home_recent_total_goals": [2, 3, 2, 1, 3],
        "away_recent_total_goals": [2, 2, 3, 2, 1],
    }
    with patch.object(api_football, "_api_request", return_value=(None, err_msg)) as mock_req:
        with patch(
            "goal_2_3_agent.espn_stats.get_espn_match_stats",
            return_value=fake_espn_stats,
        ) as mock_espn:
            res = api_football.get_matches_stats_bundle(
                [
                    {
                        "match_name": "Galatasaray vs Besiktas",
                        "league_id": 203,
                        "home_team_id": 1,
                        "away_team_id": 2,
                        "season": 2026,
                    },
                    {
                        "match_name": "Leeds vs Coventry",
                        "league_id": 39,
                        "home_team_id": 3,
                        "away_team_id": 4,
                        "season": 2026,
                    },
                ]
            )
    # İlk maçta API-Football plan hatası alınca 2. maç için boşa API-Football isteği atmamalı,
    # her iki maçı da otomatik canlı ESPN verisiyle doldurmalı!
    assert mock_req.call_count == 1
    assert mock_espn.call_count == 2
    assert res["status"] == "ok"
    assert res["web_fallback_required"] is False
    assert res["matches_processed"] == 2
    assert res["matches"][0]["data_source"] == "espn_live (eng.1)"
    assert res["matches"][0]["home_recent_total_goals"] == [2, 3, 2, 1, 3]


def test_get_api_football_stats_caches_blocked_season_and_returns_partial() -> None:
    api_football.clear_api_cache()
    # 1. Ücretsiz plan sezon kısıtı dönünce 2. çağrıda boşa HTTP isteği atmamalı
    with patch.object(
        api_football,
        "_api_request",
        return_value=(None, "API-Football API hatası: {'plan': 'Free plans do not have access to this season.'}"),
    ) as mock_req:
        s1 = api_football.get_api_football_stats(39, 40, 42, season=2026)
        s2 = api_football.get_api_football_stats(78, 157, 185, season=2026)

    assert s1["stats_status"] == "plan_restricted"
    assert s1["plan_restricted"] is True
    assert s2["stats_status"] == "plan_restricted"
    assert mock_req.call_count == 1  # İkinci çağrı önbellekten döndü

    # 2. Kısmi başarı: puan durumu ok, son maçlar hata -> sağlam alanlar korunup status='partial' olmalı
    api_football.clear_api_cache()
    with (
        patch.object(
            api_football,
            "get_team_standings_and_goals",
            side_effect=[
                {
                    "status": "ok",
                    "home_gf_avg": 2.0,
                    "home_ga_avg": 0.8,
                    "league_home_gf": 1.5,
                    "league_away_gf": 1.2,
                },
                {"status": "error", "error": "Takım bulunamadı"},
            ],
        ),
        patch.object(
            api_football,
            "get_recent_matches",
            return_value={"status": "error", "error": "Son maçlar boş", "recent_total_goals": []},
        ),
    ):
        partial = api_football.get_api_football_stats(39, 40, 42, season=2024)

    assert partial["stats_status"] == "partial"
    assert partial["home_home_gf"] == 2.0
    assert partial["away_away_gf"] is None
    assert partial["field_sources"]["home_standings"] == "api_football"


if __name__ == "__main__":
    test_missing_api_key_returns_clean_error()
    test_standings_cache_reuses_same_league_request()
    test_get_recent_matches_and_cache()
    test_get_candidate_fixtures_filters_target_leagues()
    test_get_matches_stats_bundle_aborts_early_on_free_plan_error()
    test_get_api_football_stats_caches_blocked_season_and_returns_partial()
    print("Tüm API-Football mock ve önbellek testleri başarıyla geçti!")
