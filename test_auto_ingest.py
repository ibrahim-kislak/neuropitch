"""`auto_ingest.py` Akıllı Çift Kaynak (Smart Fallback) RAG hattı için birim testleri."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import auto_ingest


def test_compute_canonical_match_id_deterministic_and_pg_int32_safe() -> None:
    id1 = auto_ingest.compute_canonical_match_id("2026-12-02T18:00:00Z", "Galatasaray", "Beşiktaş")
    id2 = auto_ingest.compute_canonical_match_id("2026-12-02", "galatasaray", "Besiktas")
    id3 = auto_ingest.compute_canonical_match_id("2026-12-03", "Galatasaray", "Beşiktaş")
    # Kulüp ekleri (FK / SFK / S.K.) eşleşmeli
    id_amed_short = auto_ingest.compute_canonical_match_id("2026-11-28", "Gaziantep FK", "Amed")
    id_amed_full = auto_ingest.compute_canonical_match_id("2026-11-28", "Gaziantep", "Amed SFK")
    # Şehir içi rakipler (United vs City) ASLA çakışmamalı
    id_utd = auto_ingest.compute_canonical_match_id("2026-11-28", "Manchester United", "Arsenal")
    id_city = auto_ingest.compute_canonical_match_id("2026-11-28", "Manchester City", "Arsenal")

    assert id1 == id2
    assert id1 != id3
    assert id_amed_short == id_amed_full
    assert id_utd != id_city
    assert 1 <= id1 <= auto_ingest.PG_INT32_MAX
    assert 1 <= id3 <= auto_ingest.PG_INT32_MAX


def test_build_search_query_format() -> None:
    q = auto_ingest.build_search_query("Galatasaray", "Beşiktaş")
    assert q == "Galatasaray vs Beşiktaş match preview, injuries, tactics, news"


def test_smart_fallback_api_football_primary_success_no_espn_needed() -> None:
    fake_api_fixtures = {
        "status": "ok",
        "data_source": "api_football",
        "plan_restricted": False,
        "fixtures": [
            {
                "fixture_id": 9991,
                "date": "2026-12-02T18:00:00Z",
                "status": "NS",
                "referee": "Halil Umut Meler",
                "country": "Turkey",
                "league_id": 203,
                "league_name": "Süper Lig",
                "season": 2026,
                "home_team_id": 645,
                "home_team": "Galatasaray",
                "away_team_id": 549,
                "away_team": "Beşiktaş",
                "data_source": "api_football",
            },
            {
                "fixture_id": 9992,
                "date": "2026-12-02T13:00:00Z",
                "status": "FT",
                "league_id": 39,
                "league_name": "Premier League",
                "home_team_id": 42,
                "home_team": "Arsenal",
                "away_team_id": 49,
                "away_team": "Chelsea",
                "data_source": "api_football",
            },
        ],
    }
    fake_api_stats = {
        "stats_status": "ok",
        "data_source": "api_football",
        "plan_restricted": False,
        "home_home_gf": 2.1,
        "home_home_ga": 0.9,
        "away_away_gf": 1.3,
        "away_away_ga": 1.2,
        "league_home_gf": 1.55,
        "league_away_gf": 1.20,
        "home_rest_days": 5,
        "away_rest_days": 4,
        "home_recent_total_goals": [2, 3, 2, 1, 3],
        "away_recent_total_goals": [3, 2, 2, 4, 2],
        "error": None,
    }
    fake_ddg = {
        "status": "ok",
        "query": "Galatasaray vs Beşiktaş match preview, injuries, tactics, news",
        "result_count": 2,
        "results": [
            {
                "title": "Derbi Öncesi Sakatlar",
                "href": "https://example.com/1",
                "body": "Torreira cezalı, Beşiktaş kanat geçişleriyle oynayacak.",
            },
            {
                "title": "Taktik Analiz",
                "href": "https://example.com/2",
                "body": "Yüksek tempolu derbi, her iki takım için şampiyonluk baskısı yüksek.",
            },
        ],
    }

    ingest_calls: list[dict] = []

    def fake_ingest(match_id: int, team: str, raw_text: str, **kwargs: object) -> dict:
        ingest_calls.append({"match_id": match_id, "team": team, "raw_text": raw_text, "kwargs": kwargs})
        return {
            "status": "ok",
            "match_id": match_id,
            "team": team,
            "inserted_count": 3,
            "chunk_types": ["injuries", "tactics", "motivation"],
        }

    with (
        patch.object(auto_ingest, "get_api_football_fixtures", return_value=fake_api_fixtures) as mock_api_fx,
        patch.object(auto_ingest, "get_espn_fixtures") as mock_espn_fx,
        patch.object(auto_ingest, "get_api_football_stats", return_value=fake_api_stats) as mock_api_st,
        patch.object(auto_ingest, "get_espn_match_stats") as mock_espn_st,
        patch.object(auto_ingest, "duckduckgo_search", return_value=fake_ddg) as mock_ddg,
        patch.object(auto_ingest, "ingest_match_data", side_effect=fake_ingest),
    ):
        summary = auto_ingest.run_auto_ingest_pipeline(
            date_from="2026-12-02",
            date_to="2026-12-02",
            league_ids=[203, 39],
            delay_seconds=0.0,
            splitter=MagicMock(),
            embedder=MagicMock(),
            repository=MagicMock(),
        )

    assert summary["status"] == "ok"
    assert summary["fixture_data_source"] == "api_football"
    assert summary["fallback_triggered"] is False
    assert summary["matches_processed"] == 1  # FT maç atlandı
    assert summary["chunks_inserted"] == 6
    assert mock_api_fx.call_count == 1
    assert mock_espn_fx.call_count == 0
    assert mock_api_st.call_count == 1
    assert mock_espn_st.call_count == 0
    assert mock_ddg.call_count == 1

    match_rep = summary["results"][0]
    assert match_rep["data_source"] == "api_football"
    assert match_rep["stats_status"] == "ok"
    assert match_rep["fallback_used"] is False
    assert len(ingest_calls) == 2
    assert ingest_calls[0]["match_id"] == ingest_calls[1]["match_id"]
    assert {c["team"] for c in ingest_calls} == {"Galatasaray", "Beşiktaş"}
    # Tek ham metin hem birleşik JSON istatistiklerini hem DuckDuckGo haberlerini içermeli
    assert "[BİRLEŞİK MAÇ İSTATİSTİKLERİ VE VERİ KAYNAĞI" in ingest_calls[0]["raw_text"]
    assert '"data_source": "api_football"' in ingest_calls[0]["raw_text"]
    assert "Torreira cezalı" in ingest_calls[0]["raw_text"]


def test_smart_fallback_plan_restriction_and_partial_field_merge_without_breaking_loop() -> None:
    """Maç 1 ücretsiz plan kısıtında, Maç 2 kısmi API-Football + ESPN merge ile döngü kırılmadan tamamlanmalı."""
    fake_api_fixtures = {
        "status": "ok",
        "data_source": "api_football",
        "plan_restricted": False,
        "fixtures": [
            {
                "fixture_id": 1001,
                "date": "2026-12-04T19:30:00Z",
                "status": "NS",
                "referee": "Christian Dingert",
                "country": "Germany",
                "league_id": 78,
                "league_name": "Bundesliga",
                "season": 2026,
                "home_team_id": 157,
                "home_team": "Bayern München",
                "away_team_id": 185,
                "away_team": "SC Paderborn 07",
                "data_source": "api_football",
            },
            {
                "fixture_id": 1002,
                "date": "2026-12-04T20:00:00Z",
                "status": "NS",
                "referee": "Michael Oliver",
                "country": "England",
                "league_id": 39,
                "league_name": "Premier League",
                "season": 2026,
                "home_team_id": 40,
                "home_team": "Liverpool",
                "away_team_id": 63,
                "away_team": "Leeds United",
                "data_source": "api_football",
            },
        ],
    }

    # Maç 1 -> API-Football plan_restricted; Maç 2 -> API-Football partial (ev sahibi ok, deplasman None)
    api_stats_sequence = [
        {
            "stats_status": "plan_restricted",
            "data_source": "api_football",
            "plan_restricted": True,
            "error": "Free plans do not have access to this season.",
        },
        {
            "stats_status": "partial",
            "data_source": "api_football",
            "plan_restricted": False,
            "home_home_gf": 2.40,
            "home_home_ga": 0.80,
            "away_away_gf": None,
            "away_away_ga": None,
            "league_home_gf": 1.55,
            "league_away_gf": 1.22,
            "home_rest_days": 6,
            "away_rest_days": None,
            "home_recent_total_goals": [2, 3, 2, 2],
            "away_recent_total_goals": None,
            "error": "away_standings: API hatası",
        },
    ]

    espn_stats_sequence = [
        {
            "status": "ok",
            "data_source": "espn_live (ger.1)",
            "league_name": "Bundesliga",
            "home_team_resolved": "Bayern München",
            "away_team_resolved": "SC Paderborn 07",
            "home_home_gf": 2.75,
            "home_home_ga": 0.90,
            "away_away_gf": 1.05,
            "away_away_ga": 1.85,
            "league_home_gf": 1.68,
            "league_away_gf": 1.32,
            "home_rest_days": 5,
            "away_rest_days": 6,
            "home_recent_total_goals": [3, 2, 4, 2, 3],
            "away_recent_total_goals": [2, 1, 3, 2, 2],
        },
        {
            "status": "ok",
            "data_source": "espn_live (eng.1)",
            "league_name": "Premier League",
            "home_team_resolved": "Liverpool",
            "away_team_resolved": "Leeds United",
            "home_home_gf": 1.99,  # API-Football'daki 2.40 korunmalı!
            "home_home_ga": 0.99,  # API-Football'daki 0.80 korunmalı!
            "away_away_gf": 1.10,  # ESPN'den tamamlanmalı
            "away_away_ga": 1.65,  # ESPN'den tamamlanmalı
            "league_home_gf": 1.50,
            "league_away_gf": 1.20,
            "home_rest_days": 4,
            "away_rest_days": 5,  # ESPN'den tamamlanmalı
            "home_recent_total_goals": [9, 9],
            "away_recent_total_goals": [2, 3, 1, 2],  # ESPN'den tamamlanmalı
        },
    ]

    fake_ddg = {
        "status": "ok",
        "result_count": 1,
        "results": [{"title": "Preview", "href": "https://example.com", "body": "Kane injured, tactical preview."}],
    }
    ingest_calls: list[dict] = []

    def fake_ingest(match_id: int, team: str, raw_text: str, **kwargs: object) -> dict:
        ingest_calls.append({"match_id": match_id, "team": team, "raw_text": raw_text})
        return {"status": "ok", "match_id": match_id, "team": team, "inserted_count": 2}

    with (
        patch.object(auto_ingest, "get_api_football_fixtures", return_value=fake_api_fixtures),
        patch.object(auto_ingest, "get_api_football_stats", side_effect=api_stats_sequence),
        patch.object(auto_ingest, "get_espn_match_stats", side_effect=espn_stats_sequence) as mock_espn_st,
        patch.object(auto_ingest, "duckduckgo_search", return_value=fake_ddg) as mock_ddg,
        patch.object(auto_ingest, "ingest_match_data", side_effect=fake_ingest),
    ):
        summary = auto_ingest.run_auto_ingest_pipeline(
            date_from="2026-12-04",
            date_to="2026-12-04",
            league_ids=[78, 39],
            delay_seconds=0.0,
            splitter=MagicMock(),
            embedder=MagicMock(),
            repository=MagicMock(),
        )

    assert summary["status"] == "ok"
    assert summary["succeeded_matches"] == 2
    assert summary["failed_matches"] == 0
    assert mock_espn_st.call_count == 2
    assert mock_ddg.call_count == 2
    assert len(ingest_calls) == 4  # 2 maç x 2 takım

    # Maç 1: Fikstür (hakem) API-Football'dan, istatistikler ESPN'den -> birleşik etiket api_football+espn_live
    m1 = summary["results"][0]
    assert m1["data_source"] == "api_football+espn_live"
    assert m1["stats_status"] == "ok"
    assert m1["fallback_used"] is True
    assert m1["merged_data"]["referee"] == "Christian Dingert"
    assert m1["merged_data"]["stats"]["home_home_gf"] == 2.75
    assert m1["field_sources"]["fixture"] == "api_football"
    assert m1["field_sources"]["home_home_gf"] == "espn_live"

    # Maç 2: Kısmi alan merge -> API-Football sağlam değerleri korunup eksikler ESPN'den doldurulmuş olmalı
    m2 = summary["results"][1]
    assert m2["data_source"] == "api_football+espn_live"
    assert m2["stats_status"] == "ok"
    assert m2["merged_data"]["stats"]["home_home_gf"] == 2.40
    assert m2["merged_data"]["stats"]["away_away_gf"] == 1.10
    assert m2["merged_data"]["stats"]["away_recent_total_goals"] == [2, 3, 1, 2]
    assert m2["field_sources"]["home_home_gf"] == "api_football"
    assert m2["field_sources"]["home_recent_total_goals"] == "api_football"
    assert m2["field_sources"]["away_away_gf"] == "espn_live"
    assert m2["field_sources"]["away_recent_total_goals"] == "espn_live"

    # JSON serializability + tek ham metinde birleşim kontrolü
    dumped = json.dumps(summary, ensure_ascii=False)
    assert "api_football+espn_live" in dumped
    assert "Kane injured" in ingest_calls[0]["raw_text"]
    assert '"away_away_gf": 1.1' in ingest_calls[2]["raw_text"]


def test_smart_fallback_fixture_error_falls_back_to_espn_safely() -> None:
    """API-Football fikstürü tamamen hata verirse ESPN fikstürü + ESPN istatistiği devreye girmeli."""
    fake_api_fx_err = {
        "status": "error",
        "data_source": "api_football",
        "plan_restricted": True,
        "error": "Free plans do not have access to this date.",
        "fixtures": [],
    }
    fake_espn_fx = {
        "status": "ok",
        "data_source": "espn_scoreboard",
        "fixtures": [
            {
                "fixture_id": 500,
                "date": "2026-12-08T20:00:00Z",
                "status": "NS",
                "league_id": 39,
                "league_name": "Premier League",
                "home_team_id": 364,  # ESPN team ID -> API-Football'a gönderilmemeli!
                "home_team": "Liverpool",
                "away_team_id": 368,
                "away_team": "Everton",
                "data_source": "espn_scoreboard (eng.1)",
            }
        ],
    }
    fake_espn_st = {
        "status": "ok",
        "data_source": "espn_live (eng.1)",
        "league_name": "Premier League",
        "home_team_resolved": "Liverpool",
        "away_team_resolved": "Everton",
        "home_home_gf": 2.2,
        "home_home_ga": 0.8,
        "away_away_gf": 0.9,
        "away_away_ga": 1.5,
        "league_home_gf": 1.55,
        "league_away_gf": 1.20,
        "home_rest_days": 5,
        "away_rest_days": 6,
        "home_recent_total_goals": [2, 3, 2],
        "away_recent_total_goals": [1, 2, 2],
    }
    fake_ddg = {
        "status": "ok",
        "result_count": 1,
        "results": [{"title": "Merseyside Derby", "href": "https://example.com", "body": "Team news..."}],
    }

    seen_api_stats_kwargs: list[dict] = []

    def capture_api_stats(**kwargs: object) -> dict:
        seen_api_stats_kwargs.append(kwargs)
        return {"stats_status": "error", "error": "API-Football team_id eksik."}

    with (
        patch.object(auto_ingest, "get_api_football_fixtures", return_value=fake_api_fx_err),
        patch.object(auto_ingest, "get_espn_fixtures", return_value=fake_espn_fx) as mock_espn_fx,
        patch.object(auto_ingest, "get_api_football_stats", side_effect=capture_api_stats),
        patch.object(auto_ingest, "get_espn_match_stats", return_value=fake_espn_st) as mock_espn_st,
        patch.object(auto_ingest, "duckduckgo_search", return_value=fake_ddg),
        patch.object(auto_ingest, "ingest_match_data") as mock_ingest,
    ):
        summary = auto_ingest.run_auto_ingest_pipeline(
            date_from="2026-12-08",
            date_to="2026-12-08",
            league_ids=[39],
            dry_run=True,
            delay_seconds=0.0,
        )

    assert summary["status"] == "ok"
    assert summary["dry_run"] is True
    assert summary["fixture_data_source"] == "espn_live"
    assert summary["fallback_triggered"] is True
    assert summary["succeeded_matches"] == 1
    assert mock_espn_fx.call_count == 1
    assert mock_espn_st.call_count == 1
    assert mock_ingest.call_count == 0
    # ESPN team_id'leri (364/368) API-Football'a yanlış takım eşleşmesi yaratacak şekilde gönderilmemeli
    assert seen_api_stats_kwargs[0]["home_team_id"] is None
    assert seen_api_stats_kwargs[0]["away_team_id"] is None
    assert summary["results"][0]["data_source"] == "espn_live"


if __name__ == "__main__":
    test_compute_canonical_match_id_deterministic_and_pg_int32_safe()
    test_build_search_query_format()
    test_smart_fallback_api_football_primary_success_no_espn_needed()
    test_smart_fallback_plan_restriction_and_partial_field_merge_without_breaking_loop()
    test_smart_fallback_fixture_error_falls_back_to_espn_safely()
    print("Tüm Smart Fallback auto_ingest pipeline testleri başarıyla geçti!")
