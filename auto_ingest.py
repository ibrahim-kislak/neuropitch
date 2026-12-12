"""Agentic RAG veritabanını (`match_context`) 'Akıllı Çift Kaynak' (Smart Fallback) ile besleyen cron-uyumlu ingestion hattı.

İş Akışı (Smart Fallback):
1. Birincil Kaynak (API-Football): Önce `get_api_football_fixtures` ve her maç için
   `get_api_football_stats` çağrılır.
2. Anında Yedekleme (ESPN Fallback): API-Football ücretsiz plan kısıtlaması, boş veri
   (`None`) veya hata (`stats_status != 'ok'`) döndürürse döngü kırılmadan o tarih/maç
   için anında `get_espn_fixtures` ve `get_espn_match_stats` devreye girer.
3. Tek JSON Birleştirme (Merge): API-Football'dan çekilebilen sağlam alanlar ile
   ESPN'den tamamlanan alanlar tek bir birleşik JSON yapısında toplanır; her alanın ve
   maçın kaynağı `data_source` ile `field_sources` etiketlerinde açıkça işaretlenir.
4. DuckDuckGo Taraması: Verisi tamamlanan her maç için
   `"{home_team} vs {away_team} match preview, injuries, tactics, news"`
   sorgusuyla güncel sakatlık, taktik ve haber özetleri çekilir.
5. Ingestion: Birleşik İstatistikler + Haberler tek bir ham metin olarak
   `ingestion.ingest_match_data(match_id, team, raw_text)` fonksiyonuna gönderilir.

Örnek Cron Kullanımı (her sabah 08:00):
    0 8 * * * cd /path/to/neuropitch && .venv/bin/python auto_ingest.py --log-file logs/auto_ingest.log

Manuel / Test Kullanımı:
    .venv/bin/python auto_ingest.py --dry-run --max-matches 3
    .venv/bin/python auto_ingest.py --date-from 2026-12-04 --date-to 2026-12-04 --leagues 39,78,203
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from goal_2_3_agent.api_football import (
    get_api_football_fixtures,
    get_api_football_stats,
)
from goal_2_3_agent.espn_stats import (
    LEAGUE_ID_TO_ESPN,
    canonical_team_key,
    compute_canonical_match_id,
    get_espn_fixtures,
    get_espn_match_stats,
)
from goal_2_3_agent.web_search import duckduckgo_search
from ingestion import (
    EmbeddingService,
    MatchContextRepository,
    SemanticSplitter,
    ingest_match_data,
)

logger = logging.getLogger("auto_ingest")

DEFAULT_MAX_RESULTS_PER_MATCH = 6
DEFAULT_DELAY_SECONDS = 1.5
DEFAULT_RECENT_COUNT = 10
PG_INT32_MAX = 0x7FFFFFFF  # 2_147_483_647 (PostgreSQL signed INTEGER üst sınırı)

STAT_KEYS: tuple[str, ...] = (
    "home_home_gf",
    "home_home_ga",
    "away_away_gf",
    "away_away_ga",
    "league_home_gf",
    "league_away_gf",
    "home_rest_days",
    "away_rest_days",
    "home_recent_total_goals",
    "away_recent_total_goals",
)

REQUIRED_STAT_KEYS: tuple[str, ...] = (
    "home_home_gf",
    "home_home_ga",
    "away_away_gf",
    "away_away_ga",
    "home_recent_total_goals",
    "away_recent_total_goals",
)


def build_search_query(home_team: str, away_team: str) -> str:
    """Belirtilen standart şablonla DuckDuckGo arama sorgusunu oluşturur."""
    return f"{home_team} vs {away_team} match preview, injuries, tactics, news"


def _is_valid_stat_value(value: Any) -> bool:
    """Bir istatistik alanının kullanılabilir (None veya boş liste olmayan) değer olup olmadığını kontrol eder."""
    if value is None:
        return False
    if isinstance(value, (list, tuple, str)):
        return len(value) > 0
    return True


def _fixture_dedupe_key(fx: dict[str, Any]) -> tuple[str, str, str]:
    day = str(fx.get("date") or "")[:10]
    home = canonical_team_key(str(fx.get("home_team") or ""))
    away = canonical_team_key(str(fx.get("away_team") or ""))
    return (day, home, away)


def _merge_fixture_lists(
    api_fixtures: list[dict[str, Any]],
    espn_fixtures: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """API-Football ve ESPN fikstürlerini kanonik maç anahtarıyla tekilleştirip birleştirir.

    API-Football'dan gelen zengin metadata (`fixture_id`, `referee`, `home_team_id`,
    `away_team_id`, `country`) korunur; eksik alanlar veya API-Football'da olmayan
    maçlar ESPN'den tamamlanır.
    """
    merged_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}

    for fx in api_fixtures:
        if not fx.get("home_team") or not fx.get("away_team"):
            continue
        item = dict(fx)
        item["data_source"] = str(item.get("data_source") or "api_football")
        item["fixture_source"] = "api_football"
        merged_by_key[_fixture_dedupe_key(item)] = item

    for fx in espn_fixtures:
        if not fx.get("home_team") or not fx.get("away_team"):
            continue
        key = _fixture_dedupe_key(fx)
        if key not in merged_by_key:
            item = dict(fx)
            item["data_source"] = str(item.get("data_source") or "espn_scoreboard")
            item["fixture_source"] = "espn_live"
            merged_by_key[key] = item
        else:
            existing = merged_by_key[key]
            enriched = False
            for field in ("league_name", "season", "status"):
                if not existing.get(field) and fx.get(field):
                    existing[field] = fx[field]
                    enriched = True
            if enriched:
                existing["data_source"] = "api_football+espn_live"
                existing["fixture_source"] = "api_football+espn_live"

    merged = list(merged_by_key.values())
    merged.sort(key=lambda x: str(x.get("date") or ""))
    return merged


def fetch_smart_fixtures(
    date_from: str,
    date_to: str,
    league_ids: list[int],
) -> dict[str, Any]:
    """Akıllı Çift Kaynak fikstür çekici: Önce API-Football, sorun/kısıt/boşta anında ESPN."""
    api_res: dict[str, Any] | None = None
    api_err: str | None = None
    try:
        api_res = get_api_football_fixtures(
            date_from=date_from,
            date_to=date_to,
            league_ids=league_ids,
        )
    except Exception as exc:
        api_err = f"API-Football fikstür istisnası: {exc}"
        logger.warning("%s; ESPN fikstür yedeğine geçiliyor.", api_err)

    api_status = str((api_res or {}).get("status") or "error")
    api_fixtures = list((api_res or {}).get("fixtures") or [])
    api_plan_restricted = bool((api_res or {}).get("plan_restricted", False))
    api_error_msg = api_err or (api_res or {}).get("error")

    need_espn_fallback = (
        api_res is None
        or api_status != "ok"
        or api_plan_restricted
        or len(api_fixtures) == 0
    )

    espn_fixtures: list[dict[str, Any]] = []
    espn_status = "not_called"
    espn_error: str | None = None

    if need_espn_fallback:
        reason = api_error_msg or "API-Football boş fikstür döndürdü."
        logger.info(
            "API-Football fikstür yedeği devreye alınıyor (status=%s, neden=%s) -> get_espn_fixtures",
            api_status,
            reason,
        )
        try:
            espn_res = get_espn_fixtures(
                date_from=date_from,
                date_to=date_to,
                league_ids=league_ids,
            )
            espn_status = str((espn_res or {}).get("status") or "error")
            if espn_status == "ok":
                espn_fixtures = list(espn_res.get("fixtures") or [])
            else:
                espn_error = str((espn_res or {}).get("error") or "ESPN fikstür hatası.")
        except Exception as exc:
            espn_status = "error"
            espn_error = f"ESPN fikstür istisnası: {exc}"
            logger.warning("%s", espn_error)

    merged_fixtures = _merge_fixture_lists(api_fixtures, espn_fixtures)

    if api_fixtures and espn_fixtures:
        fixture_data_source = "api_football+espn_live"
    elif api_fixtures:
        fixture_data_source = "api_football"
    elif espn_fixtures:
        fixture_data_source = "espn_live"
    else:
        fixture_data_source = "none"

    if not merged_fixtures and api_status != "ok" and espn_status != "ok":
        return {
            "status": "error",
            "error": espn_error or api_error_msg or "Hiçbir kaynaktan fikstür alınamadı.",
            "fixture_data_source": fixture_data_source,
            "api_football_status": api_status,
            "espn_status": espn_status,
            "fallback_triggered": need_espn_fallback,
            "fallback_reason": api_error_msg,
            "fixtures": [],
            "total_fixtures": 0,
        }

    return {
        "status": "ok",
        "fixture_data_source": fixture_data_source,
        "api_football_status": api_status,
        "espn_status": espn_status,
        "fallback_triggered": need_espn_fallback,
        "fallback_reason": api_error_msg if need_espn_fallback else None,
        "fixtures": merged_fixtures,
        "total_fixtures": len(merged_fixtures),
    }


def merge_match_stats_payload(
    fx: dict[str, Any],
    api_stats: dict[str, Any] | None,
    espn_stats: dict[str, Any] | None,
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    """API-Football'un sağlam verileriyle ESPN'in tamamladığı verileri tek JSON'da birleştirir."""
    home_team = str(fx.get("home_team") or "").strip()
    away_team = str(fx.get("away_team") or "").strip()
    match_date = str(fx.get("date") or "")
    league_id = fx.get("league_id")
    league_name = str(fx.get("league_name") or (espn_stats or {}).get("league_name") or "").strip()

    fixture_src_raw = str(fx.get("fixture_source") or fx.get("data_source") or "api_football")
    fixture_src = "espn_live" if "espn" in fixture_src_raw and "api_football" not in fixture_src_raw else fixture_src_raw

    merged_stats: dict[str, Any] = {}
    field_sources: dict[str, str] = {"fixture": fixture_src}
    used_api_for_stats = False
    used_espn_for_stats = False

    espn_ok = isinstance(espn_stats, dict) and espn_stats.get("status") == "ok"
    api_dict = api_stats if isinstance(api_stats, dict) else {}

    for key in STAT_KEYS:
        api_val = api_dict.get(key)
        espn_val = espn_stats.get(key) if espn_ok and isinstance(espn_stats, dict) else None

        if _is_valid_stat_value(api_val):
            merged_stats[key] = api_val
            field_sources[key] = "api_football"
            used_api_for_stats = True
        elif _is_valid_stat_value(espn_val):
            merged_stats[key] = espn_val
            field_sources[key] = "espn_live"
            used_espn_for_stats = True
        else:
            merged_stats[key] = None
            field_sources[key] = "missing"

    # Birleşik data_source etiketini belirle (fikstür + istatistik kaynaklarını birleştir)
    sources_seen: set[str] = set()
    if "api_football" in fixture_src or used_api_for_stats:
        sources_seen.add("api_football")
    if "espn" in fixture_src or used_espn_for_stats:
        sources_seen.add("espn_live")

    if sources_seen == {"api_football", "espn_live"}:
        data_source = "api_football+espn_live"
    elif "api_football" in sources_seen:
        data_source = "api_football"
    elif "espn_live" in sources_seen:
        data_source = "espn_live"
    else:
        data_source = "none"

    if all(_is_valid_stat_value(merged_stats.get(k)) for k in REQUIRED_STAT_KEYS):
        stats_status = "ok"
    elif any(_is_valid_stat_value(merged_stats.get(k)) for k in STAT_KEYS):
        stats_status = "partial"
    else:
        stats_status = "insufficient_data"

    resolved_home = str((espn_stats or {}).get("home_team_resolved") or home_team).strip() if espn_ok else home_team
    resolved_away = str((espn_stats or {}).get("away_team_resolved") or away_team).strip() if espn_ok else away_team
    canonical_match_id = compute_canonical_match_id(match_date, resolved_home, resolved_away)

    return {
        "canonical_match_id": canonical_match_id,
        "match_name": f"{resolved_home} vs {resolved_away}",
        "date": match_date,
        "league_id": league_id,
        "league_name": league_name,
        "country": fx.get("country"),
        "referee": fx.get("referee"),
        "season": fx.get("season"),
        "home_team": resolved_home,
        "away_team": resolved_away,
        "stats_status": stats_status,
        "data_source": data_source,
        "espn_detail_source": (espn_stats or {}).get("data_source") if espn_ok else None,
        "fallback_used": used_espn_for_stats or ("espn" in fixture_src),
        "fallback_reason": fallback_reason if (used_espn_for_stats or stats_status != "ok") else None,
        "field_sources": field_sources,
        "stats": merged_stats,
    }


def fetch_and_merge_match_stats(
    fx: dict[str, Any],
    recent_count: int = DEFAULT_RECENT_COUNT,
) -> dict[str, Any]:
    """Tek bir maç için önce API-Football'u dener; `stats_status != 'ok'` ise anında ESPN'e düşer."""
    home_team = str(fx.get("home_team") or "").strip()
    away_team = str(fx.get("away_team") or "").strip()
    league_id = fx.get("league_id")
    match_date = str(fx.get("date") or "")

    # Fikstür yalnızca ESPN'den geldiyse team_id'ler ESPN ID'sidir; API-Football'da yanlış takım eşleşmesini önle
    fx_source = str(fx.get("fixture_source") or fx.get("data_source") or "api_football")
    is_espn_only_fixture = "espn" in fx_source and "api_football" not in fx_source
    api_home_id = None if is_espn_only_fixture else fx.get("home_team_id")
    api_away_id = None if is_espn_only_fixture else fx.get("away_team_id")

    api_stats: dict[str, Any] | None = None
    api_err: str | None = None
    try:
        api_stats = get_api_football_stats(
            league_id=int(league_id) if league_id is not None else None,
            home_team_id=int(api_home_id) if api_home_id is not None else None,
            away_team_id=int(api_away_id) if api_away_id is not None else None,
            season=fx.get("season"),
            recent_count=recent_count,
        )
    except Exception as exc:
        api_err = f"API-Football istatistik istisnası: {exc}"
        logger.warning("%s (%s vs %s); ESPN yedeğine geçiliyor.", api_err, home_team, away_team)

    api_status = str((api_stats or {}).get("stats_status") or "error")
    api_plan_restricted = bool((api_stats or {}).get("plan_restricted", False))
    fallback_reason = api_err or (api_stats or {}).get("error")

    espn_stats: dict[str, Any] | None = None
    if api_stats is None or api_status != "ok" or api_plan_restricted:
        logger.info(
            "Smart Fallback tetiklendi (%s vs %s | api_status=%s, neden=%s) -> get_espn_match_stats",
            home_team,
            away_team,
            api_status,
            fallback_reason or "eksik/boş veri",
        )
        if league_id is not None and home_team and away_team:
            try:
                espn_stats = get_espn_match_stats(
                    league_id=int(league_id),
                    home_team_name=home_team,
                    away_team_name=away_team,
                    match_date=match_date or None,
                    recent_count=recent_count,
                )
                if (espn_stats or {}).get("status") != "ok":
                    logger.warning(
                        "ESPN yedek istatistiği başarısız (%s vs %s): %s",
                        home_team,
                        away_team,
                        (espn_stats or {}).get("error"),
                    )
            except Exception as exc:
                logger.warning("ESPN istatistik istisnası (%s vs %s): %s", home_team, away_team, exc)
                espn_stats = {"status": "error", "error": str(exc)}

    return merge_match_stats_payload(
        fx=fx,
        api_stats=api_stats,
        espn_stats=espn_stats,
        fallback_reason=fallback_reason,
    )


def collect_match_raw_text(
    home_team: str,
    away_team: str,
    league_name: str = "",
    match_date: str = "",
    max_results: int = DEFAULT_MAX_RESULTS_PER_MATCH,
) -> tuple[str, int]:
    """DuckDuckGo'dan maç önü özetlerini (snippet) çekip tek ham metinde birleştirir.

    Returns:
        `(birleştirilmiş_ham_metin, bulunan_sonuç_sayısı)` demeti.
    """
    query = build_search_query(home_team, away_team)
    search_res = duckduckgo_search(query=query, max_results=max_results)
    if search_res.get("status") != "ok":
        logger.warning(
            "DuckDuckGo araması başarısız (%s vs %s): %s",
            home_team,
            away_team,
            search_res.get("error"),
        )
        return "", 0

    results = search_res.get("results") or []
    snippets: list[str] = []
    for idx, item in enumerate(results, start=1):
        title = str(item.get("title") or "").strip()
        body = str(item.get("body") or "").strip()
        if not title and not body:
            continue
        snippets.append(f"[{idx}] {title}\n{body}".strip())

    if not snippets:
        return "", 0

    header = (
        f"Maç: {home_team} vs {away_team} | Lig: {league_name or 'Bilinmiyor'} | "
        f"Tarih: {(match_date or '')[:10]}\n"
        f"Arama Sorgusu: {query}\n\n"
    )
    return header + "\n\n".join(snippets), len(snippets)


def compose_combined_ingestion_text(
    merged_match: dict[str, Any],
    news_text: str,
) -> str:
    """Birleşik istatistik JSON verisi ile DuckDuckGo haber/ön izleme metnini tek ham metinde birleştirir."""
    stats_json = json.dumps(
        {
            "match_name": merged_match.get("match_name"),
            "league_name": merged_match.get("league_name"),
            "date": str(merged_match.get("date") or "")[:10],
            "referee": merged_match.get("referee"),
            "stats_status": merged_match.get("stats_status"),
            "data_source": merged_match.get("data_source"),
            "fallback_used": merged_match.get("fallback_used"),
            "fallback_reason": merged_match.get("fallback_reason"),
            "field_sources": merged_match.get("field_sources"),
            "stats": merged_match.get("stats"),
        },
        ensure_ascii=False,
        indent=2,
    )

    sections = [
        "[BİRLEŞİK MAÇ İSTATİSTİKLERİ VE VERİ KAYNAĞI (SMART FALLBACK JSON)]\n" + stats_json
    ]
    if news_text.strip():
        sections.append("[DUCKDUCKGO MAÇ ÖNÜ, SAKATLIK, TAKTİK VE HABER ÖZETLERİ]\n" + news_text.strip())
    else:
        sections.append(
            "[DUCKDUCKGO MAÇ ÖNÜ, SAKATLIK, TAKTİK VE HABER ÖZETLERİ]\n"
            "Arama sonuçlarında ek haber özeti bulunamadı."
        )
    return "\n\n".join(sections)


def _parse_league_ids(raw: str | None) -> list[int]:
    if not raw or not raw.strip():
        return sorted(LEAGUE_ID_TO_ESPN.keys())
    ids: list[int] = []
    for token in raw.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        try:
            ids.append(int(cleaned))
        except ValueError:
            logger.warning("Geçersiz lig ID atlandı: '%s'", cleaned)
    return sorted(set(ids)) or sorted(LEAGUE_ID_TO_ESPN.keys())


def run_auto_ingest_pipeline(
    date_from: str,
    date_to: str,
    league_ids: list[int] | None = None,
    *,
    max_matches: int | None = None,
    include_finished: bool = False,
    replace_existing: bool = True,
    dry_run: bool = False,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
    max_search_results: int = DEFAULT_MAX_RESULTS_PER_MATCH,
    recent_count: int = DEFAULT_RECENT_COUNT,
    splitter: SemanticSplitter | None = None,
    embedder: EmbeddingService | None = None,
    repository: MatchContextRepository | None = None,
) -> dict[str, Any]:
    """Akıllı Çift Kaynak (API-Football -> ESPN Fallback) + DuckDuckGo + pgvector RAG hattını çalıştırır.

    Args:
        date_from: Başlangıç tarihi (`YYYY-MM-DD`).
        date_to: Bitiş tarihi (`YYYY-MM-DD`).
        league_ids: Hedef lig ID listesi (boşsa tüm 13 hedef lig).
        max_matches: Opsiyonel maksimum işlenecek maç sayısı (kota koruması için).
        include_finished: `True` ise bitmiş (`FT`) maçları da işler.
        replace_existing: `True` ise aynı `(match_id, team)` için eski kayıtları günceller.
        dry_run: `True` ise fikstür + Smart Fallback istatistik merge + DuckDuckGo çalıştırır; DB/Gemini yazmaz.
        delay_seconds: Maçlar arası bekleme süresi (Gemini RPM koruması).
        max_search_results: Maç başına çekilecek DuckDuckGo sonuç sayısı.
        recent_count: Her takım için çekilecek son maç sayısı (varsayılan `10`).
        splitter: Opsiyonel `SemanticSplitter` (DI / test).
        embedder: Opsiyonel `EmbeddingService` (DI / test).
        repository: Opsiyonel `MatchContextRepository` (DI / test).

    Returns:
        Çalışma özetini, kaynak dağılımını ve birleşik maç kayıtlarını içeren JSON-serializable sözlük.
    """
    target_leagues = sorted(set(league_ids)) if league_ids else sorted(LEAGUE_ID_TO_ESPN.keys())
    logger.info(
        "Smart Fallback Auto-Ingestion başlatılıyor | Tarih: %s..%s | Lig sayısı: %d | dry_run=%s",
        date_from,
        date_to,
        len(target_leagues),
        dry_run,
    )

    fixtures_res = fetch_smart_fixtures(
        date_from=date_from,
        date_to=date_to,
        league_ids=target_leagues,
    )
    if fixtures_res.get("status") != "ok":
        err = str(fixtures_res.get("error") or "Fikstür alınamadı.")
        logger.error("Fikstür çekimi başarısız: %s", err)
        return {
            "status": "error",
            "error": err,
            "date_from": date_from,
            "date_to": date_to,
            "fixture_data_source": fixtures_res.get("fixture_data_source", "none"),
            "fallback_triggered": fixtures_res.get("fallback_triggered", False),
            "fixtures_found": 0,
            "matches_processed": 0,
            "chunks_inserted": 0,
            "results": [],
        }

    all_fixtures = fixtures_res.get("fixtures") or []
    filtered_fixtures = [
        f for f in all_fixtures if include_finished or f.get("status") != "FT"
    ]
    if max_matches is not None and max_matches > 0:
        filtered_fixtures = filtered_fixtures[:max_matches]

    logger.info(
        "Toplam %d fikstür bulundu (kaynak=%s); işlenecek maç sayısı: %d",
        len(all_fixtures),
        fixtures_res.get("fixture_data_source"),
        len(filtered_fixtures),
    )

    if not filtered_fixtures:
        return {
            "status": "ok",
            "date_from": date_from,
            "date_to": date_to,
            "fixture_data_source": fixtures_res.get("fixture_data_source"),
            "fallback_triggered": fixtures_res.get("fallback_triggered", False),
            "fixtures_found": len(all_fixtures),
            "matches_processed": 0,
            "chunks_inserted": 0,
            "results": [],
            "note": "Hedef tarih aralığında işlenecek maç bulunamadı.",
        }

    # Paylaşılan servis örnekleri: 404 model fallback'i tüm döngüde yalnızca 1 kez yaşanır
    shared_splitter = splitter
    shared_embedder = embedder
    shared_repo = repository
    if not dry_run:
        if shared_splitter is None:
            shared_splitter = SemanticSplitter()
        if shared_embedder is None:
            shared_embedder = EmbeddingService()
        if shared_repo is None:
            shared_repo = MatchContextRepository()

    match_reports: list[dict[str, Any]] = []
    total_chunks_inserted = 0
    succeeded_matches = 0
    failed_matches = 0

    for idx, fx in enumerate(filtered_fixtures, start=1):
        raw_home = str(fx.get("home_team") or "").strip()
        raw_away = str(fx.get("away_team") or "").strip()
        if not raw_home or not raw_away:
            logger.warning("Eksik takım adı olan fikstür atlandı: %s", fx)
            continue

        try:
            # 1–3. API-Football birincil -> sorun/kısıt/eksikte anında ESPN fallback -> Tek JSON Merge
            merged_match = fetch_and_merge_match_stats(fx, recent_count=recent_count)

            home_team = merged_match["home_team"]
            away_team = merged_match["away_team"]
            league_name = merged_match["league_name"]
            match_date = str(merged_match.get("date") or date_from)
            match_id = int(merged_match["canonical_match_id"])
            match_label = merged_match["match_name"]

            logger.info(
                "[%d/%d] İşleniyor: %s (%s) | match_id=%d | stats=%s | data_source=%s",
                idx,
                len(filtered_fixtures),
                match_label,
                league_name,
                match_id,
                merged_match["stats_status"],
                merged_match["data_source"],
            )

            # 4. DuckDuckGo Taraması (her tamamlanan maç için standart şablonla)
            news_text, snippet_count = collect_match_raw_text(
                home_team=home_team,
                away_team=away_team,
                league_name=league_name,
                match_date=match_date,
                max_results=max_search_results,
            )

            if merged_match["stats_status"] == "insufficient_data" and not news_text:
                logger.warning(
                    "'%s' için ne istatistik ne de arama özeti bulunamadı, atlanıyor.",
                    match_label,
                )
                match_reports.append(
                    {
                        "match_id": match_id,
                        "match_name": match_label,
                        "league_name": league_name,
                        "date": match_date[:10],
                        "status": "skipped_no_data",
                        "stats_status": merged_match["stats_status"],
                        "data_source": merged_match["data_source"],
                        "fallback_used": merged_match["fallback_used"],
                        "fallback_reason": merged_match["fallback_reason"],
                        "snippet_count": 0,
                        "merged_data": merged_match,
                        "team_ingestions": [],
                    }
                )
                continue

            # 5. Birleşik Ham Metin (İstatistikler JSON + DuckDuckGo Haberler) -> ingest_match_data
            combined_raw_text = compose_combined_ingestion_text(merged_match, news_text)

            if dry_run:
                succeeded_matches += 1
                match_reports.append(
                    {
                        "match_id": match_id,
                        "match_name": match_label,
                        "league_name": league_name,
                        "date": match_date[:10],
                        "status": "dry_run_ok",
                        "stats_status": merged_match["stats_status"],
                        "data_source": merged_match["data_source"],
                        "fallback_used": merged_match["fallback_used"],
                        "fallback_reason": merged_match["fallback_reason"],
                        "field_sources": merged_match["field_sources"],
                        "snippet_count": snippet_count,
                        "raw_text_chars": len(combined_raw_text),
                        "merged_data": merged_match,
                        "team_ingestions": [],
                    }
                )
                continue

            # `tools.yaml` sorgusu `WHERE match_id = $1 AND team = $2` kullandığı için
            # her iki takımın odaklanmış bağlamını aynı canonical match_id altında kaydederiz.
            team_results: list[dict[str, Any]] = []
            match_had_error = False
            for focus_team in (home_team, away_team):
                focused_text = (
                    f"[ODAK TAKIM: {focus_team}] Aşağıdaki birleşik istatistik ve maç önü "
                    f"haberlerinden yalnızca '{focus_team}' takımını ilgilendiren sakatlık, "
                    f"taktik ve motivasyon unsurlarını ayrıştır.\n\n{combined_raw_text}"
                )
                ing_res = ingest_match_data(
                    match_id=match_id,
                    team=focus_team,
                    raw_text=focused_text,
                    replace_existing=replace_existing,
                    splitter=shared_splitter,
                    embedder=shared_embedder,
                    repository=shared_repo,
                )
                team_results.append(ing_res)
                if ing_res.get("status") == "ok":
                    total_chunks_inserted += int(ing_res.get("inserted_count") or 0)
                else:
                    match_had_error = True
                    logger.error(
                        "Ingestion hatası (%s / %s): %s",
                        match_label,
                        focus_team,
                        ing_res.get("error"),
                    )

            if match_had_error:
                failed_matches += 1
                match_status = "partial_or_error"
            else:
                succeeded_matches += 1
                match_status = "ok"

            match_reports.append(
                {
                    "match_id": match_id,
                    "match_name": match_label,
                    "league_name": league_name,
                    "date": match_date[:10],
                    "status": match_status,
                    "stats_status": merged_match["stats_status"],
                    "data_source": merged_match["data_source"],
                    "fallback_used": merged_match["fallback_used"],
                    "fallback_reason": merged_match["fallback_reason"],
                    "field_sources": merged_match["field_sources"],
                    "snippet_count": snippet_count,
                    "merged_data": merged_match,
                    "team_ingestions": team_results,
                }
            )
        except Exception as exc:
            failed_matches += 1
            fallback_id = compute_canonical_match_id(str(fx.get("date") or date_from), raw_home, raw_away)
            logger.exception("Maç işlenirken beklenmeyen hata (%s vs %s): %s", raw_home, raw_away, exc)
            match_reports.append(
                {
                    "match_id": fallback_id,
                    "match_name": f"{raw_home} vs {raw_away}",
                    "league_name": str(fx.get("league_name") or ""),
                    "date": str(fx.get("date") or date_from)[:10],
                    "status": "error",
                    "error": str(exc),
                    "team_ingestions": [],
                }
            )

        if delay_seconds > 0 and idx < len(filtered_fixtures):
            time.sleep(delay_seconds)

    overall_status = (
        "error" if (failed_matches > 0 and succeeded_matches == 0) else "ok"
    )
    logger.info(
        "Smart Fallback Auto-Ingestion tamamlandı | status=%s | başarılı=%d | hatalı=%d | toplam_chunk=%d",
        overall_status,
        succeeded_matches,
        failed_matches,
        total_chunks_inserted,
    )
    return {
        "status": overall_status,
        "date_from": date_from,
        "date_to": date_to,
        "fixture_data_source": fixtures_res.get("fixture_data_source"),
        "fallback_triggered": fixtures_res.get("fallback_triggered", False),
        "fallback_reason": fixtures_res.get("fallback_reason"),
        "fixtures_found": len(all_fixtures),
        "matches_processed": len(match_reports),
        "succeeded_matches": succeeded_matches,
        "failed_matches": failed_matches,
        "chunks_inserted": total_chunks_inserted,
        "dry_run": dry_run,
        "results": match_reports,
    }


def _configure_logging(log_file: str | None, verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def _parse_args() -> argparse.Namespace:
    today_iso = date.today().isoformat()
    parser = argparse.ArgumentParser(
        description="Akıllı Çift Kaynak (API-Football -> ESPN Fallback) cron-uyumlu RAG ingestion betiği."
    )
    parser.add_argument(
        "--date-from",
        default=today_iso,
        help=f"Başlangıç tarihi YYYY-MM-DD (varsayılan: {today_iso}).",
    )
    parser.add_argument(
        "--date-to",
        default=None,
        help="Bitiş tarihi YYYY-MM-DD (verilmezse --date-from ile aynı gün kullanılır).",
    )
    parser.add_argument(
        "--days-ahead",
        type=int,
        default=0,
        help="--date-to verilmezse başlangıç tarihinden ileri kaç gün daha taranacağı (varsayılan: 0).",
    )
    parser.add_argument(
        "--leagues",
        default=None,
        help="Virgülle ayrılmış lig ID'leri (ör. 39,203,2,3). Boşsa tüm 13 hedef lig.",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="İşlenecek maksimum maç sayısı (opsiyonel kota sınırı).",
    )
    parser.add_argument(
        "--include-finished",
        action="store_true",
        help="Bitmiş (FT) maçları da pipeline'a dahil eder.",
    )
    parser.add_argument(
        "--no-replace",
        action="store_true",
        help="Mevcut (match_id, team) kayıtlarını silmeden üstüne ekler.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fikstür + Smart Fallback istatistik merge + DuckDuckGo çalıştırır; Gemini/PostgreSQL yazmaz.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY_SECONDS,
        help=f"Maçlar arası bekleme saniyesi (varsayılan: {DEFAULT_DELAY_SECONDS}).",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Cron çıktıları için opsiyonel log dosya yolu (ör. logs/auto_ingest.log).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="DEBUG düzeyinde ayrıntılı loglama açar.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    _configure_logging(args.log_file, args.verbose)

    resolved_from = args.date_from
    if args.date_to:
        resolved_to = args.date_to
    elif args.days_ahead > 0:
        resolved_to = (
            date.fromisoformat(resolved_from[:10]) + timedelta(days=args.days_ahead)
        ).isoformat()
    else:
        resolved_to = resolved_from

    summary = run_auto_ingest_pipeline(
        date_from=resolved_from,
        date_to=resolved_to,
        league_ids=_parse_league_ids(args.leagues),
        max_matches=args.max_matches,
        include_finished=args.include_finished,
        replace_existing=not args.no_replace,
        dry_run=args.dry_run,
        delay_seconds=args.delay,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary.get("status") != "ok":
        raise SystemExit(1)
