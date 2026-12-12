"""API-Football v3 istemcisi ve kota korumalı ADK FunctionTool fonksiyonları.

Ücretsiz planın günlük 100 istek limitini korumak için:
- Aynı gün içindeki tekrarlı istekler bellek içi günlük önbellekten (cache) döner.
- `get_team_standings_and_goals` tüm lig puan durumunu tek istekte çeker ve aynı
  ligdeki diğer takımlar için ek API isteği yapmaz.
- `get_candidate_fixtures` kısa tarih aralıklarında gün bazlı tek istek atıp
  hedef ligleri yerel olarak filtreler.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - python-dotenv opsiyonel fallback
    load_dotenv = None


# Top 10 Avrupa Ligi + Süper Lig + UEFA Kulüp Kupaları (API-Football v3 League ID'leri)
DEFAULT_TARGET_LEAGUES: dict[int, str] = {
    2: "UEFA Champions League",
    3: "UEFA Europa League",
    39: "Premier League",
    140: "La Liga",
    135: "Serie A",
    78: "Bundesliga",
    61: "Ligue 1",
    203: "Süper Lig",
    88: "Eredivisie",
    94: "Primeira Liga",
    144: "Jupiler Pro League",
    179: "Scottish Premiership",
    218: "Austrian Bundesliga",
}

DEFAULT_BASE_URL = "https://v3.football.api-sports.io"
REQUEST_TIMEOUT_SECONDS = 15

# Günlük bellek içi önbellekler (anahtar: (gün_iso, ...))
_FIXTURES_BY_DATE_CACHE: dict[tuple[str, str], list[dict[str, Any]]] = {}
_FIXTURES_BY_LEAGUE_CACHE: dict[tuple[str, int, str, str, int], list[dict[str, Any]]] = {}
_STANDINGS_CACHE: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
_RECENT_MATCHES_CACHE: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
# Günlük ücretsiz plan sezon/kota kısıtı önbelleği (aynı sezonda gereksiz istekleri önler)
_BLOCKED_SEASONS_CACHE: dict[tuple[str, int], str] = {}
# `fixture_agent` -> `quant_analyst_agent` arasında LLM kopyalama kaybını önleyen doğrulanmış maç deposu
_MATCH_STATS_BY_ID: dict[int, dict[str, Any]] = {}
_MATCH_STATS_BY_PAIR: dict[tuple[str, str], dict[str, Any]] = {}

_SESSION_REQUEST_COUNT = 0


def _load_env_file() -> None:
    """`.env` dosyalarını yükler (önce paket içi `goal_2_3_agent/.env`, sonra kök `.env`)."""
    candidates = (Path(__file__).resolve().parent / ".env", Path.cwd() / ".env")
    if load_dotenv is not None:
        for candidate in candidates:
            if candidate.is_file():
                load_dotenv(dotenv_path=candidate, override=False)
        return

    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
        except OSError:
            continue


def _today_key() -> str:
    """Günlük önbellek bölümü için ISO tarih anahtarı döndürür."""
    return date.today().isoformat()


def _infer_current_season(reference_date: str | None = None) -> int:
    """Avrupa futbol sezonu için yıl tahmin eder (Ağustos–Aralık -> aynı yıl, Ocak–Temmuz -> önceki yıl)."""
    if reference_date:
        try:
            dt = date.fromisoformat(reference_date[:10])
            return dt.year if dt.month >= 7 else dt.year - 1
        except ValueError:
            pass
    today = date.today()
    return today.year if today.month >= 7 else today.year - 1


def _get_api_config() -> tuple[str | None, str]:
    """`.env` yükleyerek API anahtarını ve base URL'yi döndürür."""
    _load_env_file()
    api_key = os.getenv("API_FOOTBALL_KEY", "").strip() or None
    base_url = os.getenv("API_FOOTBALL_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")
    return api_key, base_url


def _api_request(endpoint: str, params: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str | None]:
    """API-Football v3 endpoint'ine güvenli HTTP GET isteği atar."""
    global _SESSION_REQUEST_COUNT

    api_key, base_url = _get_api_config()
    if not api_key:
        return (
            None,
            "API_FOOTBALL_KEY bulunamadı. Lütfen proje kökündeki .env dosyasına API_FOOTBALL_KEY ekleyin.",
        )

    clean_params = {k: v for k, v in params.items() if v is not None}
    query_str = urlencode(clean_params)
    url = f"{base_url}/{endpoint.lstrip('/')}?{query_str}" if query_str else f"{base_url}/{endpoint.lstrip('/')}"

    headers = {
        "x-apisports-key": api_key,
        "Accept": "application/json",
    }
    req = Request(url, headers=headers, method="GET")

    try:
        with urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            raw_body = resp.read().decode("utf-8")
            _SESSION_REQUEST_COUNT += 1
            payload = json.loads(raw_body)
    except HTTPError as exc:
        return None, f"API-Football HTTP hatası ({exc.code}): {exc.reason}"
    except URLError as exc:
        return None, f"API-Football bağlantı hatası: {exc.reason}"
    except TimeoutError:
        return None, f"API-Football isteği zaman aşımına uğradı ({REQUEST_TIMEOUT_SECONDS} sn)."
    except json.JSONDecodeError as exc:
        return None, f"API-Football JSON ayrıştırma hatası: {exc}"
    except Exception as exc:  # pragma: no cover
        return None, f"Beklenmeyen API-Football hatası: {exc}"

    errors = payload.get("errors")
    if errors:
        return None, f"API-Football API hatası: {errors}"

    response_data = payload.get("response")
    if not isinstance(response_data, list):
        return None, "API-Football yanıtında beklenen 'response' listesi bulunamadı."

    return response_data, None


def _simplify_fixture(raw: dict[str, Any]) -> dict[str, Any]:
    """Ham API-Football fixture nesnesini ajanların kolay işleyeceği özete çevirir."""
    fixture_info = raw.get("fixture") or {}
    league_info = raw.get("league") or {}
    teams_info = raw.get("teams") or {}
    home = teams_info.get("home") or {}
    away = teams_info.get("away") or {}
    status_info = fixture_info.get("status") or {}

    return {
        "fixture_id": fixture_info.get("id"),
        "date": fixture_info.get("date"),
        "referee": fixture_info.get("referee"),
        "status": status_info.get("short"),
        "league_id": league_info.get("id"),
        "league_name": league_info.get("name"),
        "country": league_info.get("country"),
        "season": league_info.get("season"),
        "home_team_id": home.get("id"),
        "home_team": home.get("name"),
        "away_team_id": away.get("id"),
        "away_team": away.get("name"),
    }


def clear_api_cache() -> None:
    """Tüm günlük bellek içi API önbelleklerini temizler (test veya manuel yenileme için)."""
    _FIXTURES_BY_DATE_CACHE.clear()
    _FIXTURES_BY_LEAGUE_CACHE.clear()
    _STANDINGS_CACHE.clear()
    _RECENT_MATCHES_CACHE.clear()
    _BLOCKED_SEASONS_CACHE.clear()
    _MATCH_STATS_BY_ID.clear()
    _MATCH_STATS_BY_PAIR.clear()


def _is_plan_or_quota_error(err: str | None) -> bool:
    """Hata mesajının API-Football ücretsiz plan, anahtar veya kota kısıtı olup olmadığını kontrol eder."""
    if not err:
        return False
    low = err.lower()
    return any(
        token in low
        for token in (
            "free plans",
            "plan",
            "api_football_key",
            "request limit",
            "rate limit",
            "429",
        )
    )


def _register_verified_match_stats(match_summary: dict[str, Any]) -> None:
    """Doğrulanmış (`stats_status == 'ok'`) maç verilerini `evaluate_matches_batch` için belleğe kaydeder."""
    if match_summary.get("stats_status") != "ok":
        return
    from .espn_stats import canonical_team_key

    cid = match_summary.get("canonical_match_id")
    if cid is not None:
        _MATCH_STATS_BY_ID[int(cid)] = dict(match_summary)

    h_key = canonical_team_key(str(match_summary.get("home_team") or ""))
    a_key = canonical_team_key(str(match_summary.get("away_team") or ""))
    if h_key and a_key:
        _MATCH_STATS_BY_PAIR[(h_key, a_key)] = dict(match_summary)


def _teams_soft_match(query_key: str, cached_key: str) -> bool:
    """Kısaltmalı takım adlarını şehir-içi çarpışma yaratmadan eşleştirir (ör. 'man united' <-> 'manchester united')."""
    if query_key == cached_key or query_key in cached_key or cached_key in query_key:
        return True
    q_toks = query_key.split()
    c_toks = cached_key.split()
    if len(q_toks) == len(c_toks) and len(q_toks) >= 2:
        return all(
            qt == ct or ct.startswith(qt) or qt.startswith(ct)
            for qt, ct in zip(q_toks, c_toks)
        )
    return False


def lookup_cached_match_stats(
    canonical_match_id: int | None = None,
    match_name: str = "",
    home_team: str = "",
    away_team: str = "",
) -> dict[str, Any] | None:
    """`get_matches_stats_bundle` tarafından çekilmiş doğrulanmış maç verisini geri getirir.

    LLM çok sayıda maçı (8-10 maç) `evaluate_matches_batch` çağrısına kopyalarken
    `home_recent_total_goals` / `away_recent_total_goals` listelerini atlasa bile
    istikrar skorunun 0.0'a düşmesini önlemek için kullanılır.
    """
    if canonical_match_id is not None:
        found = _MATCH_STATS_BY_ID.get(int(canonical_match_id))
        if found:
            return found

    from .espn_stats import canonical_team_key

    h_raw, a_raw = home_team, away_team
    if not (h_raw and a_raw) and match_name:
        h_raw, a_raw = _split_match_teams({"match_name": match_name})

    h_key = canonical_team_key(h_raw)
    a_key = canonical_team_key(a_raw)
    if not (h_key and a_key):
        return None

    direct = _MATCH_STATS_BY_PAIR.get((h_key, a_key))
    if direct:
        return direct

    for (cached_h, cached_a), payload in _MATCH_STATS_BY_PAIR.items():
        if _teams_soft_match(h_key, cached_h) and _teams_soft_match(a_key, cached_a):
            return payload
    return None


def get_current_date() -> dict[str, Any]:
    """Sistemin güncel tarihini ve API-Football ücretsiz plan tarih penceresini döndürür.

    Kullanıcı 'bugün', 'yarın' veya 'bu hafta sonu' gibi göreceli tarih ifadeleri
    kullandığında doğru YYYY-MM-DD tarihlerini belirlemek için ilk olarak bu tool
    çağrılmalıdır.

    Returns:
        `today`, `yesterday`, `tomorrow`, `weekday`, `inferred_season` ve
        `free_plan_window` alanlarını içeren sözlük.
    """
    today = date.today()
    yesterday = today - timedelta(days=1)
    tomorrow = today + timedelta(days=1)
    return {
        "today": today.isoformat(),
        "yesterday": yesterday.isoformat(),
        "tomorrow": tomorrow.isoformat(),
        "weekday": today.strftime("%A"),
        "inferred_season": _infer_current_season(today.isoformat()),
        "free_plan_window": f"{yesterday.isoformat()} .. {tomorrow.isoformat()}",
    }


def get_api_football_fixtures(
    date_from: str,
    date_to: str,
    league_ids: list[int] | None = None,
    season: int | None = None,
) -> dict[str, Any]:
    """Yalnızca ana sağlayıcı API-Football üzerinden fikstür çeker (sessiz yedek kullanmaz).

    Smart Fallback hatlarında (`auto_ingest.py`) ana sağlayıcının hangi gün/ligde
    sağlam veri döndüğünü ve nerede ücretsiz plan kısıtına veya hataya düştüğünü
    şeffaf biçimde raporlar.

    Args:
        date_from: Başlangıç tarihi (`YYYY-MM-DD`).
        date_to: Bitiş tarihi (`YYYY-MM-DD`).
        league_ids: Hedef API-Football lig ID listesi.
        season: Opsiyonel sezon başlangıç yılı.

    Returns:
        `status` (`"ok"`, `"partial"` veya `"error"`), `data_source`, `fixtures`,
        `plan_restricted`, `errors`, `cache_hits`, `api_calls` alanlarını içeren sözlük.
    """
    try:
        start_dt = date.fromisoformat(date_from[:10])
        end_dt = date.fromisoformat(date_to[:10])
    except ValueError:
        return {
            "status": "error",
            "data_source": "api_football",
            "error": "Geçersiz tarih formatı. Lütfen 'YYYY-MM-DD' biçiminde girin.",
            "errors": ["Geçersiz tarih formatı."],
            "plan_restricted": False,
            "fixtures": [],
            "total_fixtures": 0,
        }

    if end_dt < start_dt:
        start_dt, end_dt = end_dt, start_dt

    target_leagues = sorted(set(league_ids)) if league_ids else sorted(DEFAULT_TARGET_LEAGUES.keys())
    target_league_set = set(target_leagues)
    resolved_season = season if season is not None else _infer_current_season(start_dt.isoformat())
    today = _today_key()

    num_days = (end_dt - start_dt).days + 1
    collected: list[dict[str, Any]] = []
    errors: list[str] = []
    failed_days: list[str] = []
    plan_restricted = False
    cache_hits = 0
    api_calls = 0

    if num_days <= len(target_leagues):
        for offset in range(num_days):
            day_str = (start_dt + timedelta(days=offset)).isoformat()
            cache_key = (today, day_str)
            if cache_key in _FIXTURES_BY_DATE_CACHE:
                raw_list = _FIXTURES_BY_DATE_CACHE[cache_key]
                cache_hits += 1
            else:
                raw_list, err = _api_request("fixtures", {"date": day_str})
                if err is not None or raw_list is None:
                    err_msg = err or f"API-Football {day_str} için boş yanıt döndürdü."
                    errors.append(f"{day_str}: {err_msg}")
                    failed_days.append(day_str)
                    if _is_plan_or_quota_error(err_msg):
                        plan_restricted = True
                        if "api_football_key" in err_msg.lower():
                            # Anahtar yoksa kalan günleri boşuna deneme
                            break
                    continue
                _FIXTURES_BY_DATE_CACHE[cache_key] = raw_list
                api_calls += 1

            for item in raw_list:
                league_id = (item.get("league") or {}).get("id")
                if league_id in target_league_set:
                    simplified = _simplify_fixture(item)
                    simplified["data_source"] = "api_football"
                    collected.append(simplified)
    else:
        for lid in target_leagues:
            cache_key_l = (today, lid, start_dt.isoformat(), end_dt.isoformat(), resolved_season)
            if cache_key_l in _FIXTURES_BY_LEAGUE_CACHE:
                raw_list = _FIXTURES_BY_LEAGUE_CACHE[cache_key_l]
                cache_hits += 1
            else:
                raw_list, err = _api_request(
                    "fixtures",
                    {
                        "league": lid,
                        "season": resolved_season,
                        "from": start_dt.isoformat(),
                        "to": end_dt.isoformat(),
                    },
                )
                if err is not None or raw_list is None:
                    err_msg = err or f"API-Football lig {lid} için boş yanıt döndürdü."
                    errors.append(f"league={lid}: {err_msg}")
                    if _is_plan_or_quota_error(err_msg):
                        plan_restricted = True
                        break
                    continue
                _FIXTURES_BY_LEAGUE_CACHE[cache_key_l] = raw_list
                api_calls += 1

            for item in raw_list:
                simplified = _simplify_fixture(item)
                simplified["data_source"] = "api_football"
                collected.append(simplified)

    collected.sort(key=lambda x: str(x.get("date") or ""))
    if errors and not collected:
        status = "error"
    elif errors:
        status = "partial"
    else:
        status = "ok"

    return {
        "status": status,
        "data_source": "api_football",
        "date_from": start_dt.isoformat(),
        "date_to": end_dt.isoformat(),
        "league_ids": target_leagues,
        "total_fixtures": len(collected),
        "fixtures": collected,
        "plan_restricted": plan_restricted,
        "failed_days": failed_days,
        "errors": errors,
        "error": errors[0] if errors else None,
        "cache_hits": cache_hits,
        "api_calls": api_calls,
        "session_requests_used": _SESSION_REQUEST_COUNT,
    }


def get_api_football_stats(
    league_id: int | None,
    home_team_id: int | None,
    away_team_id: int | None,
    season: int | None = None,
    recent_count: int = 10,
) -> dict[str, Any]:
    """Tek bir maç için yalnızca API-Football istatistiklerini alan bazlı şeffaf biçimde çeker.

    Bir alt çağrı (ör. puan durumu veya son maçlar) başarısız olsa dahi diğer
    sağlam dönen alanları korur ve `stats_status` değerini `"partial"`,
    `"plan_restricted"` veya `"error"` olarak işaretler; böylece üst katman
    (`auto_ingest.py`) eksik parçaları anında ESPN'den tamamlayıp birleştirebilir.

    Returns:
        `stats_status` (`"ok"`, `"partial"`, `"plan_restricted"`, `"error"`),
        `data_source`, `plan_restricted`, `errors`, `field_sources` ve çekilebilen
        sayısal istatistik alanlarını içeren sözlük.
    """
    resolved_season = season if season is not None else _infer_current_season()
    season_cache_key = (_today_key(), int(resolved_season))

    base_result: dict[str, Any] = {
        "stats_status": "error",
        "data_source": "api_football",
        "plan_restricted": False,
        "league_id": league_id,
        "season": resolved_season,
        "home_team_id": home_team_id,
        "away_team_id": away_team_id,
        "home_home_gf": None,
        "home_home_ga": None,
        "away_away_gf": None,
        "away_away_ga": None,
        "league_home_gf": None,
        "league_away_gf": None,
        "home_rest_days": None,
        "away_rest_days": None,
        "home_recent_total_goals": None,
        "away_recent_total_goals": None,
        "field_sources": {},
        "errors": [],
        "error": None,
    }

    if league_id is None or home_team_id is None or away_team_id is None:
        msg = "API-Football istatistik sorgusu için league_id / team_id eksik."
        base_result["errors"].append(msg)
        base_result["error"] = msg
        return base_result

    if season_cache_key in _BLOCKED_SEASONS_CACHE:
        msg = _BLOCKED_SEASONS_CACHE[season_cache_key]
        base_result["stats_status"] = "plan_restricted"
        base_result["plan_restricted"] = True
        base_result["errors"].append(msg)
        base_result["error"] = msg
        return base_result

    errors: list[str] = []
    plan_restricted = False
    field_sources: dict[str, str] = {}

    # 1. Ev sahibi puan durumu & gol ortalamaları
    home_st = get_team_standings_and_goals(int(league_id), int(home_team_id), resolved_season)
    if home_st.get("status") == "ok":
        base_result["home_home_gf"] = home_st.get("home_gf_avg")
        base_result["home_home_ga"] = home_st.get("home_ga_avg")
        base_result["league_home_gf"] = home_st.get("league_home_gf")
        base_result["league_away_gf"] = home_st.get("league_away_gf")
        field_sources["home_standings"] = "api_football"
        field_sources["league_averages"] = "api_football"
    else:
        err_msg = str(home_st.get("error") or "Ev sahibi puan durumu alınamadı.")
        errors.append(f"home_standings: {err_msg}")
        if _is_plan_or_quota_error(err_msg):
            plan_restricted = True
            _BLOCKED_SEASONS_CACHE[season_cache_key] = err_msg
            base_result["stats_status"] = "plan_restricted"
            base_result["plan_restricted"] = True
            base_result["errors"] = errors
            base_result["error"] = err_msg
            return base_result

    # 2. Deplasman puan durumu & gol ortalamaları
    away_st = get_team_standings_and_goals(int(league_id), int(away_team_id), resolved_season)
    if away_st.get("status") == "ok":
        base_result["away_away_gf"] = away_st.get("away_gf_avg")
        base_result["away_away_ga"] = away_st.get("away_ga_avg")
        if base_result["league_home_gf"] is None:
            base_result["league_home_gf"] = away_st.get("league_home_gf")
            base_result["league_away_gf"] = away_st.get("league_away_gf")
            field_sources["league_averages"] = "api_football"
        field_sources["away_standings"] = "api_football"
    else:
        err_msg = str(away_st.get("error") or "Deplasman puan durumu alınamadı.")
        errors.append(f"away_standings: {err_msg}")
        if _is_plan_or_quota_error(err_msg):
            plan_restricted = True

    # 3. Ev sahibi son N maç & dinlenme günü
    home_rec = get_recent_matches(int(home_team_id), count=recent_count)
    if home_rec.get("status") == "ok" and home_rec.get("recent_total_goals"):
        base_result["home_recent_total_goals"] = list(home_rec["recent_total_goals"])
        if home_rec.get("days_since_last_match") is not None:
            base_result["home_rest_days"] = int(home_rec["days_since_last_match"])
        field_sources["home_recent"] = "api_football"
    else:
        err_msg = str(home_rec.get("error") or "Ev sahibi son maçları boş döndü.")
        errors.append(f"home_recent: {err_msg}")
        if _is_plan_or_quota_error(err_msg):
            plan_restricted = True

    # 4. Deplasman son N maç & dinlenme günü
    away_rec = get_recent_matches(int(away_team_id), count=recent_count)
    if away_rec.get("status") == "ok" and away_rec.get("recent_total_goals"):
        base_result["away_recent_total_goals"] = list(away_rec["recent_total_goals"])
        if away_rec.get("days_since_last_match") is not None:
            base_result["away_rest_days"] = int(away_rec["days_since_last_match"])
        field_sources["away_recent"] = "api_football"
    else:
        err_msg = str(away_rec.get("error") or "Deplasman son maçları boş döndü.")
        errors.append(f"away_recent: {err_msg}")
        if _is_plan_or_quota_error(err_msg):
            plan_restricted = True

    required_groups = ("home_standings", "away_standings", "home_recent", "away_recent")
    if all(g in field_sources for g in required_groups):
        stats_status = "ok"
    elif field_sources:
        stats_status = "partial"
    elif plan_restricted:
        stats_status = "plan_restricted"
    else:
        stats_status = "error"

    base_result["stats_status"] = stats_status
    base_result["plan_restricted"] = plan_restricted
    base_result["field_sources"] = field_sources
    base_result["errors"] = errors
    base_result["error"] = errors[0] if errors else None
    return base_result


def get_candidate_fixtures(
    date_from: str,
    date_to: str,
    league_ids: list[int] | None = None,
    season: int | None = None,
) -> dict[str, Any]:
    """Belirtilen tarih aralığı ve hedef liglerdeki aday fikstürü kota dostu şekilde çeker.

    Günlük 100 istek kotasını korumak için tarih aralığındaki gün sayısı hedef lig
    sayısından az veya eşitse gün bazlı tek istek (`/fixtures?date=...`) atıp
    ligleri yerel olarak filtreler; aksi halde lig bazlı aralık sorgusu kullanır.

    Args:
        date_from: Başlangıç tarihi (`YYYY-MM-DD`).
        date_to: Bitiş tarihi (`YYYY-MM-DD`).
        league_ids: Hedef API-Football lig ID listesi. Boş bırakılırsa Top 10 Avrupa
            Ligi + Süper Lig varsayılan listesi kullanılır.
        season: Opsiyonel sezon başlangıç yılı (ör. 2025). Verilmezse tarihten tahmin edilir.

    Returns:
        `status`, `fixtures` listesi, `total_fixtures`, `cache_hits`, `api_calls` ve
        hata varsa `error` alanını içeren sözlük.
    """
    try:
        start_dt = date.fromisoformat(date_from[:10])
        end_dt = date.fromisoformat(date_to[:10])
    except ValueError:
        return {
            "status": "error",
            "error": "Geçersiz tarih formatı. Lütfen 'YYYY-MM-DD' biçiminde girin.",
            "fixtures": [],
        }

    if end_dt < start_dt:
        start_dt, end_dt = end_dt, start_dt

    target_leagues = sorted(set(league_ids)) if league_ids else sorted(DEFAULT_TARGET_LEAGUES.keys())
    target_league_set = set(target_leagues)
    resolved_season = season if season is not None else _infer_current_season(start_dt.isoformat())
    today = _today_key()

    num_days = (end_dt - start_dt).days + 1
    collected: list[dict[str, Any]] = []
    cache_hits = 0
    api_calls = 0

    # Kota optimizasyonu: gün sayısı lig sayısından az/eşitse gün bazlı sorgula
    if num_days <= len(target_leagues):
        for offset in range(num_days):
            day_str = (start_dt + timedelta(days=offset)).isoformat()
            cache_key = (today, day_str)
            if cache_key in _FIXTURES_BY_DATE_CACHE:
                raw_list = _FIXTURES_BY_DATE_CACHE[cache_key]
                cache_hits += 1
            else:
                raw_list, err = _api_request("fixtures", {"date": day_str})
                if err is not None or raw_list is None:
                    # API-Football ücretsiz plan tarih kısıtında otomatik canlı ESPN fikstür yedeği
                    if err and ("Free plans" in err or "plan" in err.lower() or "API_FOOTBALL_KEY" in err):
                        from .espn_stats import get_espn_fixtures

                        espn_res = get_espn_fixtures(
                            start_dt.isoformat(), end_dt.isoformat(), target_leagues
                        )
                        if espn_res.get("status") == "ok":
                            espn_res["fallback_from_api_football"] = err
                            return espn_res
                    return {
                        "status": "error",
                        "error": err,
                        "fixtures": collected,
                        "cache_hits": cache_hits,
                        "api_calls": api_calls,
                    }
                _FIXTURES_BY_DATE_CACHE[cache_key] = raw_list
                api_calls += 1

            for item in raw_list:
                league_id = (item.get("league") or {}).get("id")
                if league_id in target_league_set:
                    collected.append(_simplify_fixture(item))
    else:
        for lid in target_leagues:
            cache_key_l = (today, lid, start_dt.isoformat(), end_dt.isoformat(), resolved_season)
            if cache_key_l in _FIXTURES_BY_LEAGUE_CACHE:
                raw_list = _FIXTURES_BY_LEAGUE_CACHE[cache_key_l]
                cache_hits += 1
            else:
                raw_list, err = _api_request(
                    "fixtures",
                    {
                        "league": lid,
                        "season": resolved_season,
                        "from": start_dt.isoformat(),
                        "to": end_dt.isoformat(),
                    },
                )
                if err is not None or raw_list is None:
                    return {
                        "status": "error",
                        "error": err,
                        "fixtures": collected,
                        "cache_hits": cache_hits,
                        "api_calls": api_calls,
                    }
                _FIXTURES_BY_LEAGUE_CACHE[cache_key_l] = raw_list
                api_calls += 1

            for item in raw_list:
                collected.append(_simplify_fixture(item))

    collected.sort(key=lambda x: str(x.get("date") or ""))
    return {
        "status": "ok",
        "date_from": start_dt.isoformat(),
        "date_to": end_dt.isoformat(),
        "league_ids": target_leagues,
        "total_fixtures": len(collected),
        "fixtures": collected,
        "cache_hits": cache_hits,
        "api_calls": api_calls,
        "session_requests_used": _SESSION_REQUEST_COUNT,
    }


def get_team_standings_and_goals(
    league_id: int,
    team_id: int,
    season: int | None = None,
) -> dict[str, Any]:
    """Takımın iç/dış saha gol ortalamalarını ve lig gol ortalamalarını döndürür.

    Aynı gün içinde aynı lig ve sezon için puan durumu tablosunu yalnızca bir kez
    çeker ve önbelleğe alır; aynı ligdeki diğer takımların sorguları ek API kotası
    harcamaz.

    Args:
        league_id: API-Football lig ID'si (ör. Premier League için 39, Süper Lig için 203).
        team_id: API-Football takım ID'si.
        season: Opsiyonel sezon başlangıç yılı. Verilmezse güncel sezon tahmin edilir.

    Returns:
        Takımın iç/dış saha attığı ve yediği gol ortalamaları (`home_gf_avg`,
        `home_ga_avg`, `away_gf_avg`, `away_ga_avg`), lig ortalamaları
        (`league_home_gf`, `league_away_gf`), sıralama ve önbellek bilgisini içeren sözlük.
    """
    resolved_season = season if season is not None else _infer_current_season()
    cache_key = (_today_key(), int(league_id), int(resolved_season))
    cache_hit = False

    if cache_key in _STANDINGS_CACHE:
        standings_rows = _STANDINGS_CACHE[cache_key]
        cache_hit = True
    else:
        raw_resp, err = _api_request(
            "standings",
            {"league": int(league_id), "season": int(resolved_season)},
        )
        if err is not None or raw_resp is None:
            return {
                "status": "error",
                "error": err,
                "league_id": league_id,
                "team_id": team_id,
            }

        standings_rows = []
        if raw_resp:
            league_block = raw_resp[0].get("league") or {}
            nested_standings = league_block.get("standings") or []
            if nested_standings and isinstance(nested_standings[0], list):
                standings_rows = nested_standings[0]
            elif isinstance(nested_standings, list):
                standings_rows = nested_standings

        _STANDINGS_CACHE[cache_key] = standings_rows

    if not standings_rows:
        return {
            "status": "error",
            "error": f"Lig {league_id} (sezon {resolved_season}) için puan durumu verisi bulunamadı.",
            "league_id": league_id,
            "team_id": team_id,
            "cache_hit": cache_hit,
        }

    total_league_home_played = 0
    total_league_home_gf = 0
    total_league_away_played = 0
    total_league_away_gf = 0
    target_row: dict[str, Any] | None = None

    for row in standings_rows:
        home_stats = row.get("home") or {}
        away_stats = row.get("away") or {}
        home_goals = home_stats.get("goals") or {}
        away_goals = away_stats.get("goals") or {}

        total_league_home_played += int(home_stats.get("played") or 0)
        total_league_home_gf += int(home_goals.get("for") or 0)
        total_league_away_played += int(away_stats.get("played") or 0)
        total_league_away_gf += int(away_goals.get("for") or 0)

        row_team = row.get("team") or {}
        if row_team.get("id") == int(team_id):
            target_row = row

    league_home_gf = (
        total_league_home_gf / total_league_home_played
        if total_league_home_played > 0
        else 1.50
    )
    league_away_gf = (
        total_league_away_gf / total_league_away_played
        if total_league_away_played > 0
        else 1.15
    )

    if target_row is None:
        return {
            "status": "error",
            "error": f"Takım {team_id}, lig {league_id} puan durumunda bulunamadı.",
            "league_id": league_id,
            "team_id": team_id,
            "league_home_gf": round(league_home_gf, 4),
            "league_away_gf": round(league_away_gf, 4),
            "cache_hit": cache_hit,
        }

    home_stats = target_row.get("home") or {}
    away_stats = target_row.get("away") or {}
    home_played = int(home_stats.get("played") or 0)
    away_played = int(away_stats.get("played") or 0)
    home_goals = home_stats.get("goals") or {}
    away_goals = away_stats.get("goals") or {}

    home_gf_avg = (int(home_goals.get("for") or 0) / home_played) if home_played > 0 else league_home_gf
    home_ga_avg = (int(home_goals.get("against") or 0) / home_played) if home_played > 0 else league_away_gf
    away_gf_avg = (int(away_goals.get("for") or 0) / away_played) if away_played > 0 else league_away_gf
    away_ga_avg = (int(away_goals.get("against") or 0) / away_played) if away_played > 0 else league_home_gf

    return {
        "status": "ok",
        "league_id": int(league_id),
        "season": resolved_season,
        "team_id": int(team_id),
        "team_name": (target_row.get("team") or {}).get("name"),
        "rank": target_row.get("rank"),
        "points": target_row.get("points"),
        "form": target_row.get("form"),
        "home_played": home_played,
        "away_played": away_played,
        "home_gf_avg": round(home_gf_avg, 4),
        "home_ga_avg": round(home_ga_avg, 4),
        "away_gf_avg": round(away_gf_avg, 4),
        "away_ga_avg": round(away_ga_avg, 4),
        "league_home_gf": round(league_home_gf, 4),
        "league_away_gf": round(league_away_gf, 4),
        "cache_hit": cache_hit,
        "session_requests_used": _SESSION_REQUEST_COUNT,
    }


def get_recent_matches(team_id: int, count: int = 10) -> dict[str, Any]:
    """Takımın son N bitmiş maçındaki toplam gol sayılarını ve dinlenme ipucunu döndürür.

    Aynı gün içindeki tekrarlı sorgular bellek içi önbellekten karşılanır.

    Args:
        team_id: API-Football takım ID'si.
        count: Çekilecek son maç sayısı (varsayılan `10`, 1–20 arası sınırlandırılır).

    Returns:
        `recent_total_goals` (`list[int]`), `matches` özet listesi, `last_match_date`
        ve önbellek bilgisini içeren sözlük.
    """
    safe_count = max(1, min(20, int(count)))
    cache_key = (_today_key(), int(team_id), safe_count)
    cache_hit = False

    if cache_key in _RECENT_MATCHES_CACHE:
        raw_matches = _RECENT_MATCHES_CACHE[cache_key]
        cache_hit = True
    else:
        raw_matches, err = _api_request(
            "fixtures",
            {"team": int(team_id), "last": safe_count, "status": "FT"},
        )
        if err is not None or raw_matches is None:
            return {
                "status": "error",
                "error": err,
                "team_id": team_id,
                "recent_total_goals": [],
            }
        _RECENT_MATCHES_CACHE[cache_key] = raw_matches

    recent_total_goals: list[int] = []
    match_summaries: list[dict[str, Any]] = []
    latest_date: str | None = None

    for item in raw_matches:
        goals = item.get("goals") or {}
        home_g = goals.get("home")
        away_g = goals.get("away")
        if home_g is None or away_g is None:
            continue

        total_g = int(home_g) + int(away_g)
        recent_total_goals.append(total_g)

        fixture_info = item.get("fixture") or {}
        match_date = fixture_info.get("date")
        if match_date and (latest_date is None or str(match_date) > latest_date):
            latest_date = str(match_date)

        teams = item.get("teams") or {}
        match_summaries.append(
            {
                "date": match_date,
                "home_team": (teams.get("home") or {}).get("name"),
                "away_team": (teams.get("away") or {}).get("name"),
                "score": f"{home_g}-{away_g}",
                "total_goals": total_g,
            }
        )

    days_since_last_match: int | None = None
    if latest_date:
        try:
            last_dt = datetime.fromisoformat(latest_date.replace("Z", "+00:00")).date()
            days_since_last_match = max(0, (date.today() - last_dt).days)
        except ValueError:
            days_since_last_match = None

    return {
        "status": "ok",
        "team_id": int(team_id),
        "matches_found": len(recent_total_goals),
        "recent_total_goals": recent_total_goals,
        "last_match_date": latest_date,
        "days_since_last_match": days_since_last_match,
        "matches": match_summaries,
        "cache_hit": cache_hit,
        "session_requests_used": _SESSION_REQUEST_COUNT,
    }


def _split_match_teams(item: dict[str, Any]) -> tuple[str, str]:
    """Maç sözlüğünden (home_team, away_team) adlarını güvenle çıkarır."""
    home = str(item.get("home_team") or "").strip()
    away = str(item.get("away_team") or "").strip()
    if home and away:
        return home, away

    match_name = str(item.get("match_name") or item.get("league_name") or "").strip()
    for sep in (" vs ", " - ", " v "):
        if sep in match_name:
            parts = match_name.split(sep, 1)
            return home or parts[0].strip(), away or parts[1].strip()
    return home, away


def get_matches_stats_bundle(
    matches: list[dict[str, Any]],
    recent_count: int = 10,
) -> dict[str, Any]:
    """Ön elenen tüm aday maçların puan durumu ve son maç gol dizilerini tek çağrıda toplar.

    Önce API-Football'u dener; API-Football ücretsiz plan sezon/kota kısıtına takılırsa
    otomatik olarak canlı ESPN 2026 sezon istatistiklerine (puan durumu + her iki
    takımın gerçek iç/dış saha gol ortalamaları + son 10 maç golleri + dinlenme günü)
    geçer. Böylece hiçbir maç için uydurma veri gerekmez.

    Args:
        matches: Aday maç listesi (en fazla 10 maç). Her eleman şu anahtarları içermelidir:
            `league_id` (int), `home_team` (str), `away_team` (str), `home_team_id` (int),
            `away_team_id` (int), opsiyonel `match_name` (str), `date` (str),
            `referee` (str), `season` (int).
        recent_count: Her takım için çekilecek son maç sayısı (varsayılan `10`).

    Returns:
        `status`, `web_fallback_required`, `fallback_reason`, `matches` detay listesi
        ve `session_requests_used` alanlarını içeren sözlük.
    """
    from .espn_stats import compute_canonical_match_id, get_espn_match_stats

    shortlist = (matches or [])[:10]
    bundled: list[dict[str, Any]] = []
    api_football_blocked = False
    api_football_block_reason: str | None = None
    any_missing_stats = False

    for item in shortlist:
        league_id = item.get("league_id")
        home_id = item.get("home_team_id")
        away_id = item.get("away_team_id")
        season = item.get("season")
        home_name, away_name = _split_match_teams(item)
        match_date = item.get("date")
        canonical_match_id = (
            compute_canonical_match_id(str(match_date or ""), home_name, away_name)
            if (home_name and away_name)
            else None
        )

        match_summary: dict[str, Any] = {
            "match_name": item.get("match_name")
            or (f"{home_name} vs {away_name}" if home_name and away_name else f"{home_id} vs {away_id}"),
            "canonical_match_id": canonical_match_id,
            "league_id": league_id,
            "date": match_date,
            "referee": item.get("referee"),
            "home_team_id": home_id,
            "away_team_id": away_id,
            "home_team": home_name,
            "away_team": away_name,
        }

        if league_id is None:
            match_summary["stats_status"] = "insufficient_data"
            match_summary["error"] = "league_id eksik."
            any_missing_stats = True
            bundled.append(match_summary)
            continue

        # 1. Öncelik: API-Football (eğer plan kısıtına takılmadıysa ve team_id'ler varsa)
        filled_from_api_football = False
        if not api_football_blocked and home_id is not None and away_id is not None:
            home_st = get_team_standings_and_goals(int(league_id), int(home_id), season)
            if home_st.get("status") != "ok":
                err_msg = str(home_st.get("error") or "")
                if "Free plans" in err_msg or "plan" in err_msg.lower() or "limit" in err_msg.lower():
                    api_football_blocked = True
                    api_football_block_reason = err_msg
            else:
                away_st = get_team_standings_and_goals(int(league_id), int(away_id), season)
                home_rec = get_recent_matches(int(home_id), count=recent_count)
                away_rec = get_recent_matches(int(away_id), count=recent_count)
                if (
                    away_st.get("status") == "ok"
                    and home_rec.get("status") == "ok"
                    and away_rec.get("status") == "ok"
                ):
                    match_summary.update(
                        {
                            "stats_status": "ok",
                            "data_source": "api_football",
                            "home_home_gf": home_st["home_gf_avg"],
                            "home_home_ga": home_st["home_ga_avg"],
                            "away_away_gf": away_st["away_gf_avg"],
                            "away_away_ga": away_st["away_ga_avg"],
                            "league_home_gf": home_st["league_home_gf"],
                            "league_away_gf": home_st["league_away_gf"],
                            "home_rest_days": home_rec.get("days_since_last_match") or 5,
                            "away_rest_days": away_rec.get("days_since_last_match") or 5,
                            "home_recent_total_goals": home_rec["recent_total_goals"],
                            "away_recent_total_goals": away_rec["recent_total_goals"],
                        }
                    )
                    filled_from_api_football = True

        # 2. Öncelik: Canlı ESPN 2026 sezon istatistikleri (ücretsiz, anahtarsız, gerçek veri)
        if not filled_from_api_football:
            espn_stats = (
                get_espn_match_stats(
                    league_id=int(league_id),
                    home_team_name=home_name,
                    away_team_name=away_name,
                    match_date=str(match_date) if match_date else None,
                    recent_count=recent_count,
                )
                if (home_name and away_name)
                else {"status": "error", "error": "Takım adları (home_team/away_team) eksik."}
            )
            if espn_stats.get("status") == "ok":
                resolved_home = str(espn_stats.get("home_team_resolved") or home_name).strip()
                resolved_away = str(espn_stats.get("away_team_resolved") or away_name).strip()
                resolved_canonical_id = (
                    compute_canonical_match_id(str(match_date or ""), resolved_home, resolved_away)
                    if (resolved_home and resolved_away)
                    else canonical_match_id
                )
                match_summary.update(
                    {
                        "stats_status": "ok",
                        "data_source": espn_stats["data_source"],
                        "league_name": espn_stats["league_name"],
                        "home_team": resolved_home,
                        "away_team": resolved_away,
                        "canonical_match_id": resolved_canonical_id,
                        "home_home_gf": espn_stats["home_home_gf"],
                        "home_home_ga": espn_stats["home_home_ga"],
                        "away_away_gf": espn_stats["away_away_gf"],
                        "away_away_ga": espn_stats["away_away_ga"],
                        "league_home_gf": espn_stats["league_home_gf"],
                        "league_away_gf": espn_stats["league_away_gf"],
                        "home_rest_days": espn_stats["home_rest_days"],
                        "away_rest_days": espn_stats["away_rest_days"],
                        "home_recent_total_goals": espn_stats["home_recent_total_goals"],
                        "away_recent_total_goals": espn_stats["away_recent_total_goals"],
                    }
                )
            else:
                any_missing_stats = True
                match_summary["stats_status"] = "insufficient_data"
                match_summary["error"] = espn_stats.get("error") or api_football_block_reason

        _register_verified_match_stats(match_summary)
        bundled.append(match_summary)

    return {
        "status": "partial" if any_missing_stats else "ok",
        "web_fallback_required": any_missing_stats,
        "fallback_reason": api_football_block_reason,
        "matches_processed": len(bundled),
        "matches": bundled,
        "session_requests_used": _SESSION_REQUEST_COUNT,
    }
