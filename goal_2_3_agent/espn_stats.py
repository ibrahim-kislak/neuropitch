"""ESPN herkese açık JSON futbol API istemcisi (ücretsiz, anahtarsız, 2026+ canlı veri).

API-Football ücretsiz planı 2026 sezonu istatistiklerini veya ±1 gün dışındaki
tarihleri kısıtladığında otomatik olarak devreye girerek Top 10 Avrupa Ligi,
Süper Lig, UCL ve UEL için %100 gerçek ve eksiksiz veri sağlar:
- Güncel fikstür (`/scoreboard`)
- Güncel lig puan durumu ve lig gol ortalamaları (`/standings`)
- Takım bazlı gerçek iç/dış saha gol ortalamaları, son N maç toplam gol dizisi
  ve son maç tarihinden kesin dinlenme günleri (`/teams/{id}/schedule`)
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import date
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .tools import _resolve_league_reference

ESPN_BASE_URL = "https://site.api.espn.com"
ESPN_TIMEOUT_SECONDS = 12
ESPN_USER_AGENT = "Mozilla/5.0 (compatible; NeuroPitch-Agent/1.0)"

# API-Football League ID -> (ESPN slug, lig adı)
LEAGUE_ID_TO_ESPN: dict[int, tuple[str, str]] = {
    2: ("uefa.champions", "UEFA Champions League"),
    3: ("uefa.europa", "UEFA Europa League"),
    39: ("eng.1", "Premier League"),
    140: ("esp.1", "La Liga"),
    135: ("ita.1", "Serie A"),
    78: ("ger.1", "Bundesliga"),
    61: ("fra.1", "Ligue 1"),
    203: ("tur.1", "Süper Lig"),
    88: ("ned.1", "Eredivisie"),
    94: ("por.1", "Primeira Liga"),
    144: ("bel.1", "Jupiler Pro League"),
    179: ("sco.1", "Scottish Premiership"),
    218: ("aut.1", "Austrian Bundesliga"),
}

# Günlük bellek içi önbellekler
_ESPN_STANDINGS_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_ESPN_SCHEDULE_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}
_ESPN_SCOREBOARD_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}

_TEAM_STOPWORDS = frozenset(
    {
        "fc",
        "fk",
        "sk",
        "sfk",
        "as",
        "sc",
        "ac",
        "cf",
        "afc",
        "city",
        "united",
        "town",
        "athletic",
        "club",
        "sporting",
        "real",
        "rc",
        "cd",
        "ud",
        "sv",
        "vfb",
        "tsg",
        "rb",
        "bsc",
        "spor",
        "kulubu",
    }
)


def clear_espn_cache() -> None:
    """Tüm günlük ESPN önbelleklerini temizler."""
    _ESPN_STANDINGS_CACHE.clear()
    _ESPN_SCHEDULE_CACHE.clear()
    _ESPN_SCOREBOARD_CACHE.clear()


def _today_key() -> str:
    return date.today().isoformat()


def _espn_get(path: str) -> tuple[dict[str, Any] | None, str | None]:
    url = f"{ESPN_BASE_URL}/{path.lstrip('/')}"
    req = Request(url, headers={"User-Agent": ESPN_USER_AGENT, "Accept": "application/json"})
    try:
        with urlopen(req, timeout=ESPN_TIMEOUT_SECONDS) as resp:
            return json.loads(resp.read().decode("utf-8")), None
    except HTTPError as exc:
        return None, f"ESPN HTTP hatası ({exc.code}): {exc.reason}"
    except URLError as exc:
        return None, f"ESPN bağlantı hatası: {exc.reason}"
    except TimeoutError:
        return None, f"ESPN zaman aşımı ({ESPN_TIMEOUT_SECONDS} sn)."
    except json.JSONDecodeError as exc:
        return None, f"ESPN JSON hatası: {exc}"
    except Exception as exc:  # pragma: no cover
        return None, f"Beklenmeyen ESPN hatası: {exc}"


def _normalize_team_name(name: str) -> str:
    """Türkçe/Avrupa aksanlarını sadeleştirip küçük harf ASCII biçimine çevirir."""
    text = (name or "").strip().lower()
    # Türkçe özel karakter eşlemesi (özellikle ı -> i)
    tr_map = str.maketrans({"ı": "i", "ğ": "g", "ü": "u", "ş": "s", "ö": "o", "ç": "c"})
    text = text.translate(tr_map)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Yalnızca yasal kulüp ekleri (united/city/town/real gibi şehir içi ayırt ediciler KORUNUR)
_CLUB_SUFFIX_STOPWORDS = frozenset(
    {
        "fc",
        "fk",
        "sk",
        "sfk",
        "as",
        "sc",
        "ac",
        "cf",
        "afc",
        "rc",
        "cd",
        "ud",
        "sv",
        "vfb",
        "tsg",
        "rb",
        "bsc",
        "fsv",
        "spor",
        "kulubu",
        "s",
        "k",
    }
)


def canonical_team_key(name: str) -> str:
    """RAG `team` eşlemesi ve `match_id` hash'i için tutarlı kanonik takım anahtarı üretir.

    Aksan/Türkçe karakterleri sadeleştirir ve yalnızca `fc/fk/sk/sfk/s.k.` gibi kulüp
    eklerini çıkarır; `united`, `city`, `town`, `real` gibi ayırt edicileri korur
    (ör. 'Manchester United' != 'Manchester City', 'Amed SFK' == 'Amed').
    """
    norm = _normalize_team_name(name)
    if not norm:
        return ""
    tokens = [tok for tok in norm.split() if tok not in _CLUB_SUFFIX_STOPWORDS]
    return " ".join(tokens) if tokens else norm


def compute_canonical_match_id(
    match_date: str,
    home_team: str,
    away_team: str,
) -> int:
    """Tarih ve kanonik takım adlarından PostgreSQL INTEGER uyumlu 31-bit `match_id` üretir."""
    day_iso = (match_date or "").strip()[:10]
    norm_home = canonical_team_key(home_team)
    norm_away = canonical_team_key(away_team)
    digest = hashlib.sha256(f"{day_iso}|{norm_home}|{norm_away}".encode("utf-8")).digest()
    raw_int = int.from_bytes(digest[:4], byteorder="big") & 0x7FFFFFFF
    return raw_int if raw_int > 0 else 1


def _match_espn_team_entry(
    target_name: str,
    entries: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """API-Football takım adını ESPN puan durumu tablosundaki takımla güvenli eşleştirir."""
    norm_target = _normalize_team_name(target_name)
    if not norm_target:
        return None

    target_tokens = set(norm_target.split())
    target_core = target_tokens - _TEAM_STOPWORDS or target_tokens

    best_entry: dict[str, Any] | None = None
    best_score = 0.0

    for entry in entries:
        team = entry.get("team") or {}
        candidates = [
            _normalize_team_name(str(team.get("displayName") or "")),
            _normalize_team_name(str(team.get("shortDisplayName") or "")),
            _normalize_team_name(str(team.get("name") or "")),
        ]
        for cand in candidates:
            if not cand:
                continue
            if cand == norm_target:
                return entry
            if norm_target in cand or cand in norm_target:
                score = 0.90
            else:
                cand_tokens = set(cand.split())
                cand_core = cand_tokens - _TEAM_STOPWORDS or cand_tokens
                overlap = len(target_core & cand_core)
                if overlap == 0:
                    continue
                score = overlap / max(len(target_core), len(cand_core))
            if score > best_score:
                best_score = score
                best_entry = entry

    return best_entry if best_score >= 0.5 else None


def _get_standings_entries(slug: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    cache_key = (_today_key(), slug)
    if cache_key in _ESPN_STANDINGS_CACHE:
        payload = _ESPN_STANDINGS_CACHE[cache_key]
    else:
        payload, err = _espn_get(f"apis/v2/sports/soccer/{slug}/standings")
        if err or not payload:
            return None, err or "ESPN puan durumu boş döndü."
        _ESPN_STANDINGS_CACHE[cache_key] = payload

    children = payload.get("children") or []
    entries: list[dict[str, Any]] = []
    for child in children:
        standings = child.get("standings") or {}
        entries.extend(standings.get("entries") or [])
    return entries, None


# Empirik Bayes (Prior Shrinkage) sabiti: dar örneklemde (ör. UCL 2 iç/2 dış maç)
# 0.0 GA veya 4.5 GF gibi uç sapmaları lig ortalamasına doğru dengeli biçimde çeker.
BAYES_PRIOR_MATCHES = 4.0
OPPOSITE_VENUE_WEIGHT = 0.35


def _get_team_schedule(slug: str, espn_team_id: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Takımın tüm resmi kulvarlardaki (`soccer/all`) bitmiş maç takvimini çeker; hata olursa lig slug'ına düşer.

    `soccer/all` kullanımı sayesinde UCL/UEL'deki 2 iç / 2 dış saha dar örneklem şişmesi
    önlenir (takımın 20-26 maçlık tüm sezon resmi performansı + Avrupa maçları görünür).
    """
    all_cache_key = (_today_key(), "all", str(espn_team_id))
    if all_cache_key in _ESPN_SCHEDULE_CACHE:
        all_payload = _ESPN_SCHEDULE_CACHE[all_cache_key]
    else:
        all_payload, _ = _espn_get(f"apis/site/v2/sports/soccer/all/teams/{espn_team_id}/schedule")
        if all_payload and all_payload.get("events"):
            _ESPN_SCHEDULE_CACHE[all_cache_key] = all_payload
        else:
            all_payload = None

    if all_payload and all_payload.get("events"):
        return list(all_payload.get("events") or []), None

    cache_key = (_today_key(), slug, str(espn_team_id))
    if cache_key in _ESPN_SCHEDULE_CACHE:
        payload = _ESPN_SCHEDULE_CACHE[cache_key]
    else:
        payload, err = _espn_get(f"apis/site/v2/sports/soccer/{slug}/teams/{espn_team_id}/schedule")
        if err or not payload:
            return None, err or "ESPN takım fikstürü boş döndü."
        _ESPN_SCHEDULE_CACHE[cache_key] = payload
    return list(payload.get("events") or []), None


def _extract_stat_value(entry: dict[str, Any], stat_name: str) -> float:
    for stat in entry.get("stats") or []:
        if stat.get("name") == stat_name:
            val = stat.get("value")
            if val is not None:
                return float(val)
    return 0.0


def _compute_league_averages_from_standings(
    entries: list[dict[str, Any]],
    league_name: str,
) -> tuple[float, float]:
    """ESPN puan durumundan gerçek maç başı toplam gol ortalamasını çıkarır ve ev/dep oranlar."""
    total_games = sum(_extract_stat_value(e, "gamesPlayed") for e in entries)
    total_goals = sum(_extract_stat_value(e, "pointsFor") for e in entries)
    ref_home, ref_away, _ = _resolve_league_reference(league_name)

    if total_games <= 0 or total_goals <= 0:
        return ref_home, ref_away

    # Her maç 2 takımın gamesPlayed toplamına 2 olarak yansır -> maç başı toplam gol = 2 * (total_goals / total_games)
    avg_goals_per_match = 2.0 * (total_goals / total_games)
    ref_total = ref_home + ref_away
    home_share = ref_home / ref_total if ref_total > 0 else 0.56
    return round(avg_goals_per_match * home_share, 4), round(avg_goals_per_match * (1.0 - home_share), 4)


def _analyze_team_schedule(
    events: list[dict[str, Any]],
    espn_team_id: str,
    side: str,
    upcoming_match_date: str | None,
    recent_count: int = 10,
    prior_gf: float | None = None,
    prior_ga: float | None = None,
    prior_weight: float = BAYES_PRIOR_MATCHES,
) -> dict[str, Any]:
    """Takımın bitmiş resmi sezon maçlarından Empirik Bayes dengeli iç/dış saha ortalamaları çıkarır."""
    finished: list[dict[str, Any]] = []
    seen_event_ids: set[str] = set()
    upcoming_iso = (upcoming_match_date or "")[:10]

    for ev in events:
        ev_id = str(ev.get("id") or "")
        if ev_id and ev_id in seen_event_ids:
            continue
        season_slug = str((ev.get("seasonType") or {}).get("name") or "").lower()
        league_slug = str(((ev.get("league") or {}).get("slug") or "")).lower()
        if "friendly" in season_slug or "friendly" in league_slug:
            continue

        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        status_type = (comp.get("status") or {}).get("type") or {}
        if not status_type.get("completed"):
            continue

        ev_date = str(ev.get("date") or "")[:10]
        if upcoming_iso and ev_date >= upcoming_iso:
            # Maç gününde bitmiş/devam eden veya gelecek kayıtları hariç tut (sızıntısız analiz)
            continue

        competitors = comp.get("competitors") or []
        if len(competitors) != 2:
            continue

        team_comp = None
        opp_comp = None
        for c in competitors:
            cid = str((c.get("team") or {}).get("id") or "")
            if cid == str(espn_team_id):
                team_comp = c
            else:
                opp_comp = c
        if not team_comp or not opp_comp:
            continue

        t_score_raw = (team_comp.get("score") or {}).get("value")
        o_score_raw = (opp_comp.get("score") or {}).get("value")
        if t_score_raw is None or o_score_raw is None:
            continue

        if ev_id:
            seen_event_ids.add(ev_id)

        t_goals = int(round(float(t_score_raw)))
        o_goals = int(round(float(o_score_raw)))
        home_away = str(team_comp.get("homeAway") or "").lower()

        finished.append(
            {
                "date": ev_date,
                "home_away": home_away,
                "gf": t_goals,
                "ga": o_goals,
                "total_goals": t_goals + o_goals,
                "score_str": f"{t_goals}-{o_goals}",
            }
        )

    # En yeniden en eskiye sırala
    finished.sort(key=lambda x: x["date"], reverse=True)

    side_matches = [m for m in finished if m["home_away"] == side]
    other_matches = [m for m in finished if m["home_away"] != side]

    if not finished:
        return {
            "total_finished": 0,
            "side_played": 0,
            "raw_side_gf_avg": None,
            "raw_side_ga_avg": None,
            "gf_avg": None,
            "ga_avg": None,
            "recent_total_goals": [],
            "last_match_date": None,
            "rest_days": 5,
        }

    n_side = len(side_matches)
    n_other = len(other_matches)
    sum_side_gf = sum(m["gf"] for m in side_matches)
    sum_side_ga = sum(m["ga"] for m in side_matches)
    sum_other_gf = sum(m["gf"] for m in other_matches)
    sum_other_ga = sum(m["ga"] for m in other_matches)

    raw_side_gf = (sum_side_gf / n_side) if n_side > 0 else (sum_other_gf / max(1, n_other))
    raw_side_ga = (sum_side_ga / n_side) if n_side > 0 else (sum_other_ga / max(1, n_other))

    # Empirik Bayes Shrinkage: saha maçları (1.0x) + ters saha genel form (0.35x, saha katsayılı) + lig prior (K=4.0 maç)
    resolved_prior_gf = float(prior_gf) if (prior_gf is not None and prior_gf > 0) else (1.55 if side == "home" else 1.22)
    resolved_prior_ga = float(prior_ga) if (prior_ga is not None and prior_ga > 0) else (1.22 if side == "home" else 1.55)
    k_prior = max(0.0, float(prior_weight))

    # Ters sahadaki gol üretimi saha avantajına göre ölçeklenir (evde daha çok atılır, deplasmanda daha çok yenir)
    gf_venue_scale = 1.14 if side == "home" else 0.88
    ga_venue_scale = 0.88 if side == "home" else 1.14

    denom = n_side + (OPPOSITE_VENUE_WEIGHT * n_other) + k_prior
    gf_avg = (
        sum_side_gf
        + (OPPOSITE_VENUE_WEIGHT * gf_venue_scale * sum_other_gf)
        + (k_prior * resolved_prior_gf)
    ) / denom
    ga_avg = (
        sum_side_ga
        + (OPPOSITE_VENUE_WEIGHT * ga_venue_scale * sum_other_ga)
        + (k_prior * resolved_prior_ga)
    ) / denom

    recent_slice = finished[: max(1, min(20, int(recent_count)))]
    recent_total_goals = [m["total_goals"] for m in recent_slice]
    last_match_date = finished[0]["date"] if finished else None

    rest_days = 5
    if last_match_date:
        try:
            ref_dt = date.fromisoformat(upcoming_iso) if upcoming_iso else date.today()
            last_dt = date.fromisoformat(last_match_date)
            rest_days = max(0, (ref_dt - last_dt).days)
        except ValueError:
            rest_days = 5

    return {
        "total_finished": len(finished),
        "side_played": n_side,
        "raw_side_gf_avg": round(raw_side_gf, 4),
        "raw_side_ga_avg": round(raw_side_ga, 4),
        "gf_avg": round(gf_avg, 4),
        "ga_avg": round(ga_avg, 4),
        "recent_total_goals": recent_total_goals,
        "last_match_date": last_match_date,
        "rest_days": rest_days,
    }


def get_espn_match_stats(
    league_id: int,
    home_team_name: str,
    away_team_name: str,
    match_date: str | None = None,
    recent_count: int = 10,
) -> dict[str, Any]:
    """Tek bir maç için ESPN'den %100 gerçek 2026 sezon istatistiklerini döndürür."""
    mapping = LEAGUE_ID_TO_ESPN.get(int(league_id))
    if not mapping:
        return {
            "status": "error",
            "error": f"Lig ID {league_id} için ESPN eşlemesi tanımlı değil.",
        }

    slug, league_name = mapping
    entries, err = _get_standings_entries(slug)
    if err or not entries:
        return {"status": "error", "error": err or "ESPN puan durumu alınamadı."}

    home_entry = _match_espn_team_entry(home_team_name, entries)
    away_entry = _match_espn_team_entry(away_team_name, entries)
    if not home_entry or not away_entry:
        missing = [
            name
            for name, found in ((home_team_name, home_entry), (away_team_name, away_entry))
            if not found
        ]
        return {
            "status": "error",
            "error": f"ESPN puan durumunda takım eşleştirilemedi: {', '.join(missing)} ({slug}).",
        }

    home_espn_id = str((home_entry.get("team") or {}).get("id") or "")
    away_espn_id = str((away_entry.get("team") or {}).get("id") or "")

    home_events, h_err = _get_team_schedule(slug, home_espn_id)
    away_events, a_err = _get_team_schedule(slug, away_espn_id)
    if h_err or a_err or home_events is None or away_events is None:
        return {
            "status": "error",
            "error": h_err or a_err or "ESPN takım maç geçmişi alınamadı.",
        }

    league_home_gf, league_away_gf = _compute_league_averages_from_standings(entries, league_name)
    home_stats = _analyze_team_schedule(
        home_events,
        home_espn_id,
        "home",
        match_date,
        recent_count,
        prior_gf=league_home_gf,
        prior_ga=league_away_gf,
    )
    away_stats = _analyze_team_schedule(
        away_events,
        away_espn_id,
        "away",
        match_date,
        recent_count,
        prior_gf=league_away_gf,
        prior_ga=league_home_gf,
    )

    if (
        home_stats["gf_avg"] is None
        or home_stats["ga_avg"] is None
        or away_stats["gf_avg"] is None
        or away_stats["ga_avg"] is None
        or not home_stats["recent_total_goals"]
        or not away_stats["recent_total_goals"]
    ):
        return {
            "status": "error",
            "error": f"ESPN takviminde yeterli bitmiş maç verisi bulunamadı ({home_team_name} vs {away_team_name}).",
        }

    return {
        "status": "ok",
        "data_source": f"espn_live ({slug})",
        "league_name": league_name,
        "home_team_resolved": (home_entry.get("team") or {}).get("displayName"),
        "away_team_resolved": (away_entry.get("team") or {}).get("displayName"),
        "home_home_gf": home_stats["gf_avg"],
        "home_home_ga": home_stats["ga_avg"],
        "home_played_home": home_stats["side_played"],
        "home_total_sample": home_stats["total_finished"],
        "away_away_gf": away_stats["gf_avg"],
        "away_away_ga": away_stats["ga_avg"],
        "away_played_away": away_stats["side_played"],
        "away_total_sample": away_stats["total_finished"],
        "league_home_gf": league_home_gf,
        "league_away_gf": league_away_gf,
        "home_rest_days": home_stats["rest_days"],
        "away_rest_days": away_stats["rest_days"],
        "home_last_match_date": home_stats["last_match_date"],
        "away_last_match_date": away_stats["last_match_date"],
        "home_recent_total_goals": home_stats["recent_total_goals"],
        "away_recent_total_goals": away_stats["recent_total_goals"],
    }


def get_espn_fixtures(
    date_from: str,
    date_to: str,
    league_ids: list[int],
) -> dict[str, Any]:
    """API-Football tarih kısıtı durumunda ESPN scoreboard üzerinden canlı fikstür çeker."""
    try:
        start_dt = date.fromisoformat(date_from[:10])
        end_dt = date.fromisoformat(date_to[:10])
    except ValueError:
        return {"status": "error", "error": "Geçersiz tarih formatı.", "fixtures": []}

    if end_dt < start_dt:
        start_dt, end_dt = end_dt, start_dt

    date_param = (
        start_dt.strftime("%Y%m%d")
        if start_dt == end_dt
        else f"{start_dt.strftime('%Y%m%d')}-{end_dt.strftime('%Y%m%d')}"
    )
    today = _today_key()
    fixtures: list[dict[str, Any]] = []

    for lid in sorted(set(league_ids)):
        mapping = LEAGUE_ID_TO_ESPN.get(int(lid))
        if not mapping:
            continue
        slug, league_name = mapping
        cache_key = (today, slug, date_param)
        if cache_key in _ESPN_SCOREBOARD_CACHE:
            payload = _ESPN_SCOREBOARD_CACHE[cache_key]
        else:
            payload, err = _espn_get(
                f"apis/site/v2/sports/soccer/{slug}/scoreboard?dates={date_param}"
            )
            if err or not payload:
                continue
            _ESPN_SCOREBOARD_CACHE[cache_key] = payload

        for ev in payload.get("events") or []:
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            competitors = comp.get("competitors") or []
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home or not away:
                continue

            status_info = (comp.get("status") or {}).get("type") or {}
            fixtures.append(
                {
                    "fixture_id": int(ev["id"]) if str(ev.get("id", "")).isdigit() else ev.get("id"),
                    "date": ev.get("date"),
                    "referee": None,
                    "status": "FT" if status_info.get("completed") else "NS",
                    "league_id": int(lid),
                    "league_name": league_name,
                    "country": None,
                    "season": start_dt.year if start_dt.month >= 7 else start_dt.year - 1,
                    "home_team_id": int(home["team"]["id"])
                    if str((home.get("team") or {}).get("id", "")).isdigit()
                    else None,
                    "home_team": (home.get("team") or {}).get("displayName"),
                    "away_team_id": int(away["team"]["id"])
                    if str((away.get("team") or {}).get("id", "")).isdigit()
                    else None,
                    "away_team": (away.get("team") or {}).get("displayName"),
                    "data_source": f"espn_scoreboard ({slug})",
                }
            )

    fixtures.sort(key=lambda x: str(x.get("date") or ""))
    return {
        "status": "ok",
        "data_source": "espn_scoreboard",
        "date_from": start_dt.isoformat(),
        "date_to": end_dt.isoformat(),
        "league_ids": sorted(set(league_ids)),
        "total_fixtures": len(fixtures),
        "fixtures": fixtures,
    }
