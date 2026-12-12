"""Transfermarkt sakat ve cezalı oyuncu (sperrenundverletzungen) kazıma modülü.

DuckDuckGo'nun kısa metin özetlerinde sakat/cezalı tabloları sıkça kaçırıldığı
için, tüm 13 hedef ligdeki takımların güncel sakatlık ve ceza listelerini doğrudan
Transfermarkt HTML tablolarından `lxml.html` ile yapılandırılmış biçimde çeker.

Özellikler:
- Günlük bellek içi önbellek (lig kulüp dizini + takım bazlı sakatlık/ceza tablosu).
- Yalnızca "Suspensions and injuries" kutusunu okur; "Risk of suspension" (kart
  sınırında ama oynayabilir) oyuncularını eksik olarak İŞARETLEMEZ.
- `get_matches_injuries_transfermarkt`: Tüm aday maçların ev/deplasman sakatlık ve
  cezalarını tek toplu ADK FunctionTool çağrısında paralel olarak döndürür.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

from lxml import html as lxml_html

from .espn_stats import canonical_team_key

TM_BASE_URL = "https://www.transfermarkt.com"
TM_TIMEOUT_SECONDS = 12
TM_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# API-Football League ID -> Transfermarkt competition kodu
LEAGUE_ID_TO_TM_CODE: dict[int, str] = {
    2: "CL",
    3: "EL",
    39: "GB1",
    140: "ES1",
    135: "IT1",
    78: "L1",
    61: "FR1",
    203: "TR1",
    88: "NL1",
    94: "PO1",
    144: "BE1",
    179: "SC1",
    218: "A1",
}

# Yaygın çok-dilli/kısa takım adı eşanlamlıları (kanonik anahtar -> arama anahtarları)
TEAM_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "bayern munchen": ("bayern munich", "bayern"),
    "bayern munich": ("bayern munchen", "bayern"),
    "psg": ("paris saint germain", "paris sg"),
    "paris saint germain": ("psg", "paris sg"),
    "inter": ("inter milan", "internazionale"),
    "inter milan": ("inter", "internazionale"),
    "ac milan": ("milan",),
    "milan": ("ac milan",),
    "man united": ("manchester united",),
    "man city": ("manchester city",),
    "nottm forest": ("nottingham forest",),
    "spurs": ("tottenham hotspur", "tottenham"),
    "tottenham": ("tottenham hotspur",),
    "wolves": ("wolverhampton wanderers", "wolverhampton"),
    "atletico madrid": ("atletico de madrid", "atl madrid"),
    "atl madrid": ("atletico madrid", "atletico de madrid"),
    "athletic bilbao": ("athletic club",),
    "athletic club": ("athletic bilbao",),
    "gladbach": ("borussia monchengladbach",),
    "m gladbach": ("borussia monchengladbach",),
    "borussia m gladbach": ("borussia monchengladbach",),
    "rb leipzig": ("leipzig", "rasenballsport leipzig"),
    "leipzig": ("rb leipzig", "rasenballsport leipzig"),
    "leverkusen": ("bayer 04 leverkusen", "bayer leverkusen"),
    "mainz 05": ("1 mainz 05", "mainz"),
    "az": ("az alkmaar",),
    "psv": ("psv eindhoven",),
    "fenerbahce": ("fenerbahce istanbul",),
    "galatasaray": ("galatasaray istanbul",),
    "besiktas": ("besiktas istanbul",),
    "basaksehir": ("istanbul basaksehir",),
}

_VEREIN_HREF_RE = re.compile(r"/([^/]+)/(?:startseite|kader|sperrenundverletzungen)/verein/(\d+)")

# Günlük bellek içi önbellekler
_TM_LEAGUE_CLUBS_CACHE: dict[tuple[str, str], list[dict[str, str]]] = {}
_TM_CLUB_SEARCH_CACHE: dict[tuple[str, str], dict[str, str] | None] = {}
_TM_ABSENCES_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
# `research_agent` -> `quant_analyst_agent` arasında LLM kopyalama kaybını (özellikle deplasman
# sakatlıklarının atlanmasını) önleyen doğrulanmış takım eksik deposu
_TM_VERIFIED_ABSENCES_BY_TEAM: dict[str, list[dict[str, Any]]] = {}


def clear_transfermarkt_cache() -> None:
    """Tüm günlük Transfermarkt önbelleklerini temizler."""
    _TM_LEAGUE_CLUBS_CACHE.clear()
    _TM_CLUB_SEARCH_CACHE.clear()
    _TM_ABSENCES_CACHE.clear()
    _TM_VERIFIED_ABSENCES_BY_TEAM.clear()


def _register_verified_team_absences(
    queried_name: str,
    resolved_club: str,
    absences: list[dict[str, Any]],
) -> None:
    """Doğrulanmış Transfermarkt eksik listesini takımın tüm kanonik/alias anahtarlarına kaydeder."""
    copied = [dict(a) for a in (absences or [])]
    keys_to_store: set[str] = set()
    for raw in (queried_name, resolved_club):
        ck = canonical_team_key(raw)
        if ck:
            keys_to_store.add(ck)
            for alias in TEAM_NAME_ALIASES.get(ck, ()):
                keys_to_store.add(alias)
    for k in keys_to_store:
        _TM_VERIFIED_ABSENCES_BY_TEAM[k] = copied


def lookup_cached_team_absences(team_name: str) -> list[dict[str, Any]] | None:
    """Bu oturumda Transfermarkt'tan çekilmiş doğrulanmış takım eksiklerini döndürür."""
    ck = canonical_team_key(team_name)
    if not ck:
        return None
    if ck in _TM_VERIFIED_ABSENCES_BY_TEAM:
        return [dict(a) for a in _TM_VERIFIED_ABSENCES_BY_TEAM[ck]]
    for alias in TEAM_NAME_ALIASES.get(ck, ()):
        if alias in _TM_VERIFIED_ABSENCES_BY_TEAM:
            return [dict(a) for a in _TM_VERIFIED_ABSENCES_BY_TEAM[alias]]

    q_toks = set(ck.split())
    for stored_key, payload in _TM_VERIFIED_ABSENCES_BY_TEAM.items():
        s_toks = set(stored_key.split())
        if ("united" in q_toks and "city" in s_toks) or ("city" in q_toks and "united" in s_toks):
            continue
        if min(len(ck), len(stored_key)) >= 4 and (ck in stored_key or stored_key in ck):
            return [dict(a) for a in payload]
    return None


def _today_key() -> str:
    return date.today().isoformat()


def _tm_fetch_html(path: str) -> tuple[str | None, str | None]:
    url = f"{TM_BASE_URL}/{path.lstrip('/')}"
    req = Request(url, headers=TM_HEADERS)
    try:
        with urlopen(req, timeout=TM_TIMEOUT_SECONDS) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            low = body[:2500].lower()
            if "cf-challenge" in low or "just a moment" in low or "captcha" in low:
                return None, "Transfermarkt geçici erişim doğrulaması döndürdü."
            return body, None
    except HTTPError as exc:
        return None, f"Transfermarkt HTTP hatası ({exc.code}): {exc.reason}"
    except URLError as exc:
        return None, f"Transfermarkt bağlantı hatası: {exc.reason}"
    except TimeoutError:
        return None, f"Transfermarkt zaman aşımı ({TM_TIMEOUT_SECONDS} sn)."
    except Exception as exc:  # pragma: no cover
        return None, f"Beklenmeyen Transfermarkt hatası: {exc}"


def _parse_league_clubs_html(raw_html: str) -> list[dict[str, str]]:
    """Lig anasayfa HTML'inden tüm kulüplerin `(name, slug, verein_id)` listesini çıkarır."""
    tree = lxml_html.fromstring(raw_html)
    seen_ids: set[str] = set()
    clubs: list[dict[str, str]] = []

    for anchor in tree.xpath('//table[contains(@class, "items")]//td[contains(@class, "hauptlink")][1]/a[@href]'):
        href = str(anchor.get("href") or "")
        match = _VEREIN_HREF_RE.search(href)
        if not match:
            continue
        slug, verein_id = match.group(1), match.group(2)
        if verein_id in seen_ids:
            continue
        seen_ids.add(verein_id)
        name = str(anchor.get("title") or "").strip() or " ".join(anchor.xpath(".//text()")).strip()
        if name:
            clubs.append({"name": name, "slug": slug, "verein_id": verein_id})
    return clubs


def _get_league_clubs(tm_code: str) -> tuple[list[dict[str, str]], str | None]:
    cache_key = (_today_key(), tm_code)
    if cache_key in _TM_LEAGUE_CLUBS_CACHE:
        return _TM_LEAGUE_CLUBS_CACHE[cache_key], None

    raw_html, err = _tm_fetch_html(f"x/startseite/wettbewerb/{tm_code}")
    if err or not raw_html:
        return [], err
    try:
        clubs = _parse_league_clubs_html(raw_html)
    except Exception as exc:
        return [], f"Transfermarkt lig dizini ayrıştırma hatası: {exc}"

    if clubs:
        _TM_LEAGUE_CLUBS_CACHE[cache_key] = clubs
    return clubs, None


def _match_club_in_directory(
    team_name: str,
    clubs: list[dict[str, str]],
) -> dict[str, str] | None:
    """Takım adını Transfermarkt lig kulüp dizinindeki kulüple güvenli eşleştirir."""
    target = canonical_team_key(team_name)
    if not target:
        return None

    target_variants = [target, *TEAM_NAME_ALIASES.get(target, ())]
    best_club: dict[str, str] | None = None
    best_score = 0.0

    for club in clubs:
        cand = canonical_team_key(club["name"])
        if not cand:
            continue
        for variant in target_variants:
            if cand == variant:
                return club
            if min(len(variant), len(cand)) >= 4 and (variant in cand or cand in variant):
                score = 0.90
            else:
                v_toks = set(variant.split())
                c_toks = set(cand.split())
                # Şehir içi çakışma koruması (united vs city gibi)
                if ("united" in v_toks and "city" in c_toks) or ("city" in v_toks and "united" in c_toks):
                    continue
                overlap = len(v_toks & c_toks)
                if overlap == 0:
                    continue
                score = overlap / max(len(v_toks), len(c_toks))
            if score > best_score:
                best_score = score
                best_club = club

    return best_club if best_score >= 0.50 else None


def _search_club_fallback(team_name: str) -> tuple[dict[str, str] | None, str | None]:
    """Kulüp lig dizininde bulunamazsa Transfermarkt hızlı aramasıyla `verein_id` bulur."""
    clean = canonical_team_key(team_name)
    if not clean:
        return None, None
    cache_key = (_today_key(), clean)
    if cache_key in _TM_CLUB_SEARCH_CACHE:
        return _TM_CLUB_SEARCH_CACHE[cache_key], None

    query = quote_plus(team_name.strip())
    raw_html, err = _tm_fetch_html(f"schnellsuche/ergebnis/schnellsuche?query={query}")
    if err or not raw_html:
        return None, err

    try:
        tree = lxml_html.fromstring(raw_html)
        candidates: list[dict[str, str]] = []
        seen: set[str] = set()
        for anchor in tree.xpath('//a[@href]'):
            href = str(anchor.get("href") or "")
            match = _VEREIN_HREF_RE.search(href)
            if not match:
                continue
            slug, verein_id = match.group(1), match.group(2)
            if verein_id in seen:
                continue
            seen.add(verein_id)
            name = str(anchor.get("title") or "").strip() or " ".join(anchor.xpath(".//text()")).strip()
            if name:
                candidates.append({"name": name, "slug": slug, "verein_id": verein_id})
            if len(candidates) >= 12:
                break
        matched = _match_club_in_directory(team_name, candidates) or (candidates[0] if candidates else None)
    except Exception as exc:
        return None, f"Transfermarkt hızlı arama ayrıştırma hatası: {exc}"

    _TM_CLUB_SEARCH_CACHE[cache_key] = matched
    return matched, None


def parse_absences_html(raw_html: str) -> list[dict[str, Any]]:
    """Transfermarkt `sperrenundverletzungen` HTML'inden yalnızca kesin sakat/cezalıları çıkarır.

    Not: 'Risk of suspension' (sarı kart sınırındaki oynayabilir oyuncular) kutusu
    bilinçli olarak hariç tutulur.
    """
    tree = lxml_html.fromstring(raw_html)
    absences: list[dict[str, Any]] = []

    for box in tree.xpath('//div[contains(@class, "box")]'):
        header_text = " ".join(box.xpath(".//h2//text()")).strip().lower()
        if not header_text:
            continue
        if "risk of suspension" in header_text or "kart sınırı" in header_text:
            continue
        if not any(
            kw in header_text
            for kw in ("suspensions and injuries", "injuries", "suspensions", "cezalar", "sakatlık")
        ):
            continue

        current_category = "Injury"
        for tr in box.xpath('.//table[contains(@class, "items")]//tbody/tr'):
            colspan_text = " ".join(tr.xpath("./td[@colspan]//text()")).strip()
            if colspan_text:
                low_sub = colspan_text.lower()
                if "suspens" in low_sub or "ceza" in low_sub:
                    current_category = "Suspension"
                elif "injur" in low_sub or "sakat" in low_sub:
                    current_category = "Injury"
                continue

            name = " ".join(tr.xpath('.//td[contains(@class, "hauptlink")]//a/text()')).strip()
            if not name:
                continue

            position = " ".join(
                tr.xpath('.//table[contains(@class, "inline-table")]//tr[2]/td/text()')
            ).strip()
            tds = [" ".join(td.xpath(".//text()")).strip() for td in tr.xpath("./td")]
            # Tipik sütun sırası: [Oyuncu, Yaş, Nedeni, Tarih(since), Tahminen(until), Kaçırılan maç]
            reason = tds[2] if len(tds) > 2 else ""
            since = tds[3] if len(tds) > 3 else ""
            expected_return = tds[4] if len(tds) > 4 else ""
            games_missed = tds[5] if len(tds) > 5 else ""

            absences.append(
                {
                    "player": name,
                    "position": position or "Unknown",
                    "category": current_category,
                    "reason": reason or current_category,
                    "since": since,
                    "expected_return": expected_return,
                    "games_missed": games_missed,
                }
            )
        # Ana "Suspensions and injuries" kutusunu okuduktan sonra çık
        if absences or "suspensions and injuries" in header_text:
            break

    return absences


def get_team_absences_transfermarkt(
    team_name: str,
    league_id: int | None = None,
) -> dict[str, Any]:
    """Tek bir takımın güncel Transfermarkt sakat ve cezalı listesini döndürür."""
    clean_name = (team_name or "").strip()
    if not clean_name:
        return {"status": "error", "error": "Takım adı boş.", "absences": []}

    club: dict[str, str] | None = None
    last_err: str | None = None
    if league_id is not None and int(league_id) in LEAGUE_ID_TO_TM_CODE:
        clubs, dir_err = _get_league_clubs(LEAGUE_ID_TO_TM_CODE[int(league_id)])
        if dir_err:
            last_err = dir_err
        club = _match_club_in_directory(clean_name, clubs)

    if club is None:
        club, search_err = _search_club_fallback(clean_name)
        if search_err:
            last_err = search_err

    if club is None:
        if last_err:
            return {
                "status": "error",
                "team_name": clean_name,
                "error": last_err,
                "absences": [],
            }
        return {
            "status": "not_found",
            "team_name": clean_name,
            "error": f"'{clean_name}' Transfermarkt üzerinde eşleştirilemedi.",
            "absences": [],
        }

    verein_id = club["verein_id"]
    cache_key = (_today_key(), verein_id)
    if cache_key in _TM_ABSENCES_CACHE:
        cached = dict(_TM_ABSENCES_CACHE[cache_key])
        cached["cache_hit"] = True
        _register_verified_team_absences(
            clean_name,
            str(cached.get("resolved_club") or club["name"]),
            list(cached.get("absences") or []),
        )
        return cached

    raw_html, err = _tm_fetch_html(f"{club['slug']}/sperrenundverletzungen/verein/{verein_id}")
    if err or not raw_html:
        return {
            "status": "error",
            "team_name": clean_name,
            "resolved_club": club["name"],
            "error": err or "Transfermarkt sayfası boş döndü.",
            "absences": [],
        }

    try:
        absences = parse_absences_html(raw_html)
    except Exception as exc:
        return {
            "status": "error",
            "team_name": clean_name,
            "resolved_club": club["name"],
            "error": f"Transfermarkt sakatlık tablosu ayrıştırma hatası: {exc}",
            "absences": [],
        }

    result = {
        "status": "ok",
        "source": "transfermarkt",
        "team_name": clean_name,
        "resolved_club": club["name"],
        "verein_id": verein_id,
        "absence_count": len(absences),
        "absences": absences,
        "cache_hit": False,
    }
    _TM_ABSENCES_CACHE[cache_key] = result
    _register_verified_team_absences(clean_name, club["name"], absences)
    return result


def get_matches_injuries_transfermarkt(
    matches: list[dict[str, Any]],
) -> dict[str, Any]:
    """Tüm aday maçların güncel sakat ve cezalı listelerini tek çağrıda Transfermarkt'tan çeker.

    Her maç için ev sahibi ve deplasman takımlarının kesin sakat/cezalı oyuncularını
    (oyuncu adı, pozisyonu, sakatlık/ceza nedeni ve tahmini dönüş tarihi) paralel
    olarak toplar. Yalnızca aktif eksikleri döndürür (kart sınırındakileri hariç tutar).

    Args:
        matches: Aday maç listesi (en fazla 10 maç). Her eleman şu anahtarları içermelidir:
            `home_team` (str), `away_team` (str), opsiyonel `match_name` (str), `league_id` (int).

    Returns:
        `status`, `source`, `matches_processed` ve her maç için `home_absences` /
        `away_absences` detaylarını içeren sözlük.
    """
    shortlist = (matches or [])[:10]
    if not shortlist:
        return {
            "status": "error",
            "error": "En az bir maç belirtilmelidir.",
            "matches_processed": 0,
            "matches": [],
        }

    # Önce benzersiz lig kulüp dizinlerini önbelleğe al (paralel isteklerde tekrarı önler)
    unique_tm_codes = {
        LEAGUE_ID_TO_TM_CODE[int(m["league_id"])]
        for m in shortlist
        if m.get("league_id") is not None and int(m["league_id"]) in LEAGUE_ID_TO_TM_CODE
    }
    if unique_tm_codes:
        with ThreadPoolExecutor(max_workers=min(4, len(unique_tm_codes))) as pool:
            list(pool.map(_get_league_clubs, unique_tm_codes))

    def _fetch_one_match(item: dict[str, Any]) -> dict[str, Any]:
        home = str(item.get("home_team") or "").strip()
        away = str(item.get("away_team") or "").strip()
        match_name = str(item.get("match_name") or "").strip()
        if not (home and away) and match_name:
            for sep in (" vs ", " - ", " – ", " v "):
                if sep in match_name:
                    parts = match_name.split(sep, 1)
                    home = home or parts[0].strip()
                    away = away or parts[1].strip()
                    break

        lid = int(item["league_id"]) if item.get("league_id") is not None else None
        home_res = get_team_absences_transfermarkt(home, league_id=lid)
        away_res = get_team_absences_transfermarkt(away, league_id=lid)

        return {
            "match_name": match_name or f"{home} vs {away}",
            "league_id": lid,
            "home_team": home,
            "home_resolved_club": home_res.get("resolved_club"),
            "home_status": home_res.get("status"),
            "home_absence_count": home_res.get("absence_count", 0),
            "home_absences": home_res.get("absences", []),
            "home_error": home_res.get("error"),
            "away_team": away,
            "away_resolved_club": away_res.get("resolved_club"),
            "away_status": away_res.get("status"),
            "away_absence_count": away_res.get("absence_count", 0),
            "away_absences": away_res.get("absences", []),
            "away_error": away_res.get("error"),
        }

    with ThreadPoolExecutor(max_workers=min(4, len(shortlist))) as executor:
        results = list(executor.map(_fetch_one_match, shortlist))

    return {
        "status": "ok",
        "source": "transfermarkt",
        "matches_processed": len(results),
        "matches": results,
    }
