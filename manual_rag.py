"""Manuel maç önü (`.txt` / `.md`) klasörünü semantik RAG sistemine bağlayan pipeline.

Kullanıcı `match_previews/` klasörüne maç önü metni, UEFA Press Kit kopyası veya
taktik/sakatlık notu içeren `.txt` / `.md` dosyası bıraktığında:
1. Dosya adından (`2026-12-10_Fenerbahce_vs_Lyon.txt`) veya dosya başlığından
   (`Tarih:`, `Ev:`, `Deplasman:` / `Date:`, `Home:`, `Away:`) maç tarihini ve
   takımları otomatik ayrıştırır, ajanla birebir aynı `canonical_match_id`'yi üretir.
2. PostgreSQL `pgvector` açıksa `ingestion.ingest_match_data` ile `SemanticSplitter`
   (`injuries` / `tactics` / `motivation`) + 768 boyutlu vektörlerle veritabanına yazar;
   değişmeyen dosyaları SHA-256 manifestiyle atlar.
3. PostgreSQL kapalıysa (veya tarih belirtilmemiş genel not dosyalarında) aynı
   `SemanticSplitter` + `EmbeddingService` ile yerel disk vektör önbelleği
   (`.semantic_cache.json`) üzerinden gerçek kosinüs benzerliğiyle (cosine similarity)
   semantik RAG sorgusu döndürür.

CLI Kullanımı:
    .venv/bin/python manual_rag.py              # Yeni/değişen tüm dosyaları pgvector'e yazar
    .venv/bin/python manual_rag.py --dry-run    # Sadece dosyaları ve eşleşen ID'leri önizler
    .venv/bin/python manual_rag.py --force      # Tüm dosyaları yeniden işler
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from database import get_db_settings
from goal_2_3_agent.espn_stats import (
    _normalize_team_name,
    canonical_team_key,
    compute_canonical_match_id,
)
from ingestion import (
    EmbeddingService,
    MatchContextRepository,
    SemanticSplitter,
    ingest_match_data,
)

logger = logging.getLogger("manual_rag")

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PREVIEWS_DIR = PROJECT_ROOT / "match_previews"
MANIFEST_FILENAME = ".ingested_manifest.json"
SEMANTIC_CACHE_FILENAME = ".semantic_cache.json"
ALLOWED_EXTENSIONS = frozenset({".txt", ".md"})
MAX_PREVIEW_CHARS = 60_000

_ISO_DATE_PREFIX_RE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})[\s_\-]+(?P<rest>.+)$")
_COMPACT_DATE_PREFIX_RE = re.compile(r"^(?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})[\s_\-]+(?P<rest>.+)$")
_MATCH_SPLIT_RE = re.compile(r"(?:[\s_]+vs\.?[\s_]+|[\s_]+v\.?[\s_]+|\s+[-–]\s+|_[-–]_)", re.IGNORECASE)
_HEADER_LINE_RE = re.compile(r"^\s*([A-Za-zÇĞİÖŞÜçğıöşü_ ]{2,20})\s*:\s*(.+?)\s*$")
_DATE_VALUE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

_DATE_KEYS = frozenset({"tarih", "date", "mac_tarihi", "match_date", "mac tarihi"})
_HOME_KEYS = frozenset({"ev", "ev_sahibi", "ev sahibi", "home", "home_team", "home team"})
_AWAY_KEYS = frozenset({"deplasman", "dep", "away", "away_team", "away team"})
_MATCH_KEYS = frozenset({"mac", "maç", "match", "match_name", "match name"})
_TEAM_KEYS = frozenset({"takim", "takım", "team"})


def _clean_team_label(raw: str) -> str:
    cleaned = re.sub(r"[_\s]+", " ", (raw or "").strip())
    return cleaned.strip(" -–|_")


def _split_match_string(raw: str) -> tuple[str, str]:
    text = (raw or "").strip()
    if not text:
        return "", ""
    parts = _MATCH_SPLIT_RE.split(text, maxsplit=1)
    if len(parts) == 2:
        return _clean_team_label(parts[0]), _clean_team_label(parts[1])
    return _clean_team_label(text), ""


def parse_filename_metadata(filename: str) -> dict[str, Any]:
    """Dosya adından opsiyonel tarih ve ev/deplasman takım adlarını çıkarır."""
    stem = Path(filename).stem.strip()
    match_date: str | None = None
    rest = stem

    iso_match = _ISO_DATE_PREFIX_RE.match(stem)
    if iso_match:
        match_date = iso_match.group("date")
        rest = iso_match.group("rest")
    else:
        compact_match = _COMPACT_DATE_PREFIX_RE.match(stem)
        if compact_match:
            match_date = (
                f"{compact_match.group('y')}-{compact_match.group('m')}-{compact_match.group('d')}"
            )
            rest = compact_match.group("rest")

    home_team, away_team = _split_match_string(rest)
    # Genel not/rapor dosya adlarını (ör. "uel_notlari", "ucl_rapor", "press_kit") takım adı sanma
    generic_tokens = {
        "notlar",
        "notlari",
        "not",
        "notes",
        "note",
        "uel",
        "ucl",
        "uecl",
        "uefa",
        "europa",
        "champions",
        "league",
        "lig",
        "preview",
        "previews",
        "rapor",
        "raporu",
        "report",
        "press",
        "kit",
        "kits",
        "presskit",
        "maclar",
        "mac",
        "matches",
        "match",
        "hafta",
        "week",
        "genel",
        "ozet",
        "summary",
    }
    norm_home = _normalize_team_name(home_team)
    if not away_team and norm_home and all(
        tok in generic_tokens or tok.isdigit() for tok in norm_home.split()
    ):
        home_team = ""

    return {
        "match_date": match_date,
        "home_team": home_team,
        "away_team": away_team,
    }


def parse_header_metadata(raw_text: str) -> tuple[dict[str, Any], str]:
    """Dosya başındaki opsiyonel `Tarih: / Ev: / Deplasman:` (veya YAML frontmatter) başlığını okur."""
    lines = (raw_text or "").splitlines()
    meta: dict[str, Any] = {"match_date": None, "home_team": "", "away_team": ""}
    if not lines:
        return meta, ""

    idx = 0
    in_frontmatter = False
    if lines[0].strip() == "---":
        in_frontmatter = True
        idx = 1

    header_end = 0
    found_any_key = False
    limit = min(len(lines), 20)

    while idx < limit:
        stripped = lines[idx].strip()
        if in_frontmatter and stripped == "---":
            header_end = idx + 1
            break
        if not stripped:
            if found_any_key and not in_frontmatter:
                header_end = idx + 1
                break
            idx += 1
            continue

        m = _HEADER_LINE_RE.match(lines[idx])
        if not m:
            if not in_frontmatter:
                break
            idx += 1
            continue

        raw_key = m.group(1).strip().lower()
        norm_key = _normalize_team_name(raw_key)
        val = m.group(2).strip().strip('"').strip("'")

        matched_key = False
        if raw_key in _DATE_KEYS or norm_key in _DATE_KEYS:
            dm = _DATE_VALUE_RE.search(val)
            if dm:
                meta["match_date"] = dm.group(1)
            matched_key = True
        elif raw_key in _HOME_KEYS or norm_key in _HOME_KEYS:
            meta["home_team"] = _clean_team_label(val)
            matched_key = True
        elif raw_key in _AWAY_KEYS or norm_key in _AWAY_KEYS:
            meta["away_team"] = _clean_team_label(val)
            matched_key = True
        elif raw_key in _MATCH_KEYS or norm_key in _MATCH_KEYS:
            h, a = _split_match_string(val)
            if h:
                meta["home_team"] = h
            if a:
                meta["away_team"] = a
            matched_key = True
        elif raw_key in _TEAM_KEYS or norm_key in _TEAM_KEYS:
            if not meta["home_team"]:
                meta["home_team"] = _clean_team_label(val)
            matched_key = True

        if matched_key:
            found_any_key = True
            header_end = idx + 1
            idx += 1
        elif not in_frontmatter:
            break
        else:
            idx += 1

    body = "\n".join(lines[header_end:]).strip() if found_any_key else (raw_text or "").strip()
    return meta, body


def discover_preview_files(
    previews_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """`match_previews/` klasöründeki tüm kullanıcı `.txt` ve `.md` dosyalarını tarar."""
    base = Path(previews_dir) if previews_dir is not None else DEFAULT_PREVIEWS_DIR
    if not base.is_dir():
        return []

    records: list[dict[str, Any]] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        rel_parts = path.relative_to(base).parts
        if any(
            part.startswith(".")
            or part.startswith("_")
            or part.lower() == "processed"
            for part in rel_parts
        ):
            continue
        if path.name.lower().startswith("readme"):
            continue

        try:
            raw_bytes = path.read_bytes()
            raw_text = raw_bytes.decode("utf-8", errors="replace").strip()
        except OSError as exc:
            logger.warning("Önizleme dosyası okunamadı (%s): %s", path, exc)
            continue

        if not raw_text:
            continue

        file_meta = parse_filename_metadata(path.name)
        header_meta, body_text = parse_header_metadata(raw_text)
        # Henüz içi doldurulmamış şablon dosyalarını (yalnızca başlık + HTML yorumu) atla
        effective_body = re.sub(r"<!--.*?-->", "", body_text, flags=re.DOTALL).strip()
        if not effective_body:
            continue

        match_date = header_meta["match_date"] or file_meta["match_date"]
        home_team = header_meta["home_team"] or file_meta["home_team"]
        away_team = header_meta["away_team"] or file_meta["away_team"]

        teams: list[str] = []
        canonical_teams: list[str] = []
        for t in (home_team, away_team):
            if t:
                ct = canonical_team_key(t)
                if ct and ct not in canonical_teams:
                    teams.append(t)
                    canonical_teams.append(ct)

        canonical_match_id = (
            compute_canonical_match_id(match_date, home_team, away_team)
            if (match_date and home_team and away_team)
            else None
        )

        trimmed_body = effective_body[:MAX_PREVIEW_CHARS]
        records.append(
            {
                "path": str(path),
                "rel_path": str(path.relative_to(base)),
                "filename": path.name,
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "match_date": match_date,
                "home_team": home_team,
                "away_team": away_team,
                "teams": teams,
                "canonical_teams": canonical_teams,
                "canonical_match_id": canonical_match_id,
                "body_text": trimmed_body,
                "char_count": len(trimmed_body),
            }
        )

    return records


def _load_json_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_json_file(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:
        logger.warning("Önbellek dosyası yazılamadı (%s): %s", path, exc)


_PG_HEALTH_CACHE: dict[str, Any] = {"checked_at": 0.0, "ok": False}
_PG_HEALTH_TTL_SECONDS = 60.0
_CACHED_LOCAL_SPLITTER: SemanticSplitter | None = None


def _is_postgres_reachable(timeout_seconds: float = 2.0, *, force_recheck: bool = False) -> bool:
    """`rag_database` kimlik doğrulaması ve `match_context` tablosunu doğrular.

    Sadece TCP port 5432'nin açık olması yetmez (yerel sistem PostgreSQL'i de 5432'yi
    dinliyor olabilir); bu yüzden gerçek `psycopg2` bağlantısı ve tablo varlığı kontrol
    edilip 60 sn önbelleğe alınır. Böylece DB hazır değilken Gemini kotası boşa yakılmaz.
    """
    now = time.monotonic()
    if not force_recheck and (now - float(_PG_HEALTH_CACHE["checked_at"])) < _PG_HEALTH_TTL_SECONDS:
        return bool(_PG_HEALTH_CACHE["ok"])

    ok = False
    try:
        import psycopg2  # type: ignore[import-not-found]

        settings = get_db_settings()
        conn = psycopg2.connect(
            host=settings["host"],
            port=settings["port"],
            dbname=settings["dbname"],
            user=settings["user"],
            password=settings["password"],
            connect_timeout=max(1, int(round(timeout_seconds))),
        )
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('public.match_context');")
                row = cur.fetchone()
                ok = bool(row and row[0])
        finally:
            conn.close()
    except Exception:
        ok = False

    _PG_HEALTH_CACHE["checked_at"] = now
    _PG_HEALTH_CACHE["ok"] = ok
    return ok


def _teams_match(query_canonical: str, candidate_canonical: str) -> bool:
    if not query_canonical or not candidate_canonical:
        return False
    if query_canonical == candidate_canonical:
        return True
    # Şehir içi çakışma koruması (united vs city)
    q_toks = set(query_canonical.split())
    c_toks = set(candidate_canonical.split())
    if ("united" in q_toks and "city" in c_toks) or ("city" in q_toks and "united" in c_toks):
        return False
    if min(len(query_canonical), len(candidate_canonical)) >= 4 and (
        query_canonical in candidate_canonical or candidate_canonical in query_canonical
    ):
        return True
    # Bayern Munchen <-> Bayern Munich gibi tek kelime farklı ama yüksek örtüşmeli adlar
    if len(q_toks) >= 2 and len(c_toks) >= 2:
        overlap = len(q_toks & c_toks)
        if overlap / max(len(q_toks), len(c_toks)) >= 0.5:
            return True
    return False


def _file_matches_target(
    meta: dict[str, Any],
    match_id: int | None,
    canonical_team: str,
) -> bool:
    """Bir önizleme dosyasının sorulan `(match_id, team)` ile eşleşip eşleşmediğini denetler.

    - Dosyanın tarih+iki takımdan üretilmiş kesin bir `canonical_match_id` değeri varsa
      (eski haftaların dosyaları yeni maçlara sızmasın diye) tam `match_id` eşleşmesi arar.
    - Tarihsiz veya genel not dosyalarında (`canonical_match_id is None`) takım adıyla eşleştirir.
    """
    file_match_id = meta.get("canonical_match_id")
    if file_match_id is not None and match_id is not None:
        if int(file_match_id) != int(match_id):
            return False
        if not canonical_team or not meta.get("canonical_teams"):
            return True
        return any(_teams_match(canonical_team, ct) for ct in meta["canonical_teams"])

    if canonical_team and meta.get("canonical_teams"):
        if any(_teams_match(canonical_team, ct) for ct in meta["canonical_teams"]):
            return True

    # Dosya adı/başlığında takım yoksa metin içinde takım adı geçiyor mu kontrol et
    if canonical_team and not meta.get("canonical_teams") and len(canonical_team) >= 4:
        norm_body = _normalize_team_name(meta.get("body_text") or "")
        if re.search(rf"\b{re.escape(canonical_team)}\b", norm_body):
            return True

    return False


def ingest_preview_file(
    meta: dict[str, Any],
    *,
    replace_existing: bool = True,
    splitter: SemanticSplitter | None = None,
    embedder: EmbeddingService | None = None,
    repository: MatchContextRepository | None = None,
) -> dict[str, Any]:
    """Tek bir `.txt`/`.md` dosyasını anlamsal olarak bölüp PostgreSQL `pgvector`'e yazar."""
    match_id = meta.get("canonical_match_id")
    teams = list(meta.get("teams") or [])
    if match_id is None or not teams:
        return {
            "status": "skipped_missing_metadata",
            "filename": meta["filename"],
            "error": (
                "PostgreSQL'e yazmak için tarih ve iki takım adı gerekli "
                "(ör. '2026-12-10_Fenerbahce_vs_Lyon.txt' veya dosya başında 'Tarih:/Ev:/Deplasman:')."
            ),
            "inserted_count": 0,
            "team_ingestions": [],
        }

    team_results: list[dict[str, Any]] = []
    inserted_total = 0
    had_error = False

    for focus_team in teams:
        focused_text = (
            f"[MANUEL MAÇ ÖNÜ BELGESİ: {meta['filename']} | ODAK TAKIM: {focus_team}] "
            f"Aşağıdaki maç önü raporundan yalnızca '{focus_team}' takımını ilgilendiren "
            f"sakatlık/ceza, taktiksel yapı ve motivasyon/rotasyon unsurlarını eksiksiz çıkar.\n\n"
            f"{meta['body_text']}"
        )
        ing_res = ingest_match_data(
            match_id=int(match_id),
            team=focus_team,
            raw_text=focused_text,
            replace_existing=replace_existing,
            splitter=splitter,
            embedder=embedder,
            repository=repository,
        )
        team_results.append(ing_res)
        if ing_res.get("status") == "ok":
            inserted_total += int(ing_res.get("inserted_count") or 0)
        else:
            had_error = True

    return {
        "status": "partial_or_error" if had_error else "ok",
        "filename": meta["filename"],
        "match_id": int(match_id),
        "match_name": f"{meta['home_team']} vs {meta['away_team']}",
        "date": meta["match_date"],
        "teams": teams,
        "inserted_count": inserted_total,
        "team_ingestions": team_results,
    }


def sync_previews_folder(
    previews_dir: str | Path | None = None,
    *,
    force: bool = False,
    dry_run: bool = False,
    replace_existing: bool = True,
    splitter: SemanticSplitter | None = None,
    embedder: EmbeddingService | None = None,
    repository: MatchContextRepository | None = None,
) -> dict[str, Any]:
    """`match_previews/` içindeki yeni/değişmiş tüm `.txt` ve `.md` dosyalarını pgvector'e basar."""
    base = Path(previews_dir) if previews_dir is not None else DEFAULT_PREVIEWS_DIR
    base.mkdir(parents=True, exist_ok=True)
    files = discover_preview_files(base)
    manifest_path = base / MANIFEST_FILENAME
    manifest = _load_json_file(manifest_path)

    if not files:
        return {
            "status": "ok",
            "previews_dir": str(base),
            "files_found": 0,
            "ingested_files": 0,
            "skipped_unchanged": 0,
            "chunks_inserted": 0,
            "dry_run": dry_run,
            "results": [],
            "note": f"'{base}' klasöründe işlenecek .txt veya .md dosyası bulunamadı.",
        }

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

    results: list[dict[str, Any]] = []
    ingested_count = 0
    skipped_unchanged = 0
    failed_count = 0
    total_chunks = 0

    for meta in files:
        rel_key = meta["rel_path"]
        prev_entry = manifest.get(rel_key)
        if not force and isinstance(prev_entry, dict) and prev_entry.get("sha256") == meta["sha256"]:
            skipped_unchanged += 1
            results.append(
                {
                    "status": "skipped_unchanged",
                    "filename": meta["filename"],
                    "match_id": meta["canonical_match_id"],
                    "teams": meta["teams"],
                }
            )
            continue

        if dry_run:
            results.append(
                {
                    "status": "dry_run_ready" if meta["canonical_match_id"] else "dry_run_team_only",
                    "filename": meta["filename"],
                    "date": meta["match_date"],
                    "home_team": meta["home_team"],
                    "away_team": meta["away_team"],
                    "canonical_match_id": meta["canonical_match_id"],
                    "char_count": meta["char_count"],
                }
            )
            continue

        res = ingest_preview_file(
            meta,
            replace_existing=replace_existing,
            splitter=shared_splitter,
            embedder=shared_embedder,
            repository=shared_repo,
        )
        results.append(res)
        if res["status"] == "ok":
            ingested_count += 1
            total_chunks += int(res.get("inserted_count") or 0)
            manifest[rel_key] = {
                "sha256": meta["sha256"],
                "match_id": meta["canonical_match_id"],
                "teams": meta["teams"],
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }
        elif res["status"] == "partial_or_error":
            failed_count += 1
            total_chunks += int(res.get("inserted_count") or 0)

    if not dry_run:
        _save_json_file(manifest_path, manifest)

    overall_status = "error" if (failed_count > 0 and ingested_count == 0) else "ok"
    return {
        "status": overall_status,
        "previews_dir": str(base),
        "files_found": len(files),
        "ingested_files": ingested_count,
        "skipped_unchanged": skipped_unchanged,
        "failed_files": failed_count,
        "chunks_inserted": total_chunks,
        "dry_run": dry_run,
        "results": results,
    }


def auto_sync_matching_previews_to_postgres(
    match_id: int,
    team_name: str,
    previews_dir: str | Path | None = None,
) -> int:
    """Eşleşen yeni/değişmiş manuel dosya varsa ve PostgreSQL açıksa anında pgvector'e yazar."""
    base = Path(previews_dir) if previews_dir is not None else DEFAULT_PREVIEWS_DIR
    files = discover_preview_files(base)
    if not files:
        return 0

    canonical_team = canonical_team_key(team_name)
    manifest_path = base / MANIFEST_FILENAME
    manifest = _load_json_file(manifest_path)

    pending = [
        meta
        for meta in files
        if meta.get("canonical_match_id") is not None
        and _file_matches_target(meta, match_id, canonical_team)
        and (
            not isinstance(manifest.get(meta["rel_path"]), dict)
            or manifest[meta["rel_path"]].get("sha256") != meta["sha256"]
        )
    ]
    if not pending:
        return 0

    if not _is_postgres_reachable():
        return 0

    synced = 0
    splitter = SemanticSplitter()
    embedder = EmbeddingService()
    repo = MatchContextRepository()

    for meta in pending:
        res = ingest_preview_file(
            meta,
            replace_existing=True,
            splitter=splitter,
            embedder=embedder,
            repository=repo,
        )
        if res.get("status") == "ok":
            synced += 1
            manifest[meta["rel_path"]] = {
                "sha256": meta["sha256"],
                "match_id": meta["canonical_match_id"],
                "teams": meta["teams"],
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }

    if synced:
        _save_json_file(manifest_path, manifest)
    return synced


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def query_local_preview_semantic_rag(
    match_id: int,
    team_name: str,
    query_vector: list[float],
    *,
    embedder: EmbeddingService | None = None,
    splitter: SemanticSplitter | None = None,
    previews_dir: str | Path | None = None,
    top_k: int = 3,
) -> tuple[list[dict[str, Any]], list[str]]:
    """`match_previews/` içindeki eşleşen `.txt`/`.md` dosyalarında yerel semantik vektör araması yapar.

    PostgreSQL kapalıyken (veya tarihsiz dosya yüklendiğinde) bile gerçek Gemini
    `SemanticSplitter` (`injuries` / `tactics` / `motivation`) + 768 boyutlu embedding
    kosinüs benzerliğiyle en alakalı ilk `top_k` parçayı döndürür; sonuçları
    `.semantic_cache.json` içinde dosya SHA-256 anahtarıyla önbelleğe alır.
    """
    base = Path(previews_dir) if previews_dir is not None else DEFAULT_PREVIEWS_DIR
    files = discover_preview_files(base)
    if not files:
        return [], []

    canonical_team = canonical_team_key(team_name)
    matching = [meta for meta in files if _file_matches_target(meta, match_id, canonical_team)]
    if not matching:
        return [], []

    cache_path = base / SEMANTIC_CACHE_FILENAME
    cache = _load_json_file(cache_path)
    cache_dirty = False

    active_splitter = splitter
    active_embedder = embedder

    scored_chunks: list[tuple[float, dict[str, Any]]] = []
    source_files: list[str] = []

    for meta in matching:
        source_files.append(meta["filename"])
        cache_key = f"{meta['sha256']}|{canonical_team}"
        entry = cache.get(cache_key)

        if not isinstance(entry, dict) or not isinstance(entry.get("chunks"), list):
            global _CACHED_LOCAL_SPLITTER
            if active_splitter is None:
                if _CACHED_LOCAL_SPLITTER is None:
                    _CACHED_LOCAL_SPLITTER = SemanticSplitter()
                active_splitter = _CACHED_LOCAL_SPLITTER
            if active_embedder is None:
                active_embedder = EmbeddingService()

            # İstek optimizasyonu: Gerçek SemanticSplitter + iki takımlı dosya ise TEK LLM çağrısında
            # hem ev hem deplasmanı bölüp tüm parçaları TEK toplu embedding çağrısında vektörleştir!
            paired_done = False
            if (
                type(active_splitter).__name__ == "SemanticSplitter"
                and meta.get("home_team")
                and meta.get("away_team")
            ):
                home_ck = canonical_team_key(meta["home_team"])
                away_ck = canonical_team_key(meta["away_team"])
                try:
                    pair_chunks = active_splitter.split_match_pair(
                        meta["body_text"],
                        meta["home_team"],
                        meta["away_team"],
                    )
                    flat_items: list[tuple[str, Any]] = []
                    for side_ck, side_list in ((home_ck, pair_chunks["home"]), (away_ck, pair_chunks["away"])):
                        for ch in side_list:
                            flat_items.append((side_ck, ch))

                    if flat_items:
                        texts_to_embed = [ch.content for _, ch in flat_items]
                        if type(active_embedder).__name__ == "EmbeddingService":
                            vecs = active_embedder.embed_texts_batch(texts_to_embed)
                        else:
                            vecs = [active_embedder.embed_text(t) for t in texts_to_embed]

                        by_team: dict[str, list[dict[str, Any]]] = {home_ck: [], away_ck: []}
                        for (side_ck, ch), vec in zip(flat_items, vecs):
                            by_team[side_ck].append(
                                {
                                    "chunk_type": ch.chunk_type,
                                    "content": ch.content,
                                    "embedding": vec,
                                }
                            )
                        for side_ck, ch_list in by_team.items():
                            if ch_list:
                                cache[f"{meta['sha256']}|{side_ck}"] = {
                                    "sha256": meta["sha256"],
                                    "filename": meta["filename"],
                                    "team": side_ck,
                                    "chunks": ch_list,
                                }
                                cache_dirty = True
                        entry = cache.get(cache_key)
                        if isinstance(entry, dict) and isinstance(entry.get("chunks"), list):
                            paired_done = True
                except Exception as pair_exc:
                    logger.warning(
                        "Çift takımlı hızlı ayrıştırma başarısız (%s), tekil yedeğe düşülüyor: %s",
                        meta["filename"],
                        pair_exc,
                    )

            if not paired_done:
                focused_text = (
                    f"[MANUEL MAÇ ÖNÜ BELGESİ: {meta['filename']} | ODAK TAKIM: {team_name}] "
                    f"Aşağıdaki maç önü raporundan yalnızca '{team_name}' takımını ilgilendiren "
                    f"sakatlık/ceza, taktiksel yapı ve motivasyon/rotasyon unsurlarını eksiksiz çıkar.\n\n"
                    f"{meta['body_text']}"
                )
                used_fallback_paragraphs = False
                try:
                    semantic_chunks, _ = active_splitter.split(focused_text)
                except Exception as split_exc:
                    logger.warning(
                        "SemanticSplitter geçici hatası (%s); paragraf tabanlı yerel vektör yedeği kullanılıyor: %s",
                        meta["filename"],
                        split_exc,
                    )
                    from ingestion import SemanticChunk

                    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", meta["body_text"]) if p.strip()]
                    grouped: list[str] = []
                    buf = ""
                    for para in raw_paras:
                        if buf and len(buf) + len(para) + 2 > 1100:
                            grouped.append(buf)
                            buf = para
                        else:
                            buf = f"{buf}\n\n{para}".strip() if buf else para
                    if buf:
                        grouped.append(buf)
                    semantic_chunks = [
                        SemanticChunk(chunk_type="preview_section", content=block)
                        for block in grouped[:12]
                    ]
                    used_fallback_paragraphs = True

                if semantic_chunks:
                    if type(active_embedder).__name__ == "EmbeddingService" and len(semantic_chunks) > 1:
                        vecs = active_embedder.embed_texts_batch([c.content for c in semantic_chunks])
                    else:
                        vecs = [active_embedder.embed_text(c.content) for c in semantic_chunks]
                    cached_chunks = [
                        {
                            "chunk_type": ch.chunk_type,
                            "content": ch.content,
                            "embedding": vec,
                        }
                        for ch, vec in zip(semantic_chunks, vecs)
                    ]
                else:
                    cached_chunks = []

                entry = {
                    "sha256": meta["sha256"],
                    "filename": meta["filename"],
                    "team": canonical_team,
                    "chunks": cached_chunks,
                }
                if not used_fallback_paragraphs:
                    cache[cache_key] = entry
                    cache_dirty = True

        for item in entry.get("chunks") or []:
            emb = item.get("embedding") or []
            sim = _cosine_similarity(query_vector, emb)
            scored_chunks.append(
                (
                    sim,
                    {
                        "chunk_type": str(item.get("chunk_type") or "context"),
                        "content": str(item.get("content") or ""),
                        "similarity": round(sim, 4),
                        "source_file": meta["filename"],
                    },
                )
            )

    if cache_dirty:
        _save_json_file(cache_path, cache)

    scored_chunks.sort(key=lambda pair: pair[0], reverse=True)
    top_rows = [row for _, row in scored_chunks[: max(1, int(top_k))]]
    return top_rows, source_files


def format_available_previews_banner(
    previews_dir: str | Path | None = None,
) -> str:
    """`research_agent` dinamik promptu için mevcut manuel dosyaların 1 bakışlık özetini üretir."""
    files = discover_preview_files(previews_dir)
    if not files:
        return ""

    lines = [
        "[MANUEL MAÇ ÖNÜ RAG DOSYALARI MEVCUT (`match_previews/`)]",
        "Kullanıcı aşağıdaki maç önü yazılarını yerel RAG klasörüne yükledi:",
    ]
    for meta in files[:40]:
        if meta["home_team"] and meta["away_team"]:
            label = f"{meta['home_team']} vs {meta['away_team']}"
        elif meta["home_team"]:
            label = meta["home_team"]
        else:
            label = "Genel Maç Notu"
        date_str = meta["match_date"] or "tarih-belirtilmedi"
        cid_str = str(meta["canonical_match_id"]) if meta["canonical_match_id"] else "takım-eşleşmeli"
        lines.append(f"- `{meta['filename']}` -> {label} ({date_str}, match_id={cid_str})")
    lines.append(
        "ÖNEMLİ KURAL: Bu dosyalardan herhangi biri analiz edilen aday maçlarla eşleşiyorsa, "
        "tüm eşleşen takımları TEK BİR `query_tactical_rag_batch(queries=[...])` çağrısında "
        "topluca sorgula (tek tek 16-18 ayrı RAG çağrısı yapma)!\n\n"
    )
    return "\n".join(lines)


def warm_local_semantic_cache(
    previews_dir: str | Path | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Docker/PostgreSQL olmadan tüm `.txt`/`.md` dosyalarını `.semantic_cache.json`'a önceden hazırlar."""
    base = Path(previews_dir) if previews_dir is not None else DEFAULT_PREVIEWS_DIR
    files = discover_preview_files(base)
    cache_path = base / SEMANTIC_CACHE_FILENAME
    if force and cache_path.is_file():
        cache_path.unlink(missing_ok=True)
    cache = _load_json_file(cache_path)

    embedder = EmbeddingService()
    splitter = SemanticSplitter()
    dummy_qvec = embedder.embed_text("injuries tactics motivation form lineup")

    warmed_files = 0
    skipped_cached = 0
    for meta in files:
        teams = meta.get("teams") or []
        if not teams:
            continue
        all_cached = all(
            isinstance(cache.get(f"{meta['sha256']}|{canonical_team_key(t)}"), dict)
            for t in teams
        )
        if all_cached and not force:
            skipped_cached += 1
            continue
        query_local_preview_semantic_rag(
            match_id=meta.get("canonical_match_id") or 0,
            team_name=teams[0],
            query_vector=dummy_qvec,
            embedder=embedder,
            splitter=splitter,
            previews_dir=base,
        )
        cache = _load_json_file(cache_path)
        warmed_files += 1

    return {
        "status": "ok",
        "files_found": len(files),
        "warmed_files": warmed_files,
        "skipped_already_cached": skipped_cached,
        "cached_team_entries": len(cache),
        "cache_path": str(cache_path),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="`match_previews/` içindeki manuel .txt/.md maç önü dosyalarını semantik RAG'a yükler."
    )
    parser.add_argument(
        "--dir",
        default=str(DEFAULT_PREVIEWS_DIR),
        help=f"Taranacak önizleme klasörü (varsayılan: {DEFAULT_PREVIEWS_DIR}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Değişmemiş dosyaları da yeniden parçalayıp yazar.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Gemini/PostgreSQL çağrısı yapmadan bulunan dosyaları ve canonical_match_id değerlerini listeler.",
    )
    parser.add_argument(
        "--warm-local",
        action="store_true",
        help="PostgreSQL gerekmeden tüm dosyaları yerel `.semantic_cache.json` vektör önbelleğine hazırlar.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _parse_args()
    if args.warm_local:
        summary = warm_local_semantic_cache(previews_dir=args.dir, force=args.force)
    else:
        summary = sync_previews_folder(
            previews_dir=args.dir,
            force=args.force,
            dry_run=args.dry_run,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary.get("status") != "ok":
        raise SystemExit(1)
