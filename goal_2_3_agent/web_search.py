"""Ücretsiz DuckDuckGo web arama FunctionTool modülü (`research_agent` için)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

MAX_SNIPPET_CHARS = 280
MAX_BATCH_QUERIES = 8

try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS  # type: ignore[no-redef]
    except ImportError:
        DDGS = None  # type: ignore[assignment]


def duckduckgo_search(query: str, max_results: int = 5) -> dict[str, Any]:
    """DuckDuckGo üzerinden güncel maç, sakatlık, kadro, hakem ve istatistik araması yapar.

    Google AI Studio Free Tier'da yerleşik `google_search` Grounding kotasına
    takılmadan ücretsiz web araması yapmak için kullanılır.

    Args:
        query: Aranacak kısa ve net sorgu metni (ör. `"Galatasaray injuries lineup November 2026"`).
        max_results: Döndürülecek maksimum sonuç sayısı (varsayılan `5`, 1–10 arası).

    Returns:
        `status`, `query`, `result_count` ve `results` (`title`, `href`, `body`)
        listesini içeren sözlük.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return {
            "status": "error",
            "error": "Arama sorgusu boş olamaz.",
            "query": "",
            "result_count": 0,
            "results": [],
        }

    if DDGS is None:
        return {
            "status": "error",
            "error": "ddgs paketi kurulu değil. Kurulum için: pip install ddgs",
            "query": clean_query,
            "result_count": 0,
            "results": [],
        }

    safe_max = max(1, min(10, int(max_results)))
    raw_results: list[dict[str, Any]] = []
    last_error: str | None = None

    for backend in ("auto", "yahoo", "bing"):
        try:
            candidate = list(
                DDGS(timeout=10).text(clean_query, max_results=safe_max, backend=backend)
            )
            if candidate:
                raw_results = candidate
                last_error = None
                break
        except Exception as exc:
            last_error = str(exc)
            continue

    if not raw_results and last_error:
        return {
            "status": "error",
            "error": f"DuckDuckGo arama hatası: {last_error}",
            "query": clean_query,
            "result_count": 0,
            "results": [],
        }

    formatted: list[dict[str, str]] = []
    for item in raw_results:
        body = str(item.get("body") or item.get("snippet") or "").strip()
        if len(body) > MAX_SNIPPET_CHARS:
            body = body[:MAX_SNIPPET_CHARS].rstrip() + "..."
        formatted.append(
            {
                "title": str(item.get("title") or "").strip(),
                "href": str(item.get("href") or item.get("link") or "").strip(),
                "body": body,
            }
        )

    return {
        "status": "ok",
        "query": clean_query,
        "result_count": len(formatted),
        "results": formatted,
    }


def duckduckgo_batch_search(
    queries: list[str],
    max_results_per_query: int = 4,
) -> dict[str, Any]:
    """Birden fazla arama sorgusunu tek tool çağrısında paralel olarak çalıştırır.

    Gemini'ye her arama için ayrı API turu atmamak ve token/RPM kotasını korumak
    için en fazla 6 sorguyu paralel yürütür ve özetlenmiş (kısa) sonuçlar döner.

    Args:
        queries: Çalıştırılacak arama sorguları listesi (en fazla 6 sorgu).
        max_results_per_query: Sorgu başına maksimum sonuç sayısı (varsayılan `4`, 1–6).

    Returns:
        `status`, `total_queries` ve her sorgunun sonuçlarını içeren `searches` listesi.
    """
    clean_queries = [str(q).strip() for q in (queries or []) if str(q).strip()][:MAX_BATCH_QUERIES]
    if not clean_queries:
        return {
            "status": "error",
            "error": "En az bir geçerli arama sorgusu verilmelidir.",
            "total_queries": 0,
            "searches": [],
        }

    safe_max = max(1, min(6, int(max_results_per_query)))
    with ThreadPoolExecutor(max_workers=min(4, len(clean_queries))) as executor:
        results = list(
            executor.map(lambda q: duckduckgo_search(q, max_results=safe_max), clean_queries)
        )

    return {
        "status": "ok",
        "total_queries": len(results),
        "searches": results,
    }
