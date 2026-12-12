"""2-3 Gol Analiz Sub-Agent Sistemi — Kota-Optimize Google ADK SequentialAgent.

Mimari (toplam ~7–8 Gemini isteği / tam çalışma):
    root_agent (SequentialAgent)
     ├── 1. fixture_agent          -> output_key: "candidate_fixtures"   (2–3 istek)
     ├── 2. research_agent         -> output_key: "match_research_notes" (2 istek, toplu DuckDuckGo)
     ├── 3. quant_analyst_agent    -> output_key: "math_evaluations"     (2 istek, toplu deterministik)
     └── 4. lead_synthesizer_agent -> output_key: "final_2_3_goal_report" (1 istek)
"""

from __future__ import annotations

import os
import re
from typing import Any

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.google_llm import Gemini
from google.genai import types

from .api_football import (
    _load_env_file,
    get_candidate_fixtures,
    get_current_date,
    get_matches_stats_bundle,
)
from .prompts import (
    FIXTURE_PROMPT,
    QUANT_PROMPT,
    RESEARCH_PROMPT_TEMPLATE,
    SYNTHESIZER_PROMPT,
)
from .tools import (
    evaluate_matches_batch,
    query_tactical_rag_batch,
)
from .transfermarkt import get_matches_injuries_transfermarkt
from .web_search import duckduckgo_batch_search

# .env dosyasındaki API anahtarlarını ve model tercihlerini yükle
_load_env_file()

# Geçici Google sunucu yoğunluklarına (500/503/504) karşı dengeli retry.
# 429 dahil edilmez ki kota dolduğunda gereksiz 6 tekrar atıp kotayı/zamanı yakmasın.
RETRY_OPTIONS = types.HttpRetryOptions(
    attempts=4,
    initial_delay=1.5,
    max_delay=10.0,
    exp_base=2.0,
    http_status_codes=[500, 503, 504],
)

# Hızlı adımlar için FLASH_MODEL, derin araştırma ve sentez için PRO_MODEL.
# Model adı "provider/model" biçimindeyse (ör. "openrouter/...", "groq/...", "mistral/...")
# otomatik olarak ADK LiteLlm sarmalayıcısı; "gemini-..." ise yerel Gemini sarmalayıcısı kullanılır.
def _build_model(model_name: str):
    clean = (model_name or "").strip()
    if "/" in clean:
        from google.adk.models.lite_llm import LiteLlm

        kwargs: dict[str, object] = {"num_retries": 3, "timeout": 120}
        if clean.startswith("openrouter/"):
            kwargs["extra_headers"] = {
                "HTTP-Referer": "https://github.com/neuropitch/neuropitch",
                "X-Title": "NeuroPitch Multi-Agent Engine",
            }
        return LiteLlm(model=clean, **kwargs)
    return Gemini(model=clean, retry_options=RETRY_OPTIONS)


FLASH_MODEL = _build_model(
    os.getenv("FLASH_MODEL", "openrouter/nvidia/nemotron-3.5-lightning:free")
)
PRO_MODEL = _build_model(
    os.getenv("PRO_MODEL", "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free")
)


def _date_banner() -> str:
    """Güncel tarihi ek bir LLM tool turu harcamadan prompt'a enjekte eder."""
    info = get_current_date()
    return (
        f"[GÜNCEL SİSTEM TARİHİ] Bugün: {info['today']} ({info['weekday']}) | "
        f"Dün: {info['yesterday']} | Yarın: {info['tomorrow']} | "
        f"Tahmini Sezon: {info['inferred_season']} | "
        f"API-Football Ücretsiz Plan Penceresi: {info['free_plan_window']}\n\n"
    )


def _fixture_instruction(_ctx: ReadonlyContext) -> str:
    return _date_banner() + FIXTURE_PROMPT


_TR_LOWER_MAP = str.maketrans(
    {"I": "i", "İ": "i", "ı": "i", "Ğ": "g", "ğ": "g", "Ü": "u", "ü": "u", "Ş": "s", "ş": "s", "Ö": "o", "ö": "o", "Ç": "c", "ç": "c"}
)

# Önce KAPATMA kalıpları kontrol edilir ("rag kullanma" içinde "rag kullan" geçtiği için öncelik kritiktir!)
_RAG_OFF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brag\s*kullanma(?:yin|yiniz|dan)?\b"),
    re.compile(r"\brag\s*kapal[iı]\b"),
    re.compile(r"\brags[iı]z\b"),
    re.compile(r"\brag\s*(?:yok|olmadan|haric|devre\s*disi|pas\s*gec|atma|acma)\b"),
    re.compile(r"(?:^|[\s,(])(?:--)?no[-_\s]?rag\b"),
    re.compile(r"\bwithout\s+rag\b"),
    re.compile(r"\brag\s*[:=]\s*(?:off|false|0|no|kapali)\b"),
    re.compile(r"\brag\s+off\b"),
)

_RAG_ON_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brag\s*kullan(?:in|iniz)?\b"),
    re.compile(r"\brag\s*ac[iı]k\b"),
    re.compile(r"\bragl[iı]\b"),
    re.compile(r"\bwith\s+rag\b"),
    re.compile(r"(?:^|[\s,(])--rag\b"),
    re.compile(r"\brag\s*[:=]\s*(?:on|true|1|yes|acik)\b"),
    re.compile(r"\brag\s+on\b"),
)


def _normalize_switch_text(text: str) -> str:
    return (text or "").translate(_TR_LOWER_MAP).lower().strip()


def _extract_user_text(ctx: Any) -> str:
    """ADK `ReadonlyContext` veya `ToolContext` içindeki son kullanıcı mesajını çıkarır."""
    user_content = getattr(ctx, "user_content", None)
    parts = getattr(user_content, "parts", None) or []
    chunks = [str(getattr(part, "text", "") or "").strip() for part in parts]
    return " ".join(c for c in chunks if c).strip()


def parse_rag_switch_from_text(
    user_text: str,
    default_enabled: bool | None = None,
) -> tuple[bool, str]:
    """Kullanıcı mesajından ve `.env` varsayılanından kesin RAG şalteri durumunu çözer."""
    norm = _normalize_switch_text(user_text)
    for pat in _RAG_OFF_PATTERNS:
        m = pat.search(norm)
        if m:
            return False, f"Kullanıcı komutuyla kapatıldı ('{m.group(0).strip()}')"
    for pat in _RAG_ON_PATTERNS:
        m = pat.search(norm)
        if m:
            return True, f"Kullanıcı komutuyla açıldı ('{m.group(0).strip()}')"

    if default_enabled is None:
        env_raw = os.getenv("RAG_ENABLED", "true").strip().lower()
        default_enabled = env_raw not in {"0", "false", "off", "no", "kapali", "kapalı"}

    return (
        bool(default_enabled),
        "Varsayılan açık (RAG_ENABLED=true)" if default_enabled else "Varsayılan kapalı (RAG_ENABLED=false)",
    )


def resolve_rag_switch(ctx: Any) -> tuple[bool, str]:
    """ADK context üzerinden o tur için RAG'ın açık/kapalı durumunu döndürür."""
    return parse_rag_switch_from_text(_extract_user_text(ctx))


def _rag_switch_before_tool_callback(
    tool: Any,
    args: dict[str, Any],
    tool_context: Any,
) -> dict[str, Any] | None:
    """Sert Python şalteri: RAG kapalıysa LLM istese bile `query_tactical_rag*` çalışmaz."""
    tool_name = str(getattr(tool, "name", "") or getattr(tool, "__name__", ""))
    if tool_name not in {"query_tactical_rag", "query_tactical_rag_batch"}:
        return None

    rag_enabled, reason = resolve_rag_switch(tool_context)
    if rag_enabled:
        return None

    return {
        "status": "disabled_by_switch",
        "backend_used": "disabled",
        "rag_enabled": False,
        "reason": reason,
        "match_id": args.get("match_id"),
        "team_name": args.get("team_name"),
        "chunks": [],
        "results": [],
        "context_text": (
            f"RAG şalteri bu analiz için KAPALI ({reason}). Press Kit / vektör veritabanı "
            "sorgulanmadı; analize yalnızca istatistik, Transfermarkt ve web verileriyle devam et."
        ),
    }


def _manual_previews_banner() -> str:
    """`match_previews/` klasöründe kullanıcının bıraktığı .txt/.md dosyası varsa ajana bildirir."""
    try:
        from .tools import _ensure_project_root_on_path

        _ensure_project_root_on_path()
        import manual_rag

        return manual_rag.format_available_previews_banner()
    except Exception:
        return ""


def _research_instruction(ctx: ReadonlyContext) -> str:
    candidate_fixtures = str(ctx.state.get("candidate_fixtures") or "Henüz fikstür verisi yok.")
    rag_enabled, reason = resolve_rag_switch(ctx)
    if rag_enabled:
        rag_banner = (
            f"[RAG ŞALTERİ: AÇIK | {reason}]\n"
            + _manual_previews_banner()
        )
    else:
        rag_banner = (
            f"[RAG ŞALTERİ: KAPALI — SAF İSTATİSTİK + TRANSFERMARKT MODU | {reason}]\n"
            "MUTLAK KURAL: Kullanıcı bu analiz için RAG / Press Kit kullanımını KAPATTI. "
            "`query_tactical_rag_batch` aracını KESİNLİKLE ÇAĞIRMA (çağırsan bile sistem tarafından "
            "engellenecektir). Analizi yalnızca `get_matches_injuries_transfermarkt` ve gerekirse "
            "`duckduckgo_batch_search` ile tamamla.\n\n"
        )
    return (
        _date_banner()
        + rag_banner
        + RESEARCH_PROMPT_TEMPLATE.replace("__CANDIDATE_FIXTURES__", candidate_fixtures)
    )


def _synthesizer_instruction(ctx: ReadonlyContext) -> str:
    rag_enabled, reason = resolve_rag_switch(ctx)
    status_label = "AÇIK (Press Kit / Semantik RAG Aktif)" if rag_enabled else "KAPALI (Saf İstatistik + Transfermarkt Modu)"
    rag_banner = (
        f"[RAG ŞALTERİ DURUMU: {status_label} | {reason}]\n"
        "ÖNEMLİ: Raporun en üstüne tek satırda `> **RAG Şalteri:** ...` bilgisini ekle ve "
        "6. Veri Doğrulama bölümünde RAG AÇIK ise hangi Press Kit / RAG dosyalarının kullanıldığını, "
        "RAG KAPALI ise 'RAG kullanılmadı (Saf Veri Modu)' notunu açıkça yaz.\n\n"
    )
    rendered = (
        SYNTHESIZER_PROMPT
        .replace("{candidate_fixtures}", str(ctx.state.get("candidate_fixtures") or "Veri yok."))
        .replace("{match_research_notes}", str(ctx.state.get("match_research_notes") or "Veri yok."))
        .replace("{math_evaluations}", str(ctx.state.get("math_evaluations") or "Veri yok."))
    )
    return rag_banner + rendered


fixture_agent = LlmAgent(
    name="fixture_agent",
    model=FLASH_MODEL,
    description=(
        "Hedef liglerdeki fikstürü çeker, en fazla 3-4 aday maçı ön eler ve "
        "istatistiklerini tek toplu tool çağrısıyla derler."
    ),
    instruction=_fixture_instruction,
    tools=[
        get_candidate_fixtures,
        get_matches_stats_bundle,
    ],
    output_key="candidate_fixtures",
)

research_agent = LlmAgent(
    name="research_agent",
    model=PRO_MODEL,
    description=(
        "Tüm aday maçların güncel sakat ve cezalı listelerini doğrudan Transfermarkt "
        "(`get_matches_injuries_transfermarkt`) üzerinden, taktik/Press Kit bağlamını ise "
        "tek toplu `query_tactical_rag_batch` çağrısıyla çeker."
    ),
    instruction=_research_instruction,
    before_tool_callback=_rag_switch_before_tool_callback,
    tools=[
        get_matches_injuries_transfermarkt,
        query_tactical_rag_batch,
        duckduckgo_batch_search,
    ],
    output_key="match_research_notes",
)

quant_analyst_agent = LlmAgent(
    name="quant_analyst_agent",
    model=FLASH_MODEL,
    description=(
        "Sıfır LLM matematiği ilkesiyle tüm aday maçları tek toplu deterministik "
        "tool çağrısında (`evaluate_matches_batch`) hesaplar."
    ),
    instruction=QUANT_PROMPT,
    tools=[evaluate_matches_batch],
    output_key="math_evaluations",
)

lead_synthesizer_agent = LlmAgent(
    name="lead_synthesizer_agent",
    model=PRO_MODEL,
    description=(
        "Önceki 3 ajanın state verilerini harmanlayarak en güçlü 2-3 gol adaylarını "
        "sıralayan ve yüksek kaos/kopma riskli maçları uyaran final raporunu yazar."
    ),
    instruction=_synthesizer_instruction,
    tools=[],
    output_key="final_2_3_goal_report",
)

root_agent = SequentialAgent(
    name="goal_2_3_analysis_pipeline",
    description=(
        "Top 10 Avrupa Ligi, Süper Lig ve UEFA kupaları için kota-optimize, "
        "deterministik Dixon-Coles tabanlı 2-3 Gol Analiz SequentialAgent hattı."
    ),
    sub_agents=[
        fixture_agent,
        research_agent,
        quant_analyst_agent,
        lead_synthesizer_agent,
    ],
)
