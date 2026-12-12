"""2-3 Gol Analiz Sub-Agent Sistemi için CLI / terminal çalıştırma betiği.

Kullanım örnekleri:
    # İnteraktif mod (tarih aralığı ve ligleri sorar)
    python3 main.py

    # Argümanlarla doğrudan çalıştırma
    python3 main.py --date-from 2026-11-28 --date-to 2026-11-30 --leagues 39,203,140
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import uuid
from datetime import date, timedelta

from goal_2_3_agent.api_football import DEFAULT_TARGET_LEAGUES, _load_env_file

APP_NAME = "goal_2_3_agent"
USER_ID = "local_analyst"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Google ADK tabanlı 2-3 Gol Analiz Pipeline çalıştırıcısı."
    )
    parser.add_argument(
        "--date-from",
        dest="date_from",
        help="Başlangıç tarihi (YYYY-MM-DD). Verilmezse interaktif sorulur.",
    )
    parser.add_argument(
        "--date-to",
        dest="date_to",
        help="Bitiş tarihi (YYYY-MM-DD). Verilmezse interaktif sorulur.",
    )
    parser.add_argument(
        "--leagues",
        dest="leagues",
        help=(
            "Virgülle ayrılmış API-Football lig ID'leri (ör. 39,203,140). "
            "Boş bırakılırsa Top 10 Avrupa Ligi + Süper Lig kullanılır."
        ),
    )
    parser.add_argument(
        "--season",
        dest="season",
        type=int,
        default=None,
        help="Opsiyonel sezon başlangıç yılı (ör. 2026).",
    )
    return parser.parse_args()


def _parse_league_ids(raw: str | None) -> list[int]:
    if not raw or not raw.strip():
        return []
    ids: list[int] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        try:
            ids.append(int(cleaned))
        except ValueError:
            print(f"Uyarı: '{cleaned}' geçerli bir lig ID'si değil, atlanıyor.")
    return sorted(set(ids))


def _collect_inputs(args: argparse.Namespace) -> tuple[str, str, list[int], int | None]:
    default_from = date.today().isoformat()
    # API-Football ücretsiz planı dün–bugün–yarın (+/- 1 gün) aralığına izin verir
    default_to = (date.today() + timedelta(days=1)).isoformat()

    if args.date_from and args.date_to:
        return args.date_from, args.date_to, _parse_league_ids(args.leagues), args.season

    print("\n=== 2-3 Gol Analiz Sistemi (Google ADK) ===")
    print("Varsayılan hedef ligler:")
    for lid, lname in DEFAULT_TARGET_LEAGUES.items():
        print(f"  - {lid}: {lname}")
    print()

    date_from = args.date_from or input(f"Başlangıç tarihi [YYYY-MM-DD] ({default_from}): ").strip() or default_from
    date_to = args.date_to or input(f"Bitiş tarihi [YYYY-MM-DD] ({default_to}): ").strip() or default_to

    if args.leagues is not None:
        league_ids = _parse_league_ids(args.leagues)
    else:
        raw_leagues = input(
            "Belirli lig ID'leri (virgülle ayırın, ör. 39,203 — tüm varsayılanlar için boş bırakın): "
        ).strip()
        league_ids = _parse_league_ids(raw_leagues)

    return date_from, date_to, league_ids, args.season


def _build_user_prompt(
    date_from: str,
    date_to: str,
    league_ids: list[int],
    season: int | None,
) -> str:
    if league_ids:
        league_text = f"Yalnızca şu API-Football lig ID'lerini analiz et: {league_ids}."
    else:
        league_text = (
            "Varsayılan hedef ligleri (Top 10 Avrupa Ligi + Süper Lig + UCL + UEL) analiz et."
        )
    season_text = f" Sezon: {season}." if season is not None else ""
    return (
        f"{date_from} ile {date_to} tarihleri arasındaki maçlar için 2-3 Gol analizi yap. "
        f"{league_text}{season_text} "
        "Kota korumalı ön eleme uygula, en güçlü adayları sırala ve yüksek kaos riskli "
        "maçları açıkça uyar."
    )


async def run_analysis(user_prompt: str) -> None:
    try:
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types
    except ImportError as exc:
        print(
            "Hata: 'google-adk' paketi kurulu değil.\n"
            "Kurulum için: pip install google-adk python-dotenv",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    from goal_2_3_agent.agent import root_agent

    session_service = InMemorySessionService()
    session_id = f"session_{uuid.uuid4().hex[:8]}"
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )

    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    content = types.Content(
        role="user",
        parts=[types.Part(text=user_prompt)],
    )

    print(f"\n[İstek]: {user_prompt}\n", flush=True)
    print("Pipeline başlatılıyor (fixture -> research -> quant -> synthesizer)...\n", flush=True)

    final_report_chunks: list[str] = []
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=content,
    ):
        author = getattr(event, "author", None) or "agent"
        if event.content and event.content.parts:
            for part in event.content.parts:
                fn_call = getattr(part, "function_call", None)
                if fn_call:
                    print(f"  -> [{author}] tool çağrısı: {fn_call.name}({fn_call.args})", flush=True)
                fn_resp = getattr(part, "function_response", None)
                if fn_resp:
                    resp_preview = str(fn_resp.response)[:180]
                    print(f"  <- [{author}] tool yanıtı: {fn_resp.name} -> {resp_preview}", flush=True)

            text_parts = [
                p.text
                for p in event.content.parts
                if getattr(p, "text", None) and not getattr(p, "thought", False)
            ]
            if text_parts:
                combined = "\n".join(text_parts).strip()
                if combined:
                    print(f"\n{'=' * 60}\n[{author}]\n{'=' * 60}\n{combined}\n", flush=True)
                    if author == "lead_synthesizer_agent":
                        final_report_chunks.append(combined)

    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )
    if session and session.state.get("final_2_3_goal_report") and not final_report_chunks:
        print(f"\n{'=' * 60}\n[FINAL 2-3 GOL RAPORU]\n{'=' * 60}", flush=True)
        print(session.state["final_2_3_goal_report"], flush=True)


def main() -> None:
    _load_env_file()
    args = _parse_args()

    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    pro_model = os.getenv("PRO_MODEL", "").strip()
    flash_model = os.getenv("FLASH_MODEL", "").strip()
    uses_gemini = (not pro_model or "/" not in pro_model) or (not flash_model or "/" not in flash_model)
    uses_openrouter = pro_model.startswith("openrouter/") or flash_model.startswith("openrouter/")

    if uses_gemini and (not google_key or google_key == "your_google_api_key_here"):
        print(
            "Uyarı: GOOGLE_API_KEY .env dosyasında tanımlı değil. "
            "Lütfen goal_2_3_agent/.env dosyasına GOOGLE_API_KEY ekleyin.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if uses_openrouter and (not openrouter_key or openrouter_key == "your_openrouter_api_key_here"):
        print(
            "Uyarı: OpenRouter modeli seçildi ancak OPENROUTER_API_KEY tanımlı değil. "
            "Lütfen https://openrouter.ai/keys adresinden ücretsiz anahtar alıp "
            "goal_2_3_agent/.env dosyasına ekleyin.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    api_football_key = os.getenv("API_FOOTBALL_KEY", "").strip()
    if not api_football_key or api_football_key == "your_api_football_key_here":
        print(
            "Bilgi: API_FOOTBALL_KEY henüz ayarlanmamış. "
            "fixture_agent API-Football'dan veri çekerken anahtar eksik uyarısı dönecektir."
        )

    date_from, date_to, league_ids, season = _collect_inputs(args)
    user_prompt = _build_user_prompt(date_from, date_to, league_ids, season)
    asyncio.run(run_analysis(user_prompt))


if __name__ == "__main__":
    main()
