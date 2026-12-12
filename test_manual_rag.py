"""`manual_rag.py` klasör tabanlı manuel `.txt`/`.md` semantik RAG hattı birim testleri."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import manual_rag
from goal_2_3_agent import tools as tools_module
from goal_2_3_agent.espn_stats import compute_canonical_match_id
from ingestion import SemanticChunk


def test_parse_filename_and_header_metadata() -> None:
    m1 = manual_rag.parse_filename_metadata("2026-12-10_Fenerbahce_vs_Lyon.txt")
    assert m1 == {"match_date": "2026-12-10", "home_team": "Fenerbahce", "away_team": "Lyon"}

    m2 = manual_rag.parse_filename_metadata("20261210_Galatasaray_-_AZ_Alkmaar.md")
    assert m2 == {"match_date": "2026-12-10", "home_team": "Galatasaray", "away_team": "AZ Alkmaar"}

    m3 = manual_rag.parse_filename_metadata("uel_notlari.md")
    assert m3 == {"match_date": None, "home_team": "", "away_team": ""}

    header_doc = (
        "---\n"
        "Tarih: 2026-12-10\n"
        "Ev: Fenerbahçe\n"
        "Deplasman: Olympique Lyonnais\n"
        "---\n\n"
        "Fenerbahçe'de Fred cezalı, orta saha direnci düşebilir."
    )
    hmeta, body = manual_rag.parse_header_metadata(header_doc)
    assert hmeta["match_date"] == "2026-12-10"
    assert hmeta["home_team"] == "Fenerbahçe"
    assert hmeta["away_team"] == "Olympique Lyonnais"
    assert "Fred cezalı" in body
    assert "Tarih:" not in body


def test_discover_and_sync_previews_folder_with_manifest_hash() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pdir = Path(tmp)
        # Yok sayılması gereken dosyalar (boş şablon dâhil)
        (pdir / "README_KULLANIM.md").write_text("kullanım rehberi", encoding="utf-8")
        (pdir / "_taslak.txt").write_text("taslak", encoding="utf-8")
        (pdir / "2026-12-08_Arsenal_vs_Real_Madrid.md").write_text(
            "---\nTarih: 2026-12-08\nEv: Arsenal\nDeplasman: Real Madrid\n---\n\n"
            "<!-- UEFA Press Kit metnini bu satırın altına yapıştır -->\n",
            encoding="utf-8",
        )
        (pdir / "processed").mkdir()
        (pdir / "processed" / "2026-12-01_A_vs_B.txt").write_text("eski", encoding="utf-8")

        # Geçerli kullanıcı dosyası
        preview_file = pdir / "2026-12-10_Fenerbahce_vs_Lyon.md"
        preview_file.write_text(
            "UEFA Press Kit: Fenerbahçe'de Fred cezalı, Lyon yüksek presle oynayacak.",
            encoding="utf-8",
        )

        discovered = manual_rag.discover_preview_files(pdir)
        assert len(discovered) == 1
        expected_id = compute_canonical_match_id("2026-12-10", "Fenerbahce", "Lyon")
        assert discovered[0]["canonical_match_id"] == expected_id
        assert discovered[0]["teams"] == ["Fenerbahce", "Lyon"]

        banner = manual_rag.format_available_previews_banner(pdir)
        assert "2026-12-10_Fenerbahce_vs_Lyon.md" in banner
        assert str(expected_id) in banner

        ingest_calls: list[dict] = []

        def fake_ingest(match_id: int, team: str, raw_text: str, **kwargs: object) -> dict:
            ingest_calls.append({"match_id": match_id, "team": team, "raw_text": raw_text})
            return {"status": "ok", "match_id": match_id, "team": team, "inserted_count": 3}

        with patch.object(manual_rag, "ingest_match_data", side_effect=fake_ingest):
            first_run = manual_rag.sync_previews_folder(
                pdir,
                splitter=MagicMock(),
                embedder=MagicMock(),
                repository=MagicMock(),
            )
            assert first_run["status"] == "ok"
            assert first_run["ingested_files"] == 1
            assert first_run["chunks_inserted"] == 6
            assert len(ingest_calls) == 2

            # Değişmeyen dosya ikinci çalıştırmada atlanmalı
            second_run = manual_rag.sync_previews_folder(
                pdir,
                splitter=MagicMock(),
                embedder=MagicMock(),
                repository=MagicMock(),
            )
            assert second_run["ingested_files"] == 0
            assert second_run["skipped_unchanged"] == 1
            assert len(ingest_calls) == 2

            # Dosya düzenlenince hash değişip otomatik yeniden işlenmeli
            preview_file.write_text(
                "Güncelleme: Fred cezalı, ayrıca Szymanski hafif sakat.",
                encoding="utf-8",
            )
            third_run = manual_rag.sync_previews_folder(
                pdir,
                splitter=MagicMock(),
                embedder=MagicMock(),
                repository=MagicMock(),
            )
            assert third_run["ingested_files"] == 1
            assert len(ingest_calls) == 4


def test_query_tactical_rag_falls_back_to_local_manual_semantic_rag_when_db_offline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pdir = Path(tmp)
        (pdir / "2026-12-10_Fenerbahce_vs_Lyon.txt").write_text(
            "UEFA Press Kit Özeti:\n"
            "Sakatlar: Fred kırmızı kart cezalısı, İsmail Yüksek sakat.\n"
            "Taktik: Fenerbahçe kompakt 4-2-3-1 ile geçiş oyunu oynayacak.\n"
            "Motivasyon: İlk 8 için galibiyet şart.",
            encoding="utf-8",
        )
        expected_id = compute_canonical_match_id("2026-12-10", "Fenerbahce", "Lyon")

        fake_splitter = MagicMock()
        fake_splitter.split.return_value = (
            [
                SemanticChunk("injuries", "Fred kırmızı kart cezalısı, İsmail Yüksek sakat."),
                SemanticChunk("tactics", "Fenerbahçe kompakt 4-2-3-1 ile geçiş oyunu oynayacak."),
                SemanticChunk("motivation", "İlk 8 için galibiyet şart."),
            ],
            [],
        )

        # Sakatlık sorgusu -> injuries vektörüne en yakın ([1, 0, 0, ...])
        def fake_embed(text: str) -> list[float]:
            low = text.lower()
            if "sakat" in low or "fred" in low or "cezal" in low:
                return [1.0, 0.0, 0.0] + [0.0] * 765
            if "taktik" in low or "4-2-3-1" in low:
                return [0.0, 1.0, 0.0] + [0.0] * 765
            return [0.0, 0.0, 1.0] + [0.0] * 765

        fake_embedder = MagicMock()
        fake_embedder.embed_text.side_effect = fake_embed
        fake_embedder.last_model_used = "gemini-embedding-001"

        with (
            patch.object(manual_rag, "DEFAULT_PREVIEWS_DIR", pdir),
            patch.object(manual_rag, "_is_postgres_reachable", return_value=False),
            patch.object(manual_rag, "SemanticSplitter", return_value=fake_splitter),
            patch.object(tools_module, "_get_rag_embedder", return_value=fake_embedder),
            patch.object(
                tools_module,
                "_invoke_get_tactical_context_via_toolbox",
                side_effect=ConnectionRefusedError("toolbox kapalı"),
            ),
            patch.object(
                tools_module,
                "_query_tactical_context_direct_postgres",
                side_effect=RuntimeError("postgres kapalı"),
            ),
        ):
            # 1. Sorgu: sakatlık odaklı -> injuries 1. sırada gelmeli
            res1 = tools_module.query_tactical_rag(
                match_id=expected_id,
                team_name="Fenerbahçe",
                query_text="sakat ve cezalı oyuncular kimler",
            )
            assert res1["status"] == "ok"
            assert res1["backend_used"] == "local_manual_semantic_rag"
            assert res1["source_files"] == ["2026-12-10_Fenerbahce_vs_Lyon.txt"]
            assert res1["chunks"][0]["chunk_type"] == "injuries"
            assert "Fred" in res1["context_text"]
            assert fake_splitter.split.call_count == 1

            # 2. Sorgu: taktik odaklı -> .semantic_cache.json'dan gelmeli (splitter tekrar çağrılmamalı!)
            res2 = tools_module.query_tactical_rag(
                match_id=expected_id,
                team_name="Fenerbahçe",
                query_text="taktik formasyon ve oyun planı",
            )
            assert res2["status"] == "ok"
            assert res2["chunks"][0]["chunk_type"] == "tactics"
            assert fake_splitter.split.call_count == 1  # Önbellek isabeti!


def test_rag_switch_parser_callbacks_and_dynamic_instructions() -> None:
    from types import SimpleNamespace
    from goal_2_3_agent import agent as agent_module

    # 1. Türkçe ve İngilizce kapatma/açma komutları ("rag kullanma" asla "rag kullan" ile çakışmamalı!)
    for off_msg in (
        "bugünün maçları nedir rag kullanma",
        "Bugünün UCL maçlarını analiz et (RAG kapalı)",
        "ragsız sadece istatistiklerle analiz et",
        "bugünün maçları --no-rag",
        "bugünün maçları rag=off",
    ):
        enabled, _ = agent_module.parse_rag_switch_from_text(off_msg, default_enabled=True)
        assert enabled is False, f"OFF bekleniyordu: {off_msg}"

    for on_msg in (
        "bugünün maçları rag kullan",
        "bugünün maçları rag açık olsun",
        "raglı analiz yap",
        "bugünün maçları rag=on",
    ):
        enabled, _ = agent_module.parse_rag_switch_from_text(on_msg, default_enabled=False)
        assert enabled is True, f"ON bekleniyordu: {on_msg}"

    # 2. Komut yoksa varsayılan devreye girmeli
    assert agent_module.parse_rag_switch_from_text("bugünün UCL maçları", default_enabled=True)[0] is True
    assert agent_module.parse_rag_switch_from_text("bugünün UCL maçları", default_enabled=False)[0] is False

    # 3. ADK context + before_tool_callback sert kilit kontrolü
    def _fake_ctx(text: str) -> SimpleNamespace:
        return SimpleNamespace(
            user_content=SimpleNamespace(parts=[SimpleNamespace(text=text)]),
            state={
                "candidate_fixtures": "Arsenal vs Real Madrid",
                "match_research_notes": "Notlar",
                "math_evaluations": "Sonuçlar",
            },
        )

    rag_tool = SimpleNamespace(name="query_tactical_rag")
    rag_batch_tool = SimpleNamespace(name="query_tactical_rag_batch")
    tm_tool = SimpleNamespace(name="get_matches_injuries_transfermarkt")

    ctx_off = _fake_ctx("bugünün UCL maçlarını analiz et, rag kullanma")
    ctx_on = _fake_ctx("bugünün UCL maçlarını analiz et")

    # RAG KAPALI -> hem tekil hem toplu query_tactical_rag* engellenmeli, Transfermarkt çalışmalı
    blocked = agent_module._rag_switch_before_tool_callback(
        rag_tool, {"match_id": 123, "team_name": "Arsenal"}, ctx_off
    )
    blocked_batch = agent_module._rag_switch_before_tool_callback(
        rag_batch_tool, {"queries": [{"match_id": 123, "team_name": "Arsenal"}]}, ctx_off
    )
    assert isinstance(blocked, dict) and blocked["status"] == "disabled_by_switch"
    assert isinstance(blocked_batch, dict) and blocked_batch["status"] == "disabled_by_switch"
    assert agent_module._rag_switch_before_tool_callback(tm_tool, {}, ctx_off) is None

    # RAG AÇIK -> serbest bırakılmalı (None döner)
    assert agent_module._rag_switch_before_tool_callback(rag_tool, {"match_id": 123}, ctx_on) is None
    assert agent_module._rag_switch_before_tool_callback(rag_batch_tool, {"queries": []}, ctx_on) is None

    # Dinamik yönergeler: KAPALI iken Press Kit listesi gizlenmeli; AÇIK iken 18 dosya görünmeli
    res_instr_off = agent_module._research_instruction(ctx_off)
    assert "[RAG ŞALTERİ: KAPALI" in res_instr_off
    assert "[MANUEL MAÇ ÖNÜ RAG DOSYALARI MEVCUT (`match_previews/`)]" not in res_instr_off
    assert "2026-12-08_Barcelona_vs_Manchester_City.md" not in res_instr_off

    res_instr_on = agent_module._research_instruction(ctx_on)
    assert "[RAG ŞALTERİ: AÇIK" in res_instr_on
    assert "[MANUEL MAÇ ÖNÜ RAG DOSYALARI MEVCUT (`match_previews/`)]" in res_instr_on
    assert "2026-12-08_Barcelona_vs_Manchester_City.md" in res_instr_on
    assert "2026-12-09_VfB_Stuttgart_vs_Lille.md" in res_instr_on

    # Synthesizer yönergesi de şalter durumunu açıkça taşımalı
    assert "RAG ŞALTERİ DURUMU: KAPALI" in agent_module._synthesizer_instruction(ctx_off)
    assert "RAG ŞALTERİ DURUMU: AÇIK" in agent_module._synthesizer_instruction(ctx_on)


if __name__ == "__main__":
    test_parse_filename_and_header_metadata()
    test_discover_and_sync_previews_folder_with_manifest_hash()
    test_query_tactical_rag_falls_back_to_local_manual_semantic_rag_when_db_offline()
    test_rag_switch_parser_callbacks_and_dynamic_instructions()
    print("Tüm manuel klasör semantik RAG testleri başarıyla geçti!")
