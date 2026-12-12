"""RAG Ingestion & Semantic Splitter modülü için mock tabanlı birim testleri."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import ingestion
from database import EMBEDDING_DIM


def _make_fake_genai_client(
    split_payload: dict[str, str],
    fail_first_splitter_404: bool = False,
    fail_first_embed_404: bool = False,
) -> MagicMock:
    client = MagicMock()

    splitter_calls = {"n": 0}

    def fake_generate_content(model: str, contents: str, config: object) -> SimpleNamespace:
        splitter_calls["n"] += 1
        if fail_first_splitter_404 and splitter_calls["n"] == 1:
            raise RuntimeError("404 NOT_FOUND: model gemini-1.5-flash is no longer available")
        assert ingestion.SEMANTIC_SPLITTER_PROMPT in contents
        return SimpleNamespace(text=json.dumps(split_payload, ensure_ascii=False))

    embed_models_tried: list[str] = []

    def fake_embed_content(model: str, contents: str, config: object) -> SimpleNamespace:
        embed_models_tried.append(model)
        if fail_first_embed_404 and model == "text-embedding-004":
            raise RuntimeError("404 NOT_FOUND: model text-embedding-004 not found")
        vec = [0.001 * ((i % 10) + 1) for i in range(EMBEDDING_DIM)]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vec)])

    client.models.generate_content.side_effect = fake_generate_content
    client.models.embed_content.side_effect = fake_embed_content
    client._embed_models_tried = embed_models_tried
    return client


def test_ingest_match_data_full_pipeline_and_parameterized_sql() -> None:
    fake_client = _make_fake_genai_client(
        split_payload={
            "injuries": "Ön libero Lucas Torreira sarı kart cezalısı, stoper Abdülkerim şüpheli.",
            "tactics": "Ev sahibi 4-2-3-1 ile yüksek ön alan baskısı ve kanat geçişleri planlıyor.",
            "motivation": "Şampiyonluk yarışında kritik iç saha maçı; hafta içi Avrupa maçı öncesi rotasyon riski düşük.",
        },
        fail_first_splitter_404=True,
        fail_first_embed_404=True,
    )

    executed_calls: list[tuple[str, tuple[object, ...]]] = []

    fake_cursor = MagicMock()
    fake_cursor.__enter__.return_value = fake_cursor
    fake_cursor.execute.side_effect = lambda sql, params: executed_calls.append((sql, params))

    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.cursor.return_value = fake_cursor

    fake_psycopg2 = MagicMock()
    fake_psycopg2.connect.return_value = fake_conn

    splitter = ingestion.SemanticSplitter(client=fake_client, model_name="gemini-1.5-flash")
    embedder = ingestion.EmbeddingService(client=fake_client, model_name="text-embedding-004")
    repo = ingestion.MatchContextRepository(
        db_settings={
            "host": "127.0.0.1",
            "port": 5432,
            "dbname": "rag_database",
            "user": "toolbox_user",
            "password": "toolbox_secret_pass",
        }
    )

    with patch.dict(sys.modules, {"psycopg2": fake_psycopg2}):
        result = ingestion.ingest_match_data(
            match_id=12345,
            team="Galatasaray",
            raw_text="Uzun maç önü analiz metni... Torreira cezalı, 4-2-3-1 baskı, şampiyonluk yarışı...",
            splitter=splitter,
            embedder=embedder,
            repository=repo,
        )

    assert result["status"] == "ok", result
    assert result["inserted_count"] == 3
    assert result["chunk_types"] == ["injuries", "tactics", "motivation"]
    # 404 fallback çalışmış ve 2./3. chunk'ta ölü model tekrar denenmemiş olmalı
    assert result["splitter_model_used"] != "gemini-1.5-flash"
    assert result["embedding_model_used"] == "gemini-embedding-001"
    assert fake_client._embed_models_tried == [
        "text-embedding-004",
        "gemini-embedding-001",
        "gemini-embedding-001",
        "gemini-embedding-001",
    ]
    # Tüm SQL çağrıları katı parametrik INSERT olmalı
    assert len(executed_calls) == 3
    for sql, params in executed_calls:
        assert sql == ingestion.INSERT_MATCH_CONTEXT_SQL
        assert params[0] == 12345
        assert params[1] == "galatasaray"
        assert params[2] in ("injuries", "tactics", "motivation")
        assert isinstance(params[3], str) and len(params[3]) > 10
        assert isinstance(params[4], str) and params[4].startswith("[") and params[4].endswith("]")
        assert len(params[4][1:-1].split(",")) == EMBEDDING_DIM


def test_ingest_match_data_handles_empty_and_errors_cleanly() -> None:
    empty_res = ingestion.ingest_match_data(match_id=1, team="Arsenal", raw_text="   ")
    assert empty_res["status"] == "error"
    assert empty_res["inserted_count"] == 0

    bad_team = ingestion.ingest_match_data(match_id=1, team="", raw_text="Some text")
    assert bad_team["status"] == "error"


def test_parse_split_payload_resilient_against_malformed_json() -> None:
    # 1. Sondaki fazla virgül (trailing comma) onarılmalı
    trailing_comma = '{"injuries": "Torreira cezalı", "tactics": "4-2-3-1 pres", "motivation": "Derbi",}'
    parsed_tc = ingestion._parse_split_payload(trailing_comma)
    assert parsed_tc["injuries"] == "Torreira cezalı"
    assert parsed_tc["tactics"] == "4-2-3-1 pres"
    assert parsed_tc["motivation"] == "Derbi"

    # 2. Etrafında serbest metin + markdown çiti + ham satır sonu içeren bozuk JSON
    wrapped_noisy = (
        "İşte JSON çıktısı:\n```json\n"
        '{"injuries": "Sakat yok",\n"tactics": "Kontra atak\nhızlı geçiş", "motivation": "Yüksek",}\n'
        "```\nBaşka bir şey ister misin?"
    )
    parsed_noisy = ingestion._parse_split_payload(wrapped_noisy)
    assert parsed_noisy["injuries"] == "Sakat yok"
    assert "Kontra atak" in parsed_noisy["tactics"]
    assert parsed_noisy["motivation"] == "Yüksek"

    # 3. Kaçışsız bozuk yapıdan regex kurtarma
    broken_recoverable = '{"injuries": "Stoper sakat", "tactics": "4-3-3 dengeli" BROKEN_TAIL'
    parsed_rec = ingestion._parse_split_payload(broken_recoverable)
    assert parsed_rec["injuries"] == "Stoper sakat"
    assert parsed_rec["tactics"] == "4-3-3 dengeli"

    # 4. Tamamen anlamsız / bozuk metin ASLA JSONDecodeError fırlatmamalı
    totally_broken = "Üzgünüm, JSON üretemedim {{{ bozuk"
    parsed_broken = ingestion._parse_split_payload(totally_broken)
    assert parsed_broken == {"injuries": "", "tactics": "", "motivation": ""}


if __name__ == "__main__":
    test_ingest_match_data_full_pipeline_and_parameterized_sql()
    test_ingest_match_data_handles_empty_and_errors_cleanly()
    test_parse_split_payload_resilient_against_malformed_json()
    print("Tüm RAG ingestion & semantic splitter testleri başarıyla geçti!")
