"""Agentic RAG için PostgreSQL + pgvector şema kurulum modülü.

Docker üzerindeki `rag_database` veritabanına bağlanır, `vector` ve `pgcrypto`
eklentilerini etkinleştirir ve taktiksel bağlam parçalarını saklayan
`match_context` tablosu ile gerekli indeksleri idempotent biçimde oluşturur.

Kullanım:
    docker compose up -d
    .venv/bin/python database.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from goal_2_3_agent.api_football import _load_env_file

EMBEDDING_DIM = 768

DDL_STATEMENTS: tuple[str, ...] = (
    "CREATE EXTENSION IF NOT EXISTS vector;",
    "CREATE EXTENSION IF NOT EXISTS pgcrypto;",
    f"""
    CREATE TABLE IF NOT EXISTS match_context (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        match_id INTEGER NOT NULL,
        team VARCHAR(128) NOT NULL,
        chunk_type VARCHAR(64) NOT NULL,
        content TEXT NOT NULL,
        embedding VECTOR({EMBEDDING_DIM}) NOT NULL
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_match_context_match_team
        ON match_context (match_id, team);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_match_context_embedding_hnsw
        ON match_context
        USING hnsw (embedding vector_cosine_ops);
    """,
)


def get_db_settings() -> dict[str, Any]:
    """`.env` dosyasını yükleyerek PostgreSQL bağlantı parametrelerini döndürür."""
    _load_env_file()
    root_env = Path(__file__).resolve().parent / ".env"
    if root_env.is_file():
        try:
            from dotenv import load_dotenv

            load_dotenv(dotenv_path=root_env, override=False)
        except ImportError:
            pass

    return {
        "host": os.getenv("POSTGRES_HOST", "127.0.0.1").strip(),
        "port": int(os.getenv("POSTGRES_PORT", "5432")),
        "dbname": os.getenv("POSTGRES_DB", "rag_database").strip(),
        "user": os.getenv("POSTGRES_USER", "toolbox_user").strip(),
        "password": os.getenv("POSTGRES_PASSWORD", "toolbox_secret_pass"),
    }


def _open_connection(settings: dict[str, Any]) -> Any:
    """Kurulu sürücüye göre (`psycopg` v3 veya `psycopg2`) PostgreSQL bağlantısı açar."""
    try:
        import psycopg  # type: ignore[import-not-found]

        return psycopg.connect(**settings)
    except ImportError:
        pass

    try:
        import psycopg2  # type: ignore[import-not-found]

        return psycopg2.connect(**settings)
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL sürücüsü kurulu değil. Kurulum için:\n"
            '  .venv/bin/pip install "psycopg[binary]"'
        ) from exc


def init_schema() -> None:
    """`vector` eklentisini, `match_context` tablosunu ve indeksleri oluşturur."""
    settings = get_db_settings()
    conn = _open_connection(settings)
    try:
        with conn:
            with conn.cursor() as cur:
                for sql in DDL_STATEMENTS:
                    cur.execute(sql)
                cur.execute(
                    """
                    SELECT column_name, udt_name
                    FROM information_schema.columns
                    WHERE table_name = 'match_context'
                    ORDER BY ordinal_position;
                    """
                )
                columns = cur.fetchall()
    finally:
        conn.close()

    print(
        f"Şema başarıyla hazırlandı ({settings['host']}:{settings['port']}/{settings['dbname']})."
    )
    print("match_context sütunları:")
    for col_name, col_type in columns:
        print(f"  - {col_name}: {col_type}")


if __name__ == "__main__":
    try:
        init_schema()
    except Exception as exc:
        print(f"Veritabanı şema kurulumu başarısız: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
