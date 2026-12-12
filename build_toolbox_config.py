"""Google GenAI Toolbox (MCP Toolbox for Databases) deklaratif `tools.yaml` üreticisi.

SQL Injection risklerini sıfıra indirmek için ham string birleştirme yerine
PostgreSQL prepared-statement parametrelerini (`$1`, `$2`, `$3`) kullanan
katı parametreli `tools.yaml` (veya opsiyonel `tools.json`) dosyasını oluşturur.

Kullanım:
    .venv/bin/python build_toolbox_config.py
    .venv/bin/python build_toolbox_config.py --format json --output tools.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml

from goal_2_3_agent.api_football import _load_env_file

DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "tools.yaml"


def build_tools_config(use_env_placeholder_for_password: bool = True) -> dict[str, Any]:
    """GenAI Toolbox uyumlu `sources`, `tools` ve `toolsets` sözlüğünü oluşturur.

    Not:
        Google GenAI Toolbox'ın `postgres-sql` aracı PostgreSQL sürücüsü üzerinde
        çalıştığı için parametrik bağlama olarak `$1`, `$2`, `$3` konumsal yer
        tutucularını kullanır (BigQuery'deki `@param` yapısının PostgreSQL
        karşılığıdır). Parametreler `parameters` listesindeki sırayla güvenli
        prepared statement olarak bağlanır; ham string interpolation yapılmaz.
    """
    _load_env_file()

    host = os.getenv("POSTGRES_HOST", "127.0.0.1").strip()
    port = int(os.getenv("POSTGRES_PORT", "5432"))
    database = os.getenv("POSTGRES_DB", "rag_database").strip()
    user = os.getenv("POSTGRES_USER", "toolbox_user").strip()
    password = (
        "${POSTGRES_PASSWORD}"
        if use_env_placeholder_for_password
        else os.getenv("POSTGRES_PASSWORD", "toolbox_secret_pass")
    )

    tools_config: dict[str, Any] = {
        "sources": {
            "local-pgvector-source": {
                "kind": "postgres",
                "host": host,
                "port": port,
                "database": database,
                "user": user,
                "password": password,
            }
        },
        "tools": {
            "get_tactical_context": {
                "kind": "postgres-sql",
                "source": "local-pgvector-source",
                "description": (
                    "Belirli bir maç (match_id) ve takım (team_name) için sakatlık, "
                    "bel kemiği oyuncu, taktik tempo ve maç önü bağlam parçalarını "
                    "768 boyutlu vektör kosinüs benzerliğine göre en alakalı ilk 3 "
                    "kayıt halinde güvenli biçimde getirir."
                ),
                "parameters": [
                    {
                        "name": "match_id",
                        "type": "integer",
                        "description": "Hedef maçın benzersiz tamsayı kimliği (match_id).",
                    },
                    {
                        "name": "team_name",
                        "type": "string",
                        "description": "Taktik bağlamı sorgulanan takımın adı.",
                    },
                    {
                        "name": "query_vector",
                        "type": "string",
                        "description": (
                            "768 boyutlu sorgu embedding vektörü (pgvector dizge "
                            "formatında, örn. '[0.012, -0.045, ...]')."
                        ),
                    },
                ],
                "statement": (
                    "SELECT chunk_type, content\n"
                    "FROM match_context\n"
                    "WHERE match_id = $1\n"
                    "  AND team = $2\n"
                    "ORDER BY embedding <=> CAST($3 AS vector)\n"
                    "LIMIT 3;"
                ),
            }
        },
        "toolsets": {
            "tactical-rag-toolset": [
                "get_tactical_context",
            ]
        },
    }
    return tools_config


class _LiteralBlockDumper(yaml.SafeDumper):
    """Çok satırlı SQL ifadelerini okunabilir YAML literal block (`|`) olarak yazar."""


def _str_representer(dumper: yaml.SafeDumper, data: str) -> yaml.ScalarNode:
    if "\n" in data:
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


_LiteralBlockDumper.add_representer(str, _str_representer)


def export_tools_config(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    fmt: str = "yaml",
    use_env_placeholder_for_password: bool = True,
) -> Path:
    """`tools_config` yapısını YAML veya JSON dosyası olarak yazar."""
    config = build_tools_config(
        use_env_placeholder_for_password=use_env_placeholder_for_password
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "json":
        content = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    else:
        content = yaml.dump(
            config,
            Dumper=_LiteralBlockDumper,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )

    output_path.write_text(content, encoding="utf-8")
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Google GenAI Toolbox tools.yaml / tools.json üreticisi."
    )
    parser.add_argument(
        "--format",
        choices=("yaml", "json"),
        default="yaml",
        help="Çıktı formatı (varsayılan: yaml).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Çıktı dosya yolu (varsayılan: tools.yaml veya tools.json).",
    )
    parser.add_argument(
        "--inline-password",
        action="store_true",
        help="Parola için ${POSTGRES_PASSWORD} yerine .env içindeki değeri doğrudan yazar.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    target = args.output or (
        Path(__file__).resolve().parent / f"tools.{args.format}"
    )
    written = export_tools_config(
        output_path=target,
        fmt=args.format,
        use_env_placeholder_for_password=not args.inline_password,
    )
    print(f"GenAI Toolbox konfigürasyonu oluşturuldu: {written}")
