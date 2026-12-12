"""Agentic RAG Ingestion ve Semantic Splitter modülü.

Clean Architecture katmanları:
- Domain: `SemanticChunk`, `EmbeddedChunk`, `IngestionResult`, `SemanticSplitSchema`
- Services:
  - `SemanticSplitter`: Uzun maç önü analiz metnini karakter sayısına göre değil,
    taktiksel bağlamlarına göre (`injuries`, `tactics`, `motivation`) 3 anlamsal
    parçaya böler.
  - `EmbeddingService`: Her anlamsal parçayı 768 boyutlu vektöre çevirir.
- Infrastructure / Repository:
  - `MatchContextRepository`: `psycopg2` ile `rag_database` veritabanına bağlanıp
    katı parametrik SQL ile `match_context` tablosuna yazar.
- Application Facade:
  - `ingest_match_data(match_id, team, raw_text)`

Kullanım:
    .venv/bin/python ingestion.py --match-id 1001 --team "Galatasaray" --text "..."
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from database import EMBEDDING_DIM, get_db_settings
from goal_2_3_agent.api_football import _load_env_file
from goal_2_3_agent.espn_stats import canonical_team_key

logger = logging.getLogger(__name__)

# Güncel çalışan varsayılan modeller (emekli modellerde gereksiz 404 uyarısını önler)
DEFAULT_SPLITTER_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"

FALLBACK_SPLITTER_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
)
FALLBACK_EMBEDDING_MODELS: tuple[str, ...] = (
    "gemini-embedding-001",
    "gemini-embedding-2",
)

SEMANTIC_SPLITTER_PROMPT = (
    "Bu uzun maç önü analiz metnini taktiksel bağlamlarına göre 3 ayrı JSON objesine böl: "
    "'injuries' (sakatlıklar), 'tactics' (taktiksel yapı) ve 'motivation' (maç motivasyonu). "
    "İlgisiz dedikodu ve istatistikleri at."
)

ALLOWED_CHUNK_TYPES: tuple[str, ...] = ("injuries", "tactics", "motivation")

INSERT_MATCH_CONTEXT_SQL = (
    "INSERT INTO match_context (match_id, team, chunk_type, content, embedding) "
    "VALUES (%s, %s, %s, %s, %s)"
)
DELETE_MATCH_CONTEXT_SQL = (
    "DELETE FROM match_context WHERE match_id = %s AND team = %s"
)


# ---------------------------------------------------------------------------
# Domain Models & Schemas
# ---------------------------------------------------------------------------


class SemanticSplitSchema(BaseModel):
    """Gemini yapılandırılmış JSON çıktısı için 3 anlamsal kategori şeması."""

    injuries: str = Field(
        default="",
        description="Takımın sakat, cezalı, şüpheli oyuncuları ve 'bel kemiği' eksik notları.",
    )
    tactics: str = Field(
        default="",
        description="Oyun planı, formasyon, tempo, baskı/savunma dengesi ve taktiksel yapı.",
    )
    motivation: str = Field(
        default="",
        description="Maç motivasyonu, fikstür baskısı, derbi/kupa rotasyonu ve psikolojik durum.",
    )


class DualTeamSemanticSplitSchema(BaseModel):
    """Tek LLM isteğinde hem ev sahibi hem deplasman takımının 3'lü taktik bağlamını çıkaran şema."""

    home: SemanticSplitSchema = Field(default_factory=SemanticSplitSchema)
    away: SemanticSplitSchema = Field(default_factory=SemanticSplitSchema)


@dataclass(frozen=True)
class SemanticChunk:
    """Anlamsal olarak ayrılmış tek bir taktiksel bağlam parçası."""

    chunk_type: str
    content: str


@dataclass(frozen=True)
class EmbeddedChunk:
    """Vektörleştirilmiş ve veritabanına yazılmaya hazır kayıt."""

    match_id: int
    team: str
    chunk_type: str
    content: str
    embedding: list[float]

    def to_pgvector_literal(self) -> str:
        """Float vektörünü pgvector uyumlu dizgeye çevirir (örn. '[0.01,-0.02,...]')."""
        return "[" + ",".join(f"{val:.8f}" for val in self.embedding) + "]"


@dataclass
class IngestionResult:
    """Ingestion işleminin yapılandırılmış özet sonucu."""

    status: str
    match_id: int
    team: str
    inserted_count: int = 0
    chunk_types: list[str] = field(default_factory=list)
    skipped_empty_chunks: list[str] = field(default_factory=list)
    splitter_model_used: str | None = None
    embedding_model_used: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_genai_client() -> genai.Client:
    """`.env` dosyasından GOOGLE_API_KEY okuyarak Gemini istemcisi oluşturur."""
    _load_env_file()
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your_google_api_key_here":
        raise ValueError(
            "GOOGLE_API_KEY bulunamadı. Lütfen goal_2_3_agent/.env dosyasını kontrol edin."
        )
    return genai.Client(api_key=api_key)


def _is_model_not_found_error(exc: Exception) -> bool:
    """Google API'den 404 / desteklenmeyen model hatası gelip gelmediğini kontrol eder."""
    msg = str(exc).lower()
    return "404" in msg or "not_found" in msg or "no longer available" in msg or "not found" in msg


def _is_transient_server_error(exc: Exception) -> bool:
    """Google API'den geçici yoğunluk (500/503/504/UNAVAILABLE) hatası gelip gelmediğini kontrol eder."""
    msg = str(exc).lower()
    return any(tok in msg for tok in ("503", "unavailable", "500", "504", "overloaded", "high demand"))


def _dedupe_models(primary: str, fallbacks: tuple[str, ...]) -> list[str]:
    ordered: list[str] = []
    for m in (primary, *fallbacks):
        clean = (m or "").strip()
        if clean and clean not in ordered:
            ordered.append(clean)
    return ordered


_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_MARKDOWN_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _extract_json_block(text: str) -> str:
    """Metnin etrafındaki serbest açıklamaları atıp en dıştaki JSON bloğunu çıkarır."""
    obj_start = text.find("{")
    obj_end = text.rfind("}")
    arr_start = text.find("[")
    arr_end = text.rfind("]")

    candidates: list[tuple[int, str]] = []
    if obj_start != -1 and obj_end > obj_start:
        candidates.append((obj_start, text[obj_start : obj_end + 1]))
    if arr_start != -1 and arr_end > arr_start:
        candidates.append((arr_start, text[arr_start : arr_end + 1]))

    if not candidates:
        return text
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _repair_json_text(text: str) -> str:
    """Sondaki fazla virgülleri ve olası markdown çitlerini temizler."""
    no_fence = _MARKDOWN_FENCE_RE.sub("", (text or "").strip()).strip()
    extracted = _extract_json_block(no_fence)
    return _TRAILING_COMMA_RE.sub(r"\1", extracted)


def _rescue_categories_via_regex(text: str) -> dict[str, str]:
    """Tamamen bozuk JSON'dan `injuries`, `tactics`, `motivation` alanlarını regex ile kurtarır."""
    rescued: dict[str, str] = {key: "" for key in ALLOWED_CHUNK_TYPES}
    for key in ALLOWED_CHUNK_TYPES:
        pattern = re.compile(
            rf'["\']{key}["\']\s*:\s*"((?:\\.|[^"\\])*)"',
            re.DOTALL | re.IGNORECASE,
        )
        match = pattern.search(text)
        if match:
            rescued[key] = match.group(1).replace('\\"', '"').replace("\\n", "\n").strip()
    return rescued


def _parse_split_payload(raw_json: str) -> dict[str, str]:
    """LLM'den dönen JSON çıktısını `try-except` korumalı 3 katmanlı onarımla ayrıştırır.

    1. Doğrudan `json.loads`
    2. Sondaki virgül / markdown / kontrol karakteri temizliği + `json.loads(..., strict=False)`
    3. Regex kurtarma; hâlâ ayrıştırılamazsa servisi çökertmeden boş sözlük döner ve uyarı loglar.
    """
    cleaned = _MARKDOWN_FENCE_RE.sub("", (raw_json or "").strip()).strip()
    result: dict[str, str] = {key: "" for key in ALLOWED_CHUNK_TYPES}
    if not cleaned:
        logger.warning("Semantic Splitter boş yanıt döndürdü.")
        return result

    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as first_err:
        repaired = _repair_json_text(cleaned)
        try:
            parsed = json.loads(repaired, strict=False)
            logger.info("Bozuk LLM JSON çıktısı otomatik onarıldı (%s).", first_err)
        except json.JSONDecodeError as second_err:
            logger.warning(
                "LLM JSON ayrıştırma başarısız (%s); regex kurtarma deneniyor.",
                second_err,
            )
            rescued = _rescue_categories_via_regex(cleaned)
            if any(rescued.values()):
                logger.info("Bozuk JSON çıktısından kısmi taktiksel bağlam kurtarıldı.")
                return rescued
            logger.error(
                "Semantic Splitter yanıtı geçerli JSON değil ve kurtarılamadı; "
                "ingestion servisi çökmeden bu kayıt güvenli biçimde atlanıyor."
            )
            return result

    if isinstance(parsed, dict):
        for key in ALLOWED_CHUNK_TYPES:
            val = parsed.get(key)
            if isinstance(val, str):
                result[key] = val.strip()
            elif isinstance(val, (dict, list)):
                result[key] = json.dumps(val, ensure_ascii=False).strip()
    elif isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            for key in ALLOWED_CHUNK_TYPES:
                if key in item and item[key]:
                    result[key] = str(item[key]).strip()
            ctype = str(item.get("chunk_type") or item.get("type") or "").strip().lower()
            content = item.get("content") or item.get("text")
            if ctype in result and content:
                result[ctype] = str(content).strip()
    else:
        logger.warning(
            "Beklenmeyen Semantic Splitter JSON kök tipi (%s); kayıt güvenle atlandı.",
            type(parsed).__name__,
        )

    return result


# ---------------------------------------------------------------------------
# Service 1: Semantic Splitter
# ---------------------------------------------------------------------------


class SemanticSplitter:
    """Uzun maç önü metinlerini OpenRouter (Nemotron) veya Gemini ile 3 taktiksel parçaya böler."""

    def __init__(
        self,
        client: genai.Client | None = None,
        model_name: str | None = None,
    ) -> None:
        _load_env_file()
        self._client = client
        if client is not None:
            # Test / DI modunda dışarıdan verilen mock Gemini istemcisini kullan
            primary = (model_name or DEFAULT_SPLITTER_MODEL).strip()
            self._candidate_models = _dedupe_models(primary, FALLBACK_SPLITTER_MODELS)
        else:
            env_model = os.getenv("INGESTION_LLM_MODEL", "").strip()
            env_flash = os.getenv("FLASH_MODEL", "").strip()
            has_openrouter = bool(os.getenv("OPENROUTER_API_KEY", "").strip())
            openrouter_fallbacks = (
                (
                    "openrouter/nvidia/nemotron-3.5-lightning:free",
                    "openrouter/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                )
                if has_openrouter
                else ()
            )
            primary = (
                model_name
                or env_model
                or env_flash
                or (openrouter_fallbacks[0] if openrouter_fallbacks else DEFAULT_SPLITTER_MODEL)
            ).strip()
            fallback_tuple = (*openrouter_fallbacks, *FALLBACK_SPLITTER_MODELS)
            if env_flash:
                fallback_tuple = (env_flash, *fallback_tuple)
            self._candidate_models = _dedupe_models(primary, fallback_tuple)
        self.last_model_used: str | None = None

    def _get_genai_client(self) -> genai.Client:
        if self._client is None:
            self._client = _build_genai_client()
        return self._client

    def _call_splitter_model(self, model: str, prompt: str, schema_cls: Any, schema_hint: str) -> str:
        """Model `provider/model` ise LiteLLM (OpenRouter), `gemini-*` ise Google GenAI çağırır."""
        if "/" in model:
            import litellm

            resp = litellm.completion(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": f"Sadece geçerli JSON döndür. Şema: {schema_hint}",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
                timeout=60,
                num_retries=2,
            )
            return str(resp.choices[0].message.content or "")

        response = self._get_genai_client().models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=schema_cls,
            ),
        )
        return response.text or ""

    def split(self, raw_text: str) -> tuple[list[SemanticChunk], list[str]]:
        """Ham metni `injuries`, `tactics`, `motivation` anlamsal parçalarına böler.

        Returns:
            `(dolu_chunk_listesi, bos_atlanan_kategori_listesi)` demeti.
        """
        text = (raw_text or "").strip()
        if not text:
            raise ValueError("Semantic Splitter için boş ham metin verildi.")

        full_prompt = f"{SEMANTIC_SPLITTER_PROMPT}\n\n---\nHAM MAÇ ÖNÜ METNİ:\n{text}"
        last_exc: Exception | None = None

        for model in self._candidate_models:
            max_attempts = 3
            for attempt in range(1, max_attempts + 1):
                try:
                    raw_output = self._call_splitter_model(
                        model=model,
                        prompt=full_prompt,
                        schema_cls=SemanticSplitSchema,
                        schema_hint='{"injuries": "...", "tactics": "...", "motivation": "..."}',
                    )
                    categories = _parse_split_payload(raw_output)
                    self.last_model_used = model
                    # Çalışan modeli öne al; sonraki çağrılarda 404 veren modeli tekrar deneme
                    self._candidate_models = _dedupe_models(model, tuple(self._candidate_models))

                    chunks: list[SemanticChunk] = []
                    skipped: list[str] = []
                    for chunk_type in ALLOWED_CHUNK_TYPES:
                        content = categories.get(chunk_type, "").strip()
                        if content:
                            chunks.append(SemanticChunk(chunk_type=chunk_type, content=content))
                        else:
                            skipped.append(chunk_type)
                    return chunks, skipped
                except Exception as exc:
                    last_exc = exc
                    if _is_model_not_found_error(exc):
                        logger.warning(
                            "Splitter modeli '%s' kullanılamıyor (%s); yedek modele geçiliyor.",
                            model,
                            exc,
                        )
                        break
                    if _is_transient_server_error(exc):
                        if attempt < max_attempts:
                            wait_s = 1.5 * attempt
                            logger.warning(
                                "Splitter modeli '%s' geçici yoğunluk döndürdü (deneme %d/%d); %.1f sn bekleniyor.",
                                model,
                                attempt,
                                max_attempts,
                                wait_s,
                            )
                            time.sleep(wait_s)
                            continue
                        logger.warning(
                            "Splitter modeli '%s' geçici yoğunlukta kaldı; yedek modele geçiliyor.",
                            model,
                        )
                        break
                    raise RuntimeError(
                        f"Semantic Splitter Gemini çağrısında hata ({model}): {exc}"
                    ) from exc

        raise RuntimeError(
            f"Hiçbir Semantic Splitter modeli çalışmadı ({self._candidate_models}): {last_exc}"
        )

    def split_match_pair(
        self,
        raw_text: str,
        home_team: str,
        away_team: str,
    ) -> dict[str, list[SemanticChunk]]:
        """Tek bir Gemini çağrısında hem ev sahibi hem deplasman takımının bağlamlarını ayrıştırır.

        İki takım için iki ayrı LLM isteği atmak yerine istek sayısını %50 düşürür.
        """
        text = (raw_text or "").strip()
        if not text:
            raise ValueError("Semantic Splitter için boş ham metin verildi.")

        pair_prompt = (
            f"Aşağıdaki maç önü raporunu EV SAHİBİ ('{home_team}' -> 'home') ve "
            f"DEPLASMAN ('{away_team}' -> 'away') takımları için ayrı ayrı 3 taktiksel "
            "kategoriye böl: 'injuries' (sakat/cezalı/şüpheli oyuncular), 'tactics' "
            "(formasyon, oyun planı, tempo, H2H/form) ve 'motivation' (puan/eleme hedefi, "
            "rotasyon, psikolojik durum). İlgisiz dedikoduları at.\n\n---\n"
            f"MAÇ ÖNÜ METNİ:\n{text}"
        )
        last_exc: Exception | None = None

        for model in self._candidate_models:
            max_attempts = 3
            for attempt in range(1, max_attempts + 1):
                try:
                    raw_pair = self._call_splitter_model(
                        model=model,
                        prompt=pair_prompt,
                        schema_cls=DualTeamSemanticSplitSchema,
                        schema_hint='{"home": {"injuries": "...", "tactics": "...", "motivation": "..."}, "away": {"injuries": "...", "tactics": "...", "motivation": "..."}}',
                    )
                    cleaned = _repair_json_text(raw_pair)
                    parsed = json.loads(cleaned, strict=False)
                    self.last_model_used = model
                    self._candidate_models = _dedupe_models(model, tuple(self._candidate_models))

                    out: dict[str, list[SemanticChunk]] = {"home": [], "away": []}
                    for side in ("home", "away"):
                        block = parsed.get(side) if isinstance(parsed, dict) else {}
                        if not isinstance(block, dict):
                            continue
                        for ctype in ALLOWED_CHUNK_TYPES:
                            val = str(block.get(ctype) or "").strip()
                            if val:
                                out[side].append(SemanticChunk(chunk_type=ctype, content=val))
                    if out["home"] or out["away"]:
                        return out
                    raise ValueError("Çift takımlı splitter boş JSON döndürdü.")
                except Exception as exc:
                    last_exc = exc
                    if _is_model_not_found_error(exc):
                        break
                    if _is_transient_server_error(exc):
                        if attempt < max_attempts:
                            time.sleep(1.5 * attempt)
                            continue
                        break
                    raise RuntimeError(
                        f"Çift takımlı Semantic Splitter hatası ({model}): {exc}"
                    ) from exc

        raise RuntimeError(
            f"Hiçbir Semantic Splitter modeli çift takım ayrıştırmasında çalışmadı: {last_exc}"
        )


# ---------------------------------------------------------------------------
# Service 2: Embedding Service
# ---------------------------------------------------------------------------


class EmbeddingService:
    """Metin parçalarını Google Embedding API ile 768 boyutlu vektöre dönüştürür."""

    def __init__(
        self,
        client: genai.Client | None = None,
        model_name: str | None = None,
        output_dimensionality: int = EMBEDDING_DIM,
    ) -> None:
        self._client = client or _build_genai_client()
        env_emb = os.getenv("EMBEDDING_MODEL", "").strip()
        primary = (model_name or env_emb or DEFAULT_EMBEDDING_MODEL).strip()
        self._candidate_models = _dedupe_models(primary, FALLBACK_EMBEDDING_MODELS)
        self._dim = int(output_dimensionality)
        self.last_model_used: str | None = None

    def embed_text(self, text: str) -> list[float]:
        """Tek bir metni `output_dimensionality` (768) boyutlu float vektörüne çevirir."""
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Embedding üretmek için boş metin verilemez.")

        last_exc: Exception | None = None
        for model in self._candidate_models:
            try:
                response = self._client.models.embed_content(
                    model=model,
                    contents=clean_text,
                    config=types.EmbedContentConfig(output_dimensionality=self._dim),
                )
                embeddings = getattr(response, "embeddings", None) or []
                if not embeddings or not getattr(embeddings[0], "values", None):
                    raise RuntimeError(f"Model '{model}' boş embedding döndürdü.")

                vector = [float(v) for v in embeddings[0].values]
                if len(vector) != self._dim:
                    raise ValueError(
                        f"Beklenen vektör boyutu {self._dim}, gelen boyut {len(vector)} ({model})."
                    )
                self.last_model_used = model
                # Çalışan modeli öne al; sonraki chunk'larda 404 veren modeli tekrar deneme
                self._candidate_models = _dedupe_models(model, tuple(self._candidate_models))
                return vector
            except Exception as exc:
                last_exc = exc
                if _is_model_not_found_error(exc):
                    logger.warning(
                        "Embedding modeli '%s' kullanılamıyor (%s); yedek modele geçiliyor.",
                        model,
                        exc,
                    )
                    continue
                raise RuntimeError(
                    f"Embedding üretimi başarısız ({model}): {exc}"
                ) from exc

        raise RuntimeError(
            f"Hiçbir embedding modeli çalışmadı ({self._candidate_models}): {last_exc}"
        )

    def embed_texts_batch(self, texts: list[str]) -> list[list[float]]:
        """Birden fazla metni tek bir HTTP `embed_content` çağrısında topluca vektörleştirir."""
        clean_list = [(t or "").strip() for t in texts]
        if not clean_list or any(not t for t in clean_list):
            raise ValueError("Toplu embedding listesinde boş metin bulunamaz.")
        if len(clean_list) == 1:
            return [self.embed_text(clean_list[0])]

        last_exc: Exception | None = None
        for model in self._candidate_models:
            try:
                response = self._client.models.embed_content(
                    model=model,
                    contents=clean_list,
                    config=types.EmbedContentConfig(output_dimensionality=self._dim),
                )
                embeddings = getattr(response, "embeddings", None) or []
                if len(embeddings) != len(clean_list):
                    # Mock istemci tekil yanıt döndürüyorsa güvenli tekil moda düş
                    return [self.embed_text(t) for t in clean_list]

                vectors: list[list[float]] = []
                for emb in embeddings:
                    vals = getattr(emb, "values", None)
                    if not vals:
                        raise RuntimeError(f"Model '{model}' toplu embedding içinde boş vektör döndürdü.")
                    vec = [float(v) for v in vals]
                    if len(vec) != self._dim:
                        raise ValueError(
                            f"Beklenen vektör boyutu {self._dim}, gelen boyut {len(vec)} ({model})."
                        )
                    vectors.append(vec)

                self.last_model_used = model
                self._candidate_models = _dedupe_models(model, tuple(self._candidate_models))
                return vectors
            except Exception as exc:
                last_exc = exc
                if _is_model_not_found_error(exc):
                    continue
                raise RuntimeError(f"Toplu embedding üretimi başarısız ({model}): {exc}") from exc

        raise RuntimeError(
            f"Hiçbir toplu embedding modeli çalışmadı ({self._candidate_models}): {last_exc}"
        )


# ---------------------------------------------------------------------------
# Infrastructure / Repository: PostgreSQL (psycopg2)
# ---------------------------------------------------------------------------


class MatchContextRepository:
    """`psycopg2` kullanarak `rag_database.match_context` tablosuna güvenli kayıt yapar."""

    def __init__(self, db_settings: dict[str, Any] | None = None) -> None:
        self._settings = db_settings or get_db_settings()

    def _connect(self) -> Any:
        try:
            import psycopg2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "`psycopg2` kurulu değil. Kurulum için:\n"
                "  .venv/bin/pip install psycopg2-binary"
            ) from exc

        return psycopg2.connect(
            host=self._settings["host"],
            port=self._settings["port"],
            dbname=self._settings["dbname"],
            user=self._settings["user"],
            password=self._settings["password"],
        )

    def save_chunks(
        self,
        chunks: list[EmbeddedChunk],
        replace_existing: bool = False,
    ) -> int:
        """Vektörleştirilmiş parçaları tek atomik işlemde parametrik SQL ile kaydeder."""
        if not chunks:
            return 0

        conn = self._connect()
        inserted = 0
        try:
            with conn:
                with conn.cursor() as cur:
                    if replace_existing:
                        first = chunks[0]
                        cur.execute(DELETE_MATCH_CONTEXT_SQL, (first.match_id, first.team))

                    for item in chunks:
                        cur.execute(
                            INSERT_MATCH_CONTEXT_SQL,
                            (
                                item.match_id,
                                item.team,
                                item.chunk_type,
                                item.content,
                                item.to_pgvector_literal(),
                            ),
                        )
                        inserted += 1
        except Exception as exc:
            raise RuntimeError(
                f"PostgreSQL `match_context` kayıt hatası: {exc}"
            ) from exc
        finally:
            conn.close()

        return inserted


# ---------------------------------------------------------------------------
# Application Facade
# ---------------------------------------------------------------------------


def ingest_match_data(
    match_id: int,
    team: str,
    raw_text: str,
    *,
    replace_existing: bool = False,
    splitter: SemanticSplitter | None = None,
    embedder: EmbeddingService | None = None,
    repository: MatchContextRepository | None = None,
) -> dict[str, Any]:
    """Ham maç önü analiz metnini anlamsal olarak böler, vektörleştirir ve pgvector'e kaydeder.

    Args:
        match_id: Maçın tamsayı kimliği (`match_context.match_id`).
        team: Takım adı (`match_context.team`).
        raw_text: Uzun, ham maç önü analiz / haber / sakatlık metni.
        replace_existing: True ise aynı `(match_id, team)` için önceki kayıtları temizleyip
            güncel parçaları yazar (tekrarlı çalıştırmalarda duplikasyonu önler).
        splitter: Opsiyonel `SemanticSplitter` bağımlılığı (Dependency Injection / test).
        embedder: Opsiyonel `EmbeddingService` bağımlılığı (Dependency Injection / test).
        repository: Opsiyonel `MatchContextRepository` bağımlılığı (Dependency Injection / test).

    Returns:
        İşlem durumunu, eklenen kayıt sayısını, kullanılan modelleri ve varsa hata
        bilgisini içeren JSON-serializable sözlük.
    """
    clean_team = canonical_team_key(team)
    if not clean_team:
        return asdict(
            IngestionResult(
                status="error",
                match_id=int(match_id),
                team="",
                error="Takım adı (`team`) boş olamaz.",
            )
        )

    if not (raw_text or "").strip():
        return asdict(
            IngestionResult(
                status="error",
                match_id=int(match_id),
                team=clean_team,
                error="Ham metin (`raw_text`) boş olamaz.",
            )
        )

    try:
        client = None
        if splitter is None or embedder is None:
            client = _build_genai_client()

        active_splitter = splitter or SemanticSplitter(client=client)
        active_embedder = embedder or EmbeddingService(client=client)
        active_repo = repository or MatchContextRepository()

        semantic_chunks, skipped_empty = active_splitter.split(raw_text)
        if not semantic_chunks:
            return asdict(
                IngestionResult(
                    status="ok",
                    match_id=int(match_id),
                    team=clean_team,
                    inserted_count=0,
                    skipped_empty_chunks=skipped_empty,
                    splitter_model_used=active_splitter.last_model_used,
                    error="Metinden kaydedilecek anlamlı taktiksel bağlam çıkarılamadı.",
                )
            )

        embedded_chunks: list[EmbeddedChunk] = []
        for chunk in semantic_chunks:
            vector = active_embedder.embed_text(chunk.content)
            embedded_chunks.append(
                EmbeddedChunk(
                    match_id=int(match_id),
                    team=clean_team,
                    chunk_type=chunk.chunk_type,
                    content=chunk.content,
                    embedding=vector,
                )
            )

        inserted_count = active_repo.save_chunks(
            embedded_chunks,
            replace_existing=replace_existing,
        )

        return asdict(
            IngestionResult(
                status="ok",
                match_id=int(match_id),
                team=clean_team,
                inserted_count=inserted_count,
                chunk_types=[c.chunk_type for c in embedded_chunks],
                skipped_empty_chunks=skipped_empty,
                splitter_model_used=active_splitter.last_model_used,
                embedding_model_used=active_embedder.last_model_used,
            )
        )
    except Exception as exc:
        logger.exception("ingest_match_data başarısız (match_id=%s, team=%s)", match_id, clean_team)
        return asdict(
            IngestionResult(
                status="error",
                match_id=int(match_id),
                team=clean_team,
                error=str(exc),
            )
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Maç önü analiz metinlerini anlamsal olarak bölüp pgvector'e kaydeder."
    )
    parser.add_argument("--match-id", type=int, required=True, help="Maç ID (integer).")
    parser.add_argument("--team", type=str, required=True, help="Takım adı.")
    parser.add_argument("--text", type=str, default=None, help="Ham analiz metni.")
    parser.add_argument("--file", type=str, default=None, help="Ham metni içeren dosya yolu.")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Aynı (match_id, team) için mevcut kayıtları silip yeniden yazar.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()

    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            input_text = fh.read()
    elif args.text:
        input_text = args.text
    else:
        print("Hata: --text veya --file parametrelerinden biri verilmelidir.", file=sys.stderr)
        raise SystemExit(1)

    res = ingest_match_data(
        match_id=args.match_id,
        team=args.team,
        raw_text=input_text,
        replace_existing=args.replace,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if res.get("status") != "ok":
        raise SystemExit(1)
