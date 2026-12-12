# NeuroPitch — Neuro-Symbolic Multi-Agent Football Intelligence Engine

> [!IMPORTANT]
> **Entertainment, Educational & Cloud/Agentic Architecture R&D Project (Disclaimer):**
> This repository is built **strictly for entertainment, hobby, and software architecture R&D purposes** to showcase **Google Agent Development Kit (ADK)** orchestration, **Neuro-Symbolic AI guardrails**, **Contextual Football Intelligence**, and **Hybrid Semantic RAG** patterns on live sports telemetry. The system intentionally excludes bookmaker odds, Expected Value (EV), and bankroll/staking formulas (Kelly Criterion). Nothing in this repository constitutes financial, wagering, or investment advice.

**NeuroPitch** is a production-grade, **Google Cloud Architecture Framework**-aligned **4-stage multi-agent pipeline (`SequentialAgent`)** covering Europe's Top 10 domestic leagues, the Turkish Süper Lig, and UEFA Club Competitions (UCL, UEL, UECL). It pairs **human-like tactical football intuition** with **zero-LLM-math deterministic modeling** and **zero-data-hallucination** guarantees.

---

## Table of Contents
1. [Google Cloud Architecture Framework Alignment](#1-google-cloud-architecture-framework-alignment)
2. [Contextual Football Intelligence: Golden Dataset & Tactical Match Sense](#2-contextual-football-intelligence-golden-dataset--tactical-match-sense)
3. [Agentic System Architecture (High-Level Topology)](#3-agentic-system-architecture-high-level-topology)
4. [Runtime Agent Sequence & Anti-Shadowing Guardrails](#4-runtime-agent-sequence--anti-shadowing-guardrails)
5. [Hybrid Agentic RAG & Smart Multi-Source Data Pipeline](#5-hybrid-agentic-rag--smart-multi-source-data-pipeline)
6. [Sub-Agent Responsibilities & Cognitive Guardrails](#6-sub-agent-responsibilities--cognitive-guardrails)
7. [Neuro-Symbolic Quantitative Core & Multi-Market Portfolio Engine](#7-neuro-symbolic-quantitative-core--multi-market-portfolio-engine)
8. [Repository Structure](#8-repository-structure)
9. [Quickstart, Execution & Testing](#9-quickstart-execution--testing)
10. [Security & Zero-Trust Secret Hygiene](#10-security--zero-trust-secret-hygiene)

---

## 1. Google Cloud Architecture Framework Alignment

Designed from a **Google Cloud Professional Cloud Architect** perspective, every layer maps directly to core Google Cloud Architecture Framework pillars plus Neuro-Symbolic AI governance:

| Architecture Pillar | Engineering Pattern Applied | Implementation |
| :--- | :--- | :--- |
| **Operational Excellence** | Per-match deterministic `audit_trail` telemetry (`tm_verified_count`, `applied_absences_count`, `injury_handoff_warning`, `home/away_motivation_audit`, `motivation_cap_applied`), **Golden Dataset v1.0** few-shot rubric & offline evaluation, and **46 automated `pytest`** unit tests. | `goal_2_3_agent/tools.py`<br/>`goal_2_3_agent/data/motivation_golden_dataset.json`<br/>`tests/test_motivation_golden.py` |
| **Security, Privacy & Compliance** | Zero hardcoded credentials (`.env` isolation), **%0 SQL Injection surface** via **Google MCP Toolbox for Databases** (`tools.yaml`) using strict positional prepared statements (`$1, $2, $3`), deterministic `before_tool_callback` policy enforcement, and an **Evidence Guardrail** against LLM hype hallucinations. | `build_toolbox_config.py`<br/>`tools.yaml`<br/>`goal_2_3_agent/agent.py` |
| **Reliability & Resilience** | **Multi-Tier Graceful Degradation (Circuit-Breaker & Smart Fallback):**<br/>• *Telemetry:* API-Football v3 → Live ESPN `soccer/all` API → Embedded League Priors → `insufficient_data` hard lock.<br/>• *RAG:* MCP Toolbox HTTP → Direct `psycopg2` `pgvector` (HNSW) → Local `.semantic_cache.json` vector store (zero downtime even when Docker/Postgres is offline).<br/>• *LLM:* `HttpRetryOptions` (`500/503/504` exponential backoff) + 3-tier malformed JSON recovery. | `goal_2_3_agent/api_football.py`<br/>`goal_2_3_agent/espn_stats.py`<br/>`manual_rag.py`<br/>`ingestion.py` |
| **Cost & Quota Optimization** | **Single-Turn Batch Tooling** (`get_matches_stats_bundle`, `get_matches_injuries_transfermarkt`, `query_tactical_rag_batch`, `evaluate_matches_batch`, `batchEmbedContents`) instead of chatty per-match tool loops, 0-turn `_date_banner` prompt injection, and SHA-256 manifest-gated incremental embeddings (**~7–8 total LLM calls per full 4-agent run**). | `goal_2_3_agent/prompts.py`<br/>`manual_rag.py` |
| **Performance Efficiency** | **Tiered Model Routing** (`FLASH_MODEL` for high-speed ingestion & schema mapping; `PRO_MODEL` for tactical research & executive synthesis), parallel `ThreadPoolExecutor` scraping, `@lru_cache` in-memory caching, and `pgvector` **HNSW** cosine indexing. | `goal_2_3_agent/agent.py`<br/>`goal_2_3_agent/transfermarkt.py`<br/>`database.py` |
| **Neuro-Symbolic Governance** | **Zero LLM Math:** LLMs strictly interpret unstructured tactical context; 100% of Empirical Bayes shrinkage, diminishing-returns injury curves, Dixon-Coles bivariate Poisson ($\rho=-0.08$), and combinatorial portfolio optimization run in deterministic Python `FunctionTool`s. | `goal_2_3_agent/tools.py` |

---

## 2. Contextual Football Intelligence: Golden Dataset & Tactical Match Sense

Pure spreadsheets are blind to locker-room mentality, while naive LLMs suffer from **"Hype Blindness"**—seeing a Champions League badge or two historic clubs and reflexively treating every match as an all-out shootout.

**NeuroPitch** bridges quantitative rigor and **realistic football intuition ("Football IntelliSense")** through three domain-calibrated mechanisms:

1. **Golden Dataset v1.0 Mental & Psychological Calibration (`motivation_golden_dataset.json`):**
   An expert-curated 12-scenario rubric (`8` cached runtime few-shot exemplars + `4` offline evaluation cases across `low`, `normal`, `high`, and `must_win`) teaches the agents to read pre-match UEFA Press Kits and news with a seasoned analyst's eye:
   - **The Qualification / Rotation Trap (`low`):** When a European powerhouse has *already secured a Top-8 Round of 16 berth* and rotates six starters ahead of a weekend domestic title six-pointer—or when a side is mathematically eliminated—the engine recognizes the drop in attacking urgency (`x0.96`) alongside slight defensive concentration lapses (`x1.02`), rather than inflating expected goals because of club prestige.
   - **Anti-Hype Discipline (`normal`):** A blockbuster Matchday 3 meeting between two former European champions with no table jeopardy is a controlled tactical chess match (`1.00 / 1.00`), not a desperate `must_win`.
   - **Six-Pointer Cutoff Pressure (`high`):** Sitting 9th—one point outside automatic qualification—against a direct 7th-placed rival, or trailing a domestic title leader by two points in the final five rounds (`x1.025` attack / `x1.01` defense).
   - **Do-or-Die Elimination Desperation (`must_win`):** Final-night playoff cutoffs where a draw means elimination, or trailing `2-0` from a knockout first leg—forcing an open, high-line game state (`x1.045` attack / `x1.025` defensive exposure).

2. **Deterministic Evidence Guardrail (Proof-or-Neutral):**
   The Python engine refuses to trust unbacked LLM intuition. If an agent labels a team `must_win`, `high`, or `low` without supplying a verbatim RAG/Press-Kit evidence quote (`>= 8` characters) or tags the signal as `none_or_hype_only`, Python deterministically downgrades the team back to `normal` (`1.0 / 1.0`) and logs `downgraded_to_normal_no_evidence` in the `audit_trail`, while capping net match-level motivation shift within `[-5%, +6%]`.

3. **Squad-Depth & "Spine" Tactical Sense:**
   - **Backbone Cross-Effect:** Losing a holding defensive midfielder (`DM`), ball-playing `CB`, or starting `GK` doesn't merely shave own attack—it directly increases the *opponent's* expected goals via defensive vulnerability.
   - **Bench Replacement Reality (Diminishing Returns):** When a club has 6 absences, it still fields 11 professional players, not 5. Exponential saturation (`_saturate_effect`) prevents linear penalty explosions and smoothly converges toward realistic team caps (`-30%` max attack drop, `+25%` max defensive vulnerability).

---

## 3. Agentic System Architecture (High-Level Topology)

The system separates the **Agentic Control Plane**, **Zero-Copy-Loss State & Anti-Shadowing Bus**, **Multi-Source Data & Hybrid RAG Plane**, and **Neuro-Symbolic Quantitative Core**:

```mermaid
flowchart TB
    subgraph CLIENT["Client & Observability Plane"]
        UI["Google ADK Web UI (Live Events & State Inspector)"]
        CLI["CLI Runner (main.py --date-from / --leagues)"]
    end

    subgraph CONTROL["Agentic Orchestration Control Plane (Google ADK SequentialAgent)"]
        ROOT["root_agent: goal_2_3_analysis_pipeline"]
        A1["1. fixture_agent (FLASH_MODEL)<br/>Fixture Discovery & Batch Telemetry"]
        A2["2. research_agent (PRO_MODEL)<br/>Transfermarkt + Hybrid Tactical RAG + Web"]
        A3["3. quant_analyst_agent (FLASH_MODEL)<br/>Schema Mapping & Single-Turn Batch Execution"]
        A4["4. lead_synthesizer_agent (PRO_MODEL)<br/>Executive Synthesis & Audit Trail Verification"]

        ROOT --> A1 --> A2 --> A3 --> A4
    end

    subgraph STATE["Shared Session State & Anti-Shadowing Guardrail Bus"]
        S_CTX["ADK Session State<br/>candidate_fixtures -> match_research_notes -> math_evaluations -> final_2_3_goal_report"]
        S_CACHE["Verified In-Memory Stores<br/>_MATCH_STATS_BY_ID & _TM_VERIFIED_ABSENCES_BY_TEAM<br/>(Prevents LLM Copy-Loss & Zero-Weight Cache Shadowing)"]
        S_CB["Deterministic Policy Hooks<br/>before_tool_callback (Hard RAG Switch) + Golden Dataset v1.0 Rubric"]
    end

    subgraph DATA["Multi-Source Live Telemetry & Hybrid Semantic RAG Plane"]
        APIF["API-Football v3<br/>(Primary Fixtures & Standings)"]
        ESPN["ESPN Live JSON API (soccer/all)<br/>(Smart Fallback + Full-Season 20-26 Match Sample)"]
        TM["Transfermarkt HTML Scraper (lxml)<br/>(Verified Injuries & Suspensions - Excludes Card Risk)"]
        RAG["Hybrid Semantic RAG<br/>MCP Toolbox -> pgvector (HNSW) -> Local .semantic_cache.json"]
        DDG["DuckDuckGo Batch Search<br/>(On-Demand Gap Filling Only)"]
    end

    subgraph QUANT["Neuro-Symbolic Deterministic Core (tools.py)"]
        ENG["evaluate_matches_batch()<br/>Empirical Bayes -> Exponential Injury Saturation -> UEFA Auto-Detection<br/>-> Evidence Guardrail & Match Cap (+6%/-5%) -> Dixon-Coles (rho=-0.08)<br/>-> Multi-Market Portfolio Optimizer (2-3 Goals / Over 2.5 / Under 2.5)"]
    end

    UI --> ROOT
    CLI --> ROOT

    A1 <--> APIF
    A1 <--> ESPN
    A1 --> S_CACHE

    S_CB --> A2
    A2 <--> TM
    A2 <--> RAG
    A2 <--> DDG
    TM --> S_CACHE

    A1 --> S_CTX
    A2 --> S_CTX
    S_CTX --> A3
    S_CACHE --> ENG
    A3 <--> ENG
    ENG --> S_CTX
    S_CTX --> A4
```

---

## 4. Runtime Agent Sequence & Anti-Shadowing Guardrails

Two classic multi-agent failure modes—**inter-agent handoff loss / zero-weight cache shadowing** and **unverified tournament hype inflation**—are eliminated deterministically at runtime:

```mermaid
sequenceDiagram
    autonumber
    actor User as User (ADK Web / CLI)
    participant Pipe as SequentialAgent
    participant Fix as 1. fixture_agent (Flash)
    participant Res as 2. research_agent (Pro)
    participant Quant as 3. quant_analyst_agent (Flash)
    participant Engine as Deterministic Core (Python)
    participant Synth as 4. lead_synthesizer_agent (Pro)

    User->>Pipe: "Analyze today's UCL matches" (or "without rag")
    Pipe->>Fix: _date_banner() + FIXTURE_PROMPT (0 extra tool turns)
    Fix->>Engine: get_candidate_fixtures() + get_matches_stats_bundle()
    Note over Engine: Smart Fallback: API-Football -> ESPN soccer/all<br/>+ Empirical Bayes Shrinkage (K=4.0) + _MATCH_STATS_BY_ID commit
    Engine-->>Fix: Verified GF/GA, Last-10 Goal Arrays, canonical_match_id
    Fix-->>Pipe: state["candidate_fixtures"]

    Pipe->>Res: Dynamic RAG Switch + Golden Dataset Few-Shot Rubric
    Res->>Engine: get_matches_injuries_transfermarkt(matches)
    Note over Engine: Parallel lxml scraping (excludes "Risk of suspension")<br/>+ _TM_VERIFIED_ABSENCES_BY_TEAM commit
    alt RAG Switch ON (Default)
        Res->>Engine: query_tactical_rag_batch(queries)
        Note over Engine: MCP Toolbox -> pgvector -> Local .semantic_cache.json
    else RAG Switch OFF ("without rag" / "--no-rag")
        Note over Res,Engine: before_tool_callback deterministically blocks RAG execution
    end
    Res-->>Pipe: state["match_research_notes"] (Absences + Evidence-Backed Motivation)

    Pipe->>Quant: QUANT_PROMPT + Golden Dataset Rubric
    Quant->>Engine: evaluate_matches_batch(matches)
    Note over Engine: 1. Hydrate missing stats & repair zero-weight/negative injury dicts from cache<br/>2. Exponential injury saturation (max -30% attack / +25% def vuln)<br/>3. Deterministic UCL/UEL/UECL detection + Evidence Guardrail (<8 chars / hype -> normal)<br/>4. Match-level motivation cap ([-5%, +6%]) + Dixon-Coles Matrix (rho=-0.08)<br/>5. Multi-Market 3-4 Coupon Portfolio (max 1 shared match) + Full Audit Trail
    Engine-->>Quant: evaluations + coupons_bundle + audit_trail
    Quant-->>Pipe: state["math_evaluations"]

    Pipe->>Synth: Merge 3-Stage State + Transparency Audit Template
    Synth-->>User: Executive Table + Multi-Market Coupons + Per-Match Audit Report
```

---

## 5. Hybrid Agentic RAG & Smart Multi-Source Data Pipeline

**NeuroPitch** implements a dual-channel ingestion and retrieval architecture supporting both **automated dual-source background ingestion (`auto_ingest.py`)** and a **zero-friction drop-folder (`match_previews/*.md`)** for official UEFA Press Kits (`manual_rag.py`). If Docker/PostgreSQL is offline, semantic search seamlessly degrades to a local vector cache (`.semantic_cache.json`):

```mermaid
flowchart LR
    subgraph INGEST["Ingestion Channels"]
        AUTO["auto_ingest.py<br/>Smart Dual-Source Merge:<br/>1. API-Football Primary<br/>2. Per-Match ESPN Fallback<br/>3. DuckDuckGo Previews"]
        MANUAL["match_previews/*.md | *.txt<br/>Manual Press-Kit Drop Folder<br/>(SHA-256 Manifest Tracked)"]
    end

    subgraph TRANSFORM["Semantic Splitting & Batch Embedding"]
        SPLIT["SemanticSplitter (ingestion.py)<br/>3 Tactical Facets: injuries / tactics / motivation<br/>+ 3-Tier Malformed JSON Recovery"]
        EMB["EmbeddingService<br/>gemini-embedding-001 (768-dim)<br/>Batch batchEmbedContents + 503 Backoff"]
    end

    subgraph STORE["Dual-Tier Vector Storage (Zero-Downtime)"]
        PG[("PostgreSQL 16 + pgvector<br/>Table: match_context<br/>HNSW Cosine Index")]
        CACHE[("Local Vector Cache<br/>match_previews/.semantic_cache.json<br/>(Instant Offline Fallback)")]
    end

    subgraph RETRIEVE["Zero-Trust Retrieval Plane"]
        TB["Google MCP Toolbox (tools.yaml)<br/>Prepared Statement ($1, $2, $3)<br/>0% SQL Injection Surface"]
        QBATCH["query_tactical_rag_batch()<br/>Single-Turn Multi-Team<br/>Cosine Similarity Retrieval"]
    end

    AUTO --> SPLIT --> EMB --> PG
    MANUAL --> SPLIT
    EMB --> CACHE

    PG <--> TB
    TB --> QBATCH
    PG -.->|"If Toolbox Down:<br/>Direct Parameterized psycopg2"| QBATCH
    CACHE -.->|"If Docker / Postgres Offline:<br/>Local Cosine Vector Search"| QBATCH
```

---

## 6. Sub-Agent Responsibilities & Cognitive Guardrails

### 6.1. Provider-Agnostic Tiered Model Routing (`goal_2_3_agent/agent.py`)
`_build_model()` routes `"gemini-..."` identifiers through ADK's native `Gemini` client (with `HttpRetryOptions` on `500/503/504`) and `"provider/model"` identifiers (such as `openrouter/nvidia/nemotron-...`, `groq/...`, `mistral/...`) through ADK's `LiteLlm` adapter.

1. **`fixture_agent` (`FLASH_MODEL` → `output_key: "candidate_fixtures"`):**
   Receives zero-turn calendar context via `_date_banner()`, fetches target fixtures across 13 leagues, and compiles verified home/away goal rates and 10-match total-goal sequences in one `get_matches_stats_bundle` call.
2. **`research_agent` (`PRO_MODEL` → `output_key: "match_research_notes"`):**
   Scrapes live structured injuries and suspensions from Transfermarkt (`get_matches_injuries_transfermarkt`, explicitly filtering out *"Risk of suspension"* yellow-card-limit boxes) and retrieves tactical/press-kit chunks via `query_tactical_rag_batch`.
3. **`quant_analyst_agent` (`FLASH_MODEL` → `output_key: "math_evaluations"`):**
   Maps research artifacts into `evaluate_matches_batch` without performing arithmetic. Protected by **Anti-Shadowing Hydration** (repairing unweighted `{player, position}` dicts, negative numbers, and whole-number percentages like `-15` → `0.15` before clamping) and `injury_handoff_warning` telemetry.
4. **`lead_synthesizer_agent` (`PRO_MODEL` → `output_key: "final_2_3_goal_report"`):**
   Tool-free executive synthesizer producing the summary table, borderline alerts (`⚠️ Borderline`), multi-market coupon cards, and a 4-point per-match **Data Verification & Transparency Audit**.

### 6.2. Two-Layer Deterministic Chat RAG Switch
Users can toggle RAG directly in natural language (e.g., `"analyze today's matches without rag"`, `"rag kullanma"`, `"--no-rag"`):
- **Layer 1 (Dynamic Prompting):** Reconfigures `research_agent` and `lead_synthesizer_agent` into *Pure Statistics + Transfermarkt Mode*.
- **Layer 2 (Hard Runtime Callback):** `_rag_switch_before_tool_callback` intercepts and blocks `query_tactical_rag_batch` even if the LLM attempts to invoke it.

---

## 7. Neuro-Symbolic Quantitative Core & Multi-Market Portfolio Engine

All mathematical modeling resides in `goal_2_3_agent/tools.py` and `goal_2_3_agent/espn_stats.py`:

### 7.1. Small-Sample Protected Empirical Bayes Goal Rates
To avoid early-round tournament distortions (e.g., `0.0 GA` across only 2 UCL home games), ESPN's all-competition schedule (`soccer/all`, ~20–26 official matches) is blended with venue scaling ($w_{\text{opp}} = 0.35$) and a league prior ($K = 4.0$ matches):

$$\hat{\mu}_{\text{side}} = \frac{\sum G_{\text{side}} + w_{\text{opp}} \cdot s_{\text{venue}} \sum G_{\text{other}} + K \cdot \mu_{\text{league}}}{n_{\text{side}} + w_{\text{opp}} \cdot n_{\text{other}} + K}$$

### 7.2. Base Expected Goals ($\lambda$)
$$\lambda_{\text{home}}^{\text{base}} = \left(\frac{\text{GF}_{\text{home}}}{\bar{G}_{\text{league, home}}}\right) \times \left(\frac{\max(\text{GA}_{\text{away}}, 0.35)}{\bar{G}_{\text{league, home}}}\right) \times \bar{G}_{\text{league, home}}$$

$$\lambda_{\text{away}}^{\text{base}} = \left(\frac{\text{GF}_{\text{away}}}{\bar{G}_{\text{league, away}}}\right) \times \left(\frac{\max(\text{GA}_{\text{home}}, 0.35)}{\bar{G}_{\text{league, away}}}\right) \times \bar{G}_{\text{league, away}}$$

### 7.3. Diminishing-Returns Injury Saturation (`_saturate_effect`)
Individual absences are normalized and passed through an exponential saturation curve ($C_{\text{atk}} = 0.30$, $C_{\text{def}} = 0.25$):

$$\Delta_{\text{eff}}(S, C_{\max}) = C_{\max} \cdot \left(1 - e^{-S / C_{\max}}\right)$$

$$\lambda_{\text{home}}^{\text{inj}} = \lambda_{\text{home}}^{\text{base}} \cdot \left(1 - \Delta_{\text{atk, home}}\right) \cdot \left(1 + \Delta_{\text{def, away}}\right)$$

### 7.4. Evidence-Gated Motivation & Match-Level Cap (`[-5%, +6%]`)
- **Standard Domestic Bypass:** `match_format == "league"` and `is_critical_week == False` bypasses motivation at `1.0 / 1.0` (`standard_league_match_bypassed`).
- **Deterministic UEFA Override:** `league_id in {2, 3, 848}` or `uefa.champions / uefa.europa / uefa.europa.conf / UCL / UEL / UECL` automatically enforces `match_format="tournament"` while keeping default multipliers neutral (`normal`: `1.0 / 1.0`) unless verified evidence exists.
- **Calibrated Multipliers:** `low: (0.96, 1.02)`, `normal: (1.00, 1.00)`, `high: (1.025, 1.01)`, `must_win: (1.045, 1.025)`.
- **Proportional Match Cap:** Net match-level ratio $\lambda_{\text{total}}^{\text{raw}} / \lambda_{\text{total}}^{\text{inj}}$ is clamped to $[0.95, 1.06]$ proportionally across both teams.

### 7.5. Dixon-Coles Bivariate Poisson Matrix & Multi-Market Portfolio Optimizer
A `0-0` to `5-5` score grid is adjusted for low-score dependence ($\rho = -0.08$) and normalized:

$$P(X = x, Y = y) = \tau_{\rho}(x, y, \lambda_{\text{home}}, \lambda_{\text{away}}) \cdot \frac{\lambda_{\text{home}}^x e^{-\lambda_{\text{home}}}}{x!} \cdot \frac{\lambda_{\text{away}}^y e^{-\lambda_{\text{away}}}}{y!}$$

- **Classification & Borderline Alerts (`±4%`):** Evaluates `2-3 Goals` (`P >= 44%`, `P(0-1) <= 42%`, `P(4+) <= 36%`, `Chaos < 68`), `Alternative: Over 2.5` (`P(4+) > 36%`), and `Alternative: Under 2.5` (`P(0-1) > 42%`), flagging matches within `±4%` of cutoffs as `borderline_warning: true`.
- **Diversified Coupon Portfolio (`build_2_3_goal_coupons`):** Constructs up to **4 distinct multi-market combinations** (2–4 legs each, enforcing `max_overlap = 1` shared match between any pair of coupons) with exact independent hit probability $P_{\text{coupon}} = \prod_{i=1}^{k} p_i$ and weakest-leg diagnostics.

---

## 8. Repository Structure

```text
neuropitch/
├── goal_2_3_agent/
│   ├── data/
│   │   └── motivation_golden_dataset.json  # 12-scenario Golden Dataset v1.0 (few-shot + eval)
│   ├── __init__.py                         # ADK package discovery entrypoint
│   ├── agent.py                            # SequentialAgent, Gemini/LiteLlm router, RAG callbacks
│   ├── prompts.py                          # 4-stage system prompts + cached Golden Dataset loader
│   ├── tools.py                            # Deterministic math core, Evidence Guardrail, portfolio engine
│   ├── api_football.py                     # API-Football v3 client + verified session stats store
│   ├── espn_stats.py                       # Keyless live ESPN soccer/all client + Empirical Bayes
│   ├── transfermarkt.py                    # Parallel lxml Transfermarkt injury/suspension scraper
│   └── web_search.py                       # Parallel DuckDuckGo search tool
├── match_previews/                         # Drop folder for UEFA Press Kits / tactical previews (.md/.txt)
├── tests/
│   └── test_motivation_golden.py           # Golden Dataset schema, Evidence Guardrail & +6% cap tests
├── auto_ingest.py                          # Smart Dual-Source (API-Football -> ESPN) + DDG RAG feeder
├── manual_rag.py                           # Local drop-folder semantic RAG + .semantic_cache.json engine
├── ingestion.py                            # 3-way SemanticSplitter + 768-dim Embedding + pgvector writer
├── database.py                             # PostgreSQL pgvector schema & HNSW index bootstrapper
├── build_toolbox_config.py                 # Google MCP Toolbox tools.yaml generator
├── tools.yaml                              # Declarative parameterized SQL ($1, $2, $3) toolset config
├── docker-compose.yml                      # pgvector/pgvector:pg16 container definition
├── main.py                                 # Interactive & CLI runner
├── test_math.py                            # Dixon-Coles, saturation, cache-shadowing & portfolio tests
├── test_api_football.py                    # API-Football caching & plan-restriction fallback tests
├── test_transfermarkt.py                   # Transfermarkt HTML parser & club-matching tests
├── test_manual_rag.py                      # Local semantic RAG & chat RAG-switch callback tests
├── test_auto_ingest.py                     # Smart Fallback merge pipeline tests
├── test_ingestion.py                       # SemanticSplitter JSON recovery & parameterized SQL tests
├── requirements.txt                        # Python dependencies
├── .env.example                            # Sanitized environment template (zero real keys)
└── .gitignore                              # Isolates .env, .adk/session.db, and local vector caches
```

---

## 9. Quickstart, Execution & Testing

### 9.1. Environment Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 9.2. Environment Variables (`.env`)
```bash
cp .env.example goal_2_3_agent/.env
```
Populate `goal_2_3_agent/.env` with your personal keys (protected by `.gitignore`):
```env
GOOGLE_API_KEY=your_google_api_key_here
OPENROUTER_API_KEY=your_openrouter_api_key_here
PRO_MODEL=openrouter/nvidia/nemotron-3-ultra-550b-a55b:free
FLASH_MODEL=openrouter/nvidia/nemotron-3.5-lightning:free
API_FOOTBALL_KEY=your_api_football_key_here
```

### 9.3. Visual Developer UI (`adk web`)
```bash
.venv/bin/adk web
```
Select `goal_2_3_agent` in the browser UI to inspect live **Events**, **State** transitions, and `audit_trail` payloads:
- **With Hybrid Semantic RAG (Default):** `"Analyze today's Champions League matches"`
- **Pure Stats + Transfermarkt Mode (RAG Off):** `"Analyze today's matches without rag"`

### 9.4. CLI & Local Press-Kit Semantic Cache
```bash
# Pre-warm local vector embeddings from match_previews/*.md into .semantic_cache.json
.venv/bin/python manual_rag.py --warm-local

# Run CLI analysis for specific dates and leagues (e.g., UCL [2])
.venv/bin/python main.py --date-from 2026-12-09 --date-to 2026-12-09 --leagues 2
```

### 9.5. Optional PostgreSQL `pgvector` + Google MCP Toolbox Stack
```bash
docker compose up -d
.venv/bin/python database.py
.venv/bin/python build_toolbox_config.py
.venv/bin/python auto_ingest.py --days-ahead 1 --leagues 2,39,203
```

### 9.6. Automated Test Suite (`pytest`)
```bash
.venv/bin/python -m pytest -v
```

---

## 10. Security & Zero-Trust Secret Hygiene

- **Zero Hardcoded Secrets:** `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`, `API_FOOTBALL_KEY`, and database credentials live exclusively in local `.env` files; `tools.yaml` resolves `${POSTGRES_PASSWORD}` dynamically from the environment at runtime.
- **Runtime Session & Cache Isolation:** Local SQLite conversation history generated by `adk web` (`goal_2_3_agent/.adk/session.db`) and local embedding caches (`match_previews/.semantic_cache.json`, `.ingested_manifest.json`) are strictly excluded via `.gitignore`.
- **Pre-Push Verification:** After running `git init && git add .`, verify via `git status` that no `.env` or `.db` artifacts appear in the staging area before pushing to a remote repository.
