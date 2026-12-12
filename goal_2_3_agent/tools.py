"""2-3 Gol Analiz Sub-Agent Sistemi için deterministik Python FunctionTool modülü.

Bu modüldeki tüm fonksiyonlar Google ADK `FunctionTool` sözleşmesine uygun olarak
tam tip anotasyonlu, detaylı docstring'li ve JSON-serializable (`dict`) çıktı
üretecek şekilde tasarlanmıştır. Tüm sayısal hesaplamalar deterministik olarak
burada yapılır; LLM hiçbir matematiksel işlem yürütmez.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import os
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

from .prompts import (
    MOTIVATION_GOLDEN_DATASET_PATH,
    format_motivation_few_shot_rubric,
    load_motivation_golden_dataset,
)

# Güvenli varsayılan sabitler
DEFAULT_LEAGUE_HOME_GF = 1.50
DEFAULT_LEAGUE_AWAY_GF = 1.15
DEFAULT_REST_DAYS_FALLBACK = 5
MIN_LAMBDA = 0.05
MIN_EFFECTIVE_GA_FLOOR = 0.35  # 2 maçlık 0.0 GA dar örnekleminin rakip xG'sini sıfırlamasını önler
SOFT_CAP_TEAM_LAMBDA = 2.60
MAX_SINGLE_TEAM_LAMBDA = 3.40
MAX_PLAYER_EFFECT = 0.18  # Tek oyuncu maksimum hücum düşüşü (%18)
MAX_PLAYER_DEF_EFFECT = 0.15  # Tek oyuncu maksimum savunma zaafiyeti (%15)
MAX_TEAM_ATTACK_DROP = 0.30  # Çoklu sakatlıkta bile azalan verimle maksimum net hücum düşüşü (-%30)
MAX_TEAM_DEFENSE_VULN = 0.25  # Çoklu sakatlıkta bile maksimum net savunma zaafiyeti (+%25)
MIN_ATTACK_MULTIPLIER = 1.0 - MAX_TEAM_ATTACK_DROP
MAX_DEFENSE_VULN_MULTIPLIER = 1.0 + MAX_TEAM_DEFENSE_VULN
LOW_REST_THRESHOLD_DAYS = 3
MAX_SCORE_GOALS = 5

# Geçici şalter: ESPN API lig-bazlı takvimde Avrupa kupası maçlarını görmediği için
# rest_days verisi (ör. 8-9 gün) yanıltıcı olabiliyor; dinlenme çarpanı sabit 1.0 tutulur.
REST_MODIFIER_ENABLED = False
NEUTRAL_REST_MODIFIER = 1.0

# Web Fallback modunda lig ortalaması bulunamazsa kullanılacak referans (ev, deplasman) gol ortalamaları
LEAGUE_GOAL_REFERENCE: dict[str, tuple[float, float]] = {
    "premier league": (1.62, 1.32),
    "la liga": (1.48, 1.12),
    "serie a": (1.46, 1.18),
    "bundesliga": (1.72, 1.38),
    "ligue 1": (1.52, 1.20),
    "süper lig": (1.56, 1.22),
    "super lig": (1.56, 1.22),
    "eredivisie": (1.74, 1.36),
    "primeira liga": (1.48, 1.14),
    "jupiler pro league": (1.58, 1.24),
    "belgian pro league": (1.58, 1.24),
    "scottish premiership": (1.54, 1.20),
    "austrian bundesliga": (1.56, 1.24),
    "champions league": (1.65, 1.30),
    "europa league": (1.58, 1.24),
    "conference league": (1.56, 1.20),
}

_SCORE_PATTERN = re.compile(r"(\d+)\s*[-:–—]\s*(\d+)")

# Bağlamsal motivasyon düzeltme ölçekleri (Golden Dataset v1.0 — muhafazakâr çarpanlar)
# Her değer (hücum_çarpanı, savunma_zaafiyeti_çarpanı) çiftidir.
MOTIVATION_MODIFIER_MAP: dict[str, tuple[float, float]] = {
    "low": (0.96, 1.02),
    "normal": (1.00, 1.00),
    "neutral": (1.00, 1.00),  # Geriye dönük uyumluluk ('normal' eşanlamlısı)
    "high": (1.025, 1.01),
    "must_win": (1.045, 1.025),
    # Geriye dönük eski etiketler
    "rotated": (0.96, 1.02),
    "draw_enough": (0.96, 0.98),
}
MIN_MOTIVATION_MODIFIER = 0.80
MAX_MOTIVATION_MODIFIER = 1.20
MOTIVATION_MIN_EVIDENCE_CHARS = 8
MOTIVATION_MAX_TOTAL_RATIO = 1.06  # Maç bazlı maksimum toplam motivasyon artışı (+%6)
MOTIVATION_MIN_TOTAL_RATIO = 0.95  # Maç bazlı maksimum toplam motivasyon düşüşü (-%5)

# Kupon eleme ve çeşitlilik eşikleri (maç sonuçlarına göre tek yerden ince ayar yapılabilir)
COUPON_MIN_PROB_2_3 = 0.44
COUPON_MIN_PROB_OVER_UNDER = 0.58  # 2.5 Üst / 2.5 Alt maçlarının karma kupon havuzuna giriş eşiği
COUPON_MAX_PROB_0_1 = 0.42
COUPON_MAX_PROB_4_PLUS = 0.36
COUPON_BORDERLINE_MARGIN = 0.04  # Eşiklerin ±%4 komşuluğundaki maçlar için sınır uyarısı
COUPON_MAX_CHAOS_SCORE = 67.99
COUPON_MIN_LEGS = 2
COUPON_MAX_LEGS = 4
COUPON_MAX_OVERLAP = 1
COUPON_TARGET_COUNT = 4


def _clamp(value: float, low: float, high: float) -> float:
    """Değeri [low, high] aralığına sınırlar."""
    return max(low, min(high, value))


def _dixon_coles_tau(
    home_goals: int,
    away_goals: int,
    lambda_home: float,
    lambda_away: float,
    rho: float,
) -> float:
    """Dixon-Coles düşük skor düzeltme katsayısını (tau) hesaplar."""
    if home_goals == 0 and away_goals == 0:
        tau = 1.0 - (lambda_home * lambda_away * rho)
    elif home_goals == 1 and away_goals == 0:
        tau = 1.0 + (lambda_away * rho)
    elif home_goals == 0 and away_goals == 1:
        tau = 1.0 + (lambda_home * rho)
    elif home_goals == 1 and away_goals == 1:
        tau = 1.0 - rho
    else:
        tau = 1.0
    return max(0.0, tau)


def build_match_lambda(
    home_home_gf: float,
    home_home_ga: float,
    away_away_gf: float,
    away_away_ga: float,
    league_home_gf: float,
    league_away_gf: float,
    home_rest_days: int,
    away_rest_days: int,
) -> dict[str, Any]:
    """İç/dış saha gol ortalamalarını lig ortalamalarına oranlayarak baz lambda değerlerini üretir.

    Ev sahibinin iç saha hücum/savunma verileri ile deplasman takımının dış saha
    hücum/savunma verilerini lig ortalamalarına göre normalize eder. Dinlenme günü
    düşükse (<= 3 gün) fikstür yorgunluğu / tempo düşüşü bayrağı ve notu üretir.

    Args:
        home_home_gf: Ev sahibinin iç sahada maç başı attığı gol ortalaması.
        home_home_ga: Ev sahibinin iç sahada maç başı yediği gol ortalaması.
        away_away_gf: Deplasman takımının dış sahada maç başı attığı gol ortalaması.
        away_away_ga: Deplasman takımının dış sahada maç başı yediği gol ortalaması.
        league_home_gf: Ligdeki ev sahibi takımların maç başı gol ortalaması.
        league_away_gf: Ligdeki deplasman takımlarının maç başı gol ortalaması.
        home_rest_days: Ev sahibinin son maçından bu yana geçen dinlenme günü sayısı.
        away_rest_days: Deplasman takımının son maçından bu yana geçen dinlenme günü sayısı.

    Returns:
        Baz beklenen goller (`base_lambda_home`, `base_lambda_away`), dinlenme
        günleri, düşük dinlenme bayrağı (`low_rest_flag`) ve `fatigue_note` içeren sözlük.
    """
    safe_league_home_gf = league_home_gf if league_home_gf > 0 else DEFAULT_LEAGUE_HOME_GF
    safe_league_away_gf = league_away_gf if league_away_gf > 0 else DEFAULT_LEAGUE_AWAY_GF

    safe_home_gf = max(0.0, float(home_home_gf))
    safe_home_ga = max(MIN_EFFECTIVE_GA_FLOOR, float(home_home_ga))
    safe_away_gf = max(0.0, float(away_away_gf))
    safe_away_ga = max(MIN_EFFECTIVE_GA_FLOOR, float(away_away_ga))

    home_attack = safe_home_gf / safe_league_home_gf
    away_def_vuln = safe_away_ga / safe_league_home_gf
    base_lambda_home = max(MIN_LAMBDA, home_attack * away_def_vuln * safe_league_home_gf)

    away_attack = safe_away_gf / safe_league_away_gf
    home_def_vuln = safe_home_ga / safe_league_away_gf
    base_lambda_away = max(MIN_LAMBDA, away_attack * home_def_vuln * safe_league_away_gf)

    # Uç dar-örneklem taşmalarına karşı yumuşak tavan (2.60 altındaki normal lambdalara hiç dokunmaz)
    if base_lambda_home > SOFT_CAP_TEAM_LAMBDA:
        base_lambda_home = min(
            MAX_SINGLE_TEAM_LAMBDA,
            SOFT_CAP_TEAM_LAMBDA + 0.35 * (base_lambda_home - SOFT_CAP_TEAM_LAMBDA),
        )
    if base_lambda_away > SOFT_CAP_TEAM_LAMBDA:
        base_lambda_away = min(
            MAX_SINGLE_TEAM_LAMBDA,
            SOFT_CAP_TEAM_LAMBDA + 0.35 * (base_lambda_away - SOFT_CAP_TEAM_LAMBDA),
        )

    home_rest = max(0, int(home_rest_days))
    away_rest = max(0, int(away_rest_days))

    if not REST_MODIFIER_ENABLED:
        # Geçici olarak devre dışı: rest_days değeri ne olursa olsun her iki takım için sabit 1.0
        home_rest_modifier = NEUTRAL_REST_MODIFIER
        away_rest_modifier = NEUTRAL_REST_MODIFIER
        low_rest_flag = False
        rest_modifier_status = "disabled_neutral_1.0"
        fatigue_note = (
            "Dinlenme günü çarpanı geçici olarak devre dışı (sabit 1.0); "
            "ESPN lig bazlı kısıtlaması nedeniyle rest_days lambda hesabını etkilemiyor."
        )
    else:
        home_rest_modifier = NEUTRAL_REST_MODIFIER
        away_rest_modifier = NEUTRAL_REST_MODIFIER
        fatigued_sides: list[str] = []
        if home_rest <= LOW_REST_THRESHOLD_DAYS:
            fatigued_sides.append(f"Ev sahibi ({home_rest} gün)")
        if away_rest <= LOW_REST_THRESHOLD_DAYS:
            fatigued_sides.append(f"Deplasman ({away_rest} gün)")

        low_rest_flag = len(fatigued_sides) > 0
        rest_modifier_status = "active"
        if low_rest_flag:
            fatigue_note = (
                f"Düşük dinlenme süresi tespit edildi: {', '.join(fatigued_sides)}. "
                "Fikstür yorgunluğu nedeniyle maç temposunda düşüş veya rotasyon riski olabilir."
            )
        else:
            fatigue_note = "Her iki takım için dinlenme süresi normal; belirgin fikstür yorgunluğu yok."

    base_lambda_home = max(MIN_LAMBDA, base_lambda_home * home_rest_modifier)
    base_lambda_away = max(MIN_LAMBDA, base_lambda_away * away_rest_modifier)

    return {
        "base_lambda_home": round(base_lambda_home, 4),
        "base_lambda_away": round(base_lambda_away, 4),
        "home_rest_days": home_rest,
        "away_rest_days": away_rest,
        "home_rest_modifier": home_rest_modifier,
        "away_rest_modifier": away_rest_modifier,
        "rest_modifier_status": rest_modifier_status,
        "low_rest_flag": low_rest_flag,
        "fatigue_note": fatigue_note,
    }


def _saturate_effect(raw_sum: float, max_cap: float) -> float:
    """Çoklu sakatlıkların doğrusal toplanıp patlamasını önleyen azalan-verim (diminishing returns) eğrisi.

    Formül: `max_cap * (1 - exp(-raw_sum / max_cap))`
    - 0 eksik -> 0.0
    - Tek eksik (ör. 0.12) -> ~0.10
    - 6-8 eksik (ör. raw_sum = 1.20) -> asla -%120 olmaz, yumuşakça `max_cap` (%30 / %25) sınırına yakınsar.
    """
    if raw_sum <= 0.0 or max_cap <= 0.0:
        return 0.0
    return _clamp(max_cap * (1.0 - math.exp(-raw_sum / max_cap)), 0.0, max_cap)


def _parse_impact_value(raw_val: Any) -> float:
    """Sakatlık katsayısını pozitif orana normalize eder (`-0.12` -> `0.12`, `15` / `-15` -> `0.15`)."""
    if raw_val is None:
        return 0.0
    if isinstance(raw_val, str):
        cleaned = raw_val.strip().replace("%", "").strip()
        if not cleaned:
            return 0.0
        try:
            val = float(cleaned)
        except ValueError:
            return 0.0
    else:
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            return 0.0

    if not math.isfinite(val):
        return 0.0
    val = abs(val)
    # LLM 0.15 yerine 15 veya -15 (yüzde tam sayı) gönderirse tavana yapıştırmadan önce /100 ölçekle
    if val > 1.0:
        val = val / 100.0
    return val


def _extract_normalized_impacts(item: dict[str, Any]) -> tuple[float, float]:
    """Oyuncu sözlüğünden alternatif anahtarları ve negatif/yüzde değerleri okuyup `(atk_drop, def_vuln)` döndürür."""
    raw_atk = None
    for k in ("attack_drop", "attack_impact", "atk_drop", "atk_impact"):
        if item.get(k) is not None:
            raw_atk = item.get(k)
            break

    raw_def = None
    for k in ("defense_vuln", "defense_impact", "def_vuln", "def_impact", "def_drop"):
        if item.get(k) is not None:
            raw_def = item.get(k)
            break

    return _parse_impact_value(raw_atk), _parse_impact_value(raw_def)


def apply_injury_adjustment(
    base_lambda_home: float,
    base_lambda_away: float,
    home_absences: list[dict[str, Any]],
    away_absences: list[dict[str, Any]],
) -> dict[str, Any]:
    """Eksik/sakat/cezalı oyuncuların taktik etki katsayılarını azalan-verim doygunluğuyla baz lambdalara uygular.

    Gerçek futbolda 5 eksik olduğunda takım sahaya 6 kişi çıkmaz, yedek oyuncular girer;
    bu nedenle tekil ağırlıklar doğrudan toplanmak yerine üstel azalan-verim eğrisinden
    geçirilerek net takım hücum düşüşü en fazla `-%30` (`x0.70`), savunma zaafiyeti ise
    en fazla `+%25` (`x1.25`) ile sınırlandırılır.

    Args:
        base_lambda_home: Ev sahibinin baz beklenen gol değeri.
        base_lambda_away: Deplasman takımının baz beklenen gol değeri.
        home_absences: Ev sahibi eksik oyuncu listesi.
        away_absences: Deplasman takımı eksik oyuncu listesi.

    Returns:
        Düzeltilmiş `adj_lambda_home`, `adj_lambda_away`, `total_adj_lambda`, net takım
        çarpanları (`net_multipliers`), uygulanan eksik sayıları ve `adjustment_summary` içeren sözlük.
    """
    summary: list[str] = []
    applied_home_count = 0
    applied_away_count = 0

    home_raw_atk = 0.0
    home_raw_def = 0.0
    for item in home_absences or []:
        player = str(item.get("player") or item.get("player_name") or "Bilinmeyen Oyuncu")
        role = str(item.get("role") or item.get("position") or "Belirtilmedi")
        norm_atk, norm_def = _extract_normalized_impacts(item)
        atk_drop = _clamp(norm_atk, 0.0, MAX_PLAYER_EFFECT)
        def_vuln = _clamp(norm_def, 0.0, MAX_PLAYER_DEF_EFFECT)
        if atk_drop <= 0.0 and def_vuln <= 0.0:
            continue

        applied_home_count += 1
        home_raw_atk += atk_drop
        home_raw_def += def_vuln
        src_tag = " [TM-otomatik]" if item.get("source") == "transfermarkt_auto_hydrated" else ""
        summary.append(
            f"Ev eksik{src_tag}: {player} ({role}) -> bireysel ağırlık hücum -{atk_drop:.0%}, savunma zaafı +{def_vuln:.0%}"
        )

    away_raw_atk = 0.0
    away_raw_def = 0.0
    for item in away_absences or []:
        player = str(item.get("player") or item.get("player_name") or "Bilinmeyen Oyuncu")
        role = str(item.get("role") or item.get("position") or "Belirtilmedi")
        norm_atk, norm_def = _extract_normalized_impacts(item)
        atk_drop = _clamp(norm_atk, 0.0, MAX_PLAYER_EFFECT)
        def_vuln = _clamp(norm_def, 0.0, MAX_PLAYER_DEF_EFFECT)
        if atk_drop <= 0.0 and def_vuln <= 0.0:
            continue

        applied_away_count += 1
        away_raw_atk += atk_drop
        away_raw_def += def_vuln
        src_tag = " [TM-otomatik]" if item.get("source") == "transfermarkt_auto_hydrated" else ""
        summary.append(
            f"Deplasman eksik{src_tag}: {player} ({role}) -> bireysel ağırlık hücum -{atk_drop:.0%}, savunma zaafı +{def_vuln:.0%}"
        )

    home_eff_atk_drop = _saturate_effect(home_raw_atk, MAX_TEAM_ATTACK_DROP)
    home_eff_def_vuln = _saturate_effect(home_raw_def, MAX_TEAM_DEFENSE_VULN)
    away_eff_atk_drop = _saturate_effect(away_raw_atk, MAX_TEAM_ATTACK_DROP)
    away_eff_def_vuln = _saturate_effect(away_raw_def, MAX_TEAM_DEFENSE_VULN)

    home_attack_mult = _clamp(1.0 - home_eff_atk_drop, MIN_ATTACK_MULTIPLIER, 1.0)
    away_attack_mult = _clamp(1.0 - away_eff_atk_drop, MIN_ATTACK_MULTIPLIER, 1.0)
    home_def_vuln_mult = _clamp(1.0 + home_eff_def_vuln, 1.0, MAX_DEFENSE_VULN_MULTIPLIER)
    away_def_vuln_mult = _clamp(1.0 + away_eff_def_vuln, 1.0, MAX_DEFENSE_VULN_MULTIPLIER)

    safe_base_home = max(MIN_LAMBDA, float(base_lambda_home))
    safe_base_away = max(MIN_LAMBDA, float(base_lambda_away))

    adj_lambda_home = max(MIN_LAMBDA, safe_base_home * home_attack_mult * away_def_vuln_mult)
    adj_lambda_away = max(MIN_LAMBDA, safe_base_away * away_attack_mult * home_def_vuln_mult)
    total_adj_lambda = adj_lambda_home + adj_lambda_away

    net_multipliers = {
        "home_attack_multiplier": round(home_attack_mult, 4),
        "home_attack_change_pct": round(-home_eff_atk_drop * 100.0, 1),
        "home_defense_vuln_multiplier": round(home_def_vuln_mult, 4),
        "home_defense_vuln_pct": round(home_eff_def_vuln * 100.0, 1),
        "away_attack_multiplier": round(away_attack_mult, 4),
        "away_attack_change_pct": round(-away_eff_atk_drop * 100.0, 1),
        "away_defense_vuln_multiplier": round(away_def_vuln_mult, 4),
        "away_defense_vuln_pct": round(away_eff_def_vuln * 100.0, 1),
    }

    if not summary:
        summary.append("Kritik sakat veya cezalı eksik bildirilmedi; baz lambda korundu.")
    else:
        summary.append(
            "NET UYGULANAN TAKIM ÇARPANLARI (Azalan Verim Doygunluklu — Asla Doğrudan Toplanmaz): "
            f"Ev Hücum x{home_attack_mult:.3f} ({-home_eff_atk_drop * 100.0:+.1f}%), "
            f"Ev Savunma Zaafiyeti x{home_def_vuln_mult:.3f} (+{home_eff_def_vuln * 100.0:.1f}%) | "
            f"Deplasman Hücum x{away_attack_mult:.3f} ({-away_eff_atk_drop * 100.0:+.1f}%), "
            f"Deplasman Savunma Zaafiyeti x{away_def_vuln_mult:.3f} (+{away_eff_def_vuln * 100.0:.1f}%)"
        )

    return {
        "adj_lambda_home": round(adj_lambda_home, 4),
        "adj_lambda_away": round(adj_lambda_away, 4),
        "total_adj_lambda": round(total_adj_lambda, 4),
        "net_multipliers": net_multipliers,
        "applied_home_count": applied_home_count,
        "applied_away_count": applied_away_count,
        "applied_total_count": applied_home_count + applied_away_count,
        "adjustment_summary": summary,
    }


def calculate_poisson_2_3_goals(
    adj_lambda_home: float,
    adj_lambda_away: float,
    rho: float = -0.08,
) -> dict[str, Any]:
    """Dixon-Coles düzeltmeli Poisson skor matrisiyle 2-3 gol olasılığını hesaplar.

    0-0 ile 5-5 arasındaki tüm skorlar için bağımsız Poisson olasılıklarını üretir,
    düşük skorlu hücrelere (`0-0`, `1-0`, `0-1`, `1-1`) Dixon-Coles `rho` düzeltmesi
    uygular, matrisi normalize eder ve gol bantlarına göre olasılıkları toplar.

    Args:
        adj_lambda_home: Ev sahibinin düzeltilmiş beklenen gol değeri.
        adj_lambda_away: Deplasman takımının düzeltilmiş beklenen gol değeri.
        rho: Dixon-Coles korelasyon parametresi (varsayılan `-0.08`).

    Returns:
        `prob_2_3_goals`, `prob_0_1_goals`, `prob_4_plus_goals` ve en olası ilk 5
        skoru (`most_likely_scores`) içeren sözlük.
    """
    lam_h = max(MIN_LAMBDA, float(adj_lambda_home))
    lam_a = max(MIN_LAMBDA, float(adj_lambda_away))
    rho_val = float(rho)

    home_probs = [
        (lam_h**k) * math.exp(-lam_h) / math.factorial(k)
        for k in range(MAX_SCORE_GOALS + 1)
    ]
    away_probs = [
        (lam_a**k) * math.exp(-lam_a) / math.factorial(k)
        for k in range(MAX_SCORE_GOALS + 1)
    ]

    raw_matrix: list[tuple[int, int, float]] = []
    total_mass = 0.0
    for h in range(MAX_SCORE_GOALS + 1):
        for a in range(MAX_SCORE_GOALS + 1):
            tau = _dixon_coles_tau(h, a, lam_h, lam_a, rho_val)
            prob = home_probs[h] * away_probs[a] * tau
            raw_matrix.append((h, a, prob))
            total_mass += prob

    if total_mass <= 0.0:
        total_mass = 1.0

    prob_0_1 = 0.0
    prob_2_3 = 0.0
    prob_4_plus = 0.0
    prob_under_2_5 = 0.0
    prob_over_2_5 = 0.0
    scored_cells: list[tuple[str, float]] = []

    for h, a, raw_p in raw_matrix:
        norm_p = raw_p / total_mass
        scored_cells.append((f"{h}-{a}", norm_p))
        total_goals = h + a
        if total_goals in (0, 1):
            prob_0_1 += norm_p
        elif total_goals in (2, 3):
            prob_2_3 += norm_p
        else:
            prob_4_plus += norm_p
        if total_goals <= 2:
            prob_under_2_5 += norm_p
        else:
            prob_over_2_5 += norm_p

    scored_cells.sort(key=lambda item: item[1], reverse=True)
    most_likely_scores = [
        {"score": score, "probability": round(prob, 4)}
        for score, prob in scored_cells[:5]
    ]

    return {
        "prob_2_3_goals": round(prob_2_3, 4),
        "prob_0_1_goals": round(prob_0_1, 4),
        "prob_4_plus_goals": round(prob_4_plus, 4),
        "prob_under_2_5": round(prob_under_2_5, 4),
        "prob_over_2_5": round(prob_over_2_5, 4),
        "most_likely_scores": most_likely_scores,
    }


def analyze_goal_band_consistency(
    home_recent_total_goals: list[int],
    away_recent_total_goals: list[int],
) -> dict[str, Any]:
    """İki takımın son maçlarındaki gol bantlarını ve standart sapmasını analiz eder.

    Her takımın son maç toplam gol dizilerinden `0-1`, `2-3` ve `4+` gol oranlarını
    ve örneklem standart sapmasını hesaplar; yüksek 2-3 gol oranı ve düşük varyansı
    ödüllendiren `0-100` arası `stability_score` üretir.

    Args:
        home_recent_total_goals: Ev sahibinin son maçlarındaki toplam gol sayıları listesi.
        away_recent_total_goals: Deplasman takımının son maçlarındaki toplam gol sayıları listesi.

    Returns:
        Takım ve birleşik gol bandı oranları, standart sapmalar (`home_goal_std`,
        `away_goal_std`) ve `stability_score` (0-100) içeren sözlük.
    """

    def _band_stats(goals: list[int]) -> tuple[float, float, float, float]:
        if not goals:
            return 0.0, 0.0, 0.0, 0.0
        clean_goals = [max(0, int(g)) for g in goals]
        n = len(clean_goals)
        rate_0_1 = sum(1 for g in clean_goals if g <= 1) / n
        rate_2_3 = sum(1 for g in clean_goals if g in (2, 3)) / n
        rate_4_plus = sum(1 for g in clean_goals if g >= 4) / n
        std_val = statistics.stdev(clean_goals) if n >= 2 else 0.0
        return rate_0_1, rate_2_3, rate_4_plus, std_val

    h_0_1, h_2_3, h_4_plus, h_std = _band_stats(home_recent_total_goals)
    a_0_1, a_2_3, a_4_plus, a_std = _band_stats(away_recent_total_goals)

    has_home = bool(home_recent_total_goals)
    has_away = bool(away_recent_total_goals)

    if has_home and has_away:
        combined_0_1 = (h_0_1 + a_0_1) / 2.0
        combined_2_3 = (h_2_3 + a_2_3) / 2.0
        combined_4_plus = (h_4_plus + a_4_plus) / 2.0
        avg_std = (h_std + a_std) / 2.0
    elif has_home:
        combined_0_1, combined_2_3, combined_4_plus, avg_std = h_0_1, h_2_3, h_4_plus, h_std
    elif has_away:
        combined_0_1, combined_2_3, combined_4_plus, avg_std = a_0_1, a_2_3, a_4_plus, a_std
    else:
        combined_0_1, combined_2_3, combined_4_plus, avg_std = 0.0, 0.0, 0.0, 0.0

    if not (has_home or has_away):
        stability_score = 0.0
    else:
        # 2-3 gol bandı tutarlılığı (%65 ağırlık) + düşük standart sapma (%35 ağırlık)
        rate_component = combined_2_3 * 65.0
        std_component = _clamp(1.0 - (avg_std / 2.5), 0.0, 1.0) * 35.0
        stability_score = _clamp(rate_component + std_component, 0.0, 100.0)

    return {
        "home_2_3_rate": round(h_2_3, 4),
        "away_2_3_rate": round(a_2_3, 4),
        "combined_2_3_rate": round(combined_2_3, 4),
        "prob_0_1_hist": round(combined_0_1, 4),
        "prob_4_plus_hist": round(combined_4_plus, 4),
        "home_goal_std": round(h_std, 4),
        "away_goal_std": round(a_std, 4),
        "stability_score": round(stability_score, 2),
    }


def evaluate_chaos_risk(
    home_yellow_avg: float,
    home_red_avg: float,
    away_yellow_avg: float,
    away_red_avg: float,
    referee_card_avg: float,
) -> dict[str, Any]:
    """Takımların ve hakemin kart eğilimlerinden erken kırmızı kart / kopma riskini hesaplar.

    Ev sahibi ve deplasman takımlarının sarı/kırmızı kart ortalamaları ile maç
    hakeminin kart ortalamasını ağırlıklı olarak birleştirip `0-100` arası kaos
    skoru ve risk seviyesi döndürür.

    Args:
        home_yellow_avg: Ev sahibinin maç başı sarı kart ortalaması.
        home_red_avg: Ev sahibinin maç başı kırmızı kart ortalaması.
        away_yellow_avg: Deplasman takımının maç başı sarı kart ortalaması.
        away_red_avg: Deplasman takımının maç başı kırmızı kart ortalaması.
        referee_card_avg: Maç hakeminin maç başı toplam kart ortalaması.

    Returns:
        `chaos_score` (0-100), `risk_level` ("Low", "Medium", "High") ve kısa
        uyarı metni (`chaos_warning`) içeren sözlük.
    """
    h_yel = max(0.0, float(home_yellow_avg))
    h_red = max(0.0, float(home_red_avg))
    a_yel = max(0.0, float(away_yellow_avg))
    a_red = max(0.0, float(away_red_avg))
    ref_cards = max(0.0, float(referee_card_avg))

    # Ağırlıklar: takım sarı kartları %35, kırmızı kart eğilimi %35, hakem sertliği %30
    yellow_component = _clamp((h_yel + a_yel) / 7.0, 0.0, 1.0) * 35.0
    red_component = _clamp((h_red + a_red) / 0.50, 0.0, 1.0) * 35.0
    ref_component = _clamp(ref_cards / 7.0, 0.0, 1.0) * 30.0

    chaos_score = round(_clamp(yellow_component + red_component + ref_component, 0.0, 100.0), 2)

    if chaos_score >= 68.0:
        risk_level = "High"
        chaos_warning = (
            "Yüksek kaos riski: Sert kart profili veya katı hakem nedeniyle erken "
            "kırmızı kart ve skorun 2-3 gol bandından kopma ihtimali yüksek."
        )
    elif chaos_score >= 40.0:
        risk_level = "Medium"
        chaos_warning = (
            "Orta kaos riski: Kart yoğunluğu normalin üzerinde; disiplin kaynaklı "
            "tempo kırılması ihtimali göz önünde bulundurulmalı."
        )
    else:
        risk_level = "Low"
        chaos_warning = (
            "Düşük kaos riski: Takımlar ve hakem profili disiplin açısından dengeli."
        )

    return {
        "chaos_score": chaos_score,
        "risk_level": risk_level,
        "chaos_warning": chaos_warning,
    }


def _resolve_league_reference(league_name: str) -> tuple[float, float, str]:
    """Lig adına göre referans (ev, deplasman) gol ortalamalarını döndürür."""
    normalized = (league_name or "").strip().lower()
    for key, (home_ref, away_ref) in LEAGUE_GOAL_REFERENCE.items():
        if key in normalized:
            return home_ref, away_ref, key
    return DEFAULT_LEAGUE_HOME_GF, DEFAULT_LEAGUE_AWAY_GF, "default"


def compute_team_goal_averages(
    home_played: int,
    home_gf_total: int,
    home_ga_total: int,
    away_played: int,
    away_gf_total: int,
    away_ga_total: int,
    league_name: str = "",
    league_home_gf_override: float | None = None,
    league_away_gf_override: float | None = None,
) -> dict[str, Any]:
    """Web aramasından gelen ham iç/dış saha maç ve gol toplamlarını ortalamaya çevirir.

    LLM'nin bölme işlemi yapmasını önlemek için ev sahibinin iç saha ve deplasman
    takımının dış saha toplam gol/yenilen gol sayılarını oynanan maç sayısına böler.
    Lig ortalaması verilmezse hedef lig adına göre gömülü referans ortalamalarını döndürür.

    Args:
        home_played: Ev sahibinin iç sahada oynadığı maç sayısı.
        home_gf_total: Ev sahibinin iç sahada attığı toplam gol sayısı.
        home_ga_total: Ev sahibinin iç sahada yediği toplam gol sayısı.
        away_played: Deplasman takımının dış sahada oynadığı maç sayısı.
        away_gf_total: Deplasman takımının dış sahada attığı toplam gol sayısı.
        away_ga_total: Deplasman takımının dış sahada yediği toplam gol sayısı.
        league_name: Opsiyonel lig adı (ör. "Premier League", "Süper Lig").
        league_home_gf_override: Web'den doğrulanmış lig ev sahibi gol ortalaması (opsiyonel).
        league_away_gf_override: Web'den doğrulanmış lig deplasman gol ortalaması (opsiyonel).

    Returns:
        `build_match_lambda` için doğrudan kullanılabilir `home_home_gf`, `home_home_ga`,
        `away_away_gf`, `away_away_ga`, `league_home_gf`, `league_away_gf` ve
        `league_reference_used` alanlarını içeren sözlük.
    """
    ref_home, ref_away, ref_key = _resolve_league_reference(league_name)
    league_home_gf = (
        float(league_home_gf_override)
        if league_home_gf_override is not None and league_home_gf_override > 0
        else ref_home
    )
    league_away_gf = (
        float(league_away_gf_override)
        if league_away_gf_override is not None and league_away_gf_override > 0
        else ref_away
    )

    h_played = max(0, int(home_played))
    a_played = max(0, int(away_played))

    home_home_gf = (max(0, int(home_gf_total)) / h_played) if h_played > 0 else league_home_gf
    home_home_ga = (max(0, int(home_ga_total)) / h_played) if h_played > 0 else league_away_gf
    away_away_gf = (max(0, int(away_gf_total)) / a_played) if a_played > 0 else league_away_gf
    away_away_ga = (max(0, int(away_ga_total)) / a_played) if a_played > 0 else league_home_gf

    return {
        "home_home_gf": round(home_home_gf, 4),
        "home_home_ga": round(home_home_ga, 4),
        "away_away_gf": round(away_away_gf, 4),
        "away_away_ga": round(away_away_ga, 4),
        "league_home_gf": round(league_home_gf, 4),
        "league_away_gf": round(league_away_gf, 4),
        "league_reference_used": "override"
        if (league_home_gf_override and league_away_gf_override)
        else ref_key,
    }


def parse_recent_match_scores(
    home_scores: list[str],
    away_scores: list[str],
) -> dict[str, Any]:
    """Web aramasından gelen ham skor metinlerini toplam gol tam sayı listelerine çevirir.

    `"2-1"`, `"1:1"`, `"3 - 0 (FT)"` gibi skor ifadelerinden iki takımın gollerini
    ayrıştırıp toplar; çıktıyı doğrudan `analyze_goal_band_consistency` tool'una
    uygun formatta döndürür.

    Args:
        home_scores: Ev sahibinin son maç skorları listesi (ör. `["2-1", "1-1", "3-0"]`).
        away_scores: Deplasman takımının son maç skorları listesi.

    Returns:
        `home_recent_total_goals`, `away_recent_total_goals`, ayrıştırılan maç sayıları
        ve ayrıştırılamayan girdilerin listesini (`unparsed_entries`) içeren sözlük.
    """
    unparsed: list[str] = []

    def _extract_totals(scores: list[str]) -> list[int]:
        totals: list[int] = []
        for raw in scores or []:
            text = str(raw).strip()
            match = _SCORE_PATTERN.search(text)
            if not match:
                if text:
                    unparsed.append(text)
                continue
            totals.append(int(match.group(1)) + int(match.group(2)))
        return totals

    home_totals = _extract_totals(home_scores)
    away_totals = _extract_totals(away_scores)

    return {
        "home_recent_total_goals": home_totals,
        "away_recent_total_goals": away_totals,
        "home_parsed_count": len(home_totals),
        "away_parsed_count": len(away_totals),
        "unparsed_entries": unparsed,
    }


def calculate_rest_days(
    home_last_match_date: str,
    away_last_match_date: str,
    upcoming_match_date: str,
) -> dict[str, Any]:
    """İki takımın son maç tarihleri ile yaklaşan maç tarihi arasındaki dinlenme günlerini hesaplar.

    LLM'nin takvim farkı hesaplamasını önler. Geçersiz veya boş tarihlerde güvenli
    varsayılan (`5` gün) döndürür ve uyarı notu ekler.

    Args:
        home_last_match_date: Ev sahibinin son maç tarihi (`YYYY-MM-DD`).
        away_last_match_date: Deplasman takımının son maç tarihi (`YYYY-MM-DD`).
        upcoming_match_date: Analiz edilen yaklaşan maçın tarihi (`YYYY-MM-DD`).

    Returns:
        `home_rest_days`, `away_rest_days` ve varsa tarih ayrıştırma uyarılarını
        (`warnings`) içeren sözlük.
    """
    warnings: list[str] = []

    def _parse_iso(raw: str, label: str) -> date | None:
        cleaned = (raw or "").strip()[:10]
        if not cleaned:
            warnings.append(f"{label} boş; varsayılan {DEFAULT_REST_DAYS_FALLBACK} gün kullanıldı.")
            return None
        try:
            return date.fromisoformat(cleaned)
        except ValueError:
            warnings.append(
                f"{label} ('{raw}') geçerli YYYY-MM-DD değil; varsayılan {DEFAULT_REST_DAYS_FALLBACK} gün kullanıldı."
            )
            return None

    match_dt = _parse_iso(upcoming_match_date, "upcoming_match_date")
    home_dt = _parse_iso(home_last_match_date, "home_last_match_date")
    away_dt = _parse_iso(away_last_match_date, "away_last_match_date")

    if match_dt and home_dt:
        home_rest = max(0, (match_dt - home_dt).days)
    else:
        home_rest = DEFAULT_REST_DAYS_FALLBACK

    if match_dt and away_dt:
        away_rest = max(0, (match_dt - away_dt).days)
    else:
        away_rest = DEFAULT_REST_DAYS_FALLBACK

    return {
        "home_rest_days": home_rest,
        "away_rest_days": away_rest,
        "warnings": warnings,
    }


def _resolve_team_motivation_with_guardrail(
    raw_level: str | None,
    raw_signal: str | None,
    raw_evidence: str | None,
    enforce_guardrail: bool,
) -> dict[str, Any]:
    """Takım motivasyon seviyesini kanıt ve sinyal kurallarına (Evidence Guardrail) göre doğrular."""
    cleaned_req = str(raw_level or "").strip().lower()
    if not cleaned_req or cleaned_req == "neutral":
        requested_level = "normal"
    else:
        requested_level = cleaned_req

    if requested_level not in MOTIVATION_MODIFIER_MAP:
        requested_level = "normal"

    signal_norm = str(raw_signal or "").strip().lower()
    evidence_quote = str(raw_evidence or "").strip()

    non_normal_levels = {"low", "high", "must_win", "rotated", "draw_enough"}
    if enforce_guardrail and requested_level in non_normal_levels:
        if len(evidence_quote) < MOTIVATION_MIN_EVIDENCE_CHARS or signal_norm == "none_or_hype_only":
            return {
                "requested_level": requested_level,
                "applied_level": "normal",
                "signal": signal_norm or "none_or_hype_only",
                "evidence_status": "downgraded_to_normal_no_evidence",
                "evidence_quote": evidence_quote,
            }

    return {
        "requested_level": requested_level,
        "applied_level": requested_level,
        "signal": signal_norm or ("none_or_hype_only" if requested_level == "normal" else "verified_signal"),
        "evidence_status": "verified",
        "evidence_quote": evidence_quote,
    }


def evaluate_contextual_motivation(
    match_format: str = "league",
    is_critical_week: bool = False,
    home_motivation_level: str = "normal",
    away_motivation_level: str = "normal",
    context_note: str = "",
    home_motivation_signal: str | None = None,
    away_motivation_signal: str | None = None,
    home_motivation_evidence: str | None = None,
    away_motivation_evidence: str | None = None,
    require_evidence: bool = False,
) -> dict[str, Any]:
    """Turnuva veya kritik son hafta maçları için kanıt korumalı bağlamsal motivasyon çarpanı üretir.

    Standart lig maçlarında (ör. Serie A 12. hafta) lambdaların gereksiz yere
    bozulmasını önlemek için sert bir Bypass (şalter) mekanizması içerir:
    `match_format == "league"` ve `is_critical_week == False` ise hiçbir RAG veya
    puan hesabına girmeden doğrudan nötr (`1.0`) çarpan döner. Turnuva maçlarında
    motivasyon belirtilmezse veya kanıtsız `high`/`must_win`/`low` gönderilirse
    deterministik olarak `normal` (`1.0 / 1.0`) uygulanır.

    Args:
        match_format: Maç formatı (`"league"` veya `"tournament"`).
        is_critical_week: Standart bir ligin son 3 haftası veya doğrudan şampiyonluk /
            küme düşme kader haftası ise `True`, ara hafta ise `False`.
        home_motivation_level: Ev sahibi motivasyon seviyesi (`"low"`, `"normal"`,
            `"high"`, `"must_win"`).
        away_motivation_level: Deplasman takımı motivasyon seviyesi (`"low"`, `"normal"`,
            `"high"`, `"must_win"`).
        context_note: Opsiyonel kısa taktik/RAG bağlam özeti.
        home_motivation_signal: Ev sahibi motivasyon sinyal tipi (opsiyonel).
        away_motivation_signal: Deplasman motivasyon sinyal tipi (opsiyonel).
        home_motivation_evidence: Ev sahibi için RAG/Press-Kit kanıt alıntısı (opsiyonel).
        away_motivation_evidence: Deplasman için RAG/Press-Kit kanıt alıntısı (opsiyonel).
        require_evidence: `True` ise en az 8 karakter somut kanıtı olmayan veya sinyali
            `"none_or_hype_only"` olan `low`/`high`/`must_win` seviyelerini `"normal"`a düşürür.

    Returns:
        `attack_modifier`, `defense_modifier`, takım bazlı çarpanlar, `home_motivation_audit`,
        `away_motivation_audit`, `status` ve açıklama (`reason`) alanlarını içeren sözlük.
    """
    normalized_format = (match_format or "league").strip().lower()
    critical = bool(is_critical_week)
    enforce_guardrail = bool(require_evidence) or any(
        x is not None
        for x in (
            home_motivation_signal,
            away_motivation_signal,
            home_motivation_evidence,
            away_motivation_evidence,
        )
    )

    home_audit = _resolve_team_motivation_with_guardrail(
        raw_level=home_motivation_level,
        raw_signal=home_motivation_signal,
        raw_evidence=home_motivation_evidence,
        enforce_guardrail=enforce_guardrail,
    )
    away_audit = _resolve_team_motivation_with_guardrail(
        raw_level=away_motivation_level,
        raw_signal=away_motivation_signal,
        raw_evidence=away_motivation_evidence,
        enforce_guardrail=enforce_guardrail,
    )

    # Erken Çıkış (Early Return / Bypass Şalteri): Standart ara hafta lig maçları
    if normalized_format == "league" and not critical:
        home_bypass_audit = {**home_audit, "applied_level": "normal"}
        away_bypass_audit = {**away_audit, "applied_level": "normal"}
        return {
            "attack_modifier": 1.0,
            "defense_modifier": 1.0,
            "home_attack_modifier": 1.0,
            "away_attack_modifier": 1.0,
            "home_defense_modifier": 1.0,
            "away_defense_modifier": 1.0,
            "home_motivation_audit": home_bypass_audit,
            "away_motivation_audit": away_bypass_audit,
            "match_format": normalized_format,
            "is_critical_week": False,
            "status": "standard_league_match_bypassed",
            "reason": (
                "Standart ara hafta lig maçı; lambdaları gereksiz bozmamak için "
                "motivasyon düzeltmesi nötr (1.0) bırakılarak pas geçildi."
            ),
        }

    home_key = home_audit["applied_level"]
    away_key = away_audit["applied_level"]

    h_atk, h_def = MOTIVATION_MODIFIER_MAP.get(home_key, (1.0, 1.0))
    a_atk, a_def = MOTIVATION_MODIFIER_MAP.get(away_key, (1.0, 1.0))

    h_atk = _clamp(h_atk, MIN_MOTIVATION_MODIFIER, MAX_MOTIVATION_MODIFIER)
    h_def = _clamp(h_def, MIN_MOTIVATION_MODIFIER, MAX_MOTIVATION_MODIFIER)
    a_atk = _clamp(a_atk, MIN_MOTIVATION_MODIFIER, MAX_MOTIVATION_MODIFIER)
    a_def = _clamp(a_def, MIN_MOTIVATION_MODIFIER, MAX_MOTIVATION_MODIFIER)

    combined_attack = round((h_atk + a_atk) / 2.0, 4)
    combined_defense = round((h_def + a_def) / 2.0, 4)

    status = (
        "applied_tournament_context"
        if normalized_format == "tournament"
        else "applied_critical_week_context"
    )
    downgrade_notes: list[str] = []
    if home_audit["evidence_status"] == "downgraded_to_normal_no_evidence":
        downgrade_notes.append(f"ev({home_audit['requested_level']}->normal: kanıt yok/hype)")
    if away_audit["evidence_status"] == "downgraded_to_normal_no_evidence":
        downgrade_notes.append(f"dep({away_audit['requested_level']}->normal: kanıt yok/hype)")
    guard_suffix = f" [Kanıt Koruması: {', '.join(downgrade_notes)}]" if downgrade_notes else ""
    note_suffix = f" Bağlam: {context_note.strip()}" if (context_note or "").strip() else ""
    reason = (
        f"Motivasyon düzeltmesi uygulandı ({normalized_format}, kritik_hafta={critical}): "
        f"ev={home_key}, deplasman={away_key}.{guard_suffix}{note_suffix}"
    )

    return {
        "attack_modifier": combined_attack,
        "defense_modifier": combined_defense,
        "home_attack_modifier": round(h_atk, 4),
        "away_attack_modifier": round(a_atk, 4),
        "home_defense_modifier": round(h_def, 4),
        "away_defense_modifier": round(a_def, 4),
        "home_motivation_audit": home_audit,
        "away_motivation_audit": away_audit,
        "match_format": normalized_format,
        "is_critical_week": critical,
        "status": status,
        "reason": reason,
    }


def _classify_match_recommendation(
    p23: float,
    p01: float,
    p4p: float,
    chaos_score: float,
    risk_level: str,
    min_prob_2_3: float = COUPON_MIN_PROB_2_3,
    max_prob_0_1: float = COUPON_MAX_PROB_0_1,
    max_prob_4_plus: float = COUPON_MAX_PROB_4_PLUS,
    max_chaos_score: float = COUPON_MAX_CHAOS_SCORE,
    borderline_margin: float = COUPON_BORDERLINE_MARGIN,
) -> dict[str, Any]:
    """Maçı 2-3 Gol kupon uygunluğuna veya alternatif 2.5 Üst / 2.5 Alt etiketine sınıflar.

    Kurallar:
    - 4+ Gol riski > %36 (`max_prob_4_plus`) ise: `"Alternatif: 2.5 Üst"`
    - 0-1 Gol (kısır) riski > %42 (`max_prob_0_1`) ise: `"Alternatif: 2.5 Alt"`
    - Diğer eleme durumlarında (düşük P(2-3) veya yalnızca yüksek kaos): `"Elendi"`
    - Tüm eşikleri geçiyorsa: `"2-3 Gol Adayı"`
    - Sınır Uyarı Bölgesi (`±borderline_margin`, varsayılan `±%4`):
      - `4+` riski `[%32, %40]` aralığındaysa `2-3 Gol <-> 2.5 Üst` sınır uyarısı üretir.
      - `0-1` riski `[%38, %46]` aralığındaysa `2-3 Gol <-> 2.5 Alt` sınır uyarısı üretir.
    """
    reasons: list[str] = []
    if p23 < min_prob_2_3:
        reasons.append(f"P(2-3 Gol)={p23:.2%} < eşik {min_prob_2_3:.0%}")
    if p01 > max_prob_0_1:
        reasons.append(f"0-1 Gol kısır riski={p01:.2%} > eşik {max_prob_0_1:.0%}")
    if p4p > max_prob_4_plus:
        reasons.append(f"4+ Gol kopma riski={p4p:.2%} > eşik {max_prob_4_plus:.0%}")
    if risk_level == "High" or chaos_score > max_chaos_score:
        reasons.append(f"Kaos riski yüksek ({chaos_score:.1f} / {risk_level})")

    margin = max(0.0, float(borderline_margin))
    borderline_warning = False
    borderline_zone: str | None = None
    borderline_note = ""

    if not reasons:
        eligible = True
        recommendation_label = "2-3 Gol Adayı"
        alternative_market: str | None = None
        if p4p >= (max_prob_4_plus - margin):
            borderline_warning = True
            borderline_zone = "borderline_2_3_vs_over_2_5"
            borderline_note = (
                f"Sınır Uyarısı (2-3 Gol / 2.5 Üst): 4+ gol riski ({p4p:.2%}) üst eşiğe "
                f"({max_prob_4_plus:.0%}) çok yakın; ufak bir kadro/tempo değişiminde "
                "2.5 Üst tarafına kayabilir."
            )
        elif p01 >= (max_prob_0_1 - margin):
            borderline_warning = True
            borderline_zone = "borderline_2_3_vs_under_2_5"
            borderline_note = (
                f"Sınır Uyarısı (2-3 Gol / 2.5 Alt): 0-1 gol kısır riski ({p01:.2%}) alt "
                f"eşiğe ({max_prob_0_1:.0%}) çok yakın; kısır / 2.5 Alt tarafına kayabilir."
            )
    elif p4p > max_prob_4_plus:
        eligible = False
        recommendation_label = "Alternatif: 2.5 Üst"
        alternative_market = "2.5 Üst"
        if p4p <= (max_prob_4_plus + margin):
            borderline_warning = True
            borderline_zone = "borderline_over_2_5_vs_2_3"
            borderline_note = (
                f"Sınır Uyarısı (2.5 Üst / 2-3 Gol): 4+ gol riski ({p4p:.2%}) eşiği "
                f"({max_prob_4_plus:.0%}) kıl payı aştı; maç hâlâ 2-3 gol bandıyla sınırda."
            )
    elif p01 > max_prob_0_1:
        eligible = False
        recommendation_label = "Alternatif: 2.5 Alt"
        alternative_market = "2.5 Alt"
        if p01 <= (max_prob_0_1 + margin):
            borderline_warning = True
            borderline_zone = "borderline_under_2_5_vs_2_3"
            borderline_note = (
                f"Sınır Uyarısı (2.5 Alt / 2-3 Gol): 0-1 gol riski ({p01:.2%}) eşiği "
                f"({max_prob_0_1:.0%}) kıl payı aştı; maç hâlâ 2-3 gol bandıyla sınırda."
            )
    else:
        eligible = False
        recommendation_label = "Elendi"
        alternative_market = None

    return {
        "eligible_for_2_3_coupon": eligible,
        "recommendation_label": recommendation_label,
        "alternative_market": alternative_market,
        "borderline_warning": borderline_warning,
        "borderline_zone": borderline_zone,
        "borderline_note": borderline_note,
        "reasons": reasons,
    }


def _normalize_player_token(name: str) -> str:
    from .espn_stats import _normalize_team_name

    return _normalize_team_name(name)


def _player_already_listed(candidate_name: str, existing_list: list[dict[str, Any]]) -> bool:
    """Oyuncu tam adı veya soyadı listede zaten varsa çift sayımı önler (ör. 'Osimhen' == 'Victor Osimhen')."""
    cand_norm = _normalize_player_token(candidate_name)
    if not cand_norm:
        return True
    cand_last = cand_norm.split()[-1]
    for item in existing_list:
        ex_norm = _normalize_player_token(str(item.get("player") or item.get("player_name") or ""))
        if not ex_norm:
            continue
        if cand_norm == ex_norm or cand_norm in ex_norm or ex_norm in cand_norm:
            return True
        ex_last = ex_norm.split()[-1]
        if len(cand_last) >= 4 and cand_last == ex_last:
            return True
    return False


def _transfermarkt_row_to_impact(row: dict[str, Any]) -> dict[str, Any]:
    """Transfermarkt pozisyon ve kaçırılan maç sayısından deterministik (attack_drop, defense_vuln) üretir."""
    pos = str(row.get("position") or "Unknown").strip()
    low_pos = pos.lower()
    category = str(row.get("category") or "Injury").strip().lower()
    raw_missed = str(row.get("games_missed") or "").strip()
    games_missed = int(raw_missed) if raw_missed.isdigit() else 2

    # Uzun süredir (12+ maç) oynamayan oyuncuların yokluğu sezon GF/GA ortalamasına zaten kısmen yansımıştır
    if category == "suspension":
        recency = 1.0
    elif games_missed >= 12:
        recency = 0.40
    elif games_missed >= 6:
        recency = 0.70
    elif games_missed == 0 and "goalkeeper" in low_pos:
        recency = 0.45
    else:
        recency = 1.0

    if any(k in low_pos for k in ("centre-forward", "striker", "second striker")):
        base_atk, base_def = 0.11, 0.00
    elif any(k in low_pos for k in ("attacking midfield", "winger")):
        base_atk, base_def = 0.08, 0.01
    elif "defensive midfield" in low_pos:
        base_atk, base_def = 0.02, 0.08
    elif "central midfield" in low_pos or "midfield" in low_pos:
        base_atk, base_def = 0.04, 0.04
    elif "centre-back" in low_pos:
        base_atk, base_def = 0.01, 0.09
    elif "back" in low_pos or "defender" in low_pos:
        base_atk, base_def = 0.02, 0.06
    elif "goalkeeper" in low_pos:
        base_atk, base_def = 0.00, 0.08
    else:
        base_atk, base_def = 0.04, 0.03

    return {
        "player": str(row.get("player") or "Bilinmeyen Oyuncu"),
        "role": pos,
        "attack_drop": round(base_atk * recency, 4),
        "defense_vuln": round(base_def * recency, 4),
        "source": "transfermarkt_auto_hydrated",
    }


TOURNAMENT_LEAGUE_IDS: frozenset[int] = frozenset({2, 3, 848})
TOURNAMENT_SUBSTRINGS: tuple[str, ...] = (
    "uefa.champions",
    "uefa.europa.conf",
    "uefa.europa",
    "champions league",
    "europa league",
    "conference league",
    "şampiyonlar ligi",
    "sampiyonlar ligi",
    "avrupa ligi",
    "konferans ligi",
)
_TOURNAMENT_ACRONYM_RE = re.compile(r"\b(?:ucl|uel|uecl)\b", re.IGNORECASE)


def _detect_is_tournament_match(
    m: dict[str, Any],
    league_name: str,
    data_source: str,
) -> bool:
    """`league_id`, `league_name` veya `data_source` üzerinden deterministik UCL/UEL/UECL tespiti yapar."""
    raw_lid = m.get("league_id")
    if raw_lid is not None:
        try:
            if int(raw_lid) in TOURNAMENT_LEAGUE_IDS:
                return True
        except (TypeError, ValueError):
            pass

    fmt = str(m.get("match_format") or "").strip().lower()
    if fmt == "tournament":
        return True

    combined = f"{league_name} | {data_source} | {fmt}".lower()
    if any(sub in combined for sub in TOURNAMENT_SUBSTRINGS):
        return True
    if _TOURNAMENT_ACRONYM_RE.search(combined):
        return True
    return False


def _find_matching_tm_row(
    player_name: str,
    tm_rows: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Oyuncu adına karşılık gelen Transfermarkt önbellek satırını bulur."""
    if not tm_rows or not player_name:
        return None
    for row in tm_rows:
        tm_name = str(row.get("player") or "")
        if tm_name and _player_already_listed(tm_name, [{"player": player_name}]):
            return row
    return None


def _enrich_side_absences(
    raw_items: list[dict[str, Any]],
    tm_rows: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """LLM'in gönderdiği eksik listesini normalize eder; sıfır ağırlıklı gölgeleme kayıtlarını TM/pozisyonla onarır."""
    enriched: list[dict[str, Any]] = []
    for item in raw_items:
        entry = dict(item)
        pname = str(entry.get("player") or entry.get("player_name") or "").strip()
        atk, df = _extract_normalized_impacts(entry)

        if atk > 0.0 or df > 0.0:
            entry["attack_drop"] = atk
            entry["defense_vuln"] = df
            enriched.append(entry)
            continue

        # LLM {player, position} gönderip ağırlıkları atlamışsa cache gölgelemesini önle!
        matched_tm = _find_matching_tm_row(pname, tm_rows)
        if matched_tm is not None:
            enriched.append(_transfermarkt_row_to_impact(matched_tm))
        elif pname:
            fallback_row = {
                "player": pname,
                "position": entry.get("role") or entry.get("position") or "Unknown",
                "category": entry.get("category") or "Injury",
                "games_missed": entry.get("games_missed") or "2",
            }
            enriched.append(_transfermarkt_row_to_impact(fallback_row))

    if tm_rows:
        for row in tm_rows:
            pname = str(row.get("player") or "").strip()
            if pname and not _player_already_listed(pname, enriched):
                enriched.append(_transfermarkt_row_to_impact(row))

    return enriched


def _resolve_and_hydrate_match_absences(
    m: dict[str, Any],
    match_name: str,
    cached_stats: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Ev ve deplasman sakatlıklarını tüm LLM anahtar varyantlarından okur, normalize eder ve TM önbelleğiyle tamamlar.

    Returns:
        `(home_absences, away_absences, tm_verified_total_count)` üçlüsü.
    """
    from .espn_stats import canonical_team_key
    from .transfermarkt import lookup_cached_team_absences

    home_team = str(m.get("home_team") or (cached_stats or {}).get("home_team") or "").strip()
    away_team = str(m.get("away_team") or (cached_stats or {}).get("away_team") or "").strip()
    if not (home_team and away_team) and match_name:
        for sep in (" vs ", " - ", " – ", " v "):
            if sep in match_name:
                parts = match_name.split(sep, 1)
                home_team = home_team or parts[0].strip()
                away_team = away_team or parts[1].strip()
                break

    home_list: list[dict[str, Any]] = [
        dict(x)
        for x in (
            m.get("home_absences")
            or m.get("home_injuries")
            or m.get("absences_home")
            or m.get("home_missing")
            or []
        )
        if isinstance(x, dict)
    ]
    away_list: list[dict[str, Any]] = [
        dict(x)
        for x in (
            m.get("away_absences")
            or m.get("away_injuries")
            or m.get("absences_away")
            or m.get("away_missing")
            or []
        )
        if isinstance(x, dict)
    ]

    away_ck = canonical_team_key(away_team)
    for item in m.get("absences") or []:
        if not isinstance(item, dict):
            continue
        side_hint = str(item.get("side") or item.get("team") or "").strip().lower()
        item_ck = canonical_team_key(side_hint)
        if side_hint in {"away", "deplasman"} or (away_ck and item_ck and (item_ck in away_ck or away_ck in item_ck)):
            away_list.append(dict(item))
        else:
            home_list.append(dict(item))

    tm_home = lookup_cached_team_absences(home_team) if home_team else None
    tm_away = lookup_cached_team_absences(away_team) if away_team else None
    tm_verified_count = len(tm_home or []) + len(tm_away or [])

    resolved_home = _enrich_side_absences(home_list, tm_home)
    resolved_away = _enrich_side_absences(away_list, tm_away)
    return resolved_home, resolved_away, tm_verified_count


def evaluate_matches_batch(matches: list[dict[str, Any]]) -> dict[str, Any]:
    """Tüm aday maçlar için tam deterministik 2-3 gol analiz hattını tek çağrıda çalıştırır.

    Her maç için ayrı tool çağrısı turu atarak LLM kotasını tüketmek yerine, tüm aday
    maçları tek seferde alır ve içeride sırayla deterministik matematik fonksiyonlarını yürütür.

    Args:
        matches: Değerlendirilecek aday maç sözlükleri listesi. Her maçta:
            - `match_name` (str), `home_team` (str), `away_team` (str),
              `league_name` (str, opsiyonel), `league_id` (int, opsiyonel),
              `data_source` (str, opsiyonel)
            - Ya hazır ortalamalar (`home_home_gf`, `home_home_ga`, `away_away_gf`,
              `away_away_ga`, `league_home_gf`, `league_away_gf`)
              ya da ham toplamlar (`home_played`, `home_gf_total`, `home_ga_total`,
              `away_played`, `away_gf_total`, `away_ga_total`)
            - Ya `home_rest_days`/`away_rest_days` ya da tarihler
              (`home_last_match_date`, `away_last_match_date`, `upcoming_match_date`)
            - Ya `home_recent_total_goals`/`away_recent_total_goals` (`list[int]`)
              ya da `home_scores`/`away_scores` (`list[str]`)
            - `home_absences` ve `away_absences` (`list[dict]`): Her eleman
              `{"player": str, "role": str, "attack_drop": float (0.00-0.18), "defense_vuln": float (0.00-0.15)}`
              biçiminde olmalıdır.
            - Bağlamsal motivasyon alanları (opsiyonel, geriye dönük uyumlu; verilmezse `"normal"`):
              `match_format` (`"league"` veya `"tournament"`), `is_critical_week` (bool),
              `home_motivation_level` ve `away_motivation_level` (`"low"`, `"normal"`, `"high"`, `"must_win"`),
              `home_motivation_signal` ve `away_motivation_signal` (`"eliminated_or_rotation"`,
              `"none_or_hype_only"`, `"top8_or_title_pressure"`, `"elimination_or_relegation_cutoff"`, opsiyonel),
              `home_motivation_evidence` ve `away_motivation_evidence` (RAG/Press-Kit kanıt alıntısı str,
              opsiyonel; `< 8` karakter veya sinyal `"none_or_hype_only"` ise seviye deterministik olarak
              `"normal"`a düşürülür), `motivation_context_note` (str, opsiyonel)
            - `home_yellow_avg`, `home_red_avg`, `away_yellow_avg`, `away_red_avg`,
              `referee_card_avg` (float)

    Returns:
        `status`, `evaluated_count`, her maçın tüm deterministik çıktılarının yer aldığı
        `evaluations` listesi ve `coupons_bundle` kupon paketini içeren sözlük.
    """
    evaluations: list[dict[str, Any]] = []

    for idx, m in enumerate(matches or [], start=1):
        match_name = str(m.get("match_name") or f"Maç {idx}")
        league_name = str(m.get("league_name") or "")

        # Oturum içi doğrulanmış maç önbelleğinden eksik alanları (özellikle son 10 maç gol dizilerini) otomatik tamamla
        from .api_football import lookup_cached_match_stats

        cached_stats = lookup_cached_match_stats(
            canonical_match_id=m.get("canonical_match_id") or m.get("match_id"),
            match_name=match_name,
            home_team=str(m.get("home_team") or ""),
            away_team=str(m.get("away_team") or ""),
        )
        if cached_stats:
            merged = dict(m)
            for key in (
                "league_id",
                "league_name",
                "data_source",
                "home_home_gf",
                "home_home_ga",
                "away_away_gf",
                "away_away_ga",
                "league_home_gf",
                "league_away_gf",
                "home_rest_days",
                "away_rest_days",
                "home_recent_total_goals",
                "away_recent_total_goals",
            ):
                val = merged.get(key)
                if val is None or val == "" or (isinstance(val, list) and len(val) == 0):
                    if cached_stats.get(key) is not None:
                        merged[key] = cached_stats[key]
            m = merged
            league_name = str(m.get("league_name") or league_name)

        # 1. Gol ortalamaları (hazır değilse ham toplamlardan deterministik hesapla)
        has_precomputed = all(
            m.get(k) is not None
            for k in ("home_home_gf", "home_home_ga", "away_away_gf", "away_away_ga")
        )
        has_raw_totals = int(m.get("home_played") or 0) > 0 and int(m.get("away_played") or 0) > 0

        if not has_precomputed and not has_raw_totals:
            evaluations.append(
                {
                    "match_name": match_name,
                    "league_name": league_name,
                    "status": "insufficient_data",
                    "error": (
                        "Doğrulanmış iç/dış saha gol istatistikleri eksik; uydurma "
                        "sayılarla Poisson hesabı yapılmadı."
                    ),
                }
            )
            continue

        if has_precomputed:
            ref_h, ref_a, _ = _resolve_league_reference(league_name)
            averages = {
                "home_home_gf": float(m["home_home_gf"]),
                "home_home_ga": float(m["home_home_ga"]),
                "away_away_gf": float(m["away_away_gf"]),
                "away_away_ga": float(m["away_away_ga"]),
                "league_home_gf": float(m.get("league_home_gf") or ref_h),
                "league_away_gf": float(m.get("league_away_gf") or ref_a),
            }
        else:
            averages = compute_team_goal_averages(
                home_played=int(m.get("home_played") or 0),
                home_gf_total=int(m.get("home_gf_total") or 0),
                home_ga_total=int(m.get("home_ga_total") or 0),
                away_played=int(m.get("away_played") or 0),
                away_gf_total=int(m.get("away_gf_total") or 0),
                away_ga_total=int(m.get("away_ga_total") or 0),
                league_name=league_name,
                league_home_gf_override=m.get("league_home_gf"),
                league_away_gf_override=m.get("league_away_gf"),
            )

        # 2. Dinlenme günleri
        if m.get("home_rest_days") is not None and m.get("away_rest_days") is not None:
            home_rest = int(m["home_rest_days"])
            away_rest = int(m["away_rest_days"])
        else:
            rest_res = calculate_rest_days(
                home_last_match_date=str(m.get("home_last_match_date") or ""),
                away_last_match_date=str(m.get("away_last_match_date") or ""),
                upcoming_match_date=str(m.get("upcoming_match_date") or ""),
            )
            home_rest = rest_res["home_rest_days"]
            away_rest = rest_res["away_rest_days"]

        # 3. Son maç toplam golleri (yaygın LLM anahtar varyantlarını da kabul et)
        home_recent = (
            m.get("home_recent_total_goals")
            or m.get("home_recent_goals")
            or m.get("recent_goals_home")
        )
        away_recent = (
            m.get("away_recent_total_goals")
            or m.get("away_recent_goals")
            or m.get("recent_goals_away")
        )
        if not home_recent or not away_recent:
            parsed = parse_recent_match_scores(
                home_scores=list(m.get("home_scores") or []),
                away_scores=list(m.get("away_scores") or []),
            )
            home_recent = home_recent or parsed["home_recent_total_goals"]
            away_recent = away_recent or parsed["away_recent_total_goals"]

        # 4. 5 temel deterministik matematik adımı (ev + deplasman sakatlıkları Transfermarkt önbelleğiyle tam korumalı)
        resolved_home_absences, resolved_away_absences, tm_verified_count = _resolve_and_hydrate_match_absences(
            m=m,
            match_name=match_name,
            cached_stats=cached_stats,
        )
        lambda_res = build_match_lambda(
            home_home_gf=averages["home_home_gf"],
            home_home_ga=averages["home_home_ga"],
            away_away_gf=averages["away_away_gf"],
            away_away_ga=averages["away_away_ga"],
            league_home_gf=averages["league_home_gf"],
            league_away_gf=averages["league_away_gf"],
            home_rest_days=home_rest,
            away_rest_days=away_rest,
        )
        adj_res = apply_injury_adjustment(
            base_lambda_home=lambda_res["base_lambda_home"],
            base_lambda_away=lambda_res["base_lambda_away"],
            home_absences=resolved_home_absences,
            away_absences=resolved_away_absences,
        )

        data_source_label = str(m.get("data_source") or "belirtilmedi")
        resolved_match_format = (
            "tournament"
            if _detect_is_tournament_match(m, league_name, data_source_label)
            else str(m.get("match_format", "league"))
        )
        motivation_res = evaluate_contextual_motivation(
            match_format=resolved_match_format,
            is_critical_week=bool(m.get("is_critical_week", False)),
            home_motivation_level=str(m.get("home_motivation_level") or "normal"),
            away_motivation_level=str(m.get("away_motivation_level") or "normal"),
            context_note=str(m.get("motivation_context_note") or ""),
            home_motivation_signal=m.get("home_motivation_signal"),
            away_motivation_signal=m.get("away_motivation_signal"),
            home_motivation_evidence=m.get("home_motivation_evidence"),
            away_motivation_evidence=m.get("away_motivation_evidence"),
            require_evidence=True,
        )
        # Dinlenme çarpanı (ESPN lig kısıtı nedeniyle geçici olarak her iki takım için sabit 1.0)
        home_rest_modifier = NEUTRAL_REST_MODIFIER
        away_rest_modifier = NEUTRAL_REST_MODIFIER

        after_inj_home = float(adj_res["adj_lambda_home"])
        after_inj_away = float(adj_res["adj_lambda_away"])
        after_inj_total = float(adj_res["total_adj_lambda"])

        raw_final_home = max(
            MIN_LAMBDA,
            after_inj_home
            * home_rest_modifier
            * motivation_res["home_attack_modifier"]
            * motivation_res["away_defense_modifier"],
        )
        raw_final_away = max(
            MIN_LAMBDA,
            after_inj_away
            * away_rest_modifier
            * motivation_res["away_attack_modifier"]
            * motivation_res["home_defense_modifier"],
        )
        raw_final_total_lambda = raw_final_home + raw_final_away
        motivation_cap_applied = False

        if after_inj_total > 0.0:
            ratio = raw_final_total_lambda / after_inj_total
            if ratio > MOTIVATION_MAX_TOTAL_RATIO:
                scale = MOTIVATION_MAX_TOTAL_RATIO / ratio
                scaled_home = max(MIN_LAMBDA, raw_final_home * scale)
                scaled_away = max(MIN_LAMBDA, raw_final_away * scale)
                final_lambda_home = math.floor(scaled_home * 10000.0 + 1e-9) / 10000.0
                final_lambda_away = math.floor(scaled_away * 10000.0 + 1e-9) / 10000.0
                motivation_cap_applied = True
            elif ratio < MOTIVATION_MIN_TOTAL_RATIO:
                scale = MOTIVATION_MIN_TOTAL_RATIO / ratio
                scaled_home = max(MIN_LAMBDA, raw_final_home * scale)
                scaled_away = max(MIN_LAMBDA, raw_final_away * scale)
                final_lambda_home = math.ceil(scaled_home * 10000.0 - 1e-9) / 10000.0
                final_lambda_away = math.ceil(scaled_away * 10000.0 - 1e-9) / 10000.0
                motivation_cap_applied = True
            else:
                final_lambda_home = round(raw_final_home, 4)
                final_lambda_away = round(raw_final_away, 4)
        else:
            final_lambda_home = round(raw_final_home, 4)
            final_lambda_away = round(raw_final_away, 4)
        poisson_res = calculate_poisson_2_3_goals(
            adj_lambda_home=final_lambda_home,
            adj_lambda_away=final_lambda_away,
            rho=float(m.get("rho", -0.08)),
        )
        consistency_res = analyze_goal_band_consistency(
            home_recent_total_goals=[int(x) for x in (home_recent or [])],
            away_recent_total_goals=[int(x) for x in (away_recent or [])],
        )
        chaos_res = evaluate_chaos_risk(
            home_yellow_avg=float(m.get("home_yellow_avg", 2.0)),
            home_red_avg=float(m.get("home_red_avg", 0.08)),
            away_yellow_avg=float(m.get("away_yellow_avg", 2.0)),
            away_red_avg=float(m.get("away_red_avg", 0.08)),
            referee_card_avg=float(m.get("referee_card_avg", 4.2)),
        )

        classification = _classify_match_recommendation(
            p23=poisson_res["prob_2_3_goals"],
            p01=poisson_res["prob_0_1_goals"],
            p4p=poisson_res["prob_4_plus_goals"],
            chaos_score=chaos_res["chaos_score"],
            risk_level=chaos_res["risk_level"],
        )

        base_total_lambda = round(
            lambda_res["base_lambda_home"] + lambda_res["base_lambda_away"], 4
        )
        final_total_lambda = round(final_lambda_home + final_lambda_away, 4)
        motivation_total_lambda_delta_pct = (
            round(((final_total_lambda / after_inj_total) - 1.0) * 100.0, 2)
            if after_inj_total > 0.0
            else 0.0
        )
        applied_absences_count = int(adj_res.get("applied_total_count", 0))
        injury_handoff_warning = (
            f"UYARI: Transfermarkt önbelleğinde {tm_verified_count} doğrulanmış eksik bulunmasına "
            "rağmen motora uygulanan eksik sayısı 0 kaldı (handoff/normalizasyon kontrol edilmeli)!"
            if (tm_verified_count > 0 and applied_absences_count == 0)
            else None
        )

        evaluations.append(
            {
                "match_name": match_name,
                "league_name": league_name,
                "data_source": data_source_label,
                "status": "ok",
                "eligible_for_2_3_coupon": classification["eligible_for_2_3_coupon"],
                "recommendation_label": classification["recommendation_label"],
                "alternative_market": classification["alternative_market"],
                "borderline_warning": classification["borderline_warning"],
                "borderline_zone": classification["borderline_zone"],
                "borderline_note": classification["borderline_note"],
                "filter_reasons": classification["reasons"],
                "averages": averages,
                "base_lambda": lambda_res,
                "injury_adjustment": adj_res,
                "rest_modifier": {
                    "home": home_rest_modifier,
                    "away": away_rest_modifier,
                    "status": lambda_res["rest_modifier_status"],
                },
                "contextual_motivation": motivation_res,
                "final_lambda_home": final_lambda_home,
                "final_lambda_away": final_lambda_away,
                "final_total_lambda": final_total_lambda,
                "poisson_2_3_goals": poisson_res,
                "goal_band_consistency": consistency_res,
                "chaos_risk": chaos_res,
                "audit_trail": {
                    "data_source": data_source_label,
                    "tm_verified_count": tm_verified_count,
                    "applied_absences_count": applied_absences_count,
                    "injury_handoff_warning": injury_handoff_warning,
                    "home_absences_count": len(resolved_home_absences),
                    "away_absences_count": len(resolved_away_absences),
                    "home_recent_total_goals": [int(x) for x in (home_recent or [])],
                    "away_recent_total_goals": [int(x) for x in (away_recent or [])],
                    "base_lambda_home": lambda_res["base_lambda_home"],
                    "base_lambda_away": lambda_res["base_lambda_away"],
                    "base_total_lambda": base_total_lambda,
                    "after_injury_lambda_home": adj_res["adj_lambda_home"],
                    "after_injury_lambda_away": adj_res["adj_lambda_away"],
                    "after_injury_total_lambda": adj_res["total_adj_lambda"],
                    "net_injury_multipliers": adj_res.get("net_multipliers", {}),
                    "final_lambda_home": final_lambda_home,
                    "final_lambda_away": final_lambda_away,
                    "final_total_lambda": final_total_lambda,
                    "injury_adjustments_applied": adj_res.get("adjustment_summary", []),
                    "motivation_status": motivation_res.get("status"),
                    "motivation_reason": motivation_res.get("reason"),
                    "home_motivation_audit": motivation_res.get("home_motivation_audit"),
                    "away_motivation_audit": motivation_res.get("away_motivation_audit"),
                    "motivation_total_lambda_delta_pct": motivation_total_lambda_delta_pct,
                    "motivation_cap_applied": motivation_cap_applied,
                    "decision_label": classification["recommendation_label"],
                    "decision_reasons": classification["reasons"],
                    "borderline_note": classification["borderline_note"],
                },
            }
        )

    coupons_bundle = build_2_3_goal_coupons(evaluations=evaluations)

    return {
        "status": "ok",
        "evaluated_count": len(evaluations),
        "evaluations": evaluations,
        "coupons_bundle": coupons_bundle,
    }


def build_2_3_goal_coupons(
    evaluations: list[dict[str, Any]],
    num_coupons: int = COUPON_TARGET_COUNT,
    min_legs: int = COUPON_MIN_LEGS,
    max_legs: int = COUPON_MAX_LEGS,
    max_overlap: int = COUPON_MAX_OVERLAP,
    min_prob_2_3: float = COUPON_MIN_PROB_2_3,
    min_prob_over_under: float = COUPON_MIN_PROB_OVER_UNDER,
    max_prob_0_1: float = COUPON_MAX_PROB_0_1,
    max_prob_4_plus: float = COUPON_MAX_PROB_4_PLUS,
    max_chaos_score: float = COUPON_MAX_CHAOS_SCORE,
    include_alternative_markets: bool = True,
) -> dict[str, Any]:
    """Değerlendirilen tüm uygun marketlerden (2-3 Gol, 2.5 Üst, 2.5 Alt) 3–4 farklı deterministik kupon üretir.

    Her kuponun birleşik tutma olasılığını (bağımsız maç varsayımıyla her bacağın
    seçilen market olasılığının çarpımı: `prod(P_tercih_i)`), kırılma riskini
    (`1 - P_kupon`), en zayıf halkayı ve kuponlar arası ortak maç maruziyetini
    deterministik olarak hesaplar.

    Args:
        evaluations: `evaluate_matches_batch` çıktısındaki maç değerlendirme listesi.
        num_coupons: Hedeflenen kupon sayısı (varsayılan `4`; 1–5 arası).
        min_legs: Kupon başına minimum maç sayısı (varsayılan `2`).
        max_legs: Kupon başına maksimum maç sayısı (varsayılan `4`).
        max_overlap: Herhangi iki kupon arasındaki maksimum ortak maç sayısı (varsayılan `1`).
        min_prob_2_3: 2-3 Gol marketi için minimum olasılık eşiği (varsayılan `0.44`).
        min_prob_over_under: 2.5 Üst / 2.5 Alt marketleri için minimum olasılık eşiği (varsayılan `0.58`).
        max_prob_0_1: 2-3 Gol için maksimum 0-1 gol (kısır maç) riski eşiği (varsayılan `0.42`).
        max_prob_4_plus: 2-3 Gol için maksimum 4+ gol (kopma) riski eşiği (varsayılan `0.36`).
        max_chaos_score: Maksimum kaos skoru eşiği (varsayılan `67.99`, `High` hariç).
        include_alternative_markets: `True` (varsayılan) ise `2.5 Üst` ve `2.5 Alt`
            etiketli düşük/orta kaoslu maçlar da kupon havuzuna dâhil edilir; `False`
            ise yalnızca saf `2-3 Gol` kuponları üretilir.

    Returns:
        `coupons` listesi, `markets_summary`, `eligible_match_count`, `alternative_picks`,
        `rejected_matches`, `thresholds_used`, `pairwise_overlaps`, `shared_match_exposure`
        ve `note` içeren sözlük.
    """
    safe_min_legs = max(2, int(min_legs))
    safe_max_legs = max(safe_min_legs, min(6, int(max_legs)))
    safe_max_overlap = max(0, int(max_overlap))
    safe_num_coupons = max(1, min(5, int(num_coupons)))

    eligible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    alternative_picks: list[dict[str, Any]] = []

    for ev in evaluations or []:
        match_name = str(ev.get("match_name") or "Bilinmeyen Maç")
        league_name = str(ev.get("league_name") or "")
        if ev.get("status") == "insufficient_data" or not ev.get("poisson_2_3_goals"):
            rejected.append(
                {
                    "match_name": match_name,
                    "league_name": league_name,
                    "recommendation_label": "Elendi",
                    "alternative_market": None,
                    "reasons": [str(ev.get("error") or "Doğrulanmış istatistik eksik.")],
                }
            )
            continue

        poisson = ev["poisson_2_3_goals"]
        consistency = ev.get("goal_band_consistency") or {}
        chaos = ev.get("chaos_risk") or {}

        p23 = float(poisson.get("prob_2_3_goals", 0.0))
        p01 = float(poisson.get("prob_0_1_goals", 0.0))
        p4p = float(poisson.get("prob_4_plus_goals", 0.0))
        raw_over_25 = poisson.get("prob_over_2_5")
        raw_under_25 = poisson.get("prob_under_2_5")
        p_over_25 = (
            float(raw_over_25)
            if raw_over_25 is not None
            else _clamp(p4p + 0.45 * p23, 0.0, 1.0)
        )
        p_under_25 = (
            float(raw_under_25)
            if raw_under_25 is not None
            else _clamp(1.0 - p_over_25, 0.0, 1.0)
        )
        stab = float(consistency.get("stability_score", 0.0))
        chaos_score = float(chaos.get("chaos_score", 50.0))
        risk_level = str(chaos.get("risk_level", "Medium"))
        chaos_ok = risk_level != "High" and chaos_score <= max_chaos_score
        total_lam = float(
            ev.get("final_total_lambda")
            or (ev.get("injury_adjustment") or {}).get("total_adj_lambda", 0.0)
        )

        classification = _classify_match_recommendation(
            p23=p23,
            p01=p01,
            p4p=p4p,
            chaos_score=chaos_score,
            risk_level=risk_level,
            min_prob_2_3=min_prob_2_3,
            max_prob_0_1=max_prob_0_1,
            max_prob_4_plus=max_prob_4_plus,
            max_chaos_score=max_chaos_score,
        )

        selected_market: str | None = None
        selected_prob: float = 0.0

        if classification["eligible_for_2_3_coupon"]:
            selected_market = "2-3 Gol"
            selected_prob = p23
        elif classification["alternative_market"] is not None:
            alt_market = str(classification["alternative_market"])
            alt_prob = p_over_25 if alt_market == "2.5 Üst" else p_under_25
            can_enter_pool = (
                include_alternative_markets
                and chaos_ok
                and alt_prob >= min_prob_over_under
            )
            alt_entry: dict[str, Any] = {
                "match_name": match_name,
                "league_name": league_name,
                "recommendation_label": classification["recommendation_label"],
                "alternative_market": alt_market,
                "selected_market": alt_market,
                "selected_market_prob": round(alt_prob, 4),
                "included_in_coupon_pool": can_enter_pool,
                "borderline_warning": classification["borderline_warning"],
                "borderline_zone": classification["borderline_zone"],
                "borderline_note": classification["borderline_note"],
                "prob_2_3_goals": round(p23, 4),
                "prob_0_1_goals": round(p01, 4),
                "prob_4_plus_goals": round(p4p, 4),
                "prob_over_2_5": round(p_over_25, 4),
                "prob_under_2_5": round(p_under_25, 4),
                "reasons": list(classification["reasons"]),
            }
            alternative_picks.append(alt_entry)
            if can_enter_pool:
                selected_market = alt_market
                selected_prob = alt_prob
            else:
                if not chaos_ok:
                    alt_entry["reasons"].append(
                        f"Yüksek kaos ({chaos_score:.1f} / {risk_level}) nedeniyle kupon dışı bırakıldı."
                    )
                elif include_alternative_markets and alt_prob < min_prob_over_under:
                    alt_entry["reasons"].append(
                        f"P({alt_market})={alt_prob:.2%} < kupon eşiği {min_prob_over_under:.0%}"
                    )
                rejected.append(alt_entry)
                continue
        else:
            rejected.append(
                {
                    "match_name": match_name,
                    "league_name": league_name,
                    "recommendation_label": classification["recommendation_label"],
                    "alternative_market": None,
                    "borderline_warning": classification["borderline_warning"],
                    "borderline_zone": classification["borderline_zone"],
                    "borderline_note": classification["borderline_note"],
                    "prob_2_3_goals": round(p23, 4),
                    "prob_0_1_goals": round(p01, 4),
                    "prob_4_plus_goals": round(p4p, 4),
                    "prob_over_2_5": round(p_over_25, 4),
                    "prob_under_2_5": round(p_under_25, 4),
                    "reasons": classification["reasons"],
                }
            )
            continue

        borderline_penalty = 0.03 if classification["borderline_warning"] else 0.0
        chaos_quality = 1.0 - (chaos_score / 100.0)
        if selected_market == "2-3 Gol":
            core_score = (0.70 * selected_prob) + (0.20 * (stab / 100.0)) + (0.10 * chaos_quality) - borderline_penalty
            stability_rank_score = (0.45 * selected_prob) + (0.45 * (stab / 100.0)) + (0.10 * chaos_quality) - borderline_penalty
            diversified_base_score = (0.55 * selected_prob) + (0.30 * (stab / 100.0)) + (0.15 * chaos_quality) - borderline_penalty
        else:
            # 2.5 Üst/Alt maçlarında 2-3 gol bandı istikrarı düşük olması doğaldır; olasılık + düşük kaos önceliklenir
            core_score = (0.85 * selected_prob) + (0.15 * chaos_quality) - borderline_penalty
            stability_rank_score = (0.75 * selected_prob) + (0.25 * chaos_quality) - borderline_penalty
            diversified_base_score = (0.80 * selected_prob) + (0.20 * chaos_quality) - borderline_penalty

        eligible.append(
            {
                "match_name": match_name,
                "league_name": league_name,
                "selected_market": selected_market,
                "selected_market_prob": round(selected_prob, 4),
                "selected_market_percentage": round(selected_prob * 100.0, 2),
                "recommendation_label": classification["recommendation_label"],
                "prob_2_3_goals": round(p23, 4),
                "prob_0_1_goals": round(p01, 4),
                "prob_4_plus_goals": round(p4p, 4),
                "prob_over_2_5": round(p_over_25, 4),
                "prob_under_2_5": round(p_under_25, 4),
                "stability_score": round(stab, 2),
                "chaos_score": round(chaos_score, 2),
                "risk_level": risk_level,
                "final_total_lambda": round(total_lam, 4),
                "borderline_warning": classification["borderline_warning"],
                "borderline_zone": classification["borderline_zone"],
                "borderline_note": classification["borderline_note"],
                "core_score": core_score,
                "stability_rank_score": stability_rank_score,
                "diversified_base_score": diversified_base_score,
            }
        )

    markets_summary = {
        "2-3 Gol": sum(1 for e in eligible if e["selected_market"] == "2-3 Gol"),
        "2.5 Üst": sum(1 for e in eligible if e["selected_market"] == "2.5 Üst"),
        "2.5 Alt": sum(1 for e in eligible if e["selected_market"] == "2.5 Alt"),
    }

    thresholds_used = {
        "min_prob_2_3": min_prob_2_3,
        "min_prob_over_under": min_prob_over_under,
        "max_prob_0_1": max_prob_0_1,
        "max_prob_4_plus": max_prob_4_plus,
        "max_chaos_score": max_chaos_score,
        "min_legs": safe_min_legs,
        "max_legs": safe_max_legs,
        "max_overlap": safe_max_overlap,
        "include_alternative_markets": include_alternative_markets,
    }

    n = len(eligible)
    if n < safe_min_legs:
        return {
            "status": "insufficient_eligible_matches",
            "coupons_generated": 0,
            "coupons": [],
            "eligible_match_count": n,
            "markets_summary": markets_summary,
            "alternative_picks": alternative_picks,
            "rejected_matches": rejected,
            "thresholds_used": thresholds_used,
            "pairwise_overlaps": [],
            "shared_match_exposure": {},
            "note": (
                f"Eşikleri geçen yalnızca {n} uygun maç bulunduğu için (en az {safe_min_legs} "
                "gerekli) kupon üretilmedi; riskli maçlar zorla eklenmedi."
            ),
        }

    n_23 = markets_summary["2-3 Gol"]
    n_alt = markets_summary["2.5 Üst"] + markets_summary["2.5 Alt"]

    # Her profil: (birincil_ad, fallback_ad, skor_anahtarı, tercih_bacak, market_filtresi, karma_bonusu)
    if include_alternative_markets:
        profile_specs: list[tuple[str, str, str, int, set[str] | None, bool]] = [
            (
                "Ana Karma / Yüksek Olasılık",
                "Ana Karma / Yüksek Olasılık",
                "core_score",
                2 if n <= 4 else 3,
                None,
                False,
            ),
            (
                "2-3 Gol Bandı Odaklı",
                "İstikrar Odaklı Karma",
                "stability_rank_score",
                3 if n_23 >= 4 else 2,
                {"2-3 Gol"},
                False,
            ),
            (
                "2.5 Üst / 2.5 Alt Odaklı",
                "Dengeli Karma",
                "core_score",
                3 if n_alt >= 4 else 2,
                {"2.5 Üst", "2.5 Alt"},
                False,
            ),
            (
                "Çeşitlendirilmiş Karma / Geniş",
                "Çeşitlendirilmiş Karma / Geniş",
                "diversified_base_score",
                4 if n >= 7 else (3 if n >= 5 else 2),
                None,
                True,
            ),
            (
                "Alternatif Karma / Ekstra",
                "Alternatif Karma / Ekstra",
                "diversified_base_score",
                3 if n >= 6 else 2,
                None,
                True,
            ),
        ][:safe_num_coupons]
    else:
        profile_specs = [
            ("Ana / Yüksek Olasılık", "Ana / Yüksek Olasılık", "core_score", 2 if n <= 5 else 3, None, False),
            ("İstikrar Odaklı", "İstikrar Odaklı", "stability_rank_score", 3 if n >= 4 else 2, None, False),
            (
                "Çeşitlendirilmiş / Alternatif",
                "Çeşitlendirilmiş / Alternatif",
                "diversified_base_score",
                4 if n >= 7 else (3 if n >= 5 else 2),
                None,
                False,
            ),
            (
                "Ekstra 2-3 Gol Kombinasyonu",
                "Ekstra 2-3 Gol Kombinasyonu",
                "diversified_base_score",
                2 if n <= 5 else 3,
                None,
                False,
            ),
        ][:safe_num_coupons]

    selected_index_sets: list[frozenset[int]] = []
    usage_counts: dict[int, int] = {i: 0 for i in range(n)}
    coupons: list[dict[str, Any]] = []

    def _pick_best_combo(
        pool_indices: list[int],
        score_key: str,
        preferred_k: int,
        coupon_idx: int,
        reward_mixed_markets: bool,
    ) -> tuple[int, ...] | None:
        pool_size = len(pool_indices)
        if pool_size < safe_min_legs:
            return None
        clamped_pref = max(safe_min_legs, min(safe_max_legs, min(pool_size, preferred_k)))
        candidate_sizes = [clamped_pref] + [
            k
            for k in range(min(safe_max_legs, pool_size), safe_min_legs - 1, -1)
            if k != clamped_pref
        ]

        for k in candidate_sizes:
            best_combo: tuple[int, ...] | None = None
            best_metric: tuple[float, float] = (-1.0, -1.0)

            for combo in itertools.combinations(pool_indices, k):
                combo_set = frozenset(combo)
                if any(
                    combo_set == prev or len(combo_set & prev) > safe_max_overlap
                    for prev in selected_index_sets
                ):
                    continue

                if coupon_idx == 1:
                    avg_score = sum(eligible[i][score_key] for i in combo) / k
                else:
                    # Daha az kullanılan maçlara güçlü çeşitlilik ödülü vererek kuponları ayrıştır
                    avg_score = (
                        sum(
                            eligible[i][score_key] + (0.14 if usage_counts[i] == 0 else 0.0)
                            for i in combo
                        )
                        / k
                    )
                if reward_mixed_markets:
                    distinct_markets = {eligible[i]["selected_market"] for i in combo}
                    if len(distinct_markets) >= 2:
                        avg_score += 0.06
                hit_prob = math.prod(eligible[i]["selected_market_prob"] for i in combo)
                metric = (avg_score, hit_prob)
                if metric > best_metric:
                    best_metric = metric
                    best_combo = combo

            if best_combo is not None:
                return best_combo
        return None

    all_indices = list(range(n))
    for coupon_idx, (
        primary_name,
        fallback_name,
        score_key,
        preferred_k,
        market_filter,
        reward_mixed,
    ) in enumerate(profile_specs, start=1):
        chosen_combo: tuple[int, ...] | None = None
        used_profile_name = primary_name

        if market_filter is not None:
            filtered_indices = [
                i for i in all_indices if eligible[i]["selected_market"] in market_filter
            ]
            chosen_combo = _pick_best_combo(
                filtered_indices, score_key, preferred_k, coupon_idx, False
            )

        if chosen_combo is None:
            used_profile_name = fallback_name if market_filter is not None else primary_name
            fallback_pref = 2 if n <= 4 else (3 if n <= 6 else preferred_k)
            chosen_combo = _pick_best_combo(
                all_indices, score_key, fallback_pref, coupon_idx, reward_mixed or (market_filter is not None)
            )

        if chosen_combo is None:
            continue

        selected_index_sets.append(frozenset(chosen_combo))
        for i in chosen_combo:
            usage_counts[i] += 1

        legs = [eligible[i] for i in chosen_combo]
        legs.sort(key=lambda x: x["selected_market_prob"], reverse=True)

        combined_prob = math.prod(leg["selected_market_prob"] for leg in legs)
        avg_stab = sum(leg["stability_score"] for leg in legs) / len(legs)
        avg_chaos = sum(leg["chaos_score"] for leg in legs) / len(legs)
        weakest = min(legs, key=lambda x: x["selected_market_prob"])
        markets_in_coupon = sorted({leg["selected_market"] for leg in legs})

        coupons.append(
            {
                "coupon_id": len(coupons) + 1,
                "profile": used_profile_name,
                "markets_included": markets_in_coupon,
                "leg_count": len(legs),
                "matches": [
                    {
                        "match_name": leg["match_name"],
                        "league_name": leg["league_name"],
                        "selected_market": leg["selected_market"],
                        "selected_market_prob": leg["selected_market_prob"],
                        "selected_market_percentage": leg["selected_market_percentage"],
                        "prob_2_3_goals": leg["prob_2_3_goals"],
                        "prob_0_1_goals": leg["prob_0_1_goals"],
                        "prob_4_plus_goals": leg["prob_4_plus_goals"],
                        "prob_over_2_5": leg["prob_over_2_5"],
                        "prob_under_2_5": leg["prob_under_2_5"],
                        "stability_score": leg["stability_score"],
                        "chaos_score": leg["chaos_score"],
                        "risk_level": leg["risk_level"],
                        "final_total_lambda": leg["final_total_lambda"],
                        "borderline_warning": leg["borderline_warning"],
                        "borderline_note": leg["borderline_note"],
                    }
                    for leg in legs
                ],
                "combined_hit_probability": round(combined_prob, 4),
                "combined_hit_percentage": round(combined_prob * 100.0, 2),
                "miss_probability": round(1.0 - combined_prob, 4),
                "avg_stability_score": round(avg_stab, 2),
                "avg_chaos_score": round(avg_chaos, 2),
                "weakest_leg": {
                    "match_name": weakest["match_name"],
                    "selected_market": weakest["selected_market"],
                    "selected_market_prob": weakest["selected_market_prob"],
                    "prob_2_3_goals": weakest["prob_2_3_goals"],
                    "prob_0_1_goals": weakest["prob_0_1_goals"],
                    "prob_4_plus_goals": weakest["prob_4_plus_goals"],
                    "prob_over_2_5": weakest["prob_over_2_5"],
                    "prob_under_2_5": weakest["prob_under_2_5"],
                },
            }
        )

    pairwise_overlaps: list[dict[str, Any]] = []
    for a in range(len(selected_index_sets)):
        for b in range(a + 1, len(selected_index_sets)):
            shared = sorted(eligible[i]["match_name"] for i in (selected_index_sets[a] & selected_index_sets[b]))
            pairwise_overlaps.append(
                {
                    "pair": f"Kupon {a + 1} & Kupon {b + 1}",
                    "shared_count": len(shared),
                    "shared_matches": shared,
                }
            )

    shared_match_exposure = {
        eligible[i]["match_name"]: count
        for i, count in usage_counts.items()
        if count >= 2
    }

    market_desc = (
        f"2-3 Gol ({markets_summary['2-3 Gol']}), 2.5 Üst ({markets_summary['2.5 Üst']}), "
        f"2.5 Alt ({markets_summary['2.5 Alt']})"
    )
    note = (
        f"{n} uygun maçtan [{market_desc}] maksimum {safe_max_overlap} ortak maç kısıtıyla "
        f"{len(coupons)} farklı kupon üretildi."
        if len(coupons) == safe_num_coupons
        else (
            f"Yalnızca {n} uygun maç [{market_desc}] eşikleri geçtiği ve en fazla "
            f"{safe_max_overlap} ortak maç kısıtı korunduğu için {safe_num_coupons} yerine "
            f"{len(coupons)} kupon üretilebildi."
        )
    )

    return {
        "status": "ok",
        "coupons_generated": len(coupons),
        "coupons": coupons,
        "eligible_match_count": n,
        "markets_summary": markets_summary,
        "alternative_picks": alternative_picks,
        "rejected_matches": rejected,
        "thresholds_used": thresholds_used,
        "pairwise_overlaps": pairwise_overlaps,
        "shared_match_exposure": shared_match_exposure,
        "note": note,
    }


# ---------------------------------------------------------------------------
# Agentic RAG Köprüsü (Düz Metin -> 768-dim Embedding -> Toolbox / pgvector)
# ---------------------------------------------------------------------------

DEFAULT_TOOLBOX_URL = "http://127.0.0.1:5000"
DIRECT_TACTICAL_RAG_SQL = (
    "SELECT chunk_type, content "
    "FROM match_context "
    "WHERE match_id = %s "
    "  AND team = %s "
    "ORDER BY embedding <=> CAST(%s AS vector) "
    "LIMIT 3;"
)

_CACHED_RAG_EMBEDDER: Any = None
_QUERY_VECTOR_CACHE: dict[tuple[int, str], list[float]] = {}


def _embed_query_cached(embedder: Any, query_text: str) -> list[float]:
    """Aynı sorgu metninin 18 takım için tekrar tekrar HTTP ile gömülmesini önler."""
    key = (id(embedder), query_text)
    cached = _QUERY_VECTOR_CACHE.get(key)
    if cached is not None:
        return cached
    vec = embedder.embed_text(query_text)
    if len(_QUERY_VECTOR_CACHE) > 256:
        _QUERY_VECTOR_CACHE.clear()
    _QUERY_VECTOR_CACHE[key] = vec
    return vec


def _ensure_project_root_on_path() -> None:
    """`adk web` farklı çalışma dizininden başlatılsa bile kök modüllerin importunu garanti eder."""
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)


def _get_rag_embedder() -> Any:
    """Paylaşılan `EmbeddingService` örneğini döner (404 fallback yalnızca 1 kez yaşanır)."""
    global _CACHED_RAG_EMBEDDER
    if _CACHED_RAG_EMBEDDER is None:
        _ensure_project_root_on_path()
        from ingestion import EmbeddingService

        _CACHED_RAG_EMBEDDER = EmbeddingService()
    return _CACHED_RAG_EMBEDDER


def _normalize_rag_rows(raw_result: Any) -> list[dict[str, str]]:
    """Toolbox veya psycopg2 yanıtını standart `[{'chunk_type', 'content'}]` listesine çevirir."""
    if raw_result is None:
        return []
    if isinstance(raw_result, str):
        try:
            raw_result = json.loads(raw_result)
        except json.JSONDecodeError:
            clean = raw_result.strip()
            return [{"chunk_type": "context", "content": clean}] if clean else []

    if isinstance(raw_result, dict):
        for key in ("result", "results", "rows", "data"):
            if key in raw_result and isinstance(raw_result[key], list):
                raw_result = raw_result[key]
                break
        else:
            if "content" in raw_result:
                raw_result = [raw_result]
            else:
                return []

    rows: list[dict[str, str]] = []
    if isinstance(raw_result, list):
        for item in raw_result:
            if isinstance(item, dict):
                ctype = str(item.get("chunk_type") or "context").strip()
                content = str(item.get("content") or "").strip()
                if content:
                    rows.append({"chunk_type": ctype, "content": content})
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                ctype = str(item[0] or "context").strip()
                content = str(item[1] or "").strip()
                if content:
                    rows.append({"chunk_type": ctype, "content": content})
    return rows


def _invoke_get_tactical_context_via_toolbox(
    toolbox_url: str,
    match_id: int,
    team_name: str,
    query_vector: str,
) -> list[dict[str, str]]:
    """`ToolboxToolset` üzerinden `get_tactical_context` aracını güvenli biçimde çağırır."""
    from google.adk.tools.toolbox_toolset import ToolboxToolset

    args = {
        "match_id": int(match_id),
        "team_name": team_name,
        "query_vector": query_vector,
    }

    async def _run() -> Any:
        toolset = ToolboxToolset(
            server_url=toolbox_url,
            tool_names=["get_tactical_context"],
        )
        try:
            tools = await toolset.get_tools()
            target_tool = next(
                (t for t in tools if getattr(t, "name", "") == "get_tactical_context"),
                tools[0] if tools else None,
            )
            if target_tool is None:
                raise RuntimeError("Toolbox üzerinde 'get_tactical_context' aracı bulunamadı.")
            return await target_tool.run_async(args=args, tool_context=None)
        finally:
            close_fn = getattr(toolset, "close", None)
            if callable(close_fn):
                maybe_coro = close_fn()
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro

    # ADK web / Runner zaten aktif bir asyncio event loop içinde çalışır;
    # güvenli yürütme için ayrı worker thread içinde asyncio.run() çalıştırılır.
    try:
        asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            raw = pool.submit(asyncio.run, _run()).result(timeout=15)
    except RuntimeError:
        raw = asyncio.run(_run())

    return _normalize_rag_rows(raw)


def _query_tactical_context_direct_postgres(
    match_id: int,
    team_name: str,
    query_vector: str,
) -> list[dict[str, str]]:
    """Toolbox sunucusu kapalıysa `rag_database`'den katı parametrik SQL ile doğrudan okur."""
    import psycopg2  # type: ignore[import-not-found]

    _ensure_project_root_on_path()
    from database import get_db_settings

    settings = get_db_settings()
    conn = psycopg2.connect(
        host=settings["host"],
        port=settings["port"],
        dbname=settings["dbname"],
        user=settings["user"],
        password=settings["password"],
        connect_timeout=5,
    )
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    DIRECT_TACTICAL_RAG_SQL,
                    (int(match_id), team_name, query_vector),
                )
                rows = cur.fetchall()
    finally:
        conn.close()
    return _normalize_rag_rows(rows)


def query_tactical_rag(
    match_id: int,
    team_name: str,
    query_text: str,
) -> dict[str, Any]:
    """Düz metin sorgusunu 768 boyutlu vektöre çevirip taktiksel RAG hafızasını sorgular.

    LLM'nin ham 768 boyutlu float dizisi üretmesine gerek kalmadan düz metin alır:
    1. `EmbeddingService` ile `query_text` metnini 768 boyutlu pgvector dizgesine çevirir.
    2. Birincil olarak `TOOLBOX_URL` üzerinden Google ADK `ToolboxToolset` ile
       `get_tactical_context` aracını çağırır.
    3. Toolbox sunucusu çalışmıyorsa güvenli parametrik SQL (`%s`) ile doğrudan
       PostgreSQL `match_context` tablosundan en alakalı ilk 3 parçayı okur.

    Args:
        match_id: Maçın kanonik tamsayı kimliği (`match_context.match_id`).
        team_name: Taktiksel bağlamı sorgulanan takım adı (ör. `"Galatasaray"`).
        query_text: Düz metin arama sorgusu (ör. `"orta saha sakatlıkları ve baskı taktiği"`).

    Returns:
        `status`, `backend_used`, `chunks`, LLM'e hazır metin (`context_text`),
        embedding metadata'sı ve varsa hata/uyarı bilgisini içeren sözlük.
    """
    clean_team = (team_name or "").strip()
    clean_query = (query_text or "").strip()
    if not clean_team or not clean_query:
        return {
            "status": "error",
            "error": "`team_name` ve `query_text` boş olamaz.",
            "match_id": int(match_id),
            "team_name": clean_team,
            "chunks": [],
            "context_text": "",
        }

    from .api_football import _load_env_file
    from .espn_stats import canonical_team_key

    _load_env_file()
    toolbox_url = os.getenv("TOOLBOX_URL", DEFAULT_TOOLBOX_URL).strip() or DEFAULT_TOOLBOX_URL
    canonical_team = canonical_team_key(clean_team)

    try:
        embedder = _get_rag_embedder()
        vector = _embed_query_cached(embedder, clean_query)
        vector_literal = "[" + ",".join(f"{val:.8f}" for val in vector) + "]"
        emb_model = getattr(embedder, "last_model_used", None)
    except Exception as exc:
        return {
            "status": "error",
            "error": f"Sorgu embedding üretimi başarısız: {exc}",
            "match_id": int(match_id),
            "team_name": clean_team,
            "chunks": [],
            "context_text": "",
        }

    rows: list[dict[str, str]] = []
    backend_used = "genai_toolbox"
    toolbox_error: str | None = None
    postgres_error: str | None = None
    db_available = True

    # 0. Manuel `match_previews/` dosyası varsa ve PostgreSQL açıksa anında pgvector'e senkronla
    try:
        _ensure_project_root_on_path()
        import manual_rag

        manual_rag.auto_sync_matching_previews_to_postgres(
            match_id=int(match_id),
            team_name=clean_team,
        )
    except Exception:
        pass

    # 1. Öncelik: Google GenAI Toolbox (`ToolboxToolset` -> `get_tactical_context`)
    try:
        rows = _invoke_get_tactical_context_via_toolbox(
            toolbox_url=toolbox_url,
            match_id=int(match_id),
            team_name=canonical_team,
            query_vector=vector_literal,
        )
    except Exception as tb_exc:
        toolbox_error = str(tb_exc)
        # 2. Öncelik: Toolbox sunucusu kapalıysa doğrudan parametrik PostgreSQL sorgusu
        try:
            rows = _query_tactical_context_direct_postgres(
                match_id=int(match_id),
                team_name=canonical_team,
                query_vector=vector_literal,
            )
            backend_used = "postgres_direct_parameterized"
        except Exception as pg_exc:
            db_available = False
            postgres_error = str(pg_exc)

    # 3. Öncelik: DB kapalıysa veya DB'de kayıt yoksa `match_previews/` yerel semantik vektör RAG'ı dene
    source_files: list[str] = []
    local_rag_error: str | None = None
    if not rows:
        try:
            _ensure_project_root_on_path()
            import manual_rag

            local_rows, source_files = manual_rag.query_local_preview_semantic_rag(
                match_id=int(match_id),
                team_name=clean_team,
                query_vector=vector,
                embedder=embedder,
            )
            if local_rows:
                rows = local_rows
                backend_used = "local_manual_semantic_rag"
        except Exception as local_exc:
            local_rag_error = str(local_exc)

    if not rows and not db_available:
        return {
            "status": "unavailable",
            "backend_used": "none",
            "match_id": int(match_id),
            "team_name": clean_team,
            "query_text": clean_query,
            "embedding_model_used": emb_model,
            "embedding_dim": len(vector),
            "chunks": [],
            "context_text": (
                "Yerel taktiksel RAG servisine (GenAI Toolbox / PostgreSQL) şu an "
                "ulaşılamıyor ve eşleşen manuel önizleme dosyası bulunamadı; analiz web "
                "araması verileriyle devam edebilir."
            ),
            "toolbox_error": toolbox_error,
            "postgres_error": postgres_error,
            "local_rag_error": local_rag_error,
        }

    if not rows:
        context_text = (
            f"match_id={match_id} ve takım='{clean_team}' için taktiksel RAG hafızasında "
            "kayıtlı bağlam bulunamadı."
        )
        return {
            "status": "no_results",
            "backend_used": backend_used,
            "match_id": int(match_id),
            "team_name": clean_team,
            "query_text": clean_query,
            "embedding_model_used": emb_model,
            "embedding_dim": len(vector),
            "chunks": [],
            "context_text": context_text,
            "toolbox_fallback_note": toolbox_error,
        }

    formatted_lines = [
        f"[{row['chunk_type'].upper()}]"
        + (f" ({row['source_file']})" if row.get("source_file") else "")
        + f" {row['content']}"
        for row in rows
    ]
    context_text = (
        f"Taktiksel RAG Bağlamı ({clean_team}, match_id={match_id}, kaynak={backend_used}):\n"
        + "\n".join(f"- {line}" for line in formatted_lines)
    )

    result_payload: dict[str, Any] = {
        "status": "ok",
        "backend_used": backend_used,
        "match_id": int(match_id),
        "team_name": clean_team,
        "query_text": clean_query,
        "embedding_model_used": emb_model,
        "embedding_dim": len(vector),
        "chunks": rows,
        "context_text": context_text,
        "toolbox_fallback_note": toolbox_error,
    }
    if source_files:
        result_payload["source_files"] = source_files
    return result_payload


def query_tactical_rag_batch(
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Birden fazla maç/takımın taktiksel RAG bağlamını TEK BİR toplu çağrıda getirir.

    Ajanın 8-10 maç (16-20 takım) için 16-20 ayrı LLM/tool turu atarak takılmasını önler:
    - Benzersiz `query_text` metinlerini tek bir toplu HTTP isteğinde vektörleştirir.
    - GenAI Toolbox veya PostgreSQL kapalıysa ilk denemede devre kesiciyle işaretleyip
      kalan tüm takımlarda 0 ms gecikmeyle doğrudan yerel `.semantic_cache.json`
      vektör önbelleğinden okur.

    Args:
        queries: En fazla 24 adet sorgu sözlüğü. Her eleman şu anahtarları içermelidir:
            `match_id` (int, `canonical_match_id`), `team_name` (str), opsiyonel
            `query_text` (str, verilmezse `"injuries, suspensions, tactics, motivation"`).

    Returns:
        `status`, `queries_processed`, `ok_count` ve her takımın semantik RAG
        sonuçlarını içeren `results` listesi.
    """
    shortlist = (queries or [])[:24]
    if not shortlist:
        return {
            "status": "error",
            "error": "En az bir RAG sorgusu gönderilmelidir.",
            "queries_processed": 0,
            "ok_count": 0,
            "results": [],
        }

    from .api_football import _load_env_file
    from .espn_stats import canonical_team_key

    _load_env_file()
    toolbox_url = os.getenv("TOOLBOX_URL", DEFAULT_TOOLBOX_URL).strip() or DEFAULT_TOOLBOX_URL

    try:
        embedder = _get_rag_embedder()
    except Exception as exc:
        return {
            "status": "error",
            "error": f"RAG embedder başlatılamadı: {exc}",
            "queries_processed": 0,
            "ok_count": 0,
            "results": [],
        }

    # 1. Benzersiz sorgu metinlerini tek HTTP çağrısında topluca vektörleştir
    default_q = "injuries, suspensions, tactics, lineup, motivation"
    unique_missing: list[str] = []
    for item in shortlist:
        q_txt = str(item.get("query_text") or default_q).strip() or default_q
        if (id(embedder), q_txt) not in _QUERY_VECTOR_CACHE and q_txt not in unique_missing:
            unique_missing.append(q_txt)

    if unique_missing:
        try:
            batch_fn = getattr(embedder, "embed_texts_batch", None)
            if callable(batch_fn) and len(unique_missing) > 1:
                vecs = batch_fn(unique_missing)
            else:
                vecs = [embedder.embed_text(t) for t in unique_missing]
            for q_txt, vec in zip(unique_missing, vecs):
                _QUERY_VECTOR_CACHE[(id(embedder), q_txt)] = vec
        except Exception as exc:
            return {
                "status": "error",
                "error": f"Toplu sorgu vektörlemesi başarısız: {exc}",
                "queries_processed": 0,
                "ok_count": 0,
                "results": [],
            }

    _ensure_project_root_on_path()
    import manual_rag

    pg_ready = manual_rag._is_postgres_reachable()
    toolbox_alive = True
    postgres_alive = pg_ready

    results: list[dict[str, Any]] = []
    ok_count = 0

    for item in shortlist:
        raw_mid = item.get("match_id") or item.get("canonical_match_id") or 0
        try:
            mid = int(raw_mid)
        except (TypeError, ValueError):
            mid = 0
        t_name = str(item.get("team_name") or item.get("team") or "").strip()
        q_txt = str(item.get("query_text") or default_q).strip() or default_q

        if not t_name:
            results.append({"status": "error", "match_id": mid, "error": "team_name boş."})
            continue

        vec = _QUERY_VECTOR_CACHE[(id(embedder), q_txt)]
        vec_literal = "[" + ",".join(f"{v:.8f}" for v in vec) + "]"
        c_team = canonical_team_key(t_name)

        if postgres_alive:
            try:
                manual_rag.auto_sync_matching_previews_to_postgres(match_id=mid, team_name=t_name)
            except Exception:
                pass

        rows: list[dict[str, Any]] = []
        backend_used = "none"
        source_files: list[str] = []

        if toolbox_alive:
            try:
                rows = _invoke_get_tactical_context_via_toolbox(
                    toolbox_url=toolbox_url,
                    match_id=mid,
                    team_name=c_team,
                    query_vector=vec_literal,
                )
                backend_used = "genai_toolbox"
            except Exception:
                toolbox_alive = False

        if not rows and postgres_alive:
            try:
                rows = _query_tactical_context_direct_postgres(
                    match_id=mid,
                    team_name=c_team,
                    query_vector=vec_literal,
                )
                backend_used = "postgres_direct_parameterized"
            except Exception:
                postgres_alive = False

        local_err: str | None = None
        if not rows:
            try:
                local_rows, source_files = manual_rag.query_local_preview_semantic_rag(
                    match_id=mid,
                    team_name=t_name,
                    query_vector=vec,
                    embedder=embedder,
                )
                if local_rows:
                    rows = local_rows
                    backend_used = "local_manual_semantic_rag"
            except Exception as exc:
                local_err = str(exc)

        if rows:
            ok_count += 1
            formatted = [
                f"[{r['chunk_type'].upper()}]"
                + (f" ({r['source_file']})" if r.get("source_file") else "")
                + f" {r['content']}"
                for r in rows
            ]
            entry_out: dict[str, Any] = {
                "status": "ok",
                "match_id": mid,
                "team_name": t_name,
                "backend_used": backend_used,
                "chunks": rows,
                "context_text": "\n".join(f"- {line}" for line in formatted),
            }
            if source_files:
                entry_out["source_files"] = source_files
            results.append(entry_out)
        else:
            results.append(
                {
                    "status": "no_results" if (toolbox_alive or postgres_alive) else "unavailable",
                    "match_id": mid,
                    "team_name": t_name,
                    "backend_used": "none",
                    "chunks": [],
                    "local_rag_error": local_err,
                }
            )

    return {
        "status": "ok",
        "queries_processed": len(results),
        "ok_count": ok_count,
        "embedding_model_used": getattr(embedder, "last_model_used", None),
        "results": results,
    }
