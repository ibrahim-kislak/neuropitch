"""Golden Dataset v1.0, Few-Shot Rubrik, Evidence Guardrail ve Maç Bazlı Tavan birim testleri."""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from goal_2_3_agent.prompts import (
    QUANT_PROMPT,
    RESEARCH_PROMPT_TEMPLATE,
    format_motivation_few_shot_rubric,
    load_motivation_golden_dataset,
)
from goal_2_3_agent.tools import (
    evaluate_contextual_motivation,
    evaluate_matches_batch,
)


def _base_ucl_match(**overrides: object) -> dict[str, object]:
    match: dict[str, object] = {
        "match_name": "Arsenal vs Real Madrid",
        "home_team": "Arsenal",
        "away_team": "Real Madrid",
        "league_name": "UEFA Champions League",
        "data_source": "espn_live (uefa.champions)",
        "home_home_gf": 1.85,
        "home_home_ga": 0.95,
        "away_away_gf": 1.65,
        "away_away_ga": 1.15,
        "home_recent_total_goals": [2, 3, 2, 1, 3, 2],
        "away_recent_total_goals": [3, 2, 2, 4, 2, 1],
    }
    match.update(overrides)
    return match


def test_motivation_golden_dataset_schema_and_few_shot_rubric() -> None:
    """1. Golden dataset şema bütünlüğü (12 örnek, sınıf başı 3 örnek, few-shot sınıf başı 2 örnek)."""
    dataset = load_motivation_golden_dataset()
    expected_classes = ["low", "normal", "high", "must_win"]
    assert dataset["version"] == "1.0"
    assert dataset["classes"] == expected_classes

    examples = dataset["examples"]
    assert len(examples) == 12

    class_counts = Counter(ex["expected_level"] for ex in examples)
    few_shot_counts = Counter(
        ex["expected_level"] for ex in examples if ex.get("use_in_runtime_few_shot") is True
    )

    for cls in expected_classes:
        assert class_counts[cls] == 3, f"{cls} sınıfında 3 örnek olmalı, bulunan: {class_counts[cls]}"
        assert few_shot_counts[cls] == 2, f"{cls} few-shot sayımı 2 olmalı, bulunan: {few_shot_counts[cls]}"

    rubric = format_motivation_few_shot_rubric()
    for ex in examples:
        if ex["use_in_runtime_few_shot"]:
            assert ex["id"] in rubric
        else:
            assert ex["id"] not in rubric

    # Rubriğin runtime promptlara bağlandığını ve ADK state şablonunu bozmadığını doğrula
    assert "[BAĞLAMSAL MOTİVASYON FEW-SHOT RUBRİĞİ" in QUANT_PROMPT
    assert "[BAĞLAMSAL MOTİVASYON FEW-SHOT RUBRİĞİ" in RESEARCH_PROMPT_TEMPLATE
    assert "{" not in rubric and "}" not in rubric


def test_evidence_guardrail_downgrades_unverified_or_hype_claims_to_normal() -> None:
    """2. Evidence Guardrail: kanıtsız veya 'none_or_hype_only' sinyalli must_win/high/low -> normal (0% delta)."""
    res = evaluate_matches_batch(
        [
            # Senaryo A: must_win gönderilmiş ama kanıt boş ("")
            _base_ucl_match(
                match_name="Match A - Empty Evidence",
                home_motivation_level="must_win",
                home_motivation_signal="elimination_or_relegation_cutoff",
                home_motivation_evidence="",
                away_motivation_level="high",
                away_motivation_evidence="short",  # < 8 karakter
            ),
            # Senaryo B: must_win + uzun metin verilmiş ama signal == "none_or_hype_only" (Anti-Hype)
            _base_ucl_match(
                match_name="Match B - Hype Signal",
                home_motivation_level="must_win",
                home_motivation_signal="none_or_hype_only",
                home_motivation_evidence="Two former European champions meet in a blockbuster clash",
                away_motivation_level="low",
                away_motivation_signal="none_or_hype_only",
                away_motivation_evidence="Big European night under the floodlights",
            ),
        ]
    )

    for ev in res["evaluations"]:
        audit = ev["audit_trail"]
        assert audit["home_motivation_audit"]["applied_level"] == "normal"
        assert audit["home_motivation_audit"]["evidence_status"] == "downgraded_to_normal_no_evidence"
        assert audit["away_motivation_audit"]["applied_level"] == "normal"
        assert audit["away_motivation_audit"]["evidence_status"] == "downgraded_to_normal_no_evidence"
        assert audit["motivation_total_lambda_delta_pct"] == 0.0
        assert audit["motivation_cap_applied"] is False
        assert math.isclose(
            audit["final_total_lambda"],
            audit["after_injury_total_lambda"],
            abs_tol=1e-6,
        )


def test_tournament_default_without_motivation_keeps_lambda_unchanged() -> None:
    """3. Turnuva varsayılanı: espn_live (uefa.champions) maçında motivasyon verilmezse şişme olmaz."""
    res = evaluate_matches_batch([_base_ucl_match()])
    ev = res["evaluations"][0]
    audit = ev["audit_trail"]

    assert ev["contextual_motivation"]["match_format"] == "tournament"
    assert audit["motivation_status"] == "applied_tournament_context"
    assert audit["home_motivation_audit"]["requested_level"] == "normal"
    assert audit["home_motivation_audit"]["applied_level"] == "normal"
    assert audit["away_motivation_audit"]["applied_level"] == "normal"
    assert audit["motivation_total_lambda_delta_pct"] == 0.0
    assert audit["motivation_cap_applied"] is False
    assert math.isclose(
        audit["final_total_lambda"],
        audit["after_injury_total_lambda"],
        abs_tol=1e-6,
    )


def test_low_motivation_with_valid_evidence_reduces_attack_x096() -> None:
    """4. Geçerli kanıtla 'low' verildiğinde hücum x0.96 azalır, savunma zaafiyeti x1.02 olur."""
    res = evaluate_matches_batch(
        [
            _base_ucl_match(
                match_name="Slovan Bratislava vs AC Milan",
                home_team="Slovan Bratislava",
                away_team="AC Milan",
                home_motivation_level="low",
                home_motivation_signal="eliminated_or_rotation",
                home_motivation_evidence="already mathematically eliminated from play-off contention",
                away_motivation_level="normal",
                away_motivation_signal="none_or_hype_only",
                away_motivation_evidence="",
            )
        ]
    )
    ev = res["evaluations"][0]
    mot = ev["contextual_motivation"]
    audit = ev["audit_trail"]

    assert audit["home_motivation_audit"]["applied_level"] == "low"
    assert audit["home_motivation_audit"]["evidence_status"] == "verified"
    assert math.isclose(mot["home_attack_modifier"], 0.96, abs_tol=1e-6)
    assert math.isclose(mot["home_defense_modifier"], 1.02, abs_tol=1e-6)
    assert math.isclose(
        ev["final_lambda_home"],
        round(audit["after_injury_lambda_home"] * 0.96, 4),
        abs_tol=1e-4,
    )
    assert math.isclose(
        ev["final_lambda_away"],
        round(audit["after_injury_lambda_away"] * 1.02, 4),
        abs_tol=1e-4,
    )


def test_match_level_motivation_cap_limits_dual_must_win_to_6_percent() -> None:
    """5. Maç bazlı tavan: İki takım da kanıtlı must_win olduğunda artış <= +%6 ve motivation_cap_applied == True."""
    # Ham çarpan: 1.045 * 1.025 = 1.071125 (+%7.11) -> tavan 1.06 (+%6.0) devreye girmeli!
    res = evaluate_matches_batch(
        [
            _base_ucl_match(
                match_name="PSV Eindhoven vs Sporting CP",
                home_team="PSV Eindhoven",
                away_team="Sporting CP",
                home_home_gf=2.11,
                home_home_ga=1.17,
                away_away_gf=1.73,
                away_away_ga=1.29,
                home_motivation_level="must_win",
                home_motivation_signal="elimination_or_relegation_cutoff",
                home_motivation_evidence="A draw will not be enough; only a victory keeps their European campaign alive",
                away_motivation_level="must_win",
                away_motivation_signal="elimination_or_relegation_cutoff",
                away_motivation_evidence="Trailing in the play-off race; only three points avoid elimination tonight",
            )
        ]
    )
    ev = res["evaluations"][0]
    audit = ev["audit_trail"]

    assert audit["home_motivation_audit"]["applied_level"] == "must_win"
    assert audit["home_motivation_audit"]["evidence_status"] == "verified"
    assert audit["away_motivation_audit"]["applied_level"] == "must_win"
    assert audit["away_motivation_audit"]["evidence_status"] == "verified"

    ratio = audit["final_total_lambda"] / audit["after_injury_total_lambda"]
    assert ratio <= 1.060001, f"Toplam motivasyon artışı +%6 tavanını aştı: ratio={ratio}"
    assert math.isclose(ratio, 1.06, abs_tol=1e-3)
    assert audit["motivation_cap_applied"] is True
    assert audit["motivation_total_lambda_delta_pct"] <= 6.0


if __name__ == "__main__":
    test_motivation_golden_dataset_schema_and_few_shot_rubric()
    test_evidence_guardrail_downgrades_unverified_or_hype_claims_to_normal()
    test_tournament_default_without_motivation_keeps_lambda_unchanged()
    test_low_motivation_with_valid_evidence_reduces_attack_x096()
    test_match_level_motivation_cap_limits_dual_must_win_to_6_percent()
    print("Tüm motivation golden dataset ve guardrail testleri başarıyla geçti!")
