"""Deterministik 2-3 gol analiz tool'ları için birim testleri."""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

from goal_2_3_agent import tools as tools_module
from goal_2_3_agent.tools import (
    analyze_goal_band_consistency,
    apply_injury_adjustment,
    build_2_3_goal_coupons,
    build_match_lambda,
    calculate_poisson_2_3_goals,
    calculate_rest_days,
    compute_team_goal_averages,
    evaluate_chaos_risk,
    evaluate_contextual_motivation,
    evaluate_matches_batch,
    parse_recent_match_scores,
    query_tactical_rag,
)


def test_build_match_lambda_normal_and_fatigue() -> None:
    res = build_match_lambda(
        home_home_gf=1.8,
        home_home_ga=0.9,
        away_away_gf=1.2,
        away_away_ga=1.5,
        league_home_gf=1.5,
        league_away_gf=1.2,
        home_rest_days=9,
        away_rest_days=2,
    )
    # home_attack = 1.8/1.5 = 1.2, away_def_vuln = 1.5/1.5 = 1.0 -> 1.2 * 1.0 * 1.5 = 1.8
    assert math.isclose(res["base_lambda_home"], 1.8, rel_tol=1e-4)
    # away_attack = 1.2/1.2 = 1.0, home_def_vuln = 0.9/1.2 = 0.75 -> 1.0 * 0.75 * 1.2 = 0.9
    assert math.isclose(res["base_lambda_away"], 0.9, rel_tol=1e-4)
    # Dinlenme çarpanı geçici olarak devre dışı (her rest_days değerinde sabit 1.0)
    assert res["home_rest_modifier"] == 1.0
    assert res["away_rest_modifier"] == 1.0
    assert res["rest_modifier_status"] == "disabled_neutral_1.0"
    assert res["low_rest_flag"] is False


def test_build_match_lambda_zero_league_fallback() -> None:
    res = build_match_lambda(
        home_home_gf=1.5,
        home_home_ga=1.0,
        away_away_gf=1.0,
        away_away_ga=1.5,
        league_home_gf=0.0,
        league_away_gf=0.0,
        home_rest_days=5,
        away_rest_days=5,
    )
    assert res["base_lambda_home"] > 0.05
    assert res["base_lambda_away"] > 0.05
    assert res["low_rest_flag"] is False


def test_apply_injury_adjustment_and_clamping() -> None:
    res = apply_injury_adjustment(
        base_lambda_home=1.6,
        base_lambda_away=1.0,
        home_absences=[
            # 0.90 gibi aşırı değer tek oyuncu tavanı 0.18'e clamp'lenmeli
            {"player": "Star Striker", "role": "Forvet", "attack_drop": 0.90, "defense_vuln": 0.0},
            {"player": "Anchor DM", "role": "Ön Libero", "attack_drop": 0.05, "defense_vuln": 0.20},
        ],
        away_absences=[
            {"player": "Center Back", "role": "Stoper", "attack_drop": 0.0, "defense_vuln": 0.15},
        ],
    )
    # Azalan verim doygunluğu: raw_home_atk = 0.18 + 0.05 = 0.23 -> 0.30 * (1 - exp(-0.23/0.30))
    eff_home_atk = 0.30 * (1.0 - math.exp(-0.23 / 0.30))
    # raw_away_def = 0.15 -> 0.25 * (1 - exp(-0.15/0.25))
    eff_away_def = 0.25 * (1.0 - math.exp(-0.15 / 0.25))
    # raw_home_def = 0.15 (0.20 -> 0.15 clamp) -> 0.25 * (1 - exp(-0.15/0.25))
    eff_home_def = 0.25 * (1.0 - math.exp(-0.15 / 0.25))

    expected_home = 1.6 * (1.0 - eff_home_atk) * (1.0 + eff_away_def)
    expected_away = 1.0 * 1.0 * (1.0 + eff_home_def)
    assert math.isclose(res["adj_lambda_home"], expected_home, abs_tol=1e-3)
    assert math.isclose(res["adj_lambda_away"], expected_away, abs_tol=1e-3)
    assert math.isclose(res["total_adj_lambda"], expected_home + expected_away, abs_tol=1e-3)
    assert "NET UYGULANAN TAKIM ÇARPANLARI" in res["adjustment_summary"][-1]

    # 8 oyunculu ekstrem sakatlık krizinde bile asla -%130 veya +%60 patlaması olmamalı!
    crisis = apply_injury_adjustment(
        base_lambda_home=1.8,
        base_lambda_away=1.5,
        home_absences=[{"player": f"P{i}", "role": "CB", "attack_drop": 0.25, "defense_vuln": 0.25} for i in range(8)],
        away_absences=[],
    )
    assert crisis["net_multipliers"]["home_attack_change_pct"] >= -30.0
    assert crisis["net_multipliers"]["home_defense_vuln_pct"] <= 25.0
    assert crisis["adj_lambda_away"] <= 1.5 * 1.25 + 1e-4


def test_away_absences_auto_hydrated_from_transfermarkt_cache() -> None:
    from goal_2_3_agent import transfermarkt as tm

    tm.clear_transfermarkt_cache()
    tm._register_verified_team_absences(
        "Feyenoord Rotterdam",
        "Feyenoord Rotterdam",
        [
            {"player": "Gernot Trauner", "position": "Centre-Back", "category": "Injury", "games_missed": "2"},
            {"player": "Thomas Beelen", "position": "Centre-Back", "category": "Injury", "games_missed": "1"},
            {"player": "Jordan Lotomba", "position": "Right-Back", "category": "Injury", "games_missed": "3"},
        ],
    )
    # LLM deplasman sakatlıklarını boş [] bırakmış gibi simüle et
    res = evaluate_matches_batch(
        [
            {
                "match_name": "Viking FK vs Feyenoord Rotterdam",
                "home_team": "Viking FK",
                "away_team": "Feyenoord Rotterdam",
                "league_name": "Champions League",
                "home_home_gf": 1.6,
                "home_home_ga": 1.3,
                "away_away_gf": 1.5,
                "away_away_ga": 1.2,
                "home_recent_total_goals": [2, 3, 2, 4, 2],
                "away_recent_total_goals": [3, 2, 3, 1, 2],
                "home_absences": [],
                "away_absences": [],  # LLM unuttu!
            }
        ]
    )
    ev = res["evaluations"][0]
    assert ev["audit_trail"]["away_absences_count"] == 3
    assert ev["audit_trail"]["net_injury_multipliers"]["away_defense_vuln_pct"] > 10.0
    # Feyenoord savunma eksikleri Viking'in beklenen golünü artırmış olmalı
    assert ev["audit_trail"]["after_injury_lambda_home"] > ev["audit_trail"]["base_lambda_home"]
    tm.clear_transfermarkt_cache()


def test_calculate_poisson_2_3_goals_dixon_coles() -> None:
    res = calculate_poisson_2_3_goals(adj_lambda_home=1.45, adj_lambda_away=1.05, rho=-0.08)
    total_prob = res["prob_0_1_goals"] + res["prob_2_3_goals"] + res["prob_4_plus_goals"]
    assert math.isclose(total_prob, 1.0, abs_tol=1e-3)
    # Toplam lambda = 2.5 civarında 2-3 gol olasılığı genelde ~0.48-0.55 bandındadır
    assert 0.45 <= res["prob_2_3_goals"] <= 0.60
    assert len(res["most_likely_scores"]) == 5
    probs = [item["probability"] for item in res["most_likely_scores"]]
    assert probs == sorted(probs, reverse=True)

    # Dixon-Coles rho=-0.08, rho=0.0'a göre 0-0 ve 1-1 olasılıklarını artırmalı
    res_no_dc = calculate_poisson_2_3_goals(adj_lambda_home=1.45, adj_lambda_away=1.05, rho=0.0)
    assert res["prob_2_3_goals"] != res_no_dc["prob_2_3_goals"]


def test_analyze_goal_band_consistency() -> None:
    # İstikrarlı 2-3 gol profili
    stable = analyze_goal_band_consistency(
        home_recent_total_goals=[2, 3, 2, 2, 3, 2, 3, 1, 2, 3],
        away_recent_total_goals=[2, 2, 3, 3, 2, 2, 3, 2, 4, 2],
    )
    assert math.isclose(stable["home_2_3_rate"], 0.9, abs_tol=1e-4)
    assert math.isclose(stable["away_2_3_rate"], 0.9, abs_tol=1e-4)
    assert math.isclose(stable["combined_2_3_rate"], 0.9, abs_tol=1e-4)
    assert math.isclose(
        stable["prob_0_1_hist"] + stable["combined_2_3_rate"] + stable["prob_4_plus_hist"],
        1.0,
        abs_tol=1e-3,
    )
    assert stable["stability_score"] >= 80.0

    # Dağınık / yüksek varyanslı profil
    volatile = analyze_goal_band_consistency(
        home_recent_total_goals=[0, 5, 1, 6, 0, 4, 1, 5],
        away_recent_total_goals=[0, 6, 0, 5, 1, 4, 0, 5],
    )
    assert volatile["combined_2_3_rate"] == 0.0
    assert volatile["stability_score"] < stable["stability_score"]


def test_evaluate_chaos_risk_levels() -> None:
    low = evaluate_chaos_risk(
        home_yellow_avg=1.4,
        home_red_avg=0.04,
        away_yellow_avg=1.5,
        away_red_avg=0.05,
        referee_card_avg=3.1,
    )
    assert low["risk_level"] == "Low"
    assert 0.0 <= low["chaos_score"] < 40.0

    medium = evaluate_chaos_risk(
        home_yellow_avg=2.2,
        home_red_avg=0.12,
        away_yellow_avg=2.3,
        away_red_avg=0.10,
        referee_card_avg=4.6,
    )
    assert medium["risk_level"] == "Medium"
    assert 40.0 <= medium["chaos_score"] < 68.0

    high = evaluate_chaos_risk(
        home_yellow_avg=3.1,
        home_red_avg=0.25,
        away_yellow_avg=2.9,
        away_red_avg=0.20,
        referee_card_avg=6.2,
    )
    assert high["risk_level"] == "High"
    assert 68.0 <= high["chaos_score"] <= 100.0


def test_compute_team_goal_averages_and_league_ref() -> None:
    res = compute_team_goal_averages(
        home_played=6,
        home_gf_total=12,
        home_ga_total=6,
        away_played=5,
        away_gf_total=5,
        away_ga_total=10,
        league_name="Premier League",
    )
    assert math.isclose(res["home_home_gf"], 2.0, abs_tol=1e-4)
    assert math.isclose(res["home_home_ga"], 1.0, abs_tol=1e-4)
    assert math.isclose(res["away_away_gf"], 1.0, abs_tol=1e-4)
    assert math.isclose(res["away_away_ga"], 2.0, abs_tol=1e-4)
    assert math.isclose(res["league_home_gf"], 1.62, abs_tol=1e-4)
    assert res["league_reference_used"] == "premier league"

    # 0 oynanan maç güvenli fallback testi
    zero = compute_team_goal_averages(0, 0, 0, 0, 0, 0, league_name="Süper Lig")
    assert math.isclose(zero["home_home_gf"], 1.56, abs_tol=1e-4)
    assert math.isclose(zero["away_away_gf"], 1.22, abs_tol=1e-4)


def test_parse_recent_match_scores() -> None:
    res = parse_recent_match_scores(
        home_scores=["2-1", "1:1", "3 - 0 (FT)", "0–2", "invalid"],
        away_scores=["1-0", "2-2", "1—1"],
    )
    assert res["home_recent_total_goals"] == [3, 2, 3, 2]
    assert res["away_recent_total_goals"] == [1, 4, 2]
    assert res["home_parsed_count"] == 4
    assert res["away_parsed_count"] == 3
    assert res["unparsed_entries"] == ["invalid"]


def test_calculate_rest_days() -> None:
    res = calculate_rest_days(
        home_last_match_date="2026-11-25",
        away_last_match_date="2026-11-21",
        upcoming_match_date="2026-11-28",
    )
    assert res["home_rest_days"] == 3
    assert res["away_rest_days"] == 7
    assert res["warnings"] == []

    fallback = calculate_rest_days("", "bad-date", "2026-11-28")
    assert fallback["home_rest_days"] == 5
    assert fallback["away_rest_days"] == 5
    assert len(fallback["warnings"]) == 2


def test_evaluate_matches_batch_supports_both_api_and_web_fallback() -> None:
    res = evaluate_matches_batch(
        [
            {
                "match_name": "Arsenal vs Chelsea",
                "league_name": "Premier League",
                "home_home_gf": 1.8,
                "home_home_ga": 0.9,
                "away_away_gf": 1.2,
                "away_away_ga": 1.4,
                "league_home_gf": 1.6,
                "league_away_gf": 1.3,
                "home_rest_days": 5,
                "away_rest_days": 3,
                "home_recent_total_goals": [2, 3, 2, 2, 3],
                "away_recent_total_goals": [2, 2, 3, 1, 2],
                "home_absences": [
                    {"player": "DM", "role": "Ön Libero", "attack_drop": 0.05, "defense_vuln": 0.15}
                ],
                "away_absences": [],
                "home_yellow_avg": 1.8,
                "home_red_avg": 0.05,
                "away_yellow_avg": 2.1,
                "away_red_avg": 0.10,
                "referee_card_avg": 4.2,
            },
            {
                "match_name": "Galatasaray vs Besiktas",
                "league_name": "Süper Lig",
                "home_played": 6,
                "home_gf_total": 12,
                "home_ga_total": 6,
                "away_played": 6,
                "away_gf_total": 8,
                "away_ga_total": 9,
                "home_last_match_date": "2026-11-22",
                "away_last_match_date": "2026-11-23",
                "upcoming_match_date": "2026-11-26",
                "home_scores": ["2-1", "1-1", "2-0", "3-0"],
                "away_scores": ["1-1", "2-1", "0-2", "2-1"],
                "home_absences": [],
                "away_absences": [],
                "home_yellow_avg": 2.8,
                "home_red_avg": 0.20,
                "away_yellow_avg": 3.0,
                "away_red_avg": 0.22,
                "referee_card_avg": 5.8,
            },
        ]
    )
    assert res["status"] == "ok"
    assert res["evaluated_count"] == 2
    first, second = res["evaluations"]
    assert 0.35 <= first["poisson_2_3_goals"]["prob_2_3_goals"] <= 0.65
    assert first["rest_modifier"] == {"home": 1.0, "away": 1.0, "status": "disabled_neutral_1.0"}
    assert first["base_lambda"]["low_rest_flag"] is False
    assert second["goal_band_consistency"]["combined_2_3_rate"] == 1.0
    assert second["chaos_risk"]["risk_level"] == "High"


def test_evaluate_contextual_motivation_bypass_and_active() -> None:
    # 1. Standart ara hafta lig maçı (ör. Serie A 12. hafta) -> erken çıkış / nötr 1.0
    bypassed = evaluate_contextual_motivation(
        match_format="league",
        is_critical_week=False,
        home_motivation_level="must_win",
        away_motivation_level="rotated",
        context_note="Serie A 12. hafta — görmezden gelinmeli",
    )
    assert bypassed["status"] == "standard_league_match_bypassed"
    assert bypassed["attack_modifier"] == 1.0
    assert bypassed["defense_modifier"] == 1.0
    assert bypassed["home_attack_modifier"] == 1.0
    assert bypassed["away_defense_modifier"] == 1.0

    # 2. Şampiyonlar Ligi / Avrupa Ligi (tournament) -> aktif motivasyon düzeltmesi
    ucl = evaluate_contextual_motivation(
        match_format="tournament",
        is_critical_week=False,
        home_motivation_level="must_win",
        away_motivation_level="draw_enough",
        context_note="UCL grup son maçı",
    )
    assert ucl["status"] == "applied_tournament_context"
    assert ucl["home_attack_modifier"] > 1.0
    assert ucl["away_attack_modifier"] < 1.0

    # 3. Standart ligin son 3 haftası (is_critical_week=True) -> aktif motivasyon düzeltmesi
    final_weeks = evaluate_contextual_motivation(
        match_format="league",
        is_critical_week=True,
        home_motivation_level="must_win",
        away_motivation_level="low",
    )
    assert final_weeks["status"] == "applied_critical_week_context"
    assert final_weeks["home_attack_modifier"] > 1.0
    assert final_weeks["away_attack_modifier"] < 1.0


def test_anti_hallucination_guard_and_player_name_alias() -> None:
    # 1. Doğrulanmış gol verisi olmayan maç uydurma Poisson üretmemeli
    missing = evaluate_matches_batch([{"match_name": "Unknown vs Team", "league_name": "Premier League"}])
    assert missing["evaluations"][0]["status"] == "insufficient_data"

    # 2. player_name anahtarı da player gibi tanınmalı
    adj = apply_injury_adjustment(
        base_lambda_home=1.5,
        base_lambda_away=1.0,
        home_absences=[{"player_name": "Lucas Torreira", "role": "Ön Libero", "attack_drop": 0.05, "defense_vuln": 0.15}],
        away_absences=[],
    )
    assert "Lucas Torreira" in adj["adjustment_summary"][0]


def test_build_2_3_goal_coupons_diversity_overlap_and_probability() -> None:
    def _mock_eval(
        name: str,
        p23: float,
        p01: float,
        p4p: float,
        stab: float,
        chaos: float,
        risk: str = "Low",
    ) -> dict:
        return {
            "match_name": name,
            "league_name": "Premier League",
            "status": "ok",
            "final_total_lambda": 2.45,
            "poisson_2_3_goals": {
                "prob_2_3_goals": p23,
                "prob_0_1_goals": p01,
                "prob_4_plus_goals": p4p,
            },
            "goal_band_consistency": {"stability_score": stab},
            "chaos_risk": {"chaos_score": chaos, "risk_level": risk},
        }

    # 8 uygun maç + 2 reddedilmesi gereken maç (biri 4+ kopma riski, biri High kaos)
    evals = [
        _mock_eval("Match A", 0.50, 0.25, 0.25, 78.0, 30.0),
        _mock_eval("Match B", 0.49, 0.28, 0.23, 70.0, 32.0),
        _mock_eval("Match C", 0.48, 0.27, 0.25, 88.0, 28.0),
        _mock_eval("Match D", 0.47, 0.30, 0.23, 85.0, 35.0),
        _mock_eval("Match E", 0.47, 0.29, 0.24, 65.0, 40.0, "Medium"),
        _mock_eval("Match F", 0.46, 0.32, 0.22, 74.0, 38.0),
        _mock_eval("Match G", 0.46, 0.26, 0.28, 68.0, 42.0, "Medium"),
        _mock_eval("Match H", 0.45, 0.33, 0.22, 72.0, 36.0),
        _mock_eval("Wild 4+ Match", 0.33, 0.08, 0.59, 55.0, 45.0, "Medium"),
        _mock_eval("High Chaos Derby", 0.48, 0.26, 0.26, 75.0, 82.0, "High"),
    ]

    # 1. Saf 2-3 Gol modu (include_alternative_markets=False, 3 kupon)
    bundle = build_2_3_goal_coupons(evals, num_coupons=3, include_alternative_markets=False)
    assert bundle["status"] == "ok"
    assert bundle["eligible_match_count"] == 8
    assert len(bundle["rejected_matches"]) == 2
    assert bundle["coupons_generated"] == 3

    coupons = bundle["coupons"]
    coupon_sets = [frozenset(m["match_name"] for m in c["matches"]) for c in coupons]

    # Her kupon 2-4 maç olmalı, hiçbir kupon aynı olmamalı ve ikili çakışma <= 1 olmalı
    for c in coupons:
        assert 2 <= c["leg_count"] <= 4
        expected_prob = math.prod(m["selected_market_prob"] for m in c["matches"])
        assert math.isclose(c["combined_hit_probability"], expected_prob, abs_tol=1e-4)
        assert math.isclose(c["combined_hit_percentage"], expected_prob * 100.0, abs_tol=0.05)
        assert all(m["selected_market"] == "2-3 Gol" for m in c["matches"])
        assert "Wild 4+ Match" not in {m["match_name"] for m in c["matches"]}
        assert "High Chaos Derby" not in {m["match_name"] for m in c["matches"]}

    for i in range(len(coupon_sets)):
        for j in range(i + 1, len(coupon_sets)):
            assert coupon_sets[i] != coupon_sets[j]
            assert len(coupon_sets[i] & coupon_sets[j]) <= 1

    # Az maçlı senaryo (tam 3 uygun maç -> 3 adet 2'li kupon, max 1 ortak maç)
    small = build_2_3_goal_coupons(evals[:3])
    assert small["coupons_generated"] == 3
    assert all(c["leg_count"] == 2 for c in small["coupons"])
    assert all(ov["shared_count"] <= 1 for ov in small["pairwise_overlaps"])

    # 2. Varsayılan Çoklu-Market Modu (2-3 Gol + 2.5 Üst + 2.5 Alt -> 4 kupon)
    multi_evals = [
        _mock_eval("Juve - Udinese", 0.48, 0.34, 0.18, 72.0, 40.0),
        _mock_eval("Lazio - Atalanta", 0.47, 0.23, 0.30, 68.0, 44.0),
        _mock_eval("Athletic - Real", 0.46, 0.25, 0.29, 64.0, 42.0),
        {
            **_mock_eval("Chelsea - Palace", 0.28, 0.05, 0.67, 40.0, 45.0, "Medium"),
            "poisson_2_3_goals": {
                "prob_2_3_goals": 0.28,
                "prob_0_1_goals": 0.05,
                "prob_4_plus_goals": 0.67,
                "prob_over_2_5": 0.84,
                "prob_under_2_5": 0.16,
            },
        },
        {
            **_mock_eval("Barca - Atletico", 0.34, 0.08, 0.58, 45.0, 48.0, "Medium"),
            "poisson_2_3_goals": {
                "prob_2_3_goals": 0.34,
                "prob_0_1_goals": 0.08,
                "prob_4_plus_goals": 0.58,
                "prob_over_2_5": 0.78,
                "prob_under_2_5": 0.22,
            },
        },
        {
            **_mock_eval("Bayern - Dortmund", 0.36, 0.10, 0.54, 50.0, 46.0, "Medium"),
            "poisson_2_3_goals": {
                "prob_2_3_goals": 0.36,
                "prob_0_1_goals": 0.10,
                "prob_4_plus_goals": 0.54,
                "prob_over_2_5": 0.74,
                "prob_under_2_5": 0.26,
            },
        },
        {
            **_mock_eval("Villa - Everton", 0.40, 0.52, 0.08, 52.0, 38.0, "Low"),
            "poisson_2_3_goals": {
                "prob_2_3_goals": 0.40,
                "prob_0_1_goals": 0.52,
                "prob_4_plus_goals": 0.08,
                "prob_over_2_5": 0.22,
                "prob_under_2_5": 0.78,
            },
        },
        {
            **_mock_eval("Brentford - Arsenal", 0.42, 0.48, 0.10, 54.0, 41.0, "Medium"),
            "poisson_2_3_goals": {
                "prob_2_3_goals": 0.42,
                "prob_0_1_goals": 0.48,
                "prob_4_plus_goals": 0.10,
                "prob_over_2_5": 0.25,
                "prob_under_2_5": 0.75,
            },
        },
        {
            # Yüksek kaoslu 2.5 Üst maçı ASLA kupona girmemeli!
            **_mock_eval("Crazy Derby Over", 0.30, 0.07, 0.63, 40.0, 81.0, "High"),
            "poisson_2_3_goals": {
                "prob_2_3_goals": 0.30,
                "prob_0_1_goals": 0.07,
                "prob_4_plus_goals": 0.63,
                "prob_over_2_5": 0.82,
                "prob_under_2_5": 0.18,
            },
        },
    ]

    multi_bundle = build_2_3_goal_coupons(multi_evals)
    assert multi_bundle["status"] == "ok"
    assert multi_bundle["coupons_generated"] == 4
    assert multi_bundle["eligible_match_count"] == 8
    assert multi_bundle["markets_summary"] == {"2-3 Gol": 3, "2.5 Üst": 3, "2.5 Alt": 2}
    assert len(multi_bundle["rejected_matches"]) == 1
    assert multi_bundle["rejected_matches"][0]["match_name"] == "Crazy Derby Over"

    multi_sets = [frozenset(m["match_name"] for m in c["matches"]) for c in multi_bundle["coupons"]]
    all_markets_used = set()
    for c in multi_bundle["coupons"]:
        assert 2 <= c["leg_count"] <= 4
        expected_p = math.prod(m["selected_market_prob"] for m in c["matches"])
        assert math.isclose(c["combined_hit_probability"], expected_p, abs_tol=1e-4)
        assert "Crazy Derby Over" not in {m["match_name"] for m in c["matches"]}
        all_markets_used.update(m["selected_market"] for m in c["matches"])

    # Tüm 3 market (2-3 Gol, 2.5 Üst, 2.5 Alt) kuponlara dağılmış olmalı
    assert all_markets_used == {"2-3 Gol", "2.5 Üst", "2.5 Alt"}
    # Kupon 2 saf 2-3 Gol odaklı, Kupon 3 Alt/Üst odaklı olmalı
    assert all(m["selected_market"] == "2-3 Gol" for m in multi_bundle["coupons"][1]["matches"])
    assert all(m["selected_market"] in {"2.5 Üst", "2.5 Alt"} for m in multi_bundle["coupons"][2]["matches"])
    # Her kupon çiftinde maksimum 1 ortak maç
    for i in range(len(multi_sets)):
        for j in range(i + 1, len(multi_sets)):
            assert multi_sets[i] != multi_sets[j]
            assert len(multi_sets[i] & multi_sets[j]) <= 1


def test_alternative_market_labeling_over_under_2_5() -> None:
    # 1. Poisson 2.5 Üst + 2.5 Alt toplamı 1.0 olmalı
    poi = calculate_poisson_2_3_goals(adj_lambda_home=1.9, adj_lambda_away=1.6)
    assert math.isclose(poi["prob_over_2_5"] + poi["prob_under_2_5"], 1.0, abs_tol=1e-3)

    # 2. evaluate_matches_batch: 4+ > %36 -> Alternatif: 2.5 Üst, 0-1 > %42 -> Alternatif: 2.5 Alt, High Kaos -> Elendi
    res = evaluate_matches_batch(
        [
            {
                # Yüksek gollü maç (4+ > %36) -> Alternatif: 2.5 Üst
                "match_name": "High Scoring Match",
                "league_name": "Premier League",
                "home_home_gf": 2.4,
                "home_home_ga": 2.0,
                "away_away_gf": 1.8,
                "away_away_ga": 2.2,
                "league_home_gf": 1.6,
                "league_away_gf": 1.3,
                "home_rest_days": 5,
                "away_rest_days": 5,
                "home_recent_total_goals": [4, 5, 4, 3, 5],
                "away_recent_total_goals": [4, 4, 3, 5, 4],
                "home_yellow_avg": 1.8,
                "home_red_avg": 0.05,
                "away_yellow_avg": 1.8,
                "away_red_avg": 0.05,
                "referee_card_avg": 3.8,
            },
            {
                # Kısır maç (0-1 > %42) -> Alternatif: 2.5 Alt
                "match_name": "Low Scoring Match",
                "league_name": "Serie A",
                "home_home_gf": 0.7,
                "home_home_ga": 0.6,
                "away_away_gf": 0.5,
                "away_away_ga": 0.7,
                "league_home_gf": 1.46,
                "league_away_gf": 1.18,
                "home_rest_days": 6,
                "away_rest_days": 6,
                "home_recent_total_goals": [0, 1, 1, 0, 2],
                "away_recent_total_goals": [1, 0, 1, 1, 0],
                "home_yellow_avg": 1.6,
                "home_red_avg": 0.04,
                "away_yellow_avg": 1.7,
                "away_red_avg": 0.04,
                "referee_card_avg": 3.5,
            },
            {
                # Dengeli 2-3 gol ama High kaos -> Elendi
                "match_name": "High Chaos Balanced",
                "league_name": "Süper Lig",
                "home_home_gf": 1.4,
                "home_home_ga": 1.1,
                "away_away_gf": 1.1,
                "away_away_ga": 1.4,
                "league_home_gf": 1.56,
                "league_away_gf": 1.22,
                "home_rest_days": 6,
                "away_rest_days": 6,
                "home_recent_total_goals": [2, 3, 2, 2, 3],
                "away_recent_total_goals": [2, 2, 3, 2, 3],
                "home_yellow_avg": 3.2,
                "home_red_avg": 0.25,
                "away_yellow_avg": 3.1,
                "away_red_avg": 0.22,
                "referee_card_avg": 6.2,
            },
        ]
    )
    evals = {ev["match_name"]: ev for ev in res["evaluations"]}
    assert evals["High Scoring Match"]["recommendation_label"] == "Alternatif: 2.5 Üst"
    assert evals["High Scoring Match"]["alternative_market"] == "2.5 Üst"
    assert evals["High Scoring Match"]["eligible_for_2_3_coupon"] is False

    assert evals["Low Scoring Match"]["recommendation_label"] == "Alternatif: 2.5 Alt"
    assert evals["Low Scoring Match"]["alternative_market"] == "2.5 Alt"
    assert evals["Low Scoring Match"]["eligible_for_2_3_coupon"] is False

    assert evals["High Chaos Balanced"]["recommendation_label"] == "Elendi"
    assert evals["High Chaos Balanced"]["alternative_market"] is None

    alt_by_name = {a["match_name"]: a for a in res["coupons_bundle"]["alternative_picks"]}
    assert set(alt_by_name.keys()) == {"High Scoring Match", "Low Scoring Match"}
    assert alt_by_name["High Scoring Match"]["recommendation_label"] == "Alternatif: 2.5 Üst"
    assert alt_by_name["Low Scoring Match"]["recommendation_label"] == "Alternatif: 2.5 Alt"


def test_query_tactical_rag_toolbox_and_postgres_fallback() -> None:
    fake_embedder = MagicMock()
    fake_embedder.embed_text.return_value = [0.002] * 768
    fake_embedder.last_model_used = "gemini-embedding-001"

    # 1. Birincil yol: GenAI Toolbox (`ToolboxToolset` -> `get_tactical_context`)
    with (
        patch.object(tools_module, "_get_rag_embedder", return_value=fake_embedder),
        patch.object(
            tools_module,
            "_invoke_get_tactical_context_via_toolbox",
            return_value=[
                {"chunk_type": "injuries", "content": "Torreira sarı kart cezalısı."},
                {"chunk_type": "tactics", "content": "4-2-3-1 yüksek ön alan baskısı."},
            ],
        ) as mock_tb,
    ):
        res_tb = query_tactical_rag(
            match_id=4242,
            team_name="Galatasaray",
            query_text="orta saha sakatlıkları ve taktik",
        )

    assert res_tb["status"] == "ok"
    assert res_tb["backend_used"] == "genai_toolbox"
    assert res_tb["embedding_dim"] == 768
    assert len(res_tb["chunks"]) == 2
    assert "Torreira" in res_tb["context_text"]
    assert mock_tb.call_count == 1
    assert mock_tb.call_args.kwargs["team_name"] == "galatasaray"
    assert mock_tb.call_args.kwargs["query_vector"].startswith("[")

    # 2. Yedek yol: Toolbox kapalı -> doğrudan parametrik PostgreSQL sorgusu
    with (
        patch.object(tools_module, "_get_rag_embedder", return_value=fake_embedder),
        patch.object(
            tools_module,
            "_invoke_get_tactical_context_via_toolbox",
            side_effect=ConnectionRefusedError("Toolbox 5000 kapalı"),
        ),
        patch.object(
            tools_module,
            "_query_tactical_context_direct_postgres",
            return_value=[{"chunk_type": "motivation", "content": "Şampiyonluk maçı."}],
        ) as mock_pg,
    ):
        res_pg = query_tactical_rag(
            match_id=4242,
            team_name="Galatasaray",
            query_text="maç motivasyonu",
        )

    assert res_pg["status"] == "ok"
    assert res_pg["backend_used"] == "postgres_direct_parameterized"
    assert "Şampiyonluk maçı" in res_pg["context_text"]
    assert mock_pg.call_count == 1

    # 3. İkisi de kapalıysa çökmeden `unavailable` dönmeli
    with (
        patch.object(tools_module, "_get_rag_embedder", return_value=fake_embedder),
        patch.object(
            tools_module,
            "_invoke_get_tactical_context_via_toolbox",
            side_effect=ConnectionRefusedError("Toolbox kapalı"),
        ),
        patch.object(
            tools_module,
            "_query_tactical_context_direct_postgres",
            side_effect=ConnectionRefusedError("PG 5432 kapalı"),
        ),
    ):
        res_off = query_tactical_rag(
            match_id=4242,
            team_name="Galatasaray",
            query_text="taktik",
        )
    assert res_off["status"] == "unavailable"
    assert res_off["chunks"] == []


def test_borderline_zone_warnings() -> None:
    # 1. Real Madrid örneği: 4+ = %33.75 (%32–%36 aralığı) -> 2-3 Gol Adayı + Sınır Uyarısı
    near_upper = tools_module._classify_match_recommendation(
        p23=0.4643, p01=0.1982, p4p=0.3375, chaos_score=45.0, risk_level="Medium"
    )
    assert near_upper["recommendation_label"] == "2-3 Gol Adayı"
    assert near_upper["borderline_warning"] is True
    assert near_upper["borderline_zone"] == "borderline_2_3_vs_over_2_5"

    # 2. Üst eşiği kıl payı aşan (%36–%40) -> Alternatif: 2.5 Üst + Sınır Uyarısı
    just_over = tools_module._classify_match_recommendation(
        p23=0.4500, p01=0.1800, p4p=0.3720, chaos_score=45.0, risk_level="Medium"
    )
    assert just_over["recommendation_label"] == "Alternatif: 2.5 Üst"
    assert just_over["borderline_warning"] is True
    assert just_over["borderline_zone"] == "borderline_over_2_5_vs_2_3"

    # 3. Net 2.5 Üst (%66.57) -> sınır uyarısı OLMAMALI
    clear_over = tools_module._classify_match_recommendation(
        p23=0.2800, p01=0.0543, p4p=0.6657, chaos_score=45.0, risk_level="Medium"
    )
    assert clear_over["recommendation_label"] == "Alternatif: 2.5 Üst"
    assert clear_over["borderline_warning"] is False

    # 4. Alt sınır (%38–%42) -> 2-3 Gol Adayı + Sınır Uyarısı
    near_lower = tools_module._classify_match_recommendation(
        p23=0.4600, p01=0.3950, p4p=0.1450, chaos_score=35.0, risk_level="Low"
    )
    assert near_lower["recommendation_label"] == "2-3 Gol Adayı"
    assert near_lower["borderline_warning"] is True
    assert near_lower["borderline_zone"] == "borderline_2_3_vs_under_2_5"

    # 5. Alt eşiği kıl payı aşan (%42–%46) -> Alternatif: 2.5 Alt + Sınır Uyarısı
    just_under = tools_module._classify_match_recommendation(
        p23=0.4450, p01=0.4350, p4p=0.1200, chaos_score=35.0, risk_level="Low"
    )
    assert just_under["recommendation_label"] == "Alternatif: 2.5 Alt"
    assert just_under["borderline_warning"] is True
    assert just_under["borderline_zone"] == "borderline_under_2_5_vs_2_3"

    # 6. Tam orta 2-3 Gol (%48.3, 0-1=%28, 4+=%23.7) -> sınır uyarısı OLMAMALI
    clean_2_3 = tools_module._classify_match_recommendation(
        p23=0.4830, p01=0.2800, p4p=0.2370, chaos_score=38.0, risk_level="Low"
    )
    assert clean_2_3["recommendation_label"] == "2-3 Gol Adayı"
    assert clean_2_3["borderline_warning"] is False


def test_evaluate_matches_batch_auto_hydrates_missing_recent_goals_from_cache() -> None:
    from goal_2_3_agent import api_football

    api_football.clear_api_cache()
    api_football._register_verified_match_stats(
        {
            "stats_status": "ok",
            "data_source": "api_football+espn_live",
            "canonical_match_id": 777001,
            "match_name": "Newcastle United vs Manchester United",
            "home_team": "Newcastle United",
            "away_team": "Manchester United",
            "home_home_gf": 1.6,
            "home_home_ga": 1.1,
            "away_away_gf": 1.3,
            "away_away_ga": 1.4,
            "league_home_gf": 1.53,
            "league_away_gf": 1.25,
            "home_rest_days": 7,
            "away_rest_days": 7,
            "home_recent_total_goals": [3, 1, 4, 2, 1, 2, 1, 5, 3, 5],
            "away_recent_total_goals": [3, 4, 4, 8, 2, 3, 2, 2, 2, 1],
        }
    )

    # LLM son maç gol listelerini boş/eksik göndermiş gibi simüle et
    res = evaluate_matches_batch(
        [
            {
                "match_name": "Newcastle - Man. United",
                "league_name": "Premier League",
                "home_home_gf": 1.6,
                "home_home_ga": 1.1,
                "away_away_gf": 1.3,
                "away_away_ga": 1.4,
                "league_home_gf": 1.53,
                "league_away_gf": 1.25,
                "home_recent_total_goals": [],
                "away_recent_total_goals": [],
            }
        ]
    )
    ev = res["evaluations"][0]
    assert ev["goal_band_consistency"]["stability_score"] > 40.0
    assert math.isclose(ev["goal_band_consistency"]["stability_score"], 42.75, abs_tol=0.1)
    assert "audit_trail" in ev
    assert ev["audit_trail"]["data_source"] == "api_football+espn_live"
    assert ev["audit_trail"]["home_recent_total_goals"] == [3, 1, 4, 2, 1, 2, 1, 5, 3, 5]
    assert ev["audit_trail"]["away_recent_total_goals"] == [3, 4, 4, 8, 2, 3, 2, 2, 2, 1]
    assert ev["audit_trail"]["base_total_lambda"] > 0
    assert ev["audit_trail"]["final_total_lambda"] > 0
    assert ev["audit_trail"]["decision_label"] == ev["recommendation_label"]
    api_football.clear_api_cache()


def test_injury_shadowing_negative_percentage_scaling_and_handoff_warning() -> None:
    """(a) LLM'in {player, position} veya negatif/yüzde attack_drop yollayıp TM cache'i gölgelediği senaryolar."""
    from unittest.mock import patch
    from goal_2_3_agent import transfermarkt as tm

    tm.clear_transfermarkt_cache()
    try:
        # 1. Stuttgart vs Lille "Yanik Spalt" kök neden reprodüksiyonu:
        # TM önbelleğinde 4 doğrulanmış eksik var; LLM ilk 3 oyuncuyu ağırlıksız {player, position}
        # olarak kopyalayıp sadece Yanik Spalt'ı listeden atlıyor. Eskiden ilk 3 oyuncu _player_already_listed
        # nedeniyle gölgelenip 0.0 olduğu için düşüyordu; şimdi 4'ü de eksiksiz uygulanmalı!
        tm._register_verified_team_absences(
            "VfB Stuttgart",
            "VfB Stuttgart",
            [
                {"player": "Jeff Chabot", "position": "Centre-Back", "category": "Injury", "games_missed": "2"},
                {"player": "Dan-Axel Zagadou", "position": "Centre-Back", "category": "Suspension", "games_missed": "1"},
                {"player": "Yanik Spalt", "position": "Central Midfield", "category": "Injury", "games_missed": "3"},
            ],
        )
        tm._register_verified_team_absences(
            "Lille",
            "LOSC Lille",
            [
                {"player": "Hamza Igamane", "position": "Centre-Forward", "category": "Injury", "games_missed": "2"},
            ],
        )

        res = evaluate_matches_batch(
            [
                {
                    "match_name": "VfB Stuttgart vs Lille",
                    "home_team": "VfB Stuttgart",
                    "away_team": "Lille",
                    "league_name": "UCL",
                    "home_home_gf": 1.80,
                    "home_home_ga": 1.20,
                    "away_away_gf": 1.35,
                    "away_away_ga": 1.30,
                    "home_absences": [
                        {"player": "Jeff Chabot", "position": "Centre-Back"},
                        {"player": "Dan-Axel Zagadou", "position": "Centre-Back"},
                    ],
                    "away_absences": [
                        {"player": "Hamza Igamane", "position": "Centre-Forward"},
                    ],
                }
            ]
        )
        ev = res["evaluations"][0]
        audit = ev["audit_trail"]
        assert audit["tm_verified_count"] == 4
        assert audit["applied_absences_count"] == 4
        assert audit["injury_handoff_warning"] is None
        # 2 stoper + 1 merkez orta saha savunma zaafı: raw_def = 0.09 + 0.09 + 0.04 = 0.22 -> > %12
        assert audit["net_injury_multipliers"]["home_defense_vuln_pct"] > 12.0
        # Lille santrafor eksiği: raw_atk = 0.11 -> < -%9
        assert audit["net_injury_multipliers"]["away_attack_change_pct"] < -9.0

        # 2. Negatif değer (-0.12), tam sayı yüzde (15 / -15 / "-12%") ve alternatif anahtar (attack_impact) testi:
        # 15 veya -15 doğrudan 0.18 tavanına yapışmamalı, önce /100.0 ile 0.15'e ölçeklenmeli!
        tm.clear_transfermarkt_cache()
        expected_eff_015 = 0.30 * (1.0 - math.exp(-0.15 / 0.30))
        expected_eff_018 = 0.30 * (1.0 - math.exp(-0.18 / 0.30))

        adj_pct = apply_injury_adjustment(
            base_lambda_home=1.60,
            base_lambda_away=1.20,
            home_absences=[
                {"player": "Negatif Yüzde Forvet", "role": "CF", "attack_impact": -15, "defense_impact": 0},
            ],
            away_absences=[
                {"player": "Negatif Ondalık Stoper", "role": "CB", "atk_drop": -0.02, "def_vuln": "-12%"},
            ],
        )
        assert adj_pct["applied_total_count"] == 2
        actual_home_mult = adj_pct["net_multipliers"]["home_attack_multiplier"]
        assert math.isclose(actual_home_mult, 1.0 - expected_eff_015, abs_tol=1e-4)
        assert not math.isclose(actual_home_mult, 1.0 - expected_eff_018, abs_tol=1e-3)

        expected_away_def = 0.25 * (1.0 - math.exp(-0.12 / 0.25))
        assert math.isclose(
            adj_pct["net_multipliers"]["away_defense_vuln_multiplier"],
            1.0 + expected_away_def,
            abs_tol=1e-4,
        )

        # Negatif attack_drop (-0.12) gönderildiğinde TM önbelleğini gölgelemek yerine +0.12 olarak uygulanmalı
        tm._register_verified_team_absences(
            "Borussia Dortmund",
            "Borussia Dortmund",
            [{"player": "Serhou Guirassy", "position": "Centre-Forward", "category": "Injury", "games_missed": "1"}],
        )
        res_neg = evaluate_matches_batch(
            [
                {
                    "match_name": "Borussia Dortmund vs PSV Eindhoven",
                    "home_team": "Borussia Dortmund",
                    "away_team": "PSV Eindhoven",
                    "home_home_gf": 2.0,
                    "home_home_ga": 1.1,
                    "away_away_gf": 1.5,
                    "away_away_ga": 1.2,
                    "home_absences": [
                        {"player": "Serhou Guirassy", "role": "CF", "attack_drop": -0.12, "defense_vuln": 0.0}
                    ],
                }
            ]
        )
        audit_neg = res_neg["evaluations"][0]["audit_trail"]
        assert audit_neg["tm_verified_count"] == 1
        assert audit_neg["applied_absences_count"] == 1
        assert audit_neg["injury_handoff_warning"] is None
        assert audit_neg["net_injury_multipliers"]["home_attack_change_pct"] < -9.5

        # 3. Koruma 2: tm_verified_count > 0 iken applied_absences_count == 0 kalırsa injury_handoff_warning üretilmeli
        with patch.object(
            tools_module,
            "_transfermarkt_row_to_impact",
            return_value={
                "player": "Serhou Guirassy",
                "role": "CF",
                "attack_drop": 0.0,
                "defense_vuln": 0.0,
                "source": "transfermarkt_auto_hydrated",
            },
        ):
            res_warn = evaluate_matches_batch(
                [
                    {
                        "match_name": "Borussia Dortmund vs PSV Eindhoven",
                        "home_team": "Borussia Dortmund",
                        "away_team": "PSV Eindhoven",
                        "home_home_gf": 2.0,
                        "home_home_ga": 1.1,
                        "away_away_gf": 1.5,
                        "away_away_ga": 1.2,
                        "home_absences": [],
                    }
                ]
            )
            audit_warn = res_warn["evaluations"][0]["audit_trail"]
            assert audit_warn["tm_verified_count"] == 1
            assert audit_warn["applied_absences_count"] == 0
            assert audit_warn["injury_handoff_warning"] is not None
            assert "UYARI" in audit_warn["injury_handoff_warning"]
    finally:
        tm.clear_transfermarkt_cache()


def test_tournament_auto_detection_ucl_uel_uecl_and_neutral_calibration() -> None:
    """(b) UCL/UEL/UECL deterministik turnuva tespiti ve nötr motivasyonda kalibrasyon korunumu."""
    from goal_2_3_agent import api_football

    api_football.clear_api_cache()
    try:
        # 1. data_source="espn_live (uefa.champions)" iken LLM match_format="league" geçse bile
        # deterministik olarak "tournament" zorlanmalı ve LLM motivasyon göndermediğinde (neutral)
        # çarpanlar 1.0 kalarak lambdayı aşırı şişirmemeli!
        res_ucl = evaluate_matches_batch(
            [
                {
                    "match_name": "Arsenal vs Real Madrid",
                    "home_team": "Arsenal",
                    "away_team": "Real Madrid",
                    "league_name": "Regular Season",
                    "data_source": "espn_live (uefa.champions)",
                    "match_format": "league",
                    "home_home_gf": 2.10,
                    "home_home_ga": 0.85,
                    "away_away_gf": 1.85,
                    "away_away_ga": 1.05,
                }
            ]
        )
        ev_ucl = res_ucl["evaluations"][0]
        assert ev_ucl["contextual_motivation"]["match_format"] == "tournament"
        assert ev_ucl["audit_trail"]["motivation_status"] == "applied_tournament_context"
        # Motivasyon seviyesi gönderilmediğinde ("neutral") çarpanlar tam 1.0 kalmalı, lambda şişmemeli
        assert ev_ucl["contextual_motivation"]["home_attack_modifier"] == 1.0
        assert ev_ucl["contextual_motivation"]["away_attack_modifier"] == 1.0
        assert ev_ucl["contextual_motivation"]["home_defense_modifier"] == 1.0
        assert ev_ucl["contextual_motivation"]["away_defense_modifier"] == 1.0
        assert math.isclose(
            ev_ucl["audit_trail"]["final_total_lambda"],
            ev_ucl["audit_trail"]["after_injury_total_lambda"],
            abs_tol=1e-6,
        )

        # 2. Conference League (league_id=848, "uefa.europa.conf", "uecl") + cached_stats merge testi
        api_football._register_verified_match_stats(
            {
                "stats_status": "ok",
                "canonical_match_id": 848001,
                "league_id": 848,
                "league_name": "UEFA Conference League",
                "data_source": "espn_live (uefa.europa.conf)",
                "match_name": "Chelsea vs Fiorentina",
                "home_team": "Chelsea",
                "away_team": "Fiorentina",
                "home_home_gf": 2.0,
                "home_home_ga": 1.0,
                "away_away_gf": 1.4,
                "away_away_ga": 1.2,
            }
        )
        res_uecl = evaluate_matches_batch(
            [
                {
                    # LLM league_id ve data_source'u hiç göndermemiş ve match_format="league" geçmiş
                    "canonical_match_id": 848001,
                    "match_name": "Chelsea vs Fiorentina",
                    "home_team": "Chelsea",
                    "away_team": "Fiorentina",
                    "match_format": "league",
                    "home_home_gf": 2.0,
                    "home_home_ga": 1.0,
                    "away_away_gf": 1.4,
                    "away_away_ga": 1.2,
                },
                {
                    "match_name": "Real Betis vs Legia Warszawa",
                    "league_name": "UECL",
                    "match_format": "league",
                    "home_home_gf": 1.7,
                    "home_home_ga": 1.0,
                    "away_away_gf": 1.3,
                    "away_away_ga": 1.3,
                },
                {
                    # Yanlış pozitif koruması ("Samuel" içinde "uel" harfleri geçse bile kelime sınırı korumalı)
                    "match_name": "Brentford vs Arsenal",
                    "league_name": "Premier League (Ref: Samuel Barrott)",
                    "data_source": "espn_live (eng.1)",
                    "match_format": "league",
                    "home_home_gf": 1.5,
                    "home_home_ga": 1.3,
                    "away_away_gf": 1.8,
                    "away_away_ga": 0.9,
                },
            ]
        )
        ev_cached_848, ev_uecl_acr, ev_epl = res_uecl["evaluations"]
        assert ev_cached_848["audit_trail"]["motivation_status"] == "applied_tournament_context"
        assert math.isclose(
            ev_cached_848["audit_trail"]["final_total_lambda"],
            ev_cached_848["audit_trail"]["after_injury_total_lambda"],
            abs_tol=1e-6,
        )
        assert ev_uecl_acr["audit_trail"]["motivation_status"] == "applied_tournament_context"
        assert ev_epl["audit_trail"]["motivation_status"] == "standard_league_match_bypassed"
    finally:
        api_football.clear_api_cache()


if __name__ == "__main__":
    test_build_match_lambda_normal_and_fatigue()
    test_build_match_lambda_zero_league_fallback()
    test_apply_injury_adjustment_and_clamping()
    test_away_absences_auto_hydrated_from_transfermarkt_cache()
    test_calculate_poisson_2_3_goals_dixon_coles()
    test_analyze_goal_band_consistency()
    test_evaluate_chaos_risk_levels()
    test_compute_team_goal_averages_and_league_ref()
    test_parse_recent_match_scores()
    test_calculate_rest_days()
    test_evaluate_contextual_motivation_bypass_and_active()
    test_evaluate_matches_batch_supports_both_api_and_web_fallback()
    test_anti_hallucination_guard_and_player_name_alias()
    test_build_2_3_goal_coupons_diversity_overlap_and_probability()
    test_alternative_market_labeling_over_under_2_5()
    test_query_tactical_rag_toolbox_and_postgres_fallback()
    test_borderline_zone_warnings()
    test_evaluate_matches_batch_auto_hydrates_missing_recent_goals_from_cache()
    test_injury_shadowing_negative_percentage_scaling_and_handoff_warning()
    test_tournament_auto_detection_ucl_uel_uecl_and_neutral_calibration()
    print("Tüm deterministik matematik tool testleri başarıyla geçti!")
