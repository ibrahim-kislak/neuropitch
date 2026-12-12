# 2-3 Gol Analiz Sub-Agent Sistemi — Mimari ve Uygulama Dokümanı (V1)

## 1. Hedef ve Amaç
Bu projenin amacı, **Top 10 Avrupa ligi** ve **Süper Lig** fikstüründeki maçlar için **Toplam Gol 2 veya 3 (2-3 Gol)** senaryosunu yüksek tutarlılık ve düşük kırılma riskiyle analiz eden, **Google ADK (Agent Development Kit)** tabanlı modüler bir sub-agent sistemi kurmaktır.

### Temel Tasarım İlkeleri
1. **Sıfır LLM Matematiği (Deterministik Hesaplama):** LLM asla çarpma, bölme, üstel/faktöriyel hesabı veya olasılık toplaması yapmaz. Tüm sayısal hesaplamalar saf Python `FunctionTool` fonksiyonlarında yürütülür.
2. **V1 Kapsamında Bahis Oranı Yoktur:** İlk sürümde bahis oranı, EV veya Kelly kriteri hesaba katılmaz; sistem saf gol beklentisi ($\lambda$), Dixon-Coles 2-3 gol olasılığı, geçmiş gol bandı istikrarı ve kaos riski üzerinden değerlendirme yapar.
3. **Bilindik / Oturmuş Profil Ön Elemesi:** En az bir tarafı liginde tanınan / kadro ve form profili net olan maçlar aday havuzuna alınır; düşük profilli veya belirsiz maçlar ilk aşamada elenir.
4. **Kota Koruma:** API-Football ücretsiz plan (günlük 100 istek) ve `google_search` kotası için önce ön eleme yapılır, yalnızca seçilen aday maçlar için derin araştırma ve matematik çalıştırılır.
5. **Taktik / "Bel Kemiği" Oyuncu Yorumu:** İstatistikte doğrudan görünmeyen ama oyunun temposunu, topa sahip olma kalitesini veya savunma dengesini ayakta tutan kilit oyuncular için LLM taktik etki katsayısı üretir; bunu deterministik düzeltme tool'u uygular.
6. **`adk web` Uyumlu Modülerlik:** Sub-agent'lar `SequentialAgent` altında sıralanır, her adım çıktısını `output_key` ile state'e yazar ve `google_search` çakışmasını önlemek için izole bir sub-agent içinde tutulur.

---

## 2. Deterministik Python FunctionTool Kataloğu (Nasıl Yazılmalı?)

Tüm tool'lar `google.adk.tools.FunctionTool` ile sarmalanacak (veya ADK'nın doğrudan Python fonksiyon tipi/sözleşme kurallarına uygun, tip anotasyonlu ve `docstring`'li) deterministik fonksiyonlar olarak yazılmalıdır. Her fonksiyon JSON-serializable (`dict`) veri döndürmelidir.

### Tool 1: `build_match_lambda`
* **Amaç:** Ev sahibinin iç saha ve deplasman takımının dış saha gol/yenilen gol ortalamalarını lig ortalamalarına oranlayarak baz beklenen golleri ($\lambda_{\text{home}}, \lambda_{\text{away}}$) üretir; dinlenme gününe göre fikstür yorgunluğu/tempo notunu ekler.
* **Nasıl Yazılmalı:**
  * Sıfıra bölünme (`league_home_gf == 0`, `league_away_gf == 0`) durumunda güvenli fallback kullan.
  * Ev sahibi hücum gücü: `home_attack = home_home_gf / league_home_gf`, deplasman savunma zaafiyeti: `away_def_vuln = away_away_ga / league_home_gf` (veya lig bazlı normalizasyon sabitleriyle tutarlı oranlama).
  * Deplasman hücum gücü: `away_attack = away_away_gf / league_away_gf`, ev sahibi savunma zaafiyeti: `home_def_vuln = home_home_ga / league_away_gf`.
  * `home_rest_days` veya `away_rest_days` düşükse (örneğin `<= 3` gün) tempo düşüş bayrağı (`low_rest_flag`) üret.
* **Girdiler:**
  * `home_home_gf: float`, `home_home_ga: float`
  * `away_away_gf: float`, `away_away_ga: float`
  * `league_home_gf: float`, `league_away_gf: float`
  * `home_rest_days: int`, `away_rest_days: int`
* **Çıktı (`dict`):**
  * `base_lambda_home: float`, `base_lambda_away: float`
  * `home_rest_days: int`, `away_rest_days: int`, `fatigue_note: str`

### Tool 2: `apply_injury_adjustment`
* **Amaç:** Eksik/sakat/cezalı oyuncular için belirlenen taktik etki katsayılarını (`attack_drop` ve `defense_vuln`) baz $\lambda$ değerlerine uygular.
* **Nasıl Yazılmalı:**
  * Çift çarpım veya aşırı düşüş/artıştan kaçınmak için etki katsayılarını güvenli aralıkta sınırla (örneğin oyuncu bazlı etki `0.0` ile `0.35` arasında clamp'lensin ve toplam düzeltme makul sınırlarda kalsın; $\lambda$ asla `0.05` altına inmesin).
  * Bir takımın kilit hücumcusu eksikse kendi `lambda`'sı azalır; bir takımın kilit savunmacısı/ön liberosu ("bel kemiği") eksikse rakibin `lambda`'sı artar.
  * Her iki takım için nihai `adj_lambda_home`, `adj_lambda_away`, `total_adj_lambda` ve yapılan değişikliklerin özetini döndür.
* **Girdiler:**
  * `base_lambda_home: float`, `base_lambda_away: float`
  * `home_absences: list[dict]` (`[{"player": str, "role": str, "attack_drop": float, "defense_vuln": float}]`)
  * `away_absences: list[dict]` (`[{"player": str, "role": str, "attack_drop": float, "defense_vuln": float}]`)
* **Çıktı (`dict`):**
  * `adj_lambda_home: float`, `adj_lambda_away: float`, `total_adj_lambda: float`
  * `adjustment_summary: list[str]`

### Tool 3: `calculate_poisson_2_3_goals`
* **Amaç:** Güncellenmiş $\lambda_{\text{home}}$ ve $\lambda_{\text{away}}$ değerleriyle `0-0` ile `5-5` arası skor matrisi oluşturur, **Dixon-Coles düzeltmesi** uygular ve toplam golün `2` veya `3` olduğu skorların olasılıklarını toplar.
* **Nasıl Yazılmalı:**
  * `math.exp` ve `math.factorial` kullanarak `k = 0..5` için Poisson olasılıklarını hesapla.
  * Dixon-Coles `rho` (varsayılan `-0.08`) parametresiyle düşük skorlu hücreleri (`0-0`, `1-0`, `0-1`, `1-1`) düzelt.
  * Matristeki tüm `(h, a)` hücreleri için:
    * `h + a in (2, 3)` → `prob_2_3_goals`
    * `h + a in (0, 1)` → `prob_0_1_goals` (alt/kısır maç riski)
    * `h + a >= 4` → `prob_4_plus_goals` (kopma/üst riski)
  * En olası ilk 3-5 skoru (`most_likely_scores`) olasılıklarıyla birlikte sırala.
* **Girdiler:**
  * `adj_lambda_home: float`, `adj_lambda_away: float`, `rho: float = -0.08`
* **Çıktı (`dict`):**
  * `prob_2_3_goals: float`, `prob_0_1_goals: float`, `prob_4_plus_goals: float`
  * `most_likely_scores: list[dict]`

### Tool 4: `analyze_goal_band_consistency`
* **Amaç:** İki takımın son maçlarındaki (örneğin son 10–15 maç) toplam gol sayılarına bakarak `0-1`, `2-3` ve `4+` gol bantlarının gerçekleşme oranını ve gol sayılarının **standart sapmasını ($\sigma$)** hesaplar.
* **Nasıl Yazılmalı:**
  * Her takımın son maç toplam gol listesi (`home_recent_total_goals`, `away_recent_total_goals`) üzerinden `0-1`, `2-3`, `4+` oranlarını bul.
  * Popülasyon veya örneklem standart sapmasını (`statistics.stdev`) hesapla; düşük $\sigma$ ve yüksek `2-3 gol` oranı daha istikrarlı bandı gösterir.
  * İki takımın istikrarını birleştiren `stability_score` (`0-100`) üret.
* **Girdiler:**
  * `home_recent_total_goals: list[int]`, `away_recent_total_goals: list[int]`
* **Çıktı (`dict`):**
  * `home_2_3_rate: float`, `away_2_3_rate: float`, `combined_2_3_rate: float`
  * `prob_0_1_hist: float`, `prob_4_plus_hist: float`
  * `home_goal_std: float`, `away_goal_std: float`, `stability_score: float`

### Tool 5: `evaluate_chaos_risk`
* **Amaç:** Takımların ve maç hakeminin kart/disiplin eğiliminden erken kırmızı kart veya oyunun kopma riskini `0–100` arası bir kaos skoru olarak hesaplar.
* **Nasıl Yazılmalı:**
  * Ev sahibi ve deplasman takımlarının maç başı sarı/kırmızı kart ortalamaları ile hakemin maç başı kart ortalamasını ağırlıklı birleştirerek `0–100` arası `chaos_score` üret.
  * `risk_level` (`"Low"`, `"Medium"`, `"High"`) ve kısa `chaos_warning` metni döndür.
* **Girdiler:**
  * `home_yellow_avg: float`, `home_red_avg: float`
  * `away_yellow_avg: float`, `away_red_avg: float`
  * `referee_card_avg: float`
* **Çıktı (`dict`):**
  * `chaos_score: float`, `risk_level: str`, `chaos_warning: str`

---

## 3. Google ADK `SequentialAgent` Mimarisi

Kök ajan (`root_agent`) bir `SequentialAgent` olmalıdır. Her alt ajan kendi işini yapar ve çıktısını `output_key` aracılığıyla paylaşılan state'e aktarır.

```text
root_agent (SequentialAgent)
 ├── 1. fixture_agent         -> output_key: "candidate_fixtures"
 ├── 2. research_agent        -> output_key: "match_research_notes"
 ├── 3. quant_analyst_agent   -> output_key: "math_evaluations"
 └── 4. lead_synthesizer_agent -> output_key: "final_2_3_goal_report"

 Sub-Agent Detayları

    fixture_agent (Hızlı/Flash Model + API-Football Tool'ları):

        Tarih aralığı ve hedef liglere (Top 10 Avrupa + Süper Lig) göre fikstürü ve puan durumu/gol ortalamalarını çeker.

        Her takımın haftalık maç sayısını / dinlenme gününü kontrol eder.

        "En az bir tarafı bilindik / oturmuş profilde olan" aday maçları seçer ve son maç gol dizilerini derler.

    research_agent (Hızlı/Flash Model + İzole google_search Tool'u):

        google_search diğer özel tool'larla karıştırılmadan burada izole çalıştırılır.

        Yalnızca candidate_fixtures içindeki aday maçlar için güncel sakat/cezalı durumlarını, muhtemel kadroları, kritik eksiklerin taktik/oyun içi önemini ("bel kemiği" oyuncular dahil) ve hakem/maç önü notlarını araştırır.

    quant_analyst_agent (Flash veya Pro Model + 5 Deterministik FunctionTool):

        candidate_fixtures ve match_research_notes verilerini okur.

        Eksik oyunculara attack_drop ve defense_vuln katsayılarını atar.

        Her aday maç için sırayla build_match_lambda → apply_injury_adjustment → calculate_poisson_2_3_goals → analyze_goal_band_consistency → evaluate_chaos_risk tool'larını çağırır.

        Kendi kafasından oran veya olasılık uydurmaz; tool çıktılarını aynen raporlar.

    lead_synthesizer_agent (En Güçlü Model):

        Tüm önceki state verilerini (candidate_fixtures, match_research_notes, math_evaluations) sentezler.

        2-3 Gol olasılığı, tarihsel band tutarlılığı, düşük/orta kopma riski ve maç dinamiklerine göre en güçlü adayları sıralar; yüksek kaos veya kırılma riski taşıyan maçları net uyarıyla ayırır.

4. Antigravity'de Sırayla Gireceğimiz Prompt Planı (Adım Adım)

Kodlamayı tek seferde karıştırmamak için Antigravity'ye şu sırayla ilerleyeceğiz:

    Adım 1 — Doküman & Proje Klasör Yapısı: Bu dokümanı baz alarak temiz bir ADK proje klasörü (app/ veya goal_2_3_agent/) ve modül düzeni (agent.py, tools.py, prompts.py, .env.example) oluşturmasını isteyeceğiz.

    Adım 2 — 5 Deterministik Matematik Tool'unun Yazılması ve Testi: tools.py içinde build_match_lambda, apply_injury_adjustment, calculate_poisson_2_3_goals (Dixon-Coles), analyze_goal_band_consistency ve evaluate_chaos_risk fonksiyonlarını yazdırıp birim testleriyle (pytest veya hızlı test scripti) matematik doğruluğunu teyit edeceğiz.

    Adım 3 — API-Football Entegrasyonu (fixture_agent Tool'ları): Fikstür, puan durumu iç/dış gol ortalamaları, son maç golleri ve kotayı koruyan önbellek/filtre mantığını bağlayacağız.

    Adım 4 — SequentialAgent Pipeline'ının Kurulması (agent.py & prompts.py): fixture_agent → research_agent → quant_analyst_agent → lead_synthesizer_agent zincirini output_key bağlantılarıyla kurup adk web üzerinde uçtan uca test edeceğiz.

    Adım 5 — Çıktı Formatı ve İnce Ayar: Skor kartı/rapor formatını netleştirip eşik değerleri (örneğin prob_2_3_goals ve chaos_score filtreleri) kendi gözlemlerine göre ayarlayacağız.