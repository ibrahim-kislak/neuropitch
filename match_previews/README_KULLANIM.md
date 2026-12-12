# Manuel Maç Önü RAG Klasörü (`match_previews/`)

UEFA Press Kit, maç önü haberleri, basın toplantısı notları veya kendi aldığın taktik/sakatlık metinlerini bu klasöre **`.txt`** veya **`.md`** dosyası olarak bırakman yeterli.

## Dosya Adlandırma (En Pratik Yol)
Dosya adını şu formatta kaydedersen sistem tarih ve takımları otomatik okuyup ajanla birebir aynı `canonical_match_id` değerini üretir:

```text
2026-12-10_Fenerbahce_vs_Lyon.txt
2026-12-10_Galatasaray_vs_AZ_Alkmaar.md
```

> Alternatif olarak dosya adını serbest bırakıp dosyanın en üstüne şu satırları ekleyebilirsin:
> ```text
> Tarih: 2026-12-10
> Ev: Fenerbahçe
> Deplasman: Lyon
> ```

## Nasıl Çalışır?
1. **Tam Otomatik (Sadece Dosyayı Bırak):** Bu klasöre `.txt` veya `.md` dosyasını atıp doğrudan ajanı (`adk web` veya `main.py`) çalıştırman yeterli. `research_agent` dosyayı otomatik fark eder, `query_tactical_rag` üzerinden metni `injuries` / `tactics` / `motivation` olarak anlamsal parçalara ayırıp 768 boyutlu vektörlerle semantik arama yapar (PostgreSQL `pgvector` açıksa oraya senkronlar, kapalıysa yerel vektör önbelleğinden semantik çalışır).
2. **İstersen Önceden Toplu Veritabanına Basma (CLI):**
   ```bash
   .venv/bin/python manual_rag.py              # Yeni/değişen tüm dosyaları pgvector'e yazar
   .venv/bin/python manual_rag.py --dry-run    # Sadece eşleşen maçları ve ID'leri önizler
   .venv/bin/python manual_rag.py --force      # Tüm dosyaları yeniden işler
   ```

> **Not:** `README*` ve alt çizgi (`_`) veya nokta (`.`) ile başlayan dosyalar pipeline tarafından otomatik olarak yok sayılır.
