# İş İlanlarından Beceri Çıkarımı ve Analizi

Python 3.10+ ile geliştirilen bu yüksek lisans projesi, iş ilanlarında geçen teknik becerileri ortak bir ontolojiye dönüştürür ve LLM tabanlı çıkarımı Regex/sözlük tabanlı baseline ile karşılaştırır.

## Proje Amacı

Araştırma sorusu:

> LLM tabanlı bilgi çıkarımı, kural tabanlı (regex/sözlük) çıkarıma göre ne kadar isabetlidir?

Ölçütler Precision, Recall, F1-Score, mikro/makro ortalamalar ve FP/FN hata analizidir. Benchmark 100 İngilizce ilandan oluşur: 80 yazılım/teknoloji ve 20 yazılım dışı kontrol ilanı.

## Yöntem

1. Açık iş ilanları Remotive ve Arbeitnow API'lerinden toplanır.
2. E-posta, telefon ve iletişim bilgileri anonimleştirilir.
3. Beceri varyasyonları ortak forma dönüştürülür: `React.js` → `react`, `Apache Spark` → `spark`, `GCP (Google Cloud Platform)` → `gcp`, `CI/CD pipelines` → `ci/cd`.
4. Regex/sözlük baseline ve Gemini/Groq LLM çıkarımı çalıştırılır.
5. Sonuçlar insan doğrulamalı Ground Truth ile karşılaştırılır.

Elle doğrulanacak dosya:

```text
data/ornek/benchmark_100_review.json
```

Doğrulama tamamlanınca ana cevap anahtarı:

```text
data/ornek/labeled_ground_truth.json
```

## Kurulum

Python 3.10 veya daha yeni bir sürüm gereklidir.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

`.env` dosyasına yerel API anahtarı yazılmalıdır; dosya GitHub'a gönderilmemelidir:

```env
GROQ_API_KEY=""
GEMINI_API_KEY=""
LLM_PROVIDER="gemini"
```

## Çalıştırma

```powershell
python -m src.collector --min-jobs 250
python -m src.build_benchmark
python -m src.prepare_ground_truth --limit 60
python -m src.evaluator --ground-truth data/ornek/labeled_ground_truth.json --request-pause 5
python -m src.analyzer --ground-truth data/ornek/labeled_ground_truth.json
python -m pytest -q
```

Ana CLI seçenekleri:

```powershell
python -m src.main --collect
python -m src.main --prepare-gt
python -m src.main --evaluate
python -m src.main --analyze
python -m src.main --all
```

Grafikler `docs/figures/top_15_skills.png` ve `docs/figures/top_10_cooccurrence.png` olarak kaydedilir. Testler gerçek API çağrısı yapmaz; mock kullanır.

## Görsel Çıktılar

### En sık talep edilen teknik beceriler

![En sık talep edilen 15 teknik beceri](docs/figures/top_15_skills.png)

### Beceri birlikte-oluşum matrisi

![En sık birlikte geçen beceri çiftleri](docs/figures/top_10_cooccurrence.png)

## Testler

Test paketi `tests/test_project.py` içinde 6 deterministik birim testi içerir:

| Test | Doğrulanan davranış |
|---|---|
| `test_baseline_regex_boundaries` | Java/JavaScript, C#/C++ ve belirsiz `Go` eşleşmeleri |
| `test_skill_normalization` | React.js, NodeJS ve POSTGRES varyasyonlarının standardizasyonu |
| `test_llm_schema_validation_and_retry` | Bozuk ilk yanıtta retry ve Pydantic doğrulaması |
| `test_evaluator_metrics` | Bilinen TP/FP/FN kümesinde Precision, Recall ve F1 hesabı |
| `test_collector_anonymization` | E-posta ve telefon bilgilerinin anonimleştirilmesi |
| `test_prepare_draft_schema` | Ground Truth taslak dosyasının zorunlu alanları |

Testler mock nesneleriyle dış API çağrılarını izole eder; API kredisi tüketmez ve
ağ bağlantısı gerektirmez.

```powershell
python -m pytest -q
```

Beklenen başarılı çıktı:

```text
6 passed
```

Testler kod davranışını doğrular. LLM doğruluğu ve veri kalitesi için ayrıca
insan etiketli Ground Truth değerlendirmesi çalıştırılmalıdır.

## Örnek Çıktı

```json
{
  "technical_skills": ["python", "postgresql", "docker"],
  "soft_skills": ["teamwork", "communication"],
  "experience_years": 3
}
```

| Yöntem | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Regex/Sözlük | 0.81 | 0.05 | 0.09 |
| LLM | Çalıştırma sonucuna bağlı | Çalıştırma sonucuna bağlı | Çalıştırma sonucuna bağlı |

Sonuçlar, doğrulanmış Ground Truth ve ortak beceri ontolojisi kullanılarak yeniden üretilebilir.

## Veri Kaynağı

- Remotive: `https://remotive.com/api/remote-jobs`
- Arbeitnow: `https://www.arbeitnow.com/api/job-board-api`

Remotive yetersiz kaldığında Arbeitnow fallback olarak kullanılır. Collector timeout, rate limit, HTTP hata yönetimi ve tekrar kayıt kontrolü uygular.

KVKK kapsamında e-posta, telefon ve iletişim kişisi ifadeleri temizlenir. `data/raw_jobs.json` `.gitignore` ile repodan çıkarılır. Ham veri, API anahtarı ve `.env` GitHub'a yüklenmemelidir.

## Proje Yapısı

```text
.
├── data/ornek/
│   ├── benchmark_100_review.json
│   ├── labeled_ground_truth.json
│   └── sample_jobs.json
├── docs/figures/
├── src/
│   ├── analyzer.py
│   ├── baseline_extractor.py
│   ├── build_benchmark.py
│   ├── collector.py
│   ├── data_cleaner.py
│   ├── evaluator.py
│   ├── llm_extractor.py
│   ├── normalizer.py
│   └── prepare_ground_truth.py
├── tests/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Yapay Zekâ Kullanım Beyanı

Groq veya Google Gemini API, iş ilanlarından teknik ve sosyal beceriler için LLM tabanlı taslak çıkarım amacıyla kullanılmıştır. LLM çıktıları otomatik olarak Ground Truth kabul edilmemiş, insan doğrulaması için taslak olarak değerlendirilmiştir.

Antigravity/Codex; proje modüllerinin, testlerin ve dokümantasyonun geliştirilmesinde kullanılmıştır. Nihai etiketler, deney kapsamı ve akademik yorumlar araştırmacı tarafından kontrol edilmelidir.

## Gizlilik ve Dağıtım

Depo özel veya ders kapsamında sınırlı erişimli tutulmalıdır. Harici API'lerden alınan ilan metinlerinin yeniden dağıtım koşulları kontrol edilmelidir. API anahtarları ve kişisel veriler GitHub'a yüklenmemelidir.
