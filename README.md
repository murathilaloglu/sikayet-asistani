# Türkçe Şikayet Sınıflandırma Asistanı

Türkçe müşteri yorumlarını **tür** (sorunsuz / karışık / şikayet), **kategori**, **alan** ve **aciliyet** (1–5) açısından sınıflandıran, tamamen yerelde (internetsiz) çalışan bir asistan.

Proje, en basit yöntemden (TF-IDF + lojistik regresyon) küçük bir LLM'in QLoRA ile ince ayarına kadar her yaklaşımı aynı veri üzerinde sayılarla karşılaştırarak ilerledi. Ana fikir **distillation**: Büyük bir LLM (Gemini) bir etiketleme kılavuzuyla veriyi etiketleyen "öğretmen" oldu; küçük modeller (BERTurk, Qwen3-1.7B) bu etiketlerden öğrenen "öğrenciler" oldu.

```python
from src.asistan import Asistan

asistan = Asistan()
asistan.analiz_et("Kartımdan izinsiz para çekilmiş, bankaya başvuracağım")
# {'tur': 'sikayet', 'kategori': 'dolandiricilik_guvenlik', 'alan': 'guvenlik', 'aciliyet': 5, 'sure_ms': ...}
```

## Sistem: Hibrit B

```
yorum ──► BERTurk ──► tür
             │
             ├─ sorunsuz ──► kategori: yok, aciliyet: 0        (Qwen çalışmaz)
             │
             └─ karisik / sikayet ──► Qwen3-1.7B + LoRA
                                      cevabın başı BERTurk'ün türüyle önden doldurulur:
                                      {"tur": "sikayet", ...  → kategori, aciliyet
                                      │
                                      └─► koruma kuralları (geçerli kategori, aciliyet 1–5,
                                          hukuki tehdit → aciliyet 5)
```

- **Kademeli sistem (cascade):** Yorumların ~%60'ı sorunsuz; bunlar için pahalı model hiç çalışmaz.
- **Önden doldurma (prefill):** Qwen'in cevabı BERTurk'ün türüyle başlatılır; iki model arasındaki çelişkiler (ör. "şikayet ama aciliyet yok") 21'den 0'a indi.
- **Kurallar + model:** Kılavuzun kesin kuralları (alan = kategoriden türetilir, hukuki yol → aciliyet 5) modele bırakılmadı, koda yazıldı.

## Veri ve etiketleme

- **Veri:** [nanelimon/complaint-classification-dataset](https://huggingface.co/datasets/nanelimon/complaint-classification-dataset) — Trendyol ve Şikayetvar'dan 6.914 Türkçe yorum, orijinalde ikili etiketli (Apache-2.0).
- **Bölme:** 70/15/15 stratified (train 4.836 · val 1.036 · test 1.037). Test seti projenin sonuna kadar kilitli tutuldu.
- **Etiketleme kılavuzu** (`etiketler/kilavuz.md`, v2.2): 3 tür, 10 kategori, 1–5 aciliyet, sınır durum kuralları (ironi, zayıf övgü, bilgi ile eleştiri).
- **Altın set:** 200 yorum elle etiketlendi. Gemini (3.5 Flash-Lite) bu sette tür için kappa **0,99**, kategori %87,5, aciliyet ±1 içinde %97 uyum gösterdi.
- Orijinal ikili etiketlerde gürültü vardı: Karışık yorumların ~%41–43'ü "şikayet yok" olarak etiketlenmişti.

## Sonuçlar

### Test seti (1.036 yorum, etiketler Gemini'den, bir kez ölçüldü)

| Sistem | Tür macro F1 | Kappa | Karışık F1 | Sorun kaçırma* | Kategori | Aciliyet tam / ±1 |
|---|---|---|---|---|---|---|
| TF-IDF + LR | 0,875 | 0,879 | 0,724 | 35 | — | — |
| BERTurk | 0,892 | 0,904 | 0,747 | 17 | — | — |
| Qwen3-1.7B + LoRA | **0,898** | 0,904 | **0,764** | **12** | **0,749** | 0,640 / 0,917 |
| **Hibrit B** | 0,892 | 0,904 | 0,747 | 17 | 0,739 | **0,648 / 0,924** |

\* Gemini'nin karışık veya şikayet dediği, modelin "sorunsuz" dediği yorum sayısı (en pahalı hata: müşteri cevapsız kalır).
Hibrit B satırı, hukuki tehdit kuralı eklenmeden önceki ölçümdür.

**Eşleştirilmiş bootstrap (1.000 örneklem), Qwen − BERTurk:**
- Macro F1 farkı +0,005, %95 güven aralığı **[−0,016, +0,028]** → istatistiksel olarak anlamlı fark yok.
- Sorun kaçırma farkı −4,8, %95 aralık [−13, +3] → anlamlı değil; örneklemlerin %86'sında Qwen daha az kaçırıyor (zayıf eğilim).

Doğrulukta fark kanıtlanamadığı için ürün kararı **hız** üzerinden verildi: Hibrit B toplu işte yorum başına ~118 ms, Qwen tek başına ~341 ms.

### Altın set (200 yorum, insan etiketi)

| Sistem | Tür macro F1 | Kappa |
|---|---|---|
| TF-IDF + LR | 0,909 | 0,902 |
| BERTurk | 0,954 | 0,971 |
| Qwen3-1.7B + LoRA | 0,904 | 0,914 |
| Gemini (öğretmen) | 0,996 | 0,990 |

### Yol boyunca denenenler (validation, orijinal ikili etiketler, şikayet F1)

Uzunluk kuralı 0,763 · Naive Bayes 0,849 · KNN 0,810 · karar ağacı 0,836 · LR (bigram) 0,918 · MiniLM embedding + LR 0,911 · Gemini zero-shot 0,943.

## Önemli bulgular

1. **Basit baseline çok güçlü.** TF-IDF + LR, çok dilli embedding'leri geçti; karmaşık modeller bu çizgiye göre değerlendirildi.
2. **Validation skorları iyimserdir.** En iyi epoch'u validation F1'e göre seçilen BERTurk, testte 0,925'ten 0,892'ye düştü (seçim yanlılığı). Seçim yapılmadan eğitilen LR ve val loss ile seçilen Qwen sabit kaldı.
3. **Loss etiketleri değil formatı ölçüyor.** Qwen'in eğitim loss'u ilk 40 adımda 3,78'den 0,16'ya indi; düşüşün çoğu JSON'un sabit kısımlarından geliyordu. Gerçek başarı ancak metin üretilip F1 ile ölçülünce görüldü.
4. **Kısayol öğrenme.** Davranışsal testlerde Qwen'in aciliyeti hukuki tehdide göre değil kategoriye göre verdiği görüldü ("beden_boyut → düşük aciliyet"; eğitimde "beden sorunu + hukuki tehdit" örneği yoktu). Kılavuzun bu kuralı koda yazıldı.
5. **Öğrenci, öğretmenin tutarsızlığını miras alıyor.** "idare eder" içeren neredeyse aynı yorumlar eğitim verisinde üç farklı türle etiketlenmişti.
6. **Daha az sıkıştırma her zaman daha hızlı değil.** Çıkarımda Qwen'i 16 bite geçirip LoRA'yı birleştirmek, 6 GB'lık kartta KV önbelleğiyle belleği taşırdı (toplu iş 2,1 → 15,3 dk) ve kategori/aciliyet uyumunu %96'ya düşürdü. 4 bit korundu.

## Bilinen sınırlamalar

- **Tek etiketli:** Bir yorumda birden fazla sorun varsa tek kategori ve tek aciliyet döner.
- **Öğretmene bağımlılık:** Validation ve test etiketleri de Gemini'den geldiği için asıl insan kontrolü 200 yorumluk altın settir.
- **İroni ve emoji:** İki küçük model de aynı ironik yorumlarda yanılıyor; emojiler BERTurk sözlüğünde yok.
- **Az örnekli kategoriler:** `musteri_hizmetleri` (eğitimde 25 örnek) neredeyse hiç seçilmiyor.
- **Tek yorum gecikmesi:** RTX 4050'de şikayet içeren tek bir yorum ~7 sn sürüyor (toplu işte yorum başına ~118 ms).

## Teknik ayrıntılar

| | |
|---|---|
| Tür modeli | `dbmdz/bert-base-turkish-cased`, 3 sınıf, 2 epoch (en iyi), lr 2e-5, fp16 |
| Detay modeli | `Qwen/Qwen3-1.7B`, 4 bit NF4 (QLoRA), LoRA r=16, alpha=32, 7 lineer katman, ~17,4M eğitilebilir parametre (%1) |
| Qwen eğitimi | SFT, sohbet formatı, sadece cevap token'larından loss (maskeleme), 512 token, uzun yorumlarda baştan 250 + sondan 150 token, etkin batch 16, lr 2e-4 kosinüs, 400. adımda durduruldu (eval loss 0,0201) |
| Donanım | Tek RTX 4050 Laptop (6 GB), Windows |

## Çalıştırma

> **Not:** Eğitilmiş model ağırlıkları (`models/`) ve veri (`data/`) depoda yok. Notebook'ları sırayla çalıştırarak yeniden üretilebilir; Gemini ile etiketleme için `.env` içinde `GEMINI_API_KEY` gerekir.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
```

**Arayüz (Streamlit):**

```bash
streamlit run app.py
```

Tek yorum analizi ve CSV dosyasıyla toplu analiz (tür dağılımı, en acil şikayetler, sonuçları indirme).

Denemek için depodaki `ornek_yorumlar.csv` dosyasını **CSV dosyası** sekmesine yükleyebilirsiniz. Dosyada bu proje için yazılmış 20 sentetik yorum vardır (gerçek kişilere ait değildir); sorunsuz, karışık ve farklı kategori ve aciliyetlerdeki şikayetleri kapsar.

## Klasör yapısı

```
├── app.py                     Streamlit arayüzü
├── ornek_yorumlar.csv         Arayüzü denemek için 20 sentetik yorum
├── src/
│   ├── asistan.py             Hibrit B (BERTurk + Qwen-LoRA + kurallar)
│   └── llm.py                 Gemini çağrısı (yapılandırılmış çıktı, yeniden deneme)
├── etiketler/
│   ├── kilavuz.md             Etiketleme kılavuzu v2.2
│   └── gold_200_final.csv     İnsan etiketli altın set
├── notebooks/
│   ├── 01_veri_inceleme       EDA, bölme
│   ├── 02_baseline            TF-IDF + NB / LR / KNN / karar ağacı
│   ├── 03_embedding           MiniLM embedding + KNN / LR
│   ├── 04_llm                 Gemini zero-shot
│   ├── 05_etiketleme          Kılavuz, altın set, toplu etiketleme
│   ├── 06_etiket_analizi      Yeni etiketlerin analizi
│   ├── 07_finetune            BERTurk ince ayarı ve değerlendirme
│   ├── 08_qlora               Qwen + QLoRA eğitimi
│   ├── 09_qlora_degerlendirme Qwen değerlendirmesi, hibrit sistem
│   ├── 10_test_degerlendirme  Test setinde son ölçüm, bootstrap
│   └── 11_asistan             Modül testi, regresyon, 16 bit denemesi
├── results/                   Tahminler ve sonuç tabloları
└── kaynaklar.md               Proje boyunca yararlanılan kaynaklar
```
