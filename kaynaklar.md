# Kaynaklar

Türkçe Şikayet Sınıflandırma Asistanı projesi boyunca önerilen okuma ve izleme kaynakları, projedeki aşamalara göre sıralı. Kutuları okudukça/izledikçe `[x]` yapabilirsin.

## Başlangıç sırası (LLM'e yeni başlıyorsan)

1. 3Blue1Brown, "But what is a GPT?" ve attention bölümü
2. Andrej Karpathy, "Intro to Large Language Models"
3. Jay Alammar, "The Illustrated GPT-2"

---

## Aşama 1–2: Veri, klasik ML ve metrikler

- [ ] [scikit-learn: Metinden özellik çıkarma (TF-IDF)](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction) — TF-IDF'nin nasıl hesaplandığı, `TfidfVectorizer` ayarları.
- [ ] [scikit-learn: Model değerlendirme](https://scikit-learn.org/stable/modules/model_evaluation.html) — precision, recall, F1, macro/weighted ortalama, confusion matrix.
- [ ] [Wikipedia: Cohen's kappa](https://en.wikipedia.org/wiki/Cohen%27s_kappa) — şansa göre düzeltilmiş uyum ölçüsü; etiketleyici uyumu ve model değerlendirmede kullandık.

## Aşama 3: Embedding

- [ ] [Sentence Transformers dokümantasyonu](https://sbert.net) — cümle embedding'leri, kullandığımız `paraphrase-multilingual-MiniLM-L12-v2` modeli.
- [ ] [Jay Alammar, "The Illustrated Word2vec"](https://jalammar.github.io/illustrated-word2vec/) — kelimelerin vektörlere dönüşmesinin sezgisi.

## Aşama 4–5: LLM'e sormak ve LLM ile etiketleme

- [ ] [Gemini API: Structured output](https://ai.google.dev/gemini-api/docs/structured-output) — JSON şemasıyla yapılandırılmış çıktı (Pydantic ile kullandık).
- [ ] [Anthropic: Prompt engineering rehberi](https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/overview) — net talimat, örnekler, çıktı formatı; model fark etmeksizin geçerli ilkeler.

## Aşama 6a: BERT ve ince ayar

- [ ] [Jay Alammar, "The Illustrated Transformer"](https://jalammar.github.io/illustrated-transformer/) — attention ve Transformer mimarisi.
- [ ] [Jay Alammar, "The Illustrated BERT"](https://jalammar.github.io/illustrated-bert/) — encoder modeller, [CLS] token'ı, ince ayar.
- [ ] [BERTurk model sayfası](https://huggingface.co/dbmdz/bert-base-turkish-cased) — kullandığımız Türkçe BERT.
- [ ] [Hugging Face: Fine-tuning a pretrained model](https://huggingface.co/docs/transformers/training) — Trainer, TrainingArguments.
- [ ] [PyTorch: Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html) — fp16/bf16, `torch.autocast`.
- [ ] [Hinton ve ark., "Distilling the Knowledge in a Neural Network" (2015)](https://arxiv.org/abs/1503.02531) — distillation fikrinin kaynağı.
- [ ] [Sun ve ark., "How to Fine-Tune BERT for Text Classification?" (2019)](https://arxiv.org/abs/1905.05583) — uzun metinlerde baş + son kesme dahil ince ayar deneyleri.

## Aşama 6a: Değerlendirme ve hata analizi

- [ ] [Ribeiro ve ark., "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList" (2020)](https://arxiv.org/abs/2005.04118) — davranışsal testler (olumsuzluk, ironi vb.).

## Aşama 6b: LLM'ler ve QLoRA

**Temel (şimdi):**

- [ ] [3Blue1Brown, "But what is a GPT?"](https://www.3blue1brown.com/lessons/gpt) ve devamındaki attention bölümü — LLM'in içi, animasyonlarla.
- [ ] [Andrej Karpathy, "Intro to Large Language Models"](https://www.youtube.com/watch?v=zjkBMFhNj_g) — pretraining, SFT, RLHF'nin genel resmi (1 saat).
- [ ] [Jay Alammar, "The Illustrated GPT-2"](https://jalammar.github.io/illustrated-gpt2/) — decoder modelin token token üretimi.

**QLoRA sırasında:**

- [ ] [Hugging Face blogu: bitsandbytes, 4-bit quantization ve QLoRA](https://huggingface.co/blog/4bit-transformers-bitsandbytes) — kullandığımız kütüphanelerin yazarlarından, kod örnekleriyle.
- [ ] [Sebastian Raschka, "Practical Tips for Finetuning LLMs Using LoRA"](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) — rank ve alpha seçimi, deneylerle.
- [ ] [PEFT dokümantasyonu: LoRA](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) — `LoraConfig` parametreleri.

**Projeden sonra, derinleşmek için:**

- [ ] [Hugging Face LLM Course](https://huggingface.co/learn/llm-course) — tokenizer'dan fine-tuning'e, kodla.
- [ ] [Andrej Karpathy, "Let's build GPT: from scratch"](https://www.youtube.com/watch?v=kCc8FmEb1nY) — sıfırdan küçük bir GPT (2 saat).
- [ ] [Hu ve ark., "LoRA" (2021)](https://arxiv.org/abs/2106.09685) ve [Dettmers ve ark., "QLoRA" (2023)](https://arxiv.org/abs/2305.14314) — şimdilik özet ve şekiller yeterli.

**Araç:**

- [ ] [Tiktokenizer](https://tiktokenizer.vercel.app) — bir cümlenin farklı modellerde kaç token'a bölündüğünü görmek için.
