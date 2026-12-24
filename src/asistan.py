"""Türkçe şikayet sınıflandırma asistanı (Hibrit B).

Tür: BERTurk. Kategori ve aciliyet: Qwen3-1.7B + LoRA (önden doldurma ile).
BERTurk'ün "sorunsuz" dediği yorumlar Qwen'e hiç gönderilmez (kademeli sistem).

Kullanım:
    from src.asistan import Asistan
    asistan = Asistan()
    asistan.analiz_et("Kargo çok geç geldi")
"""
import json
import os
import time
from pathlib import Path

# Modeller bilgisayarda önbellekte; internete hiç çıkmadan yükle.
# (İlk kurulumda modelleri indirmek için bu satırdan önce HF_HUB_OFFLINE=0 verilebilir.)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

# ---------------------------------------------------------------- Ayarlar
KOK = Path(__file__).resolve().parent.parent
BERT_YOLU = KOK / "models" / "berturk_tur" / "en_iyi"
LORA_YOLU = KOK / "models" / "qwen_lora" / "checkpoint-400"
QWEN_ADI = "Qwen/Qwen3-1.7B"

TALIMAT = "Müşteri yorumunu sınıflandır ve JSON olarak cevap ver."
BAS, SON = 250, 150  # uzun yorumlarda tutulan token sayısı (baştan, sondan)

# Kılavuz v2.2: her kategorinin alanı sabit, alan kategoriden türetilir.
ALAN = {
    "urun_hasari": "urun", "kalite": "urun", "beden_boyut": "urun", "eksik_yanlis_urun": "urun",
    "kargo_teslimat": "lojistik", "odeme_fatura": "finans", "hizmet_ariza": "hizmet",
    "musteri_hizmetleri": "musteri_iliskileri", "dolandiricilik_guvenlik": "guvenlik",
    "diger": "diger", "yok": "yok",
}

# Kılavuz v2.2, aciliyet 5: "para kaybı, güvenlik, sağlık ya da hukuki yol".
# Davranışsal testlerde Qwen'in hukuki tehdidi aciliyete yansıtmadığı görüldü
# (kategori → aciliyet kısayolu). Bu yüzden kural koda yazıldı.
HUKUKI = ["hakem heyeti", "avukat", "dava aç", "mahkeme", "savcılık", "suç duyurusu",
          "yasal yol", "hukuki yol", "yasal haklarım"]
TIRMANDIRMA = ["gerekli yerlere", "cimer", "bakanlığa", "ticaret bakanlığı", "tüketici hakları"]


def turkce_kucuk(metin):
    """Türkçeye uygun küçük harf: I → ı, İ → i (Python'un lower() bunu yanlış yapar)."""
    return metin.replace("I", "ı").replace("İ", "i").lower()


def kurala_gore_aciliyet(yorum, aciliyet):
    """Hukuki yol → en az 5, resmi mercilere taşıma tehdidi → en az 4."""
    metin = turkce_kucuk(yorum)
    if any(k in metin for k in HUKUKI):
        return 5
    if any(k in metin for k in TIRMANDIRMA):
        return max(aciliyet, 4)
    return aciliyet


class Asistan:
    def __init__(self, cihaz="cuda", bit16=False, kurallar=True):
        """bit16=False (önerilen): Qwen 4 bitte, LoRA ayrı. Test edildi, regresyon %100.
        bit16=True: Qwen 16 bitte, LoRA birleştirilmiş. RTX 4050 (6 GB) üzerinde toplu
        işte bellek taştı (15,3 dk, 4 bitte 2,1 dk); kategori/aciliyet uyumu %96.
        kurallar=True: hukuki tehdit ve tırmandırma ifadelerinde aciliyeti kuralla yükseltir."""
        self.cihaz = cihaz
        self.kurallar = kurallar

        # BERTurk: tür sınıflandırıcı
        self.b_tok = AutoTokenizer.from_pretrained(BERT_YOLU)
        self.bert = (
            AutoModelForSequenceClassification.from_pretrained(BERT_YOLU, use_kernels=False)
            .to(cihaz)
            .eval()
        )

        # Qwen + eğitilmiş LoRA notları
        self.tok = AutoTokenizer.from_pretrained(QWEN_ADI)
        self.tok.padding_side = "left"

        if bit16:
            temel = AutoModelForCausalLM.from_pretrained(
                QWEN_ADI, dtype=torch.bfloat16, device_map=cihaz, use_kernels=False
            )
            self.qwen = PeftModel.from_pretrained(temel, str(LORA_YOLU)).merge_and_unload().eval()
        else:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            temel = AutoModelForCausalLM.from_pretrained(
                QWEN_ADI, quantization_config=bnb, device_map=cihaz, use_kernels=False
            )
            self.qwen = PeftModel.from_pretrained(temel, str(LORA_YOLU)).eval()

    # ------------------------------------------------------------ Yardımcılar
    def _kisalt(self, metin):
        """Eğitimdeki kural: uzun yorumun başından 250, sonundan 150 token."""
        ids = self.tok(metin, add_special_tokens=False)["input_ids"]
        if len(ids) <= BAS + SON:
            return metin
        return self.tok.decode(ids[:BAS]) + " ... " + self.tok.decode(ids[-SON:])

    def _sohbet(self, yorum):
        """Eğitimdeki sohbet formatı (system + user), asistan cevabı başlamak üzere."""
        return self.tok.apply_chat_template(
            [{"role": "system", "content": TALIMAT},
             {"role": "user", "content": self._kisalt(yorum)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

    @torch.no_grad()
    def _turler(self, yorumlar):
        """BERTurk ile tür tahmini."""
        kod = self.b_tok(yorumlar, truncation=True, max_length=256,
                         padding=True, return_tensors="pt").to(self.cihaz)
        with torch.autocast(self.cihaz, dtype=torch.float16):
            ids = self.bert(**kod).logits.argmax(-1).tolist()
        return [self.bert.config.id2label[i] for i in ids]

    @torch.no_grad()
    def _detaylar(self, yorumlar, turler):
        """Qwen ile kategori ve aciliyet; cevabın başı BERTurk'ün türüyle önden doldurulur."""
        on_ekler = [f'{{"tur": "{t}",' for t in turler]
        metinler = [self._sohbet(y) + o for y, o in zip(yorumlar, on_ekler)]
        girdi = self.tok(metinler, return_tensors="pt", padding=True,
                         add_special_tokens=False).to(self.cihaz)
        cikti = self.qwen.generate(**girdi, max_new_tokens=60, do_sample=False)
        devam = self.tok.batch_decode(cikti[:, girdi["input_ids"].shape[1]:], skip_special_tokens=True)
        return [o + d for o, d in zip(on_ekler, devam)]

    @staticmethod
    def _temizle(tur, ham):
        """Qwen'in cevabını kılavuzun kurallarına göre doğrular ve düzeltir."""
        try:
            d = json.loads(ham.strip())
        except json.JSONDecodeError:
            d = {}

        kategori = d.get("kategori")
        if kategori not in ALAN or kategori == "yok":
            kategori = "diger"  # sorunlu bir yorumun kategorisi boş kalmasın

        aciliyet = 0  # karisik için kılavuz: aciliyet yok
        if tur == "sikayet":
            try:
                aciliyet = min(max(int(d.get("aciliyet")), 1), 5)
            except (TypeError, ValueError):
                aciliyet = 3  # okunamazsa orta değer

        return {"tur": tur, "kategori": kategori, "alan": ALAN[kategori], "aciliyet": aciliyet}

    # ------------------------------------------------------------ Dış arayüz
    def toplu_analiz(self, yorumlar, grup=16):
        """Birden çok yorumu analiz eder, her biri için bir sözlük döndürür."""
        turler = []
        for i in range(0, len(yorumlar), 64):
            turler += self._turler(yorumlar[i:i + 64])

        sonuclar = [{"tur": t, "kategori": "yok", "alan": "yok", "aciliyet": 0} for t in turler]

        sorunlu = [i for i, t in enumerate(turler) if t != "sorunsuz"]
        for b in range(0, len(sorunlu), grup):
            idx = sorunlu[b:b + grup]
            hamlar = self._detaylar([yorumlar[i] for i in idx], [turler[i] for i in idx])
            for i, ham in zip(idx, hamlar):
                sonuclar[i] = self._temizle(turler[i], ham)
                if self.kurallar and turler[i] == "sikayet":
                    sonuclar[i]["aciliyet"] = kurala_gore_aciliyet(yorumlar[i], sonuclar[i]["aciliyet"])

        return sonuclar

    def analiz_et(self, yorum):
        """Tek bir yorumu analiz eder ve süreyi de ekler."""
        t0 = time.perf_counter()
        sonuc = self.toplu_analiz([yorum])[0]
        sonuc["sure_ms"] = round(1000 * (time.perf_counter() - t0))
        return sonuc
