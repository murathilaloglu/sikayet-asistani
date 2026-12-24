"""Şikayet Asistanı arayüzü.

Çalıştırma (proje klasöründe, .venv aktifken):
    streamlit run app.py
"""
import pandas as pd
import streamlit as st

from src.asistan import Asistan

st.set_page_config(page_title="Şikayet Asistanı", layout="centered")

TUR_ETIKET = {
    "sorunsuz": ("Sorunsuz", "green"),
    "karisik": ("Karışık", "orange"),
    "sikayet": ("Şikayet", "red"),
}
ACILIYET_ACIKLAMA = {
    1: "Küçük rahatsızlık, ürün kullanılabiliyor",
    2: "Belirgin kusur, acil değil",
    3: "Ürün/hizmet kullanılamıyor, iade ya da değişim gerekiyor",
    4: "Müşteri mağdur ve süreç tıkanmış",
    5: "Para kaybı, güvenlik, sağlık ya da hukuki yol",
}


@st.cache_resource(show_spinner="Modeller yükleniyor (ilk açılışta ~30 sn)...")
def asistan_yukle():
    return Asistan()


asistan = asistan_yukle()

st.title("Şikayet Asistanı")
st.caption("BERTurk (tür) + Qwen3-1.7B LoRA (kategori, aciliyet) · tamamen yerel, internetsiz")

tek, toplu = st.tabs(["Tek yorum", "CSV dosyası"])

# ------------------------------------------------------------ Tek yorum
with tek:
    yorum = st.text_area(
        "Müşteri yorumu", height=120,
        placeholder="Örn. Ürün güzel ama kargo çok geç geldi",
    )
    if st.button("Analiz et", type="primary", disabled=not yorum.strip()):
        with st.spinner("Analiz ediliyor..."):
            s = asistan.analiz_et(yorum)

        ad, renk = TUR_ETIKET[s["tur"]]
        st.markdown(f"### :{renk}[{ad}]")

        c1, c2, c3 = st.columns(3)
        c1.metric("Kategori", s["kategori"])
        c2.metric("Alan", s["alan"])
        c3.metric("Aciliyet", s["aciliyet"] if s["aciliyet"] else "—")

        if s["aciliyet"]:
            st.caption(f"Aciliyet {s['aciliyet']}: {ACILIYET_ACIKLAMA[s['aciliyet']]}")
        st.caption(f"Süre: {s['sure_ms']} ms")

# ------------------------------------------------------------ CSV dosyası
with toplu:
    dosya = st.file_uploader("'Text' sütunu olan bir CSV yükle", type="csv")
    if dosya:
        df = pd.read_csv(dosya)
        if "Text" not in df.columns:
            st.error("Dosyada 'Text' adında bir sütun yok.")
        else:
            st.write(f"{len(df)} yorum bulundu.")
            if st.button("Hepsini analiz et", type="primary"):
                with st.spinner(f"{len(df)} yorum analiz ediliyor..."):
                    tahmin = pd.DataFrame(asistan.toplu_analiz(df["Text"].astype(str).tolist()))
                cikti = pd.concat([df.reset_index(drop=True), tahmin.add_prefix("tahmin_")], axis=1)

                st.subheader("Tür dağılımı")
                st.bar_chart(cikti["tahmin_tur"].value_counts())

                sikayetler = cikti[cikti["tahmin_tur"] == "sikayet"]
                if len(sikayetler):
                    st.subheader("En acil şikayetler")
                    st.dataframe(sikayetler.sort_values("tahmin_aciliyet", ascending=False).head(20))

                st.subheader("Tüm sonuçlar")
                st.dataframe(cikti)
                st.download_button(
                    "Sonuçları indir (CSV)",
                    cikti.to_csv(index=False).encode("utf-8-sig"),
                    "sikayet_analizi.csv",
                    "text/csv",
                )
