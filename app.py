"""Şikayet Asistanı arayüzü.

Çalıştırma (proje klasöründe, .venv aktifken):
    streamlit run app.py
"""
import pandas as pd
import streamlit as st

from src.asistan import Asistan

st.set_page_config(page_title="Şikayet Asistanı", layout="centered")

# Metrik kutularındaki değerler varsayılan boyutta uzun kategori adlarını kesiyor.
st.markdown(
    "<style>[data-testid='stMetricValue'] {font-size: 1.7rem;}</style>",
    unsafe_allow_html=True,
)

TUR_ETIKET = {
    "sorunsuz": ("Sorunsuz", "green"),
    "karisik": ("Karışık", "orange"),
    "sikayet": ("Şikayet", "red"),
}
KATEGORI_AD = {
    "urun_hasari": "Ürün hasarı",
    "kalite": "Kalite",
    "beden_boyut": "Beden / boyut",
    "eksik_yanlis_urun": "Eksik / yanlış ürün",
    "kargo_teslimat": "Kargo / teslimat",
    "odeme_fatura": "Ödeme / fatura",
    "hizmet_ariza": "Hizmet / arıza",
    "musteri_hizmetleri": "Müşteri hizmetleri",
    "dolandiricilik_guvenlik": "Dolandırıcılık",
    "diger": "Diğer",
    "yok": "—",
}
ALAN_AD = {
    "urun": "Ürün",
    "lojistik": "Lojistik",
    "finans": "Finans",
    "hizmet": "Hizmet",
    "musteri_iliskileri": "Müşteri ilişkileri",
    "guvenlik": "Güvenlik",
    "diger": "Diğer",
    "yok": "—",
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
        c1.metric("Kategori", KATEGORI_AD.get(s["kategori"], s["kategori"]))
        c2.metric("Alan", ALAN_AD.get(s["alan"], s["alan"]))
        c3.metric("Aciliyet", f"{s['aciliyet']} / 5" if s["aciliyet"] else "—")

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
                dagilim = cikti["tahmin_tur"].map(lambda t: TUR_ETIKET[t][0]).value_counts()
                st.bar_chart(dagilim, horizontal=True, x_label="", y_label="Yorum sayısı")

                sikayetler = cikti[cikti["tahmin_tur"] == "sikayet"]
                if len(sikayetler):
                    st.subheader("En acil şikayetler")
                    acil = sikayetler.sort_values("tahmin_aciliyet", ascending=False).head(20)
                    tablo = pd.DataFrame({
                        "Aciliyet": acil["tahmin_aciliyet"],
                        "Kategori": acil["tahmin_kategori"].map(lambda k: KATEGORI_AD.get(k, k)),
                        "Alan": acil["tahmin_alan"].map(lambda a: ALAN_AD.get(a, a)),
                        "Yorum": acil["Text"],
                    })
                    st.dataframe(
                        tablo,
                        hide_index=True,
                        column_config={
                            "Aciliyet": st.column_config.ProgressColumn(
                                "Aciliyet", min_value=0, max_value=5, format="%d"
                            ),
                            "Yorum": st.column_config.TextColumn("Yorum", width="large"),
                        },
                    )

                st.subheader("Tüm sonuçlar")
                st.dataframe(cikti, hide_index=True)
                st.download_button(
                    "Sonuçları indir (CSV)",
                    cikti.to_csv(index=False).encode("utf-8-sig"),
                    "sikayet_analizi.csv",
                    "text/csv",
                )
