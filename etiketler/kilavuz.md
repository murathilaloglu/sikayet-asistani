# Etiketleme kılavuzu (v2.2)

**v2.2 değişiklikleri (LLM regresyon testi sonrası):** karisik tanımına 'olumlu ifade yoksa sikayet' cümlesi eklendi.

**v2.1 değişiklikleri (altın set kontrolü sonrası):** Sınır durumlara kural 7 (bilgi ile eleştiri) ve kural 8 (zayıf övgü) eklendi.

**v2 değişiklikleri (pilot tur sonrası):** Kategoriler alanlara göre yeniden düzenlendi (`iade_odeme` → `odeme_fatura`, yeni: `hizmet_ariza`, `dolandiricilik_guvenlik`). Kategori seçim kuralı eklendi. Alaycı yorumlar için kural eklendi. Etiket tutarlılık kuralları eklendi.

## 1. Tür (her metin için)

| Sınıf | Tanım | Örnekler |
|---|---|---|
| sorunsuz | Hiçbir sorun, eleştiri ya da memnuniyetsizlik yok. Olumlu ve nötr metinler. | "Çok güzel kullanışlı", "görsel ile birebir aynı", "Rengi kolay kolay atmıyor" |
| karisik | Yorumcu ürünü genel olarak beğeniyor ya da kabul ediyor, ama somut bir eleştiri var. **Hiçbir olumlu ya da kabul edici ifade yoksa, eleştiri ne kadar küçük olursa olsun → sikayet** (örn. "Esnemesi az" → sikayet). Eleştiri önemsizleştirilmiş olsa bile ("ama olsun", "ama işe yarar") karisik. | "biraz küçük ama güzel", "Çok sağlam değil ama işe yarar" |
| sikayet | Ağırlıklı olarak olumsuz. Sorun, hasar, eksiklik, memnuniyetsizlik ya da talep var. | "Bileklik kopuk geldi", "hiç güzel değil", "Paramı iade etmiyorlar" |
| belirsiz | Anlamlı içerik yok. Nadir kullanılır. | "Merhaba Turkcell,", "+" |

### Sınır durumlar
1. Olumsuz kelime her zaman olumsuz anlam taşımaz: "fena değil", "kötü değil", "rengi atmıyor" → sorunsuz
2. İroni ve dolaylı ifadelerde anlama göre karar ver: "Güzel yorum yapanların zevkinden şüphe ediyorum" → sikayet; "5 yaşındaki kızımın bileğine anca oldu" → sikayet
3. **Alaycı olumlu kısım karisik yapmaz.** karisik için yorumcunun ürünü gerçekten beğenmesi ya da kabul etmesi gerekir. Olumlu kısım alaycıysa ya da sadece giriş niteliğindeyse → sikayet. Örnek: "ürünün kendisi kararmadı ama kolum yemyeşil oldu 🙄" → sikayet
4. Henüz yaşanmamış bir sorun için endişe şikayet değildir: "inşallah kararmaz" → sorunsuz
5. Sorun içermeyen soru → sorunsuz ("Bu iki marka aynı şirkete mi ait?"). Sorun içeren soru → sikayet ("Siparişim neden gelmedi?")
6. Metin kesik olabilir. Kesik kısma göre tahmin yürütme, görünen kısma göre karar ver.
7. **Bilgi ile eleştiriyi ayır.** Kendiliğinden geçen ve yorumcunun sorun olarak görmediği geçici durumlar eleştiri değil, bilgidir → sorunsuz. Örnek: "ilk açınca iplik kokuyor sonra geçiyor, çok beğendim" → sorunsuz. Kusur kalıcıysa ve yorumcu sadece katlanıyorsa → karisik ("biraz küçük ama güzel").
8. **Zayıf övgü kabul sayılmaz.** "vasatın üstü", "idare eder" gibi soğuk ifadeler ciddi bir kusurla birlikteyse ürünü kabul etmek değildir → sikayet. Örnek: "Çabuk karardı vasatın üstü" → sikayet.

## 2. Kategori (sadece karisik ve sikayet için)

| Alan | Kategori | Örnek |
|---|---|---|
| Ürün | urun_hasari | "Bileklik kopuk geldi", "Bisküvide kabarcıklar var", "Telefon sürekli donuyor" |
| | kalite | "Aşırı kalitesiz", "Çok sağlam değil", "Esnemesi az", "Rengi görseldeki gibi değil" |
| | beden_boyut | "En küçüğü bile bileğime olmadı", "biraz küçük" |
| | eksik_yanlis_urun | "50 adet diyor 49 geldi", "kalın sipariş verdim ince geldi" |
| Lojistik | kargo_teslimat | "Kargo teslim edildi diyor ama gelmedi", "Ürün kargoda kırılmış" |
| Finans | odeme_fatura | "Kart aidatı kesilmiş", "Tarife izinsiz değişti", "Para gönderdim sipariş gelmedi", "İade ücreti ödenmedi" |
| Hizmet | hizmet_ariza | "İnternet 6 aydır kopuyor", "Otobüs durağa uğramadı", "Kampanya hakkı verilmedi" |
| Müşteri ilişkileri | musteri_hizmetleri | "1 haftadır müşteri hizmetlerine bağlanamıyorum" |
| Güvenlik | dolandiricilik_guvenlik | "Adıma hesap açılmış", "Kapora alıp kayboldu", "Hesabımdan izinsiz para çekilmiş" |
| — | diger | Yukarıdakilerin hiçbiri |

### Kategori seçim kuralı
- **Müşterinin asıl yaşadığı sorunu (kök sorunu) seç.** Şikayetvar metinlerinin çoğunda "şirket ilgilenmiyor" kısmı vardır; bu kategoriyi belirlemez.
- `musteri_hizmetleri`'ni sadece asıl sorun şirkete ulaşamamak ya da personelin tavrıysa kullan.
- Birden fazla sorun varsa en baskın olanı (genelde ilk ve en çok anlatılanı) seç.

## 3. Aciliyet (sadece sikayet için, 1-5)

| Puan | Anlamı | Örnek |
|---|---|---|
| 1 | Küçük rahatsızlık, ürün kullanılabiliyor | "Biraz küçük geldi", "Esnemesi az" |
| 2 | Belirgin kusur, acil değil | "Rengi görseldekinden farklı", "Çok kalitesiz" |
| 3 | Ürün/hizmet kullanılamıyor, iade ya da değişim gerekiyor | "Bileklik kopuk geldi" |
| 4 | Müşteri mağdur ve süreç tıkanmış | "13 gündür servis gelmedi, çağrı merkezi bağlamıyor" |
| 5 | Para kaybı, güvenlik, sağlık ya da hukuki yol | "Bakiyem izinsiz kullanıldı", "Tüketici Hakem Heyeti'ne başvuracağım", "Yumurtaların içi kurt dolu" |

## 4. Tutarlılık kuralları
- sorunsuz ve belirsiz → kategori ve aciliyet **boş**
- karisik → kategori **dolu**, aciliyet **boş**
- sikayet → kategori ve aciliyet **dolu**
