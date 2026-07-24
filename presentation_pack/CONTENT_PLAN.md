# Sunum İçerik Planı (sade dil)

**Konu:** Beyin MR görüntüsünden yapay CT üretmek — az veriyle hangi yol daha iyi çalışır?  
**Süre:** yaklaşık 20–25 dakika + soru  
**Görseller:** `presentation_pack/figures/`  
**Görsel hasta tablosu:** aynı 3 hasta (`1BA222`, `1BA054`, `1BA105`) × tüm modeller  

---

## Slayt 1 — Başlık

- Proje adı ve sizin adınız
- Tek cümle: “MR’dan CT üretiyoruz; az hastayla hangi eğitim yolu işe yarıyor, kemik bölgesini nasıl iyileştirebiliriz?”

---

## Slayt 2 — Neden önemli?

Konuşma metni (örnek):

> Gerçek CT çekmek her zaman mümkün veya istenen bir şey değil. Özellikle tedavi planlamasında MR’a bakıyoruz ama CT’deki gibi kemik/yoğunluk bilgisine de ihtiyaç var. Bu yüzden MR’dan “yapay CT” üretmek istiyoruz.

Kısa maddeler:
- Gerçek CT = ışın / ek çekim / zaman
- Yapay CT = aynı bilgiden üretilmiş CT benzeri görüntü
- Zorluk: elimizde **eşleşmiş MR–CT çifti az**

---

## Slayt 3 — Bu çalışmada ne sorduk?

Üç düz soru:

1. **Hazır bir modeli olduğu gibi kullanmak mı**, sıfırdan eğitmek mi, yoksa hazır modeli az veriyle **ince ayar** yapmak mı daha iyi?
2. Kemik bölgelerindeki hatayı azaltmak için modele **kemik odaklı bir ek parça** eklemek işe yarar mı?
3. Sonuçlar **rastgele başlangıç sayısına (seed)** bağlı olarak değişiyor mu? (42, 2026, 1337)

---

## Slayt 4 — Veriyi nasıl böldük?

Basit anlatım:
- Hastaları karıştırmadan ayırdık
- **Son test (30 hasta):** modele bakmadan saklandı; sadece en sonda bir kez ölçüldü
- **Geliştirme doğrulama (20 hasta):** ayarları seçerken kullanıldı
- **Eğitim:** 40 (ve gerekirse daha fazla) hasta

Kural (bir cümle):  
“Son test setine bakıp modeli tekrar ayarlamadık.”

---

## Slayt 5 — Nasıl ölçtük? (jargon yok)

Görüntü kalitesi için baktığımız şeyler:

| Ne ölçtük? | Ne anlama geliyor? | İyi yön |
|------------|--------------------|---------|
| Ortalama hata (HU) | Yapay CT ile gerçek CT ne kadar uzak? | Düşük |
| Benzerlik skoru (SSIM) | Görüntü “doğal” mı duruyor? | Yüksek |
| Kemik bölgesi hatası | Kafatası/kemikte hata | Düşük |
| Kemik örtüşmesi (Dice) | Tahmin edilen kemik ile gerçek kemik ne kadar üst üste? | Yüksek |
| Yanlış kemik alanı | Model kemik olmayan yere kemik çiziyor mu? | Düşük |

İstatistik notu (tek cümle):  
“Aynı hastada iki yöntemi karşılaştırdık; tesadüf mü diye de baktık.”

---

## Slayt 6 — Faz 1: Denediğimiz dört yol

Görsel: basit kutu diyagramı

1. **Hazır model:** Başka bir çalışmada eğitilmiş modeli hiç eğitmeden denedik  
2. **Sıfırdan eğitim:** Ağırlıkları rastgele başlatıp kendi verimizle eğittik (5 / 10 / 20 / 40 hasta)  
3. **Standart ince ayar:** Hazır modeli kendi verimizle yumuşakça güncelledik  
4. **Kemik odaklı ince ayar:** Eğitime “kemikleri daha iyi çıkar” baskısı ekledik  

Hepsi aynı ölçümlerle karşılaştırıldı.

**Görsel tablo:** `visual_table_phaseA_3patients.png`

---

## Slayt 7 — Faz 1 ana sonuç (tüm görüntü)

Görseller: `fig01`, `fig05`

Anlatılacaklar:
- Hazır model tek başına **çok kötü** (ortalama hata çok yüksek)
- En iyi genel sonuç: **standart ince ayar, 20 hasta** (ortalama hata ≈ 105)
- 40 hastaya çıkınca her zaman iyileşme yok; sıfırdan 40’ta sonuç bozulabiliyor

Tek cümle:  
“Az veride hazır modeli ince ayarlamak, sıfırdan eğitmekten daha güvenli duruyor.”

---

## Slayt 8 — Kemik odaklı ayarın tuzağı

Görseller: `fig02`, `fig04`, `fig06`

Anlatılacaklar:
- Bu yöntem kemik densitesine bakınca “iyi” görünebilir
- Ama model **her yere kemik çiziyor** gibi davranıyor
- Örtüşme skoru düşüyor, yanlış kemik alanı çok büyüyor

Tek cümle:  
“Kemik hatasını düşürmek, doğru yere kemik koymak demek değil.”

---

## Slayt 9 — Aynı 3 hastada Faz 1 görselleri

Görsel: `visual_table_phaseA_3patients.png` (+ isteğe `visual_strip_*.png`)

Nasıl anlat:
- Sol: MRI ve **gerçek CT**
- Sağdaki sütunlar: dört yöntemin ürettiği yapay CT
- Üç satır = üç hasta (hep aynı kişiler)

Dinleyiciye sorun: “Hangisi gerçek CT’ye daha çok benziyor?”

---

## Slayt 10 — Faz 2 fikri (basit)

Diyagram (tek satır):

> **Sonuç = temel CT + (kemik bölgesinde küçük düzeltme)**

Anlatım:
- Önce iyi bir **temel model** üret
- Sonra sadece kemik tarafına odaklanan bir **uzman ek** ekle
- Ek, her yerde değil; “burası kemik mi?” diye bir kapıdan geçerek devreye girsin

Aşamalar (kısa):
1. Temel model  
2. “Mükemmel kemik haritası olsaydı” deneyi (üst sınır)  
3. Gerçek hayatta kullanılacak otomatik kapı  
4. Birlikte hafif eğitim  
5. Yanlış kemik / yumuşak dokuyu koruma düzeltmeleri  

---

## Slayt 11 — Üst sınır testi geçti

Görsel: `fig08`

Anlatım:
- “Kemik yerini kusursuz bilseydik” diye bir deneme yaptık
- Bu deneme **geçti**: yani fikir umut verici
- Ama gerçek hayatta kemik yerini model tahmin etmek zorunda → iş zorlaşıyor

---

## Slayt 12 — Geliştirmede en iyi aday

Sayılar (seed 42, koruma + uzman):
- Genel hata ≈ **2 birim** iyileşme
- Kemik hatası ≈ **%6.7** iyileşme
- Yanlış kemik artışı ≈ **%4** (sınırın içinde)
- Kemik örtüşmesi artışı çok küçük (≈ 0.004)

Mesaj:  
“Kemikte ilerleme var; ama istediğimiz kadar net bir örtüşme kazanımı yok.”

---

## Slayt 13 — Saklı son test (30 hasta)

Görseller: `fig09`, `fig10`, `fig11`

Dürüst özet:
- **Kemik hatası:** 320 → 296 civarı; **30/30 hastada** daha iyi  
- **Genel hata:** neredeyse aynı (+0.09) → pratikte fark yok  
- **Yanlış kemik alanı:** arttı (kötü yön)  
- **Yumuşak doku hatası:** biraz kötüleşti  

Karar cümlesi:  
“Kemikte güçlü ve tutarlı bir kazanç var; ama tek başına ‘yayınlık güçlü iddia’ için genel kalite ve yanlış kemik kontrolü yetmiyor.”

---

## Slayt 14 — Aynı 3 hastada Faz 2 görselleri

Görsel: `visual_table_moe_3patients.png`

Sütunlar:
- Temel model  
- Ortak eğitim  
- Koruma + uzman (seed 42 / 2026 / 1337)

Yine gerçek CT ile yan yana.

---

## Slayt 15 — Farklı seed’ler ne dedi?

Görseller: `fig12`, `fig13`

Ne yaptık?
- Aynı başlangıç noktasından son adımı 3 farklı rastgele sayıyla tekrarladık

Ne gördük?
- Seed **42:** yanlış kemik ve kesinlik sınırları içinde  
- Seed **2026** ve **1337:** kemik iyileşmesi biraz daha yüksek ama yanlış kemik sınırı aşıyor  
- Kemik örtüşmesi üçünde de ≈ **0.004** — yani sorun “şans” değil, yöntemin tavanı

Dürüst not (küçük punto):  
“Üç seed’i tüm boru hattına değil, son aşamaya uyguladık.”

---

## Slayt 16 — Büyük görsel özet tablosu

Görsel: `visual_table_all_models_3patients.png`

Tek slaytta:
- 3 hasta × (MRI + gerçek CT + tüm modeller)
- “Bütün hikâye bir bakışta”

---

## Slayt 17 — Ne diyebiliriz / diyemeyiz?

**Diyebiliriz**
- Standart ince ayar, az veride güçlü bir başlangıç
- Kemik odaklı kayıp tek başına yanıltıcı olabilir
- Kemik eklemeli yaklaşım, saklı testte kemik hatasını tutarlı düşürür

**Henüz diyemeyiz**
- “Genel CT kalitesini belirgin şekilde geçtik”
- “Yanlış kemik artmadan çözdük”
- “Sonuç her rastgele başlangıçta aynı kapılardan geçiyor”

---

## Slayt 18 — Sınırlar ve sonraki adım

Sınırlar:
- Bölme tek rastgele düzenle yapıldı
- Çoklu seed yalnızca son aşamada
- Bilgisayar / bellek kısıtı

Sonraki adım:
1. “Kemik burada mı?” kapısını iyileştir (üst sınıra yaklaş)  
2. Kapılar geçilince tüm eğitimi 3 seed ile tekrarla  
3. Gerekirse hava/boşluk uzmanını ekle  

---

## Slayt 19 — Kapanış cümlesi

> Az veriyle MR’dan CT üretmede ince ayar iyi bir temel. Üzerine kemik eklemeli düzeltme, saklı testte kemik hatasını güçlü düşürüyor; ama genel kalite ve yanlış kemik kontrolü henüz güçlü bir makale iddiası için yeterli değil. Farklı seed’ler de bunu destekliyor.

Teşekkür / sorular.

---

## Yedek slaytlar

- Tüm sayı tabloları (`table01` … `table11`)
- Olgu paketleri: `outputs/four_method_compare_1BA222/`, `outputs/locked_compare_baseline_vs_joint_1BA159/`
- İstatistik orman grafiği (`fig15`)

---

## Konuşma ipuçları

1. Önce **başarısız** kemik odaklı ayarı gösterin — dinleyici güven duyar.  
2. Saklı testte “30/30 kemik kazanımı” ile “genel hata aynı”yı **aynı slaytta** tutun.  
3. Görsel tabloda hep **aynı üç hastayı** kullanın; böylece yöntemler kıyaslanır, hasta farkı karışmaz.  
4. Seed slaytında “sadece son adım” notunu unutmayın.
