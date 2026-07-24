# Sunum Konuşma Metni (slayt slayt)

**Süre hedefi:** 20–25 dk  
**Ton:** sade, dürüst, teknik jargonsuz  
**Nasıl kullan:** Her slaytta önce *Söyle* bölümünü okuyun. Köşeli parantez `[ ]` sizin için not; sesli söylemeyin.

---

## Slayt 1 — Başlık (~30 sn)

**Söyle:**

Merhaba, ben [adınız]. Bugün size az sayıda eşleşmiş hasta verisiyle beyin MR görüntüsünden yapay CT üretme çalışmamı anlatacağım. Temel sorumuz şu: Hangi eğitim yolu gerçekten işe yarıyor, ve kemik bölgelerindeki hatayı nasıl daha iyi düşürebiliriz?

---

## Slayt 2 — Neden önemli? (~1 dk)

**Söyle:**

Gerçek CT çekmek her zaman mümkün ya da istenen bir şey değil. Işın yükü var, ek çekim var, zaman var. Ama tedavi planlamasında çoğu zaman MR’a bakıyoruz; bir yandan da CT’deki gibi yoğunluk ve kemik bilgisine ihtiyaç duyuyoruz.

Bu yüzden amaç, elimizdeki MR’dan CT’ye benzeyen bir görüntü üretmek — buna yapay CT diyoruz. Zor tarafı şu: aynı hastanın hem MR’ı hem CT’si olan veri setleri sınırlı. Yani az veriyle, ama güvenilir sonuç istiyoruz.

---

## Slayt 3 — Bu çalışmada ne sorduk? (~1 dk)

**Söyle:**

Bu çalışmada üç net soru sorduk.

Birincisi: Başka bir yerde eğitilmiş hazır modeli olduğu gibi mi kullanmalıyız, sıfırdan mı eğitmeliyiz, yoksa hazır modeli kendi az verimizle ince ayar mı yapmalıyız?

İkincisi: Kemik bölgelerindeki hatayı azaltmak için modele kemik odaklı bir ek parça eklemek gerçekten işe yarar mı?

Üçüncüsü: Gördüğümüz sonuçlar rastgele başlangıca — yani seed’e — bağlı olarak bozuluyor mu? Bunu 42, 2026 ve 1337 ile kontrol ettik.

---

## Slayt 4 — Veriyi nasıl böldük? (~1 dk)

**Söyle:**

Hastaları birbirine karıştırmadan ayırdık. Otuz hastayı son test için tamamen sakladık; modele bakmadan, ayar yapmadan, en sonda bir kez ölçtük. Yirmi hastayı geliştirme sırasında doğrulama için kullandık. Eğitimi de kırk hasta ile yaptık; gerektiğinde daha büyük eğitim setlerine de baktık.

Buradaki kural çok basit: Son test setine bakıp modeli yeniden ayarlamadık. Böylece kendimizi kandırmamış oluyoruz.

---

## Slayt 5 — Nasıl ölçtük? (~1–1.5 dk)

**Söyle:**

Sonuçları birkaç açıdan ölçtük. Ortalama hata, yapay CT ile gerçek CT’nin ne kadar uzak olduğunu söylüyor — düşük olması iyi. Benzerlik skoru, görüntünün ne kadar doğal durduğuna bakıyor — yüksek olması iyi. Ayrıca özellikle kemik bölgesindeki hataya baktık. Kemik örtüşmesi, modelin çizdiği kemikle gerçek kemiğin ne kadar üst üste geldiğini ölçüyor. Yanlış kemik alanı da, kemik olmayan yere kemik çizip çizmediğini gösteriyor.

İki yöntemi karşılaştırırken aynı hastada yan yana baktık; farkın tesadüf olup olmadığını da istatistikle kontrol ettik.

---

## Slayt 6 — Faz 1: Denediğimiz dört yol (~1 dk)

**Söyle:**

İlk fazda dört yolu denedik.

Hazır model: Daha önce başka bir çalışmada eğitilmiş modeli hiç eğitmeden doğrudan denedik.  
Sıfırdan eğitim: Ağırlıkları rastgele başlatıp kendi verimizle eğittik; bunu 5, 10, 20 ve 40 hastayla tekrarladık.  
Standart ince ayar: Hazır modeli kendi verimizle yumuşakça güncelledik.  
Kemik odaklı ince ayar: Eğitime “kemikleri daha iyi çıkar” baskısı ekledik.

Hepsi aynı ölçümlerle karşılaştırıldı. Birazdan aynı üç hastada ürettikleri görüntüleri de göstereceğim.

---

## Slayt 7 — Faz 1 ana sonuç (~1.5 dk)

**[Görsel: fig01 veya fig05]**

**Söyle:**

Genel görüntü kalitesine bakınca tablo net. Hazır modeli olduğu gibi kullanmak çok kötü sonuç veriyor; ortalama hata çok yüksek. En iyi genel sonuç, 20 hastayla yaptığımız standart ince ayarda çıkıyor; ortalama hata yaklaşık 105 civarında.

İlginç bir nokta daha var: Hasta sayısını 40’a çıkarmak her zaman iyileştirme getirmiyor. Özellikle sıfırdan eğitimde 40 hastada sonuç bozulabiliyor. Yani “daha çok veri her zaman daha iyi” demek bu ortamda otomatik doğru değil.

Özet cümle: Az veride hazır modeli ince ayarlamak, sıfırdan eğitmekten daha güvenli duruyor.

---

## Slayt 8 — Kemik odaklı ayarın tuzağı (~1.5 dk)

**[Görsel: fig06; destek fig02/fig04]**

**Söyle:**

Kemik odaklı ayara ayrıca baktık çünkü ilk bakışta umut verici görünebiliyor. Kemik densitesine göre hata düşmüş gibi durabiliyor. Ama yakından bakınca model neredeyse her yere kemik çiziyor. Örtüşme skoru çöküyor, yanlış kemik alanı çok büyüyor.

Yani tek bir sayıya bakıp “kemik düzeldi” demek yanıltıcı. Kemik hatasını düşürmek, doğru yere kemik koymak demek değil. Bu negatif sonuç bizim için önemli bir ders; sonraki fazda bu tuzağa düşmemeye çalıştık.

---

## Slayt 9 — Aynı 3 hastada Faz 1 görselleri (~1.5–2 dk)

**[Görsel: visual_table_phaseA_3patients.png]**

**Söyle:**

Şimdi sayıları bir kenara bırakıp aynı üç hastaya bakalım: 1BA222, 1BA054 ve 1BA105. Solda MRI ve gerçek CT var. Sağdaki sütunlar dört yöntemin ürettiği yapay CT.

Hazır modelde hemen hemen hiçbir yapı yok. Sıfırdan eğitimde kafa şekli oluşuyor ama bulanık. Standart ince ayar gerçek CT’ye daha yakın duruyor. Kemik odaklı ayarda ise kemik abartılı, kenarlarda bozulmalar görünüyor.

Siz de bakarken şu soruyu sorun: Hangisi gerçek CT’ye daha çok benziyor? Bizim nicel sonuçlarımız da standart ince ayarı öne çıkarıyor.

---

## Slayt 10 — Faz 2 fikri (~1.5 dk)

**[Diyagram: Sonuç = temel CT + kemik bölgesinde küçük düzeltme]**

**Söyle:**

İkinci fazda yaklaşımı değiştirdik. Önce iyi bir temel model üretiyoruz. Sonra üzerine, sadece kemik tarafına odaklanan bir uzman ek ekliyoruz. Bu ek her yerde çalışmıyor; “burası kemik mi?” diye bir kapıdan geçerek devreye giriyor.

Basit formül şu: Sonuç, temel CT artı kemik bölgesindeki küçük düzeltme.

Adımlar da buna göre: temel model; “kemik yerini kusursuz bilseydik” diye üst sınır testi; gerçek hayatta kullanılacak otomatik kapı; birlikte hafif eğitim; sonra yanlış kemik ve yumuşak dokuyu koruyan düzeltmeler.

---

## Slayt 11 — Üst sınır testi geçti (~1 dk)

**[Görsel: fig08]**

**Söyle:**

İlk kritik kontrolümüz şuydu: Eğer kemik yerini kusursuz bilseydik, bu ek yaklaşım işe yarar mıydı? Bu üst sınır testi geçti. Yani fikir umut verici; potansiyel var.

Ama gerçek hayatta kemik yerini modelin kendisi tahmin etmek zorunda. Orada iş zorlaşıyor. Yani tavan yüksek, ama o tavana otomatik kapıyla ulaşmak kolay değil.

---

## Slayt 12 — Geliştirmede en iyi aday (~1 dk)

**Söyle:**

Geliştirme doğrulamasında en dengeli adayımız, koruma artı uzman modeli oldu; seed 42 ile. Genel hatada yaklaşık 2 birim iyileşme var. Kemik hatasında yaklaşık yüzde 6.7 iyileşme var. Yanlış kemik artışı yüzde 4 civarında — bu bizim koyduğumuz sınırın içinde. Ama kemik örtüşmesindeki artış çok küçük; yaklaşık 0.004.

Yani kemikte ilerleme var; fakat istediğimiz kadar net bir örtüşme kazanımı yok. Bu yüzden henüz “bitti, yayınla” demedik.

---

## Slayt 13 — Saklı son test (~2 dk)

**[Görsel: fig09; destek fig10/fig11]**

**Söyle:**

En kritik kısım: sakladığımız 30 hastalık son test.

Kemik hatası yaklaşık 320’den 296’ya iniyor. Dahası, 30 hastanın 30’unda da iyileşme var. Bu tutarlı ve istatistiksel olarak çok güçlü bir fark.

Ama genel hata neredeyse aynı; artı 0.09 gibi, pratikte fark yok. Yanlış kemik alanı artıyor — bu kötü yön. Yumuşak doku hatası da biraz kötüleşiyor.

Dürüst kararımız şu: Kemikte güçlü ve tutarlı bir kazanç var. Ama tek başına, genel kaliteyi belirgin geçtiğimizi ve yanlış kemikleri kontrol ettiğimizi iddia edecek kadar güçlü bir paket değil. Bu yüzden “güçlü makale iddiası için erken” dedik.

---

## Slayt 14 — Aynı 3 hastada Faz 2 görselleri (~1–1.5 dk)

**[Görsel: visual_table_moe_3patients.png]**

**Söyle:**

Aynı üç hastaya Faz 2 modelleriyle bakalım. Solda yine MRI ve gerçek CT. Sonra temel model, ortak eğitim, ve koruma artı uzman — seed 42, 2026 ve 1337.

Gözle bakınca seed’ler birbirine oldukça yakın duruyor. Farklar daha çok sayılarda ve karar kapılarında çıkıyor: biraz daha iyi kemik iyileşmesi karşılığında yanlış kemik sınırını aşıp aşmamak.

---

## Slayt 15 — Farklı seed’ler ne dedi? (~1.5–2 dk)

**[Görsel: fig12 ve/veya fig13]**

**Söyle:**

Dayanıklılığı ölçmek için aynı başlangıç noktasından son adımı üç farklı seed ile tekrarladık.

Seed 42, yanlış kemik ve kesinlik sınırlarının içinde kalan tek koşu. Seed 2026 ve 1337’de kemik iyileşmesi yüzde 7’nin biraz üzerine çıkıyor; ama yanlış kemik artışı da yüzde 5 sınırını aşıyor. Kemik örtüşmesi ise üçünde de yaklaşık 0.004’te sıkışıyor.

Bu bize şunu söylüyor: Darboğaz büyük ihtimalle şans değil; “kemik burada mı?” kapısının kalitesi. Bir dürüst not: Üç seed’i tüm eğitim zincirine değil, son aşamaya uyguladık.

---

## Slayt 16 — Büyük görsel özet (~1 dk)

**[Görsel: visual_table_all_models_3patients.png]**

**Söyle:**

Bu slayt bütün hikâyeyi bir bakışta topluyor: aynı üç hasta, MRI, gerçek CT ve konuştuğumuz tüm modeller. Soldan sağa gittikçe yöntemin nasıl değiştiğini, başarısız hazır modeli, standart ince ayarı ve kemik eklemeli aileyi yan yana görebilirsiniz.

---

## Slayt 17 — Ne diyebiliriz / diyemeyiz? (~1 dk)

**Söyle:**

Bugün diyebiliriz ki: Az veride standart ince ayar güçlü bir başlangıç. Sadece kemik odaklı kayıp kullanmak yanıltıcı olabilir. Kemik eklemeli yaklaşım, saklı testte kemik hatasını tutarlı düşürüyor.

Henüz diyemeyiz ki: Genel CT kalitesini belirgin şekilde geçtik. Yanlış kemik artmadan çözdük. Ya da her rastgele başlangıçta aynı karar kapılarından geçiyoruz.

Bu ayrım bilinçli; abartmamak istiyoruz.

---

## Slayt 18 — Sınırlar ve sonraki adım (~1 dk)

**Söyle:**

Sınırlarımız da açık: Hasta bölmesi tek bir rastgele düzenle yapıldı. Çoklu seed yalnızca son aşamada denendi. Donanım da 8 GB’lık bir kartla sınırlıydı.

Sonraki adım net: Önce “kemik burada mı?” kapısını iyileştirip üst sınıra yaklaşmak. Kapılar geçilince tüm eğitimi üç seed ile tekrarlamak. Gerekirse hava veya boşluk için ayrı bir uzman eklemek.

---

## Slayt 19 — Kapanış (~45 sn)

**Söyle:**

Özetlemek gerekirse: Az veriyle MR’dan CT üretmede ince ayar iyi bir temel. Üzerine kemik eklemeli düzeltme, saklı testte kemik hatasını güçlü ve tutarlı düşürüyor. Ama genel kalite ve yanlış kemik kontrolü henüz güçlü bir makale iddiası için yeterli değil. Farklı seed’ler de bu tabloyu destekliyor.

Dinlediğiniz için teşekkür ederim. Sorularınız varsa memnuniyetle yanıtlarım.

---

## Soru gelirse — kısa hazır cevaplar

**“Neden 20 hasta 40’tan iyi?”**  
Bu ortamda daha fazla veri otomatik iyileşme getirmedi; sıfırdan 40’ta bozulma da gördük. İnce ayarda 20 en iyi genel noktaydı.

**“Neden soft tissue biraz kötüleşti?”**  
Kemik düzeltmesi eklenince kapı her zaman mükemmel değil; yumuşak dokuya hafif sızıntı olabiliyor. Bunu bilinçli olarak ölçüp raporladık.

**“Neden soft paper claim demediniz?”**  
Çünkü genel hata neredeyse aynı kaldı, yanlış kemik arttı, örtüşme kazancı çok küçük. Tek metrikte kazanmak yeterli değil.

**“Seed’i neden sadece sonda yaptınız?”**  
Önce karar kapılarını geçmek istedik. Henüz geçmedik; tüm zinciri 3 seed ile koşturmak pahalı ve erken olurdu.

**“Klinik kullanıma hazır mı?”**  
Hayır. Araştırma aşamasında; özellikle yanlış kemik ve genel kalite kapıları kapanmadan klinik iddia doğru olmaz.

---

## Tempo kartı (toplam ~22 dk)

| Slayt | Süre |
|------:|-----:|
| 1–3 | 2.5 dk |
| 4–5 | 2.5 dk |
| 6–9 Faz 1 | 6 dk |
| 10–14 Faz 2 | 6.5 dk |
| 15–16 seed + özet | 2.5 dk |
| 17–19 kapanış | 2.5 dk |

Geri kalırsanız kısaltılabilecek slaytlar: **9** (görsele 30 sn), **14** (görsele 30 sn), **16** (atlayıp 19’a bağlayın).
