# Görüntü İşleme Tabanlı Akıllı Lösemi Tarama ve Tanı Destek Sistemi

Mikroskobik kan yayması görüntülerinden beyaz kan hücresi çekirdeklerini bulan ve her hücreyi
**ALL** (akut lenfoblastik lösemi), **AML** (akut miyeloid lösemi) veya **Normal** olarak sınıflandıran
bir tarama ve tanı destek sistemi. Sistem yalnızca klasik görüntü işleme ve klasik makine öğrenmesi
yöntemleriyle çalışır; derin öğrenme kullanılmaz. Her aşamada alternatif yöntemler ölçülerek karşılaştırılmış,
seçimler sayısal gerekçelere dayandırılmıştır.

![Analiz sayfası](docs/ekranlar/analiz_sonuc.png)
*Tek görüntü sonucu: PDF butonlu sonuç başlığı, yarım daire risk göstergeli özet kartı, sınıf renkli hücre konturları ve hücre dağılımı halka grafiği.*

## Öne çıkanlar

- **4 veri kaynağı / 3 ülke:** Kaggle, ALL-IDB (İtalya), Münih (Almanya) ve LeukemiaAttri (Pakistan); dış doğrulama ve
  laboratuvar dışarıda bırakma (LOSO) ile ölçüldü.
- **Kaggle kilitli test, görüntü makro F1 0.967** (tüm görüntüler; hücre bulunanlarda 0.985).
- **Hasta düzeyinde ALL/AML 0.871** (deneysel; iç içe CV, 31 hastada 27 doğru).
- **Sızıntı tespiti ve düzeltmesi:** aynı ALL-IDB yaymasının türevleri bulundu, test seti kaynak gruplarına göre yeniden
  ayrıldı ([ayrıntı](#sızıntı-tespiti-ve-düzeltme)).
- **PDF rapor ve Streamlit arayüzü:** tek görüntü ve hasta modu, risk göstergesi, model seçimi.

## Ekran görüntüleri

<table>
<tr>
<td width="50%" valign="top"><img src="docs/ekranlar/analiz_hucreler.png" alt="Hücre ayrıntısı" width="100%"><br><sub>Aşama ayrıntıları → Hücreler: her çekirdeğin kırpımı, tahmin edilen sınıfı ve olasılığı.</sub></td>
<td width="50%" valign="top"><img src="docs/ekranlar/hasta_modu.png" alt="Hasta modu" width="100%"><br><sub>Hasta modu (3 hazır örnek): birleşik hasta risk özeti, görüntü başına tablo ve hücre dağılımı.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/ekranlar/hasta_deneysel.png" alt="Hasta modu, deneysel bölüm" width="100%"><br><sub>Ek analiz kartı açık (blast_tipi_v1, varsayılan kapalı): iki AML örneğiyle hasta sonucu, deneysel blast tipi ve doğrulama sınırlarını anlatan uyarı kutusu.</sub></td>
<td width="50%" valign="top"><img src="docs/ekranlar/performans.png" alt="Model performansı" width="100%"><br><sub>Model Performansı: üç modelin özeti ve LeukemiaAttri TEST'te v2 / v4 anormal hücre tespiti grafiği.</sub></td>
</tr>
</table>

| Öne çıkan sonuç (sızıntısız kilitli test seti) | Değer |
|---|---:|
| Görüntü düzeyi makro F1 (hücre bulunan / tüm görüntüler) | **0.985** / 0.967 |
| Lösemi hücresi (ALL + AML) duyarlılığı | **%98.2** |
| Hücre düzeyi makro F1 | 0.949 |

*Test seti, aynı ALL-IDB kaynak yaymasından türeyen görüntüler tek grupta toplanarak ayrıldı
([sızıntı tespiti ve düzeltme](#sızıntı-tespiti-ve-düzeltme)).*

> [!WARNING]
> **Bu sistem araştırma ve eğitim amaçlı bir prototiptir; klinik teşhis aracı değildir.**
> Ürettiği sınıflandırma, risk skoru ve raporlar tıbbi karar için kullanılamaz.

## İçindekiler

- [Öne çıkanlar](#öne-çıkanlar)
- [Ekran görüntüleri](#ekran-görüntüleri)
- [Pipeline](#pipeline)
- [Veri seti](#veri-seti)
- [Yöntem](#yöntem)
- [Sonuçlar](#sonuçlar)
- [Kısıtlar ve ileride yapılacaklar](#kısıtlar-ve-ileride-yapılacaklar)
- [Kurulum ve kullanım](#kurulum-ve-kullanım)
- [Proje yapısı](#proje-yapısı)
- [Kaynakça](#kaynakça)

## Pipeline

```mermaid
flowchart LR
    A[Kan yayması<br/>görüntüsü] --> B[Ön işleme<br/>dolgu maskesi, renk normalizasyonu,<br/>Lab b*, medyan, CLAHE]
    B --> C{Segmentasyon}
    C --> C1[Otsu]
    C --> C2[K-means]
    C --> C3[Watershed]
    C1 & C2 & C3 --> D[Hücre çıkarma<br/>çekirdek + çevresi]
    D --> E[Öznitelik çıkarma<br/>şekil, renk, GLCM doku]
    E --> F[Sınıflandırma<br/>ALL / AML / Normal]
    F --> G[Risk skoru<br/>ve PDF rapor]
```

- Sınıflandırma hücre düzeyinde yapılır. Görüntünün sonucu, hücre olasılıklarının ortalamasından elde edilir.
- **Risk skoru**, görüntüdeki anormal (ALL veya AML) hücre oranıdır. Raporda baskın lösemi tipi de yer alır.
- Sistem hastanın yaşını tahmin etmez. ALL'ın çoğunlukla çocuklarda, AML'nin yetişkinlerde görülmesi
  yalnızca klinik arka plan bilgisidir.

## Veri seti

> **Not:** Bu klasörde veri setlerinin kendisi yoktur. Veri setleri aşağıdaki bağlantılardan indirilip `data/raw/`
> altına yerleştirilmelidir.

| Veri seti | Kaynak (ülke) | Bağlantı | Projede kullanımı |
|---|---|---|---|
| **Leukemia Types** (Kaggle) | Belirtilmemiş | https://www.kaggle.com/datasets/sheikhlubna/leukemia-types | Ana veri seti: eğitim ve kilitli test (ALL, AML, Healthy; 1800 görüntü) |
| **ALL-IDB** (ALL-IDB1, ALL-IDB2) | Milano Üniversitesi (İtalya) | https://scotti.di.unimi.it/all/ | Kaggle görüntülerinin kaynak tespiti, dış doğrulama, çok merkezli eğitim. Erişim, sayfadaki form doldurulup gönderilerek alınır. |
| **AML-Cytomorphology_LMU** (Münih) | LMU Münih Üniversite Hastanesi (Almanya) | https://doi.org/10.7937/tcia.2019.36f5o9ld | Dış doğrulama ve çok merkezli eğitim (miyeloblast, lenfosit, nötrofil). Lisans: CC BY 3.0 |
| **LeukemiaAttri** (MICCAI 2024) | ITU Lahor, Chughtai Lab (Pakistan) | https://github.com/intelligentMachines-ITU/Blood-Cancer-Dataset | H_100X_C1 alt kümesi (47 hasta): laboratuvardan bağımsız ALL/AML değerlendirmesi ve hasta düzeyi tanı |

### Ana veri seti: Kaggle Leukemia Types

- **Kaynak:** Kaggle — [Leukemia Types](https://www.kaggle.com/datasets/sheikhlubna/leukemia-types) (`sheikhlubna/leukemia-types`).
  Veri setinden yalnızca üç klasör kullanılır:

  | Kaggle klasörü | Projedeki klasör | Sınıf |
  |---|---|---|
  | `acute_lymphocytic` | `data/raw/ALL` | ALL |
  | `acute_myeloid` | `data/raw/AML` | AML |
  | `healthy_blood_cell` | `data/raw/Healthy` | Normal (Healthy) |

- **Kopya tespiti.** Veri setinde aynı kaynak görüntünün augmentasyonları (döndürme, aynalama, renk kaydırma,
  kırpma) ve birebir kopyaları var.
  - Birebir kopyalar MD5 ile bulundu.
  - Neredeyse aynı kopyalar için önce döndürme ve aynalamaya dayanıklı pHash ile aday çiftler seçildi, sonra
    bu adaylar ORB + RANSAC eşleştirmesiyle doğrulandı.
  - Kopyalar aynı `grup_id` altında toplandı. Eğitim/test ayrımı bu gruplara göre yapılır.

  | Sınıf | Görüntü | Birebir fazlalık (MD5) | Kopyası olan görüntü | **Benzersiz grup** | En büyük grup |
  |---|---:|---:|---:|---:|---:|
  | ALL | 600 | 19 | 268 | **421** | 11 |
  | AML | 600 | 112 | 477 | **163** | 38 |
  | Normal | 600 | 84 | 451 | **248** | 24 |
  | Toplam | 1800 | 215 | 1196 | **832** | — |

  - Toplam 354 birebir ve 5 566 neredeyse aynı kopya çifti bulundu. Hiçbiri sınıflar arası değil.
  - Sınıflar 600'er görüntüyle dengeli görünüyor, ama AML'de yalnızca 163 benzersiz kaynak var.

- **Görüntü tipi.** Görüntüler iki büyütmede çekilmiş: çok hücreli yayma ve tek hücreli yakın çekim.
  - Yakın çekim sayıları: ALL 290, AML 30, Normal 0.
  - Bu dağılım bir kısayol riski taşır: model lösemi tipi yerine büyütmeyi öğrenebilir. Bu risk öznitelik
    ve sınıflandırma aşamalarında ayrıca test edildi.

![Sınıf dağılımı](outputs/dataset/sinif_dagilimi.png)
*Her sınıfta 600 görüntü var, ama kopyalar gruplandığında benzersiz kaynak sayısı 163 ile 421 arasına düşüyor.*

**Veriyi edinme:** Veri dosyaları lisans ve boyut nedeniyle repoya eklenmemiştir (`data/` klasörü `.gitignore`
içindedir). Veri setini Kaggle sayfasından indirip yukarıdaki üç klasörü `data/raw/` altına yerleştirin. Kaggle
CLI ile:

```bash
kaggle datasets download -d sheikhlubna/leukemia-types --unzip -p indirilen/
# acute_lymphocytic → data/raw/ALL, acute_myeloid → data/raw/AML, healthy_blood_cell → data/raw/Healthy
```

> **Kısıt:** Veri setinin klinik kaynağı (hastane, mikroskop, boyama protokolü, hasta sayısı) belirtilmemiştir.
> Görüntülerin bağımsız hastalardan gelip gelmediği doğrulanamaz. Karşılaştırma sonucunda ALL görüntülerinin %47'si
> ve normal görüntülerin %56'sı açık ALL-IDB veri setinden (ALL-IDB1 yaymaları, ALL-IDB2 hücre kırpımları) türetilmiş
> çıktı. AML'nin hiçbir görüntüsü ALL-IDB'de bulunamadı.

## Yöntem

### 1. Ön işleme

Görüntüler en-boy oranı korunarak 256x256'ya getirilir. Döndürme augmentasyonlarından kalan siyah ve koyu renkli
köşeler bir **dolgu maskesiyle** tüm hesaplardan dışlanır. Renk normalizasyonu yalnızca **zemin**
(eritrosit + plazma) istatistiklerine dayanır: L\* çarpımsal, a\*/b\* toplamsal olarak hizalanır. Bu sayede zemin
rengi tutarlı hâle gelir (zemin b\* std 7.4 → 1.3), ama çekirdek−zemin farkı değişmez.

Klasik Reinhard yöntemi (tüm piksellerin ortalaması ve std'si) bu veri setinde uygun değil. Bir görüntünün renk
std'si boyadan çok içerikten etkileniyor: AML yaymaları çekirdekle dolu, normal yaymalarda neredeyse hiç
çekirdek yok. Bu yüzden Reinhard normal görüntülerin rengini ×4.7 geriyor ve bu görüntülerdeki çekirdek
piksellerinin %100'ü RGB gamutunda kırpılıyor. Sonuçta sınıfa bağlı, yapay bir ipucu oluşuyor.

Çekirdek kanalı 11 aday arasından seçildi. Ölçüt, çekirdek ile arka plan arasındaki Fisher oranı
(89 görüntünün medyanı):

| Kanal | Fisher | Fisher ALL | Fisher AML | Fisher Normal |
|---|---:|---:|---:|---:|
| **Lab b\* (ters, seçilen)** | **22.9** | **23.6** | **17.9** | **36.9** |
| B−G | 18.9 | 21.7 | 14.9 | 29.5 |
| Lab a\* | 14.7 | 15.1 | 11.1 | 19.8 |
| HSV S | 14.2 | 14.0 | 10.1 | 24.5 |
| Gri | 8.8 | 10.1 | 5.3 | 13.6 |

Mor çekirdek b\* kanalında mavidir. Pembe eritrosit ve plazma bu kanalda nötrdür, yani kanal yalnızca çekirdeğe
tepki verir. Kanala sonra **medyan 5x5** filtre uygulanır: gürültüyü %38 azaltır ve sınır gradyanının %94'ünü
korur. Ardından **CLAHE** gelir (clipLimit 1.0, 64 px karo). Bu ayar, gürültüyü düşük tutarken genel ayrışmayı
korudu (Fisher 18.2). 16 px karo genel ölçümde başa baş çıktı (18.3), ama yakın çekimlerde ayrışmayı daha çok
düşürdü (20.4'e karşı 30.3).

![Ön işleme aşamaları](outputs/preprocessing/pipeline_ornekleri.png)
*Her sınıftan üç örnekte ön işleme aşamaları: orijinal → 256x256 → geçerli piksel maskesi → renk normalizasyonu → ters Lab b\* → medyan → CLAHE.*

### 2. Segmentasyon

Üç yöntem uygulandı: **Otsu** eşikleme, Lab uzayında **K-means** (k = 3) ve marker kontrollü **Watershed**.
Görüntüler farklı büyütmelerde olduğu için tüm boyut parametreleri, her görüntüde tahmin edilen **eritrosit
çapına** oranlandı. Elle işaretlenmiş maske olmadığından yöntemler etiket gerektirmeyen altı ölçütle karşılaştırıldı
(her sınıftan 30 farklı gruptan görüntü):

| Yöntem | Sınır gradyanı ↑ (yayma) | Fisher ↑ (yayma) | Birleşik çekirdek ↓ (yayma) | Boş görüntü ↓ (yayma) | Sınıf tutarsızlığı ↓ (yayma) | **Nihai sıra skoru** ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Otsu | **144.5** | 16.0 | 0.072 | **%0** | 0.161 | 2.12 |
| **K-means (seçilen)** | 135.8 | **20.7** | 0.069 | %2.6 | **0.134** | **1.75** |
| Watershed | **144.5** | 16.0 | **0.067** | **%0** | 0.163 | 2.12 |

Nihai skor, yayma ve yakın çekim için ayrı ayrı hesaplanan ortalama sıraların ortalamasıdır. K-means bu skorda
öne çıktı. Asıl üstünlüğü yoğun AML yaymalarında görülüyor: Otsu ve Watershed yalnızca b\* kanalına dayandığı için
blastların mavimsi sitoplazması üzerinden çekirdekleri birleştiriyor. K-means parlaklık bilgisini de kullandığı
için koyu çekirdeği daha açık sitoplazmadan ayırabiliyor. Zayıf yanı ise çekirdeğin görüntünün çok küçük bir kısmını
kapladığı normal yaymalarda bazen hiç hücre bulamaması.

![Segmentasyon yöntemlerinin karşılaştırması](outputs/segmentation/yontem_karsilastirma.png)
*Üç yöntemin bulduğu çekirdek konturları; her renk ayrı bir çekirdeği gösteriyor.*

### 3. Öznitelik çıkarma

Her hücreden **58 öznitelik** çıkarıldı:

| Grup | Sayı | İçerik |
|---|---:|---|
| Şekil | 11 | alan/d², çevre/d, dairesellik, eksantrisite, solidity, extent, eksenler, eksen oranı, lob sayısı, girinti derinliği |
| Renk | 28 | Çekirdek ve çekirdek çevresi halkası için Lab/HSV ortalama ve std (H dairesel), çekirdek − halka farkı (ΔL\*, Δa\*, Δb\*, ΔE) |
| Doku | 19 | GLCM: contrast, dissimilarity, homogeneity, energy, correlation, ASM (d = 1, 2, 3; 4 açının ortalaması), entropi |

**Ölçek normalizasyonu.** Yakın çekimlerde aynı çekirdek yaymadakinden ~40 kat fazla piksel kaplar ve yakın
çekimlerin neredeyse tamamı ALL sınıfındadır. Bu yüzden ham piksel ölçüleri "ALL"ı değil, "büyütmeyi" öğretir.
Bunu önlemek için boyut ölçüleri eritrosit çapına (d) oranlandı. Ayrıca her hücre, eritrosit çapı 10 px olacak
şekilde ortak bir ölçeğe yeniden örneklendi. Ham piksel ölçüleri, görüntü tipi, konum ve N/C oranı öznitelik olarak
kullanılmadı.

Kısayol testinde, tek bir ölçüyle görüntü tipini tahmin eden bir model kuruldu (grup bazlı çapraz doğrulama):

| Ölçü | Görüntü tipi tahmini ROC AUC |
|---|---:|
| Çekirdek alanı (ham piksel) | 0.99 |
| Çekirdek alanı / eritrosit çapı² | **0.46** |
| GLCM contrast, yerel ölçek | 0.95 |
| GLCM contrast, referans ölçek | **0.57** |

![Ölçek normalizasyonu](outputs/features/olcek_normalizasyonu.png)
*Ham piksel alanı yayma ve yakın çekimi neredeyse kusursuz ayırıyor (AUC 0.99); eritrosit çapına oranlanmış alan bu bilgiyi taşımıyor (AUC 0.46).*

### 4. Sınıflandırma

- **Kaynak bazlı ayrım.** Görüntüler `StratifiedGroupKFold` ile ayrıldı (grup = `kaynak_grup_id`). Bu grup, Adım 1'in
  kopya gruplarını aynı ALL-IDB yaymasına bağlanan tüm türevlerle birleştirir: tam boy, 256x256'ya sıkıştırılmış ve
  kırpılmış hâller ile o yaymadan kesilmiş hücre kırpımları. Aynı kaynağın türevleri hiçbir zaman hem eğitimde hem
  testte bulunmaz. Kod bunu her çalıştırmada doğrular.
- **Kilitli test seti.** Görüntülerin %20'si (361 görüntü) bir kez ayrılıp dosyaya yazıldı (`veri_bolumu_v2.csv`).
  - Model, hiperparametre, öznitelik kümesi ve segmentasyon seçimlerinin tamamı yalnızca geliştirme setinde
    (1 439 görüntü), 5 katlı grup çapraz doğrulamayla yapıldı.
  - Test seti yalnızca son değerlendirmede, bir kez kullanıldı.
- **Modeller.** Yalnızca klasik makine öğrenmesi (scikit-learn) kullanıldı: lojistik regresyon, k-NN, SVM (RBF),
  Random Forest ve gradyan artırma (HistGradientBoosting).
  - Hücrelerin %77'si AML olduğu için sınıf ağırlıkları dengelendi.
  - Birincil ölçüt makro F1.
- **Görüntü düzeyi karar.** Hücre olasılıkları ortalanır. Görüntüde tam hücre varsa, görüntü kenarına değen
  (kesik) hücreler bu ortalamaya katılmaz.

## Sonuçlar

### Model karşılaştırması

Geliştirme seti, 5 katlı kaynak grubu çapraz doğrulaması. Tabloda her modelin en iyi yapılandırması var:

| Model | En iyi parametre | Hücre makro F1 (± kat std) | Dengeli doğruluk | Normal duyarlılığı | Görüntü makro F1 |
|---|---|---:|---:|---:|---:|
| **Gradyan artırma (HGB)** | lr 0.1, 300 iterasyon | **0.903 ± 0.089** | **0.937** | 0.915 | **0.952** |
| Random Forest | yaprak ≥ 1 | 0.889 ± 0.054 | 0.886 | 0.782 | 0.901 |
| SVM (RBF) | C = 30 | 0.887 ± 0.106 | 0.933 | 0.920 | 0.947 |
| k-NN | k = 5 | 0.867 ± 0.088 | 0.909 | 0.860 | 0.932 |
| Lojistik regresyon | C = 10 | 0.845 ± 0.089 | 0.925 | 0.937 | 0.941 |

![Model karşılaştırması](outputs/classification/model_karsilastirma_v2.png)
*Her modelin en iyi yapılandırması; hata çubukları hücre makro F1'in katlar arası standart sapması.*

Seçilen model gradyan artırma (HGB). SVM ile farkı katlar arası sapmadan küçük, ama HGB hem hücre hem görüntü
düzeyinde en üst grupta. Random Forest ve k-NN, normal hücreleri çoğunluk sınıfı AML'ye kaydırıyor.

### Kilitli test seti

| Düzey | n | Doğruluk | Makro F1 | Duyarlılık ALL | Duyarlılık AML | Duyarlılık Normal |
|---|---:|---:|---:|---:|---:|---:|
| Hücre (kenara değmeyen) | 2 666 | 0.974 | **0.949** | 0.980 | 0.974 | 0.961 |
| Hücre (tümü) | 3 587 | 0.966 | 0.927 | 0.960 | 0.970 | 0.935 |
| Görüntü (hücre bulunan) | 348 | 0.986 | **0.985** | 1.000 | 0.992 | 0.963 |
| Görüntü (tümü; hücre bulunamayan = hata) | 361 | 0.950 | 0.967 | 0.983 | 0.992 | 0.875 |

- Lösemi hücrelerinin %98.2'si anormal olarak işaretlendi. Hücre bulunan 348 görüntüden yalnızca 5'i yanlış
  sınıflandı: 4 normal → AML (her birinde 1-2 hücre) ve 1 AML → normal.
- Geliştirme CV'siyle tutarlı: hücre makro F1 0.903 → 0.949, görüntü (tümü) 0.952 → 0.967. Test seti küçük
  (sınıf başına ~120 görüntü); ±0.02'lik farklar gürültü düzeyinde.
- 13 test görüntüsünde (11 normal) hiç hücre bulunamadı; K-means'in kapsama sorunu sürüyor.

![Test seti karışıklık matrisleri](outputs/evaluation/test_karisiklik_matrisleri_v2.png)
*Kilitli test setinde hücre ve görüntü düzeyi karışıklık matrisleri (satır gerçek sınıf, sütun tahmin; hücrelerde sayı ve satır yüzdesi).*

### Sızıntı tespiti ve düzeltme

İlk kilitli test seti Adım 1'in kopya gruplarına (`grup_id`) göre ayrılmıştı. Kaggle görüntüleri ALL-IDB ile
karşılaştırıldığında, aynı ALL-IDB1 yaymasının bazı türevlerinin farklı gruplara düştüğü görüldü. Bu türevler en-boy
oranı bozularak 256x256'ya sıkıştırılmış hâller, kırpımlar ve o yaymadan kesilmiş hücre kırpımlarıydı. Bu yüzden eski
test setindeki ALL görüntülerinin 44/120'sinin, normal görüntülerin 63/120'sinin kaynağı eğitimde de vardı.

| Değerlendirme | Hücre makro F1 | Görüntü makro F1 (hücre bulunan) | Görüntü makro F1 (tümü) |
|---|---:|---:|---:|
| Eski model, eski test (tümü, sızıntılı) | 0.958 | 0.968 | 0.952 |
| Eski model, eski testin yalnız sızıntısız görüntüleri | 0.959 | 0.974 | 0.958 |
| **Yeni model, yeni sızıntısız test** | **0.949** | **0.985** | **0.967** |

![Sızıntı düzeltmesi: eski ve yeni sonuçlar](outputs/evaluation/sizinti_karsilastirma.png)
*Eski ve yeni test sonuçları ile iki ayrımın geliştirme CV'si (HGB).*

- Sızıntı eski test skorunu ölçülebilir biçimde şişirmemiş. Yine de ayrım kaynak gruplarıyla yeniden kuruldu ve model
  yeniden eğitildi. Seçilen model değişmedi.
- Geliştirme CV'si hücre düzeyinde 0.924'ten 0.903'e indi; eski CV katları da aynı sızıntıyı taşıyordu.
- **Kaynak kısayolu.** Öznitelikler, görüntünün ALL-IDB kaynaklı olup olmadığını sınıf içinde kısmen ele veriyor
  (grup bazlı CV, ROC AUC 0.68-0.85). Ancak model ALL ve normal hücreleri iki kaynakta da aynı düzeyde ayırıyor
  (CV, görüntü doğruluğu: ALL %99 / %98, normal %95 / %94; ALL-IDB / kaynağı bilinmeyen). ALL-IDB'nin kendi içinde iki
  sınıf da bulunduğu için bu ayrım kaynaktan gelemez.

### Segmentasyon yönteminin sınıflandırmaya etkisi

Aynı model ve aynı çapraz doğrulama katlarıyla üç segmentasyon yönteminin öznitelikleri karşılaştırıldı (ilk ayrımla,
`grup_id`; bu deney yeni ayrımla tekrarlanmadı):

| Yöntem | Hücre makro F1 | Görüntü makro F1 (hücre bulunan) | Kapsama | Görüntü makro F1 (tümü) |
|---|---:|---:|---:|---:|
| K-means | 0.924 ± 0.041 | **0.976** | 0.956 | 0.954 |
| Otsu | **0.928 ± 0.029** | 0.968 | **0.988** | 0.962 |
| Watershed | 0.912 ± 0.038 | 0.969 | **0.988** | **0.963** |

![Segmentasyon yöntemine göre sınıflandırma](outputs/classification/segmentasyon_karsilastirma.png)
*Kapsama: en az bir hücre bulunan görüntülerin oranı.*

Farkın kaynağı kapsama. K-means, geliştirme setindeki normal görüntülerin %11'inde hiç çekirdek bulamıyor.
İki yöntemin de hücre bulduğu görüntülerde ise K-means biraz önde. Farklar katlar arası sapma düzeyinde olduğundan
K-means korundu.

### Öznitelik ablasyonu

| Öznitelik kümesi | Sayı | Hücre makro F1 | Görüntü makro F1 |
|---|---:|---:|---:|
| Tümü | 58 | **0.903** | 0.952 |
| Yalnız şekil | 11 | 0.526 | 0.605 |
| Yalnız renk | 28 | 0.876 | 0.941 |
| Yalnız doku | 19 | 0.663 | 0.712 |
| Şekil + doku (renksiz) | 30 | 0.732 | 0.784 |
| Şekil + renk | 39 | 0.905 | **0.953** |

![Öznitelik ablasyonu](outputs/classification/oznitelik_ablasyonu_v2.png)
*Seçilen modelin farklı öznitelik gruplarıyla geliştirme setindeki başarısı (birleşimler dahil, kaynak gruplu ayrım).*

Bilginin çoğu renk özniteliklerinde. Şekil ve doku tek başına zayıf, ama renge eklendiklerinde başarıyı
0.876'dan 0.903'e çıkarıyor. "Şekil + renk" ile "Tümü" arasındaki fark katlar arası sapmanın çok altında olduğu için
58 özniteliğin tamamı korundu. Renk baskınlığı kısmen biyolojik farklardan kaynaklanabilir: ALL çekirdekleri
belirgin şekilde daha koyu. Ancak sınıfların farklı laboratuvar ya da boyama protokollerinden gelmesinden de
kaynaklanıyor olabilir; bu ihtimal dışlanamaz.

**Kısayol kontrolü.** 58 öznitelik birlikte kullanıldığında görüntü tipi hâlâ okunabiliyor (ALL içinde ROC AUC 0.97-0.98).
Ancak yakın çekimler hiç görülmeden eğitilen bir model, yayma görüntülerinde aynı başarıyı verdi (makro F1 0.920'ye
karşı 0.922). Yani model yayma görüntülerinde büyütme ipucuna dayanmıyor.

### Dış doğrulama

Model, eğitimde hiç görülmemiş iki veri setinde sınandı. **Kaggle'daki başarı başka merkezlere genellenmiyor.**

| Veri seti | n | Sonuç (mevcut model) |
|---|---:|---|
| ALL-IDB, eğitimde görülmemiş görüntüler (ALL + sağlıklı) | 121 | Lösemi duyarlılığı **0.92**, özgüllük **0.43**; ALL hastalarının 75 görüntüsünden 68'i **AML** olarak tiplendi |
| Münih AML veri seti (Matek ve ark. 2019), TEST | 540 | Miyeloblast → AML %92; ama lenfositlerin %96'sı ve nötrofillerin %100'ü de AML. Dengeli doğruluk **0.32** (şans 0.33) |

- **Sebep: çekim kaynağı ile sınıfın karışması.** Kaggle'da AML görüntüleri, ALL ve sağlıklı görüntülerden (yaklaşık
  yarısı ALL-IDB) farklı bir kaynaktan geliyor: parlak zemin (L\* ≈ 92'ye karşı ≈ 60) ve doygun mor çekirdek. Münih
  görüntüleri de aynı karakterde. Model bu kaynak imzasını "AML" olarak öğrenmiş. Ölçek, segmentasyon ve görüntü
  tipi kısayolu ayrı ayrı incelendi; ana sebep değiller.
- **ALL-IDB2 sağlıklı yakın çekimleri** çoğunlukla "Yüksek" çıkıyor. Görüntülerin %89'unda tek hücre var, bu yüzden
  risk skoru yalnızca 0 ya da 1 olabiliyor. Ayrıca Kaggle'da hiç sağlıklı yakın çekim yok.
- **Düzeltme denemeleri:** ölçek uyarlaması, Macenko boya normalizasyonu, renk artırması ve göreli renk öznitelikleri.
  Münih AYAR kısmında dengeli doğruluğu en fazla 0.33'ten 0.35'e çıkardı; TEST'te +0.01. Seçim kuralı önceden
  sabitlendi ve Münih TEST'e yalnızca en sonda bakıldı.
- **Ek deney (dış doğrulama değil):** Münih AYAR'ın 360 hücresi eğitime eklenince Münih TEST dengeli doğruluğu
  **0.91**'e çıkıyor, Kaggle testi değişmiyor (görüntü F1 0.967). Sorun model kapasitesinde değil, tek kaynaklı eğitim
  verisinde.
- **Kaynak ön kontrolü:** Münih'in 15.731 görüntüsü Kaggle'la görüntü ve hücre düzeyinde, pozitif ve negatif
  kontrollerle karşılaştırıldı. Örtüşme kanıtı bulunmadı; ihtiyaten 14 görüntü dışlandı.
- **Varsayılan model değiştirilmedi.** Ayrıntılar: `docs/sunum_notlari.md` (Adım 8) ve `outputs/external/`.

![Münih TEST karışıklık matrisi](outputs/external/munih_test_karisiklik_mevcut.png)
*Münih TEST görüntülerinde mevcut modelin merkez hücre tahminleri (görüntüler: Matek ve ark. 2019, CC BY 3.0).*

### Çok merkezli eğitim ve laboratuvar dışarıda bırakma

Kaggle, ALL-IDB ve Münih birlikte kullanıldı ve başarı **laboratuvar dışarıda bırakma (LOSO)** ile ölçüldü: her katta
test laboratuvarı eğitime hiç girmez (kodla doğrulandı). Mevcut 58 özniteliğe 15 biyolojik öznitelik eklendi (nükleol,
sitoplazma granülerliği, çok ölçekli kromatin dokusu, çekirdek kenar düzensizliği). Kaynak dengesi için kaynak × sınıf
başına ağırlık tavanı (1000 hücre) kullanıldı. Hiperparametreler her katın kendi eğitim verisinde seçildi; seçim
kuralı sonuçlardan önce sabitlendi.

| Yapılandırma | A: ALL-IDB ALL→ALL | A: Healthy özgüllük | B: Münih dengeli doğ. | C: Kaggle test görüntü F1 |
|---|---:|---:|---:|---:|
| Mevcut model | 0.027 | 0.435 | 0.320 | 0.967 |
| Çok merkezli, 58 öznitelik (seçilen) | 0.067 | 0.283 | 0.333 | 0.961 |
| Çok merkezli + biyolojik | 0.040 | 0.326 | 0.322 | 0.967 |
| + kaynak AUC ≥ 0.90 öznitelikler çıkarılmış | 0.027 | 0.717 | 0.337 | 0.956 |

*Kat A: Kaggle (ALL-IDB kaynaklılar hariç) + Münih → ALL-IDB. Kat B: Kaggle + ALL-IDB → Münih TEST. Kat C: üçü →
Kaggle kilitli test.*

- **Çok merkezli eğitim, laboratuvardan bağımsız bir ALL/AML ayrımı sağlamadı.** Görülmemiş laboratuvarda ALL
  görüntülerinin %93'ü hâlâ AML tipleniyor; Münih'te sonuç şans düzeyinde.
- Model laboratuvar içinde çalışıyor: iç CV'de her kaynak × sınıfta duyarlılık 0.88-0.98. Ama laboratuvarlar
  arasında genellenmiyor.
- **Laboratuvar kısayolu:** özniteliklerden hücrenin hangi laboratuvardan geldiği AUC 0.98-0.999 ile tahmin
  edilebiliyor, aynı sınıf içinde de 0.96-1.00. Yalnızca biyolojik özniteliklerle bile 0.89-0.94.
- Biyolojik öznitelikler kaynağı tek başına ele vermiyor (sınıf içi kaynak AUC'si ≤ 0.86), ama laboratuvarlar arası
  genellemeye ölçülebilir katkı da yapmıyor.
- Son model `losemi_siniflandirici_v3_kalibre` üç kaynağın tamamıyla eğitildi (temperature kalibrasyonu, yeni risk
  eşikleri). **Dış test seti kalmadı;** başarısı LOSO ile tahmin edilir. **Varsayılan yapılmadı.**
- Ayrıntılar: `docs/sunum_notlari.md` (Adım 9) ve `outputs/multicenter/`.

![LOSO sonuçları](outputs/multicenter/loso_sonuclari.png)

### LeukemiaAttri ile laboratuvardan bağımsız ALL/AML ayrımı

LeukemiaAttri'de (MICCAI 2024; H_100X_C1, 47 hasta) lenfoblast, miyeloblast ve normal lökositler **aynı
laboratuvardan** geliyor; yani sınıf ile laboratuvar birbirinden ayrılıyor.
- Hücreler uzman kutularından kırpıldı ve çekirdek kutunun içinde K-means ile ayrıldı.
- Etiketler: ALL hastalarındaki lenfoblast → ALL, AML/APML hastalarındaki miyeloblast → AML, olgun lökositler →
  Healthy. `grup_id` = hasta.
- LA TEST (13 hasta) kilitlendi ve en sonda bir kez kullanıldı. Seçim kuralı deneylerden önce yazıldı.

| Yapılandırma | LOSO A: ALL-IDB ALL→ALL | LOSO B: Münih dengeli doğ. | LA-CV: blast ALL/AML dengeli doğ. | Kaggle görüntü F1 |
|---|---:|---:|---:|---:|
| Mevcut model (v2_kalibre) | 0.027 | 0.320 | 0.511 | 0.967 |
| **(a) Çok merkezli + LA (seçilen)** | **0.080** | **0.556** | 0.530 | 0.967 |
| (b) + kaynak × sınıf ve Healthy alt tip dengesi | 0.080 | 0.546 | 0.526 | 0.970 |
| (c) renksiz (Kaggle kısıtını ihlal ediyor) | 0.067 | 0.620 | 0.584 | 0.774 |
| (d) CORAL hizalaması | 0.067 | 0.413 | 0.515 | 0.945 |
| (e) + morfolojik öznitelik tahmini | 0.053 | 0.487 | 0.545 | 0.964 |

| LA TEST (hücre düzeyi; hasta bootstrap %95 GA) | v2_kalibre | v4 |
|---|---:|---:|
| Blast ALL/AML dengeli doğruluk | 0.514 | 0.613 [0.510-0.704] |
| Makro F1 | 0.135 | 0.652 [0.578-0.706] |
| Healthy→Healthy | 0.001 | 0.887 [0.865-0.910] |
| Hasta: baskın tip doğru | 5/9 | 7/9 [5/9-9/9] |

- **Görülmemiş laboratuvarda ALL ayrımı yine yok:** ALL-IDB'de ALL→ALL en iyi 0.08. Kazanç Healthy tarafında: Münih
  nötrofilleri 0.00 → 0.78, dengeli doğruluk 0.32 → 0.56.
- **Darboğaz ölçüm:** yalnızca LA ile eğitimde bile 73 öznitelik blast tipini şans düzeyinde ayırıyor (0.51). Uzmanın 7
  morfolojik etiketiyle 0.995. Nükleol ve sitoplazma bazofilisi referans çözünürlükte ölçülemiyor.
- **Laboratuvar kısayolu sürüyor:** aynı sınıf içinde kaynak AUC'si 0.99-1.00. Etiketsiz z-skor ve CORAL hizalaması
  bunu kırmıyor; renksiz kümede 0.92.
- LA TEST'te v4'ün kazancı büyük, ama **laboratuvar eğitimde görüldü, yalnızca hastalar görülmedi.**
- Son model `losemi_siniflandirici_v4_kalibre` kaydedildi (T = 1.92, risk eşikleri 0.071 / 0.511). **Varsayılan
  yapılmadı.**
- Lisans belirsiz olduğu için LeukemiaAttri görüntüsü içeren hiçbir dosya repoda yok. Ayrıntılar:
  `docs/sunum_notlari.md` (Adım 10) ve `outputs/leukemiaattri/`.

![Yapılandırma sonuçları](outputs/leukemiaattri/yapilandirma_sonuclari.png)

### ALL/AML blast ayrımı: yüksek çözünürlük ve iki aşamalı morfolojik model

LeukemiaAttri blastları doğal çözünürlükte (eritrosit ~30 px) ölçüldü:
- Çekirdek ve hücre maskesi çıkarıldı.
- 114 öznitelik hesaplandı: N/C, nükleol (top-hat), sitoplazma bazofilisi, çok ölçekli kromatin dokusu (GLCM, LBP,
  Gabor), granül/vakuol, çekirdek girintileri.

Değerlendirme LA TRAIN içinde hasta gruplu 5 katla yapıldı. Ölçü blast ALL/AML dengeli doğruluğu. Seçim kuralı
deneylerden önce yazıldı.

| Yapılandırma (en iyi sınıflandırıcı) | LA-CV dengeli doğ. |
|---|---:|
| (a) Adım 10 öznitelikleri, referans ölçek (SVM) | 0.543 |
| (b) Yüksek çözünürlüklü öznitelikler (SVM / LR) | 0.580 |
| (c) (b) + karşılıklı bilgi seçimi (LR) | 0.606 |
| **(d) İki aşama: 7 morfolojik etiket tahmini → tip (LR, seçilen)** | **0.643** |
| (e) (d) + (b) (LR) | 0.570 |
| Üst sınır: uzmanın gerçek etiketleri | 0.995 |

- **LA TEST (bir kez; LA TEST Adım 10'da v4 için de kullanılmıştı):**
  - Dengeli doğruluk **0.650 [0.476–0.771]**; v4'te 0.613 [0.510–0.704].
  - Hasta düzeyinde baskın tip 6/9.
  - Laboratuvar eğitimde görüldü, hastalar görülmedi.
- **Ayrımı taşıyanlar:**
  - Sitoplazma miktarı (bol → AML), hücre ve çekirdek boyutu (AML büyük), çekirdek yuvarlaklığı (ALL), sitoplazma
    dokusu.
  - N/C tek başına zayıf (AUC 0.54). Bu, literatürden (Bigorra, Alférez ve ark.) farklı.
- **Başka laboratuvarda model AML'ye kayıyor:** ALL-IDB2 lenfoblastlarının yalnızca %23'ü ALL, Münih miyeloblastlarının
  %92'si AML tipleniyor.
- **v5 kaydedilmedi:** Ön kayıtlı "belirgin kazanç" koşulu sağlanmadı (CV +0.10 ve TEST GA alt sınırı > v4).
  Varsayılan model ve arayüz değişmedi.
- Ayrıntılar: `docs/sunum_notlari.md` (Adım 11) ve `outputs/blast_tipi/`.

![Blast tipi deneyleri](outputs/blast_tipi/deney_sonuclari.png)

### Hasta düzeyinde ALL/AML tanısı

Klinikte tanı tek hücreden değil, hastanın tüm blastlarından konur. Adım 12'de blast olasılıkları hasta (ve görüntü)
düzeyinde birleştirildi. Değerlendirme LA TRAIN'in 31 hastasında (15 ALL, 16 AML) hasta gruplu **iç içe CV** ile yapıldı.
Aday ve birleştirme seçimi yalnızca iç döngüde yapıldı; seçim kuralı deneylerden önce yazıldı.

- **Adaylar:** 6 hücre düzeyi aday (iki aşamalı morfolojik model, yalnız şekil, şekil + sitoplazma, birleşimler; hepsi
  lojistik regresyon).
- **Birleştirmeler:** 6 yöntem (ortalama, çoğunluk oyu, log-olasılık toplamı, kesik ortalama, güvenli hücrelere
  ağırlıklı ortalama, görüntü ortalamaları).
- **Sitoplazma maskesi** 30 blastta gözle denetlendi. Komşu eritrosite taşmalar açısal kalınlık profiliyle düzeltildi;
  doğru maske 15/30'dan 24/30'a çıktı.

| | Hasta düzeyi dengeli doğ. [%95 GA] | Doğru hasta |
|---|---:|---:|
| Adım 11 seçilen (iki aşama, çoğunluk oyu) | 0.769 | 24/31 |
| İç içe CV, Adım 11 maskesi | 0.838 [0.706–0.938] | 26/31 |
| **İç içe CV, düzeltilmiş maske (ana ölçü)** | **0.871 [0.740–0.969]** | **27/31** |
| LA TEST, 9 hasta (3. kullanım, bilgi amaçlı) | 0.750 [0.50–1.00] | 7/9 |

- **Hedef (≥ 0.80) sağlandı.** Seçilen yapılandırma en basit aday oldu: 14 şekil özniteliği + LR, birleştirme görüntü
  ortalamaları. Hücrede 0.70 olan doğruluk hastada 0.87'ye çıkıyor.
- **Blast sayısı:** ~5 blastla 0.80'e ulaşılıyor, eğri ~20–30 blastta doyuyor.
- **Sitoplazma öznitelikleri ve iki aşamalı model** hasta düzeyinde katkı vermedi. Maske düzeltmesi ölçümü iyileştirdi,
  sınıflandırmayı az değiştirdi.
- **Başka laboratuvarda AML'ye kayma sürüyor:**
  - ALL-IDB1 yaymalarının yalnızca %31'i ALL tanılandı. Münih miyeloblast kümeleri ise %100 AML.
  - Birleştirme rastgele hatayı siliyor ama sistematik yanlılığı büyütüyor.
  - Hasta düzeyi tanı yalnızca LA laboratuvarı için geçerli.
- **Kayıt:** model `models/blast_tipi_v1` olarak kaydedildi. Varsayılan model DEĞİL, arayüze eklenmedi.
- Ayrıntılar: `docs/sunum_notlari.md` (Adım 12) ve `outputs/hasta_tani/`.

![Hasta düzeyi özet](outputs/hasta_tani/ozet.png)
![Blast sayısı eğrisi](outputs/hasta_tani/blast_sayisi_egrisi.png)

## Kısıtlar ve ileride yapılacaklar

**Kısıtlar**
- **Kaynak belirsizliği.** Veri setinin klinik kaynağı ve boyama protokolü bilinmiyor. Görüntülerin bağımsız
  hastalardan gelip gelmediği doğrulanamıyor.
- **Renk özniteliklerinin baskınlığı.** Ayrımın büyük kısmı renkten geliyor. Model hücre morfolojisinin yanında
  "boyanma tarzını" da öğreniyor olabilir.
- **Görüntü düzeyi etiketler.** Her hücre, bulunduğu görüntünün etiketini alıyor. Bir lösemi görüntüsündeki normal
  lenfosit de "ALL"/"AML" sayılıyor, dolayısıyla hücre düzeyi metrikler etiket gürültüsü içeriyor.
- **Dış veriye genellenmiyor.** [Dış doğrulamada](#dış-doğrulama) ALL-IDB'de özgüllük 0.43, Münih'te dengeli
  doğruluk şans düzeyinde. Kaggle'da AML ayrı bir çekim kaynağından geliyor ve model bu kaynak imzasını öğreniyor.
  Kilitli test sonuçları yalnızca Kaggle'a benzer görüntüler için geçerli. Üç laboratuvarla çok merkezli eğitim de görülmemiş laboratuvara
  genellenmedi ([LOSO](#çok-merkezli-eğitim-ve-laboratuvar-dışarıda-bırakma)). Sınıfı laboratuvardan ayıran
  LeukemiaAttri eklense de ALL/AML ayrımı görülmemiş laboratuvara genellenmedi
  ([LeukemiaAttri](#leukemiaattri-ile-laboratuvardan-bağımsız-allaml-ayrımı)).
- **ALL/AML blast ayrımı sınırlı.** Aynı laboratuvar içinde, yüksek çözünürlüklü ve iki aşamalı morfolojik modelle bile
  dengeli doğruluk ~0.65 ve güven aralığı şansa iniyor. Başka laboratuvarda model AML'ye kayıyor
  ([blast ayrımı](#allaml-blast-ayrımı-yüksek-çözünürlük-ve-iki-aşamalı-morfolojik-model)).
- **Hasta düzeyi tanı tek laboratuvarda doğrulandı.** LA'da iç içe CV ile 0.87, ama 31 hastayla güven aralığı geniş
  (0.74–0.97). Başka laboratuvarda birleştirme AML yönündeki kaymayı büyütüyor
  ([hasta düzeyinde tanı](#hasta-düzeyinde-allaml-tanısı)).
- **Kalan sızıntı ölçülemez.** "Kaynağı bilinmiyor" ALL-IDB'de bulunamadı demektir. Kaynak tespitinin ve kopya
  tespitinin kaçırdığı türevler hâlâ farklı gruplarda olabilir.
- **Görüntü tipi dağılımı.** Normal sınıfta yakın çekim yok, AML'de çok az (test setinde 1 görüntü). Yakın çekimlerde
  normal / lösemi ayrımı bu veriyle doğrulanamıyor.
- **Segmentasyon kapsaması.** K-means, normal görüntülerin bir kısmında hiç çekirdek bulamıyor.

**İleride yapılacaklar**
- Daha çok laboratuvar: üç laboratuvarla yapılan LOSO genelleme göstermedi, çünkü ALL ve AML'nin her biri eğitimde
  tek bir laboratuvarla temsil ediliyor. Her sınıfın birden çok laboratuvardan geldiği veri ya da her yeni
  laboratuvar için küçük bir etiketli uyarlama kümesi gerekir.
- Hücre düzeyinde etiketlenmiş veriyle eğitim ve değerlendirme.
- Elle işaretlenmiş çekirdek maskeleriyle segmentasyonun doğrudan ölçülmesi.
- Kapsama sorununun segmentasyon tarafında çözülmesi. Şu an K-means hücre bulamazsa Otsu'ya geri dönülüyor ve az
  hücreli görüntüler düşük güvenle işaretleniyor; ancak model Otsu kırpımlarıyla eğitilmedi.

## Kurulum ve kullanım

**Gereksinimler:** Python 3.10 veya üzeri (3.13 ile test edildi). Bağımlılıklar: OpenCV, scikit-image,
scikit-learn, NumPy, pandas, Matplotlib, Streamlit, ReportLab, joblib, ImageHash.

```bash
git clone <repo-adresi>
cd Losemi-Tarama-ve-Tani-Destek-Sistemi
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**WSL (Ubuntu) üzerinde çalıştırma.** Windows'ta Smart App Control bazı derlenmiş paketleri (ör. scikit-image
DLL'leri) engelleyebilir. Bu durumda analizler WSL'de çalıştırılabilir. Proje Windows diskinde kalır, WSL `/mnt/c`
üzerinden erişir. Sanal ortam ise Linux ev dizininde tutulur, çünkü Windows'taki `.venv` WSL'de çalışmaz:

```bash
cd "/mnt/c/Users/<kullanıcı>/Desktop/Losemi-Tarama-ve-Tani-Destek-Sistemi"
python3 -m venv ~/losemi-venv           # bir kez
source ~/losemi-venv/bin/activate
pip install -r requirements.txt         # bir kez
python -m src.classifier                # komutlar Windows'takiyle aynı
```

- `data/processed/` ve `outputs/` altındaki CSV'lerde yollar proje köküne göre göreli ve ileri eğik çizgilidir
  (ör. `data/raw/ALL/acute_lymphocytic (1).jpg`). Aynı tablolar Windows'ta ve WSL'de değiştirilmeden kullanılır.
- ALL-IDB proje dışında tutulur (lisans gereği repoya girmez). Konumu `LOSEMI_ALLIDB_DIR` ortam değişkeniyle
  verilir, örneğin `export LOSEMI_ALLIDB_DIR=/mnt/c/Users/<kullanıcı>/Downloads`. Bu dizin `ALL_IDB1/` ve
  `ALL_IDB2/` klasörlerini içermelidir. Değişken yoksa `src/config.py`'deki platform varsayılanı kullanılır.

Veri setini [Veri seti](#veri-seti) bölümünde anlatıldığı gibi `data/raw/` altına yerleştirdikten sonra komutları
proje kökünden sırayla çalıştırın:

```bash
python -m src.dataset                  # veri seti indeksi, kopya tespiti, analiz (outputs/dataset/)
python -m src.preprocessing_analysis   # ön işleme karşılaştırmaları (outputs/preprocessing/)
python -m src.segmentation_analysis    # segmentasyon karşılaştırması (outputs/segmentation/)
python -m src.segmentation             # hücre çıkarma, seçilen yöntem (data/processed/cells/)
python -m src.segmentation --hepsi     # üç yöntemle hücre çıkarma (karşılaştırma için)
python -m src.features                 # öznitelik tabloları (data/processed/features_<yöntem>.csv)
python -m src.features_analysis        # kısayol testi, öznitelik önemi (outputs/features/)
python -m src.allidb_overlap --allidb-dir <dizin>  # Kaggle ↔ ALL-IDB eşleşmesi (ALL-IDB ayrıca indirilir)
python -m src.source_groups            # kaynak grupları + sızıntısız kilitli ayrım (data/processed/veri_bolumu_v2.csv)
python -m src.classification_analysis  # model/segmentasyon karşılaştırması, ablasyon, kısayol (outputs/classification/)
python -m src.classifier               # son model (models/) ve kilitli test seti değerlendirmesi (outputs/evaluation/)
python -m src.leakage_analysis         # eski modelin temiz değerlendirmesi, kaynak kısayolu testi, karşılaştırma
python -m src.risk_analysis            # risk eşikleri (outputs/risk/) ve örnek PDF raporlar (reports/ornekler/)
python -m src.pipeline --goruntu <yol> --pdf   # tek görüntü: uçtan uca analiz ve PDF rapor (reports/)
python -m tests.test_arayuz            # arayüz testi: sayfalar, 7 kayıtlı görüntü, hazır örnekler, PDF
# Dış doğrulama (ALL-IDB ve Münih veri seti ayrıca indirilir; LOSEMI_ALLIDB_DIR / LOSEMI_MUNICH_DIR)
python -m src.external_validation allidb segmentasyon allidb2_teshis   # ALL-IDB (outputs/external/)
python -m src.munich_overlap && python -m src.munich_overlap kapsamli  # Münih ↔ Kaggle kaynak ön kontrolü
python -m src.external_validation munich_bolum munich_teshis           # kilitli Münih AYAR/TEST ayrımı, teşhis
python -m src.domain_shift denemeler && python -m src.domain_shift sonuc  # düzeltme denemeleri, son değerlendirme
# Çok merkezli eğitim ve LOSO (outputs/multicenter/; sırayla, kural LOSO'dan ÖNCE yazılır)
python -m src.multicenter oznitelik    # üç kaynağın 58 + 15 biyolojik özniteliği (data/processed/multicenter/)
python -m src.multicenter kisayol      # öznitelik başına kaynak / görüntü tipi AUC'si
python -m src.multicenter kural        # ön kayıtlı seçim kuralı
python -m src.multicenter loso && python -m src.multicenter ozet   # katlar A, A_idb_dahil, B, C
python -m src.multicenter laboratuvar  # laboratuvar kısayolu testi
python -m src.multicenter son_model    # v3 (models/losemi_siniflandirici_v3_kalibre; varsayılan DEĞİL)
python -m src.multicenter gorseller
# LeukemiaAttri (outputs/leukemiaattri/; veri ayrıca indirilir, LOSEMI_LEUKEMIAATTRI_DIR; kural deneylerden ÖNCE)
python -m src.leukemiaattri cap && python -m src.leukemiaattri hucre && python -m src.leukemiaattri kontrol
python -m src.leukemiaattri baslangic && python -m src.leukemiaattri kural   # kilitli başlangıç testi, seçim kuralı
python -m src.leukemiaattri deney hepsi && python -m src.leukemiaattri ozet  # yapılandırmalar × LOSO A/B, LA-CV, Kaggle
python -m src.leukemiaattri laboratuvar && python -m src.leukemiaattri tani
python -m src.leukemiaattri son && python -m src.leukemiaattri gorseller     # LA TEST bir kez, v4 (varsayılan DEĞİL)
# Blast tipi (ALL/AML) ayrımı (outputs/blast_tipi/; LeukemiaAttri gerekir; kural deneylerden ÖNCE)
python -m src.blast_type hucre && python -m src.blast_type kontrol   # doğal çözünürlükte maskeler ve öznitelikler
python -m src.blast_type kural && python -m src.blast_type deney     # ön kayıtlı kural, LA-CV deneyleri (~83 dk)
python -m src.blast_type onem && python -m src.blast_type son        # öznitelik önemi; LA TEST bir kez, dış tipleme
python -m src.blast_type gorseller
# Hasta düzeyinde tanı (outputs/hasta_tani/; LeukemiaAttri gerekir; kural deneylerden ÖNCE)
python -m src.patient_level maske && python -m src.patient_level kural   # maske kontrolü (git dışı), ön kayıtlı kural
python -m src.patient_level hucre                                         # düzeltilmiş sitoplazma maskesiyle öznitelikler
python -m src.patient_level banka v2 a,d && python -m src.patient_level banka v1 a,d   # birinci aşama bankası (~40 dk)
python -m src.patient_level deney v2 && python -m src.patient_level deney v1           # iç içe CV
python -m src.patient_level son v2 && python -m src.patient_level gorseller            # LA TEST 3. kez, blast_tipi_v1
```

### Arayüz

Streamlit arayüzü pipeline'ın her aşamasını gösterir. WSL'de başlatmak için (`losemi` kısayolu proje klasörüne
geçip sanal ortamı etkinleştirir):

```bash
# ~/.bashrc içinde bir kez tanımlanır:
alias losemi='cd /mnt/c/Users/<kullanıcı>/Desktop/Losemi-Tarama-ve-Tani-Destek-Sistemi && source ~/losemi-venv/bin/activate'

losemi
streamlit run app/streamlit_app.py
```

Ardından Windows'taki tarayıcıda **http://localhost:8501** açılır. Durdurmak için terminalde `Ctrl+C`.

Analiz sayfasında sınıflandırıcı seçilebilir. **v2 varsayılandır** ve kilitli test seti olan tek modeldir. **v4**
bir araştırma modelidir: dört veri kaynağıyla eğitildi, farklı laboratuvarlarda sağlıklı hücreleri daha iyi tanıyor,
ancak görülmemiş laboratuvarlarda ALL/AML ayrımı sınırlı. v4 kendi risk eşiklerini kullanır (0.07 / 0.51). PDF
raporda kullanılan model yazar. Komut satırında: `python -m src.pipeline --goruntu <yol> --model v4 --pdf`.

Arayüz açık temalı ve mavi tonludur (ana renk `#1a6fd6`): her sayfanın üstünde mavi gradyanlı bir başlık bandı, çok açık mavi zemin üzerinde beyaz kartlar, hap biçimli butonlar, sekmeler ve rozetler. ALL / AML / Healthy renkleri grafiklerde, hücre konturlarında ve PDF'te aynıdır (`src.dataset.CLASS_COLORS`).

| Sayfa | İçerik |
|---|---|
| **Analiz** | Mavi gradyanlı hero alanı (proje adı, açıklama; `outputs/` CSV'lerinden yarı saydam dört metrik kartı: Kaggle test F1, veri kaynağı / ülke, deneysel hasta düzeyi ALL/AML, öznitelik sayısı) ve klinik uyarı; rozetli sınıflandırıcı kartları (varsayılan v2; v4 araştırma modeli; rozetler: eğitim kaynağı sayısı, Kaggle F1, dış veri özgüllüğü). Seçim kart odaklıdır: radyo dairesi yok, kartın her yerine tıklanır (klavyeyle ok tuşları), seçili kartta mavi kenarlık ve ✓ rozeti. Altında **Ek analiz** başlığıyla mor kenarlı `blast_tipi_v1` kartı (deneysel hasta düzeyi ALL/AML; rozetler: Deneysel, hasta düzeyi doğruluk, doğru hasta sayısı, tek laboratuvar): v2/v4'ün alternatifi değil, hasta modunda onların üstüne eklenen analizdir; tıklanınca açılır/kapanır ve açılınca Hasta moduna geçilir, Tek görüntü modunda soluk görünür. Analiz modu segment kontrolüyle seçilir. **Tek görüntü** modu: görüntü yükleme (JPG, PNG, TIF) veya üç gruplu [hazır örnekler](#hazır-örnekler); boş durumda büyük yükleme alanı; ikonlu adım şeridi (Ön işleme → Segmentasyon → Hücre çıkarma → Öznitelik → Sınıflandırma → Risk raporu); yarım daire risk göstergeli özet kartı (risk seviyesi, anormal hücre oranı, toplam hücre, güven), düşük güven için sarı uyarı kartı, hücre dağılımı halka grafiği, sekmeli görüntü kartı (işaretli hücreler / orijinal / segmentasyon maskesi), aşama ayrıntıları (ön işleme, segmentasyon ve üç yöntemin karşılaştırması, hücre ızgarası) ve PDF rapor. **Hasta modu**: aynı hastanın birden çok görüntüsü (çoklu yükleme veya hazır hasta örneği), hücreler birleştirilerek hasta düzeyi risk, görüntü başına tablo, önizlemeler, hasta PDF raporu; Ek analiz kartı açıksa (varsayılan kapalı) deneysel hasta düzeyi blast tipi. Kenar çubuğundaki sistem durumu v2, v4 ve blast_tipi_v1 satırlarını gösterir |
| **Model Performansı** | Başlık bandının altında üç modelin özeti (v2, v4, blast_tipi_v1: görev, başarılı olduğu yer, sınırlama; sayılar `outputs/` CSV'lerinden) ve v2 / v4 anormal hücre tespiti grafiği (LeukemiaAttri TEST); LOSO ve LA TEST tablolarının yanında grafikleri; ardından model karşılaştırması, kilitli test, risk seviyesi, ablasyon, öğrenme eğrisi, kalibrasyon, sızıntı düzeltmesi, dış doğrulama, LOSO ve LeukemiaAttri |
| **Yöntem** | Akış şeması ve ön işleme, segmentasyon ve öznitelik aşamalarının karşılaştırma figürleri |
| **Hakkında** | Proje özeti, veri kaynakları, kısıtlar ve kaynakça |

<a id="hazır-örnekler"></a>**Hazır örnekler.** Analiz sayfasında üç grup vardır. Her kartta gerçek cevap, önerilen ayar ve beklenen sonuç
yazar. Bir örnek seçilince ayarları uygulanır ve bilgi kutusunda gösterilir; ayarlar sonradan elle değiştirilebilir.

| Grup | Örnek | Uygulanan ayar | Sonuç |
|---|---|---|---|
| v2: Kaggle (kilitli test) | ALL yayması | v2, otomatik ölçek, tek görüntü | Yüksek risk, ALL (18/18 hücre) |
| | AML yayması | aynı | Yüksek risk, AML (8/8 hücre) |
| | Sağlıklı yayma | aynı | Düşük risk (3/4 hücre Healthy, 1 hücre yanlışlıkla AML) |
| v2 ve v4: Almanya (Münih) | Sağlıklı lenfosit | Münih ölçeği, tek görüntü; model seçilmez | v2: AML (yanlış, P 0,978); v4: Healthy (doğru, P 0,990) |
| blast_tipi_v1: Pakistan (Hasta modu) | ALL hastası (hasta_08) | v4, LeukemiaAttri 100x, tek hücre kırpımı, Ek analiz | v4 ALL; blast_tipi_v1 ALL (skor 0,665) |
| | AML hastası (hasta_34) | aynı | v4 AML; blast_tipi_v1 AML (skor 0,278) |

- Örnekler gösterim için, sonucu net olanlardan seçildi. Hiçbir metrikte kullanılmaz ve başarı oranı sayılmaz.
- Almanya örneğinde "v2 / v4 karşılaştır" butonu iki sonucu yan yana gösterir. v4 bu veri setini eğitimde gördüğü için
  bu, bağımsız bir başarı ölçüsü değildir. Görüntü: Matek ve ark. 2019, TCIA,
  [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (TIFF'ten kayıpsız PNG'ye çevrildi; ayrıntı
  `app/ornekler/KAYNAK.txt`).
- LeukemiaAttri lisansı belirsiz olduğu için hasta görüntüleri repoda yoktur. Yerel klasör
  (`Losemi_Test_Ornekleri/`) yoksa bu grup gizlenir ve "Yerel veri bulunamadı" notu çıkar.

**Hasta modu.** Aynı hastaya ait görüntüler birlikte analiz edilir. Tüm hücreler tek havuzda birleştirilir; hasta
düzeyi risk skoru tek görüntüdeki tanımın aynısıdır (anormal hücre / toplam hücre, seçili modelin eşikleri). Bu eşikler
tek görüntü için seçildi; hasta düzeyinde ayrıca doğrulanmadı. **Deneysel hasta düzeyi blast tipi**
model bölümündeki **Ek analiz** kartından açılır (tek kontrol noktası) ve varsayılan olarak kapalıdır. Açılınca `blast_tipi_v1` (Adım 12), seçili sınıflandırıcının ALL/AML dediği
hücreleri blast adayı olarak alır. Bu hücreleri Adım 12'deki ALL-IDB1 dış tiplemesiyle aynı yoldan ölçer (eritrosit
30 px ölçeği, v2 sitoplazma maskesi) ve görüntü ortalamalarının ortalamasıyla birleştirir. Yanında şu uyarı gösterilir:
model yalnızca LeukemiaAttri laboratuvarında, uzman işaretli hücrelerle doğrulandı (31 hastada 27 doğru); arayüzün kendi
segmentasyonuyla ve başka laboratuvarlarda doğrulanmadı; AML yönüne kayma bilinen bir sınırlamadır. Kaggle örnekleri
256 px olduğundan eritrosit çapı ~10 px'tir (model 30 px ile eğitildi); arayüz bu durumda düşük çözünürlük notu düşer.

**Görüntü ölçeği.** Hücre boyutları eritrosit çapına göre ölçülür. Tek hücre kırpımlarında eritrosit yarım ya da hiç
olmadığı için otomatik tahmin yanılabilir. İki modda da ölçek seçilebilir:
- **Otomatik (eritrositlerden tahmin):** varsayılan.
- **LeukemiaAttri 100x (Pakistan):** 30 px (LA TRAIN medyanı). **Münih (Almanya):** 96 px (Münih AYAR bölümünün
  medyanı). İkisi de görüntü küçültülmemişse geçerlidir.
- **Gelişmiş ayarlar → Alyuvar çapını elle gir:** yüklenen görüntünün pikselinde.
- **Tek hücre kırpımı** anahtarı: ortasında tek hücre olan dar kesitleri LeukemiaAttri değerlendirmesindeki yolla işler
  (eritrosit 12 px'lik çalışma ölçeği, yalnızca orta kutuda K-means).

Otomatik tahminde en az 3 tam (kenara değmeyen) eritrosit yoksa ya da çap 6–85 px dışındaysa sonuç düşük güvenle
işaretlenir ve ölçek seçmeniz istenir. Bu bayrak hesaplanan sonucu değiştirmez: kilitli testte makro F1 aynı (0.986),
361 görüntünün 12'sinin güveni Normal'den Düşük'e indi. PDF raporda kullanılan ölçek ve kaynağı yazar.

LeukemiaAttri TEST'ten kesilmiş kırpımlarda (v4; ayar seçimi için kullanılmadı):

| Ayar | 116 sağlıklı hücreden Healthy | Hasta tipi (Ek analiz) |
|---|---|---|
| Otomatik (önceki davranış) | 40 | 5/9 |
| LeukemiaAttri 100x | 67 | 6/9 |
| LeukemiaAttri 100x + Tek hücre kırpımı | **97** | 6/9 |
| Projede raporlanan (tam görüntü, uzman kutusu) | 102 | 7/9 |

Komut satırında: `python -m src.pipeline --goruntu <yol> --model v4 --olcek la --tek-hucre` (`--olcek elle --cap 30`).

## Proje yapısı

```
├── app/
│   ├── streamlit_app.py         Streamlit arayüzü (giriş noktası, sayfa gezinmesi)
│   ├── sayfa_*.py               Analiz, Model Performansı, Yöntem, Hakkında sayfaları
│   ├── ortak.py                 Önbellekli analiz, PDF, görsel ve tablo yardımcıları, başlık, adım şeridi, kartlar
│   ├── hazir_ornekler.py        Hazır örnek grupları (gerçek cevap, önerilen ayar, beklenen sonuç)
│   ├── ornekler/                Münih örnek görüntüsü (Matek ve ark. 2019, TCIA, CC BY 3.0) ve KAYNAK.txt
│   └── hasta.py                 Hasta modu: görüntüleri birleştirme, deneysel blast tipi, hasta PDF raporu
├── data/
│   ├── raw/                     Ham görüntüler (repoya eklenmez)
│   └── processed/               İndeksler, hücre kırpımları, öznitelik tabloları, veri ayrımı
├── docs/
│   ├── sunum_notlari.md         Her adımın ayrıntılı yöntem ve sonuç notları
│   └── ekranlar/                Arayüz ekran görüntüleri
├── models/                      Eğitilmiş model (.joblib, repoya eklenmez) ve meta verisi (.json)
├── notebooks/                   Deneme notebook'ları
├── outputs/<aşama>/             Her aşamanın figürleri ve sonuç tabloları
├── reports/                     Üretilen PDF raporlar (ornekler/: 7 örnek rapor)
├── src/
│   ├── config.py                Yollar ve tüm parametreler (seçim gerekçeleriyle)
│   ├── utils.py                 Görüntü okuma, figür kaydetme
│   ├── dataset.py               Veri indeksi, kopya tespiti (MD5, pHash, ORB/RANSAC), grup_id, görüntü tipi
│   ├── preprocessing.py         Boyutlandırma, dolgu maskesi, renk normalizasyonu, Lab b*, medyan, CLAHE
│   ├── preprocessing_analysis.py  Ön işleme yöntem ve parametre karşılaştırmaları
│   ├── single_cell.py           Tek hücre kırpımı yolu (LeukemiaAttri değerlendirmesinin kutu işlemesi)
│   ├── segmentation.py          Otsu, K-means, Watershed; eritrosit çapı tahmini; hücre çıkarma
│   ├── segmentation_analysis.py   Segmentasyon karşılaştırması (etiket gerektirmeyen ölçütler)
│   ├── features.py              58 şekil, renk ve GLCM doku özniteliği
│   ├── features_analysis.py     Kısayol testi, öznitelik önemi, korelasyon
│   ├── bio_features.py          15 biyolojik öznitelik (nükleol, granülerlik, kromatin, kenar düzensizliği)
│   ├── classifier.py            Veri ayrımı, modeller, değerlendirme, son model ve test
│   ├── classification_analysis.py Model/segmentasyon karşılaştırması, ablasyon, kısayol, kenar deneyleri
│   ├── allidb_overlap.py        Kaggle ↔ ALL-IDB kaynak tespiti
│   ├── source_groups.py         Kaynak grupları (kaynak_grup_id) ve sızıntısız kilitli ayrım
│   ├── leakage_analysis.py      Eski modelin temiz değerlendirmesi, kaynak kısayolu testi
│   ├── external_validation.py   Dış doğrulama: ALL-IDB, Münih ayrımı ve teşhis
│   ├── domain_shift.py          Alan kayması düzeltme denemeleri
│   ├── multicenter.py           Çok merkezli eğitim, LOSO, laboratuvar kısayolu testi, v3
│   ├── leukemiaattri.py         LeukemiaAttri hücreleri, yapılandırma deneyleri, LA TEST, v4
│   ├── blast_features.py        Doğal çözünürlükte çekirdek/hücre maskesi, N/C, nükleol, bazofili, kromatin dokusu
│   ├── blast_type.py            ALL/AML blast tipi deneyleri, iki aşamalı morfolojik model, LA TEST
│   ├── patient_level.py         Hasta düzeyinde ALL/AML tanısı: maske denetimi, iç içe CV, blast sayısı eğrisi
│   ├── risk_report.py           Risk skoru, risk seviyesi, güven bayrağı ve PDF rapor
│   ├── risk_analysis.py         Risk eşiklerinin seçimi, örnek raporlar, pipeline tutarlılık kontrolü
│   └── pipeline.py              Uçtan uca pipeline (tek görüntü → risk ve PDF)
├── tests/
│   └── test_arayuz.py           Arayüz testi (streamlit AppTest)
├── .streamlit/config.toml       Arayüz teması ve sunucu ayarları
└── requirements.txt
```

Her adımın ayrıntılı gerekçeleri, ara sonuçları ve tüm tabloları [docs/sunum_notlari.md](docs/sunum_notlari.md) dosyasındadır.

## Kaynakça

1. N. Otsu, "A Threshold Selection Method from Gray-Level Histograms," *IEEE Transactions on Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979.
2. R. M. Haralick, K. Shanmugam, I. Dinstein, "Textural Features for Image Classification," *IEEE Transactions on Systems, Man, and Cybernetics*, vol. SMC-3, no. 6, pp. 610–621, 1973.
3. E. Reinhard, M. Ashikhmin, B. Gooch, P. Shirley, "Color Transfer between Images," *IEEE Computer Graphics and Applications*, vol. 21, no. 5, pp. 34–41, 2001.
4. K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," *Graphics Gems IV*, P. S. Heckbert (ed.), Academic Press, pp. 474–485, 1994.
5. S. Lloyd, "Least Squares Quantization in PCM," *IEEE Transactions on Information Theory*, vol. 28, no. 2, pp. 129–137, 1982.
6. S. Beucher, F. Meyer, "The Morphological Approach to Segmentation: The Watershed Transformation," *Mathematical Morphology in Image Processing*, E. R. Dougherty (ed.), Marcel Dekker, pp. 433–481, 1993.
7. L. Vincent, P. Soille, "Watersheds in Digital Spaces: An Efficient Algorithm Based on Immersion Simulations," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 13, no. 6, pp. 583–598, 1991.
8. E. Rublee, V. Rabaud, K. Konolige, G. Bradski, "ORB: An Efficient Alternative to SIFT or SURF," *Proc. IEEE International Conference on Computer Vision (ICCV)*, pp. 2564–2571, 2011.
9. M. A. Fischler, R. C. Bolles, "Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography," *Communications of the ACM*, vol. 24, no. 6, pp. 381–395, 1981.
10. C. Zauner, "Implementation and Benchmarking of Perceptual Image Hash Functions," Yüksek lisans tezi, Upper Austria University of Applied Sciences, 2010.
11. J. H. Friedman, "Greedy Function Approximation: A Gradient Boosting Machine," *Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001.
12. L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
13. C. Cortes, V. Vapnik, "Support-Vector Networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995.
14. J. Platt, "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods," *Advances in Large Margin Classifiers*, MIT Press, pp. 61–74, 1999.
15. F. Pedregosa ve ark., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
16. R. Donida Labati, V. Piuri, F. Scotti, "ALL-IDB: The Acute Lymphoblastic Leukemia Image Database for Image Processing," *Proc. IEEE International Conference on Image Processing (ICIP)*, pp. 2045–2048, 2011.
17. C. Matek, S. Schwarz, K. Spiekermann, C. Marr, "Human-level recognition of blast cells in acute myeloid leukaemia with convolutional neural networks," *Nature Machine Intelligence*, vol. 1, pp. 538–544, 2019 (veri seti: "AML-Cytomorphology_LMU", The Cancer Imaging Archive, CC BY 3.0).
18. M. Macenko ve ark., "A Method for Normalizing Histology Slides for Quantitative Analysis," *Proc. IEEE International Symposium on Biomedical Imaging (ISBI)*, pp. 1107–1110, 2009.
19. A. Rehman, T. Meraj, A. M. Minhas, A. Imran, M. Ali, W. Sultani, "A Large-scale Multi Domain Leukemia Dataset for the White Blood Cells Detection with Morphological Attributes for Explainability (LeukemiaAttri)," *Medical Image Computing and Computer Assisted Intervention (MICCAI)*, 2024; ayrıca arXiv:2504.02602 (veri seti: ITU Lahore, Chughtai Lab; H_100X_C1 alt kümesi kullanıldı; lisansı belirtilmemiş, görüntüler repoya eklenmedi).
20. B. Sun, J. Feng, K. Saenko, "Return of Frustratingly Easy Domain Adaptation," *Proc. AAAI Conference on Artificial Intelligence*, pp. 2058–2065, 2016 (CORAL).
21. L. Bigorra, A. Merino, S. Alférez, J. Rodellar, "Feature Analysis and Automatic Identification of Leukemic Lineage Blast Cells and Reactive Lymphoid Cells from Peripheral Blood Cell Images," *Journal of Clinical Laboratory Analysis*, vol. 31, no. 2, e22024, 2017, doi:10.1002/jcla.22024.
22. T. Ojala, M. Pietikäinen, T. Mäenpää, "Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 24, no. 7, pp. 971–987, 2002.
