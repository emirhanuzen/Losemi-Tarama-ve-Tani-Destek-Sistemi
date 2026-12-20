"""
Yöntem sayfası: pipeline akış şeması, her aşamanın kısa açıklaması ve Adım 2-4'ün karşılaştırma figürleri.

Yalnızca outputs/ altındaki figürler kullanılır; data/ veya ALL-IDB dizininden görüntü okunmaz.
"""

import streamlit as st

from app.ortak import disclaimer, page_title, section_title, show_figure
from src.config import STAGE_OUTPUT_DIRS

PRE, SEG, FEAT = STAGE_OUTPUT_DIRS["preprocessing"], STAGE_OUTPUT_DIRS["segmentation"], STAGE_OUTPUT_DIRS["features"]

# Yatay akış diyagramının adımları: (anahtar, ad, tek satır özet). Diyagram HTML/CSS ile çizilir (app/stil.css .akis);
# dar ekranda adımlar alt satıra kayar.
FLOW_STEPS = [
    ("goruntu", "Görüntü", "Kan yayması; JPG, PNG, TIF"),
    ("on_isleme", "Ön işleme", "256×256, renk normalizasyonu, b*, medyan, CLAHE"),
    ("segmentasyon", "Segmentasyon", "K-means (k=3); hücre yoksa Otsu"),
    ("hucre", "Hücre çıkarma", "Çekirdek + çevresi, eritrosit ölçeğinde"),
    ("oznitelik", "Öznitelik", "58: şekil, renk, GLCM doku"),
    ("siniflandirma", "Sınıflandırma", "HGB + temperature; ALL / AML / Healthy"),
    ("risk", "Risk ve rapor", "Anormal hücre oranı, baskın tip, PDF"),
]
STEP_KEY = "yontem_adim"
ARROW_SVG = ("<svg width='14' height='14' viewBox='0 0 14 14' aria-hidden='true'><path d='M2 7h9M8 3.5 11.5 7 8 10.5' "
             "fill='none' stroke='currentColor' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/>"
             "</svg>")


def flow_html(selected: str) -> str:
    """
    Pipeline'ın yatay akış diyagramının HTML'i; seçili adım vurgulanır.

    Parametreler:
        selected: Seçili adımın anahtarı.

    Döndürür:
        HTML metni.
    """
    parts = []
    for i, (key, name, summary) in enumerate(FLOW_STEPS, start=1):
        cls = "akis-adim secili" if key == selected else "akis-adim"
        parts.append(f"<div class='{cls}'><div class='akis-no'>ADIM {i}</div><div class='akis-ad'>{name}</div>"
                     f"<div class='akis-ozet'>{summary}</div></div>")
    arrow = f"<div class='akis-ok'>{ARROW_SVG}</div>"
    return f"<div class='akis'>{arrow.join(parts)}</div>"


def section(title: str, text: str, figures: list[tuple[str, str]]) -> None:
    """
    Bir yöntem aşamasını başlık, kısa açıklama ve figürlerle gösterir.

    Parametreler:
        title: Bölüm başlığı.
        text: Markdown açıklama.
        figures: (figür yolu, figür altı açıklama) listesi.
    """
    section_title(title)
    st.markdown(text)
    for path, caption in figures:
        show_figure(path, caption)


def details_on_isleme() -> None:
    """Ön işleme: kanal seçimi, renk normalizasyonu, gürültü ve kontrast."""
    section("Renk kanalı seçimi",
            "Çekirdek kanalı 11 aday arasından, çekirdek ile arka plan arasındaki **Fisher oranına** göre seçildi. "
            "**Ters Lab b\\*** en yüksek ayrışmayı verdi (22.9; B−G 18.9, gri 8.8): mor çekirdek bu kanalda "
            "belirgin, pembe eritrosit ve plazma nötr.",
            [(PRE / "renk_kanallari.png", "Aday kanallar ve çekirdek–arka plan ayrışma skorları.")])
    section("Renk normalizasyonu",
            "Normalizasyon yalnızca **zemin** (eritrosit + plazma) istatistiklerine dayanır: L\\* çarpımsal, "
            "a\\*/b\\* toplamsal hizalanır. Klasik Reinhard (tüm pikseller) bu veride sınıfa bağlı yapay bir "
            "renk ipucu üretiyordu, çünkü görüntünün renk dağılımı boyadan çok içerikten (çekirdek yoğunluğu) "
            "etkileniyor.",
            [(PRE / "renk_normalizasyonu.png", "Normalizasyon öncesi ve sonrası; zemin rengi tutarlı hâle gelir.")])
    section("Gürültü azaltma",
            "**Medyan 5x5**, Gaussian 5x5 ile aynı oranda gürültü siler (%38) ama kenarı daha iyi korur "
            "(0.94'e karşı 0.89). Filtre CLAHE'den önce uygulanır, çünkü CLAHE var olan gürültüyü de büyütür.",
            [(PRE / "gurultu_filtreleri.png", "Filtre türleri ve Canny kenar haritaları.")])
    section("Kontrast iyileştirme",
            "Global histogram eşitleme arka plan gürültüsünü ~26 kat büyüttü (Fisher 22.0 → 3.4). **CLAHE "
            "(clipLimit 1.0, 64 px karo)** gürültüyü düşük tutarken ayrışmayı korudu (Fisher 18.2).",
            [(PRE / "kontrast.png", "Orijinal, histogram eşitleme ve farklı clipLimit değerleriyle CLAHE.")])
    section("Tüm aşamalar", "Her sınıftan örneklerde ön işleme zinciri:",
            [(PRE / "pipeline_ornekleri.png", "Orijinal → 256x256 → dolgu maskesi → renk normalizasyonu → "
                                              "ters Lab b* → medyan → CLAHE.")])


def details_segmentasyon() -> None:
    """Segmentasyon: ölçek ve üç yöntemin karşılaştırması."""
    section("Eritrosit çapı ile ölçek",
            "Görüntüler farklı büyütmelerde. Tüm boyut parametreleri (en küçük çekirdek, marker yüksekliği, "
            "kırpım payı) her görüntüde tahmin edilen **eritrosit çapına** oranlanır.",
            [(SEG / "eritrosit_boyutu.png", "Eritrosit çapı tahmini.")])
    section("Üç yöntemin karşılaştırması",
            "Otsu eşikleme, Lab uzayında K-means (k = 3) ve marker kontrollü Watershed, elle işaretlenmiş maske "
            "olmadığından etiket gerektirmeyen altı ölçütle karşılaştırıldı. **K-means** nihai sıra skorunda öne "
            "çıktı: parlaklığı da kullandığı için yoğun AML yaymalarında koyu çekirdeği açık sitoplazmadan ayırıyor. "
            "Zayıf yanı, soluk normal yaymalarda bazen hiç çekirdek bulamaması; bu durumda Otsu'ya dönülür.",
            [(SEG / "yontem_karsilastirma.png", "Üç yöntemin bulduğu çekirdek konturları."),
             (SEG / "kmeans_k_secimi.png", "K-means küme sayısı seçimi."),
             (SEG / "watershed_asamalari.png", "Watershed aşamaları: mesafe dönüşümü, markerlar, sonuç.")])


def details_oznitelik() -> None:
    """Öznitelikler: ölçek normalizasyonu, GLCM doku, dağılımlar."""
    section("Ölçek normalizasyonu",
            "Yakın çekimlerde aynı çekirdek ~40 kat fazla piksel kaplar ve yakın çekimlerin neredeyse tamamı "
            "ALL'dır. Ham piksel ölçüleri bu yüzden \"büyütmeyi\" öğretir. Boyutlar eritrosit çapına oranlandı "
            "ve her hücre eritrosit çapı 10 px olacak şekilde ortak ölçeğe getirildi: görüntü tipi tahmininde "
            "ham alan AUC 0.99, oranlanmış alan 0.46.",
            [(FEAT / "olcek_normalizasyonu.png", "Ham ve oranlanmış ölçülerin görüntü tipini ele verme düzeyi.")])
    section("GLCM doku öznitelikleri",
            "Gri seviye eş-oluşum matrisi, yan yana iki pikselin ton çiftlerinin sayım tablosudur. Düzgün "
            "kromatinde sayılar köşegende toplanır, kaba ve benekli kromatinde köşegenden uzağa yayılır. "
            "Contrast, dissimilarity, homogeneity, energy, correlation ve ASM; d = 1, 2, 3 mesafelerinde ve "
            "4 açının ortalamasıyla hesaplandı.",
            [(FEAT / "glcm_ornekleri.png", "Sınıf örneklerinde GLCM matrisleri ve doku değerleri.")])
    section("Öznitelik dağılımları", "En ayırt edici özniteliklerin sınıflara göre dağılımı:",
            [(FEAT / "oznitelik_dagilimlari.png", "Sınıflara göre öznitelik dağılımları.")])


def details_siniflandirma() -> None:
    """Sınıflandırma, risk skoru ve güven bayrağı."""
    st.markdown(
        "- **Model:** HistGradientBoosting (58 öznitelik), sınıf ağırlıkları dengeli (hücrelerin %77'si AML).\n"
        "- **Ayrım:** aynı kaynağın türevleri (augmentasyonlar, ALL-IDB türevleri) hiçbir zaman hem eğitimde hem "
        "testte bulunmaz (`StratifiedGroupKFold`, grup = kaynak grubu). Test seti %20, bir kez kullanıldı.\n"
        "- **Kalibrasyon:** temperature scaling; olasılıklar iyileşir, hiçbir hücrenin sınıfı değişmez.\n"
        "- **Risk skoru:** anormal (ALL + AML) hücre oranı. Eşikler geliştirme setinden: lösemi görüntülerinin "
        "≥ %98'i Düşük dışında, Healthy görüntülerinin ≥ %95'i Yüksek dışında kalacak şekilde.\n"
        "- **Güven bayrağı:** 3'ten az hücre, Otsu geri dönüşü veya hücrelerin yarısından fazlasının kenara "
        "değmesi sonucu düşük güvenli yapar.\n"
        "- Sayısal sonuçlar **Model Performansı** sayfasındadır.")
    show_figure(STAGE_OUTPUT_DIRS["risk"] / "risk_skoru_dagilimi_kalibre.png",
                "Geliştirme setinde sınıflara göre risk skoru dağılımı ve seçilen eşikler.")


def details_goruntu() -> None:
    """Girdi görüntüsü."""
    section("Girdi",
            "Mikroskobik kan yayması görüntüsü (JPG, PNG, TIF). Yayma (çok hücreli) ve yakın çekim (tek hücre) "
            "görüntüler desteklenir; görüntü tipi biliniyorsa kullanılır, yoksa görüntüden tahmin edilir. Görüntüler "
            "farklı büyütmelerde olduğu için sonraki tüm boyut parametreleri eritrosit çapına oranlanır.", [])


def details_hucre() -> None:
    """Hücre çıkarma."""
    section("Hücre çıkarma",
            "Segmentasyonun bulduğu her çekirdek için çekirdek ve çevresini içeren bir kırpım alınır. Kırpım payı "
            "eritrosit çapına oranlıdır; görüntü kenarına değen hücreler işaretlenir (kesik olabilirler) ve güven "
            "bayrağında kullanılır. Her hücre eritrosit çapı 10 px olacak şekilde ortak ölçeğe getirilir.", [])


DETAILS = {"goruntu": details_goruntu, "on_isleme": details_on_isleme, "segmentasyon": details_segmentasyon,
           "hucre": details_hucre, "oznitelik": details_oznitelik, "siniflandirma": details_siniflandirma,
           "risk": details_siniflandirma}


def page() -> None:
    """
    Yöntem sayfasını çizer: yatay akış diyagramı (seçili adım vurgulu), adım seçici ve seçili adımın açıklaması ile
    figürleri.
    """
    page_title("Yöntem", "Sistem yalnızca klasik görüntü işleme ve klasik makine öğrenmesiyle çalışır; her aşamada "
                         "alternatifler ölçülerek karşılaştırıldı. Ayrıntılar docs/sunum_notlari.md dosyasında.")
    disclaimer()
    names = {key: name for key, name, _ in FLOW_STEPS}
    selected = st.session_state.get(STEP_KEY) or "on_isleme"
    st.html(flow_html(selected))
    choice = st.segmented_control("Ayrıntısını görmek istediğiniz adım", list(names), format_func=names.get,
                                  default="on_isleme", key=STEP_KEY, width="stretch")
    DETAILS[choice or "on_isleme"]()
