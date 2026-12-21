"""
Arayüz sayfalarının ortak yardımcıları: önbellekli yükleme ve analiz, görsel hazırlama, Türkçe öznitelik
adları, uyarı ve rozet bileşenleri.

Bu modül yeni bir görüntü işleme veya sınıflandırma algoritması içermez; analiz src/pipeline.py ve
src/risk_report.py üzerinden yapılır. Buradaki görsel işlemler (büyütme, sınır çizimi) yalnızca gösterim içindir.
"""

import base64
import hashlib
import json
import pickle
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from skimage.segmentation import find_boundaries
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

from src.config import (
    ACTIVE_EVAL_SUFFIX,
    ANALYSIS_MODELS,
    CLASS_NAMES,
    DEFAULT_ANALYSIS_MODEL,
    IMAGE_SIZE,
    MODELS_DIR,
    OUTPUTS_DIR,
    PATIENT_MODEL_FILE,
    RISK_NO_CELL_LEVEL,
    RISK_RESULT_SUFFIX,
    SCALE_AUTO,
    STAGE_OUTPUT_DIRS,
)
from src.dataset import CLASS_COLORS
from src.utils import resolve_path

DISCLAIMER = ("**Araştırma ve eğitim amaçlı bir prototiptir; klinik teşhis aracı değildir.** "
              "Sonuçlar tıbbi karar için kullanılamaz; kesin tanı uzman hekim tarafından konur.")
CLASS_LABELS = {"ALL": "ALL (akut lenfoblastik lösemi)", "AML": "AML (akut miyeloid lösemi)",
                "Healthy": "Healthy (normal hücre)"}
# Risk rozeti renkleri: Düşük yeşil (Healthy sınıf rengiyle aynı), Orta kehribar, Yüksek yumuşak kırmızı.
# Orta için AML'nin mercan turuncusundan ayırt edilebilen sarıya yakın bir ton; Yüksek, sert kırmızı yerine gül kırmızısı.
RISK_COLORS = {"Düşük": CLASS_COLORS["Healthy"], "Orta": "#e3a01b", "Yüksek": "#d1495b", RISK_NO_CELL_LEVEL: "#8a939a"}
EXAMPLE_TYPE_NAMES = {"ALL": "ALL", "AML": "AML", "Healthy": "Healthy", "dusuk_guven": "Düşük güven"}
# Karşılaştırma görselinde kontur rengi: pembe/mor zeminde ve sınıf renklerinden ayrı görünen sarı
COMPARE_CONTOUR_COLOR = (255, 214, 0)
# Yüklenebilecek en küçük görüntü kenarı (px): daha küçük görüntüde eritrosit çapı tahmini anlamsızlaşır
MIN_IMAGE_SIDE = 64

# ---------------------------------------------------------------------------
# Türkçe öznitelik adları
# ---------------------------------------------------------------------------

SHAPE_NAMES = {
    "alan": "Alan / d²", "cevre": "Çevre / d", "dairesellik": "Dairesellik", "eksantrisite": "Eksantrisite",
    "solidity": "Doluluk (solidity)", "extent": "Kutu doluluğu (extent)", "buyuk_eksen": "Büyük eksen / d",
    "kucuk_eksen": "Küçük eksen / d", "eksen_orani": "Eksen oranı", "lob_sayisi": "Lob sayısı",
    "girinti_derinligi": "Girinti derinliği",
}
REGION_NAMES = {"cekirdek": "Çekirdek", "halka": "Çekirdek çevresi"}
CHANNEL_NAMES = {"L": "L* (parlaklık)", "a": "a* (kırmızı-yeşil)", "b": "b* (sarı-mavi)", "H": "ton (H)",
                 "S": "doygunluk (S)", "V": "değer (V)"}
GLCM_NAMES = {"contrast": "kontrast", "dissimilarity": "farklılık", "homogeneity": "homojenlik",
              "energy": "enerji", "correlation": "korelasyon", "ASM": "açısal ikinci moment (ASM)"}
GROUP_NAMES = {"sekil": "Şekil", "renk": "Renk", "doku": "Doku"}


def feature_name_tr(column: str) -> str:
    """
    Öznitelik sütun adını arayüzde gösterilecek Türkçe ada çevirir.

    Parametreler:
        column: features.py sütun adı (ör. "renk_cekirdek_V_ort", "doku_contrast_d2").

    Döndürür:
        Türkçe ad (ör. "Çekirdek değer (V) ortalaması", "GLCM kontrast (d=2)"); tanınmazsa sütun adı.
    """
    group, _, rest = column.partition("_")
    if group == "sekil":
        return SHAPE_NAMES.get(rest, rest)
    if group == "renk":
        parts = rest.split("_")
        if parts[0] == "fark":
            return "Çekirdek − çevre renk farkı (ΔE)" if parts[1] == "deltaE" else \
                f"Çekirdek − çevre farkı: {CHANNEL_NAMES.get(parts[1], parts[1])}"
        if len(parts) == 3:
            stat = "ortalaması" if parts[2] == "ort" else "std sapması"
            return f"{REGION_NAMES.get(parts[0], parts[0])} {CHANNEL_NAMES.get(parts[1], parts[1])} {stat}"
    if group == "doku":
        if rest == "entropi":
            return "Entropi"
        prop, _, dist = rest.rpartition("_")
        return f"GLCM {GLCM_NAMES.get(prop, prop)} ({dist.replace('d', 'd=')})"
    return column


# ---------------------------------------------------------------------------
# Görünüm: stil, marka, sayfa başlığı, bilgi şeridi
# ---------------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
STYLE_FILE = APP_DIR / "stil.css"
SETTINGS_FILE = APP_DIR / "arayuz_ayarlari.toml"
DEFAULT_SETTINGS = {"alt_baslik": "Araştırma prototipi", "surum": ""}
# Arayüz renkleri (app/stil.css ile aynı): ana renk tema primaryColor'ı (canlı mavi), koyu ton hover ve vurgulu metin,
# gök mavisi ikincil vurgu; sınıf renkleri (CLASS_COLORS) sınıflara, risk renkleri risk seviyesine ayrılmıştır.
UI_PRIMARY = "#1a6fd6"
UI_PRIMARY_DEEP = "#0b3d91"
UI_PRIMARY_SOFT = "#38bdf8"
UI_TEXT = "#0f1f3a"
UI_MUTED = "#4f5d75"
UI_LINE = "#e3eaf5"
UI_PENDING = "#d9dee2"
GRAPHICS_DIR = APP_DIR / "gorseller"
# CSS'e base64 data URI olarak gömülen elle çizilmiş SVG'ler: {CSS değişkeni: dosya}
BACKGROUND_SVGS = {"hero-illustrasyon": "hero_illustrasyon.svg"}
APP_NAME = "Lösemi Tarama ve Tanı Destek Sistemi"
APP_SENTENCE = ("Mikroskobik kan yayması görüntülerinde lökosit çekirdeklerini bulur, her hücreyi ALL, AML veya normal "
                "olarak sınıflar ve anormal hücre oranından risk seviyesi hesaplar.")
SHORT_DISCLAIMER = ("Araştırma ve eğitim amaçlı prototip; klinik teşhis aracı değildir. Sonuçlar tıbbi karar için "
                    "kullanılamaz, kesin tanı uzman hekim tarafından konur.")
# Stilize hücre simgesi (telifsiz, elle çizildi): dış zar, çekirdek ve iki granül
LOGO_SVG = (
    "<svg width='34' height='34' viewBox='0 0 34 34' xmlns='http://www.w3.org/2000/svg' aria-hidden='true'>"
    "<defs><linearGradient id='logo-g' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#0b3d91'/>"
    "<stop offset='0.55' stop-color='#1a6fd6'/><stop offset='1' stop-color='#38bdf8'/></linearGradient></defs>"
    "<rect width='34' height='34' rx='10' fill='url(#logo-g)'/>"
    "<circle cx='17' cy='17' r='10.5' fill='none' stroke='#ffffff' stroke-width='1.8' opacity='0.9'/>"
    "<ellipse cx='16.2' cy='17.4' rx='4.4' ry='5.6' transform='rotate(-28 16.2 17.4)' fill='#ffffff'/>"
    "<circle cx='23.3' cy='12.2' r='1.3' fill='#bae6fd'/><circle cx='11.6' cy='22.4' r='1.1' fill='#bae6fd'/></svg>")
INFO_ICON = ("<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 16 16'><circle cx='8' cy='8' r='7' fill='none' "
             "stroke='#1a6fd6' stroke-width='1.4'/><rect x='7.3' y='7' width='1.4' height='4.6' rx='0.7' fill='#1a6fd6'/>"
             "<circle cx='8' cy='4.8' r='0.85' fill='#1a6fd6'/></svg>")
# Adım şeridi: (gösterilen ad, pipeline ilerleme aşamaları). src.pipeline.run_pipeline'ın progress geri çağrısındaki
# aşama adları bu altı adıma birebir eşlenir; "Tamamlandı" tüm adımları dolu gösterir.
PIPELINE_STEPS = [
    ("Ön işleme", ("Başlıyor", "Ön işleme")),
    ("Segmentasyon", ("Segmentasyon",)),
    ("Hücre çıkarma", ("Hücre çıkarma",)),
    ("Öznitelik", ("Öznitelik çıkarma",)),
    ("Sınıflandırma", ("Sınıflandırma",)),
    ("Risk raporu", ("Risk skoru ve görselleştirme",)),
]
# Adım simgeleri (elle çizilmiş 24x24 çizgi simgeler; CSS maskesi olarak kullanılır, renk durumdan gelir):
# ayar sürgüleri, çekirdekli hücre, kırpma, çubuk grafik, üç kategori, rapor sayfası.
_SVG_HEAD = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='#000' stroke-width='2' "
             "stroke-linecap='round' stroke-linejoin='round'>")
STEP_ICONS = [
    "<path d='M4 7h10M18 7h2M4 17h4M12 17h8'/><circle cx='16' cy='7' r='2'/><circle cx='10' cy='17' r='2'/>",
    "<circle cx='12' cy='12' r='8.5' stroke-dasharray='3 2.6'/>"
    "<ellipse cx='11.5' cy='12.5' rx='3.2' ry='4.2' transform='rotate(-25 11.5 12.5)' fill='#000'/>",
    "<path d='M7 3v14h14'/><path d='M3 7h14v14'/>",
    "<path d='M3 20h18'/><path d='M6 20v-8M12 20V5M18 20v-5'/>",
    "<circle cx='7' cy='7' r='3'/><rect x='14' y='4' width='6' height='6' rx='1'/><path d='M7 14l3.5 6h-7z'/>"
    "<circle cx='17' cy='17' r='3'/>",
    "<path d='M6 3h8l4 4v14H6z'/><path d='M14 3v4h4'/><path d='M9 12h6M9 16h4'/>",
]
# Model renkleri (grafiklerde v2 / v4 karşılaştırması): v2 ana renk, v4 sınıf ve risk renklerinden ayrışan mor
MODEL_COLORS = {"v2": UI_PRIMARY, "v4": "#8b6fd6"}
# Durum noktaları (kenar çubuğu sistem durumu)
STATUS_COLORS = {"hazir": CLASS_COLORS["Healthy"], "yukleniyor": "#9aa5ae", "yuklenmedi": "#c4ccd2", "hata": "#d1495b"}
STATUS_TEXT = {"hazir": "hazır", "yukleniyor": "yükleniyor", "yuklenmedi": "yüklenmedi", "hata": "hata"}
# Eğitim kaynaklarının ülkeleri (veri setlerinin yayın bilgisinden). Kaggle veri setinin klinik kaynağı belirtilmediği
# için ülke sayısına katılmaz.
# Hero kartının dar alt satırı için kısa kaynak adları
SOURCE_SHORT = {"LeukemiaAttri": "LA"}
SOURCE_COUNTRIES = {"Kaggle": None, "ALL-IDB": "İtalya", "Münih": "Almanya", "LeukemiaAttri": "Pakistan"}
# Model yükleme için bekleme sınırı (sn). WSL'de ilk yükleme ~2 sn (sklearn içe aktarma dahil); 90 sn, yavaş bir diskte
# bile yeterli pay bırakır, ama engellenmiş bir paket yüzünden takılan yüklemede kullanıcıyı sonsuza dek bekletmez.
MODEL_LOAD_TIMEOUT = 90


@st.cache_data(show_spinner=False)
def ui_settings() -> dict:
    """
    Arayüz marka ayarlarını (alt başlık, sürüm) app/arayuz_ayarlari.toml'dan okur; dosya yoksa varsayılanlar.

    Döndürür:
        {alt_baslik, surum} sözlüğü.
    """
    import tomllib

    if not SETTINGS_FILE.exists():
        return dict(DEFAULT_SETTINGS)
    with open(SETTINGS_FILE, "rb") as f:
        return {**DEFAULT_SETTINGS, **tomllib.load(f).get("marka", {})}


@st.cache_data(show_spinner=False)
def style_text() -> str:
    """app/stil.css içeriğini okur (yoksa boş metin)."""
    return STYLE_FILE.read_text(encoding="utf-8") if STYLE_FILE.exists() else ""


def svg_img(svg: str) -> str:
    """
    Satır içi SVG'yi <img> data URI'sine çevirir (st.html SVG etiketlerini temizlediği için).

    Parametreler:
        svg: SVG metni.

    Döndürür:
        <img> HTML'i.
    """
    import base64
    return f"<img alt='' src='data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}'/>"


@st.cache_data(show_spinner=False)
def generated_css() -> str:
    """
    Python'daki tek renk ve simge tanımlarından üretilen CSS: sınıf renkleri değişkenleri (--sinif-ALL vb.;
    src.dataset.CLASS_COLORS, PDF ve figürlerle aynı) ve adım simgelerinin maske kuralları (.ikon-0 ... .ikon-5).

    Döndürür:
        CSS metni.
    """
    vars_ = "".join(f"--sinif-{c}:{CLASS_COLORS[c]};" for c in CLASS_NAMES)
    for name, file in BACKGROUND_SVGS.items():
        path = GRAPHICS_DIR / file
        if path.exists():   # dosya yoksa ilgili desen katmanı çizilmez (CSS değişkeni tanımsız → arka plan yok)
            vars_ += f"--{name}:url(data:image/svg+xml;base64,{base64.b64encode(path.read_bytes()).decode()});"
    icons = "".join(
        f".ikon-{i}{{-webkit-mask-image:url(data:image/svg+xml;base64,"
        f"{base64.b64encode((_SVG_HEAD + body + '</svg>').encode()).decode()});"
        f"mask-image:url(data:image/svg+xml;base64,{base64.b64encode((_SVG_HEAD + body + '</svg>').encode()).decode()});}}"
        for i, body in enumerate(STEP_ICONS))
    return f":root{{{vars_}}}{icons}"


def inject_css() -> None:
    """Stil dosyasını ve üretilen CSS'i sayfaya ekler (her çalıştırmada bir kez, giriş noktasından çağrılır)."""
    st.html(f"<style>{style_text()}{generated_css()}</style>")


def sidebar_brand() -> None:
    """Kenar çubuğunun üstündeki marka bloğu: hücre simgesi, proje adı ve ayardan okunan alt başlık."""
    st.html(f"<div class='marka'>{svg_img(LOGO_SVG)}<div><div class='marka-ad'>{APP_NAME}</div>"
            f"<div class='marka-alt'>{ui_settings()['alt_baslik']}</div></div></div>")


# Ek analiz satırının nokta renkleri: açık mor (ek analiz kartının rengi), kapalı gri, dosya yok kırmızı
EXTRA_STATUS_COLORS = {"acik": "#8b5cf6", "kapali": "#c4ccd2", "hata": "#d1495b"}


def status_row(key: str, name: str, status: str, color: str, value: str, path: str, selected: bool) -> str:
    """
    Sistem durumunun tek satırı: renkli nokta; ad ve isteğe bağlı "seçili" etiketi üst satırda (ad sarabilir, etiket
    kesilmez), durum metni altta.

    Parametreler:
        key: data-model değeri (test için).
        name: Gösterilen ad.
        status: data-durum değeri.
        color: Nokta rengi.
        value: Durum metni (ör. "hazır · 1,2 sn").
        path: Fare ile üzerine gelince gösterilen model dosyası.
        selected: Seçili model mi.

    Döndürür:
        HTML metni.
    """
    mark = "<span class='durum-secili'>seçili</span>" if selected else ""
    return (f"<div class='durum-satir' data-model='{key}' data-durum='{status}' title='{path}'>"
            f"<span class='durum-nokta' style='background:{color}'></span><div class='durum-metin'>"
            f"<div class='durum-ust'><span class='durum-ad'>{name}</span>{mark}</div>"
            f"<div class='durum-deger'>{value}</div></div></div>")


def sidebar_status_html(selected: str | None = None) -> str:
    """
    Kenar çubuğunun altındaki sistem durumu: her analiz modeli için renkli nokta (yeşil hazır, gri yükleniyor /
    yüklenmedi, kırmızı hata), yükleme süresi, scikit-learn ve arayüz sürümü, kısa klinik uyarı.

    Parametreler:
        selected: Analiz sayfasında seçili model anahtarı (işaretlenir); None ise işaret yok.

    Döndürür:
        HTML metni (her satır data-durum özniteliğini taşır; test için).
    """
    rows = []
    for key, spec in ANALYSIS_MODELS.items():
        state = model_state(key)
        status = state["durum"] if state else "yuklenmedi"
        extra = f" · {fmt_dec(state['sure'], 1)} sn" if state and status == "hazir" and state["sure"] is not None else ""
        rows.append(status_row(key, spec["ad"], status, STATUS_COLORS[status], f"{STATUS_TEXT[status]}{extra}",
                               f"models/{spec['dosya']}.joblib", key == selected))
    # Deneysel ek analiz (blast_tipi_v1): yalnızca Hasta modunda, açıkken kullanılır; dosyası yoksa kırmızı
    exists = (MODELS_DIR / f"{PATIENT_MODEL_FILE}.joblib").exists()
    on = bool(st.session_state.get("hasta_deneysel", False))
    status = "acik" if exists and on else ("kapali" if exists else "hata")
    rows.append(status_row(PATIENT_MODEL_FILE, PATIENT_MODEL_FILE, status, EXTRA_STATUS_COLORS[status],
                           {"acik": "deneysel · açık", "kapali": "deneysel · kapalı", "hata": "dosya yok"}[status],
                           f"models/{PATIENT_MODEL_FILE}.joblib", False))
    sk = sys.modules.get("sklearn")
    versions = [v for v in (f"scikit-learn {sk.__version__}" if sk is not None else "", ui_settings()["surum"]) if v]
    version_html = f"<div class='durum-surum'>{' · '.join(versions)}</div>" if versions else ""
    return (f"<div class='kenar-alt'><div class='durum-baslik'>Sistem durumu</div>{''.join(rows)}{version_html}"
            f"<div class='durum-uyari'>Araştırma ve eğitim amaçlı prototip; klinik teşhis aracı değildir.</div></div>")


def sidebar_footer(slot=None) -> None:
    """
    Kenar çubuğunun altındaki sistem durumu ve klinik uyarı.

    Parametreler:
        slot: Çizilecek st.empty() yer tutucusu (sayfa çalıştıktan sonra güncellemek için); None ise doğrudan çizilir.
    """
    target = slot if slot is not None else st
    target.html(sidebar_status_html(st.session_state.get("model_secimi")))


def info_strip(text: str = SHORT_DISCLAIMER, title: str = "Klinik uyarı") -> None:
    """
    Sakin bir bilgi şeridi: ince kenarlık, solda ana renkte çizgi ve bilgi simgesi.

    Parametreler:
        text: Şerit metni.
        title: Kalın başlık (boşsa yalnızca metin).
    """
    head = f"<b>{title}.</b> " if title else ""
    st.html(f"<div class='bilgi-serit'>{svg_img(INFO_ICON)}<div>{head}{text}</div></div>")


def disclaimer() -> None:
    """Klinik kullanım uyarısı (her sayfanın üstünde; sakin bilgi şeridi olarak)."""
    info_strip()


def page_title(title: str, sentence: str = "") -> None:
    """
    Sayfa başlığı ve altında tek cümlelik açıklama (tüm sayfalarda aynı biçim).

    Parametreler:
        title: Sayfa başlığı (h1).
        sentence: Açıklama cümlesi.
    """
    # Analiz sayfasındaki hero ile aynı mavi gradyanlı başlık bandı (daha kısa; app/stil.css .st-key-sayfa_baslik)
    with st.container(key="sayfa_baslik"):
        st.title(title)
        if sentence:
            st.html(f"<div class='sayfa-alt'>{sentence}</div>")


def fmt_dec(x: float, digits: int = 2) -> str:
    """Sayıyı ondalık virgülle yazar (ör. 0.967 → "0,97")."""
    return f"{float(x):.{digits}f}".replace(".", ",")


def kaggle_test_f1() -> tuple[float, int]:
    """
    Varsayılan modelin Kaggle kilitli test setindeki görüntü makro F1'i (hücre bulunamayan görüntü = hata).

    Kaynak outputs/evaluation/test_metrikleri<etkin sonek>.csv.

    Döndürür:
        (makro F1, görüntü sayısı).

    Hata:
        Dosya, satır veya sütun yoksa istisna (çağıran gizler).
    """
    table = output_csv("evaluation", f"test_metrikleri{ACTIVE_EVAL_SUFFIX}.csv")
    row = table[table["duzey"] == "goruntu (tum; hucre yok = hata)"].iloc[0]
    return float(row["makro_f1"]), int(row["n"])


def training_sources() -> list[str]:
    """
    Çok kaynaklı modelin (v4) eğitim veri kaynakları; outputs/leukemiaattri/v4_model_ozeti.csv'deki kaynak × sınıf
    hücre sayılarından.

    Döndürür:
        Kaynak adları (SOURCE_COUNTRIES sırasıyla).
    """
    table = output_csv("leukemiaattri", "v4_model_ozeti.csv")
    pairs = json.loads(table["egitim_kaynak_sinif"].iat[0])
    found = {k.split("|")[0] for k in pairs}
    order = list(SOURCE_COUNTRIES)
    return sorted(found, key=lambda s: order.index(s) if s in order else len(order))


def patient_level_score() -> tuple[float, int, int]:
    """
    Deneysel hasta düzeyi ALL/AML tanısının iç içe CV dengeli doğruluğu (outputs/hasta_tani/ic_ice_v2_sonuc.csv).

    Döndürür:
        (dengeli doğruluk, doğru hasta, hasta sayısı).
    """
    row = output_csv("hasta_tani", "ic_ice_v2_sonuc.csv").iloc[0]
    return float(row["deger"]), int(row["hasta_dogru"]), int(row["hasta_n"])


def feature_count() -> tuple[int, int]:
    """
    Sınıflandırıcının öznitelik sayısı ve grup sayısı (outputs/features/oznitelik_onemi.csv; her satır bir öznitelik).

    Döndürür:
        (öznitelik sayısı, grup sayısı).
    """
    table = output_csv("features", "oznitelik_onemi.csv")
    return len(table), table["oznitelik"].str.split("_").str[0].nunique()


# Analiz modellerinin eğitim kaynakları: v2 yalnızca Kaggle; çok kaynaklı modeller kaynaklarını
# v4_model_ozeti.csv'den alır (None).
MODEL_SOURCES = {"v2": ["Kaggle"], "v4": None}


def model_badges(model_key: str) -> list[tuple[str, str, str]]:
    """
    Model kartı rozetleri: eğitim kaynak sayısı, Kaggle F1 ve dış veride (LeukemiaAttri TEST, Pakistan) sağlıklı hücre
    özgüllüğü. Sayılar outputs/ CSV'lerinden okunur; okunamayan rozet atlanır.

    - v2: Kaggle F1 kilitli test (evaluation/test_metrikleri), özgüllük evaluation/anormal_tespit_v2_v4.csv.
    - v4: Kaggle kilitli testi eğitimine girdiği için F1, Kaggle testin eğitim dışında kaldığı LOSO katı C'den
      (leukemiaattri/yapilandirma_sonuclari.csv, seçilen yapılandırma) okunur.

    Parametreler:
        model_key: config.ANALYSIS_MODELS anahtarı.

    Döndürür:
        (rozet rengi, metin, açıklama) listesi; renkler Streamlit rozet renkleri (gray, blue, green, orange, red).
    """
    out = []
    try:
        sources = MODEL_SOURCES.get(model_key) or training_sources()
        out.append(("gray", f"{len(sources)} eğitim kaynağı", ", ".join(sources)))
    except Exception:  # noqa: BLE001
        pass
    try:
        if model_key == DEFAULT_ANALYSIS_MODEL:
            out.append(("blue", f"Kaggle F1 {fmt_dec(kaggle_test_f1()[0])}", "Kilitli test, görüntü makro F1"))
        else:
            t = output_csv("leukemiaattri", "yapilandirma_sonuclari.csv")
            chosen = ANALYSIS_MODEL_CONFIG.get(model_key)
            value = float(t.loc[t["yapilandirma"] == chosen, "C_goruntu_makro_f1"].iat[0])
            out.append(("blue", f"Kaggle F1 {fmt_dec(value)} (LOSO)", "Kaggle kilitli test eğitim dışında (kat C)"))
    except Exception:  # noqa: BLE001
        pass
    try:
        t = output_csv("evaluation", "anormal_tespit_v2_v4.csv")
        t = t[t["veri"].str.startswith("LA TEST") & (t["alt_kume"] == "ALL+AML")
              & (t["model"] == f"{model_key}_kalibre")]
        value = float(t["ozgulluk"].iat[0])
        color = "green" if value >= 0.8 else "orange" if value >= 0.5 else "red"
        out.append((color, f"Dış özgüllük {fmt_dec(value)}", "LeukemiaAttri TEST (Pakistan), sağlıklı hücreler"))
    except Exception:  # noqa: BLE001
        pass
    return out


# Çok kaynaklı analiz modellerinin LeukemiaAttri yapılandırma tablosundaki satırı (model rozetleri için)
ANALYSIS_MODEL_CONFIG = {"v4": "a_cok_merkezli"}


def hero_metrics() -> list[dict]:
    """
    Ana sayfa üst alanındaki metrik kartlarının değerleri; hepsi outputs/ altındaki CSV'lerden okunur. Okunamayan
    (dosya veya sütun eksik) metrik listeye girmez, yani kartı gizlenir.

    Döndürür:
        {anahtar, deger, etiket, alt} sözlükleri listesi (en fazla 4).
    """
    def f1():
        value, n = kaggle_test_f1()
        return {"anahtar": "f1", "deger": fmt_dec(value), "etiket": "Kaggle test F1",
                "alt": f"Kilitli test · {n} görüntü"}

    def sources():
        names = training_sources()
        countries = {SOURCE_COUNTRIES[s] for s in names if SOURCE_COUNTRIES.get(s)}
        return {"anahtar": "kaynak", "deger": f"{len(names)} <span class='hero-ek'>/ {len(countries)}</span>",
                "etiket": "Veri kaynağı / ülke", "alt": " · ".join(SOURCE_SHORT.get(s, s) for s in names)}

    def patient():
        value, ok, n = patient_level_score()
        return {"anahtar": "hasta", "deger": fmt_dec(value), "etiket": "Hasta düzeyi ALL/AML",
                "alt": f"Deneysel · {ok}/{n} hasta"}

    def features():
        n, _ = feature_count()
        return {"anahtar": "oznitelik", "deger": str(n), "etiket": "Öznitelik",
                "alt": "Şekil · renk · doku"}

    out = []
    for fn in (f1, sources, patient, features):
        try:
            out.append(fn())
        except Exception:  # noqa: BLE001 — okunamayan metriğin kartı gösterilmez
            continue
    return out


def hero_html(metrics: list[dict]) -> str:
    """
    Metrik kartları ızgarasının HTML'i.

    Parametreler:
        metrics: hero_metrics çıktısı.

    Döndürür:
        HTML metni (kart yoksa boş metin).
    """
    if not metrics:
        return ""
    cards = "".join(f"<div class='hero-kart' data-metrik='{m['anahtar']}'><div class='hero-deger'>{m['deger']}</div>"
                    f"<div class='hero-etiket'>{m['etiket']}</div><div class='hero-alt'>{m['alt']}</div></div>"
                    for m in metrics)
    return f"<div class='hero-metrikler'>{cards}</div>"


def page_header() -> None:
    """
    Analiz sayfasının üst alanı (hero): solda başlık, tek cümle açıklama ve kısa işlem hattı notu; sağda outputs/
    CSV'lerinden okunan metrik kartları; altında klinik uyarı şeridi.
    """
    with st.container(key="hero"):
        left, right = st.columns([5, 6], gap="large", vertical_alignment="center")
        with left:
            st.html("<div class='hero-ust'>Sayısal görüntü işleme · klasik makine öğrenmesi</div>")
            st.title(APP_NAME)
            st.html(f"<div class='sayfa-alt hero-cumle'>{APP_SENTENCE}</div>")
        with right:
            html = hero_html(hero_metrics())
            if html:
                st.html(html)
    info_strip()


def section_title(title: str, note: str = "") -> None:
    """
    Sayfa içi bölüm başlığı ve isteğe bağlı tek cümlelik not.

    Parametreler:
        title: Başlık.
        note: Not cümlesi.
    """
    st.html(f"<div class='bolum-baslik'>{title}</div>" + (f"<div class='bolum-not'>{note}</div>" if note else ""))


def card_title(title: str, note: str = "") -> str:
    """
    Kart içi başlık ve not HTML'i.

    Parametreler:
        title: Başlık.
        note: Not.

    Döndürür:
        HTML metni.
    """
    return f"<div class='kart-baslik'>{title}</div>" + (f"<div class='kart-not'>{note}</div>" if note else "")


def badge_html(text: str, color: str) -> str:
    """
    Renkli, yuvarlak köşeli bir rozetin HTML'ini üretir.

    Parametreler:
        text: Rozet metni.
        color: Arka plan rengi (hex).

    Döndürür:
        HTML metni.
    """
    return f"<span class='rozet' style='background:{color}'>{text}</span>"


def risk_badge(level: str) -> str:
    """
    Risk seviyesi rozetinin HTML'ini üretir (Düşük yeşil, Orta turuncu, Yüksek kırmızı).

    Parametreler:
        level: Risk seviyesi metni.

    Döndürür:
        HTML metni.
    """
    return badge_html(level, RISK_COLORS.get(level, "#52514e"))


def legend_html() -> str:
    """
    Sınıf renkleri lejantının HTML'ini üretir (PDF rapordaki renklerle aynı).

    Döndürür:
        HTML metni.
    """
    items = "".join(f"<span class='oge'><span class='renk-kutu' style='background:{CLASS_COLORS[c]}'></span>"
                    f"{CLASS_LABELS[c]}</span>" for c in CLASS_NAMES)
    return f"<div class='sinif-sayilari' style='font-size:0.84rem;color:{UI_MUTED}'>{items}</div>"


def step_index(stage: str) -> int:
    """
    Pipeline ilerleme aşamasının adım şeridindeki sırasını bulur.

    Parametreler:
        stage: run_pipeline progress aşama adı.

    Döndürür:
        0-4 adım sırası; "Tamamlandı" (veya tanınmayan aşama) için 5 (tüm adımlar bitti).
    """
    for i, (_, stages) in enumerate(PIPELINE_STEPS):
        if stage in stages:
            return i
    return len(PIPELINE_STEPS)


def step_strip_html(active: int | None, note: str = "") -> str:
    """
    Pipeline aşamalarının ikonlu yatay adım şeridinin HTML'i: biten adımlar ana renkte dolu (onay işaretli bağlantı
    çizgisi), etkin adım halkalı ve nabız efektli, bekleyenler gri.

    Parametreler:
        active: Etkin adımın sırası (0-5); 6 = hepsi tamamlandı; None = analiz yok (yalnızca işlem hattı tanıtımı).
        note: Şeridin altında gösterilecek kısa durum metni (ör. "Görüntü 2/3").

    Döndürür:
        HTML metni (data-adim özniteliği etkin adımı taşır, analiz yoksa -1; test için).
    """
    n = len(PIPELINE_STEPS)
    items = []
    for i, (name, _) in enumerate(PIPELINE_STEPS):
        if active is None:
            kind = "bos"
        elif i < active:
            kind = "bitti"
        elif i == active:
            kind = "etkin"
        else:
            kind = "bekliyor"
        items.append(f"<div class='serit-adim {kind}'><div class='serit-ikon'><span class='ikon ikon-{i}'></span></div>"
                     f"<div class='serit-ad'>{name}</div></div>")
    if active is None:
        status = "İşlem hattı: bir görüntü analiz edildiğinde adımlar sırayla dolar"
    elif active >= n:
        status = "Analiz tamamlandı"
    else:
        status = f"Adım {active + 1}/{n}: {PIPELINE_STEPS[active][0]} sürüyor"
    note_html = f" · {note}" if note else ""
    return (f"<div class='serit' data-adim='{-1 if active is None else active}'>"
            f"<div class='serit-adimlar'>{''.join(items)}</div>"
            f"<div class='serit-durum'>{status}{note_html}</div></div>")


def risk_gauge_html(value: float | None, low: float, high: float, level: str) -> str:
    """
    Yarım daire risk göstergesi (yalnızca HTML/CSS): Düşük / Orta / Yüksek bölgeleri eşiklere göre renkli yay,
    ibre anormal hücre oranını gösterir.

    Parametreler:
        value: Anormal hücre oranı (0-1); None veya NaN ise ibre gösterilmez (hücre bulunamadı).
        low: Düşük/Orta eşiği.
        high: Orta/Yüksek eşiği.
        level: Risk seviyesi (renkli rozet olarak göstergenin altında).

    Döndürür:
        HTML metni.
    """
    lo, hi = 180 * min(max(low, 0), 1), 180 * min(max(high, 0), 1)
    arc = (f"conic-gradient(from -90deg at 50% 100%, {RISK_COLORS['Düşük']} 0deg {lo:.1f}deg, "
           f"{RISK_COLORS['Orta']} {lo:.1f}deg {hi:.1f}deg, {RISK_COLORS['Yüksek']} {hi:.1f}deg 180deg, "
           "transparent 180deg)")
    needle = ""
    if value is not None and not np.isnan(value):
        angle = -90 + 180 * min(max(float(value), 0.0), 1.0)
        needle = f"<div class='gosterge-ibre' style='transform:translateX(-50%) rotate({angle:.1f}deg)'></div>"
    return (f"<div class='gosterge'><div class='gosterge-yay' style='background:{arc}'></div>{needle}"
            f"<div class='gosterge-merkez'></div></div>"
            f"<div class='gosterge-olcek'><span>0</span><span>1</span></div>{risk_badge(level)}")


def low_confidence_html(reasons: list[str]) -> str:
    """
    Düşük güven bayrağı için sarı uyarı kartı.

    Parametreler:
        reasons: compute_risk "guven_nedenleri" listesi.

    Döndürür:
        HTML metni.
    """
    items = "".join(f"<li>{r}</li>" for r in reasons)
    return ("<div class='uyari-kart' data-guven='Düşük'><div class='uyari-baslik'>Düşük güvenli sonuç</div>"
            f"<div class='uyari-metin'>Sonucu dikkatle yorumlayın; nedenler:</div><ul>{items}</ul></div>")


def class_color_scale() -> alt.Scale:
    """Altair için sınıf renk ölçeği (ALL / AML / Healthy; src.dataset.CLASS_COLORS, PDF ve figürlerle aynı)."""
    return alt.Scale(domain=CLASS_NAMES, range=[CLASS_COLORS[c] for c in CLASS_NAMES])


def class_donut(counts: dict, height: int = 190) -> alt.Chart | None:
    """
    Hücre dağılımı için sınıf renkli halka (donut) grafik; ortada toplam hücre sayısı.

    Parametreler:
        counts: {sınıf: hücre sayısı}.
        height: Grafik yüksekliği (px).

    Döndürür:
        Altair grafiği; hiç hücre yoksa None.
    """
    total = int(sum(counts[c] for c in CLASS_NAMES))
    if total == 0:
        return None
    data = pd.DataFrame({"Sınıf": CLASS_NAMES, "Hücre": [int(counts[c]) for c in CLASS_NAMES]})
    data["Oran"] = data["Hücre"] / total
    radius = height / 2 - 8
    arc = alt.Chart(data).mark_arc(innerRadius=radius * 0.62, outerRadius=radius, stroke="#ffffff",
                                   strokeWidth=2).encode(
        theta=alt.Theta("Hücre:Q", stack=True), order=alt.Order("Sınıf:N", sort="ascending"),
        color=alt.Color("Sınıf:N", scale=class_color_scale(), legend=None),
        tooltip=[alt.Tooltip("Sınıf:N"), alt.Tooltip("Hücre:Q"), alt.Tooltip("Oran:Q", format=".1%")])
    center = pd.DataFrame({"t": [str(total)], "a": ["hücre"]})
    big = alt.Chart(center).mark_text(fontSize=24, fontWeight=600, dy=-6, color=UI_TEXT).encode(text="t:N")
    small = alt.Chart(center).mark_text(fontSize=11, dy=14, color=UI_MUTED).encode(text="a:N")
    return (arc + big + small).properties(height=height).configure_view(strokeWidth=0)


def summary_card_html(risk: dict, unit: str = "görüntü") -> str:
    """
    Büyük özet kartı: yarım daire risk göstergesi ve rozeti, anormal hücre oranı, toplam hücre (sınıf sayılarıyla) ve
    güven.

    Parametreler:
        risk: src.risk_report.compute_risk çıktısı (tek görüntü veya hasta havuzu).
        unit: "görüntü" veya "hasta" (alt açıklamalarda).

    Döndürür:
        HTML metni (risk hücresi data-risk özniteliğini taşır; test için).
    """
    from src.risk_report import fmt_pct

    level = risk["risk_seviyesi"]
    low, high = risk["esikler"]
    counts = risk["hucre_sayilari"]
    counts_html = " · ".join(f"<span style='white-space:nowrap'><span class='renk-kutu' style='background:"
                             f"{CLASS_COLORS[c]};width:0.6rem;height:0.6rem;margin-right:0.25rem'></span>{c} "
                             f"{counts[c]}</span>" for c in CLASS_NAMES)
    reasons = len(risk["guven_nedenleri"])
    scope = "hastanın tüm görüntüleri" if unit == "hasta" else "kenar hücreleri dahil"
    value = None if level == RISK_NO_CELL_LEVEL else risk["anormal_oran"]
    cells = [
        ("Risk seviyesi", risk_gauge_html(value, low, high, level),
         f"Düşük &lt; {low:.2f} ≤ Orta &lt; {high:.2f} ≤ Yüksek", "risk"),
        ("Anormal hücre oranı", f"<div class='ozet-deger'>{fmt_pct(risk['anormal_oran'])}</div>",
         f"(ALL + AML) / toplam · yumuşak oran {fmt_pct(risk['anormal_oran_yumusak'])}", ""),
        ("Toplam hücre", f"<div class='ozet-deger'>{risk['toplam_hucre']}</div>", f"{counts_html}<br>{scope}", ""),
        ("Güven", f"<div class='ozet-deger'>{risk['guven']}</div>",
         "Güven bayrağı yok" if not reasons else f"{reasons} neden (aşağıda)", ""),
    ]
    parts = []
    for label, value, sub, kind in cells:
        data = f" data-risk='{level}'" if kind == "risk" else ""
        parts.append(f"<div class='ozet-hucre'{data}><div class='etiket-kucuk'>{label}</div>{value}"
                     f"<div class='ozet-alt'>{sub}</div></div>")
    return f"<div class='ozet'>{''.join(parts)}</div>"


def class_counts_html(counts: dict) -> str:
    """
    Sınıf sayılarını sınıf renkli küçük işaretlerle tek satırda gösterir (renk kimliği taşır, sayı metin renginde).

    Parametreler:
        counts: {sınıf: sayı}.

    Döndürür:
        HTML metni.
    """
    items = "".join(f"<span class='oge'><span class='renk-kutu' style='background:{CLASS_COLORS[c]}'></span>{c}"
                    f"&nbsp;<b>{counts[c]}</b></span>" for c in CLASS_NAMES)
    return f"<div class='sinif-sayilari'>{items}</div>"


def show_figure(path: Path, caption: str | None = None, title: str | None = None, key: str | None = None) -> None:
    """
    outputs/ altındaki bir figürü kart içinde gösterir (isteğe bağlı başlık, altında tek cümle yorum); dosya yoksa
    bilgi mesajı verir (uygulama çökmez).

    Parametreler:
        path: Figür yolu.
        caption: Figürün altındaki yorum cümlesi.
        title: Kart başlığı.
        key: Kart kapsayıcısının anahtarı (verilmezse figür yolundan türetilir).
    """
    if not path.exists():
        st.info(f"Figür bulunamadı: `{path.relative_to(OUTPUTS_DIR.parent).as_posix()}`. İlgili analiz komutunu "
                "çalıştırın (README → Kurulum ve kullanım).")
        return
    key = key or "kart_fig_" + hashlib.sha1(str(path).encode()).hexdigest()[:10]
    with st.container(key=key):
        if title:
            st.html(card_title(title))
        st.image(str(path), width="stretch")
        if caption:
            st.caption(caption)


# ---------------------------------------------------------------------------
# Önbellekli dosya okuma
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame | None:
    """
    Bir CSV'yi okur ve önbelleğe alır.

    Parametreler:
        path: Dosya yolu.

    Döndürür:
        DataFrame; dosya yoksa None.
    """
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


def output_csv(stage: str, name: str) -> pd.DataFrame | None:
    """
    outputs/<aşama>/<ad> CSV'sini önbellekli okur.

    Parametreler:
        stage: Aşama adı (config.STAGE_OUTPUT_DIRS anahtarı).
        name: Dosya adı.

    Döndürür:
        DataFrame veya None.
    """
    return load_csv(str(STAGE_OUTPUT_DIRS[stage] / name))


# ---------------------------------------------------------------------------
# Model yükleme: arka plan iş parçacığı, zaman aşımı ve anlaşılır hata mesajları
# ---------------------------------------------------------------------------
#
# Önceki sürümde model st.cache_resource(show_spinner=...) içinde, sayfanın ana iş parçacığında yükleniyordu. Windows'ta
# Smart App Control scikit-learn'ün derlenmiş .pyd dosyalarını engellediğinde içe aktarma ya uzun süre takılıyor ya da
# hata veriyordu; hata önbelleğe alınmadığı için her yeniden çalıştırmada aynı bekleme tekrarlanıyordu. Şimdi yükleme
# ayrı bir iş parçacığında yapılır, durumu süreç genelindeki bir kayıtta tutulur; sayfa en fazla MODEL_LOAD_TIMEOUT sn
# bekler ve hata ya da zaman aşımında nedenini ve çözümünü yazar.

@st.cache_resource(show_spinner=False)
def _model_registry() -> dict:
    """
    Model yükleme durumlarının süreç genelindeki kaydı (tüm oturumlar paylaşır).

    Döndürür:
        {"kilit": threading.Lock, "durumlar": {model anahtarı: durum sözlüğü}}.
    """
    return {"kilit": threading.Lock(), "durumlar": {}}


def model_state(model_key: str) -> dict | None:
    """
    Bir modelin yükleme durumunu döndürür (yükleme hiç başlamadıysa None).

    Parametreler:
        model_key: config.ANALYSIS_MODELS anahtarı.

    Döndürür:
        {durum ("yukleniyor"/"hazir"/"hata"), bilgi (model_info çıktısı), hata (describe_load_error çıktısı), uyari,
        baslangic, sure} sözlüğü veya None.
    """
    return _model_registry()["durumlar"].get(model_key)


def describe_load_error(exc: BaseException, model_key: str) -> dict:
    """
    Model yükleme hatasını kullanıcının anlayacağı bir başlık ve çözüm önerisine çevirir.

    Ayırt edilen durumlar: model dosyası yok; scikit-learn kurulu değil; scikit-learn'ün derlenmiş dosyaları
    engellendi (Windows Smart App Control: "DLL load failed", "Application Control policy"); model dosyası farklı bir
    scikit-learn sürümüyle kaydedilmiş ya da bozuk; diğerleri.

    Parametreler:
        exc: Yükleme sırasında oluşan istisna.
        model_key: config.ANALYSIS_MODELS anahtarı.

    Döndürür:
        {baslik, metin, teknik} sözlüğü (teknik: istisna türü ve mesajı).
    """
    spec = ANALYSIS_MODELS.get(model_key, {})
    path = f"models/{spec.get('dosya', model_key)}.joblib"
    technical = f"{type(exc).__name__}: {exc}"
    low = technical.lower()
    sk = sys.modules.get("sklearn")
    installed = f"yüklü scikit-learn {sk.__version__}" if sk is not None and hasattr(sk, "__version__") else \
        "scikit-learn sürümü okunamadı"
    wsl = ("Uygulamayı WSL'den çalıştırın: `losemi` ardından `streamlit run app/streamlit_app.py` "
           "(README → Windows ve WSL).")
    if isinstance(exc, FileNotFoundError):
        command = "python -m src.classifier" if model_key == DEFAULT_ANALYSIS_MODEL else "python -m src.leukemiaattri son"
        return {"baslik": "Model dosyası bulunamadı.",
                "metin": f"`{path}` yok. Modeli `{command}` ile üretin ya da dosyayı `models/` altına koyun.",
                "teknik": technical}
    if isinstance(exc, ModuleNotFoundError) and exc.name == "sklearn":
        return {"baslik": "scikit-learn kurulu değil.",
                "metin": "Bağımlılıkları kurun: `pip install -r requirements.txt`. " + wsl, "teknik": technical}
    if isinstance(exc, ModuleNotFoundError) and (exc.name or "").startswith("sklearn."):
        return {"baslik": "Model dosyası bu scikit-learn sürümüyle uyumsuz.",
                "metin": f"Model farklı bir scikit-learn sürümüyle kaydedilmiş ({installed}). requirements.txt'teki "
                         "sürümü kurun veya modeli yeniden eğitin.", "teknik": technical}
    if isinstance(exc, (ImportError, OSError)) and any(k in low for k in (
            "dll", "application control", "policy", ".pyd", "sklearn", "scikit", "blocked", "engellen")):
        return {"baslik": "scikit-learn yüklenemedi.",
                "metin": "Windows'ta Smart App Control, scikit-learn'ün derlenmiş dosyalarını (.pyd / DLL) "
                         "engelliyor olabilir. " + wsl, "teknik": technical}
    if isinstance(exc, ImportError):
        return {"baslik": "Gerekli bir paket yüklenemedi.",
                "metin": f"`pip install -r requirements.txt` ile bağımlılıkları kurun. {wsl}", "teknik": technical}
    if isinstance(exc, (AttributeError, ValueError, TypeError, KeyError, EOFError, pickle.UnpicklingError)):
        return {"baslik": "Model dosyası okunamadı.",
                "metin": f"`{path}` bozuk ya da farklı bir scikit-learn sürümüyle kaydedilmiş olabilir ({installed}). "
                         "Modeli yeniden üretin.", "teknik": technical}
    return {"baslik": "Model yüklenemedi.", "metin": f"`{path}` yüklenirken beklenmeyen bir hata oluştu.",
            "teknik": technical}


def start_model_load(model_key: str = DEFAULT_ANALYSIS_MODEL, retry: bool = False) -> dict:
    """
    Modeli arka plan iş parçacığında yüklemeye başlar (zaten yükleniyor ya da hazırsa yeniden başlatmaz).

    Uygulama açılırken varsayılan model için çağrılır (önceden yükleme); Analiz sayfası seçilen model için çağırır.
    İş parçacığı st.* çağırmaz; sonucu yalnızca durum sözlüğüne yazar. scikit-learn'ün sürüm uyuşmazlığı uyarısı
    (InconsistentVersionWarning) yakalanıp durumun "uyari" alanına yazılır.

    Parametreler:
        model_key: config.ANALYSIS_MODELS anahtarı.
        retry: True ise hata durumundaki model yeniden yüklenmeye çalışılır.

    Döndürür:
        Modelin durum sözlüğü (model_state ile aynı nesne).
    """
    registry = _model_registry()
    with registry["kilit"]:
        state = registry["durumlar"].get(model_key)
        if state is not None and not (retry and state["durum"] == "hata"):
            return state
        state = {"durum": "yukleniyor", "bilgi": None, "hata": None, "uyari": None, "baslangic": time.time(),
                 "sure": None}
        registry["durumlar"][model_key] = state

    def work() -> None:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                from src.pipeline import model_info
                info = model_info(model_key)
            version = [str(w.message) for w in caught if type(w.message).__name__ == "InconsistentVersionWarning"]
            state["uyari"] = version[0] if version else None
            state["bilgi"], state["durum"] = info, "hazir"
        except BaseException as exc:  # noqa: BLE001 — her hata kullanıcıya açıklamasıyla gösterilir
            state["hata"], state["durum"] = describe_load_error(exc, model_key), "hata"
        finally:
            state["sure"] = time.time() - state["baslangic"]

    threading.Thread(target=work, daemon=True, name=f"model-yukle-{model_key}").start()
    return state


def ensure_model(model_key: str = DEFAULT_ANALYSIS_MODEL) -> dict | None:
    """
    Seçilen modelin hazır olmasını bekler; beklerken geçen süreyi gösterir, hata ya da zaman aşımında açık bir hata
    mesajı ve "Yeniden dene" butonu çizer. Bekleme MODEL_LOAD_TIMEOUT sn ile sınırlıdır ve aynı yüklemenin
    toplam süresi üzerinden sayılır (her yeniden çalıştırmada baştan beklenmez).

    Parametreler:
        model_key: config.ANALYSIS_MODELS anahtarı.

    Döndürür:
        src.pipeline.model_info çıktısı; model kullanılamıyorsa None.
    """
    retry = bool(st.session_state.pop(f"model_yeniden_{model_key}", False))
    state = start_model_load(model_key, retry=retry)
    slot = st.empty()
    shown = -1
    while state["durum"] == "yukleniyor":
        elapsed = time.time() - state["baslangic"]
        if elapsed >= MODEL_LOAD_TIMEOUT:
            break
        if int(elapsed) != shown:
            shown = int(elapsed)
            slot.info(f"Model yükleniyor ({ANALYSIS_MODELS[model_key]['ad']})… {shown} sn", icon=":material/hourglass_top:")
        time.sleep(0.1)
    slot.empty()
    name = ANALYSIS_MODELS[model_key]["ad"]
    if state["durum"] == "hazir":
        if state["uyari"]:
            st.warning(f"Model yüklendi ancak scikit-learn sürüm uyarısı verdi; sonuçlar güvenilmez olabilir: "
                       f"{state['uyari']}", icon=":material/warning:")
        return state["bilgi"]
    if state["durum"] == "hata":
        err = state["hata"]
        st.error(f"**{name} yüklenemedi. {err['baslik']}** {err['metin']}\n\nTeknik ayrıntı: `{err['teknik']}`",
                 icon=":material/error:")
    else:
        st.error(f"**{name} {MODEL_LOAD_TIMEOUT} sn içinde yüklenemedi.** Yükleme takıldı. Windows'ta Smart App "
                 "Control scikit-learn'ün derlenmiş dosyalarını (.pyd) engelliyor ya da çok yavaşlatıyor olabilir. "
                 "Uygulamayı WSL'den çalıştırın: `losemi` ardından `streamlit run app/streamlit_app.py`.",
                 icon=":material/error:")
    st.button("Yeniden dene", icon=":material/refresh:", key=f"model_yeniden_dene_{model_key}",
              on_click=lambda: st.session_state.__setitem__(f"model_yeniden_{model_key}", True))
    return None


@st.cache_data(show_spinner=False)
def top_features(per_group: int = 5) -> pd.DataFrame:
    """
    Her öznitelik grubundan (şekil, renk, doku) ANOVA F sırasına göre en ayırt edici öznitelikleri seçer.

    Kaynak outputs/features/oznitelik_onemi.csv (Adım 4). Sınıf medyanları hücre değeriyle karşılaştırma için
    birlikte döndürülür.

    Parametreler:
        per_group: Grup başına öznitelik sayısı (5 → toplam 15).

    Döndürür:
        oznitelik, grup, ad, medyan_ALL, medyan_AML, medyan_Healthy sütunlu tablo (grup içinde önem sırasıyla).
    """
    table = output_csv("features", "oznitelik_onemi.csv")
    if table is None:
        return pd.DataFrame(columns=["oznitelik", "grup", "ad", "medyan_ALL", "medyan_AML", "medyan_Healthy"])
    table = table.assign(grup=table["oznitelik"].str.split("_").str[0]).sort_values("f_sirasi")
    out = table.groupby("grup", sort=False).head(per_group).copy()
    out["ad"] = out["oznitelik"].map(feature_name_tr)
    order = {g: i for i, g in enumerate(GROUP_NAMES)}
    out = out.sort_values(["grup", "f_sirasi"], key=lambda s: s.map(order) if s.name == "grup" else s)
    return out[["oznitelik", "grup", "ad", "medyan_ALL", "medyan_AML", "medyan_Healthy"]].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def example_images() -> pd.DataFrame:
    """
    Hazır örnek görüntüleri (reports/ornekler/ PDF'lerinin görüntüleri) listeler.

    Kaynak outputs/risk/ornek_secimi<sonek>.csv. Yalnızca kaynağı "bilinmiyor" olan görüntüler alınır
    (ALL-IDB türevleri lisans gereği gösterilmez).

    Döndürür:
        dosya_yolu, etiket, ornek_turu, metin sütunlu tablo; dosya yoksa boş tablo.
    """
    table = output_csv("risk", f"ornek_secimi{RISK_RESULT_SUFFIX}.csv")
    if table is None:
        return pd.DataFrame(columns=["dosya_yolu", "etiket", "ornek_turu", "metin"])
    table = table[table["kaynak"] == "bilinmiyor"].reset_index(drop=True)
    stems = table["dosya_yolu"].map(lambda p: " ".join(Path(p).stem.split()))
    table["metin"] = [f"{EXAMPLE_TYPE_NAMES.get(t, t)} — {s}" + (f" (gerçek sınıf: {e})" if t == "dusuk_guven" else "")
                      for t, s, e in zip(table["ornek_turu"], stems, table["etiket"])]
    return table[["dosya_yolu", "etiket", "ornek_turu", "metin"]]


# ---------------------------------------------------------------------------
# Görüntü hazırlama (yalnızca gösterim)
# ---------------------------------------------------------------------------

def decode_image(data: bytes) -> np.ndarray:
    """
    Yüklenen dosyanın baytlarını RGB görüntüye çevirir.

    Parametreler:
        data: Dosya içeriği (jpg, png, tif).

    Döndürür:
        RGB uint8 görüntü.

    Hata:
        ValueError: Dosya görüntü olarak çözülemezse veya görüntü çok küçükse (anlaşılır Türkçe mesajla).
    """
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Dosya görüntü olarak okunamadı. Dosya bozuk olabilir ya da biçimi desteklenmiyor "
                         "(desteklenen: JPG, PNG, TIF).")
    if min(bgr.shape[:2]) < MIN_IMAGE_SIDE:
        raise ValueError(f"Görüntü çok küçük ({bgr.shape[1]}x{bgr.shape[0]} px). En az {MIN_IMAGE_SIDE} px "
                         "kenarlı bir kan yayması görüntüsü yükleyin.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_display(image: np.ndarray, side: int = 512) -> np.ndarray:
    """
    Küçük görüntüyü (256 px ara çıktı, hücre kırpımı) gösterim için büyütür.

    Parametreler:
        image: Gri veya RGB görüntü; bool maske de olabilir.
        side: Hedef uzun kenar (px).

    Döndürür:
        uint8 görüntü.
    """
    img = image.astype(np.uint8) * 255 if image.dtype == bool else image
    scale = side / max(img.shape[:2])
    size = (max(1, round(img.shape[1] * scale)), max(1, round(img.shape[0] * scale)))
    return cv2.resize(img, size, interpolation=cv2.INTER_NEAREST if image.dtype == bool else cv2.INTER_CUBIC)


def boundary_overlay(rgb: np.ndarray, labels: np.ndarray, color: tuple[int, int, int],
                     scale: int = 2) -> np.ndarray:
    """
    Etiketli çekirdek maskesinin sınırlarını görüntünün üstüne çizer (gösterim için büyütülmüş).

    Etiketler en yakın komşuyla büyütülür, böylece birbirine değen çekirdeklerin ayrım çizgisi de görünür.

    Parametreler:
        rgb: 256x256 RGB görüntü.
        labels: Aynı boyutta etiketli maske (0 = zemin).
        color: Sınır rengi (RGB).
        scale: Büyütme çarpanı.

    Döndürür:
        Sınırları çizilmiş RGB görüntü.
    """
    big = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    big_labels = np.repeat(np.repeat(labels, scale, axis=0), scale, axis=1)
    big[find_boundaries(big_labels, mode="inner")] = color
    return big


def label_mask_image(labels: np.ndarray) -> np.ndarray:
    """
    Etiketli maskeyi siyah zemin üstünde beyaz çekirdekler olarak görselleştirir.

    Parametreler:
        labels: Etiketli maske.

    Döndürür:
        uint8 gri görüntü.
    """
    return (labels > 0).astype(np.uint8) * 255


def mask_overlay(rgb: np.ndarray, labels: np.ndarray, scale: int = 2) -> np.ndarray:
    """
    Segmentasyon maskesini görüntünün üstüne yarı saydam ana renkle boyar ve çekirdek sınırlarını çizer (yalnızca
    gösterim; görüntü büyütülür).

    Parametreler:
        rgb: 256x256 RGB görüntü.
        labels: Aynı boyutta etiketli maske (0 = zemin).
        scale: Büyütme çarpanı.

    Döndürür:
        RGB görüntü.
    """
    big = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    big_labels = np.repeat(np.repeat(labels, scale, axis=0), scale, axis=1)
    tint = np.array([int(UI_PRIMARY[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    inside = big_labels > 0
    # %55 maske rengi: çekirdek alanı belirgin, altındaki doku hâlâ seçilebilir
    big[inside] = 0.45 * big[inside] + 0.55 * tint
    out = big.clip(0, 255).astype(np.uint8)
    out[find_boundaries(big_labels, mode="inner")] = (255, 255, 255)
    return out


# ---------------------------------------------------------------------------
# Önbellekli analiz
# ---------------------------------------------------------------------------

def image_key(data: bytes) -> str:
    """
    Görüntü baytlarından kısa bir özet anahtarı üretir (önbellek anahtarı ve dosya adları için).

    Parametreler:
        data: Dosya içeriği.

    Döndürür:
        SHA-1 özetinin onaltılık metni.
    """
    return hashlib.sha1(data).hexdigest()


# Görüntü ölçeği seçiminin varsayılanı: şimdiye kadarki davranış (otomatik tahmin, tam görüntü). Anahtarlar
# src.pipeline.run_pipeline parametre adlarıdır.
DEFAULT_SCALE = {"scale": SCALE_AUTO, "manual_diameter": None, "single_cell": False}


def scale_key(scale: dict | None) -> str:
    """
    Ölçek seçiminden kısa önbellek anahtarı üretir (aynı görüntünün farklı ölçekli sonuçları karışmasın).

    Parametreler:
        scale: DEFAULT_SCALE biçiminde seçim veya None (otomatik).

    Döndürür:
        Ör. "la_None_True".
    """
    return "_".join(str(v) for v in (scale or DEFAULT_SCALE).values())


def visible_parts(result: dict) -> tuple[dict, np.ndarray]:
    """
    Gösterilecek ara çıktılar ve etiket maskesi. Tek hücre kırpımında 256 px tuvalin çoğu siyah dolgudur; yalnızca
    kırpımın bulunduğu pencere döndürülür. Diğer analizlerde değişiklik yapılmaz.

    Parametreler:
        result: run_pipeline çıktısı.

    Döndürür:
        (ön işleme ara çıktıları, etiketli çekirdek maskesi).
    """
    steps, seg = result["on_isleme"], result["segmentasyon"]
    if not seg["tek_hucre"]:
        return steps, seg["etiketler"]
    x0, y0, x1, y1 = seg["geometri"]["pencere"]
    window = (slice(y0, y1), slice(x0, x1))
    return {k: v if k == "orijinal" else v[window] for k, v in steps.items()}, seg["etiketler"][window]


@st.cache_data(show_spinner=False, max_entries=16)
def analyze_cached(data: bytes, name: str, model_key: str = DEFAULT_ANALYSIS_MODEL, scale: dict | None = None,
                   _progress=None) -> dict:
    """
    Görüntüyü uçtan uca pipeline'dan geçirir; aynı görüntü, model ve ölçek için sonuç önbellekten gelir.

    Parametreler:
        data: Görüntü dosyasının baytları (önbellek anahtarı bu içeriğin özetidir).
        name: Raporda görünecek dosya adı.
        model_key: Sınıflandırıcı (config.ANALYSIS_MODELS anahtarı; önbellek anahtarına girer).
        scale: Görüntü ölçeği seçimi (DEFAULT_SCALE biçimi: run_pipeline'ın scale, manual_diameter, single_cell
            parametreleri; önbellek anahtarına girer). None: otomatik.
        _progress: İsteğe bağlı ilerleme geri çağrısı (alt çizgili: önbellek anahtarına girmez).

    Döndürür:
        src.pipeline.run_pipeline çıktısı.
    """
    from src.pipeline import run_pipeline
    return run_pipeline(decode_image(data), image_name=name, progress=_progress, model_key=model_key,
                        **(scale or DEFAULT_SCALE))


def analyze_with_progress(data: bytes, name: str, model_key: str = DEFAULT_ANALYSIS_MODEL, strip=None,
                          note: str = "", final: bool = True, scale: dict | None = None) -> dict:
    """
    Analizi ayrı bir iş parçacığında çalıştırır ve ana iş parçacığında pipeline adım şeridini aşama aşama doldurur.

    Şerit önbellekli fonksiyonun içinde güncellenmez: Streamlit, önbellekli fonksiyon içindeki öğe çağrılarını
    kaydedip önbellekten okurken yeniden oynatır, dışarıda oluşturulmuş bir öğe için bu hata verir. Bu yüzden geri
    çağrı yalnızca paylaşılan bir sözlüğü günceller, şerit ana iş parçacığında çizilir. Önbellekten gelen sonuçta
    şerit doğrudan tamamlanmış görünür.

    Parametreler:
        data: Görüntü baytları.
        name: Görüntü adı.
        model_key: Sınıflandırıcı (config.ANALYSIS_MODELS anahtarı).
        strip: Şeridin çizileceği st.empty() yer tutucusu; None ise burada oluşturulur.
        note: Şerit altındaki durum metnine eklenecek not (hasta modunda "Görüntü 2/3: ad").
        final: True ise bitişte şerit "tamamlandı" durumunda bırakılır; False ise (hasta modunda ara görüntüler)
            son çizilen aşama durumu kalır ve bir sonraki görüntü üzerine yazar.
        scale: Görüntü ölçeği seçimi (analyze_cached ile aynı).

    Döndürür:
        run_pipeline çıktısı.

    Hata:
        Pipeline'ın fırlattığı hata aynen yeniden fırlatılır (şerit hata anındaki adımda kalır).
    """
    state = {"asama": "Başlıyor", "oran": 0.0, "sonuc": None, "hata": None}

    def report(stage: str, done: float) -> None:
        state["asama"], state["oran"] = stage, done

    def work() -> None:
        try:
            state["sonuc"] = analyze_cached(data, name, model_key, scale, _progress=report)
        except Exception as exc:  # noqa: BLE001 — hata ana iş parçacığında kullanıcıya gösterilir
            state["hata"] = exc

    placeholder = strip if strip is not None else st.empty()
    thread = threading.Thread(target=work, daemon=True)
    add_script_run_ctx(thread, get_script_run_ctx())
    thread.start()
    shown = None
    while thread.is_alive():
        active = step_index(state["asama"])
        if active != shown:
            placeholder.markdown(step_strip_html(active, note), unsafe_allow_html=True)
            shown = active
        time.sleep(0.1)
    thread.join()
    if state["hata"] is not None:
        raise state["hata"]
    if final:
        placeholder.markdown(step_strip_html(len(PIPELINE_STEPS), note), unsafe_allow_html=True)
    return state["sonuc"]


@st.cache_data(show_spinner="Üç segmentasyon yöntemi çalıştırılıyor...", max_entries=16)
def compare_methods(key: str, _steps: dict, diameter: float) -> dict:
    """
    Aynı ön işlenmiş görüntüde Otsu, K-means ve Watershed segmentasyonlarını çalıştırır.

    src.segmentation.METHODS kullanılır (pipeline ile aynı fonksiyonlar ve aynı eritrosit çapı).

    Parametreler:
        key: Görüntü özeti (önbellek anahtarı).
        _steps: preprocess ara çıktıları (anahtara girmez).
        diameter: Eritrosit çapı (px).

    Döndürür:
        {yöntem: etiketli maske} sözlüğü (sıra: otsu, kmeans, watershed).
    """
    from src.segmentation import METHODS
    return {m: METHODS[m](_steps, diameter) for m in ("otsu", "kmeans", "watershed")}


@st.cache_data(show_spinner="PDF rapor hazırlanıyor...", max_entries=16)
def pdf_bytes(key: str, _result: dict) -> bytes:
    """
    src.risk_report.generate_pdf_report ile PDF raporu üretir ve baytlarını döndürür.

    PDF geçici bir klasöre yazılır, okunur ve silinir (reports/ altına dosya bırakılmaz).

    Parametreler:
        key: Görüntü özeti + model + ölçek anahtarı (aynı görüntünün farklı ayarlı raporları karışmasın).
        _result: run_pipeline çıktısı (anahtara girmez).

    Döndürür:
        PDF dosyasının baytları.
    """
    from src.risk_report import generate_pdf_report
    with tempfile.TemporaryDirectory() as tmp:
        path = generate_pdf_report(_result, Path(tmp) / "rapor.pdf")
        return path.read_bytes()


@st.cache_resource(show_spinner="Deneysel blast tipi modeli yükleniyor...")
def load_blast_model_cached() -> tuple:
    """
    blast_tipi_v1'i bir kez yükler (app.hasta.load_blast_model; tüm oturumlar paylaşır).

    Döndürür:
        (model, meta).
    """
    from app.hasta import load_blast_model
    return load_blast_model()


@st.cache_data(show_spinner=False, max_entries=64)
def blast_rows_cached(key: str, model_key: str, _result: dict) -> tuple:
    """
    Bir görüntünün blast adaylarının yüksek çözünürlüklü öznitelikleri (app.hasta.blast_rows); aynı görüntü ve aynı
    sınıflandırıcı için önbellekten gelir.

    Parametreler:
        key: Görüntü özeti + ölçek anahtarı (önbellek anahtarı).
        model_key: Blast adaylarını belirleyen sınıflandırıcı (önbellek anahtarına girer).
        _result: run_pipeline çıktısı (anahtara girmez).

    Döndürür:
        (öznitelik tablosu, bilgi sözlüğü).
    """
    from app.hasta import blast_rows
    return blast_rows(_result)


@st.cache_data(show_spinner="Hasta raporu hazırlanıyor...", max_entries=16)
def patient_pdf_bytes(key: str, _results: list, _risk: dict, label: str, _blast: dict | None) -> bytes:
    """
    Hasta düzeyi PDF raporu (app.hasta.patient_pdf).

    Parametreler:
        key: Görüntü özetleri + model + deneysel bölüm durumu (önbellek anahtarı).
        _results: run_pipeline çıktıları.
        _risk: Hasta düzeyi risk.
        label: Hasta etiketi (anahtara girer).
        _blast: Deneysel blast tipi sonucu veya None.

    Döndürür:
        PDF baytları.
    """
    from app.hasta import patient_pdf
    return patient_pdf(_results, _risk, label, _blast)


@st.cache_data(show_spinner=False, max_entries=32)
def example_thumbnail(path: str, side: int = 220) -> np.ndarray | None:
    """
    Hazır örnek görüntünün küçük önizlemesi (yalnızca gösterim; uzun kenar side px).

    Parametreler:
        path: CSV'deki göreli yol (data/raw/...).
        side: Uzun kenar (px).

    Döndürür:
        RGB görüntü; dosya yoksa None.
    """
    data = example_bytes(path)
    if data is None:
        return None
    rgb = decode_image(data)
    scale = side / max(rgb.shape[:2])
    return cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def bytes_thumbnail(data: bytes, side: int = 220) -> np.ndarray | None:
    """
    Yüklenen görüntü baytlarının küçük önizlemesi; çözülemezse None.

    Parametreler:
        data: Dosya baytları.
        side: Uzun kenar (px).

    Döndürür:
        RGB görüntü veya None.
    """
    try:
        rgb = decode_image(data)
    except ValueError:
        return None
    scale = side / max(rgb.shape[:2])
    return cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def example_bytes(path: str) -> bytes | None:
    """
    Hazır örnek görüntünün baytlarını okur.

    Parametreler:
        path: CSV'deki göreli yol (data/raw/...).

    Döndürür:
        Baytlar; dosya yoksa None.
    """
    p = resolve_path(path)
    return p.read_bytes() if p.exists() else None


def preprocessing_panels(steps: dict) -> list[tuple[str, np.ndarray, str]]:
    """
    Ön işleme ara çıktılarını başlık ve bir cümlelik açıklamayla gösterim sırasına koyar.

    Parametreler:
        steps: preprocess ara çıktıları.

    Döndürür:
        (başlık, görüntü, açıklama) listesi.
    """
    return [
        ("Orijinal", steps["orijinal"],
         f"Yüklenen görüntü ({steps['orijinal'].shape[1]}x{steps['orijinal'].shape[0]} px)."),
        ("Boyutlandırılmış", steps["boyutlandirilmis"],
         f"En-boy oranı korunarak {IMAGE_SIZE}x{IMAGE_SIZE}'ya getirildi; boş kalan kenarlar dolduruldu."),
        ("Dolgu maskesi", steps["gecerli_maske"],
         "Beyaz: geçerli pikseller. Dolgu ve döndürmeden kalan koyu köşeler sonraki hesaplardan dışlanır."),
        ("Renk normalizasyonu", steps["renk_normalize"],
         "Zemin (eritrosit + plazma) rengi ortak bir hedefe hizalandı; çekirdek−zemin farkı korunur."),
        ("Lab b* kanalı (ters)", steps["kanal"],
         "Mor çekirdek bu kanalda parlak görünür; pembe eritrosit ve plazma nötr kalır."),
        ("Medyan filtre (5x5)", steps["filtreli"],
         "Tuz-biber gürültüsü azaltılır; çekirdek sınırları korunur."),
        ("CLAHE", steps["kontrast"],
         "Yerel kontrast artırıldı (clip 1.0, 64 px karo); segmentasyonun girdisi bu görüntüdür."),
    ]
