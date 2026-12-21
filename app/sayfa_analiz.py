"""
Analiz sayfası: hero alanı (başlık ve outputs/ CSV'lerinden metrik kartları) ve klinik uyarı şeridi, rozetli
seçilebilir model kartları ve iki sekme.

- Tek görüntü: görüntü kaynağı (kart; hazır örnekler üç grupta, app.hazir_ornekler); boş durumda büyük, ortalanmış
  yükleme alanı; analizde ikonlu adım şeridi, risk göstergeli özet kartı, düşük güven kartı, sekmeli görüntü
  kartı (orijinal / segmentasyon maskesi / işaretli hücreler), hücre dağılımı halka grafiği, belirgin PDF butonu,
  sekmeli aşama ayrıntıları.
- Hasta modu: aynı hastanın birden çok görüntüsü (önizleme ızgarası); hücreler birleştirilerek hasta özeti kartı,
  görüntü tablosu, isteğe bağlı (varsayılan kapalı) deneysel hasta düzeyi blast tipi (blast_tipi_v1), hasta PDF'i.

Yalnızca görünüm: analiz src.pipeline, risk src.risk_report, hasta birleştirmesi app.hasta üzerinden yapılır.
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.hasta import (
    EXPERIMENTAL_TITLE,
    EXPERIMENTAL_WARNING,
    blast_notes,
    blast_summary_text,
    image_table,
    patient_blast_type,
    patient_risk,
)
from app.hazir_ornekler import (
    EXAMPLES,
    GROUPS,
    LOCAL_MISSING_TEXT,
    example_files,
    group_examples,
    settings_text,
)
from app.ortak import (
    COMPARE_CONTOUR_COLOR,
    DEFAULT_SCALE,
    DISCLAIMER,
    GROUP_NAMES,
    PIPELINE_STEPS,
    analyze_with_progress,
    blast_rows_cached,
    boundary_overlay,
    bytes_thumbnail,
    card_title,
    class_counts_html,
    class_donut,
    compare_methods,
    ensure_model,
    example_thumbnail,
    fmt_dec,
    image_key,
    label_mask_image,
    legend_html,
    load_blast_model_cached,
    low_confidence_html,
    mask_overlay,
    model_badges,
    page_header,
    patient_level_score,
    patient_pdf_bytes,
    pdf_bytes,
    preprocessing_panels,
    scale_key,
    section_title,
    step_strip_html,
    summary_card_html,
    to_display,
    top_features,
    visible_parts,
)
from src.config import (
    ANALYSIS_MODELS,
    CLASS_NAMES,
    DEFAULT_ANALYSIS_MODEL,
    RISK_NO_CELL_LEVEL,
    SCALE_AUTO,
    SCALE_MANUAL,
    SCALE_MANUAL_RANGE,
    SCALE_OPTIONS,
    SCALE_WARNING,
)
from src.dataset import CLASS_COLORS
from src.risk_report import METHOD_NAMES, dominant_label, fmt_num, fmt_pct, scale_text

UPLOAD_TYPES = ["jpg", "jpeg", "png", "tif", "tiff"]
GRID_COLUMNS = 6       # Hücre ızgarasında satır başına kırpım: 1080p ekranda kırpımlar ~150 px kalır
PREVIEW_COLUMNS = 6    # Hasta modunda seçilen görüntülerin önizleme ızgarası
INPUT_KEY = "analiz_girdisi"
MODEL_KEY = "model_secimi"
SOURCE_KEY = "goruntu_kaynagi"
EXAMPLE_KEY = "secili_ornek"      # seçili hazır örnek (app.hazir_ornekler.EXAMPLES anahtarı; widget değildir)
COMPARE_KEY = "ornek_karsilastir"  # v2 / v4 yan yana karşılaştırması açık olan örnek
PATIENT_SOURCE_KEY = "hasta_kaynak"
PATIENT_LABEL_KEY = "hasta_etiketi"
PATIENT_KEY = "hasta_girdisi"
PATIENT_EXPERIMENTAL_KEY = "hasta_deneysel"
SOURCES = ["Hazır örnek", "Görüntü yükle"]
# Analiz modu: sekme yerine radyo (segment görünümü, app/stil.css) — ek analiz kartı tıklanınca Hasta moduna
# geçebilmek için mod bir oturum değişkeni olmalı (st.tabs programla değiştirilemez)
MODE_KEY = "analiz_modu"
MODES = ["Tek görüntü", "Hasta modu (çoklu görüntü)"]
EXTRA_BUTTON_KEY = "ek_analiz_dugme"
EXTRA_TITLE = "blast_tipi_v1 (deneysel, hasta düzeyi ALL/AML)"
EXTRA_SENTENCE = ("Hücre sınıflamaz; hastanın tüm blastlarından hastanın ALL mi AML mi olduğunu tahmin eder. Yalnızca "
                  "Hasta modunda, v2/v4'ün üstüne ek analiz olarak çalışır.")
WELCOME_UPLOAD_KEY = "karsilama_yukle"
# Görüntü ölçeği: üç ana kart; "Elle gir" yalnızca kapalı "Gelişmiş ayarlar" bölümünde
SCALE_KEY = "olcek_secimi"
SCALE_CROP_KEY = "olcek_tek_hucre"
SCALE_MANUAL_KEY = "olcek_elle_acik"
SCALE_VALUE_KEY = "olcek_elle_px"
SCALE_CARDS = {
    SCALE_AUTO: "Çoğu görüntü için. Alyuvarları tam görünen kan yaymaları.",
    "la": "Yalnızca bu veri setinin küçültülmemiş görüntüleri.",
    "munih": "Yalnızca bu veri setinin küçültülmemiş görüntüleri.",
}
# Model kartlarının görev cümlesi (yalnızca görünüm; model tanımı config.ANALYSIS_MODELS, rozet sayıları
# app.ortak.model_badges ile outputs/ CSV'lerinden)
MODEL_CARDS = {
    "v2": "Hücre ALL / AML / Healthy sınıflama ve görüntü risk skoru; kilitli test seti olan tek model.",
    "v4": "Araştırma modeli: farklı laboratuvarlarda sağlıklı hücreleri daha iyi tanır; ALL/AML ayrımı sınırlı.",
}


def model_caption(model_key: str) -> str:
    """
    Model kartının alt metni: görev cümlesi ve renkli rozetler (eğitim kaynağı sayısı, Kaggle F1, dış özgüllük).

    Parametreler:
        model_key: config.ANALYSIS_MODELS anahtarı.

    Döndürür:
        Markdown metni (Streamlit rozet sözdizimiyle).
    """
    badges = " ".join(f":{color}-badge[{text}]" for color, text, _ in model_badges(model_key))
    return f"{MODEL_CARDS.get(model_key, ANALYSIS_MODELS[model_key]['aciklama'])}  \n{badges}"


def choose_model() -> str:
    """
    Sınıflandırıcı modeli seçilebilir kartlar olarak seçtirir (ad, kısa görev, rozetler); varsayılan v2.
    Kart görünümü app/stil.css'te radyo grubuna verilir.

    Döndürür:
        Seçilen config.ANALYSIS_MODELS anahtarı.
    """
    keys = list(ANALYSIS_MODELS)
    return st.radio("Sınıflandırıcı model", keys, index=keys.index(DEFAULT_ANALYSIS_MODEL), key=MODEL_KEY,
                    format_func=lambda k: ANALYSIS_MODELS[k]["ad"], captions=[model_caption(k) for k in keys],
                    horizontal=True,
                    help="Rozetler: eğitimde kullanılan veri kaynağı sayısı; Kaggle kilitli testte görüntü makro F1 "
                         "(v4 için Kaggle testinin eğitim dışında kaldığı LOSO katı); LeukemiaAttri TEST'te (Pakistan) "
                         "sağlıklı hücre özgüllüğü. Model değiştirildiğinde sonuçlar yeniden analizle güncellenir.")


def experimental_on() -> bool:
    """Deneysel ek analiz (blast_tipi_v1) açık mı; tek kontrol noktası ek analiz kartıdır (varsayılan kapalı)."""
    return bool(st.session_state.get(PATIENT_EXPERIMENTAL_KEY, False))


def toggle_experimental() -> None:
    """
    Ek analiz kartının geri çağrısı: blast_tipi_v1'i açar / kapatır; açılınca kullanıcıyı Hasta moduna geçirir
    (model yalnızca hasta düzeyinde çalışır). Widget durumu çizimden önce güncellenir.
    """
    on = not experimental_on()
    st.session_state[PATIENT_EXPERIMENTAL_KEY] = on
    if on:
        st.session_state[MODE_KEY] = MODES[1]


def extra_card_html(on: bool, patient_mode: bool) -> str:
    """
    Ek analiz kartının içeriği: başlık, görev cümlesi, rozetler (Deneysel, hasta düzeyi doğruluk ve hasta sayısı
    outputs/hasta_tani/ic_ice_v2_sonuc.csv'den, tek laboratuvar), açıkken "Açık" rozeti; Tek görüntü modunda not.

    Parametreler:
        on: Ek analiz açık mı.
        patient_mode: Hasta modu seçili mi (değilse kart soluk çizilir).

    Döndürür:
        HTML metni (kart durumu data-acik / data-mod özniteliklerinde; test için).
    """
    badges = ["<span class='hap hap-turuncu'>Deneysel</span>"]
    try:
        value, ok, n = patient_level_score()
        badges += [f"<span class='hap hap-mor'>Hasta düzeyi {fmt_dec(value)}</span>",
                   f"<span class='hap hap-mor'>{ok}/{n} hasta</span>"]
    except Exception:  # noqa: BLE001 — sayı okunamazsa rozet atlanır
        pass
    badges.append("<span class='hap hap-gri'>Tek laboratuvar (LA)</span>")
    state = ("<span class='hap hap-acik'>Açık</span>" if on else "<span class='hap hap-kapali'>Kapalı</span>")
    note = "" if patient_mode else "<div class='ek-not'>Hasta modunda kullanılır</div>"
    action = "Kapatmak için karta tıklayın" if on else "Açmak için karta tıklayın; Hasta moduna geçilir"
    return (f"<div class='ek-kart' data-acik='{'evet' if on else 'hayir'}' data-mod='{'hasta' if patient_mode else 'tek'}'>"
            f"<div class='ek-ust'><span class='ek-baslik'>{EXTRA_TITLE}</span>{state}</div>"
            f"<div class='ek-cumle'>{EXTRA_SENTENCE}</div><div class='ek-rozetler'>{''.join(badges)}</div>"
            f"{note}<div class='ek-eylem'>{action}</div></div>")


def extra_analysis_card() -> None:
    """
    "Ek analiz" alt başlığı ve blast_tipi_v1 kartı. v2/v4 gibi bir alternatif değil, hasta modunda onların üstüne
    eklenen bir analizdir; kartın tamamı görünmez bir butonla kaplanır (tıklama ve klavye: Tab + Enter/boşluk).
    """
    patient_mode = st.session_state.get(MODE_KEY, MODES[0]) == MODES[1]
    st.html("<div class='etiket-kucuk ek-etiket'>Ek analiz</div>")
    with st.container(key="ek_analiz"):
        st.html(extra_card_html(experimental_on(), patient_mode))
        st.button(f"{EXTRA_TITLE}: aç / kapat", key=EXTRA_BUTTON_KEY, on_click=toggle_experimental, width="stretch")


def choose_mode() -> str:
    """
    Analiz modunu (Tek görüntü / Hasta modu) segment görünümlü radyoyla seçtirir.

    Döndürür:
        Seçilen mod (MODES elemanı).
    """
    return st.radio("Analiz modu", MODES, key=MODE_KEY, horizontal=True, label_visibility="collapsed")


def choose_scale() -> dict:
    """
    Görüntü ölçeğini seçtirir (iki analiz modunda ortak): üç kart (otomatik, iki hazır ayar), "Tek hücre kırpımı"
    anahtarı ve kapalı "Gelişmiş ayarlar" bölümünde elle eritrosit çapı girişi. Elle giriş açıksa kart seçimi yerine o
    kullanılır ve bu, kartların altında yazılır.

    Döndürür:
        DEFAULT_SCALE biçiminde seçim (run_pipeline parametreleri).
    """
    with st.container(key="kart_olcek"):
        cards = list(SCALE_CARDS)
        scale = st.radio(
            "Görüntü ölçeği", cards, key=SCALE_KEY, horizontal=True, format_func=lambda k: SCALE_OPTIONS[k]["ad"],
            captions=[SCALE_CARDS[k] + (f" Alyuvar çapı {SCALE_OPTIONS[k]['cap']:.0f} px." if SCALE_OPTIONS[k]["cap"]
                                        else "") for k in cards],
            help="Program hücre boyutlarını alyuvar (eritrosit) çapına göre ölçer. Alyuvarlar yarım ya da eksikse "
                 "otomatik tahmin yanılır; görüntünün kaynağı biliniyorsa hazır ayarı seçin.")
        crop = st.toggle("Tek hücre kırpımı", key=SCALE_CROP_KEY,
                         help="Görüntü, ortasında tek bir akyuvar olan dar bir kesitse açın: yalnızca ortadaki hücre "
                              "değerlendirilir. Birden çok hücreli görüntülerde kapalı bırakın.")
        with st.expander("Gelişmiş ayarlar"):
            manual = st.checkbox("Alyuvar çapını elle gir", key=SCALE_MANUAL_KEY)
            low, high = SCALE_MANUAL_RANGE
            value = st.number_input("Alyuvar çapı (px, yüklenen görüntünün pikselinde)", min_value=low, max_value=high,
                                    value=30.0, step=1.0, key=SCALE_VALUE_KEY, disabled=not manual)
        if manual:
            st.info(f"Elle girilen ölçek kullanılacak: {fmt_num(value, 1)} px (üstteki kart seçimi geçersiz).",
                    icon=":material/straighten:")
    return {"scale": SCALE_MANUAL if manual else scale, "manual_diameter": float(value) if manual else None,
            "single_cell": bool(crop)}


def example_settings_now() -> dict:
    """Widget'lardaki geçerli ayarları hazır örnek ayarlarıyla (EXAMPLES[...]["ayar"]) aynı biçimde döndürür."""
    state = st.session_state
    return {"model": state.get(MODEL_KEY, DEFAULT_ANALYSIS_MODEL),
            "olcek": SCALE_MANUAL if state.get(SCALE_MANUAL_KEY) else state.get(SCALE_KEY, SCALE_AUTO),
            "tek_hucre": bool(state.get(SCALE_CROP_KEY)), "hasta": state.get(MODE_KEY) == MODES[1],
            "ek_analiz": experimental_on()}


def example_patient_input(key: str) -> dict:
    """
    Hasta örneğinin analiz girdisini (görüntü baytları ve etiket) yerel klasörden okur.

    Parametreler:
        key: EXAMPLES anahtarı (hasta örneği).

    Döndürür:
        {"goruntuler": [{veri, ad}], "etiket"}.
    """
    return {"goruntuler": [{"veri": p.read_bytes(), "ad": p.name} for p in example_files(key)],
            "etiket": EXAMPLES[key]["ad"]}


def pick_example(key: str) -> None:
    """
    Hazır örneği seçer: önerilen ayarları widget'lara uygular (sonradan elle değiştirilebilir) ve analizi başlatır
    (buton geri çağrısı; widget durumu çizimden önce güncellenir). Modeli kullanıcıya bırakılan örnekte (Münih) model
    kartına dokunulmaz ve analiz başlatılmaz.

    Parametreler:
        key: EXAMPLES anahtarı.
    """
    ex, state = EXAMPLES[key], st.session_state
    settings, files = ex["ayar"], example_files(key)
    if not files:
        return
    state[EXAMPLE_KEY] = key
    state.pop(COMPARE_KEY, None)
    if settings["model"]:
        state[MODEL_KEY] = settings["model"]
    state[MODE_KEY] = MODES[1] if settings["hasta"] else MODES[0]
    state[SCALE_KEY], state[SCALE_CROP_KEY] = settings["olcek"], settings["tek_hucre"]
    state[SCALE_MANUAL_KEY] = False
    state[PATIENT_EXPERIMENTAL_KEY] = settings["ek_analiz"]
    scale = {"scale": settings["olcek"], "manual_diameter": None, "single_cell": settings["tek_hucre"]}
    if settings["hasta"]:
        state[PATIENT_SOURCE_KEY], state[PATIENT_LABEL_KEY] = SOURCES[0], ex["ad"]
        state[PATIENT_KEY] = {**example_patient_input(key), "model": settings["model"], "olcek": scale}
        return
    state[SOURCE_KEY] = SOURCES[0]
    if settings["model"]:
        state[INPUT_KEY] = {"veri": files[0].read_bytes(), "ad": files[0].name, "model": settings["model"],
                            "olcek": scale}
    else:
        state.pop(INPUT_KEY, None)   # önceki örneğin sonucu bu örneğinki sanılmasın


def toggle_compare(key: str) -> None:
    """
    "v2 / v4 karşılaştır" sonucunu açar / kapatır (buton geri çağrısı).

    Parametreler:
        key: EXAMPLES anahtarı.
    """
    st.session_state[COMPARE_KEY] = None if st.session_state.get(COMPARE_KEY) == key else key


def example_card(key: str, selected: bool) -> None:
    """
    Tek bir hazır örneğin kartı: önizleme, gerçek cevap, önerilen ayar, beklenen sonuç ve seçme butonu.

    Parametreler:
        key: EXAMPLES anahtarı.
        selected: Örnek şu an seçili mi.
    """
    ex = EXAMPLES[key]
    with st.container(key=f"ornek_kutu_{key}"):
        thumb = example_thumbnail(str(example_files(key)[0]))
        if thumb is not None:
            st.image(thumb, width="stretch")
        facts = (("Gerçek cevap", ex["gercek"]), ("Önerilen ayar", settings_text(ex["ayar"])),
                 ("Beklenen sonuç", ex["sonuc"]))
        st.html(f"<div class='ornek-bilgi'><div class='ornek-ad'>{ex['ad']}</div>"
                + "".join(f"<div><span>{name}</span>{text}</div>" for name, text in facts) + "</div>")
        st.button("Seçili" if selected else "Bu örneği aç", key=f"ornek_kart_{key}", on_click=pick_example,
                  args=(key,), width="stretch", icon=":material/check:" if selected else ":material/play_arrow:")


def example_group(group: str, columns: int) -> None:
    """
    Bir örnek grubunu başlığı ve notuyla çizer; grubun dosyaları yoksa yalnızca "Yerel veri bulunamadı" notu.

    Parametreler:
        group: GROUPS anahtarı.
        columns: Yan yana kart sayısı.
    """
    keys = group_examples(group)
    if not keys:
        if group == "pakistan":
            st.caption(f"{LOCAL_MISSING_TEXT}: Pakistan hastaları örneği yalnızca görüntülerin yerel kopyası olan "
                       "bilgisayarda gösterilir (lisans nedeniyle repoda yok).")
        else:
            st.caption(f"{GROUPS[group]['ad']}: örnek görüntüler diskte yok (README → Veri seti).")
        return
    st.html(f"<div class='ornek-grup'>{GROUPS[group]['ad']}<small>{GROUPS[group]['not']}</small></div>")
    for col, key in zip(st.columns(columns, gap="small"), keys):
        with col:
            example_card(key, st.session_state.get(EXAMPLE_KEY) == key)


def example_gallery() -> None:
    """Üç gruplu hazır örnek galerisi: üst satırda Kaggle (3 kart), altta Münih (1) ve Pakistan (2)."""
    example_group("kaggle", 3)
    left, right = st.columns([1, 2], gap="small")
    with left:
        example_group("munih", 1)
    with right:
        example_group("pakistan", 2)


def selected_example(patient: bool) -> str | None:
    """
    Seçili hazır örneği döndürür; örnek geçerli analiz moduna ait değilse veya dosyası yoksa None.

    Parametreler:
        patient: Hasta modu açık mı.

    Döndürür:
        EXAMPLES anahtarı veya None.
    """
    key = st.session_state.get(EXAMPLE_KEY)
    return key if key in EXAMPLES and EXAMPLES[key]["ayar"]["hasta"] == patient and example_files(key) else None


def choose_example(patient: bool) -> str | None:
    """
    Hazır örnek seçimini çizer: seçim yokken galeri açık; seçimden sonra uygulanan ayarların bilgi kutusu ve örneğin
    bilgileri, galeri kapalı bir bölümde kalır. Ayarlar sonradan değiştirildiyse bu da yazılır.

    Parametreler:
        patient: Hasta modu açık mı.

    Döndürür:
        Seçili örneğin anahtarı veya None.
    """
    key = selected_example(patient)
    if key is None:
        example_gallery()
        return None
    ex = EXAMPLES[key]
    now = example_settings_now()
    changed = any(now[name] != value for name, value in ex["ayar"].items() if value is not None)
    st.info(f"Bu örnek için uygulanan ayarlar: **{settings_text(ex['ayar'])}**"
            + ("  \nAyarları sonradan değiştirdiniz; beklenen sonuç yukarıdaki ayarlar içindir." if changed else ""),
            icon=":material/tune:")
    st.markdown(f"**{ex['ad']}** · Gerçek cevap: **{ex['gercek']}** · Beklenen sonuç: {ex['sonuc']}")
    if ex["ayar"]["model"] is None:
        st.markdown("Önce v2 ile analiz edin, sonra v4 kartına geçip tekrar analiz edin.")
        st.button("Karşılaştırmayı kapat" if st.session_state.get(COMPARE_KEY) == key else "v2 / v4 karşılaştır",
                  key="ornek_karsilastir_dugme", on_click=toggle_compare, args=(key,), icon=":material/compare:")
    st.caption(GROUPS[ex["grup"]]["not"])
    with st.expander("Başka bir hazır örnek seç"):
        example_gallery()
    return key


def show_model_comparison(key: str) -> None:
    """
    Seçili örneği, örneğin önerilen ölçeğiyle v2 ve v4'te analiz edip iki sonucu yan yana gösterir.

    Parametreler:
        key: EXAMPLES anahtarı (tek görüntü örneği).
    """
    ex, path = EXAMPLES[key], example_files(key)[0]
    scale = {"scale": ex["ayar"]["olcek"], "manual_diameter": None, "single_cell": ex["ayar"]["tek_hucre"]}
    with st.container(key="kart_ornek_karsilastirma"):
        st.html(card_title("v2 / v4 karşılaştırması", f"Aynı görüntü, aynı ölçek. Gerçek cevap: {ex['gercek']}"))
        for col, model_key in zip(st.columns(2, gap="medium"), ("v2", "v4")):
            with col:
                st.markdown(f"**{ANALYSIS_MODELS[model_key]['ad']}**")
                if ensure_model(model_key) is None:
                    continue
                strip = st.empty()
                try:
                    result = analyze_with_progress(path.read_bytes(), path.name, model_key, strip=strip, scale=scale)
                except Exception as exc:  # noqa: BLE001 — bir modelin hatası diğerinin sonucunu gizlemesin
                    st.error(f"Analiz yapılamadı: {exc}", icon=":material/error:")
                    continue
                strip.empty()
                st.markdown(summary_card_html(result["risk"]), unsafe_allow_html=True)
                for _, cell in result["hucreler"].iterrows():
                    st.markdown(f"Hücre {cell['hucre_no']}: **{cell['sinif']}** · P(ALL) {fmt_num(cell['p_ALL'], 3)} · "
                                f"P(AML) {fmt_num(cell['p_AML'], 3)} · P(Healthy) {fmt_num(cell['p_Healthy'], 3)}")
        st.caption(GROUPS[ex["grup"]]["not"])


def start_from_upload(model_key: str, scale: dict) -> None:
    """
    Karşılama panelinin büyük yükleme alanına dosya bırakılınca analizi başlatır (file_uploader geri çağrısı).

    Parametreler:
        model_key: Seçili sınıflandırıcı.
        scale: Görüntü ölçeği seçimi (choose_scale).
    """
    uploaded = st.session_state.get(WELCOME_UPLOAD_KEY)
    if uploaded is not None:
        st.session_state.pop(EXAMPLE_KEY, None)
        st.session_state[INPUT_KEY] = {"veri": uploaded.getvalue(), "ad": uploaded.name, "model": model_key,
                                       "olcek": scale}


def choose_input(model_key: str, scale: dict) -> None:
    """
    Görüntü kaynağını (hazır örnek veya yükleme; seçilebilir kartlar) seçtirir, seçili görüntünün önizlemesini gösterir;
    "Analiz et" ile seçimi oturum durumuna yazar.

    Analiz girdisi (görüntü ve model) st.session_state'te tutulur; böylece sayfadaki başka bir etkileşim (hücre
    seçimi, yöntem karşılaştırması anahtarı) sonuçları kaybettirmez.

    Parametreler:
        model_key: Seçili sınıflandırıcı (choose_model çıktısı); butona basıldığında girdiyle birlikte saklanır.
        scale: Görüntü ölçeği seçimi (choose_scale); girdiyle birlikte saklanır.
    """
    data, name, thumb = None, None, None
    with st.container(key="kart_girdi"):
        left, right = st.columns([4, 1], gap="large", vertical_alignment="top")
        with left:
            source = st.radio("Görüntü kaynağı", SOURCES, horizontal=True, key=SOURCE_KEY,
                              captions=["Üç grup, gerçek cevaplarıyla", "JPG, PNG veya TIF"],
                              help="Hazır örnekler gösterim için seçildi; başarı oranı değildir.")
            if source == SOURCES[0]:
                key = choose_example(patient=False)
                if key is not None:
                    path = example_files(key)[0]
                    data, name, thumb = path.read_bytes(), path.name, example_thumbnail(str(path))
            else:
                uploaded = st.file_uploader("Kan yayması görüntüsü (JPG, PNG, TIF)", type=UPLOAD_TYPES,
                                            key="tek_yukle")
                if uploaded is not None:
                    data, name = uploaded.getvalue(), uploaded.name
                    thumb = bytes_thumbnail(data)
        with right:
            if thumb is not None:
                st.image(thumb, width="stretch")
                st.html(f"<div class='onizleme-ad'>{name}</div>")
            if st.button("Analiz et", type="primary", disabled=data is None, icon=":material/play_arrow:",
                         key="analiz_et", width="stretch"):
                st.session_state[INPUT_KEY] = {"veri": data, "ad": name, "model": model_key, "olcek": scale}


def welcome_panel(model_key: str, scale: dict) -> None:
    """
    Boş durum: henüz analiz yokken karşılama paneli — kısa açıklama, büyük ve ortalanmış yükleme alanı (dosya
    bırakılınca analiz başlar) ve işlem hattı şeridi. Hazır örnekler üstteki girdi kartındadır (example_gallery).

    Parametreler:
        model_key: Seçili sınıflandırıcı (başlatılan analiz bu modelle yapılır).
        scale: Görüntü ölçeği seçimi (başlatılan analiz bu ölçekle yapılır).
    """
    with st.container(key="kart_karsilama"):
        st.html("<div class='karsilama'>"
                "<svg width='48' height='48' viewBox='0 0 44 44' aria-hidden='true'><rect width='44' height='44' "
                "rx='12' fill='#eef5ff'/><circle cx='22' cy='22' r='12' fill='none' stroke='#1a6fd6' stroke-width='2'/>"
                "<ellipse cx='21' cy='22.5' rx='5' ry='6.4' transform='rotate(-28 21 22.5)' fill='#0b3d91'/></svg>"
                "<h3>Analiz için bir kan yayması görüntüsü bırakın</h3>"
                "<p>Lökosit çekirdekleri bulunur, her hücre ALL, AML veya normal olarak sınıflanır ve görüntü için risk "
                "seviyesi hesaplanır. Dosya bırakıldığında analiz hemen başlar; yukarıdaki hazır örnekleri de "
                "deneyebilirsiniz.</p>"
                "</div>")
        _, mid, _ = st.columns([1, 4, 1])
        with mid:
            st.file_uploader("Kan yayması görüntüsü (JPG, PNG, TIF)", type=UPLOAD_TYPES, key=WELCOME_UPLOAD_KEY,
                             on_change=start_from_upload, args=(model_key, scale), label_visibility="collapsed")
        st.markdown(step_strip_html(None), unsafe_allow_html=True)


def show_preprocessing(result: dict) -> None:
    """
    Ön işleme ara çıktılarını açıklamalarıyla ızgarada gösterir.

    Parametreler:
        result: run_pipeline çıktısı.
    """
    panels = preprocessing_panels(visible_parts(result)[0])
    for start in range(0, len(panels), 4):
        cols = st.columns(4)
        for col, (title, image, text) in zip(cols, panels[start:start + 4]):
            with col:
                shown = image if title == "Orijinal" else to_display(image)
                st.image(shown, width="stretch")
                st.markdown(f"**{title}**")
                st.caption(text)


def show_segmentation(result: dict) -> None:
    """
    Kullanılan segmentasyon yönteminin maskesini ve konturlarını, istenirse üç yöntemin karşılaştırmasını gösterir.

    Parametreler:
        result: run_pipeline çıktısı.
    """
    seg, (steps, shown_labels) = result["segmentasyon"], visible_parts(result)
    n_cells = len(result["hucreler"])
    method = METHOD_NAMES[seg["yontem"]]
    if seg["geri_donus"]:
        st.warning(f"K-means bu görüntüde hiç çekirdek bulamadı; **Otsu geri dönüşü** kullanıldı. Model Otsu "
                   "kırpımlarıyla eğitilmediği için sonuç düşük güvenli sayılır.", icon=":material/info:")
    st.markdown(f"Kullanılan yöntem: **{method}** · bulunan çekirdek: **{n_cells}** · {scale_text(seg)} · "
                f"görüntü tipi: **{'yayma' if seg['tip'] == 'yayma' else 'yakın çekim'}**")
    c1, c2 = st.columns(2)
    with c1:
        st.image(to_display(label_mask_image(shown_labels)), width="stretch")
        st.caption("Çekirdek maskesi (beyaz). Boyut eşikleri eritrosit çapına oranlıdır; çok küçük parçalar atılır.")
    with c2:
        st.image(boundary_overlay(steps["renk_normalize"], shown_labels, COMPARE_CONTOUR_COLOR), width="stretch")
        st.caption(f"{method} çekirdek konturları, renk normalize görüntü üzerinde.")

    if seg["tek_hucre"]:   # üç yöntem tüm görüntüde çalışır; kutu içi tek hücre segmentasyonuyla karşılaştırılamaz
        return
    if st.toggle("Üç yöntemi karşılaştır", help="Aynı görüntüde Otsu, K-means ve Watershed sonuçları yan yana.",
                 key="yontem_karsilastir"):
        labels = compare_methods(image_key(st.session_state[INPUT_KEY]["veri"]), steps, seg["eritrosit_capi"])
        cols = st.columns(3)
        for col, (m, lab) in zip(cols, labels.items()):
            with col:
                n = int(len(np.unique(lab)) - 1)
                st.image(boundary_overlay(steps["renk_normalize"], lab, COMPARE_CONTOUR_COLOR), width="stretch")
                st.markdown(f"**{METHOD_NAMES[m]}** — {n} çekirdek" + (" (seçilen)" if m == "kmeans" else ""))
        st.caption("Otsu ve Watershed yalnızca b* kanalına dayanır; yoğun AML yaymalarında komşu çekirdekleri "
                   "birleştirebilir. K-means parlaklığı da kullanır ama soluk normal yaymalarda çekirdek "
                   "kaçırabilir. Bu yüzden pipeline K-means kullanır, hücre bulamazsa Otsu'ya döner.")


def probability_chart(row: pd.Series) -> alt.Chart:
    """
    Bir hücrenin sınıf olasılıkları için sınıf renkli yatay çubuk grafiği oluşturur.

    Parametreler:
        row: Hücre tablosu satırı (p_ALL, p_AML, p_Healthy).

    Döndürür:
        Altair grafiği.
    """
    data = pd.DataFrame({"Sınıf": CLASS_NAMES, "Olasılık": [float(row[f"p_{c}"]) for c in CLASS_NAMES]})
    base = alt.Chart(data).encode(
        y=alt.Y("Sınıf:N", sort=CLASS_NAMES, title=None),
        x=alt.X("Olasılık:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Olasılık"),
    )
    bars = base.mark_bar(cornerRadiusEnd=3).encode(
        color=alt.Color("Sınıf:N", scale=alt.Scale(domain=CLASS_NAMES, range=[CLASS_COLORS[c] for c in CLASS_NAMES]),
                        legend=None))
    text = base.mark_text(align="left", dx=4).encode(text=alt.Text("Olasılık:Q", format=".1%"))
    return (bars + text).properties(height=140)


def feature_table(features: pd.Series) -> pd.DataFrame:
    """
    Seçilen hücrenin en ayırt edici öznitelik değerlerini sınıf medyanlarıyla birlikte tabloya koyar.

    Parametreler:
        features: Hücrenin öznitelik satırı (features.crop_features çıktısı).

    Döndürür:
        Grup, Öznitelik, Bu hücre, Medyan ALL/AML/Healthy sütunlu tablo.
    """
    top = top_features()
    return pd.DataFrame({
        "Grup": top["grup"].map(GROUP_NAMES),
        "Öznitelik": top["ad"],
        "Bu hücre": [float(features.get(c, np.nan)) for c in top["oznitelik"]],
        **{f"Medyan {c}": top[f"medyan_{c}"].astype(float) for c in CLASS_NAMES},
    })


def show_cells(result: dict) -> None:
    """
    Hücre kırpımlarını numara ve tahminle ızgarada gösterir; seçilen hücrenin öznitelik ve olasılıklarını verir.

    Parametreler:
        result: run_pipeline çıktısı.
    """
    cells, crops = result["hucreler"], result["kirpimlar"]
    if cells.empty:
        st.warning("Bu görüntüde hücre çekirdeği bulunamadı; gösterilecek hücre yok.", icon=":material/warning:")
        return
    for start in range(0, len(cells), GRID_COLUMNS):
        cols = st.columns(GRID_COLUMNS)
        for col, (_, c) in zip(cols, cells.iloc[start:start + GRID_COLUMNS].iterrows()):
            with col:
                st.image(to_display(crops[int(c["hucre_no"]) - 1], 160), width="stretch")
                color = CLASS_COLORS[c["sinif"]]
                st.markdown(f"**#{c['hucre_no']}** <span style='color:{color};font-weight:600'>{c['sinif']}</span> "
                            f"<span style='color:#52514e;font-size:0.85rem'>{fmt_pct(c[f'p_{c.sinif}'])}"
                            f"{' · kenarda' if c['kenara_degiyor'] else ''}</span>", unsafe_allow_html=True)

    st.divider()
    no = st.selectbox("Hücre seç", cells["hucre_no"].tolist(), key="hucre_secimi",
                      format_func=lambda k: f"Hücre {k} — {cells.loc[cells['hucre_no'] == k, 'sinif'].iloc[0]}")
    row = cells[cells["hucre_no"] == no].iloc[0]
    left, right = st.columns([1, 2])
    with left:
        st.image(to_display(crops[no - 1], 320), width="stretch")
        st.caption("Renk normalize kırpım (çekirdek ve çevresi). "
                   + ("Hücre görüntü kenarına değiyor; kesik olabilir." if row["kenara_degiyor"] else ""))
        st.markdown("**Sınıf olasılıkları** (kalibre)")
        st.altair_chart(probability_chart(row), width="stretch")
    with right:
        st.markdown("**En ayırt edici 15 öznitelik** (her gruptan 5; sıralama Adım 4'teki ANOVA F)")
        table = feature_table(result["oznitelikler"].iloc[no - 1])
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in table.columns if c not in ("Grup", "Öznitelik")})
        st.caption("Medyanlar veri setindeki tüm hücrelerden (eritrosit çapı 10 px referans ölçeği; d = eritrosit "
                   f"çapı). Model {result['model']['oznitelik_sayisi']} özniteliğin tamamını kullanır.")




def show_status(result: dict) -> None:
    """
    Hücre bulunamayan sonuçlar için hata, düşük güvenli sonuçlar için sarı uyarı kartı gösterir (sonuç bölümlerinin
    üstünde).

    Parametreler:
        result: run_pipeline çıktısı.
    """
    risk = result["risk"]
    if risk["risk_seviyesi"] == RISK_NO_CELL_LEVEL:
        st.error("Bu görüntüde hiç hücre çekirdeği bulunamadı; risk **değerlendirilemedi**. Görüntü bir kan "
                 "yayması değilse, çok soluksa veya lökosit içermiyorsa bu beklenen bir sonuçtur.",
                 icon=":material/error:")
        if not result["segmentasyon"]["olcek_guvenilir"]:
            st.warning(SCALE_WARNING, icon=":material/straighten:")
    elif risk["guven"] == "Düşük":
        st.html(low_confidence_html(risk["guven_nedenleri"]))


def result_header(title: str, used_model: str, model_key: str, pdf_label: str, pdf_data, file_name: str,
                  pdf_key: str, scale_note: str, scale_changed: bool) -> None:
    """
    Sonuç bölümünün başlık satırı: başlık ve kullanılan model solda, PDF indirme butonu sağda; seçili model farklıysa
    yeniden analiz notu.

    Parametreler:
        title: Başlık (görüntü adı veya hasta etiketi).
        used_model: Analizde kullanılan model anahtarı.
        model_key: Şu an seçili model anahtarı.
        pdf_label: İndirme butonu etiketi.
        pdf_data: PDF baytları.
        file_name: İndirilen dosya adı.
        pdf_key: Buton anahtarı.
        scale_note: Kullanılan görüntü ölçeği metni.
        scale_changed: Seçili ölçek analizdekinden farklı mı.
    """
    with st.container(key=f"sonuc_baslik_{pdf_key}"):
        left, right = st.columns([3, 1], vertical_alignment="center")
        with left:
            st.subheader(title)
            st.markdown(f"Kullanılan model: **{ANALYSIS_MODELS[used_model]['ad']}** — "
                        f"{ANALYSIS_MODELS[used_model]['aciklama']}")
            st.caption(f"Görüntü ölçeği: {scale_note}")
        with right:
            st.download_button(pdf_label, data=pdf_data, file_name=file_name, mime="application/pdf", type="primary",
                               icon=":material/picture_as_pdf:", width="stretch", key=pdf_key)
            st.html("<div class='pdf-not'>Risk skoru, baskın tip, hücre tablosu ve görseller</div>")
    if used_model != model_key:
        st.info(f"Seçili model ({ANALYSIS_MODELS[model_key]['ad']}) bu analizdekinden farklı. Sonuçları bu modelle "
                "görmek için analizi yeniden başlatın.", icon=":material/info:")
    if scale_changed:
        st.info("Seçili görüntü ölçeği bu analizdekinden farklı. Sonuçları yeni ölçekle görmek için analizi yeniden "
                "başlatın.", icon=":material/info:")


def show_result(result: dict) -> None:
    """
    Sonuç: büyük özet kartı; altında kartlar içinde orijinal ve konturlu görüntü yan yana; yorum kartı (baskın tip,
    güven nedenleri).

    Parametreler:
        result: run_pipeline çıktısı.
    """
    risk = result["risk"]
    st.markdown(summary_card_html(risk), unsafe_allow_html=True)
    c1, c2 = st.columns([7, 4], gap="medium")
    with c1, st.container(key="kart_gorseller"):
        st.html(card_title("Görüntü", "Orijinal, segmentasyon maskesi ve sınıf renkli işaretli hücreler."))
        t1, t2, t3 = st.tabs(["İşaretli hücreler", "Orijinal", "Segmentasyon maskesi"])
        with t1:
            st.image(result["gorsel_kontur"], width="stretch")
            st.html(legend_html())
            st.caption("Numaralar hücre tablosundaki No; kontur rengi tahmin edilen sınıf.")
        with t2:
            st.image(result["gorsel_orijinal"], width="stretch")
        with t3:
            seg, (steps, labels) = result["segmentasyon"], visible_parts(result)
            st.image(mask_overlay(steps["renk_normalize"], labels), width="stretch")
            st.caption(f"{METHOD_NAMES[seg['yontem']]} çekirdek maskesi (renkli alan), renk normalize 256 px görüntü "
                       "üzerinde.")
    with c2:
        with st.container(key="kart_dagilim"):
            st.html(card_title("Hücre dağılımı", "Tahmin edilen sınıfa göre hücre sayısı."))
            chart = class_donut(risk["hucre_sayilari"])
            if chart is None:
                st.caption("Hücre bulunamadı.")
            else:
                st.altair_chart(chart, width="stretch")
            st.html(class_counts_html(risk["hucre_sayilari"]))
        yorum = st.container(key="kart_yorum")
    with yorum:
        st.html(card_title("Yorum"))
        st.markdown(f"**Baskın lösemi tipi:** {dominant_label(risk)}")
        source = ("geliştirme setinden seçildi" if result["model"]["varsayilan"]
                  else "bu modelin eğitim verisinden seçildi")
        st.caption(f"Baskın tip yalnızca Orta/Yüksek riskte gösterilir. Risk eşikleri {source}. Yumuşak oran: "
                   "hücrelerin ortalama P(ALL) + P(AML) değeri.")
        st.markdown(f"**Güven durumu:** {risk['guven']}")
        for reason in risk["guven_nedenleri"]:
            st.markdown(f"- {reason}")
        st.caption(DISCLAIMER)


def cell_table(result: dict) -> None:
    """
    Hücre tablosu (No, sınıf, üç olasılık, kenar durumu).

    Parametreler:
        result: run_pipeline çıktısı.
    """
    table = result["hucreler"][["hucre_no", "sinif", "p_ALL", "p_AML", "p_Healthy", "kenara_degiyor"]]
    st.dataframe(table.rename(columns={"hucre_no": "No", "sinif": "Sınıf", "p_ALL": "P(ALL)", "p_AML": "P(AML)",
                                       "p_Healthy": "P(Healthy)", "kenara_degiyor": "Kenara değiyor"}),
                 hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("P(ALL)", "P(AML)", "P(Healthy)")})


def single_image_tab(model_key: str, scale: dict) -> None:
    """
    Tek görüntü sekmesi: girdi kartı; analiz yoksa karşılama paneli; varsa adım şeridi, özet kartı, görüntü kartları,
    sekmeli aşama ayrıntıları.

    Parametreler:
        model_key: Seçili sınıflandırıcı.
        scale: Görüntü ölçeği seçimi (choose_scale).
    """
    choose_input(model_key, scale)
    current = st.session_state.get(INPUT_KEY)
    example = selected_example(patient=False) if st.session_state.get(SOURCE_KEY, SOURCES[0]) == SOURCES[0] else None
    if example is not None and st.session_state.get(COMPARE_KEY) == example:
        show_model_comparison(example)
    if current is None:
        if example is None:
            welcome_panel(model_key, scale)
        return
    used_model = current.get("model", DEFAULT_ANALYSIS_MODEL)
    used_scale = current.get("olcek", DEFAULT_SCALE)
    strip = st.empty()
    try:
        result = analyze_with_progress(current["veri"], current["ad"], used_model, strip=strip, scale=used_scale)
    except ValueError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    except Exception as exc:  # noqa: BLE001 — beklenmeyen hata uygulamayı çökertmesin
        st.error(f"Analiz sırasında beklenmeyen bir hata oluştu: {type(exc).__name__}: {exc}",
                 icon=":material/error:")
        return

    stem = Path(result["goruntu_adi"]).stem.replace(" ", "_")
    result_header(f"Sonuçlar: {current['ad']}", used_model, model_key, "PDF raporu indir",
                  pdf_bytes(f"{image_key(current['veri'])}_{used_model}_{scale_key(used_scale)}", result),
                  f"{stem}_rapor.pdf", "pdf_tek", scale_text(result["segmentasyon"]), used_scale != scale)
    show_status(result)
    show_result(result)
    section_title("Aşama ayrıntıları", "Pipeline'ın her aşamasının ara çıktıları.")
    tabs = st.tabs(["Ön işleme", "Segmentasyon", "Hücreler", "Hücre tablosu"])
    with tabs[0]:
        show_preprocessing(result)
    with tabs[1]:
        show_segmentation(result)
    with tabs[2]:
        show_cells(result)
    with tabs[3]:
        cell_table(result)


# ---------------------------------------------------------------------------
# Hasta modu
# ---------------------------------------------------------------------------

def preview_grid(items: list[tuple[np.ndarray | None, str]], columns: int = PREVIEW_COLUMNS) -> None:
    """
    Küçük önizleme ızgarası (görüntü ve altında ad).

    Parametreler:
        items: (önizleme görüntüsü veya None, alt yazı) listesi.
        columns: Satır başına önizleme.
    """
    for start in range(0, len(items), columns):
        cols = st.columns(columns, gap="small")
        for col, (thumb, text) in zip(cols, items[start:start + columns]):
            with col:
                if thumb is not None:
                    st.image(thumb, width="stretch")
                st.html(f"<div class='onizleme-ad'>{text}</div>")


def choose_patient_input(model_key: str, scale: dict) -> None:
    """
    Aynı hastanın görüntülerini (hazır hasta örneği veya çoklu yükleme) ve hasta etiketini seçtirir; seçilen görüntüleri
    önizleme ızgarasında gösterir; "Hasta analizi" ile seçimi oturum durumuna yazar.

    Parametreler:
        model_key: Seçili sınıflandırıcı (girdiyle birlikte saklanır).
        scale: Görüntü ölçeği seçimi (girdiyle birlikte saklanır; tüm görüntülere uygulanır).
    """
    images, thumbs = [], []
    with st.container(key="kart_hasta_girdi"):
        left, right = st.columns([3, 2], gap="large")
        with left:
            source = st.radio("Görüntü kaynağı", SOURCES, horizontal=True, key=PATIENT_SOURCE_KEY,
                              captions=["Pakistan hastaları (yerel veri)", "Birden çok dosya"])
            if source == SOURCES[0]:
                key = choose_example(patient=True)
                if key is not None:
                    images = example_patient_input(key)["goruntuler"]
                    thumbs = [(bytes_thumbnail(img["veri"]), img["ad"]) for img in images]
            else:
                uploaded = st.file_uploader("Aynı hastaya ait kan yayması görüntüleri (JPG, PNG, TIF)",
                                            type=UPLOAD_TYPES, accept_multiple_files=True, key="hasta_yukle")
                images = [{"veri": u.getvalue(), "ad": u.name} for u in uploaded or []]
                thumbs = [(bytes_thumbnail(img["veri"]), img["ad"]) for img in images]
        with right:
            st.session_state.setdefault(PATIENT_LABEL_KEY, "Hasta 1")   # hazır örnek seçimi de bu anahtarı yazar
            label = st.text_input("Hasta etiketi (raporda görünür)", key=PATIENT_LABEL_KEY,
                                  max_chars=40,
                                  help="Kimlik bilgisi girmeyin; yalnızca raporları ayırt etmek için kısa bir etiket.")
            # Deneysel ek analiz burada değil, model bölümündeki "Ek analiz" kartından açılır (tek kontrol noktası)
            state = "Açık" if experimental_on() else "Kapalı"
            st.html(f"<div class='ek-durum' data-acik='{'evet' if experimental_on() else 'hayir'}'>Ek analiz "
                    f"(blast_tipi_v1): <b>{state}</b> · üstteki Ek analiz kartından değiştirilir</div>")
            if st.button("Hasta analizi", type="primary", disabled=not images, icon=":material/play_arrow:",
                         key="hasta_analiz_et", width="stretch"):
                st.session_state[PATIENT_KEY] = {"goruntuler": images, "model": model_key,
                                                  "etiket": label.strip() or "Hasta", "olcek": scale}
        if thumbs:
            st.html(f"<div class='etiket-kucuk' style='margin-top:0.4rem'>Seçilen görüntüler ({len(thumbs)})</div>")
            preview_grid(thumbs)


def analyze_patient(images: list[dict], model_key: str, scale: dict) -> tuple[list[dict], list[dict], list[str]]:
    """
    Hastanın görüntülerini sırayla analiz eder; adım şeridi her görüntü için dolar.

    Parametreler:
        images: {veri, ad} listesi.
        model_key: Sınıflandırıcı.
        scale: Görüntü ölçeği seçimi.

    Döndürür:
        (başarılı run_pipeline çıktıları, bunların {veri, ad} girdileri (aynı sırada), okunamayan görüntülerin hata
        metinleri).
    """
    strip = st.empty()
    results, done, errors = [], [], []
    for i, img in enumerate(images, start=1):
        note = f"Görüntü {i}/{len(images)}: {img['ad']}"
        try:
            results.append(analyze_with_progress(img["veri"], img["ad"], model_key, strip=strip, note=note,
                                                 final=i == len(images), scale=scale))
            done.append(img)
        except ValueError as exc:
            errors.append(f"{img['ad']}: {exc}")
        except Exception as exc:  # noqa: BLE001 — tek görüntünün hatası hasta analizini durdurmasın
            errors.append(f"{img['ad']}: beklenmeyen hata ({type(exc).__name__}: {exc})")
    strip.markdown(step_strip_html(len(PIPELINE_STEPS), f"{len(results)}/{len(images)} görüntü analiz edildi"),
                   unsafe_allow_html=True)
    return results, done, errors




def experimental_blast(images: list[dict], results: list[dict], model_key: str, scale: dict) -> dict | None:
    """
    Deneysel hasta düzeyi blast tipini hesaplar (blast_tipi_v1; görüntü başına blast öznitelikleri önbellekli).

    Parametreler:
        images: Analiz edilen görüntülerin {veri, ad} listesi (results ile aynı sırada, başarılı olanlar).
        results: run_pipeline çıktıları.
        model_key: Blast adaylarını belirleyen sınıflandırıcı.
        scale: Görüntü ölçeği seçimi (önbellek anahtarı).

    Döndürür:
        patient_blast_type çıktısı; model yüklenemezse None.
    """
    try:
        model, meta = load_blast_model_cached()
    except Exception as exc:  # noqa: BLE001 — model dosyası yoksa yalnızca bu bölüm devre dışı kalır
        st.error(f"Deneysel model yüklenemedi (blast_tipi_v1): {exc}. `python -m src.patient_level son` ile üretilir.",
                 icon=":material/error:")
        return None
    with st.spinner("Blast adayları tipleniyor..."):
        tables = [blast_rows_cached(f"{image_key(img['veri'])}_{scale_key(scale)}", model_key, r) for img, r in zip(images, results)]
        return patient_blast_type(tables, model, meta)


def show_experimental(blast: dict) -> None:
    """
    Deneysel hasta düzeyi blast tipi kartı: sonuç, notlar ve sabit uyarı.

    Parametreler:
        blast: experimental_blast çıktısı.
    """
    with st.container(key="kart_deneysel"):
        st.html(card_title(EXPERIMENTAL_TITLE, "blast_tipi_v1 · görüntü ortalamalarının ortalaması"))
        st.markdown(f"Sonuç: **{blast_summary_text(blast)}**")
        for note in blast_notes(blast):
            st.caption(note)
        st.warning(EXPERIMENTAL_WARNING, icon=":material/science:")


def patient_tab(model_key: str, scale: dict) -> None:
    """
    Hasta modu sekmesi: girdi kartı (seçilen görüntülerin önizleme ızgarası); analizde adım şeridi, hasta özeti kartı,
    yorum kartı, isteğe bağlı deneysel kart, görüntü tablosu kartı ve sonuç önizlemeleri; hasta PDF raporu.

    Parametreler:
        model_key: Seçili sınıflandırıcı.
        scale: Görüntü ölçeği seçimi (choose_scale).
    """
    st.html("<div class='bolum-not' style='margin:0.2rem 0 0.6rem'>Aynı hastaya ait birden çok görüntüdeki hücreler "
            "tek havuzda birleştirilir; risk skoru tek görüntüdeki tanımın aynısıdır (anormal hücre / toplam hücre)."
            "</div>")
    choose_patient_input(model_key, scale)
    experimental = experimental_on()
    current = st.session_state.get(PATIENT_KEY)
    if current is None:
        st.info("Görüntüleri seçin veya yükleyin, ardından **Hasta analizi**'ne basın.", icon=":material/info:")
        return
    used_model, used_scale = current["model"], current.get("olcek", DEFAULT_SCALE)
    results, ok_images, errors = analyze_patient(current["goruntuler"], used_model, used_scale)
    for e in errors:
        st.error(e, icon=":material/error:")
    if not results:
        st.error("Hiçbir görüntü analiz edilemedi.", icon=":material/error:")
        return
    risk = patient_risk(results)
    blast = experimental_blast(ok_images, results, used_model, used_scale) if experimental else None
    key = "_".join([image_key(img["veri"])[:12] for img in ok_images] + [used_model, scale_key(used_scale), str(blast is not None)])
    name = current["etiket"].replace(" ", "_")
    result_header(f"Hasta özeti: {current['etiket']} · {len(results)} görüntü", used_model, model_key,
                  "Hasta raporu (PDF)", patient_pdf_bytes(key, results, risk, current["etiket"], blast),
                  f"{name}_hasta_rapor.pdf", "pdf_hasta",
                  scale_text(results[0]["segmentasyon"]) if used_scale["scale"] != SCALE_AUTO
                  else "otomatik, her görüntüde ayrı tahmin (değerler raporda)", used_scale != scale)
    if risk["olcek_guvenilmez"]:
        st.warning(f"{SCALE_WARNING} (Görüntü {', '.join(str(i) for i in risk['olcek_guvenilmez'])})",
                   icon=":material/straighten:")
    if risk["risk_seviyesi"] == RISK_NO_CELL_LEVEL:
        st.error("Görüntülerin hiçbirinde hücre çekirdeği bulunamadı; risk **değerlendirilemedi**.",
                 icon=":material/error:")
    st.markdown(summary_card_html(risk, unit="hasta"), unsafe_allow_html=True)
    if blast is not None:
        show_experimental(blast)
    left, right = st.columns([3, 2], gap="medium")
    with left, st.container(key="kart_hasta_tablo"):
        st.html(card_title("Görüntü başına sonuçlar", "Her satır bir görüntü; hasta özeti bu görüntülerin "
                                                      "hücrelerinin toplamıdır."))
        table = image_table(results, blast)
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"Anormal oran": st.column_config.NumberColumn(format="percent"),
                                    "Ort. P(ALL)": st.column_config.NumberColumn(format="%.3f")})
    with right, st.container(key="kart_hasta_yorum"):
        st.html(card_title("Hücre dağılımı ve yorum"))
        chart = class_donut(risk["hucre_sayilari"], height=170)
        if chart is not None:
            st.altair_chart(chart, width="stretch")
        st.markdown(f"**Baskın lösemi tipi (hücre sayımı):** {dominant_label(risk)}")
        st.markdown(f"**Güven durumu:** {risk['guven']}")
        for reason in risk["guven_nedenleri"]:
            st.markdown(f"- {reason}")
        st.caption("Risk eşikleri tek görüntü için seçildi; hasta düzeyinde ayrıca doğrulanmadı."
                   + (f" {risk['hucresiz_goruntu']} görüntüde hücre bulunamadı." if risk["hucresiz_goruntu"] else ""))
        st.caption(DISCLAIMER + (" PDF'te deneysel bölüm uyarısıyla yer alır." if blast is not None else ""))
    with st.container(key="kart_hasta_onizleme"):
        st.html(card_title("Görüntü önizlemeleri", "Hücre çekirdeği konturları sınıf renkleriyle."))
        preview_grid([(r["gorsel_kontur"], f"{i}. {r['goruntu_adi']} — {r['risk']['risk_seviyesi']}, "
                                           f"{fmt_pct(r['risk']['anormal_oran'])}")
                      for i, r in enumerate(results, start=1)], columns=4)
        st.html(legend_html())


def page() -> None:
    """Analiz sayfasını çizer: başlık ve uyarı şeridi, model kartları, ek analiz kartı, Tek görüntü / Hasta modu."""
    page_header()
    section_title("Sınıflandırıcı model")
    model_key = choose_model()
    if ensure_model(model_key) is None:   # hata veya zaman aşımında açık mesaj ve "Yeniden dene" gösterildi
        return
    extra_analysis_card()
    mode = choose_mode()
    scale = choose_scale()
    if mode == MODES[0]:
        single_image_tab(model_key, scale)
    else:
        patient_tab(model_key, scale)
