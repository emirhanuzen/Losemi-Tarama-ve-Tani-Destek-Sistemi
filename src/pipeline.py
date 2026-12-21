"""
Tüm aşamaları uçtan uca birleştiren ana pipeline.

Tek bir görüntü için: ön işleme → segmentasyon (K-means; hücre yoksa Otsu geri dönüşü) →
hücre çıkarma → öznitelik çıkarma → kayıtlı modelle hücre tahmini → risk skoru.
run_pipeline tüm ara çıktıları sözlük olarak döndürür (Streamlit arayüzü de bunu kullanır).

Çalıştırma (proje kökünden):
    python -m src.pipeline --goruntu <yol>          # sonucu konsola yazar
    python -m src.pipeline --goruntu <yol> --pdf    # ayrıca reports/ altına PDF rapor
    python -m src.pipeline --goruntu <yol> --olcek la --tek-hucre   # hazır ölçek, tek hücre kırpımı yolu
    python -m src.pipeline --goruntu <yol> --olcek elle --cap 30    # eritrosit çapı elle (orijinal piksel)
"""

import argparse
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.config import (
    ACTIVE_MODEL_FILE,
    ANALYSIS_MODELS,
    CLASS_NAMES,
    DEFAULT_ANALYSIS_MODEL,
    IMAGE_SIZE,
    REPORT_IMAGE_MAX_SIDE,
    RISK_THRESHOLDS,
    SCALE_AUTO,
    SCALE_MANUAL,
    SCALE_MANUAL_RANGE,
    SCALE_OPTIONS,
    SCALE_WARNING,
    SEGMENTATION_FALLBACK_METHOD,
    SEGMENTATION_METHOD,
)
from src.dataset import CLASS_COLORS
from src.features import crop_features
from src.preprocessing import preprocess
from src.risk_report import compute_risk, dominant_label, generate_pdf_report, scale_text
from src.segmentation import METHODS, extract_cells, image_rbc_diameter
from src.utils import load_image

PROBA_COLUMNS = [f"p_{c}" for c in CLASS_NAMES]
BIO_PREFIXES = ("sekil_bio_", "doku_bio_")   # Adım 9 biyolojik öznitelikleri (v4 kullanır, v2 kullanmaz)


@lru_cache(maxsize=4)
def get_model(name: str = ACTIVE_MODEL_FILE):
    """
    Kayıtlı bir sınıflandırıcıyı bir kez yükler ve önbellekte tutar (arayüzde her görüntüde yeniden yüklenmesin).

    v4 (src.leukemiaattri.LabAdaptedModel) pickle'dan yüklenirken modülü kendiliğinden içe aktarılır.

    Parametreler:
        name: Model dosya adı (uzantısız); varsayılan etkin model (v2_kalibre).

    Döndürür:
        (model, meta veri sözlüğü).
    """
    from src.classifier import load_model  # sklearn yalnızca tahmin gerektiğinde yüklenir
    return load_model(name)


def model_info(model_key: str = DEFAULT_ANALYSIS_MODEL) -> dict:
    """
    Seçilen analiz modelinin kimlik bilgisini, risk eşiklerini ve öznitelik sayısını toplar.

    Varsayılan model (ACTIVE_MODEL_FILE) config.RISK_THRESHOLDS'u kullanır (Adım 6 seçimi). Diğer modeller kendi
    eşiklerini meta verilerindeki "risk_esikleri"nden alır (ör. v4: dört kaynağın katlar dışı skorlarından seçildi);
    v2 eşikleri v4'ün olasılık ölçeğine uymaz.

    Parametreler:
        model_key: config.ANALYSIS_MODELS anahtarı ("v2", "v4").

    Döndürür:
        {anahtar, dosya, ad, aciklama, varsayilan, esikler, oznitelik_sayisi, biyolojik} sözlüğü.

    Hata:
        KeyError: Bilinmeyen model anahtarı.
    """
    spec = ANALYSIS_MODELS[model_key]
    _, meta = get_model(spec["dosya"])
    default = spec["dosya"] == ACTIVE_MODEL_FILE
    thresholds = tuple(RISK_THRESHOLDS) if default else tuple(meta["risk_esikleri"])
    columns = meta["oznitelikler"]
    return {"anahtar": model_key, "dosya": spec["dosya"], "ad": spec["ad"], "aciklama": spec["aciklama"],
            "varsayilan": default, "esikler": thresholds, "oznitelik_sayisi": len(columns),
            "biyolojik": any(c.startswith(BIO_PREFIXES) for c in columns)}


def cell_features(cell: dict, diameter: float, with_bio: bool) -> dict:
    """
    Bir hücre kırpımının öznitelik satırını çıkarır (58 öznitelik; istenirse 15 biyolojik öznitelik de).

    Eğitimdeki ile aynı fonksiyonlar ve girdiler kullanılır (multicenter / leukemiaattri: kırpım, kodlu maske,
    eritrosit çapı).

    Parametreler:
        cell: extract_cells çıktısının bir elemanı ("kirpim", "maske").
        diameter: Eritrosit çapı (px).
        with_bio: True ise bio_features da eklenir.

    Döndürür:
        Öznitelik sözlüğü.
    """
    row = crop_features(cell["kirpim"], cell["maske"], diameter)
    if with_bio:
        from src.bio_features import bio_features
        row.update(bio_features(cell["kirpim"], cell["maske"], diameter))
    return row


# ---------------------------------------------------------------------------
# Görüntü ölçeği
# ---------------------------------------------------------------------------

def resolve_scale(scale: str = SCALE_AUTO, manual_diameter: float | None = None) -> dict:
    """
    Görüntü ölçeği seçimini eritrosit çapına çevirir.

    Parametreler:
        scale: config.SCALE_OPTIONS anahtarı ("oto", "la", "munih", "elle").
        manual_diameter: "elle" için eritrosit çapı (orijinal görüntünün pikselinde).

    Döndürür:
        {anahtar, ad, kaynak ("otomatik"/"hazır ayar"/"elle"), cap (orijinal px; otomatikte None)}.

    Hata:
        ValueError: "elle" seçilip geçerli aralıkta (config.SCALE_MANUAL_RANGE) bir çap verilmezse.
    """
    spec = {"anahtar": scale, **SCALE_OPTIONS[scale]}
    if scale == SCALE_MANUAL:
        low, high = SCALE_MANUAL_RANGE
        if manual_diameter is None or not low <= manual_diameter <= high:
            raise ValueError(f"Elle ölçek için eritrosit çapı {low:.0f}-{high:.0f} px arasında olmalı "
                             f"(verilen: {manual_diameter}).")
        spec["cap"] = float(manual_diameter)
    return spec


# ---------------------------------------------------------------------------
# Segmentasyon (geri dönüşlü)
# ---------------------------------------------------------------------------

def segment_with_fallback(steps: dict, image_type: str | None = None, diameter: float | None = None) -> dict:
    """
    Seçilen yöntemle (K-means) segmentasyon yapar; hiç çekirdek bulunamazsa Otsu'ya geri döner.

    Parametreler:
        steps: preprocess() ara çıktıları.
        image_type: Biliniyorsa "yayma"/"yakin_cekim"; None ise görüntüden tahmin edilir.
        diameter: Verilirse eritrosit çapı tahmini yerine bu değer kullanılır (dış doğrulamadaki ölçek
            düzeltmesi denemesi için; tahmin yine yapılır ve raporlanır).

    Döndürür:
        {"etiketler" (etiketli maske), "maske" (bool), "yontem" (kullanılan yöntem), "geri_donus" (bool),
         "birincil_bolge_sayisi", "eritrosit_capi" (kullanılan), "eritrosit_tahmini_guvenilir", "tip",
         "eritrosit_capi_olculen" (görüntüden ölçülen; güvenilmezse NaN), "eritrosit_bilesen",
         "olcek_guvenilir" (çap verildiyse True; değilse segmentation.scale_reliable)} sözlüğü.
    """
    estimated, estimate = image_rbc_diameter(steps, image_type)
    reliable = diameter is not None or estimate["olcek_guvenilir"]
    diameter = estimated if diameter is None else diameter
    labels = METHODS[SEGMENTATION_METHOD](steps, diameter)
    n_primary = int(len(np.unique(labels)) - 1)
    method, fallback = SEGMENTATION_METHOD, False
    if n_primary == 0:
        labels = METHODS[SEGMENTATION_FALLBACK_METHOD](steps, diameter)
        method, fallback = SEGMENTATION_FALLBACK_METHOD, True
    return {"etiketler": labels, "maske": labels > 0, "yontem": method, "geri_donus": fallback,
            "birincil_bolge_sayisi": n_primary, "eritrosit_capi": diameter,
            "eritrosit_tahmini_guvenilir": bool(estimate["guvenilir"]), "tip": estimate["tip"],
            "eritrosit_capi_olculen": float(estimate["cap"]), "eritrosit_bilesen": int(estimate["bilesen_sayisi"]),
            "olcek_guvenilir": bool(reliable)}


def segment_single_cell(image: np.ndarray, image_type: str | None, native: float | None) -> tuple[dict, dict, list[dict]]:
    """
    Tek hücre kırpımı yolu (src.single_cell): LeukemiaAttri değerlendirmesindeki ölçek ve kutu içi segmentasyon.

    Parametreler:
        image: Kırpım (RGB).
        image_type: Biliniyorsa görüntü tipi.
        native: Eritrosit çapı (orijinal px); None ise olağan yolla kırpımdan tahmin edilir.

    Döndürür:
        (ön işleme ara çıktıları, segment_with_fallback biçiminde segmentasyon + "geometri", hücre listesi (0 veya 1)).
    """
    from src.single_cell import crop_steps, segment_crop

    _, plain = preprocess(image)
    estimated, estimate = image_rbc_diameter(plain, image_type)
    reliable = native is not None or estimate["olcek_guvenilir"]
    native = estimated * max(image.shape[:2]) / IMAGE_SIZE if native is None else native
    steps, geometry = crop_steps(image, native)
    labels, cells, method = segment_crop(steps, geometry)
    fallback = method != SEGMENTATION_METHOD
    return steps, {"etiketler": labels, "maske": labels > 0, "yontem": method, "geri_donus": fallback,
                   "birincil_bolge_sayisi": 0 if fallback else len(cells), "eritrosit_capi": geometry["eritrosit"],
                   "eritrosit_tahmini_guvenilir": bool(estimate["guvenilir"]), "tip": estimate["tip"],
                   "eritrosit_capi_olculen": float(estimate["cap"]), "eritrosit_bilesen": int(estimate["bilesen_sayisi"]),
                   "olcek_guvenilir": bool(reliable), "geometri": geometry}, cells


def cell_contours(labels: np.ndarray, cells: list[dict]) -> list[np.ndarray]:
    """
    Her hücrenin çekirdek konturunu 256x256 ön işleme koordinatlarında çıkarır.

    Parametreler:
        labels: Etiketli çekirdek maskesi.
        cells: extract_cells çıktısı (kutu ve cekirdek_maskesi ile).

    Döndürür:
        Her hücre için (N, 2) float kontur noktaları (x, y) listesi (en büyük dış kontur).
    """
    out = []
    for cell in cells:
        x0, y0, _, _ = cell["kutu"]
        found, _ = cv2.findContours(cell["cekirdek_maskesi"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        largest = max(found, key=cv2.contourArea)[:, 0, :].astype(np.float64)
        out.append(largest + [x0, y0])
    return out


# ---------------------------------------------------------------------------
# Görselleştirme (rapor ve arayüz için)
# ---------------------------------------------------------------------------

def display_geometry(original_shape: tuple) -> tuple[float, float, float, tuple[int, int]]:
    """
    256x256 ön işleme koordinatlarını gösterim boyutundaki orijinal görüntüye çeviren dönüşümü hesaplar.

    resize_with_padding ile aynı ölçek ve ortalama payını kullanır; gösterim boyutu uzun kenarı en fazla
    REPORT_IMAGE_MAX_SIDE olan orijinal görüntüdür (büyükler küçültülür, 256 px'lik görüntüler
    büyütülür; konturlar her iki durumda da aynı çözünürlükte net görünür).

    Parametreler:
        original_shape: Orijinal görüntünün (H, W[, 3]) şekli.

    Döndürür:
        (çarpan, sol pay, üst pay, (gösterim genişliği, yüksekliği)): x_göst = (x − sol + 0.5) × çarpan − 0.5.
    """
    h, w = original_shape[:2]
    s = IMAGE_SIZE / max(h, w)
    new_w, new_h = max(1, round(w * s)), max(1, round(h * s))
    left, top = (IMAGE_SIZE - new_w) // 2, (IMAGE_SIZE - new_h) // 2
    d = REPORT_IMAGE_MAX_SIDE / max(h, w)
    size = (round(w * d), round(h * d))
    return d / s, left, top, size


def draw_cells(original: np.ndarray, contours: list[np.ndarray], classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Orijinal görüntüyü gösterim boyutuna getirir ve hücre konturlarını sınıf renkleriyle, numaralı çizer.

    Parametreler:
        original: Orijinal RGB görüntü.
        contours: cell_contours çıktısı (256 px koordinatları).
        classes: Her hücrenin tahmin edilen sınıfı.

    Döndürür:
        (gösterim boyutunda orijinal görüntü, konturlu görüntü).
    """
    factor, left, top, size = display_geometry(original.shape)
    interp = cv2.INTER_AREA if size[0] < original.shape[1] else cv2.INTER_CUBIC
    base = cv2.resize(original, size, interpolation=interp)
    overlay = base.copy()
    long_side = max(size)
    thickness = max(2, round(long_side / 400))  # 800 px'de 2 px: ince çekirdeklerde de görünür, kapatmaz
    # Numara etiketi: PDF'te görsel ~8.6 cm genişliğe küçülür; 800 px'de 0.8 ölçekli, 2 px kalın yazı ~2.5 mm
    # yüksekliğe denk gelir ve basılı raporda okunur (önceki 0.45 / 1 px ~1.3 mm idi). Beyaz kutu içinde koyu
    # yazı her zemin renginde okunur; kutunun çerçevesi hücrenin sınıf rengindedir (numara ↔ kontur eşleşmesi).
    font_scale = 0.8 * long_side / 800
    font_thick = max(1, round(2 * long_side / 800))
    pad = max(2, round(4 * long_side / 800))
    text_color = (31, 30, 28)   # koyu gri-siyah (rapor metin rengi)
    for pts, cls in zip(contours, classes):
        color = tuple(int(CLASS_COLORS[cls][i:i + 2], 16) for i in (1, 3, 5))
        disp = ((pts - [left, top] + 0.5) * factor - 0.5).round().astype(np.int32)
        cv2.polylines(overlay, [disp.reshape(-1, 1, 2)], True, color, thickness, cv2.LINE_AA)
    # Etiketler konturlardan sonra çizilir: komşu hücrenin konturu numaranın üstüne binmesin
    placed: list[tuple[int, int, int, int]] = []
    for k, (pts, cls) in enumerate(zip(contours, classes), start=1):
        color = tuple(int(CLASS_COLORS[cls][i:i + 2], 16) for i in (1, 3, 5))
        disp = ((pts - [left, top] + 0.5) * factor - 0.5).round().astype(np.int32)
        label = str(k)
        (tw, th), base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        tx, ty = label_position(disp, (tw, th, base_line), pad, thickness, size, placed)
        box = (tx - pad, ty - th - pad, tx + tw + pad, ty + base_line + pad - 1)
        placed.append(box)
        cv2.rectangle(overlay, box[:2], box[2:], (255, 255, 255), -1)
        cv2.rectangle(overlay, box[:2], box[2:], color, max(1, thickness - 1), cv2.LINE_AA)
        cv2.putText(overlay, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, font_thick, cv2.LINE_AA)
    return base, overlay


def label_position(disp: np.ndarray, text: tuple[int, int, int], pad: int, thickness: int, size: tuple[int, int],
                   placed: list[tuple[int, int, int, int]]) -> tuple[int, int]:
    """
    Bir hücre numarası kutusu için, daha önce yerleştirilmiş kutularla çakışmayan bir konum seçer.

    Adaylar sırayla: konturun sol üstünün üstü, sol altının altı, sağ üstünün sağı. Hepsi çakışıyorsa ilk aday
    kutu genişliği kadar sağa (gerekirse aşağı) kaydırılır. Her aday görüntü sınırına kırpılır. Yoğun AML
    yaymalarında da numaralar üst üste binip okunmaz hâle gelmesin diye.

    Parametreler:
        disp: Konturun gösterim koordinatlarındaki noktaları (N, 2).
        text: (yazı genişliği, yüksekliği, taban çizgisi) — cv2.getTextSize.
        pad: Kutu iç boşluğu (px).
        thickness: Kontur kalınlığı (px).
        size: Gösterim boyutu (genişlik, yükseklik).
        placed: Önceki kutular (x0, y0, x1, y1).

    Döndürür:
        Yazının sol alt başlangıç noktası (tx, ty).
    """
    tw, th, base_line = text
    x0, y0 = disp[:, 0].min(), disp[:, 1].min()
    x1, y1 = disp[:, 0].max(), disp[:, 1].max()

    def clip(tx: int, ty: int) -> tuple[int, int]:
        return (int(np.clip(tx, pad, size[0] - tw - pad - 1)),
                int(np.clip(ty, th + 2 * pad, size[1] - base_line - pad - 1)))

    def free(tx: int, ty: int) -> bool:
        a = (tx - pad, ty - th - pad, tx + tw + pad, ty + base_line + pad)
        return all(a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1] for b in placed)

    candidates = [clip(x0, y0 - pad - thickness), clip(x0, y1 + th + 2 * pad + thickness),
                  clip(x1 + pad + thickness, y0 + th)]
    for c in candidates:
        if free(*c):
            return c
    tx, ty = candidates[0]
    step_x, step_y = tw + 2 * pad + 2, th + base_line + 2 * pad + 2
    for i in range(1, 12):
        c = clip(tx + i * step_x, ty) if tx + i * step_x + tw + pad < size[0] else clip(tx, ty + i * step_y)
        if free(*c):
            return c
    return candidates[0]


# ---------------------------------------------------------------------------
# Uçtan uca
# ---------------------------------------------------------------------------

def predict_cells(features: pd.DataFrame, model_file: str = ACTIVE_MODEL_FILE) -> np.ndarray:
    """
    Kayıtlı modelle hücre olasılıklarını hesaplar.

    Parametreler:
        features: Öznitelik tablosu (modelin öznitelik sütunlarını içeren).
        model_file: Model dosya adı (uzantısız).

    Döndürür:
        (hücre sayısı, 3) olasılık dizisi; sütun sırası CLASS_NAMES.
    """
    from src.classifier import reorder_proba
    model, meta = get_model(model_file)
    if features.empty:
        return np.zeros((0, len(CLASS_NAMES)))
    X = features[meta["oznitelikler"]].to_numpy(np.float64)
    return reorder_proba(model, model.predict_proba(X))


def run_pipeline(image: str | Path | np.ndarray, image_name: str | None = None,
                 image_type: str | None = None, progress: Callable[[str, float], None] | None = None,
                 model_key: str = DEFAULT_ANALYSIS_MODEL, scale: str = SCALE_AUTO,
                 manual_diameter: float | None = None, single_cell: bool = False) -> dict:
    """
    Tek bir kan yayması görüntüsünde tüm aşamaları çalıştırır ve ara çıktıları döndürür.

    Parametreler:
        image: Görüntü yolu veya RGB numpy dizisi.
        image_name: Raporda görünecek ad (yol verildiyse dosya adı kullanılır).
        image_type: Biliniyorsa "yayma"/"yakin_cekim"; None ise görüntüden tahmin edilir.
        progress: Verilirse her aşamanın başında (aşama adı, tamamlanan oran 0-1) ile çağrılır (arayüzdeki
            ilerleme çubuğu için). Hesaplamayı etkilemez.
        model_key: Sınıflandırıcı (config.ANALYSIS_MODELS anahtarı); varsayılan "v2". Risk eşikleri de modele
            göre seçilir (model_info).
        scale: Görüntü ölçeği (config.SCALE_OPTIONS); "oto" dışında otomatik eritrosit tahmini kullanılmaz.
        manual_diameter: scale "elle" ise eritrosit çapı (orijinal görüntünün pikselinde).
        single_cell: True ise görüntü, ortasında tek hücre olan kenar paylı bir kırpım sayılır (src.single_cell).

    Döndürür:
        {
          "goruntu_adi": str,
          "on_isleme": preprocess ara çıktıları (orijinal, boyutlandirilmis, gecerli_maske, renk_normalize,
                       kanal, filtreli, kontrast),
          "segmentasyon": segment_with_fallback çıktısı (etiketler, maske, yontem, geri_donus, ...) + olcek
                          (resolve_scale), eritrosit_capi_dogal (orijinal px), tek_hucre; tek hücrede geometri,
          "konturlar": hücre konturları (256 px koordinatları),
          "kirpimlar": hücre kırpımları (RGB) listesi,
          "oznitelikler": hücre öznitelik tablosu (DataFrame),
          "hucreler": hücre tablosu (hucre_no, sinif, p_ALL, p_AML, p_Healthy, kenara_degiyor, alan, kutu_*),
          "risk": compute_risk çıktısı,
          "gorsel_orijinal", "gorsel_kontur": rapor/arayüz için gösterim görüntüleri,
          "model": model_info çıktısı (kullanılan sınıflandırıcı ve eşikleri),
        }
    """
    info = model_info(model_key)
    scale_spec = resolve_scale(scale, manual_diameter)
    if isinstance(image, (str, Path)):
        image_name = image_name or Path(image).name
        image = load_image(image)
    image_name = image_name or "goruntu"
    report = progress or (lambda stage, done: None)
    report("Ön işleme", 0.0)
    to_native = max(image.shape[:2]) / IMAGE_SIZE   # 256 px uzayı → orijinal piksel
    if single_cell:
        report("Segmentasyon", 0.15)
        steps, seg, cells = segment_single_cell(image, image_type, scale_spec["cap"])
        to_native = 1 / seg["geometri"]["olcek"]
        report("Hücre çıkarma", 0.35)
    else:
        _, steps = preprocess(image)
        report("Segmentasyon", 0.15)
        seg = segment_with_fallback(steps, image_type, scale_spec["cap"] and scale_spec["cap"] / to_native)
        report("Hücre çıkarma", 0.35)
        cells = extract_cells(steps["renk_normalize"], seg["etiketler"], steps["gecerli_maske"], seg["eritrosit_capi"])
    seg.update({"olcek": scale_spec, "eritrosit_capi_dogal": seg["eritrosit_capi"] * to_native, "tek_hucre": single_cell})
    # Eğitim tablosunda çap 2 ondalığa yuvarlanarak saklandı (cells_index.csv); aynı değerle hesapla
    diameter = round(seg["eritrosit_capi"], 2)
    report("Öznitelik çıkarma", 0.45)
    features = pd.DataFrame([cell_features(c, diameter, info["biyolojik"]) for c in cells])
    report("Sınıflandırma", 0.75)
    proba = predict_cells(features, info["dosya"])
    classes = list(np.asarray(CLASS_NAMES)[proba.argmax(axis=1)]) if len(proba) else []
    table = pd.DataFrame({
        "hucre_no": np.arange(1, len(cells) + 1),
        "sinif": classes,
        **{col: proba[:, i] for i, col in enumerate(PROBA_COLUMNS)},
        "kenara_degiyor": [c["kenara_degiyor"] for c in cells],
        "alan": [c["alan"] for c in cells],
        **{f"kutu_{k}": [c["kutu"][i] for c in cells] for i, k in enumerate("xywh")},
    })
    report("Risk skoru ve görselleştirme", 0.85)
    contours = cell_contours(seg["etiketler"], cells)
    risk = compute_risk(table, seg["yontem"], seg["geri_donus"], info["esikler"],
                        None if seg["olcek_guvenilir"] else SCALE_WARNING)
    if single_cell:   # çizim, resize_with_padding koordinatlarını bekler
        from src.single_cell import to_padded
        contours = [to_padded(c, seg["geometri"], image.shape) for c in contours]
    original, overlay = draw_cells(image, contours, classes)
    report("Tamamlandı", 1.0)
    return {
        "goruntu_adi": image_name, "on_isleme": steps, "segmentasyon": seg, "konturlar": contours,
        "kirpimlar": [c["kirpim"] for c in cells], "oznitelikler": features, "hucreler": table, "risk": risk,
        "gorsel_orijinal": original, "gorsel_kontur": overlay, "model": info,
    }


def print_result(result: dict) -> None:
    """
    Pipeline sonucunu konsola özetler.

    Parametreler:
        result: run_pipeline çıktısı.
    """
    r, seg = result["risk"], result["segmentasyon"]
    c = r["hucre_sayilari"]
    print(f"Görüntü: {result['goruntu_adi']}")
    print(f"Model: {result['model']['ad']} ({result['model']['dosya']})")
    print(f"Segmentasyon: {seg['yontem']}" + (" (geri dönüş: K-means hücre bulamadı)" if seg["geri_donus"] else "")
          + f", {scale_text(seg)}, tip {seg['tip']}")
    print(f"Hücre: {r['toplam_hucre']} (ALL {c['ALL']}, AML {c['AML']}, Healthy {c['Healthy']})")
    print(f"Anormal hücre oranı: {r['anormal_oran']:.3f} (yumuşak {r['anormal_oran_yumusak']:.3f})")
    print(f"Risk seviyesi: {r['risk_seviyesi']}, baskın tip: {dominant_label(r)}")
    print(f"Güven: {r['guven']}" + "".join(f"\n  - {x}" for x in r["guven_nedenleri"]))


def main() -> None:
    """Komut satırı: python -m src.pipeline --goruntu <yol> [--model v2|v4] [--olcek oto|la|munih|elle] [--cap <px>] [--tek-hucre]
    [--pdf] [--cikti <pdf yolu>]."""
    parser = argparse.ArgumentParser(description="Uçtan uca lösemi tarama pipeline'ı")
    parser.add_argument("--goruntu", required=True, help="Kan yayması görüntüsünün yolu")
    parser.add_argument("--model", default=DEFAULT_ANALYSIS_MODEL, choices=list(ANALYSIS_MODELS),
                        help="Sınıflandırıcı (varsayılan v2; v4 araştırma modeli)")
    parser.add_argument("--olcek", default=SCALE_AUTO, choices=list(SCALE_OPTIONS), help="Görüntü ölçeği (varsayılan oto)")
    parser.add_argument("--cap", type=float, default=None, help="--olcek elle için eritrosit çapı (orijinal px)")
    parser.add_argument("--tek-hucre", action="store_true", help="Görüntü tek hücre kırpımı (kenar paylı)")
    parser.add_argument("--pdf", action="store_true", help="reports/ altına PDF rapor üret")
    parser.add_argument("--cikti", default=None, help="PDF yolu (varsayılan reports/<ad>_rapor.pdf)")
    args = parser.parse_args()
    result = run_pipeline(args.goruntu, model_key=args.model, scale=args.olcek, manual_diameter=args.cap,
                          single_cell=args.tek_hucre)
    print_result(result)
    if args.pdf:
        print(f"PDF rapor: {generate_pdf_report(result, args.cikti)}")


if __name__ == "__main__":
    main()
