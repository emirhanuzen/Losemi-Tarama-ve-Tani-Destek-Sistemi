"""
Tek hücre kırpımı yolu: LeukemiaAttri değerlendirmesinin (src.leukemiaattri, Adım 10) kutu işlemesinin kırpım hâli.

Dar bir kırpım (tek lökosit + az zemin) olağan pipeline'da iki yerde kayar: kırpım 256 px'e büyütüldüğü için medyan
filtre ve K-means eğitimdekinden çok farklı bir çözünürlükte çalışır, çekirdek araması da komşu hücrelere kayabilir.
Bu modül kırpımı LA değerlendirmesindeki koşullara getirir:
1. Ölçek: kırpım, eritrosit çapı CROP_RBC_PX olacak şekilde yeniden boyutlanıp 256 px siyah tuvalin ortasına konur
   (LA görüntülerinin 256 px uzayındaki ölçeği); siyah alan geçerli piksel maskesiyle dışlanır.
2. Çekirdek: K-means yalnızca hücre kutusunun içinde, src.leukemiaattri.cell_crop ile (aynı fonksiyon).
Hücre kutusu, kırpımın her yandan kenar payı kadar içidir (LA kırpımları: BLAST_CONTEXT = kutu uzun kenarının %25'i).

LA TRAIN'den kesilen 425 benzetim kırpımında (tam görüntüdeki özniteliklere göre) ortalama öznitelik sapması olağan
pipeline + doğru ölçekte 0.63 std, bu yolda 0.38 std; v4 sınıf uyumu %70 → %80; blast_tipi_v1 P(ALL) farkı 0.068 → 0.016.
Zemini yalnızca kenar payından ölçmek denendi, ek yarar sağlamadı (sapma 0.38), kullanılmadı. Kalan fark, zemin renginin
tam görüntü yerine kırpımdaki az sayıda pikselden ölçülmesinden gelir.
"""

import cv2
import numpy as np

from src.config import BLAST_CONTEXT, CROP_RBC_PX, IMAGE_SIZE, PADDING_VALUE
from src.preprocessing import preprocess


def cell_box(shape: tuple, context: float = BLAST_CONTEXT) -> tuple[float, float, float, float]:
    """
    Kenar paylı bir kırpımdaki hücre kutusunu geri hesaplar.

    Kırpım, kutunun her yanına context × (kutunun uzun kenarı) eklenerek kesilir (src.blast_type.box_region); buradan
    pay = context × kırpımın uzun kenarı / (1 + 2 × context).

    Parametreler:
        shape: Kırpımın (H, W[, 3]) şekli.
        context: Kenar payı oranı.

    Döndürür:
        (x0, y0, x1, y1) kırpım koordinatlarında.
    """
    h, w = shape[:2]
    margin = context * max(h, w) / (1 + 2 * context)
    return margin, margin, w - margin, h - margin


def crop_steps(rgb: np.ndarray, native_diameter: float) -> tuple[dict, dict]:
    """
    Kırpımı ölçekleyip siyah tuvale yerleştirir ve ön işler.

    Parametreler:
        rgb: Kırpım (RGB).
        native_diameter: Kırpımın kendi pikselindeki eritrosit çapı.

    Döndürür:
        (preprocess ara çıktıları (orijinal = kırpımın kendisi), geometri: olcek, sol, ust, pencere (x0, y0, x1, y1;
        kırpımın tuvaldeki yeri), kutu (hücre kutusu, tuval koordinatlarında), eritrosit (tuvaldeki çap)).
    """
    h, w = rgb.shape[:2]
    scale = min(CROP_RBC_PX / native_diameter, IMAGE_SIZE / max(h, w))
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    left, top = (IMAGE_SIZE - new_w) // 2, (IMAGE_SIZE - new_h) // 2
    canvas = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), PADDING_VALUE, np.uint8)
    canvas[top:top + new_h, left:left + new_w] = small
    x0, y0, x1, y1 = cell_box(rgb.shape)
    sx, sy = new_w / w, new_h / h
    box = (left + x0 * sx, top + y0 * sy, left + x1 * sx, top + y1 * sy)
    _, steps = preprocess(canvas)
    steps["orijinal"] = rgb
    return steps, {"olcek": scale, "sol": left, "ust": top, "pencere": (left, top, left + new_w, top + new_h),
                   "kutu": box, "eritrosit": native_diameter * scale}


def segment_crop(steps: dict, geometry: dict) -> tuple[np.ndarray, list[dict], str]:
    """
    Kırpımdaki tek hücreyi kutu içi K-means ile ayırır (boşsa kutu içi Otsu; src.leukemiaattri.cell_crop).

    Parametreler:
        steps: crop_steps ara çıktıları.
        geometry: crop_steps geometrisi.

    Döndürür:
        (etiketli çekirdek maskesi (0/1), segmentation.extract_cells biçiminde 0 veya 1 hücrelik liste, kullanılan
        yöntem "kmeans"/"otsu").
    """
    from src.leukemiaattri import cell_crop
    from src.segmentation import MASK_NUCLEUS

    labels = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.int32)
    cell = cell_crop(steps, geometry["kutu"], round(geometry["eritrosit"], 2))
    if cell is None:
        return labels, [], "otsu"
    nucleus = cell["maske"] == MASK_NUCLEUS
    x, y, w, h = cell["kutu"]
    labels[y:y + h, x:x + w][nucleus] = 1
    row = {k: cell[k] for k in ("kirpim", "maske", "kutu", "alan", "kenara_degiyor")}
    return labels, [{**row, "cekirdek_maskesi": nucleus}], cell["yontem"].removeprefix("kutu_")


def to_padded(points: np.ndarray, geometry: dict, shape: tuple) -> np.ndarray:
    """
    Tuval koordinatlarındaki noktaları olağan ön işlemenin (preprocessing.resize_with_padding) 256 px koordinatlarına
    çevirir; böylece çizim fonksiyonu (pipeline.draw_cells) iki yolda da aynı kalır.

    Parametreler:
        points: (N, 2) x, y noktaları (tuval).
        geometry: crop_steps geometrisi.
        shape: Kırpımın (H, W[, 3]) şekli.

    Döndürür:
        (N, 2) float noktalar.
    """
    h, w = shape[:2]
    s = IMAGE_SIZE / max(h, w)
    left, top = (IMAGE_SIZE - max(1, round(w * s))) // 2, (IMAGE_SIZE - max(1, round(h * s))) // 2
    return (points - [geometry["sol"], geometry["ust"]] + 0.5) / geometry["olcek"] * s + [left, top] - 0.5
