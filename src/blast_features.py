"""
Adım 11 — Yüksek çözünürlüklü blast öznitelikleri.

Hücre küçültülmeden, eritrosit çapı ~30 px olan ölçekte (config.BLAST_RBC_PX) işlenir. Bir hücre için iki maske
çıkarılır: çekirdek ve hücre (çekirdek + sitoplazma). Öznitelikler:

- N/C (yc_nc_*): çekirdek / hücre alanı ve eşdeğer çap oranı, sitoplazma alanı ve kalınlığı, çekirdeğin dışmerkezliği.
- Şekil (yc_sekil_*): çekirdek alanı, dairesellik, eksantrisite, doluluk, konveksite kusurları (girinti), kenar
  düzensizliği; hücrenin dairesellik ve eksantrisitesi.
- Renk (yc_renk_*): çekirdek ve sitoplazmanın Lab ve HSV ortalama/std'si, sitoplazma − çekirdek ve zemine göre farklar.
- Bazofili (yc_bazofili_*): sitoplazmanın maviliği, zemin ile çekirdek arasındaki konumu (göreli).
- Kromatin (yc_kromatin_*): çekirdekte çok ölçekli GLCM (1-8 px), LBP (R = 1-3), Gabor filtre bankası.
- Nükleol (yc_nukleol_*): çekirdek içi açık lekeler (beyaz top-hat): sayı, alan oranı, kontrast, en büyük alan.
- Sitoplazma dokusu (yc_sitdoku_*): GLCM, LBP; granül (koyu lekeler) ve vakuol (açık lekeler) yoğunluğu.

Uzunluklar eritrosit çapına (d), alanlar d²'ye bölünür. Parametre gerekçeleri src/config.py "Adım 11" bloğunda.
"""

import cv2
import numpy as np
from scipy import ndimage as ndi

from src.config import (
    BLAST_CELL_ELLIPSE,
    BLAST_CYTO_MAX_WIDTH,
    BLAST_EXTERNAL_DISK,
    BLAST_GABOR_ANGLES,
    BLAST_GABOR_FREQ,
    BLAST_GLCM_CYTO_DIST,
    BLAST_GLCM_LEVELS,
    BLAST_GLCM_NUCLEUS_DIST,
    BLAST_GRANULE_RADIUS,
    BLAST_LBP,
    BLAST_MIN_CYTO_PX,
    BLAST_NUCLEOLUS_CONTRAST,
    BLAST_NUCLEOLUS_MIN_AREA,
    BLAST_NUCLEOLUS_RADIUS,
    BLAST_SPOT_CONTRAST,
    BLAST_V2_ELLIPSE,
    BLAST_V2_WINDOW_DEG,
    BLAST_V2_TOLERANCE,
    BLAST_VACUOLE_RADIUS,
    KMEANS_K,
    KMEANS_N_INIT,
    RANDOM_STATE,
)

GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation", "entropi")


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------

def disk(radius: int) -> np.ndarray:
    """
    Dairesel yapı elemanı.

    Parametreler:
        radius: Yarıçap (px).

    Döndürür:
        (2r+1, 2r+1) uint8 eleman.
    """
    r = max(1, int(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def morph(mask: np.ndarray, op: int, radius: int) -> np.ndarray:
    """
    İkili maskeye morfolojik işlem uygular.

    Parametreler:
        mask: bool maske.
        op: cv2.MORPH_OPEN / MORPH_CLOSE / MORPH_ERODE / MORPH_DILATE.
        radius: Disk yarıçapı (px).

    Döndürür:
        bool maske.
    """
    return cv2.morphologyEx(mask.astype(np.uint8), op, disk(radius)).astype(bool)


def lab_true(rgb: np.ndarray) -> np.ndarray:
    """
    RGB görüntüyü gerçek CIE Lab ölçeğine çevirir (L* 0-100, a*/b* −128..127).

    Parametreler:
        rgb: RGB uint8 görüntü.

    Döndürür:
        (H, W, 3) float32 Lab.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab


def ellipse_mask(shape: tuple, box: tuple, scale: float) -> np.ndarray:
    """
    Bir kutunun iç elipsini (eksenleri scale ile büyütülmüş) maske olarak üretir.

    Parametreler:
        shape: (H, W).
        box: (x0, y0, x1, y1) bölge koordinatlarında (ondalıklı).
        scale: Eksen çarpanı.

    Döndürür:
        bool maske.
    """
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    ax, ay = max(1.0, (box[2] - box[0]) / 2 * scale), max(1.0, (box[3] - box[1]) / 2 * scale)
    return ((xx + 0.5 - cx) / ax) ** 2 + ((yy + 0.5 - cy) / ay) ** 2 <= 1


def keep_components(mask: np.ndarray, rbc: float, center_box: tuple | None = None) -> np.ndarray:
    """
    Çekirdek bileşenlerinden hücrenin kendi çekirdeğini seçer: en büyük bileşen + ağırlık merkezi kutunun orta %60'ında
    kalan diğer bileşenler (nötrofil lobları bağlı olmayabilir; Adım 10 pick_nucleus ile aynı kural). center_box yoksa
    (dış veri) görüntü merkezine en yakın büyük bileşen ve ona yakın loblar alınır.

    Parametreler:
        mask: Ham çekirdek maskesi.
        rbc: Eritrosit çapı (px).
        center_box: (x0, y0, x1, y1) uzman kutusu; None ise merkez hücre kuralı.

    Döndürür:
        bool maske (boş olabilir).
    """
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = [k + 1 for k in range(n - 1) if areas[k] >= 0.05 * rbc ** 2]   # ~%6 eritrosit alanı: gürültü parçası değil
    if not big:
        return np.zeros_like(mask, bool)
    if center_box is not None:
        x0, y0, x1, y1 = center_box
        w, h = x1 - x0, y1 - y0
        inside = [k for k in big if x0 + 0.2 * w <= cents[k, 0] <= x1 - 0.2 * w and y0 + 0.2 * h <= cents[k, 1] <= y1 - 0.2 * h]
        main = max(big, key=lambda k: stats[k, cv2.CC_STAT_AREA])
        keep = {main, *inside}
    else:
        H, W = mask.shape
        dist = {k: np.hypot(cents[k, 0] - W / 2, cents[k, 1] - H / 2) for k in big}
        main = min(big, key=lambda k: dist[k] - 0.002 * stats[k, cv2.CC_STAT_AREA])
        keep = {main} | {k for k in big if np.hypot(*(cents[k] - cents[main])) <= 0.8 * rbc}
    return np.isin(labels, list(keep))


# ---------------------------------------------------------------------------
# Maskeler
# ---------------------------------------------------------------------------

def nucleus_in_region(rgb: np.ndarray, region: np.ndarray, rbc: float, center_box: tuple | None) -> np.ndarray:
    """
    Bölge içinde çekirdeği ayırır: Lab K-means (k = KMEANS_K, Adım 2 kuralı), b* merkezi en düşük (en mor) küme;
    kontrast tabanı (ters b*, renk normalize zemine göre; segmentation.contrast_floor) ile sahte çekirdek engellenir.
    Ardından açma (1 px), delik doldurma, kapama (2 px) ve hücrenin çekirdek bileşenlerinin seçimi.

    Parametreler:
        rgb: Renk normalize RGB bölge.
        region: K-means'in uygulanacağı pikseller (uzman kutusu ya da tüm kırpım).
        rbc: Eritrosit çapı (px).
        center_box: Uzman kutusu (bölge koordinatları) veya None.

    Döndürür:
        bool çekirdek maskesi.
    """
    from sklearn.cluster import KMeans

    from src.segmentation import contrast_floor

    lab = lab_true(rgb)
    pts = lab[region]
    if len(pts) < 10 * KMEANS_K:
        return np.zeros(region.shape, bool)
    km = KMeans(n_clusters=KMEANS_K, n_init=KMEANS_N_INIT, random_state=RANDOM_STATE).fit(pts)
    nuc = int(np.argmin(km.cluster_centers_[:, 2]))
    raw = np.zeros(region.shape, bool)
    raw[region] = km.labels_ == nuc
    inv_b = cv2.medianBlur(255 - cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 2], 5)
    raw &= contrast_floor(inv_b)
    raw = ndi.binary_fill_holes(morph(raw, cv2.MORPH_OPEN, 1))
    nucleus = keep_components(raw, rbc, center_box)
    return ndi.binary_fill_holes(morph(nucleus, cv2.MORPH_CLOSE, 2)) & region


def plasma_color(lab: np.ndarray, nucleus: np.ndarray, rbc: float) -> np.ndarray:
    """
    Zemin (plazma) rengi: çekirdekten en az bir eritrosit çapı uzaktaki en açık %20 pikselin Lab medyanı (plazma
    yaymanın en açık bileşeni; eritrositler ondan koyu).

    Parametreler:
        lab: Gerçek Lab bölge.
        nucleus: Çekirdek maskesi.
        rbc: Eritrosit çapı (px).

    Döndürür:
        (3,) Lab.
    """
    far = ~morph(nucleus, cv2.MORPH_DILATE, int(rbc))
    if far.sum() < 50:
        far = ~nucleus
    px = lab[far]
    bright = px[px[:, 0] >= np.percentile(px[:, 0], 80)]
    return np.median(bright, axis=0)


def cell_in_region(lab: np.ndarray, nucleus: np.ndarray, limit: np.ndarray, plasma: np.ndarray, rbc: float) -> np.ndarray:
    """
    Hücre maskesi (çekirdek + sitoplazma): zeminden renkçe ayrılan pikseller (plazmaya ΔE, Otsu eşiği), sınır
    maskesiyle (uzman kutusunun büyütülmüş iç elipsi ya da dış veride çekirdek merkezli disk) kesişir; ince köprüler
    açmayla (≈0.07 d) kesilir ve çekirdeğe değen bileşen alınır.

    Parametreler:
        lab: Gerçek Lab bölge.
        nucleus: Çekirdek maskesi.
        limit: Hücrenin taşamayacağı bölge.
        plasma: Zemin Lab rengi.
        rbc: Eritrosit çapı (px).

    Döndürür:
        bool hücre maskesi (çekirdeği içerir).
    """
    de = np.linalg.norm(lab - plasma, axis=2)
    # Otsu yalnızca çekirdek dışı piksellerde: aksi hâlde eşik çekirdek ile geri kalanı ayırır ve soluk sitoplazma
    # zemin tarafında kalır (kontrol figüründe monosit / nötrofil sitoplazması böyle kaçırılıyordu).
    outside = ~morph(nucleus, cv2.MORPH_DILATE, 1)
    top = max(float(np.percentile(de[outside], 99)), 1e-6)
    scaled = np.clip(de / top * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(scaled[outside].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = (scaled > t) & limit
    fg = morph(fg, cv2.MORPH_OPEN, max(1, round(0.07 * rbc))) | nucleus
    n, labels = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
    touching = np.unique(labels[nucleus & (labels > 0)])
    cell = np.isin(labels, touching) & (labels > 0)
    # Sitoplazma çekirdekten en fazla BLAST_CYTO_MAX_WIDTH × d uzanır: komşu eritrosit loblarını keser
    reach = morph(nucleus, cv2.MORPH_DILATE, max(1, round(BLAST_CYTO_MAX_WIDTH * rbc)))
    cell = ndi.binary_fill_holes(morph(cell & reach, cv2.MORPH_CLOSE, 2)) & limit & reach
    return cell | nucleus


def segment_box(rgb: np.ndarray, box: tuple, rbc: float, version: str = "v1") -> dict | None:
    """
    Uzman kutulu hücre (LeukemiaAttri): çekirdek kutu içinde, hücre kutunun büyütülmüş iç elipsi içinde.

    Parametreler:
        rgb: Renk normalize RGB bölge (kutu + bağlam payı).
        box: (x0, y0, x1, y1) kutu, bölge koordinatlarında.
        rbc: Eritrosit çapı (px).
        version: "v1" (Adım 11) veya "v2" (Adım 12 düzeltilmiş sitoplazma maskesi, refine_cell).

    Döndürür:
        {cekirdek, hucre, zemin (Lab), kenarda} veya çekirdek bulunamazsa None.
    """
    H, W = rgb.shape[:2]
    box_px = np.zeros((H, W), bool)
    box_px[max(0, int(np.floor(box[1]))):min(H, int(np.ceil(box[3]))),
           max(0, int(np.floor(box[0]))):min(W, int(np.ceil(box[2])))] = True
    nucleus = nucleus_in_region(rgb, box_px, rbc, box)
    if nucleus.sum() < 0.05 * rbc ** 2:
        return None
    lab = lab_true(rgb)
    plasma = plasma_color(lab, nucleus, rbc)
    limit = ellipse_mask((H, W), box, BLAST_V2_ELLIPSE if version == "v2" else BLAST_CELL_ELLIPSE)
    cell = cell_in_region(lab, nucleus, limit, plasma, rbc)
    if version == "v2":
        cell = refine_cell(nucleus, cell, rbc)
    edge = np.zeros((H, W), bool)
    edge[[0, -1], :] = edge[:, [0, -1]] = True
    return {"cekirdek": nucleus, "hucre": cell, "zemin": plasma, "kenarda": bool((cell & edge).any())}


def polar_extent(mask: np.ndarray, center: tuple, angles: np.ndarray, r_max: float) -> np.ndarray:
    """
    Merkezden çıkan her ışın boyunca maskenin en dış noktasına uzaklık (ışın 0.5 px adımla örneklenir).

    Parametreler:
        mask: bool maske.
        center: (y, x) merkez.
        angles: Işın açıları (radyan).
        r_max: En büyük yarıçap (px).

    Döndürür:
        Açı başına uzaklık (ışın maskeye hiç değmiyorsa 0).
    """
    H, W = mask.shape
    rs = np.arange(0, r_max, 0.5)
    xs = np.rint(center[1] + rs[:, None] * np.cos(angles)[None, :]).astype(int)
    ys = np.rint(center[0] + rs[:, None] * np.sin(angles)[None, :]).astype(int)
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    hit = np.zeros(xs.shape, bool)
    hit[ok] = mask[ys[ok], xs[ok]]
    last = np.where(hit.any(axis=0), len(rs) - 1 - np.argmax(hit[::-1], axis=0), -1)
    return np.where(last >= 0, rs[np.clip(last, 0, None)], 0.0)


def refine_cell(nucleus: np.ndarray, cell: np.ndarray, rbc: float) -> np.ndarray:
    """
    Adım 12 sitoplazma düzeltmesi. Adım 11 hücre maskesi 30 blastlık gözle kontrolde 13 hücrede komşu eritrosite ya da
    hücreye dar bir "lob" olarak taşıyordu (src/patient_level.py maske). Blast sitoplazması çekirdeğin çevresinde
    açıyla yavaş değişen bir halkadır (eksantrik olsa bile geniş bir açısal sektöre yayılır); taşmalar ise dar
    sektörlerde ani kalınlık sıçramasıdır. Çekirdek ağırlık merkezinden 360 ışında sitoplazma kalınlığı
    w(θ) = r_hücre(θ) − r_çekirdek(θ) ölçülür, w'ye dairesel gri-ton açma (BLAST_V2_WINDOW_DEG pencere) uygulanır ve
    hücre, çekirdek + açılmış kalınlık + tolerans (BLAST_V2_TOLERANCE × d) ile çizilen yıldız çokgenle kesiştirilir:
    açılmış profili toleranstan fazla aşan kalınlık (pencereden dar sıçrama) kesilir. Pencereden geniş taşmaları ise
    segment_box'ta v2'nin daha sıkı kutu elipsi (BLAST_V2_ELLIPSE) keser. Maske hiçbir yerde büyümez.

    Parametreler:
        nucleus: Çekirdek maskesi.
        cell: Adım 11 hücre maskesi (çekirdeği içerir).
        rbc: Eritrosit çapı (px).

    Döndürür:
        Düzeltilmiş bool hücre maskesi (çekirdeği içerir).
    """
    ys, xs = np.nonzero(nucleus)
    if len(ys) == 0:
        return cell
    center = (ys.mean(), xs.mean())
    angles = np.deg2rad(np.arange(0, 360, 1.0))
    r_max = float(np.hypot(*cell.shape))
    r_nuc = polar_extent(nucleus, center, angles, r_max)
    r_cell = np.maximum(polar_extent(cell, center, angles, r_max), r_nuc)
    width = ndi.grey_opening(r_cell - r_nuc, size=int(BLAST_V2_WINDOW_DEG), mode="wrap")
    r_new = r_nuc + np.minimum(width + BLAST_V2_TOLERANCE * rbc, r_cell - r_nuc) + 0.5   # +0.5 px: yuvarlama payı
    pts = np.stack([center[1] + r_new * np.cos(angles), center[0] + r_new * np.sin(angles)], axis=1)
    star = np.zeros(cell.shape, np.uint8)
    cv2.fillPoly(star, [np.rint(pts).astype(np.int32)], 1)
    refined = cell & star.astype(bool)
    # Kesişim çekirdekten kopan küçük parçalar bırakabilir: çekirdeğe bağlı bileşen tutulur
    n, labels = cv2.connectedComponents((refined | nucleus).astype(np.uint8), connectivity=8)
    keep = np.unique(labels[nucleus & (labels > 0)])
    return np.isin(labels, keep) & (labels > 0) | nucleus


def segment_center(rgb: np.ndarray, rbc: float, version: str = "v1") -> dict | None:
    """
    Uzman kutusu olmayan tek hücre kırpımı (ALL-IDB2, Münih): çekirdek tüm kırpımda K-means ile, merkeze en yakın
    büyük bileşen; hücre çekirdek merkezli diskle (BLAST_EXTERNAL_DISK × d) sınırlanır.

    Parametreler:
        rgb: Renk normalize, çalışma ölçeğine getirilmiş RGB kırpım.
        rbc: Eritrosit çapı (px).
        version: "v1" (Adım 11) veya "v2" (Adım 12: refine_cell açısal düzeltmesi; uzman kutusu olmadığı için kutu
            elipsi yok, sınır BLAST_EXTERNAL_DISK diski).

    Döndürür:
        {cekirdek, hucre, zemin, kenarda} veya None.
    """
    H, W = rgb.shape[:2]
    nucleus = nucleus_in_region(rgb, np.ones((H, W), bool), rbc, None)
    if nucleus.sum() < 0.05 * rbc ** 2:
        return None
    lab = lab_true(rgb)
    plasma = plasma_color(lab, nucleus, rbc)
    ys, xs = np.nonzero(nucleus)
    yy, xx = np.mgrid[:H, :W]
    limit = np.hypot(xx - xs.mean(), yy - ys.mean()) <= BLAST_EXTERNAL_DISK * rbc
    cell = cell_in_region(lab, nucleus, limit, plasma, rbc)
    if version == "v2":
        cell = refine_cell(nucleus, cell, rbc)
    edge = np.zeros((H, W), bool)
    edge[[0, -1], :] = edge[:, [0, -1]] = True
    return {"cekirdek": nucleus, "hucre": cell, "zemin": plasma, "kenarda": bool((cell & edge).any())}


# ---------------------------------------------------------------------------
# Öznitelik grupları
# ---------------------------------------------------------------------------

def shape_props(mask: np.ndarray) -> dict:
    """
    Bir maskenin alan, çevre, dairesellik, eksantrisite, doluluk ve konveksite kusurları (en büyük kontur).

    Parametreler:
        mask: bool maske.

    Döndürür:
        {alan, cevre, dairesellik, eksantrisite, solidity, esdeger_cap, girinti_max, girinti_sayi, merkez (y, x)}.
    """
    from skimage.measure import regionprops

    props = regionprops(mask.astype(np.uint8))[0]
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    eqd = props.equivalent_diameter_area
    depth_max, n_defects = 0.0, 0
    if len(cnt) >= 5:
        hull = cv2.convexHull(cnt, returnPoints=False)
        try:
            defects = cv2.convexityDefects(cnt, hull)
        except cv2.error:   # kendini kesen konturda OpenCV hata verebilir
            defects = None
        if defects is not None:
            depths = defects.reshape(-1, 4)[:, 3] / 256.0 / max(eqd, 1e-6)
            depth_max = float(depths.max())
            n_defects = int((depths >= 0.05).sum())   # eşdeğer çapın %5'i: piksel basamaklarından derin girinti
    perim = max(props.perimeter, 1e-6)
    return {"alan": float(props.area), "cevre": float(perim), "dairesellik": float(4 * np.pi * props.area / perim ** 2),
            "eksantrisite": float(props.eccentricity), "solidity": float(props.solidity), "esdeger_cap": float(eqd),
            "girinti_max": depth_max, "girinti_sayi": n_defects, "merkez": np.asarray(props.centroid)}


def masked_glcm(L: np.ndarray, mask: np.ndarray, distances: tuple, prefix: str) -> dict:
    """
    Yalnızca maske içindeki piksel çiftlerinden GLCM özellikleri (4 yön ortalaması). Maske dışı 0 seviyesine konur ve
    0 satır/sütunu matristen atılır; maske içi L*, hücrenin kendi %1-%99 aralığında BLAST_GLCM_LEVELS seviyeye
    nicemlenir (mutlak parlaklık renk özniteliklerinde ayrıca var).

    Parametreler:
        L: L* kanalı.
        mask: bool maske.
        distances: Piksel mesafeleri.
        prefix: Öznitelik adı öneki.

    Döndürür:
        {prefix_<özellik>_d<k>: değer}; maske çok küçükse NaN.
    """
    from skimage.feature import graycomatrix

    out = {f"{prefix}_{p}_d{d}": np.nan for d in distances for p in GLCM_PROPS}
    if mask.sum() < 20:
        return out
    lo, hi = np.percentile(L[mask], [1, 99])
    q = np.clip((L - lo) / max(hi - lo, 1e-6) * (BLAST_GLCM_LEVELS - 1), 0, BLAST_GLCM_LEVELS - 1).astype(np.uint8) + 1
    q[~mask] = 0
    angles = [k * np.pi / 4 for k in range(4)]
    g = graycomatrix(q, list(distances), angles, levels=BLAST_GLCM_LEVELS + 1, symmetric=True).astype(np.float64)
    g[0, :] = 0
    g[:, 0] = 0
    i, j = np.mgrid[:BLAST_GLCM_LEVELS + 1, :BLAST_GLCM_LEVELS + 1]
    for di, d in enumerate(distances):
        vals = {p: [] for p in GLCM_PROPS}
        for ai in range(len(angles)):
            P = g[:, :, di, ai]
            s = P.sum()
            if s == 0:
                continue
            P = P / s
            mi, mj = (i * P).sum(), (j * P).sum()
            si, sj = np.sqrt((P * (i - mi) ** 2).sum()), np.sqrt((P * (j - mj) ** 2).sum())
            vals["contrast"].append((P * (i - j) ** 2).sum())
            vals["homogeneity"].append((P / (1 + (i - j) ** 2)).sum())
            vals["energy"].append(np.sqrt((P ** 2).sum()))
            vals["correlation"].append(((P * (i - mi) * (j - mj)).sum() / (si * sj)) if si * sj > 0 else 1.0)
            nz = P[P > 0]
            vals["entropi"].append(-(nz * np.log2(nz)).sum())
        for p in GLCM_PROPS:
            if vals[p]:
                out[f"{prefix}_{p}_d{d}"] = float(np.mean(vals[p]))
    return out


def lbp_stats(gray: np.ndarray, mask: np.ndarray, P: int, R: int, prefix: str) -> dict:
    """
    Uniform LBP histogramının entropisi ve uniform olmayan kod oranı (maske içinde).

    Parametreler:
        gray: uint8 gri görüntü (L*).
        mask: bool maske.
        P, R: Komşu sayısı ve yarıçap.
        prefix: Ad öneki.

    Döndürür:
        {prefix_lbp_r<R>_entropi, prefix_lbp_r<R>_duzensiz}.
    """
    from skimage.feature import local_binary_pattern

    keys = (f"{prefix}_lbp_r{R}_entropi", f"{prefix}_lbp_r{R}_duzensiz")
    if mask.sum() < 20:
        return dict.fromkeys(keys, np.nan)
    codes = local_binary_pattern(gray, P, R, method="uniform")[mask].astype(int)
    hist = np.bincount(codes, minlength=P + 2) / len(codes)
    nz = hist[hist > 0]
    return {keys[0]: float(-(nz * np.log2(nz)).sum()), keys[1]: float(hist[P + 1])}


def gabor_stats(L: np.ndarray, mask: np.ndarray) -> dict:
    """
    Gabor filtre bankası (BLAST_GABOR_FREQ × BLAST_GABOR_ANGLES yön) yanıt büyüklüğünün çekirdek içi ortalaması;
    her frekans için yön ortalaması (enerji), yönler arası değişim katsayısı (yönlülük) ve enerjinin çekirdek L*
    std'sine oranı (kontrasttan bağımsız doku ölçeği).

    Parametreler:
        L: L* kanalı.
        mask: Çekirdek maskesi.

    Döndürür:
        {yc_kromatin_gabor_f<k>_enerji, _yonluluk, _goreli}.
    """
    out = {}
    if mask.sum() < 20:
        for k in range(len(BLAST_GABOR_FREQ)):
            out.update({f"yc_kromatin_gabor_f{k + 1}_{s}": np.nan for s in ("enerji", "yonluluk", "goreli")})
        return out
    centered = (L - L[mask].mean()).astype(np.float32)
    centered[~mask] = 0
    sd = float(L[mask].std()) + 1e-6
    for k, f in enumerate(BLAST_GABOR_FREQ):
        sigma, lam = 0.56 / f, 1.0 / f
        size = int(2 * np.ceil(3 * sigma) + 1)
        resp = []
        for a in range(BLAST_GABOR_ANGLES):
            theta = a * np.pi / BLAST_GABOR_ANGLES
            re = cv2.filter2D(centered, cv2.CV_32F, cv2.getGaborKernel((size, size), sigma, theta, lam, 1.0, 0))
            im = cv2.filter2D(centered, cv2.CV_32F, cv2.getGaborKernel((size, size), sigma, theta, lam, 1.0, np.pi / 2))
            resp.append(float(np.hypot(re, im)[mask].mean()))
        resp = np.asarray(resp)
        out[f"yc_kromatin_gabor_f{k + 1}_enerji"] = float(resp.mean())
        out[f"yc_kromatin_gabor_f{k + 1}_yonluluk"] = float(resp.std() / (resp.mean() + 1e-6))
        out[f"yc_kromatin_gabor_f{k + 1}_goreli"] = float(resp.mean() / sd)
    return out


def spots(L: np.ndarray, mask: np.ndarray, radius: int, contrast: float, dark: bool, min_area: int = 2) -> tuple[int, float, float, float]:
    """
    Maske içindeki küçük koyu (siyah top-hat) ya da açık (beyaz top-hat) lekeler.

    Parametreler:
        L: L* kanalı.
        mask: Aranacak bölge.
        radius: Top-hat disk yarıçapı (px).
        contrast: Eşik (L* birimi).
        dark: True ise koyu lekeler.
        min_area: En küçük leke alanı (px).

    Döndürür:
        (leke sayısı, toplam leke alanı / maske alanı, lekelerdeki ortalama top-hat kontrastı, en büyük leke alanı px).
    """
    op = cv2.MORPH_BLACKHAT if dark else cv2.MORPH_TOPHAT
    th = cv2.morphologyEx(L.astype(np.float32), op, disk(radius))
    blobs = (th >= contrast) & mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blobs.astype(np.uint8), connectivity=8)
    keep = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_area]
    if not keep:
        return 0, 0.0, 0.0, 0.0
    sel = np.isin(labels, keep)
    return (len(keep), float(sel.sum() / max(mask.sum(), 1)), float(th[sel].mean()),
            float(max(stats[k, cv2.CC_STAT_AREA] for k in keep)))


def color_stats(lab: np.ndarray, hsv: np.ndarray, mask: np.ndarray, prefix: str) -> dict:
    """
    Bölgenin Lab ve HSV ortalama / std'si; ton (H) dairesel ortalama olarak (pembe tonlar 0/360 sınırında).

    Parametreler:
        lab: Gerçek Lab.
        hsv: HSV (H 0-360, S ve V 0-1).
        mask: Bölge.
        prefix: Ad öneki.

    Döndürür:
        Öznitelik sözlüğü (maske küçükse NaN).
    """
    names = [f"{prefix}_{c}_{s}" for c in ("L", "a", "b", "S", "V") for s in ("ort", "std")] + [f"{prefix}_H_ort"]
    if mask.sum() < 10:
        return dict.fromkeys(names, np.nan)
    out = {}
    for c, arr in (("L", lab[..., 0]), ("a", lab[..., 1]), ("b", lab[..., 2]), ("S", hsv[..., 1]), ("V", hsv[..., 2])):
        v = arr[mask]
        out[f"{prefix}_{c}_ort"], out[f"{prefix}_{c}_std"] = float(v.mean()), float(v.std())
    ang = np.deg2rad(hsv[..., 0][mask])
    out[f"{prefix}_H_ort"] = float(np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360)
    return out


def blast_features(rgb: np.ndarray, seg: dict, rbc: float) -> dict:
    """
    Bir hücrenin tüm yüksek çözünürlüklü öznitelikleri.

    Parametreler:
        rgb: Renk normalize RGB bölge (çalışma ölçeğinde).
        seg: segment_box / segment_center çıktısı.
        rbc: Eritrosit çapı (px; uzunluklar d'ye, alanlar d²'ye bölünür).

    Döndürür:
        Öznitelik sözlüğü (yc_ önekli) + meta_ sütunları.
    """
    from src.bio_features import boundary_features

    nucleus, cell, plasma = seg["cekirdek"], seg["hucre"], seg["zemin"]
    cyto = cell & ~nucleus
    lab = lab_true(rgb)
    hsv = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)
    L = lab[..., 0]
    gray = np.clip(L * 2.55, 0, 255).astype(np.uint8)
    d, d2 = rbc, rbc ** 2
    n, c = shape_props(nucleus), shape_props(cell)
    f = {}

    # N/C ve şekil
    f["yc_nc_alan_orani"] = n["alan"] / c["alan"]
    f["yc_nc_cap_orani"] = n["esdeger_cap"] / c["esdeger_cap"]
    f["yc_nc_sitoplazma_alan"] = (c["alan"] - n["alan"]) / d2
    f["yc_nc_sitoplazma_kalinlik"] = (c["esdeger_cap"] - n["esdeger_cap"]) / 2 / d
    f["yc_nc_cekirdek_kaymasi"] = float(np.hypot(*(n["merkez"] - c["merkez"])) / c["esdeger_cap"])
    for key in ("alan", "cevre", "dairesellik", "eksantrisite", "solidity", "girinti_max", "girinti_sayi"):
        scale = d2 if key == "alan" else (d if key == "cevre" else 1.0)
        f[f"yc_sekil_cekirdek_{key}"] = n[key] / scale
    f["yc_sekil_hucre_alan"] = c["alan"] / d2
    f["yc_sekil_hucre_dairesellik"] = c["dairesellik"]
    f["yc_sekil_hucre_eksantrisite"] = c["eksantrisite"]
    f.update({k.replace("sekil_bio_", "yc_sekil_cekirdek_"): v for k, v in boundary_features(nucleus).items()})

    # Renk ve bazofili
    f.update(color_stats(lab, hsv, nucleus, "yc_renk_cekirdek"))
    f.update(color_stats(lab, hsv, cyto, "yc_renk_sitoplazma"))
    has_cyto = cyto.sum() >= BLAST_MIN_CYTO_PX
    nuc_lab = lab[nucleus].mean(axis=0)
    cyto_lab = lab[cyto].mean(axis=0) if has_cyto else np.full(3, np.nan)
    for i, ch in enumerate("Lab"):
        f[f"yc_renk_sit_cek_fark_{ch}"] = float(cyto_lab[i] - nuc_lab[i])
        f[f"yc_renk_sit_zemin_fark_{ch}"] = float(cyto_lab[i] - plasma[i])
        f[f"yc_renk_cek_zemin_fark_{ch}"] = float(nuc_lab[i] - plasma[i])
    f["yc_renk_sit_cek_deltaE"] = float(np.linalg.norm(cyto_lab - nuc_lab))
    # Bazofili: sitoplazma zeminden ne kadar mavi (b* farkı) ve zemin → çekirdek ekseninde nerede (0 = zemin, 1 = çekirdek)
    f["yc_bazofili_mavilik"] = float(plasma[2] - cyto_lab[2])
    f["yc_bazofili_goreli_b"] = float((plasma[2] - cyto_lab[2]) / (plasma[2] - nuc_lab[2] + 1e-6))
    f["yc_bazofili_goreli_L"] = float((plasma[0] - cyto_lab[0]) / (plasma[0] - nuc_lab[0] + 1e-6))
    axis = nuc_lab - plasma
    f["yc_bazofili_eksen_konumu"] = float(np.dot(cyto_lab - plasma, axis) / (np.dot(axis, axis) + 1e-6))

    # Kromatin
    f.update(masked_glcm(L, nucleus, BLAST_GLCM_NUCLEUS_DIST, "yc_kromatin_glcm"))
    for P, R in BLAST_LBP:
        f.update(lbp_stats(gray, nucleus, P, R, "yc_kromatin"))
    f.update(gabor_stats(L, nucleus))
    v = L[nucleus]
    hist = np.histogram(v, bins=32)[0] / len(v)
    nz = hist[hist > 0]
    f["yc_kromatin_L_entropi"] = float(-(nz * np.log2(nz)).sum())
    f["yc_kromatin_L_carpiklik"] = float(((v - v.mean()) ** 3).mean() / (v.std() ** 3 + 1e-6))

    # Nükleol (kenar geçişi 2 px aşındırmayla dışlanır)
    inner = morph(nucleus, cv2.MORPH_ERODE, 2)
    cnt, frac, con, biggest = spots(L, inner, BLAST_NUCLEOLUS_RADIUS, BLAST_NUCLEOLUS_CONTRAST, dark=False,
                                    min_area=BLAST_NUCLEOLUS_MIN_AREA)
    f.update({"yc_nukleol_sayi": cnt, "yc_nukleol_alan_orani": frac, "yc_nukleol_kontrast": con,
              "yc_nukleol_en_buyuk": biggest / d2})

    # Sitoplazma dokusu, granül ve vakuol
    cyto_in = morph(cyto, cv2.MORPH_ERODE, 1) if has_cyto else np.zeros_like(cyto)
    f.update(masked_glcm(L, cyto, BLAST_GLCM_CYTO_DIST, "yc_sitdoku_glcm") if has_cyto else
             {f"yc_sitdoku_glcm_{p}_d{k}": np.nan for k in BLAST_GLCM_CYTO_DIST for p in GLCM_PROPS})
    f.update(lbp_stats(gray, cyto if has_cyto else np.zeros_like(cyto), 8, 1, "yc_sitdoku"))
    for name, radius, dark in (("granul", BLAST_GRANULE_RADIUS, True), ("vakuol", BLAST_VACUOLE_RADIUS, False)):
        if has_cyto and cyto_in.sum() >= 10:
            cnt, frac, con, _ = spots(L, cyto_in, radius, BLAST_SPOT_CONTRAST, dark=dark)
            f[f"yc_sitdoku_{name}_yogunluk"] = cnt / (cyto_in.sum() / d2)   # eritrosit alanı başına leke
            f[f"yc_sitdoku_{name}_alan_orani"] = frac
            f[f"yc_sitdoku_{name}_kontrast"] = con
        else:
            f.update({f"yc_sitdoku_{name}_{s}": np.nan for s in ("yogunluk", "alan_orani", "kontrast")})

    f.update({"meta_cekirdek_px": int(nucleus.sum()), "meta_hucre_px": int(cell.sum()),
              "meta_sitoplazma_px": int(cyto.sum()), "meta_kenarda": seg["kenarda"]})
    return f
