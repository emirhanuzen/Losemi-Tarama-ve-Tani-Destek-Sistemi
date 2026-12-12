"""
Adım 12 — Hasta düzeyinde ALL/AML tanısı.

Klinikte tanı tek hücreden değil, hastanın tüm blastlarından konur. Adım 11'de blast tipi tek hücrede LA-CV 0.643
dengeli doğrulukla ayrılabildi; bu adımda hücre olasılıkları hasta (ve görüntü) düzeyinde birleştirilir.

Değerlendirme: LA TRAIN'in 31 ALL/AML hastasında (blastı olan) hasta gruplu İÇ İÇE çapraz doğrulama. Dış döngü Adım 10'un
5 hasta katı (la_cv_katlari.csv); iç döngü dış eğitim hastalarının kalan 4 katı. Aday × birleştirme seçimi yalnızca iç
döngüde yapılır; ana ölçü dış katların birleşik hasta düzeyi dengeli doğruluğu. LA TEST seçimde kullanılmaz; seçilen
tek yapılandırma için yalnızca bilgi amaçlı raporlanır (üçüncü kullanım).

Hücre düzeyi adaylar (hepsi lojistik regresyon, Adım 11 seçimi):
    a      İki aşama (Adım 11): 7 morfolojik etiket tahmini (birinci aşama sınıf dengeli HGB) → LR
    b      Yalnızca şekil öznitelikleri (yc_sekil_*)
    c      Şekil + sitoplazma öznitelikleri (N/C, sitoplazma rengi, bazofili, sitoplazma dokusu)
    d      İki aşama, birinci aşama iyileştirilmiş: etiket sınıfı dengesi × blast / blast dışı grup dengesi
    e_b    (b) + (d) olasılıkları;  e_c   (c) + (d) olasılıkları

Birinci aşamanın sızıntısız düzeni (iki aşamalı adaylar): her model eğitimden çıkarılan kat kümesi S ile tanımlanır
(|S| = 1 veya 2) ve yalnızca S'deki hastaların blastlarını tahmin eder. Dış kat k: k'nın girdileri S = {k} modelinden,
ikinci aşamanın eğitim girdileri (kat m) S = {k, m} modelinden. İç kat j (dış k içinde): j'nin girdileri S = {k, j},
iç eğitim katı m'nin girdileri S = {k, m} modelinden (bu model iç doğrulama katı j'yi görmüş olabilir; yalnızca iç
seçimi etkileyen, dış değerlendirmeye girmeyen küçük bir yaklaşıklık — tam düzen 10 model daha, ~1 saat ister).

Bölümler (python -m src.patient_level <bölüm> [v1|v2]):
    kural      Ön kayıtlı seçim kuralı (deneylerden ÖNCE; üzerine yazılmaz)
    maske      30 rastgele blastta çekirdek / hücre maskesi kontrol figürü (v1 ve v2; görüntü içerir, git dışı)
    hucre      v2 (düzeltilmiş sitoplazma maskesi) öznitelikleri → data/processed/hasta_tani/
    banka      Birinci aşama model bankası (a, d; S = tek ve çift kat) → katlar dışı etiket olasılıkları
    deney      Adaylar × birleştirmeler: iç içe CV, sabit yapılandırma CV'si, hücre / görüntü / hasta tablosu
    son        Seçilen yapılandırma: bootstrap, blast sayısı eğrisi, LA TEST (3. kullanım), dış tipleme, blast_tipi_v1
    gorseller  outputs/hasta_tani/ figürleri (görüntü içermez)

Lisans belirsiz: LA görüntüsü içeren hiçbir dosya outputs/ altına yazılmaz.
"""

import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    BLAST_LA_NATIVE_RBC_PX,
    BLAST_RBC_PX,
    LEUKEMIAATTRI_ATTRIBUTES,
    LEUKEMIAATTRI_BOOTSTRAP,
    N_JOBS,
    PATIENT_CURVE_N,
    PATIENT_CURVE_REPEATS,
    PATIENT_LOG_CLIP,
    PATIENT_MASK_CHECK_N,
    PATIENT_MODEL_FILE,
    PATIENT_PROCESSED_DIR,
    PATIENT_TARGET,
    PATIENT_THRESHOLD,
    PATIENT_TRIM,
    RANDOM_STATE,
    STAGE_OUTPUT_DIRS,
)
from src.utils import stage_dir

OUT_STAGE = "hasta_tani"
RULE_CSV = "secim_kurali.csv"
VERSIONS = {"v1": "Adım 11 maskesi", "v2": "düzeltilmiş sitoplazma maskesi"}
CANDIDATES = {
    "a": "(a) İki aşama + LR (Adım 11 seçimi)",
    "b": "(b) Yalnız şekil öznitelikleri",
    "c": "(c) Şekil + sitoplazma öznitelikleri",
    "d": "(d) İki aşama, iyileştirilmiş birinci aşama",
    "e_b": "(e) (b) + (d) olasılıkları",
    "e_c": "(e) (c) + (d) olasılıkları",
}
AGGREGATIONS = {
    "ort": "Ortalama olasılık",
    "cogunluk": "Çoğunluk oyu",
    "log": "Log-olasılık toplamı (naive Bayes)",
    "kesik": f"Kesik ortalama (%{PATIENT_TRIM * 100:.0f})",
    "guvenli": "Güvenli hücrelere ağırlıklı ortalama",
    "goruntu": "Görüntü ortalamalarının ortalaması",
}
# Eşitlikte sadelik sırası (ön kayıtlı): girdi sayısı az olan aday, sonra daha basit birleştirme
CANDIDATE_ORDER = ["b", "c", "a", "d", "e_b", "e_c"]
AGG_ORDER = list(AGGREGATIONS)
STAGE1_VARIANTS = {"a": "Adım 11 birinci aşaması (etiket sınıfı dengesi)",
                   "d": "İyileştirilmiş: etiket sınıfı dengesi × blast / blast dışı grup dengesi"}
PROGRESS_EVERY = 100


def out_dir() -> Path:
    """outputs/hasta_tani/ klasörünü döndürür (yoksa oluşturur)."""
    return stage_dir(OUT_STAGE)


def proc_dir() -> Path:
    """data/processed/hasta_tani/ klasörünü döndürür (yoksa oluşturur; git dışı)."""
    PATIENT_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    return PATIENT_PROCESSED_DIR


def save_csv(df: pd.DataFrame, name: str, processed: bool = False) -> Path:
    """
    Tabloyu outputs/hasta_tani/ (ya da git dışı data/processed/hasta_tani/) altına yazar.

    Parametreler:
        df: Tablo.
        name: Dosya adı.
        processed: True ise data/processed/hasta_tani/.

    Döndürür:
        Dosya yolu.
    """
    path = (proc_dir() if processed else out_dir()) / name
    df.to_csv(path, index=False, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1) Sitoplazma maskesi: gözle kontrol (v1 / v2) ve v2 öznitelikleri
# ---------------------------------------------------------------------------

def mask_sample() -> pd.DataFrame:
    """
    Maske kontrolü için sabit örneklem: LA TRAIN'den 15 lenfoblast (ALL) + 15 miyeloblast (AML), RANDOM_STATE + 12
    tohumuyla (v1 ve v2 figürleri aynı hücreleri gösterir).

    Döndürür:
        Kutu tablosu (id, kutu_id, x, y, w, h, hucre_tipi, hasta).
    """
    from src.leukemiaattri import load_annotations

    _, boxes = load_annotations()
    boxes = boxes[(boxes["bolum"] == "train") & boxes["etiket"].isin(["ALL", "AML"])]
    rng = np.random.default_rng(RANDOM_STATE + 12)
    half = PATIENT_MASK_CHECK_N // 2
    parts = []
    for lab in ("ALL", "AML"):
        sub = boxes[boxes["etiket"] == lab]
        parts.append(sub.iloc[np.sort(rng.choice(len(sub), half, replace=False))])
    return pd.concat(parts, ignore_index=True)


def segment_rows(sample: pd.DataFrame, version: str) -> list[dict]:
    """
    Örneklemdeki kutuların bölgesi, maskeleri ve sitoplazma ölçüleri (kontrol figürü için).

    Parametreler:
        sample: mask_sample çıktısı.
        version: "v1" (Adım 11) veya "v2" (düzeltilmiş).

    Döndürür:
        Satırlar: bolge, seg, kutu, N/C, sitoplazma alanı (d²).
    """
    from src.blast_features import segment_box
    from src.blast_type import box_region, normalized_corrected

    rows = []
    for r in sample.itertuples(index=False):
        rgb = normalized_corrected(r.id)
        region, box, _ = box_region(rgb, (r.x, r.y, r.w, r.h))
        seg = segment_box(region, box, BLAST_LA_NATIVE_RBC_PX, version=version)
        row = {"kutu_id": r.kutu_id, "hucre_tipi": r.hucre_tipi, "bolge": region, "seg": seg, "kutu": box}
        if seg is not None:
            n, c = seg["cekirdek"].sum(), seg["hucre"].sum()
            row.update({"nc": n / c, "sit_alan": (c - n) / BLAST_LA_NATIVE_RBC_PX ** 2})
        rows.append(row)
    return rows


def run_mask_check() -> None:
    """
    30 blastın v1 ve v2 maskeleri (çekirdek yeşil, hücre sarı) → data/processed/hasta_tani/maske_kontrol_<sürüm>.png
    (görüntü içerir, git dışı) ve sayısal karşılaştırma outputs/hasta_tani/maske_kontrol_olculer.csv (görüntü yok).
    Hata sınıflaması gözle yapılır ve maske_denetimi.csv'ye elle yazılır.
    """
    import matplotlib.pyplot as plt

    sample = mask_sample()
    table = sample[["kutu_id", "hucre_tipi", "hasta"]].copy()
    table.insert(0, "no", np.arange(1, len(sample) + 1))
    for version in VERSIONS:
        rows = segment_rows(sample, version)
        fig, axes = plt.subplots(5, 6, figsize=(13, 11.5))
        for i, (ax, row) in enumerate(zip(axes.ravel(), rows)):
            ax.axis("off")
            ax.imshow(row["bolge"])
            if row["seg"] is None:
                ax.set_title(f"{i + 1}: çekirdek yok", fontsize=7)
                continue
            ax.contour(row["seg"]["hucre"], levels=[0.5], colors="yellow", linewidths=0.9)
            ax.contour(row["seg"]["cekirdek"], levels=[0.5], colors="lime", linewidths=0.9)
            x0, y0, x1, y1 = row["kutu"]
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=0.4, ls="--"))
            ax.set_title(f"{i + 1}: {row['hucre_tipi'][:5]}  N/C {row['nc']:.2f}  sit {row['sit_alan']:.2f}", fontsize=7,
                         loc="left")
        fig.suptitle(f"Maske kontrolü {version} ({VERSIONS[version]}): çekirdek (yeşil), hücre (sarı); sit = sitoplazma "
                     "alanı / d²", fontsize=10)
        fig.tight_layout()
        path = proc_dir() / f"maske_kontrol_{version}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(f"Kaydedildi: {path}", flush=True)
        table[f"nc_{version}"] = [r.get("nc", np.nan) for r in rows]
        table[f"sitoplazma_alan_{version}"] = [r.get("sit_alan", np.nan) for r in rows]
    save_csv(table, "maske_kontrol_olculer.csv")
    print(table.round(3).to_string(index=False))


def cells_csv(version: str) -> Path:
    """
    Sürümün yüksek çözünürlüklü öznitelik tablosu (v1: Adım 11 tablosu, v2: Adım 12 düzeltilmiş maske).

    Parametreler:
        version: "v1" veya "v2".

    Döndürür:
        CSV yolu.
    """
    from src.blast_type import CELLS_CSV
    from src.blast_type import proc_dir as blast_proc_dir

    return blast_proc_dir() / CELLS_CSV if version == "v1" else proc_dir() / "la_blast_hucre_v2.csv"


def run_cells_v2() -> pd.DataFrame:
    """
    Tüm LA kutularının v2 (düzeltilmiş sitoplazma maskesi) öznitelikleri → data/processed/hasta_tani/
    la_blast_hucre_v2.csv (varsa okunur). Çekirdek maskesi değişmediği için hücre kümesi v1 ile aynıdır.

    Döndürür:
        kutu_id + yc_ öznitelikleri + meta sütunları.
    """
    from functools import partial

    from src.blast_type import rows_chunk
    from src.leukemiaattri import load_annotations, run_parallel

    path = cells_csv("v2")
    if path.exists():
        return pd.read_csv(path)
    start = time.time()
    _, boxes = load_annotations()
    items = [(i, g[["kutu_id", "x", "y", "w", "h"]]) for i, g in boxes.groupby("id", sort=True)]
    print(f"v2 öznitelikleri: {len(boxes)} kutu, {len(items)} görüntü, n_jobs={N_JOBS}", flush=True)
    cells = pd.DataFrame(run_parallel(partial(rows_chunk, version="v2"), items, "hücre v2"))
    cells.to_csv(path, index=False, encoding="utf-8")
    v1 = pd.read_csv(cells_csv("v1"), usecols=["kutu_id", "meta_yc_cekirdek_yok"])
    same = set(v1.loc[~v1["meta_yc_cekirdek_yok"].astype(bool), "kutu_id"]) == \
        set(cells.loc[~cells["meta_yc_cekirdek_yok"].astype(bool), "kutu_id"])
    print(f"Süre {(time.time() - start) / 60:.1f} dk; hücre kümesi v1 ile aynı: {same}", flush=True)
    return cells


# ---------------------------------------------------------------------------
# 2) Veri, öznitelik kümeleri
# ---------------------------------------------------------------------------

def load_version(version: str) -> pd.DataFrame:
    """
    Sürümün LA hücre tablosu (blast_type.load_data; etiketler, 7 uzman etiketi, hasta katları).

    Parametreler:
        version: "v1" veya "v2".

    Döndürür:
        Hücre tablosu.
    """
    from src.blast_type import load_data

    return load_data(cells_csv(version))


def column_sets(cells: pd.DataFrame) -> dict[str, list[str]]:
    """
    Aday öznitelik kümeleri.

    Parametreler:
        cells: load_version çıktısı.

    Döndürür:
        {"yuksek": 114 yc_ özniteliği (birinci aşama girdisi), "sekil": yc_sekil_* (14),
         "sitoplazma": N/C, bazofili, sitoplazma rengi ve farkları, sitoplazma dokusu (45)}.
    """
    yc = [c for c in cells.columns if c.startswith("yc_")]
    group = lambda c: c.split("_")[1]  # noqa: E731
    cyto = [c for c in yc if group(c) in ("nc", "bazofili", "sitdoku")
            or c.startswith(("yc_renk_sitoplazma_", "yc_renk_sit_"))]
    return {"yuksek": yc, "sekil": [c for c in yc if group(c) == "sekil"], "sitoplazma": cyto}


def candidate_inputs(candidate: str, sets: dict) -> tuple[list[str], str | None]:
    """
    Adayın doğrudan öznitelikleri ve kullandığı birinci aşama türü.

    Parametreler:
        candidate: CANDIDATES anahtarı.
        sets: column_sets çıktısı.

    Döndürür:
        (öznitelik sütunları, birinci aşama türü "a" / "d" ya da None).
    """
    shape, cyto = sets["sekil"], sets["sekil"] + sets["sitoplazma"]
    return {"a": ([], "a"), "b": (shape, None), "c": (cyto, None), "d": ([], "d"),
            "e_b": (shape, "d"), "e_c": (cyto, "d")}[candidate]


# ---------------------------------------------------------------------------
# 3) Ön kayıtlı seçim kuralı
# ---------------------------------------------------------------------------

def write_rule() -> None:
    """
    Seçim kuralını outputs/hasta_tani/secim_kurali.csv'ye yazar. Kural zaten varsa ya da deney çıktısı varsa yazmaz
    (sonuçlara bakıldıktan sonra kural değiştirilemesin).
    """
    path = out_dir() / RULE_CSV
    if path.exists() or any(out_dir().glob("ic_ice_*.csv")):
        print(f"Kural zaten yazılmış ya da deney başlamış; değiştirilmedi: {path}")
        return
    rows = [
        {"madde": "ana ölçü", "tanim": "LA TRAIN 31 ALL/AML hastasında hasta düzeyi dengeli doğruluk, İÇ İÇE CV: dış "
         "döngü Adım 10 la_cv_katlari.csv 5 hasta katı; iç döngü dış eğitim hastalarının kalan 4 katı. Dış katların "
         "hasta tanıları birleştirilerek tek değer (31 hasta)."},
        {"madde": "adaylar", "tanim": "hücre düzeyi: a (iki aşama, Adım 11 birinci aşaması), b (yc_sekil_*, 14), c (şekil + "
         "sitoplazma, 59), d (iki aşama, birinci aşama etiket sınıfı × blast/blast dışı grup dengeli), e_b (b + d "
         "olasılıkları), e_c (c + d olasılıkları); ikinci aşama / sınıflandırıcı hepsinde lojistik regresyon (C = 1, "
         "sınıf dengeli; Adım 11 seçimi)"},
        {"madde": "birleştirmeler", "tanim": "ort (ortalama P(ALL)), cogunluk (P > 0.5 oranı), log (ortalama logit, "
         f"[{PATIENT_LOG_CLIP}, {1 - PATIENT_LOG_CLIP}] kırpma), kesik (%{PATIENT_TRIM * 100:.0f} kesik ortalama), guvenli "
         "(|P − 0.5| ağırlıklı ortalama), goruntu (görüntü ortalamalarının ortalaması); karar eşiği sabit 0.5 "
         "(log için 0), eşik ayarı yok"},
        {"madde": "iç seçim", "tanim": "her dış katta, 6 aday × 6 birleştirme içinden iç katların birleşik hasta düzeyi "
         "dengeli doğruluğu en yüksek olan; fark < 0.001 ise hasta düzeyi AUC (birleştirilmiş skor) yüksek olan; o da "
         "eşitse sadelik: aday b < c < a < d < e_b < e_c, birleştirme ort < cogunluk < log < kesik < guvenli < goruntu"},
        {"madde": "seçilen yapılandırma", "tanim": "aynı kural 31 hastanın 5 katlı CV'sine (sabit yapılandırma) uygulanır; "
         "iç içe CV değeri bu seçim sürecinin tarafsız tahminidir"},
        {"madde": "öznitelik sürümü", "tanim": "ana analiz v2 (gözle kontrol edilip düzeltilmiş sitoplazma maskesi). "
         "Düzeltme 30 blastlık maske kontrolüne göre ve hiçbir CV sonucuna bakılmadan belirlendi; v1 (Adım 11 "
         "maskesi) yalnızca düzeltmenin etkisini göstermek için aynı düzenle raporlanır, seçimde kullanılmaz"},
        {"madde": "güven aralığı", "tanim": f"hasta bootstrap %95 (yüzdelik), {LEUKEMIAATTRI_BOOTSTRAP} tekrar, hastalar "
         "tanı içinde yerine koyarak çekilir"},
        {"madde": "hedef", "tanim": f"iç içe CV hasta düzeyi dengeli doğruluk ≥ {PATIENT_TARGET}; sağlanıp sağlanmadığı "
         "raporlanır, seçimi değiştirmez"},
        {"madde": "LA TEST", "tanim": "seçimde KULLANILMAZ. Adım 10 (v4) ve Adım 11'de iki kez kullanıldı; seçilen tek "
         "yapılandırma için yalnızca bilgi amaçlı, bir kez (üçüncü kullanım) raporlanır"},
        {"madde": "kayıt", "tanim": f"seçilen yapılandırma LA TRAIN'in tamamıyla eğitilip models/{PATIENT_MODEL_FILE} "
         "olarak kaydedilir (varsayılan model DEĞİL, arayüze eklenmez)"},
        {"madde": "kayıt zamanı", "tanim": time.strftime("%Y-%m-%d %H:%M:%S")},
    ]
    save_csv(pd.DataFrame(rows), RULE_CSV)
    print(f"Kural yazıldı: {path}")


# ---------------------------------------------------------------------------
# 4) Birinci aşama model bankası
# ---------------------------------------------------------------------------

def stage1_weights(cells: pd.DataFrame, labels: np.ndarray, variant: str) -> np.ndarray | None:
    """
    Birinci aşama örnek ağırlıkları.
    a: None (model class_weight="balanced"; Adım 11 ile aynı).
    d: etiket sınıfı dengesi × grup dengesi; grup = blast (lenfoblast, miyeloblast) / blast dışı. Adım 11'de etiket
       modelleri blast dışı hücrelerce baskın eğitiliyordu (5756 etiketli hücrenin ~%57'si blast), oysa test zamanında
       yalnızca blastlara uygulanıyor ve blastlardaki etiket tahmini zayıftı (ör. kromatin dengeli doğruluğu tüm
       hücrelerde 0.72, blastlarda 0.49). Grup dengesiyle iki grubun toplam ağırlığı eşitlenir; grup içinde de etiket
       sınıfları dengelenir, böylece blastlar içindeki az görülen etiket değerleri de ağırlık kazanır.

    Parametreler:
        cells: Eğitim hücreleri (hucre_tipi).
        labels: Etiket değerleri.
        variant: "a" veya "d".

    Döndürür:
        Ağırlık dizisi ya da None.
    """
    if variant == "a":
        return None
    blast = cells["hucre_tipi"].isin(["lymphoblast", "myeloblast"]).to_numpy()
    w = np.zeros(len(labels))
    for g in (True, False):
        m = blast == g
        if not m.any():
            continue
        vals, counts = np.unique(labels[m], return_counts=True)
        per = {v: m.sum() / (len(vals) * c) for v, c in zip(vals, counts)}
        w[m] = [per[v] for v in labels[m]]
        w[m] *= 0.5 * len(labels) / w[m].sum()
    return w


def stage1_model(variant: str):
    """
    Birinci aşama etiket modeli: HGB (Adım 11 parametreleri). a: class_weight="balanced"; d: ağırlıklar
    stage1_weights'ten (class_weight yok).

    Parametreler:
        variant: "a" veya "d".

    Döndürür:
        Eğitilmemiş HGB.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    from src.config import BLAST_HGB_PARAMS

    return HistGradientBoostingClassifier(**BLAST_HGB_PARAMS, class_weight="balanced" if variant == "a" else None,
                                          random_state=RANDOM_STATE)


def attr_proba_columns(model, X: np.ndarray, attr: str) -> np.ndarray:
    """
    Bir etiket modelinin ATTR_PROB_COLS düzenindeki olasılıkları (cell_size: P(0), P(2); diğerleri: P(1)).

    Parametreler:
        model: Eğitilmiş etiket modeli.
        X: Girdi.
        attr: Etiket adı.

    Döndürür:
        (n, 2) ya da (n, 1) dizi.
    """
    p = model.predict_proba(X)
    cls = list(model.classes_)
    keys = (0, 2) if attr == "cell_size" else (1,)
    return np.column_stack([p[:, cls.index(k)] if k in cls else np.zeros(len(X)) for k in keys])


def bank_job(key: tuple, attr: str, variant: str, train: pd.DataFrame, cols: list[str], targets: pd.DataFrame,
             eval_cells: pd.DataFrame | None) -> dict:
    """
    Bir (dışlanan kat kümesi, etiket) işi: etiket modelini kat kümesi dışındaki hücrelerle eğitir, kümedeki blastları
    (ve tek katlı kümede değerlendirme için tüm etiketli hücreleri) tahmin eder. Paralel işçide 3 iş parçacığıyla.

    Parametreler:
        key: Dışlanan katlar (ör. (0,) ya da (0, 3); () = tüm LA TRAIN).
        attr: Etiket adı.
        variant: "a" veya "d".
        train: Eğitim hücreleri (yalnızca bu etiketi olanlar).
        cols: Girdi öznitelikleri.
        targets: Tahmin edilecek blastlar (kutu_id + cols).
        eval_cells: Tek katlı kümede o katın etiketli hücreleri (değerlendirme) ya da None.

    Döndürür:
        {"key", "attr", "proba" (blast sayısı × 1-2), "eval" (satırlar)}.
    """
    from threadpoolctl import threadpool_limits

    with threadpool_limits(max(1, (os.cpu_count() or 4) // N_JOBS)):
        y = train[attr].astype(int).to_numpy()
        model = stage1_model(variant).fit(train[cols].to_numpy(np.float64), y,
                                          sample_weight=stage1_weights(train, y, variant))
        out = {"key": key, "attr": attr, "proba": attr_proba_columns(model, targets[cols].to_numpy(np.float64), attr),
               "eval": [], "model": model if key == () else None}
        if eval_cells is not None:
            out["eval"] = attr_eval_rows(model, eval_cells, cols, attr, key[0])
    return out


def attr_eval_rows(model, cells: pd.DataFrame, cols: list[str], attr: str, fold: int) -> list[dict]:
    """
    Etiket modelinin doğrulama katındaki başarısı: tüm etiketli hücrelerde ve yalnızca blastlarda dengeli doğruluk,
    doğruluk ve çoğunluk sınıfı payı (dengesizliğin ölçüsü).

    Parametreler:
        model: Etiket modeli.
        cells: Doğrulama katının o etiketi olan hücreleri.
        cols: Girdi öznitelikleri.
        attr: Etiket.
        fold: Kat.

    Döndürür:
        Satırlar.
    """
    from sklearn.metrics import balanced_accuracy_score

    rows = []
    blast = cells["hucre_tipi"].isin(["lymphoblast", "myeloblast"])
    for subset, sub in (("tum_hucreler", cells), ("blastlar", cells[blast])):
        if sub.empty:
            continue
        y = sub[attr].astype(int).to_numpy()
        pred = model.predict(sub[cols].to_numpy(np.float64))
        rows.append({"kat": fold, "etiket": attr, "kume": subset, "n": len(y),
                     "dengeli_dogruluk": balanced_accuracy_score(y, pred) if len(set(y)) > 1 else np.nan,
                     "dogruluk": float((pred == y).mean()), "cogunluk_payi": float(pd.Series(y).value_counts(normalize=True).iat[0])})
    return rows


def bank_keys(folds: list[int], full: bool = False) -> list[tuple]:
    """
    Dışlanan kat kümeleri: tek katlar ve kat çiftleri (iç içe CV); full ise yalnızca () (tüm TRAIN, son model).

    Parametreler:
        folds: Kat numaraları.
        full: Son model kümesi mi.

    Döndürür:
        Anahtar listesi.
    """
    if full:
        return [()]
    return [(k,) for k in folds] + list(itertools.combinations(folds, 2))


def bank_path(version: str, variant: str) -> Path:
    """Birinci aşama bankası CSV yolu (data/processed/hasta_tani/banka_<sürüm>_<tür>.csv)."""
    return proc_dir() / f"banka_{version}_{variant}.csv"


def run_bank(version: str = "v2", variants: str = "a,d") -> None:
    """
    Birinci aşama bankası: her tür (a, d) ve her dışlanan kat kümesi (5 tek + 10 çift) için 7 etiket modeli; kümedeki
    katların blastlarının olasılıkları banka_<sürüm>_<tür>.csv'ye (anahtar, kutu_id, 8 olasılık) yazılır. Tek katlı
    kümelerde etiket tahmin başarısı etiket_tahmini_<sürüm>_<tür>.csv'ye. Her küme bitince CSV güncellenir; yarıda
    kalırsa tamamlanan kümeler atlanır.

    Parametreler:
        version: Öznitelik sürümü.
        variants: Virgülle türler.
    """
    from joblib import Parallel, delayed

    from src.blast_type import ATTR_PROB_COLS, blasts_of

    cells = load_version(version)
    sets = column_sets(cells)
    cols = sets["yuksek"]
    train = cells[cells["la_bolum"] == "train"]
    blasts = blasts_of(cells, "train")
    folds = sorted(blasts["kat"].unique())
    for variant in variants.split(","):
        path, eval_path = bank_path(version, variant), out_dir() / f"etiket_tahmini_{version}_{variant}.csv"
        done = pd.read_csv(path) if path.exists() else pd.DataFrame()
        evals = pd.read_csv(eval_path).to_dict("records") if eval_path.exists() and not done.empty else []
        todo = [k for k in bank_keys(folds) if done.empty or "-".join(map(str, k)) not in set(done["anahtar"].astype(str))]
        print(f"[banka {version}/{variant}] {len(todo)} küme × 7 etiket, n_jobs={N_JOBS}", flush=True)
        t0 = time.time()
        jobs = []
        for key in todo:
            tr = train[~train["kat"].isin(key)]
            tg = blasts[blasts["kat"].isin(key)]
            ev = train[train["kat"] == key[0]] if len(key) == 1 else None
            for a in LEUKEMIAATTRI_ATTRIBUTES:
                need = [*cols, a, "hucre_tipi"]
                jobs.append((key, a, tr.loc[tr[a].notna(), need], tg,
                             None if ev is None else ev.loc[ev[a].notna(), need]))
        parts = {}
        with Parallel(n_jobs=N_JOBS, return_as="generator") as par:
            for res in par(delayed(bank_job)(key, a, variant, tr, cols, tg[["kutu_id"] + cols], ev)
                           for key, a, tr, tg, ev in jobs):
                parts.setdefault(res["key"], {})[res["attr"]] = res["proba"]
                evals += res["eval"]
                if len(parts[res["key"]]) == len(LEUKEMIAATTRI_ATTRIBUTES):
                    key = res["key"]
                    tg = blasts[blasts["kat"].isin(key)]
                    proba = np.hstack([parts[key][a] for a in LEUKEMIAATTRI_ATTRIBUTES])
                    block = pd.DataFrame(proba, columns=ATTR_PROB_COLS).assign(
                        anahtar="-".join(map(str, key)), kutu_id=tg["kutu_id"].to_numpy())
                    done = pd.concat([done, block], ignore_index=True)
                    done.to_csv(path, index=False, encoding="utf-8")
                    if evals:
                        save_csv(pd.DataFrame(evals), eval_path.name)
                    n_done = done["anahtar"].nunique()
                    print(f"  [banka {version}/{variant}] küme {key} bitti ({n_done}/15; {(time.time() - t0) / 60:.1f} dk)",
                          flush=True)
        if evals:
            ev = pd.DataFrame(evals).groupby(["etiket", "kume"]).agg(
                n=("n", "sum"), dengeli_dogruluk=("dengeli_dogruluk", "mean"), dengeli_std=("dengeli_dogruluk", "std"),
                dogruluk=("dogruluk", "mean"), cogunluk_payi=("cogunluk_payi", "mean")).reset_index()
            print(ev.round(3).to_string(index=False), flush=True)


def bank_lookup(version: str, variant: str) -> dict[str, pd.DataFrame]:
    """
    Bankayı anahtar → (kutu_id dizinli olasılık tablosu) sözlüğü olarak okur.

    Parametreler:
        version: Sürüm.
        variant: Tür.

    Döndürür:
        {"0": tablo, "0-3": tablo, ...}.
    """
    from src.blast_type import ATTR_PROB_COLS

    bank = pd.read_csv(bank_path(version, variant), dtype={"anahtar": str})
    return {k: g.set_index("kutu_id")[ATTR_PROB_COLS] for k, g in bank.groupby("anahtar")}


def stage1_inputs(bank: dict, blasts: pd.DataFrame, outer: int | None) -> np.ndarray:
    """
    Blastların sızıntısız birinci aşama olasılıkları: kat m'deki blast, {dış kat} ∪ {m} kümesini dışlayan modelden
    (dış katın kendisi için {k}; outer None ise son model düzeni: {m}).

    Parametreler:
        bank: bank_lookup çıktısı.
        blasts: Blast tablosu (kat, kutu_id).
        outer: Dış kat ya da None.

    Döndürür:
        (blast sayısı, 8) dizi.
    """
    out = np.zeros((len(blasts), 8))
    for m in blasts["kat"].unique():
        key = "-".join(map(str, sorted({m} | ({outer} if outer is not None else set()))))
        idx = np.flatnonzero(blasts["kat"].to_numpy() == m)
        out[idx] = bank[key].loc[blasts["kutu_id"].iloc[idx]].to_numpy()
    return out


# ---------------------------------------------------------------------------
# 5) Hücre olasılıkları ve birleştirme
# ---------------------------------------------------------------------------

def design(candidate: str, blasts: pd.DataFrame, sets: dict, banks: dict, outer: int | None) -> np.ndarray:
    """
    Adayın girdi matrisi: doğrudan öznitelikler + (iki aşamalıysa) sızıntısız birinci aşama olasılıkları.

    Parametreler:
        candidate: Aday.
        blasts: Blast tablosu.
        sets: column_sets çıktısı.
        banks: {"a": bank_lookup, "d": bank_lookup}.
        outer: Dış kat (stage1_inputs) ya da None.

    Döndürür:
        Girdi matrisi.
    """
    cols, variant = candidate_inputs(candidate, sets)
    parts = [blasts[cols].to_numpy(np.float64)] if cols else []
    if variant:
        parts.append(stage1_inputs(banks[variant], blasts, outer))
    return np.hstack(parts)


def fit_predict(candidate: str, train: pd.DataFrame, test: pd.DataFrame, sets: dict, banks: dict, outer: int | None) -> np.ndarray:
    """
    Adayın ikinci aşamasını (lojistik regresyon) eğitip test blastlarının P(ALL) olasılığını döndürür.

    Parametreler:
        candidate: Aday.
        train: Eğitim blastları (y).
        test: Test blastları.
        sets: Öznitelik kümeleri.
        banks: Birinci aşama bankaları.
        outer: Dış kat (birinci aşama anahtarı için).

    Döndürür:
        P(ALL) dizisi.
    """
    from src.blast_type import make_classifier

    model = make_classifier("lr").fit(design(candidate, train, sets, banks, outer), train["y"].to_numpy())
    return model.predict_proba(design(candidate, test, sets, banks, outer))[:, list(model.classes_).index(1)]


def aggregate(p: np.ndarray, method: str, images: np.ndarray | None = None) -> float:
    """
    Bir hastanın (ya da görüntünün) hücre P(ALL) olasılıklarını tek skora birleştirir; karar skor > 0.5 → ALL.

    Parametreler:
        p: Hücre olasılıkları.
        method: AGGREGATIONS anahtarı.
        images: Hücrelerin görüntü kimlikleri ("goruntu" için).

    Döndürür:
        [0, 1] skor.
    """
    from scipy.stats import trim_mean

    if method == "ort":
        return float(p.mean())
    if method == "cogunluk":
        # Eşit oyda ortalama olasılık karar verir (çok küçük bir pay; oy oranı sıralamayı belirler)
        return float((p > PATIENT_THRESHOLD).mean() + 1e-6 * (p.mean() - 0.5))
    if method == "log":
        q = np.clip(p, PATIENT_LOG_CLIP, 1 - PATIENT_LOG_CLIP)
        return float(1 / (1 + np.exp(-np.mean(np.log(q / (1 - q))))))
    if method == "kesik":
        return float(trim_mean(p, PATIENT_TRIM))
    if method == "guvenli":
        w = np.abs(p - 0.5)
        return float((w * p).sum() / w.sum()) if w.sum() > 0 else 0.5
    if method == "goruntu":
        return float(pd.Series(p).groupby(np.asarray(images)).mean().mean())
    raise ValueError(method)


def unit_scores(df: pd.DataFrame, p: np.ndarray, method: str, unit: str = "hasta") -> pd.DataFrame:
    """
    Hasta (ya da görüntü) düzeyi skor ve tanı.

    Parametreler:
        df: Blast tablosu (hasta, id, y).
        p: Hücre P(ALL).
        method: Birleştirme.
        unit: "hasta" veya "id" (görüntü; görüntüde "goruntu" yöntemi ortalamaya eşittir).

    Döndürür:
        unit, y, n_blast, skor, tahmin tablosu.
    """
    d = pd.DataFrame({"u": df[unit].to_numpy(), "y": df["y"].to_numpy(), "img": df["id"].to_numpy(), "p": p})
    rows = []
    for u, g in d.groupby("u", sort=True):
        m = "ort" if (method == "goruntu" and unit == "id") else method
        rows.append({unit: u, "y": int(g["y"].iat[0]), "n_blast": len(g),
                     "skor": aggregate(g["p"].to_numpy(), m, g["img"].to_numpy())})
    out = pd.DataFrame(rows)
    out["tahmin"] = (out["skor"] > PATIENT_THRESHOLD).astype(int)
    return out


def balanced(y: np.ndarray, pred: np.ndarray) -> float:
    """İki sınıf dengeli doğruluk (bir sınıf yoksa olanın duyarlılığı)."""
    recalls = [float((pred[y == c] == c).mean()) for c in (0, 1) if (y == c).any()]
    return float(np.mean(recalls))


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """ROC AUC (iki sınıf yoksa NaN)."""
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, score)) if len(set(y)) == 2 else np.nan


# ---------------------------------------------------------------------------
# 6) Deneyler: iç içe CV ve sabit yapılandırma CV'si
# ---------------------------------------------------------------------------

def select(table: pd.DataFrame) -> pd.Series:
    """
    Ön kayıtlı seçim: hasta dengeli doğruluğu en yüksek; fark < 0.001 ise hasta AUC; sonra sadelik sırası.

    Parametreler:
        table: aday, birlestirme, hasta_dengeli, hasta_auc sütunlu tablo.

    Döndürür:
        Seçilen satır.
    """
    t = table.assign(o1=table["aday"].map(CANDIDATE_ORDER.index), o2=table["birlestirme"].map(AGG_ORDER.index))
    top = t[t["hasta_dengeli"] >= t["hasta_dengeli"].max() - 0.001]
    top = top[top["hasta_auc"].fillna(-1) >= top["hasta_auc"].fillna(-1).max() - 0.001]
    return top.sort_values(["o1", "o2"]).iloc[0]


def combo_metrics(df: pd.DataFrame, p: np.ndarray, method: str) -> dict:
    """
    Bir aday × birleştirmenin hasta düzeyi dengeli doğruluğu ve AUC'si.

    Parametreler:
        df: Blastlar.
        p: P(ALL).
        method: Birleştirme.

    Döndürür:
        {"hasta_dengeli", "hasta_auc"}.
    """
    u = unit_scores(df, p, method)
    return {"hasta_dengeli": balanced(u["y"].to_numpy(), u["tahmin"].to_numpy()),
            "hasta_auc": auc(u["y"].to_numpy(), u["skor"].to_numpy())}


def run_experiments(version: str = "v2") -> None:
    """
    Sürüm için tüm deneyler (LA TRAIN, 31 hasta):
    1) İç içe CV: her dış katta 6 aday × 6 birleştirme iç katlarda değerlendirilir, ön kayıtlı kuralla biri seçilir,
       dış eğitimle yeniden eğitilip dış katın hastaları tanılanır → ic_ice_<sürüm>_katlar.csv, ic_ice_<sürüm>_hasta.csv.
    2) Sabit yapılandırma CV'si: her aday için dış katların katlar dışı hücre olasılıkları (data/processed/hasta_tani/
       cv_olasilik_<sürüm>.csv); bunlardan aday × birleştirme tablosu sonuc_tablosu_<sürüm>.csv (hücre, görüntü ve
       hasta düzeyi, hasta bootstrap güven aralığıyla).

    Parametreler:
        version: "v1" veya "v2".
    """
    from src.blast_type import blasts_of

    if not (out_dir() / RULE_CSV).exists():
        raise RuntimeError("Önce ön kayıtlı kuralı yazın: python -m src.patient_level kural")
    t0 = time.time()
    cells = load_version(version)
    sets = column_sets(cells)
    blasts = blasts_of(cells, "train")
    if (blasts["kat"] < 0).any() or (cells.loc[cells["la_bolum"] == "test", "kat"] != -1).any():
        raise AssertionError("LA TEST hastası CV katlarında")
    banks = {v: bank_lookup(version, v) for v in STAGE1_VARIANTS}
    folds = sorted(blasts["kat"].unique())
    print(f"[{version}] {len(blasts)} blast, {blasts['hasta'].nunique()} hasta; şekil {len(sets['sekil'])}, "
          f"sitoplazma {len(sets['sitoplazma'])} öznitelik", flush=True)

    # Dış katların katlar dışı olasılıkları (her aday) + iç içe seçim
    oof = {c: np.zeros(len(blasts)) for c in CANDIDATES}
    fold_rows, nested_units, inner_tables = [], [], []
    for k in folds:
        outer_tr, outer_va = blasts[blasts["kat"] != k], blasts[blasts["kat"] == k]
        va_idx = np.flatnonzero(blasts["kat"].to_numpy() == k)
        inner_p = {c: np.zeros(len(outer_tr)) for c in CANDIDATES}
        for j in [f for f in folds if f != k]:
            itr, iva = outer_tr[outer_tr["kat"] != j], outer_tr[outer_tr["kat"] == j]
            iva_idx = np.flatnonzero(outer_tr["kat"].to_numpy() == j)
            for c in CANDIDATES:
                inner_p[c][iva_idx] = fit_predict(c, itr, iva, sets, banks, k)
        inner = pd.DataFrame([{"dis_kat": k, "aday": c, "birlestirme": m, **combo_metrics(outer_tr, inner_p[c], m)}
                              for c in CANDIDATES for m in AGGREGATIONS])
        inner_tables.append(inner)
        best = select(inner)
        for c in CANDIDATES:
            oof[c][va_idx] = fit_predict(c, outer_tr, outer_va, sets, banks, k)
        u = unit_scores(outer_va, oof[best["aday"]][va_idx], best["birlestirme"]).assign(
            dis_kat=k, aday=best["aday"], birlestirme=best["birlestirme"])
        nested_units.append(u)
        fold_rows.append({"dis_kat": k, "secilen_aday": best["aday"], "secilen_birlestirme": best["birlestirme"],
                          "ic_hasta_dengeli": best["hasta_dengeli"], "ic_hasta_auc": best["hasta_auc"],
                          "dis_hasta_n": len(u), "dis_hasta_dogru": int((u["y"] == u["tahmin"]).sum())})
        print(f"  [{version} dış kat {k}] iç seçim {best['aday']} × {best['birlestirme']} (iç {best['hasta_dengeli']:.3f}); "
              f"dış {fold_rows[-1]['dis_hasta_dogru']}/{len(u)} ({(time.time() - t0) / 60:.1f} dk)", flush=True)
        save_csv(pd.DataFrame(fold_rows), f"ic_ice_{version}_katlar.csv")
    save_csv(pd.concat(inner_tables), f"ic_ice_{version}_ic_tablolar.csv")
    nested = pd.concat(nested_units, ignore_index=True)
    save_csv(nested, f"ic_ice_{version}_hasta.csv")
    ci = bootstrap_units(nested)
    save_csv(pd.DataFrame([{"surum": version, "olcu": "ic_ice_hasta_dengeli", **ci,
                            "hasta_dogru": int((nested["y"] == nested["tahmin"]).sum()), "hasta_n": len(nested),
                            "hedef": PATIENT_TARGET, "hedef_saglandi": ci["deger"] >= PATIENT_TARGET}]),
             f"ic_ice_{version}_sonuc.csv")
    print(f"[{version}] İÇ İÇE CV hasta dengeli doğruluk {ci['deger']:.3f} [{ci['alt']:.3f}, {ci['ust']:.3f}]", flush=True)

    prob = blasts[["kutu_id", "hasta", "id", "tani", "y", "kat"]].copy()
    for c in CANDIDATES:
        prob[f"p_{c}"] = oof[c]
    save_csv(prob, f"cv_olasilik_{version}.csv", processed=True)
    table = result_table(prob, version)
    print(table[["aday", "birlestirme", "hucre_dengeli", "goruntu_dengeli", "hasta_dengeli", "hasta_alt", "hasta_ust",
                 "hasta_dogru"]].round(3).to_string(index=False), flush=True)
    print(f"[{version}] süre {(time.time() - t0) / 60:.1f} dk", flush=True)


def bootstrap_units(units: pd.DataFrame, n: int = LEUKEMIAATTRI_BOOTSTRAP) -> dict:
    """
    Hasta (birim) düzeyi dengeli doğruluğun bootstrap %95 aralığı: birimler tanı içinde yerine koyarak çekilir.

    Parametreler:
        units: y, tahmin sütunlu birim tablosu.
        n: Tekrar.

    Döndürür:
        {"deger", "alt", "ust", "n_tekrar"}.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    correct = (units["y"] == units["tahmin"]).to_numpy(float)
    y = units["y"].to_numpy()
    groups = [correct[y == c] for c in (0, 1) if (y == c).any()]
    samples = [np.mean([rng.choice(g, len(g)).mean() for g in groups]) for _ in range(n)]
    return {"deger": balanced(y, units["tahmin"].to_numpy()), "alt": float(np.percentile(samples, 2.5)),
            "ust": float(np.percentile(samples, 97.5)), "n_tekrar": n}


def bootstrap_cells(df: pd.DataFrame, pred: np.ndarray, n: int = LEUKEMIAATTRI_BOOTSTRAP) -> tuple[float, float]:
    """
    Hücre düzeyi dengeli doğruluğun hasta bootstrap %95 aralığı (hastalar tanı içinde çekilir; hücreleri birlikte).

    Parametreler:
        df: Blastlar (hasta, y).
        pred: Hücre tahmini.
        n: Tekrar.

    Döndürür:
        (alt, üst).
    """
    rng = np.random.default_rng(RANDOM_STATE)
    per = pd.DataFrame({"hasta": df["hasta"].to_numpy(), "y": df["y"].to_numpy(),
                        "c": (pred == df["y"].to_numpy()).astype(int)}).groupby("hasta").agg(y=("y", "first"), n=("c", "size"),
                                                                                          c=("c", "sum"))
    groups = [per[per["y"] == v][["n", "c"]].to_numpy() for v in (0, 1)]
    samples = []
    for _ in range(n):
        rec = []
        for g in groups:
            s = g[rng.integers(0, len(g), len(g))].sum(axis=0)
            rec.append(s[1] / s[0])
        samples.append(np.mean(rec))
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def result_table(prob: pd.DataFrame, version: str) -> pd.DataFrame:
    """
    Aday × birleştirme sonuç tablosu (sabit yapılandırma 5 katlı CV'si): hücre (dengeli doğruluk, AUC, GA), görüntü
    (dengeli doğruluk) ve hasta düzeyi (dengeli doğruluk, AUC, doğru sayısı, GA) → sonuc_tablosu_<sürüm>.csv.
    Ön kayıtlı kuralla seçilen satır işaretlenir.

    Parametreler:
        prob: cv_olasilik tablosu.
        version: Sürüm.

    Döndürür:
        Tablo.
    """
    rows = []
    y = prob["y"].to_numpy()
    for c in CANDIDATES:
        p = prob[f"p_{c}"].to_numpy()
        pred = (p > PATIENT_THRESHOLD).astype(int)
        lo, hi = bootstrap_cells(prob, pred)
        cell = {"hucre_dengeli": balanced(y, pred), "hucre_alt": lo, "hucre_ust": hi, "hucre_auc": auc(y, p)}
        for m in AGGREGATIONS:
            img = unit_scores(prob, p, m, unit="id")
            u = unit_scores(prob, p, m)
            ci, img_ci = bootstrap_units(u), bootstrap_units(img)
            rows.append({"surum": version, "aday": c, "aday_ad": CANDIDATES[c], "birlestirme": m,
                         "birlestirme_ad": AGGREGATIONS[m], **cell,
                         "goruntu_n": len(img), "goruntu_dengeli": img_ci["deger"], "goruntu_alt": img_ci["alt"],
                         "goruntu_ust": img_ci["ust"],
                         "hasta_n": len(u), "hasta_dogru": int((u["y"] == u["tahmin"]).sum()),
                         "hasta_dogru_ALL": int(((u["y"] == 1) & (u["tahmin"] == 1)).sum()), "hasta_n_ALL": int(u["y"].sum()),
                         "hasta_dogru_AML": int(((u["y"] == 0) & (u["tahmin"] == 0)).sum()), "hasta_n_AML": int((1 - u["y"]).sum()),
                         "hasta_dengeli": ci["deger"], "hasta_alt": ci["alt"], "hasta_ust": ci["ust"],
                         "hasta_auc": auc(u["y"].to_numpy(), u["skor"].to_numpy())})
    table = pd.DataFrame(rows)
    best = select(table)
    table["secilen"] = (table["aday"] == best["aday"]) & (table["birlestirme"] == best["birlestirme"])
    save_csv(table, f"sonuc_tablosu_{version}.csv")
    return table


# ---------------------------------------------------------------------------
# 7) Seçilen yapılandırma: model, blast sayısı eğrisi, LA TEST, dış tipleme
# ---------------------------------------------------------------------------

class PatientBlastModel:
    """
    Hasta düzeyi blast tipi modeli (blast_tipi_v1): hücre P(ALL) (aday: doğrudan öznitelikler ve/veya birinci aşama
    etiket olasılıkları → lojistik regresyon) + hasta / görüntü düzeyi birleştirme. Girdisi yüksek çözünürlüklü öznitelik
    tablosudur (src.blast_features; v2 maskesi).
    """

    def __init__(self, candidate: str, aggregation: str, version: str, sets: dict):
        """
        Parametreler:
            candidate: Aday.
            aggregation: Birleştirme.
            version: Öznitelik (maske) sürümü.
            sets: column_sets çıktısı.
        """
        self.candidate, self.aggregation, self.version = candidate, aggregation, version
        self.cols, self.variant = candidate_inputs(candidate, sets)
        self.stage1_cols = sets["yuksek"]
        self.stage1, self.stage2 = None, None

    def stage1_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Birinci aşama 8 etiket olasılığı (ATTR_PROB_COLS sırası)."""
        X = df[self.stage1_cols].to_numpy(np.float64)
        return np.hstack([attr_proba_columns(self.stage1[a], X, a) for a in LEUKEMIAATTRI_ATTRIBUTES])

    def design(self, df: pd.DataFrame, stage1: np.ndarray | None = None) -> np.ndarray:
        """İkinci aşama girdisi (stage1 verilmezse birinci aşama modelleriyle hesaplanır)."""
        parts = [df[self.cols].to_numpy(np.float64)] if self.cols else []
        if self.variant:
            parts.append(self.stage1_proba(df) if stage1 is None else stage1)
        return np.hstack(parts)

    def cell_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Hücre P(ALL)."""
        return self.stage2.predict_proba(self.design(df))[:, list(self.stage2.classes_).index(1)]

    def diagnose(self, df: pd.DataFrame, unit: str = "hasta") -> pd.DataFrame:
        """
        Birim (hasta / görüntü) tanısı.

        Parametreler:
            df: Blast tablosu (unit, id; y yoksa 0 yazılır).
            unit: Birim sütunu.

        Döndürür:
            unit_scores tablosu + tani ("ALL"/"AML").
        """
        d = df if "y" in df else df.assign(y=0)
        out = unit_scores(d, self.cell_proba(df), self.aggregation, unit)
        return out.assign(tani=np.where(out["tahmin"] == 1, "ALL", "AML"))


def fit_final(version: str, candidate: str, aggregation: str) -> PatientBlastModel:
    """
    Seçilen yapılandırmayı LA TRAIN'in tamamıyla eğitir. İki aşamalıda birinci aşama 7 etiket modeli tüm TRAIN
    hücreleriyle (paralel), ikinci aşama tek katlı bankanın katlar dışı olasılıklarıyla eğitilir.

    Parametreler:
        version: Sürüm.
        candidate: Aday.
        aggregation: Birleştirme.

    Döndürür:
        Eğitilmiş PatientBlastModel.
    """
    from joblib import Parallel, delayed

    from src.blast_type import blasts_of, make_classifier

    cells = load_version(version)
    sets = column_sets(cells)
    model = PatientBlastModel(candidate, aggregation, version, sets)
    blasts = blasts_of(cells, "train")
    stage1 = None
    if model.variant:
        train = cells[cells["la_bolum"] == "train"]
        cols = sets["yuksek"]
        jobs = [(a, train.loc[train[a].notna(), [*cols, a, "hucre_tipi"]]) for a in LEUKEMIAATTRI_ATTRIBUTES]
        res = Parallel(n_jobs=N_JOBS)(delayed(bank_job)((), a, model.variant, tr, cols, blasts[cols].head(1), None)
                                      for a, tr in jobs)
        model.stage1 = {r["attr"]: r["model"] for r in res}
        stage1 = stage1_inputs(bank_lookup(version, model.variant), blasts, None)
    model.stage2 = make_classifier("lr").fit(model.design(blasts, stage1), blasts["y"].to_numpy())
    return model


def blast_curve(prob: pd.DataFrame, candidates: list[str], aggregation: str) -> pd.DataFrame:
    """
    Hasta başına n blast görülünce hasta düzeyi dengeli doğruluk: her hastadan n blast (ya da hepsi, daha azsa) yerine
    koymadan rastgele çekilir, PATIENT_CURVE_REPEATS tekrar. Olasılıklar sabit yapılandırma CV'sinin katlar dışı
    tahminleri.

    Parametreler:
        prob: cv_olasilik tablosu.
        candidates: Adaylar.
        aggregation: Birleştirme.

    Döndürür:
        aday, n, ortalama, %2.5 / %97.5 (örnekleme değişkenliği), n'den fazla blastı olan hasta sayısı.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    groups = {h: g for h, g in prob.groupby("hasta")}
    rows = []
    for c in candidates:
        for n in [*PATIENT_CURVE_N, "tümü"]:
            vals = []
            reps = 1 if n == "tümü" else PATIENT_CURVE_REPEATS
            for _ in range(reps):
                y, pred = [], []
                for h, g in groups.items():
                    take = g if n == "tümü" or len(g) <= n else g.iloc[rng.choice(len(g), n, replace=False)]
                    score = aggregate(take[f"p_{c}"].to_numpy(), aggregation, take["id"].to_numpy())
                    y.append(int(g["y"].iat[0]))
                    pred.append(int(score > PATIENT_THRESHOLD))
                vals.append(balanced(np.asarray(y), np.asarray(pred)))
            rows.append({"aday": c, "birlestirme": aggregation, "n_blast": n, "hasta_dengeli": float(np.mean(vals)),
                         "alt": float(np.percentile(vals, 2.5)), "ust": float(np.percentile(vals, 97.5)),
                         "hasta_n_yeterli": int(sum(len(g) >= (n if n != "tümü" else 0) for g in groups.values()))})
        print(f"  eğri {c}: " + ", ".join(f"{r['n_blast']}→{r['hasta_dengeli']:.2f}" for r in rows if r["aday"] == c), flush=True)
    return pd.DataFrame(rows)


def idb1_items() -> list[tuple[str, Path, Path, int]]:
    """
    ALL-IDB1 ALL yaymaları (_1) ve .xyc blast merkezleri; yayma içi kopya grubu (allidb_goruntu_durumu.csv
    idb1_ic_grup) hasta vekilidir (ALL-IDB'de hasta kimliği yok).

    Döndürür:
        (dosya, görüntü yolu, xyc yolu, grup) listesi.
    """
    from src.config import ALLIDB_DIR, PROCESSED_DATA_DIR

    status = pd.read_csv(PROCESSED_DATA_DIR / "allidb_goruntu_durumu.csv").set_index("idb_dosya")
    items = []
    for p in sorted(ALLIDB_DIR.glob("ALL_IDB1/**/Im*_1.jpg")):
        xyc = p.parent.parent / "xyc" / (p.stem + ".xyc")
        items.append((p.name, p, xyc, int(status.loc[p.name, "idb1_ic_grup"])))
    return items


def idb1_chunk(items: list[tuple[str, Path, Path, int]], version: str = "v2") -> list[dict]:
    """
    ALL-IDB1 yaymalarındaki .xyc blastlarının öznitelikleri: doğal eritrosit çapı küçültülmüş görüntüde tahmin edilir
    (segmentation.estimate_rbc_diameter), görüntü eritrosit 30 px ölçeğine küçültülüp renk normalize edilir, her blast
    merkezinde 3 × d karelik kırpımda merkez hücre ayrılır (segment_center).

    Parametreler:
        items: idb1_items öğeleri.
        version: Maske sürümü.

    Döndürür:
        Hücre satırları (dosya, grup, blast no, eritrosit tahmini, öznitelikler).
    """
    import cv2

    from src.blast_features import blast_features, segment_center
    from src.external_validation import read_xyc
    from src.preprocessing import normalize_color
    from src.segmentation import estimate_rbc_diameter
    from src.utils import load_image

    rows = []
    for name, path, xyc, group in items:
        rgb = load_image(path)
        s0 = 1000 / max(rgb.shape[:2])
        small = cv2.resize(rgb, None, fx=s0, fy=s0, interpolation=cv2.INTER_AREA)
        valid = np.ones(small.shape[:2], bool)
        est = estimate_rbc_diameter(normalize_color(small, valid), valid)
        # Tahmin güvenilmezse ALL-IDB2 kırpımlarının ölçeği (Adım 11: ~71 px, 2592 px genişlikte) genişliğe oranlanır
        native = est["cap"] / s0 if est["guvenilir"] else 71.0 * rgb.shape[1] / 2592
        s = min(1.0, BLAST_RBC_PX / native)
        work = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        work = normalize_color(work, np.ones(work.shape[:2], bool))
        half = int(1.5 * BLAST_RBC_PX)
        for b, (x, y) in enumerate(read_xyc(xyc) * s):
            x0, y0 = int(max(0, x - half)), int(max(0, y - half))
            crop = work[y0:int(y + half) + 1, x0:int(x + half) + 1]
            seg = segment_center(crop, BLAST_RBC_PX, version=version) if min(crop.shape[:2]) > half else None
            base = {"dosya": name, "grup": group, "blast": b, "eritrosit_dogal": native, "eritrosit_guvenilir": est["guvenilir"]}
            # Çekirdek kırpım kenarına değiyorsa bitişik blastlar ayrılamamış demektir (kalabalık yaymalarda çekirdekler
            # birleşiyor; gözle kontrol Im001_1): run_external bu hücreleri dışlar.
            touch = bool(seg is not None and (seg["cekirdek"][[0, -1], :].any() or seg["cekirdek"][:, [0, -1]].any()))
            rows.append({**base, "meta_yc_cekirdek_yok": seg is None, "meta_cekirdek_kirpim_kenarinda": touch,
                         **(blast_features(crop, seg, BLAST_RBC_PX) if seg else {})})
    return rows


def external_cells(version: str) -> dict[str, pd.DataFrame]:
    """
    Dış blast öznitelikleri (sürüm maskesiyle; data/processed/hasta_tani/ altında önbellekli): ALL-IDB1 .xyc blastları
    ve Adım 11 dış kümesi (ALL-IDB2 ALL kırpımları, Münih MYO).

    Parametreler:
        version: Sürüm.

    Döndürür:
        {"idb1": tablo, "tek_hucre": tablo}.
    """
    from functools import partial

    from src.blast_type import external_chunk, external_items
    from src.leukemiaattri import run_parallel

    out = {}
    for name, items_fn, chunk in (("idb1", idb1_items, idb1_chunk), ("tek_hucre", external_items, external_chunk)):
        path = proc_dir() / f"dis_{name}_{version}.csv"
        if not path.exists():
            items = items_fn()
            print(f"Dış öznitelikler ({name}, {version}): {len(items)} görüntü", flush=True)
            pd.DataFrame(run_parallel(partial(chunk, version=version), items, name)).to_csv(path, index=False, encoding="utf-8")
        out[name] = pd.read_csv(path)
    return out


def run_external(model: PatientBlastModel) -> pd.DataFrame:
    """
    Dış tipleme (bilgi amaçlı; başka laboratuvar ve çözünürlük, model görmedi):
    - ALL-IDB1: her yayma (görüntü) ve her yayma grubu (hasta vekili) seçilen birleştirmeyle tanılanır; beklenen ALL.
    - Münih MYO ve ALL-IDB2 ALL: hasta kimliği yok; tek hücre tipleme oranı ve rastgele n hücrelik sözde hastalar
      (n = 5, 10, 30, 66; 1000 tekrar) için doğru tanı oranı.

    Parametreler:
        model: Son model.

    Döndürür:
        kume, birim, n, dogru_orani ... tablosu (dis_tipleme.csv).
    """
    ext = external_cells(model.version)
    rows = []
    raw = ext["idb1"]
    idb1 = raw[~raw["meta_yc_cekirdek_yok"].astype(bool) & ~raw["meta_cekirdek_kirpim_kenarinda"].astype(bool)].copy()
    idb1["y"] = 1
    idb1["id"] = idb1["dosya"]
    p = model.cell_proba(idb1)
    rows.append({"kume": "ALL-IDB1 (ALL)", "birim": "hücre", "n": len(idb1), "beklenen": "ALL",
                 "dogru_orani": float((p > PATIENT_THRESHOLD).mean()),
                 "not": f"{len(raw)} .xyc blastının {len(idb1)}'i kullanıldı (çekirdek yok "
                        f"{int(raw['meta_yc_cekirdek_yok'].astype(bool).sum())}, ayrılamayan küme "
                        f"{int(raw['meta_cekirdek_kirpim_kenarinda'].astype(bool).sum())}); eritrosit tahmini güvenilir "
                        f"{int(ext['idb1'].groupby('dosya')['eritrosit_guvenilir'].first().sum())}/{ext['idb1']['dosya'].nunique()} yayma"})
    for unit, label in (("dosya", "yayma (görüntü)"), ("grup", "yayma grubu (hasta vekili)")):
        u = unit_scores(idb1.assign(**{unit: idb1[unit]}), p, model.aggregation, unit)
        rows.append({"kume": "ALL-IDB1 (ALL)", "birim": label, "n": len(u), "beklenen": "ALL",
                     "dogru_orani": float(u["tahmin"].mean()), "medyan_blast": float(u["n_blast"].median()),
                     "not": "hasta kimliği yok; kopya yaymalar tek grup"})
        save_csv(u.rename(columns={"skor": "skor_ALL"}), f"dis_idb1_{unit}.csv")
    rng = np.random.default_rng(RANDOM_STATE)
    single = ext["tek_hucre"][~ext["tek_hucre"]["meta_yc_cekirdek_yok"].astype(bool)]
    for name, g in single.groupby("kume"):
        expected = 1 if "ALL" in name else 0
        pc = model.cell_proba(g)
        rows.append({"kume": name, "birim": "hücre", "n": len(g), "beklenen": "ALL" if expected else "AML",
                     "dogru_orani": float(((pc > PATIENT_THRESHOLD) == expected).mean())})
        imgs = g["id"].to_numpy()
        for n in (5, 10, 30, 66):
            hits = []
            for _ in range(1000):
                idx = rng.choice(len(pc), min(n, len(pc)), replace=False)
                hits.append((aggregate(pc[idx], model.aggregation, imgs[idx]) > PATIENT_THRESHOLD) == expected)
            rows.append({"kume": name, "birim": f"sözde hasta ({n} rastgele hücre)", "n": 1000,
                         "beklenen": "ALL" if expected else "AML", "dogru_orani": float(np.mean(hits)),
                         "not": "hasta kimliği yok; 1000 rastgele küme"})
    table = pd.DataFrame(rows)
    save_csv(table, "dis_tipleme.csv")
    print(table.round(3).to_string(index=False), flush=True)
    return table


def run_final(version: str = "v2") -> None:
    """
    Seçilen yapılandırma (ön kayıtlı kural, sonuc_tablosu_<sürüm>.csv): blast sayısı eğrisi, son model, LA TEST
    (ÜÇÜNCÜ kullanım; sonuç dosyası varsa yeniden çalışmaz), dış tipleme ve blast_tipi_v1 kaydı.

    Parametreler:
        version: Ana sürüm (kural gereği v2).
    """
    from src.blast_type import blasts_of
    from src.classifier import save_model

    test_csv = out_dir() / "la_test_sonuc.csv"
    if test_csv.exists():
        print(f"LA TEST zaten değerlendirildi ({test_csv.name}); yeniden çalıştırılmaz.")
        return
    t0 = time.time()
    table = pd.read_csv(out_dir() / f"sonuc_tablosu_{version}.csv")
    best = table[table["secilen"]].iloc[0]
    cand, agg = best["aday"], best["birlestirme"]
    nested = pd.read_csv(out_dir() / f"ic_ice_{version}_sonuc.csv").iloc[0]
    print(f"Seçilen: {cand} × {agg} (sabit CV hasta {best['hasta_dengeli']:.3f}); iç içe CV {nested['deger']:.3f}", flush=True)

    prob = pd.read_csv(proc_dir() / f"cv_olasilik_{version}.csv")
    save_csv(blast_curve(prob, list(CANDIDATES), agg), "blast_sayisi_egrisi.csv")

    model = fit_final(version, cand, agg)
    cells = load_version(version)
    test = blasts_of(cells, "test")
    if (test["kat"] != -1).any():
        raise AssertionError("LA TEST hastası eğitim katlarında")
    p = model.cell_proba(test)
    units = unit_scores(test, p, agg)
    units = units.merge(test.groupby("hasta")["tani"].first().reset_index(), on="hasta")
    ci = bootstrap_units(units)
    pred = (p > PATIENT_THRESHOLD).astype(int)
    lo, hi = bootstrap_cells(test, pred)
    save_csv(units, "la_test_hasta.csv")
    save_csv(pd.DataFrame([{"surum": version, "aday": cand, "birlestirme": agg, "hasta_n": len(units),
                            "hasta_dogru": int((units["y"] == units["tahmin"]).sum()), "hasta_dengeli": ci["deger"],
                            "hasta_alt": ci["alt"], "hasta_ust": ci["ust"], "hucre_n": len(test),
                            "hucre_dengeli": balanced(test["y"].to_numpy(), pred), "hucre_alt": lo, "hucre_ust": hi,
                            "hucre_auc": auc(test["y"].to_numpy(), p), "kayit": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "not": "LA TEST ÜÇÜNCÜ kullanım (Adım 10 v4, Adım 11 seçilen); seçimde kullanılmadı, "
                                   "yalnızca bilgi amaçlı"}]), test_csv.name)
    print(f"LA TEST (3. kullanım): hasta {int((units['y'] == units['tahmin']).sum())}/{len(units)}, dengeli "
          f"{ci['deger']:.3f} [{ci['alt']:.3f}, {ci['ust']:.3f}]", flush=True)
    print(units.round(3).to_string(index=False), flush=True)

    run_external(model)

    meta = {"model": PATIENT_MODEL_FILE, "aday": cand, "aday_ad": CANDIDATES[cand], "birlestirme": agg,
            "birlestirme_ad": AGGREGATIONS[agg], "esik": PATIENT_THRESHOLD, "surum": version,
            "girdi": "yüksek çözünürlüklü öznitelikler (src.blast_features, v2 maskesi; eritrosit 30 px)",
            "oznitelikler": model.cols, "birinci_asama": model.variant,
            "birinci_asama_oznitelikleri": model.stage1_cols if model.variant else [],
            "ic_ice_cv_hasta_dengeli": float(nested["deger"]), "ic_ice_cv_ga": [float(nested["alt"]), float(nested["ust"])],
            "sabit_cv_hasta_dengeli": float(best["hasta_dengeli"]), "la_test_hasta_dengeli_bilgi": ci["deger"],
            "kullanim": "blast olduğu bilinen hücrelerin (ör. v4'ün ALL/AML dediği) P(ALL)'ı; hasta / görüntü tanısı "
                        "PatientBlastModel.diagnose ile birleştirilir",
            "varsayilan_model_degil": True, "arayuzde_yok": True}
    path = save_model(model, PATIENT_MODEL_FILE, meta)
    print(f"Kaydedildi: {path}; süre {(time.time() - t0) / 60:.1f} dk", flush=True)


# ---------------------------------------------------------------------------
# 8) Görseller (outputs/hasta_tani/; görüntü İÇERMEZ)
# ---------------------------------------------------------------------------

# Kategorik renkler Adım 11 ile aynı sabit sırayla (doğrulanmış varsayılan palet, açık tema 1-2. slot); diğerleri nötr.
SERIES = ["#257de0", "#f47230"]
NEUTRAL = "#9a9890"


def plot_table(version: str = "v2") -> None:
    """
    Aday × birleştirme hasta düzeyi dengeli doğruluğu (sabit yapılandırma CV'si) ısı haritası + hücre düzeyi sütunu;
    seçilen hücre çerçeveli → sonuc_tablosu_<sürüm>.png.

    Parametreler:
        version: Sürüm.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from src.dataset import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY
    from src.utils import save_figure

    t = pd.read_csv(out_dir() / f"sonuc_tablosu_{version}.csv")
    grid = t.pivot(index="aday", columns="birlestirme", values="hasta_dengeli").reindex(index=list(CANDIDATES), columns=AGG_ORDER)
    cell = t.groupby("aday")["hucre_dengeli"].first().reindex(list(CANDIDATES))
    cmap = LinearSegmentedColormap.from_list("mavi", ["#f4f7fc", SERIES[0]])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 6]})
    for ax, data, labels in ((a0, cell.to_numpy()[:, None], ["hücre"]), (a1, grid.to_numpy(), [AGGREGATIONS[m] for m in AGG_ORDER])):
        ax.imshow(data, cmap=cmap, vmin=0.5, vmax=1.0, aspect="auto")
        for (r, c), v in np.ndenumerate(data):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.8 else TEXT_PRIMARY)
        ax.set_xticks(range(len(labels)), labels, fontsize=7, rotation=20, ha="right")
        ax.set_yticks(range(len(CANDIDATES)), list(CANDIDATES.values()) if ax is a0 else [""] * len(CANDIDATES), fontsize=7.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, colors=TEXT_SECONDARY)
    sel = t[t["secilen"]].iloc[0]
    r, c = list(CANDIDATES).index(sel["aday"]), AGG_ORDER.index(sel["birlestirme"])
    a1.add_patch(plt.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, ec=TEXT_PRIMARY, lw=1.6))
    a0.set_title("Hücre düzeyi", fontsize=8.5, color=TEXT_PRIMARY, loc="left")
    a1.set_title(f"Hasta düzeyi (31 hasta), birleştirme yöntemine göre; çerçeve: ön kayıtlı seçim ({VERSIONS[version]})",
                 fontsize=8.5, color=TEXT_PRIMARY, loc="left")
    fig.suptitle("Adım 12: LA TRAIN 5 katlı hasta gruplu CV, dengeli doğruluk", fontsize=9.5, color=TEXT_PRIMARY, x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, OUT_STAGE, f"sonuc_tablosu_{version}")


def plot_curve() -> None:
    """Blast sayısı → hasta düzeyi dengeli doğruluk; seçilen aday renkli (örnekleme bandıyla), diğerleri nötr."""
    import matplotlib.pyplot as plt

    from src.dataset import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY
    from src.multicenter import style_axis
    from src.utils import save_figure

    c = pd.read_csv(out_dir() / "blast_sayisi_egrisi.csv")
    sel = pd.read_csv(out_dir() / "sonuc_tablosu_v2.csv").query("secilen").iloc[0]
    c = c[c["n_blast"] != "tümü"].assign(n=lambda d: d["n_blast"].astype(int))
    fig, ax = plt.subplots(figsize=(8.5, 4.2), facecolor=SURFACE)
    ends = c[c["n"] == c["n"].max()].set_index("aday")["hasta_dengeli"].sort_values()
    label_y, last = {}, -1.0
    for cand, v in ends.items():   # uç etiketleri en az 0.012 aralıkla (çakışmasın)
        label_y[cand] = max(v, last + 0.012)
        last = label_y[cand]
    for cand, g in c.groupby("aday"):
        main = cand == sel["aday"]
        ax.plot(g["n"], g["hasta_dengeli"], color=SERIES[0] if main else NEUTRAL, lw=2 if main else 1, zorder=3 if main else 2,
                marker="o", ms=4 if main else 2.5)
        if main:
            ax.fill_between(g["n"], g["alt"], g["ust"], color=SERIES[0], alpha=0.15, lw=0)
        ax.text(g["n"].iat[-1] * 1.05, label_y[cand], f"({cand})", fontsize=7,
                va="center", color=TEXT_PRIMARY if main else TEXT_SECONDARY)
    ax.axhline(PATIENT_TARGET, color=TEXT_SECONDARY, lw=0.8, ls="--")
    ax.text(1, PATIENT_TARGET + 0.008, f"hedef {PATIENT_TARGET}", fontsize=7, color=TEXT_SECONDARY)
    ax.axhline(0.5, color=TEXT_SECONDARY, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(list(PATIENT_CURVE_N), [str(n) for n in PATIENT_CURVE_N])
    ax.set_xlim(0.9, 70)
    ax.set_xlabel("Hasta başına görülen blast sayısı (rastgele alt örnekleme, 200 tekrar; az blastlı hastada hepsi)",
                  fontsize=8, color=TEXT_SECONDARY)
    ax.set_ylabel("Hasta düzeyi dengeli doğruluk", fontsize=8, color=TEXT_SECONDARY)
    ax.set_title(f"Kaç blast görülünce tanı ne kadar doğru? ({AGGREGATIONS[sel['birlestirme']]}; renkli: seçilen aday, "
                 "bant: örnekleme %95)", fontsize=8.5, color=TEXT_PRIMARY, loc="left")
    style_axis(ax)
    fig.tight_layout()
    save_figure(fig, OUT_STAGE, "blast_sayisi_egrisi")


def plot_cyto_effect() -> None:
    """
    Sitoplazma düzeltmesinin etkisi: her aday için v1 → v2 hücre ve hasta düzeyi (seçilen birleştirme) dengeli
    doğruluğu (dambıl) → sitoplazma_etkisi.png.
    """
    import matplotlib.pyplot as plt

    from src.dataset import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY
    from src.multicenter import style_axis
    from src.utils import save_figure

    t2 = pd.read_csv(out_dir() / "sonuc_tablosu_v2.csv")
    t1 = pd.read_csv(out_dir() / "sonuc_tablosu_v1.csv")
    agg = t2.query("secilen").iloc[0]["birlestirme"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), facecolor=SURFACE, sharey=True)
    y = np.arange(len(CANDIDATES))[::-1]
    for ax, col, title in ((axes[0], "hucre_dengeli", "Hücre düzeyi"), (axes[1], "hasta_dengeli", f"Hasta düzeyi ({AGGREGATIONS[agg]})")):
        v1 = t1[t1["birlestirme"] == agg].set_index("aday").reindex(list(CANDIDATES))[col]
        v2 = t2[t2["birlestirme"] == agg].set_index("aday").reindex(list(CANDIDATES))[col]
        for yy, a, b in zip(y, v1, v2):
            ax.plot([a, b], [yy, yy], color=TEXT_SECONDARY, lw=0.8, zorder=1)
        ax.scatter(v1, y, s=36, color=NEUTRAL, label="v1 (Adım 11 maskesi)", zorder=2, edgecolor=SURFACE, linewidth=1.5)
        ax.scatter(v2, y, s=36, color=SERIES[0], label="v2 (düzeltilmiş sitoplazma)", zorder=3, edgecolor=SURFACE, linewidth=1.5)
        for yy, b in zip(y, v2):
            ax.text(b, yy + 0.28, f"{b:.2f}", fontsize=6.5, ha="center", color=TEXT_PRIMARY)
        ax.axvline(0.5, color=TEXT_SECONDARY, lw=0.8, ls=":")
        ax.set_title(title, fontsize=8.5, color=TEXT_PRIMARY, loc="left")
        ax.set_xlabel("Dengeli doğruluk (LA TRAIN 5 katlı CV)", fontsize=8, color=TEXT_SECONDARY)
        style_axis(ax)
    axes[0].set_yticks(y, list(CANDIDATES.values()), fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.01, 0.995))
    fig.suptitle("Sitoplazma maskesi düzeltmesinin etkisi (nokta üst üste: fark yok)", fontsize=9, color=TEXT_PRIMARY,
                 x=0.99, ha="right", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save_figure(fig, OUT_STAGE, "sitoplazma_etkisi")


def plot_summary() -> None:
    """
    Hasta düzeyi özet: Adım 11 seçilen (çoğunluk oyu), iç içe CV v1 / v2, seçilen yapılandırmanın sabit CV'si ve LA TEST
    (3. kullanım, bilgi), hasta bootstrap %95 aralıklarıyla; hedef çizgisi → ozet.png.
    """
    import matplotlib.pyplot as plt

    from src.dataset import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY
    from src.multicenter import style_axis
    from src.utils import save_figure

    rows = []
    a11 = pd.read_csv(STAGE_OUTPUT_DIRS["blast_tipi"] / "deney_sonuclari.csv").query("secilen").iloc[0]
    rows.append(("Adım 11 seçilen (d + LR, çoğunluk oyu; seçim hücre düzeyinde)", a11["hasta_dogruluk"], np.nan, np.nan, NEUTRAL))
    for v in ("v1", "v2"):
        r = pd.read_csv(out_dir() / f"ic_ice_{v}_sonuc.csv").iloc[0]
        rows.append((f"Adım 12 iç içe CV, {v} ({VERSIONS[v]})", r["deger"], r["alt"], r["ust"], SERIES[0] if v == "v2" else NEUTRAL))
    sel = pd.read_csv(out_dir() / "sonuc_tablosu_v2.csv").query("secilen").iloc[0]
    rows.append((f"Seçilen ({sel['aday']} × {sel['birlestirme']}) sabit CV (seçim iyimserliği içerir)", sel["hasta_dengeli"],
                 sel["hasta_alt"], sel["hasta_ust"], NEUTRAL))
    if (out_dir() / "la_test_sonuc.csv").exists():
        r = pd.read_csv(out_dir() / "la_test_sonuc.csv").iloc[0]
        rows.append((f"LA TEST, 9 hasta (3. kullanım, bilgi amaçlı)", r["hasta_dengeli"], r["hasta_alt"], r["hasta_ust"], SERIES[1]))
    fig, ax = plt.subplots(figsize=(9, 3.2), facecolor=SURFACE)
    y = np.arange(len(rows))[::-1]
    for yy, (lab, v, lo, hi, color) in zip(y, rows):
        ax.barh(yy, v, 0.6, color=color)
        txt = f"{v:.3f}"
        if np.isfinite(lo):
            ax.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=TEXT_PRIMARY, elinewidth=0.7, capsize=2)
            txt += f"  [{lo:.2f}-{hi:.2f}]"
        ax.text((hi if np.isfinite(hi) else v) + 0.01, yy, txt, va="center", fontsize=7, color=TEXT_PRIMARY)
    ax.axvline(PATIENT_TARGET, color=TEXT_PRIMARY, lw=0.8, ls="--")
    ax.text(PATIENT_TARGET, len(rows) - 0.35, f" hedef {PATIENT_TARGET}", fontsize=7, color=TEXT_PRIMARY)
    ax.axvline(0.5, color=TEXT_SECONDARY, lw=0.8, ls=":")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.5)
    ax.set_xlim(0.3, 1.15)
    ax.set_xlabel("Hasta düzeyi ALL/AML dengeli doğruluk (Adım 11: doğruluk; hasta bootstrap %95 GA)", fontsize=8,
                  color=TEXT_SECONDARY)
    ax.set_title("Hasta düzeyinde tanı: ana ölçü iç içe CV (v2)", fontsize=9, color=TEXT_PRIMARY, loc="left")
    style_axis(ax)
    fig.tight_layout()
    save_figure(fig, OUT_STAGE, "ozet")


def plot_attributes(version: str = "v2") -> None:
    """Birinci aşama etiket tahmini (blastlarda dengeli doğruluk): a (Adım 11) ve d (iyileştirilmiş) → etiket_tahmini.png."""
    import matplotlib.pyplot as plt

    from src.dataset import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY
    from src.multicenter import style_axis
    from src.utils import save_figure

    fig, ax = plt.subplots(figsize=(8.5, 3.9), facecolor=SURFACE)
    attrs = LEUKEMIAATTRI_ATTRIBUTES
    y = np.arange(len(attrs))[::-1]
    for k, variant in enumerate(STAGE1_VARIANTS):
        t = pd.read_csv(out_dir() / f"etiket_tahmini_{version}_{variant}.csv")
        t = t[t["kume"] == "blastlar"].groupby("etiket")["dengeli_dogruluk"].mean().reindex(attrs)
        yy = y + (0.5 - k) * 0.36
        ax.barh(yy, t, 0.32, color=[NEUTRAL, SERIES[0]][k], label=f"({variant}) {STAGE1_VARIANTS[variant]}")
        for a, v in zip(yy, t):
            ax.text(v + 0.005, a, f"{v:.2f}", va="center", fontsize=6.5, color=TEXT_PRIMARY)
    ax.axvline(0.5, color=TEXT_SECONDARY, lw=0.8, ls=":")
    ax.set_yticks(y, attrs, fontsize=7.5)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("Blastlarda dengeli doğruluk (LA TRAIN, 5 hasta katı; cell_size 3 sınıf)", fontsize=8, color=TEXT_SECONDARY)
    fig.suptitle("Birinci aşama: 7 morfolojik etiketin tahmini", fontsize=9, color=TEXT_PRIMARY, x=0.01, ha="left", y=0.99)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=1, loc="upper left", bbox_to_anchor=(0.01, 0.93))
    style_axis(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    save_figure(fig, OUT_STAGE, "etiket_tahmini")


def run_figures() -> None:
    """Adım 12 figürleri (görüntü içermez; mevcut tablolardan)."""
    for v in VERSIONS:
        if (out_dir() / f"sonuc_tablosu_{v}.csv").exists():
            plot_table(v)
    if (out_dir() / "sonuc_tablosu_v1.csv").exists():
        plot_cyto_effect()
    if (out_dir() / "blast_sayisi_egrisi.csv").exists():
        plot_curve()
    if (out_dir() / "ic_ice_v1_sonuc.csv").exists():
        plot_summary()
    if (out_dir() / "etiket_tahmini_v2_d.csv").exists():
        plot_attributes()
    print(f"Figürler: {out_dir()}")


# ---------------------------------------------------------------------------
# Komut satırı
# ---------------------------------------------------------------------------

PARTS = {"kural": write_rule, "maske": run_mask_check, "hucre": run_cells_v2, "banka": run_bank,
         "deney": run_experiments, "son": run_final,
         "gorseller": run_figures}


def main() -> None:
    """Komut satırı: python -m src.patient_level <bölüm> [argümanlar]."""
    pd.set_option("display.width", 220)
    start = time.time()
    PARTS[sys.argv[1]](*sys.argv[2:])
    print(f"\nToplam süre: {time.time() - start:.0f} sn")


if __name__ == "__main__":
    # Modülün kendi adıyla (src.patient_level) çalıştırılır: kaydedilen PatientBlastModel __main__'e değil modüle bağlansın
    # ve başka yerden yüklenebilsin.
    from src.patient_level import main as module_main

    module_main()
