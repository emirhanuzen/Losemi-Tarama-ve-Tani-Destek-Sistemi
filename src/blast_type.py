"""
Adım 11 — ALL/AML blast ayrımı (yüksek çözünürlüklü öznitelikler).

Adım 10'un tanısı: LeukemiaAttri (LA) ile eğitildiğinde bile 73 öznitelik blast tipini şans düzeyinde ayırıyor (0.51),
uzmanın 7 morfolojik etiketi ise 0.995. Neden olarak referans ölçeğe (eritrosit 10 px) küçültmede nükleol ve
sitoplazma ayrıntısının kaybolması düşünüldü. Bu adımda LA hücreleri doğal çözünürlükte (eritrosit ~30 px) çekirdek
ve hücre maskesiyle işlenir (src/blast_features.py) ve yalnızca blast tipi ayrımı incelenir.

Veri: LA hücreleri, uzman kutularından. Etiketler Adım 10 ile aynı (ALL hastalarındaki lenfoblast → ALL, AML/APML
hastalarındaki miyeloblast → AML). Değerlendirme LA TRAIN içinde hasta gruplu 5 kat (Adım 10'un la_cv_katlari.csv'si);
LA TEST en sonda bir kez (Adım 10'da v4 için bir kez kullanılmıştı).

Bölümler (python -m src.blast_type <bölüm>):
    hucre      LA kutularının yüksek çözünürlüklü öznitelikleri → data/processed/blast_tipi/ (git dışı)
    kontrol    Çekirdek + hücre maskesi kontrol figürü → data/processed/blast_tipi/ (görüntü içerir, git dışı)
    kural      Ön kayıtlı seçim kuralı (deneylerden ÖNCE; üzerine yazılmaz)
    deney      Yapılandırmalar × sınıflandırıcılar, LA-CV (outputs/blast_tipi/deney_*.csv)
    onem       Seçilen yapılandırmada öznitelik önemi (tek değişkenli AUC, grup ablasyonu)
    son        Seçilen → LA TEST (BİR KEZ) + bootstrap; ALL-IDB2 / Münih MYO tiplemesi; koşul sağlanırsa v5
    gorseller  outputs/blast_tipi/ figürleri (görüntü içermez)

Lisans belirsiz: LA görüntüsü içeren hiçbir dosya outputs/ altına yazılmaz.
"""

import json
import sys
import time
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.config import (
    BLAST_CONTEXT,
    BLAST_GAIN_MIN,
    BLAST_HGB_PARAMS,
    BLAST_INNER_FOLDS,
    BLAST_L1_C,
    BLAST_LA_NATIVE_RBC_PX,
    BLAST_LR_C,
    BLAST_MI_K,
    BLAST_MODEL_FILE,
    BLAST_PROCESSED_DIR,
    BLAST_RBC_PX,
    BLAST_SVM_C,
    BLAST_V4_LA_TEST,
    LEUKEMIAATTRI_ASPECT,
    LEUKEMIAATTRI_ATTRIBUTES,
    LEUKEMIAATTRI_BOOTSTRAP,
    LEUKEMIAATTRI_DIR,
    N_JOBS,
    RANDOM_STATE,
    STAGE_OUTPUT_DIRS,
)
from src.utils import stage_dir

OUT_STAGE = "blast_tipi"
CELLS_CSV = "la_blast_hucre.csv"
RULE_CSV = "secim_kurali.csv"
FOLD_CSV = "deney_katlari.csv"
SUMMARY_CSV = "deney_sonuclari.csv"
ATTR_CSV = "oznitelik_etiketi_tahmini.csv"
TEST_CSV = "la_test_sonuc.csv"
CLASSIFIERS = ["hgb", "svm", "lr"]
CLASSIFIER_NAMES = {"hgb": "HGB", "svm": "SVM (RBF)", "lr": "Lojistik regresyon"}
CONFIGS = {
    "a_adim10": "(a) Adım 10 öznitelikleri (73, referans ölçek)",
    "b_yuksek": "(b) Yüksek çözünürlüklü öznitelikler",
    "c_mi": "(c) (b) + karşılıklı bilgi seçimi (30)",
    "c_l1": "(c) (b) + L1 seçimi",
    "d_iki_asama": "(d) İki aşama: 7 morfolojik etiket tahmini → tip",
    "e_iki_asama_ve_b": "(e) (d) + (b)",
}
REFERENCE_CONFIG = "ust_sinir_uzman"   # Uzmanın gerçek 7 etiketi: aday değil, üst sınır
ATTR_PROB_COLS = ["p_cell_size_0", "p_cell_size_2"] + [f"p_{a}_1" for a in LEUKEMIAATTRI_ATTRIBUTES[1:]]
LA_FOLDS_CSV = STAGE_OUTPUT_DIRS["leukemiaattri"] / "la_cv_katlari.csv"
PROGRESS_EVERY = 100


def out_dir() -> Path:
    """outputs/blast_tipi/ klasörünü döndürür (yoksa oluşturur)."""
    return stage_dir(OUT_STAGE)


def proc_dir() -> Path:
    """data/processed/blast_tipi/ klasörünü döndürür (yoksa oluşturur; git dışı)."""
    BLAST_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    return BLAST_PROCESSED_DIR


def save_csv(df: pd.DataFrame, name: str, processed: bool = False) -> Path:
    """
    Tabloyu outputs/blast_tipi/ (ya da git dışı data/processed/blast_tipi/) altına yazar.

    Parametreler:
        df: Tablo.
        name: Dosya adı.
        processed: True ise data/processed/blast_tipi/.

    Döndürür:
        Dosya yolu.
    """
    path = (proc_dir() if processed else out_dir()) / name
    df.to_csv(path, index=False, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1) LA hücreleri: doğal çözünürlükte maske ve öznitelik
# ---------------------------------------------------------------------------

def normalized_corrected(image_id: str) -> np.ndarray:
    """
    LA görüntüsünü okur, en-boy düzeltmesini uygular (Adım 10) ve renk normalize eder (projenin arka plan hizalaması,
    doğal çözünürlükte; LA tek laboratuvar olsa da görüntüler arası boya farkını azaltır ve dış verilerle aynı işlem).

    Parametreler:
        image_id: "train/<dosya>" biçiminde kimlik.

    Döndürür:
        RGB uint8 görüntü (eritrosit çapı ~BLAST_LA_NATIVE_RBC_PX).
    """
    from src.leukemiaattri import load_corrected
    from src.preprocessing import normalize_color

    rgb = load_corrected(image_id)
    return normalize_color(rgb, np.ones(rgb.shape[:2], bool))


def box_region(rgb: np.ndarray, box: tuple) -> tuple[np.ndarray, tuple, bool]:
    """
    Uzman kutusunu (orijinal 640×640 gerilmiş koordinatlar) düzeltilmiş görüntüye taşır ve bağlam paylı bölgeyi keser.

    Parametreler:
        rgb: Düzeltilmiş görüntü.
        box: (x, y, w, h) orijinal koordinatlar.

    Döndürür:
        (bölge, kutu (x0, y0, x1, y1) bölge koordinatlarında, kutu görüntü kenarına değiyor mu).
    """
    H, W = rgb.shape[:2]
    x, y, w, h = box
    y, h = y / LEUKEMIAATTRI_ASPECT, h / LEUKEMIAATTRI_ASPECT
    m = BLAST_CONTEXT * max(w, h)
    X0, Y0 = int(max(0, np.floor(x - m))), int(max(0, np.floor(y - m)))
    X1, Y1 = int(min(W, np.ceil(x + w + m))), int(min(H, np.ceil(y + h + m)))
    cut = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
    return rgb[Y0:Y1, X0:X1], (x - X0, y - Y0, x + w - X0, y + h - Y0), cut


def image_rows(image_id: str, boxes: pd.DataFrame, keep: bool = False, version: str = "v1") -> list[dict]:
    """
    Bir görüntünün tüm kutularının yüksek çözünürlüklü öznitelikleri.

    Parametreler:
        image_id: Görüntü kimliği.
        boxes: Kutular (kutu_id, x, y, w, h).
        keep: True ise bölge ve maskeler de döndürülür (kontrol figürü).
        version: Maske sürümü ("v1" Adım 11, "v2" Adım 12 düzeltilmiş sitoplazma).

    Döndürür:
        Satırlar (çekirdek bulunamayan kutu: yalnızca kutu_id + meta_yc_cekirdek_yok).
    """
    from src.blast_features import blast_features, segment_box

    rgb = normalized_corrected(image_id)
    rows = []
    for b in boxes.itertuples(index=False):
        region, box, cut = box_region(rgb, (b.x, b.y, b.w, b.h))
        seg = segment_box(region, box, BLAST_LA_NATIVE_RBC_PX, version=version)
        if seg is None:
            rows.append({"kutu_id": b.kutu_id, "meta_yc_cekirdek_yok": True})
            continue
        row = {"kutu_id": b.kutu_id, "meta_yc_cekirdek_yok": False, "meta_kutu_kesik": cut,
               **blast_features(region, seg, BLAST_LA_NATIVE_RBC_PX)}
        if keep:
            row.update({"bolge": region, "seg": seg, "kutu": box})
        rows.append(row)
    return rows


def rows_chunk(items: list[tuple[str, pd.DataFrame]], version: str = "v1") -> list[dict]:
    """Bir parça görüntüyü işler (paralel işçide; görüntüler tek tek okunur; version: maske sürümü)."""
    out = []
    for image_id, boxes in items:
        out += image_rows(image_id, boxes, version=version)
    return out


def run_cells() -> pd.DataFrame:
    """
    Tüm LA kutularının yüksek çözünürlüklü öznitelikleri → data/processed/blast_tipi/la_blast_hucre.csv (varsa okunur).

    Döndürür:
        kutu_id + yc_ öznitelikleri + meta sütunları.
    """
    from src.leukemiaattri import load_annotations, run_parallel

    path = proc_dir() / CELLS_CSV
    if path.exists():
        return pd.read_csv(path)
    start = time.time()
    _, boxes = load_annotations()
    items = [(i, g[["kutu_id", "x", "y", "w", "h"]]) for i, g in boxes.groupby("id", sort=True)]
    print(f"Yüksek çözünürlüklü öznitelikler: {len(boxes)} kutu, {len(items)} görüntü, n_jobs={N_JOBS}", flush=True)
    cells = pd.DataFrame(run_parallel(rows_chunk, items, "hücre"))
    cells.to_csv(path, index=False, encoding="utf-8")
    secs = time.time() - start
    miss = int(cells["meta_yc_cekirdek_yok"].astype(bool).sum())
    print(f"Çekirdek bulunamayan kutu: {miss}; süre {secs / 60:.1f} dk", flush=True)
    save_csv(pd.DataFrame([{"asama": "hucre", "kutu": len(cells), "cekirdek_yok": miss, "sure_sn": round(secs)}]),
             "sure_hucre.csv")
    return cells


# ---------------------------------------------------------------------------
# 2) Maske kontrol figürü (görüntü içerir: data/processed/blast_tipi/, git dışı)
# ---------------------------------------------------------------------------

def run_mask_check(per_class: int = 7) -> None:
    """
    Hücre tiplerinden rastgele TRAIN kutularında çekirdek (yeşil) ve hücre (sarı) maskesi konturları, N/C değeriyle
    → data/processed/blast_tipi/kontrol_maskeler.png. Maske kalitesi gözle kontrol edilir.

    Parametreler:
        per_class: Hücre tipi başına örnek.
    """
    import matplotlib.pyplot as plt

    from src.leukemiaattri import load_annotations

    _, boxes = load_annotations()
    boxes = boxes[boxes["bolum"] == "train"]
    types = ["lymphoblast", "myeloblast", "lymphocyte", "monocyte", "neutrophil", "promonocyte"]
    rng = np.random.default_rng(RANDOM_STATE + 11)
    fig, axes = plt.subplots(len(types), per_class, figsize=(1.75 * per_class, 1.9 * len(types)))
    for i, t in enumerate(types):
        sub = boxes[boxes["hucre_tipi"] == t]
        pick = sub.iloc[rng.choice(len(sub), per_class, replace=False)]
        for j in range(per_class):
            ax = axes[i, j]
            ax.axis("off")
            b = pick.iloc[[j]]
            row = image_rows(b["id"].iat[0], b, keep=True)[0]
            if row["meta_yc_cekirdek_yok"]:
                ax.set_title("çekirdek yok", fontsize=6)
                continue
            ax.imshow(row["bolge"])
            ax.contour(row["seg"]["hucre"], levels=[0.5], colors="yellow", linewidths=0.8)
            ax.contour(row["seg"]["cekirdek"], levels=[0.5], colors="lime", linewidths=0.8)
            x0, y0, x1, y1 = row["kutu"]
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=0.4, ls="--"))
            ax.set_title((f"{t}\n" if j == 0 else "\n") + f"N/C {row['yc_nc_alan_orani']:.2f}, nükleol "
                         f"{row['yc_nukleol_sayi']}", fontsize=6, loc="left")
    fig.suptitle("LeukemiaAttri doğal çözünürlük: çekirdek (yeşil), hücre (sarı), uzman kutusu (beyaz kesikli)", fontsize=9)
    fig.tight_layout()
    path = proc_dir() / "kontrol_maskeler.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Kaydedildi: {path}")


# ---------------------------------------------------------------------------
# 3) Veri
# ---------------------------------------------------------------------------

def load_data(cells_csv: Path | None = None) -> pd.DataFrame:
    """
    LA hücreleri: Adım 10 tablosu (etiketler, 73 öznitelik, 7 uzman etiketi) + yüksek çözünürlüklü öznitelikler.
    Yalnızca iki öznitelik setinde de çekirdeği bulunan hücreler; hasta katları (Adım 10, LA TRAIN) eklenir.

    Parametreler:
        cells_csv: Yüksek çözünürlüklü öznitelik tablosu (varsayılan Adım 11 la_blast_hucre.csv; Adım 12 v2 tablosu).

    Döndürür:
        Hücre tablosu (kat: TRAIN hastaları için 0-4, TEST için -1).
    """
    from src.leukemiaattri import la_cells

    la = la_cells()
    hi = pd.read_csv(cells_csv or proc_dir() / CELLS_CSV)
    hi = hi[~hi["meta_yc_cekirdek_yok"].astype(bool)].drop(columns=["meta_yc_cekirdek_yok"])
    cells = la.merge(hi, on="kutu_id", how="inner", validate="one_to_one")
    folds = pd.read_csv(LA_FOLDS_CSV).set_index("hasta")["kat"]
    cells["kat"] = cells["hasta"].map(folds).fillna(-1).astype(int)
    for a in LEUKEMIAATTRI_ATTRIBUTES:
        cells[a] = pd.to_numeric(cells[a], errors="coerce").where(lambda s: s != 4)
    return cells.reset_index(drop=True)


def feature_sets(cells: pd.DataFrame) -> dict[str, list[str]]:
    """
    Öznitelik listeleri: Adım 10'un 73 özniteliği (sekil_ / renk_ / doku_) ve yüksek çözünürlüklü (yc_).

    Parametreler:
        cells: load_data çıktısı.

    Döndürür:
        {"adim10": [...], "yuksek": [...]}.
    """
    return {"adim10": [c for c in cells.columns if c.startswith(("sekil_", "renk_", "doku_"))],
            "yuksek": [c for c in cells.columns if c.startswith("yc_")]}


def blasts_of(cells: pd.DataFrame, part: str) -> pd.DataFrame:
    """
    Ana tanım blastları (ALL / AML), istenen bölümden; hedef y = 1 (ALL), 0 (AML).

    Parametreler:
        cells: load_data çıktısı.
        part: "train" veya "test".

    Döndürür:
        Blast tablosu (y sütunlu).
    """
    b = cells[(cells["la_bolum"] == part) & cells["etiket"].isin(["ALL", "AML"])].copy()
    b["y"] = (b["etiket"] == "ALL").astype(int)
    return b.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4) Modeller
# ---------------------------------------------------------------------------

def make_classifier(name: str, select: str | None = None):
    """
    Sınıflandırıcı (sınıf dengeli ağırlıklarla; parametre gerekçeleri config'de).

    Parametreler:
        name: "hgb", "svm", "lr".
        select: None, "mi" (karşılıklı bilgi, en iyi BLAST_MI_K) veya "l1" (L1 lojistik ile seçim).

    Döndürür:
        sklearn tahmincisi (NaN'ı kendisi ya da medyan doldurmayla işler).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if name == "hgb":
        clf = HistGradientBoostingClassifier(**BLAST_HGB_PARAMS, class_weight="balanced", random_state=RANDOM_STATE)
    elif name == "svm":
        clf = SVC(C=BLAST_SVM_C, kernel="rbf", gamma="scale", class_weight="balanced", random_state=RANDOM_STATE)
    elif name == "lr":
        clf = LogisticRegression(C=BLAST_LR_C, class_weight="balanced", max_iter=5000)
    else:
        raise ValueError(name)
    steps = []
    if select or name != "hgb":
        steps.append(SimpleImputer(strategy="median"))
    if select == "l1" or name != "hgb":
        steps.append(StandardScaler())
    if select == "mi":
        steps.append(SelectKBest(partial(mutual_info_classif, random_state=RANDOM_STATE), k=BLAST_MI_K))
    elif select == "l1":
        steps.append(SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=BLAST_L1_C,
                                                        class_weight="balanced")))
    return make_pipeline(*steps, clf) if steps else clf


def score_all(model, X: np.ndarray) -> np.ndarray:
    """
    ALL yönünde sürekli skor (AUC için): predict_proba varsa P(ALL), yoksa karar fonksiyonu.

    Parametreler:
        model: y = 1 (ALL) ile eğitilmiş model.
        X: Girdi.

    Döndürür:
        Skor dizisi.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, list(model.classes_).index(1)]
    return model.decision_function(X)


def attr_model():
    """Morfolojik öznitelik etiketi için HGB (sınıf dengeli; Adım 10 parametreleri)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(**BLAST_HGB_PARAMS, class_weight="balanced", random_state=RANDOM_STATE)


def attr_probs(models: dict, X: np.ndarray) -> np.ndarray:
    """
    7 etiket modelinin olasılıkları (ATTR_PROB_COLS sırasıyla): cell_size için P(0) ve P(2), diğerleri için P(1).

    Parametreler:
        models: {etiket: model}.
        X: Yüksek çözünürlüklü öznitelikler.

    Döndürür:
        (n, 8) dizi.
    """
    out = []
    for a in LEUKEMIAATTRI_ATTRIBUTES:
        m = models[a]
        p = m.predict_proba(X)
        cls = list(m.classes_)
        if a == "cell_size":
            out += [p[:, cls.index(k)] if k in cls else np.zeros(len(X)) for k in (0, 2)]
        else:
            out.append(p[:, cls.index(1)] if 1 in cls else np.zeros(len(X)))
    return np.column_stack(out)


def fit_attr_models(cells: pd.DataFrame, cols: list[str]) -> dict:
    """
    7 morfolojik etiket için birer model (yalnızca o etiketi olan hücreler; tüm hücre tipleri).

    Parametreler:
        cells: Eğitim hücreleri.
        cols: Girdi öznitelikleri.

    Döndürür:
        {etiket: model}.
    """
    models = {}
    for a in LEUKEMIAATTRI_ATTRIBUTES:
        sub = cells[cells[a].notna()]
        models[a] = attr_model().fit(sub[cols].to_numpy(np.float64), sub[a].astype(int).to_numpy())
    return models


def inner_attr_oof(train_cells: pd.DataFrame, train_blasts: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """
    Eğitim blastları için sızıntısız etiket olasılıkları: eğitim hastaları BLAST_INNER_FOLDS gruba ayrılır, her grubun
    blastları o grubun hastaları HARİÇ eğitilen etiket modelleriyle tahmin edilir.

    Parametreler:
        train_cells: Eğitim hastalarının tüm hücreleri (etiket modelleri için).
        train_blasts: Eğitim blastları.
        cols: Girdi öznitelikleri.

    Döndürür:
        (blast sayısı, 8) katlar dışı olasılık.
    """
    from sklearn.model_selection import GroupKFold

    out = np.zeros((len(train_blasts), len(ATTR_PROB_COLS)))
    patients = np.asarray(sorted(train_cells["hasta"].unique()))
    for _, val_idx in GroupKFold(n_splits=BLAST_INNER_FOLDS).split(patients, groups=patients):
        val_p = set(patients[val_idx])
        models = fit_attr_models(train_cells[~train_cells["hasta"].isin(val_p)], cols)
        mask = train_blasts["hasta"].isin(val_p).to_numpy()
        out[mask] = attr_probs(models, train_blasts.loc[mask, cols].to_numpy(np.float64))
    return out


class BlastTypeModel:
    """
    Blast tipi modeli (ALL / AML): yapılandırmaya göre girdi (Adım 10 öznitelikleri, yüksek çözünürlüklü öznitelikler,
    tahmin edilen 7 morfolojik etiket olasılığı ya da bunların birleşimi) → sınıflandırıcı. Girdisi yüksek
    çözünürlüklü (ve gerekirse Adım 10) öznitelik tablosudur.
    """

    def __init__(self, config: str, classifier: str, cols: dict):
        """
        Parametreler:
            config: CONFIGS anahtarı.
            classifier: "hgb", "svm", "lr".
            cols: feature_sets çıktısı.
        """
        self.config, self.classifier, self.cols = config, classifier, cols
        self.attr_models, self.model = None, None

    def uses_attrs(self) -> bool:
        """İki aşamalı mı (d, e)."""
        return self.config.startswith(("d_", "e_"))

    def base_cols(self) -> list[str]:
        """Doğrudan girdi öznitelikleri (iki aşamalı d'de yok)."""
        return {"a_adim10": self.cols["adim10"], "d_iki_asama": []}.get(self.config, self.cols["yuksek"])

    def design(self, df: pd.DataFrame, attr: np.ndarray | None) -> np.ndarray:
        """
        Sınıflandırıcı girdisini kurar.

        Parametreler:
            df: Hücre tablosu.
            attr: Etiket olasılıkları (iki aşamalıda) veya None.

        Döndürür:
            Girdi matrisi.
        """
        parts = [df[self.base_cols()].to_numpy(np.float64)] if self.base_cols() else []
        if self.uses_attrs():
            parts.append(attr)
        return np.hstack(parts)

    def fit(self, train_cells: pd.DataFrame, train_blasts: pd.DataFrame, oof_attr: np.ndarray | None = None):
        """
        Eğitir. İki aşamalıda etiket modelleri eğitim hastalarının tüm etiketli hücreleriyle, ikinci aşama ise
        katlar dışı etiket olasılıklarıyla (verilmezse inner_attr_oof hesaplanır) eğitilir.

        Parametreler:
            train_cells: Eğitim hastalarının tüm hücreleri.
            train_blasts: Eğitim blastları (y sütunlu).
            oof_attr: Önceden hesaplanmış katlar dışı etiket olasılıkları.

        Döndürür:
            self.
        """
        attr = None
        if self.uses_attrs():
            self.attr_models = fit_attr_models(train_cells, self.cols["yuksek"])
            attr = oof_attr if oof_attr is not None else inner_attr_oof(train_cells, train_blasts, self.cols["yuksek"])
        select = {"c_mi": "mi", "c_l1": "l1"}.get(self.config)
        self.model = make_classifier(self.classifier, select).fit(self.design(train_blasts, attr), train_blasts["y"].to_numpy())
        return self

    def attr_of(self, df: pd.DataFrame) -> np.ndarray | None:
        """Hücrelerin tahmin edilen 7 etiket olasılığı (iki aşamalıda) veya None."""
        return attr_probs(self.attr_models, df[self.cols["yuksek"]].to_numpy(np.float64)) if self.uses_attrs() else None

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """ALL yönünde sürekli skor."""
        return score_all(self.model, self.design(df, self.attr_of(df)))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Tahmin (1 = ALL, 0 = AML)."""
        return self.model.predict(self.design(df, self.attr_of(df)))


# ---------------------------------------------------------------------------
# 5) Ölçüler
# ---------------------------------------------------------------------------

def blast_metrics(df: pd.DataFrame, pred: np.ndarray, score: np.ndarray | None = None) -> dict:
    """
    Blast ALL/AML ölçüleri: dengeli doğruluk, iki sınıf duyarlılığı, AUC; hasta düzeyinde çoğunluk tipi doğruluğu
    (hastanın blastlarında çoğunluk tahmini = tanısı; eşitlik yanlış sayılır).

    Parametreler:
        df: Blast tablosu (y, hasta).
        pred: Tahmin (1 = ALL).
        score: ALL skoru (AUC için) veya None.

    Döndürür:
        Ölçü sözlüğü.
    """
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    y = df["y"].to_numpy()
    out = {"n_ALL": int(y.sum()), "n_AML": int((1 - y).sum()), "dengeli_dogruluk": balanced_accuracy_score(y, pred),
           "duyarlilik_ALL": float(pred[y == 1].mean()), "duyarlilik_AML": float(1 - pred[y == 0].mean())}
    out["auc"] = roc_auc_score(y, score) if score is not None and len(set(y)) == 2 else np.nan
    per = pd.DataFrame({"hasta": df["hasta"].to_numpy(), "y": y, "p": pred}).groupby("hasta").agg(y=("y", "first"), p=("p", "mean"))
    correct = ((per["p"] > 0.5) & (per["y"] == 1)) | ((per["p"] < 0.5) & (per["y"] == 0))
    out.update({"hasta_n": len(per), "hasta_dogru": int(correct.sum()), "hasta_dogruluk": float(correct.mean()),
                "hasta_dogru_ALL": int(correct[per["y"] == 1].sum()), "hasta_n_ALL": int((per["y"] == 1).sum()),
                "hasta_dogru_AML": int(correct[per["y"] == 0].sum()), "hasta_n_AML": int((per["y"] == 0).sum())})
    return out


def bootstrap(df: pd.DataFrame, pred: np.ndarray, score: np.ndarray, n: int = LEUKEMIAATTRI_BOOTSTRAP) -> pd.DataFrame:
    """
    Hasta düzeyi bootstrap güven aralığı (%95 yüzdelik): hastalar tanı içinde yerine koyarak çekilir (Adım 10 ile aynı).

    Parametreler:
        df: Blast tablosu.
        pred: Tahmin.
        score: Skor.
        n: Tekrar sayısı.

    Döndürür:
        olcu, deger, alt, ust tablosu.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    base = blast_metrics(df, pred, score)
    keys = ["dengeli_dogruluk", "duyarlilik_ALL", "duyarlilik_AML", "auc", "hasta_dogruluk"]
    by_patient = {h: np.flatnonzero(df["hasta"].to_numpy() == h) for h in df["hasta"].unique()}
    groups = [sorted(df.loc[df["y"] == v, "hasta"].unique()) for v in (1, 0)]
    samples = {k: [] for k in keys}
    for _ in range(n):
        parts, ids = [], []
        for g in groups:
            for h in rng.choice(g, len(g), replace=True):
                parts.append(by_patient[h])
                ids.append(np.full(len(by_patient[h]), len(ids)))   # iki kez çekilen hasta iki ayrı hasta sayılır
        idx = np.concatenate(parts)
        sub = df.iloc[idx].assign(hasta=np.concatenate(ids))
        m = blast_metrics(sub, pred[idx], score[idx])
        for k in keys:
            samples[k].append(m[k])
    return pd.DataFrame([{"olcu": k, "deger": base[k], "alt": float(np.nanpercentile(samples[k], 2.5)),
                          "ust": float(np.nanpercentile(samples[k], 97.5)), "n_tekrar": n} for k in keys])


# ---------------------------------------------------------------------------
# 6) Ön kayıtlı seçim kuralı
# ---------------------------------------------------------------------------

def write_rule() -> None:
    """
    Seçim kuralını outputs/blast_tipi/secim_kurali.csv'ye yazar. Kural zaten varsa veya deney sonucu varsa yazmaz
    (sonuçlara bakıldıktan sonra kural değiştirilemesin).
    """
    path = out_dir() / RULE_CSV
    if path.exists() or (out_dir() / FOLD_CSV).exists():
        print(f"Kural zaten yazılmış ya da deney başlamış; değiştirilmedi: {path}")
        return
    rows = [
        {"madde": "ölçü", "tanim": "LA-CV blast ALL/AML dengeli doğruluğu: LA TRAIN, hasta gruplu 5 kat (Adım 10 "
         "la_cv_katlari.csv), tüm katların katlar dışı tahminleri birleştirilerek (lenfoblast→ALL, miyeloblast→AML)"},
        {"madde": "seçim", "tanim": "adaylar (a, b, c_mi, c_l1, d, e) × (HGB, SVM, LR) içinde bu ölçüsü en yüksek olan"},
        {"madde": "eşitlik", "tanim": "fark < 0.001 ise girdi sayısı az olan; o da eşitse LR < SVM < HGB (daha basit)"},
        {"madde": "aday dışı", "tanim": "uzmanın gerçek 7 etiketi (üst sınır); test zamanında yok"},
        {"madde": "LA TEST", "tanim": "seçimde kullanılmaz; seçilen yalnızca bir kez değerlendirilir (Adım 10'da v4 için "
         "bir kez kullanıldı)"},
        {"madde": "belirgin kazanç (v5)", "tanim": f"LA-CV ≥ referans (a, en iyi sınıflandırıcı) + {BLAST_GAIN_MIN} VE LA "
         f"TEST %95 GA alt sınırı > v4'ün LA TEST blast dengeli doğruluğu ({BLAST_V4_LA_TEST}); değilse v5 kaydedilmez"},
        {"madde": "kayıt zamanı", "tanim": time.strftime("%Y-%m-%d %H:%M:%S")},
    ]
    save_csv(pd.DataFrame(rows), RULE_CSV)
    print(f"Kural yazıldı: {path}")


# ---------------------------------------------------------------------------
# 7) Deneyler (LA TRAIN, hasta gruplu 5 kat)
# ---------------------------------------------------------------------------

def attr_eval(models: dict, cells: pd.DataFrame, cols: list[str], fold: int) -> list[dict]:
    """
    Etiket modellerinin doğrulama hastalarındaki başarısı (her etiket için dengeli doğruluk ve AUC; tüm etiketli
    hücrelerde ve yalnızca blastlarda).

    Parametreler:
        models: {etiket: model}.
        cells: Doğrulama hastalarının hücreleri.
        cols: Girdi öznitelikleri.
        fold: Kat no.

    Döndürür:
        Satırlar.
    """
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    rows = []
    for a in LEUKEMIAATTRI_ATTRIBUTES:
        for subset, sub in (("tum_hucreler", cells), ("blastlar", cells[cells["etiket"].isin(["ALL", "AML"])])):
            sub = sub[sub[a].notna()]
            if sub.empty:
                continue
            y = sub[a].astype(int).to_numpy()
            p = models[a].predict_proba(sub[cols].to_numpy(np.float64))
            pred = np.asarray(models[a].classes_)[p.argmax(axis=1)]
            auc = np.nan
            if len(set(y)) > 1:
                auc = (roc_auc_score(y, p[:, list(models[a].classes_).index(1)]) if p.shape[1] == 2 and len(set(y)) == 2
                       else roc_auc_score(y, p, multi_class="ovr", labels=models[a].classes_) if p.shape[1] == len(set(y)) else np.nan)
            rows.append({"kat": fold, "etiket": a, "kume": subset, "n": len(y), "dengeli_dogruluk": balanced_accuracy_score(y, pred),
                         "dogruluk": float((pred == y).mean()), "auc": auc})
    return rows


def run_experiments() -> pd.DataFrame:
    """
    Tüm yapılandırmalar × sınıflandırıcılar, LA TRAIN hasta gruplu 5 kat. Her kattan sonra deney_katlari.csv
    güncellenir; katlar dışı skorlar data/processed/blast_tipi/cv_tahmin.csv'ye yazılır. İki aşamalı modellerin
    birinci aşaması (etiket modelleri ve iç katlar dışı olasılıklar) her katta bir kez hesaplanır ve d / e için
    paylaşılır.

    Döndürür:
        Özet tablo.
    """
    if not (out_dir() / RULE_CSV).exists():
        raise RuntimeError("Önce ön kayıtlı kuralı yazın: python -m src.blast_type kural")
    cells = load_data()
    cols = feature_sets(cells)
    train_all = cells[cells["la_bolum"] == "train"]
    blasts = blasts_of(cells, "train")
    if (cells.loc[cells["la_bolum"] == "test", "kat"] != -1).any() or (blasts["kat"] < 0).any():
        raise AssertionError("LA TEST hastası CV katlarında")
    print(f"Blastlar: {len(blasts)} (ALL {int(blasts['y'].sum())}, AML {int((1 - blasts['y']).sum())}), "
          f"{blasts['hasta'].nunique()} hasta; öznitelik: Adım 10 {len(cols['adim10'])}, yüksek {len(cols['yuksek'])}",
          flush=True)
    oof = {(c, k): (np.zeros(len(blasts)), np.zeros(len(blasts), int)) for c in [*CONFIGS, REFERENCE_CONFIG] for k in CLASSIFIERS}
    fold_rows, attr_rows, t0 = [], [], time.time()
    for fold in sorted(blasts["kat"].unique()):
        tr_b, va_b = blasts[blasts["kat"] != fold], blasts[blasts["kat"] == fold]
        va_idx = np.flatnonzero(blasts["kat"].to_numpy() == fold)
        tr_cells = train_all[train_all["kat"] != fold]
        ts = time.time()
        oof_attr = inner_attr_oof(tr_cells, tr_b, cols["yuksek"])
        attr_models = fit_attr_models(tr_cells, cols["yuksek"])
        attr_rows += attr_eval(attr_models, train_all[train_all["kat"] == fold], cols["yuksek"], fold)
        stage1 = time.time() - ts
        print(f"[kat {fold}] birinci aşama (7 etiket, iç {BLAST_INNER_FOLDS} kat): {stage1:.0f} sn", flush=True)
        for config in [*CONFIGS, REFERENCE_CONFIG]:
            for clf in CLASSIFIERS:
                ts = time.time()
                if config == REFERENCE_CONFIG:
                    X = lambda d: d[LEUKEMIAATTRI_ATTRIBUTES].fillna(-1).to_numpy(np.float64)  # noqa: E731
                    model = make_classifier(clf).fit(X(tr_b), tr_b["y"].to_numpy())
                    s, p = score_all(model, X(va_b)), model.predict(X(va_b))
                else:
                    model = BlastTypeModel(config, clf, cols)
                    if model.uses_attrs():
                        model.attr_models = attr_models
                        select = None
                        model.model = make_classifier(clf, select).fit(model.design(tr_b, oof_attr), tr_b["y"].to_numpy())
                    else:
                        model.fit(tr_cells, tr_b)
                    s, p = model.score(va_b), model.predict(va_b)
                oof[(config, clf)][0][va_idx], oof[(config, clf)][1][va_idx] = s, p
                m = blast_metrics(va_b, p, s)
                secs = time.time() - ts + (stage1 if config.startswith(("d_", "e_")) else 0)
                fold_rows.append({"yapilandirma": config, "siniflandirici": clf, "kat": fold, **m, "sure_sn": round(secs, 1)})
                print(f"  [kat {fold}] {config:<18} {clf:<3} dengeli {m['dengeli_dogruluk']:.3f} auc {m['auc']:.3f} "
                      f"({secs:.0f} sn)", flush=True)
        save_csv(pd.DataFrame(fold_rows), FOLD_CSV)
        save_csv(pd.DataFrame(attr_rows), "oznitelik_etiketi_katlari.csv")
        print(f"[kat {fold}] bitti; toplam {(time.time() - t0) / 60:.1f} dk", flush=True)
    pred_rows = []
    for (config, clf), (s, p) in oof.items():
        pred_rows.append(pd.DataFrame({"kutu_id": blasts["kutu_id"], "hasta": blasts["hasta"], "y": blasts["y"],
                                       "kat": blasts["kat"], "yapilandirma": config, "siniflandirici": clf, "skor": s, "tahmin": p}))
    save_csv(pd.concat(pred_rows), "cv_tahmin.csv", processed=True)
    attr = pd.DataFrame(attr_rows).groupby(["etiket", "kume"]).agg(
        n=("n", "sum"), dengeli_dogruluk=("dengeli_dogruluk", "mean"), dengeli_dogruluk_std=("dengeli_dogruluk", "std"),
        dogruluk=("dogruluk", "mean"), auc=("auc", "mean")).reset_index()
    save_csv(attr, ATTR_CSV)
    return run_summary()


def run_summary() -> pd.DataFrame:
    """
    Katlar dışı tahminlerden özet: birleşik dengeli doğruluk, AUC, hasta düzeyi; katlar arası std; süre. Ön kayıtlı
    kuralla seçimi işaretler.

    Döndürür:
        outputs/blast_tipi/deney_sonuclari.csv tablosu.
    """
    pred = pd.read_csv(proc_dir() / "cv_tahmin.csv")
    folds = pd.read_csv(out_dir() / FOLD_CSV)
    cells = load_data()
    cols = feature_sets(cells)
    n_inputs = {"a_adim10": len(cols["adim10"]), "b_yuksek": len(cols["yuksek"]), "c_mi": BLAST_MI_K, "c_l1": np.nan,
                "d_iki_asama": len(ATTR_PROB_COLS), "e_iki_asama_ve_b": len(cols["yuksek"]) + len(ATTR_PROB_COLS),
                REFERENCE_CONFIG: len(LEUKEMIAATTRI_ATTRIBUTES)}
    rows = []
    for (config, clf), g in pred.groupby(["yapilandirma", "siniflandirici"], sort=False):
        m = blast_metrics(g, g["tahmin"].to_numpy(), g["skor"].to_numpy())
        f = folds[(folds["yapilandirma"] == config) & (folds["siniflandirici"] == clf)]
        rows.append({"yapilandirma": config, "ad": CONFIGS.get(config, "Üst sınır: uzmanın gerçek 7 etiketi"),
                     "siniflandirici": clf, "aday": config != REFERENCE_CONFIG, "girdi_sayisi": n_inputs[config], **m,
                     "kat_dengeli_ort": f["dengeli_dogruluk"].mean(), "kat_dengeli_std": f["dengeli_dogruluk"].std(),
                     "sure_sn": f["sure_sn"].sum()})
    table = pd.DataFrame(rows)
    order = {"lr": 0, "svm": 1, "hgb": 2}
    cand = table[table["aday"]].assign(o=lambda t: t["siniflandirici"].map(order))
    best = cand["dengeli_dogruluk"].max()
    tied = cand[cand["dengeli_dogruluk"] >= best - 0.001].sort_values(["girdi_sayisi", "o"], na_position="last")
    table["secilen"] = (table["yapilandirma"] == tied.iloc[0]["yapilandirma"]) & (table["siniflandirici"] == tied.iloc[0]["siniflandirici"])
    save_csv(table, SUMMARY_CSV)
    show = table[["yapilandirma", "siniflandirici", "dengeli_dogruluk", "kat_dengeli_std", "auc", "hasta_dogru", "hasta_n",
                  "sure_sn", "secilen"]]
    print(show.round(3).to_string(index=False))
    return table


def chosen() -> tuple[str, str]:
    """Ön kayıtlı kuralla seçilen (yapılandırma, sınıflandırıcı)."""
    t = pd.read_csv(out_dir() / SUMMARY_CSV)
    row = t[t["secilen"]].iloc[0]
    return row["yapilandirma"], row["siniflandirici"]


# ---------------------------------------------------------------------------
# 8) Öznitelik önemi
# ---------------------------------------------------------------------------

FEATURE_GROUPS = {"nc": "N/C oranı", "sekil": "Şekil (çekirdek, hücre)", "renk": "Renk (Lab, HSV)",
                  "bazofili": "Sitoplazma bazofilisi", "kromatin": "Kromatin dokusu", "nukleol": "Nükleol",
                  "sitdoku": "Sitoplazma dokusu, granül, vakuol"}


def group_of(col: str) -> str:
    """
    Yüksek çözünürlüklü özniteliğin grubu (yc_<grup>_...); renk içinde sitoplazmaya ait olanlar ayrıca işaretlenmez.

    Parametreler:
        col: Sütun adı.

    Döndürür:
        FEATURE_GROUPS anahtarı.
    """
    return col.split("_")[1]


def run_importance() -> None:
    """
    Öznitelik önemi (yalnızca LA TRAIN):
    1) Tek değişkenli AUC (blastlarda ALL'ı AML'den ayırma; yönden bağımsız max(AUC, 1 − AUC)) ve grubu.
    2) Grup ablasyonu: seçilen sınıflandırıcıyla (b) özniteliklerinden bir grup çıkarılınca ve yalnızca o grup
       kullanılınca LA-CV dengeli doğruluğu.
    3) İki aşamalı model seçildiyse ikinci aşamada her etiketin permütasyon önemi.
    Yazılan: oznitelik_auc.csv, grup_ablasyonu.csv (+ iki_asama_onem.csv).
    """
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    t0 = time.time()
    cells = load_data()
    cols = feature_sets(cells)
    blasts = blasts_of(cells, "train")
    config, clf = chosen()
    y = blasts["y"].to_numpy()
    rows = []
    for c in cols["yuksek"] + cols["adim10"]:
        v = blasts[c].to_numpy(np.float64)
        ok = np.isfinite(v)
        if ok.sum() < 50 or len(set(y[ok])) < 2:
            continue
        auc = roc_auc_score(y[ok], v[ok])
        rows.append({"oznitelik": c, "set": "yuksek" if c.startswith("yc_") else "adim10",
                     "grup": group_of(c) if c.startswith("yc_") else c.split("_")[0], "auc_ALL": auc,
                     "ayirma_auc": max(auc, 1 - auc), "yon": "ALL'da yüksek" if auc >= 0.5 else "AML'de yüksek",
                     "ort_ALL": float(np.nanmean(v[y == 1])), "ort_AML": float(np.nanmean(v[y == 0])), "eksik_orani": float(1 - ok.mean())})
    auc = pd.DataFrame(rows).sort_values("ayirma_auc", ascending=False)
    save_csv(auc, "oznitelik_auc.csv")
    print(auc.head(20).round(3).to_string(index=False), flush=True)

    ab_clf = clf
    groups = sorted({group_of(c) for c in cols["yuksek"]})
    ab_rows = []
    folds = blasts["kat"].to_numpy()
    for mode in ["tumu"] + [f"cikar:{g}" for g in groups] + [f"yalniz:{g}" for g in groups]:
        if mode == "tumu":
            use = cols["yuksek"]
        elif mode.startswith("cikar:"):
            use = [c for c in cols["yuksek"] if group_of(c) != mode[6:]]
        else:
            use = [c for c in cols["yuksek"] if group_of(c) == mode[7:]]
        ts = time.time()
        pred = np.zeros(len(blasts), int)
        for k in sorted(set(folds)):
            tr, va = folds != k, folds == k
            m = make_classifier(ab_clf).fit(blasts.loc[tr, use].to_numpy(np.float64), y[tr])
            pred[va] = m.predict(blasts.loc[va, use].to_numpy(np.float64))
        ab_rows.append({"siniflandirici": ab_clf, "kume": mode, "oznitelik_sayisi": len(use),
                        "dengeli_dogruluk": balanced_accuracy_score(y, pred), "sure_sn": round(time.time() - ts, 1)})
        print(f"  ablasyon {mode:<20} ({len(use)}) {ab_rows[-1]['dengeli_dogruluk']:.3f}", flush=True)
    save_csv(pd.DataFrame(ab_rows), "grup_ablasyonu.csv")

    if config.startswith(("d_", "e_")):
        # Hız için birinci aşama olasılıkları train_attr_oof'tan (hasta katlarının katlar dışı tahmini, önbellekli;
        # her kat yeniden eğitilseydi ~75 dk). Doğrulama katının olasılıkları o kat hariç eğitilen etiket
        # modellerinden gelir; ikinci aşamanın eğitim girdileri ise doğrulama hastalarını görmüş etiket modellerinden
        # gelebilir: yalnızca önem analizi için kabul edilen yaklaşıklık (CV skorları run_experiments'teki tam düzenden).
        attr = train_attr_oof(cells)
        imp_rows = []
        for k in sorted(set(folds)):
            tr, va = folds != k, folds == k
            m2 = make_classifier(clf).fit(attr[tr], y[tr])
            base = balanced_accuracy_score(y[va], m2.predict(attr[va]))
            rng = np.random.default_rng(RANDOM_STATE)
            for j, name in enumerate(ATTR_PROB_COLS):
                drops = []
                for _ in range(20):
                    Xp = attr[va].copy()
                    Xp[:, j] = rng.permutation(Xp[:, j])
                    drops.append(base - balanced_accuracy_score(y[va], m2.predict(Xp)))
                imp_rows.append({"kat": k, "girdi": name, "dusus": float(np.mean(drops))})
        imp = pd.DataFrame(imp_rows).groupby("girdi")["dusus"].agg(["mean", "std"]).reset_index()
        if clf == "lr":
            coef = make_classifier(clf).fit(attr, y)[-1].coef_[0]
            imp = imp.merge(pd.DataFrame({"girdi": ATTR_PROB_COLS, "lr_katsayi_ALL": coef}), on="girdi")
        imp = imp.sort_values("mean", ascending=False)
        save_csv(imp, "iki_asama_onem.csv")
        print(imp.round(3).to_string(index=False))
    print(f"Önem: {(time.time() - t0) / 60:.1f} dk")


# ---------------------------------------------------------------------------
# 9) Son: LA TEST (bir kez), dış tipleme, v5
# ---------------------------------------------------------------------------

def fit_final(cells: pd.DataFrame, config: str, clf: str) -> BlastTypeModel:
    """
    Seçilen yapılandırmayı LA TRAIN'in tamamıyla eğitir (iki aşamalıda ikinci aşama LA-CV hasta katlarının katlar
    dışı etiket olasılıklarıyla).

    Parametreler:
        cells: load_data çıktısı.
        config: Yapılandırma.
        clf: Sınıflandırıcı.

    Döndürür:
        Eğitilmiş BlastTypeModel.
    """
    cols = feature_sets(cells)
    train_cells = cells[cells["la_bolum"] == "train"]
    blasts = blasts_of(cells, "train")
    model = BlastTypeModel(config, clf, cols)
    oof = train_attr_oof(cells) if model.uses_attrs() else None
    return model.fit(train_cells, blasts, oof)


def train_attr_oof(cells: pd.DataFrame) -> np.ndarray:
    """
    LA TRAIN blastlarının katlar dışı 7 etiket olasılıkları: her hasta katının blastları, o kat HARİÇ eğitilen etiket
    modelleriyle tahmin edilir. data/processed/blast_tipi/egitim_etiket_oof.csv'de önbelleklenir (kutu_id ile).

    Parametreler:
        cells: load_data çıktısı.

    Döndürür:
        (TRAIN blast sayısı, 8) dizi; blasts_of(cells, "train") sırasıyla.
    """
    blasts = blasts_of(cells, "train")
    path = proc_dir() / "egitim_etiket_oof.csv"
    if path.exists():
        return pd.read_csv(path).set_index("kutu_id").loc[blasts["kutu_id"], ATTR_PROB_COLS].to_numpy(np.float64)
    cols = feature_sets(cells)
    train_cells = cells[cells["la_bolum"] == "train"]
    oof = np.zeros((len(blasts), len(ATTR_PROB_COLS)))
    for k in sorted(blasts["kat"].unique()):
        ts = time.time()
        m = fit_attr_models(train_cells[train_cells["kat"] != k], cols["yuksek"])
        va = blasts["kat"].to_numpy() == k
        oof[va] = attr_probs(m, blasts.loc[va, cols["yuksek"]].to_numpy(np.float64))
        print(f"  etiket olasılıkları, kat {k}: {time.time() - ts:.0f} sn", flush=True)
    pd.DataFrame(oof, columns=ATTR_PROB_COLS).assign(kutu_id=blasts["kutu_id"].to_numpy()).to_csv(path, index=False)
    return oof


def external_items() -> list[tuple[str, str, Path, float]]:
    """
    Dış tipleme görüntüleri: ALL-IDB2 ALL kırpımları (_1) ve Münih MYO (miyeloblast; Adım 9 örneklemi).
    Doğal eritrosit çapı küme medyanından (Adım 9 tahmini, 256 px uzayı → doğal boyut).

    Döndürür:
        (küme, kimlik, yol, doğal eritrosit çapı px) listesi.
    """
    from src.config import ALLIDB_DIR, MULTICENTER_DIR, MUNICH_DIR

    items = []
    for name, table, prefix, root, beklenen in (("ALL-IDB2 ALL", "allidb_goruntu.csv", "IDB2/", None, "ALL"),
                                                ("Münih MYO", "munich_goruntu.csv", "MYO/", MUNICH_DIR, "AML")):
        t = pd.read_csv(MULTICENTER_DIR / table)
        t = t[t["id"].str.startswith(prefix)]
        if prefix == "IDB2/":
            t = t[t["id"].str.endswith("_1.tif")]
            # Alt klasör derinliği kuruluma göre değişir (allidb_overlap ile aynı arama)
            found = {p.name: p for p in ALLIDB_DIR.glob("ALL_IDB2/**/*.tif")}
            paths = [found[i.split("/", 1)[1]] for i in t["id"]]
        else:
            paths = [root / i for i in t["id"]]
        size = cv2.imread(str(paths[0])).shape[:2]
        native = float(t["eritrosit_capi"].median()) * max(size) / 256
        items += [(name, i, p, native) for i, p in zip(t["id"], paths)]
    return items


def external_chunk(items: list[tuple[str, str, Path, float]], version: str = "v1") -> list[dict]:
    """
    Dış kırpımları çalışma ölçeğine küçültür (eritrosit BLAST_RBC_PX), renk normalize eder, merkez hücreyi ayırır ve
    öznitelik çıkarır.

    Parametreler:
        items: external_items öğeleri.
        version: Maske sürümü ("v1" Adım 11, "v2" Adım 12).

    Döndürür:
        Satırlar.
    """
    from src.blast_features import blast_features, segment_center
    from src.preprocessing import normalize_color
    from src.utils import load_image

    rows = []
    for name, image_id, path, native in items:
        rgb = load_image(path)
        s = min(1.0, BLAST_RBC_PX / native)   # yalnızca küçültme
        if s < 1:
            rgb = cv2.resize(rgb, (round(rgb.shape[1] * s), round(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)
        rgb = normalize_color(rgb, np.ones(rgb.shape[:2], bool))
        rbc = native * s
        seg = segment_center(rgb, rbc, version=version)
        base = {"kume": name, "id": image_id, "olcek": s, "eritrosit_px": rbc}
        rows.append({**base, "meta_yc_cekirdek_yok": seg is None, **(blast_features(rgb, seg, rbc) if seg else {})})
    return rows


def run_external(model: BlastTypeModel) -> pd.DataFrame:
    """
    ALL-IDB2 ALL ve Münih MYO blastlarında tipleme oranı (yalnızca ek bilgi: başka laboratuvar ve çözünürlük; model
    bunları görmedi). Model Adım 10 özniteliği istiyorsa dış tiplemesi yapılmaz.

    Parametreler:
        model: Son model.

    Döndürür:
        kume, n, ALL_orani, AML_orani, beklenen_dogru tablosu.
    """
    from src.leukemiaattri import run_parallel

    if model.config == "a_adim10":
        return pd.DataFrame()
    path = proc_dir() / "dis_hucre.csv"
    if path.exists():
        ext = pd.read_csv(path)
    else:
        items = external_items()
        print(f"Dış tipleme: {len(items)} kırpım", flush=True)
        ext = pd.DataFrame(run_parallel(external_chunk, items, "dış"))
        ext.to_csv(path, index=False, encoding="utf-8")
    ok = ext[~ext["meta_yc_cekirdek_yok"].astype(bool)].copy()
    ok["tahmin"] = model.predict(ok)
    rows = []
    for name, g in ext.groupby("kume"):
        got = ok[ok["kume"] == name]
        expected = 1 if "ALL" in name else 0
        rows.append({"kume": name, "goruntu": len(g), "hucre_bulunan": len(got), "olcek": float(g["olcek"].median()),
                     "ALL_orani": float(got["tahmin"].mean()), "AML_orani": float(1 - got["tahmin"].mean()),
                     "beklenen": "ALL" if expected else "AML",
                     "beklenen_dogru": float((got["tahmin"] == expected).mean()),
                     "nc_medyan": float(got["yc_nc_alan_orani"].median())})
    return pd.DataFrame(rows)


def run_final() -> None:
    """
    Seçilen yapılandırma → LA TEST (BİR KEZ; sonuç dosyası varsa yeniden çalışmaz), hasta düzeyi bootstrap; ALL-IDB2 /
    Münih MYO tiplemesi; ön kayıtlı belirgin kazanç koşulu sağlanırsa v5 kaydı.
    """
    from src.classifier import save_model

    if (out_dir() / TEST_CSV).exists():
        print(f"LA TEST zaten değerlendirildi ({TEST_CSV}); yeniden çalıştırılmaz.")
        return
    t0 = time.time()
    cells = load_data()
    config, clf = chosen()
    model = fit_final(cells, config, clf)
    test = blasts_of(cells, "test")
    if (test["kat"] != -1).any():
        raise AssertionError("LA TEST hastası eğitim katlarında")
    score, pred = model.score(test), model.predict(test)
    metrics = blast_metrics(test, pred, score)
    ci = bootstrap(test, pred, score)
    save_csv(pd.DataFrame([{"yapilandirma": config, "siniflandirici": clf, **metrics, "kayit": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "not": "LA TEST Adım 10'da v4 için bir kez kullanıldı; bu ikinci ve son kullanım"}]), TEST_CSV)
    save_csv(ci, "la_test_ga.csv")
    per = pd.DataFrame({"hasta": test["hasta"], "tani": test["tani"], "y": test["y"], "tahmin": pred}).groupby(["hasta", "tani"]).agg(
        blast=("y", "size"), tahmin_ALL=("tahmin", "sum")).reset_index()
    per["tahmin_AML"] = per["blast"] - per["tahmin_ALL"]
    per["cogunluk"] = np.where(per["tahmin_ALL"] > per["tahmin_AML"], "ALL", np.where(per["tahmin_ALL"] < per["tahmin_AML"], "AML", "eşit"))
    save_csv(per, "la_test_hasta.csv")
    save_csv(pd.DataFrame({"kutu_id": test["kutu_id"], "hasta": test["hasta"], "y": test["y"], "skor": score, "tahmin": pred}),
             "la_test_tahmin.csv", processed=True)
    print(f"LA TEST ({config}, {clf}): " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items()))
    print(ci.round(3).to_string(index=False))

    ext = run_external(model)
    if not ext.empty:
        save_csv(ext, "dis_tipleme.csv")
        print(ext.round(3).to_string(index=False))

    summary = pd.read_csv(out_dir() / SUMMARY_CSV)
    ref = summary.loc[(summary["yapilandirma"] == "a_adim10"), "dengeli_dogruluk"].max()
    cv = summary.loc[summary["secilen"], "dengeli_dogruluk"].iat[0]
    low = ci.loc[ci["olcu"] == "dengeli_dogruluk", "alt"].iat[0]
    gain = bool(cv >= ref + BLAST_GAIN_MIN and low > BLAST_V4_LA_TEST)
    decision = {"LA_CV_secilen": cv, "LA_CV_referans_a": ref, "kosul_cv": cv >= ref + BLAST_GAIN_MIN,
                "LA_TEST_GA_alt": low, "v4_LA_TEST": BLAST_V4_LA_TEST, "kosul_test": low > BLAST_V4_LA_TEST,
                "belirgin_kazanc": gain, "v5_kaydedildi": False}
    if gain:
        meta = {"model": f"blast_tipi_{clf}", "yapilandirma": config, "siniflandirici": clf, "birinci_asama": "losemi_siniflandirici_v4_kalibre",
                "girdi": "yüksek çözünürlüklü öznitelikler (src.blast_features; eritrosit 30 px, uzman kutusu veya merkez hücre)",
                "oznitelikler": model.cols["yuksek"] if config != "a_adim10" else model.cols["adim10"],
                "la_cv": cv, "la_test": metrics, "varsayilan_model_degil": True,
                "kullanim": "v4 hücreyi ALL veya AML (anormal) tiplerse tip bu modelden alınır; anormal olasılığı v4'ten"}
        save_model({"blast_tipi": model, "birinci_asama": "losemi_siniflandirici_v4_kalibre"}, BLAST_MODEL_FILE, meta)
        decision["v5_kaydedildi"] = True
    save_csv(pd.DataFrame([decision]), "v5_karari.csv")
    print(f"Belirgin kazanç: {gain} ({decision}); süre {(time.time() - t0) / 60:.1f} dk")


# ---------------------------------------------------------------------------
# 10) Görseller (outputs/blast_tipi/; görüntü İÇERMEZ)
# ---------------------------------------------------------------------------

# Kategorik renkler sabit sırayla (dataviz varsayılan paleti, açık tema 1-3. slot): sınıflandırıcı kimliği.
SERIES = ["#257de0", "#f47230", "#00b894"]
NEUTRAL = "#9a9890"


def plot_experiments() -> None:
    """
    LA-CV blast ALL/AML dengeli doğruluğu: yapılandırma × sınıflandırıcı, kat std hata çubuğu → deney_sonuclari.png.
    """
    import matplotlib.pyplot as plt

    from src.dataset import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY
    from src.multicenter import style_axis
    from src.utils import save_figure

    t = pd.read_csv(out_dir() / SUMMARY_CSV)
    configs = [*CONFIGS, REFERENCE_CONFIG]
    labels = [*CONFIGS.values(), "Üst sınır: uzmanın gerçek 7 etiketi (aday değil)"]
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor=SURFACE)
    h = 0.26
    for k, clf in enumerate(CLASSIFIERS):
        sub = t[t["siniflandirici"] == clf].set_index("yapilandirma").reindex(configs)
        y = np.arange(len(configs))[::-1] + (1 - k) * h
        ax.barh(y, sub["dengeli_dogruluk"], h * 0.85, color=SERIES[k], label=CLASSIFIER_NAMES[clf])
        ax.errorbar(sub["dengeli_dogruluk"], y, xerr=sub["kat_dengeli_std"], fmt="none", ecolor=TEXT_SECONDARY,
                    elinewidth=0.6, capsize=1.5)
        for yy, v, sel in zip(y, sub["dengeli_dogruluk"], sub["secilen"].fillna(False)):
            ax.text(v + 0.012, yy, f"{v:.3f}" + ("  ← seçilen" if sel else ""), va="center", fontsize=6.5,
                    color=TEXT_PRIMARY, fontweight="bold" if sel else "normal")
    ax.axvline(0.5, color=TEXT_SECONDARY, lw=0.8, ls=":")
    ax.text(0.5, len(configs) - 0.35, " şans", fontsize=7, color=TEXT_SECONDARY)
    ax.set_yticks(np.arange(len(configs))[::-1], labels, fontsize=7.5)
    ax.set_xlim(0.4, 1.08)
    ax.set_xlabel("LA-CV blast ALL/AML dengeli doğruluğu (hasta gruplu 5 kat; çubuk: katlar arası std)", fontsize=8,
                  color=TEXT_SECONDARY)
    ax.set_title("Adım 11: blast tipi ayrımı, LeukemiaAttri TRAIN", fontsize=9, color=TEXT_PRIMARY, loc="left", pad=22)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    style_axis(ax)
    fig.tight_layout()
    save_figure(fig, OUT_STAGE, "deney_sonuclari")


def plot_importance(top: int = 20) -> None:
    """
    Sol: en ayırt edici yüksek çözünürlüklü öznitelikler (tek değişkenli AUC). Sağ: grup ablasyonu (yalnız grup /
    grup çıkarılınca) → oznitelik_onemi.png.

    Parametreler:
        top: Gösterilecek öznitelik sayısı.
    """
    import matplotlib.pyplot as plt

    from src.dataset import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY
    from src.multicenter import style_axis
    from src.utils import save_figure

    auc = pd.read_csv(out_dir() / "oznitelik_auc.csv")
    auc = auc[auc["set"] == "yuksek"].head(top).iloc[::-1]
    ab = pd.read_csv(out_dir() / "grup_ablasyonu.csv")
    full = ab.loc[ab["kume"] == "tumu", "dengeli_dogruluk"].iat[0]
    groups = sorted({k.split(":")[1] for k in ab["kume"] if ":" in k})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.4), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.25, 1]})
    a1.barh(np.arange(len(auc)), auc["ayirma_auc"], 0.7, color=SERIES[0])
    names = [f"{o[3:]}  ({'ALL↑' if y.startswith('ALL') else 'AML↑'})" for o, y in zip(auc["oznitelik"], auc["yon"])]
    a1.set_yticks(np.arange(len(auc)), names, fontsize=6.5)
    for i, v in enumerate(auc["ayirma_auc"]):
        a1.text(v + 0.004, i, f"{v:.2f}", va="center", fontsize=6, color=TEXT_PRIMARY)
    a1.set_xlim(0.5, max(0.8, auc["ayirma_auc"].max() + 0.05))
    a1.set_xlabel("Tek değişkenli AUC (blastlar, LA TRAIN; yönden bağımsız)", fontsize=8, color=TEXT_SECONDARY)
    a1.set_title(f"En ayırt edici {top} öznitelik", fontsize=9, color=TEXT_PRIMARY, loc="left")
    y = np.arange(len(groups))[::-1]
    for k, (mode, lab) in enumerate((("yalniz", "Yalnız bu grup"), ("cikar", "Bu grup çıkarılınca"))):
        v = [ab.loc[ab["kume"] == f"{mode}:{g}", "dengeli_dogruluk"].iat[0] for g in groups]
        a2.barh(y + (0.5 - k) * 0.36, v, 0.32, color=SERIES[k], label=lab)
        for yy, vv in zip(y + (0.5 - k) * 0.36, v):
            a2.text(vv + 0.004, yy, f"{vv:.3f}", va="center", fontsize=6, color=TEXT_PRIMARY)
    a2.axvline(full, color=TEXT_PRIMARY, lw=0.8, ls="--")
    a2.text(full, len(groups) - 0.4, f" tüm öznitelikler {full:.3f}", fontsize=6.5, color=TEXT_PRIMARY)
    a2.axvline(0.5, color=TEXT_SECONDARY, lw=0.8, ls=":")
    a2.set_yticks(y, [FEATURE_GROUPS.get(g, g) for g in groups], fontsize=7)
    a2.set_xlim(0.45, max(0.85, full + 0.1))
    clf = ab["siniflandirici"].iat[0]
    a2.set_xlabel(f"LA-CV dengeli doğruluk ({CLASSIFIER_NAMES[clf]}, (b) öznitelikleri)", fontsize=8, color=TEXT_SECONDARY)
    a2.set_title("Öznitelik grubu ablasyonu", fontsize=9, color=TEXT_PRIMARY, loc="left", pad=20)
    a2.legend(fontsize=7, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    for a in (a1, a2):
        style_axis(a)
    fig.tight_layout()
    save_figure(fig, OUT_STAGE, "oznitelik_onemi")


def plot_attributes() -> None:
    """
    7 morfolojik etiketin yüksek çözünürlüklü özniteliklerden tahmini (LA-CV dengeli doğruluk; tüm hücreler ve
    blastlar) → etiket_tahmini.png.
    """
    import matplotlib.pyplot as plt

    from src.dataset import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY
    from src.multicenter import style_axis
    from src.utils import save_figure

    t = pd.read_csv(out_dir() / ATTR_CSV)
    attrs = LEUKEMIAATTRI_ATTRIBUTES
    fig, ax = plt.subplots(figsize=(8.5, 3.9), facecolor=SURFACE)
    y = np.arange(len(attrs))[::-1]
    for k, (kume, lab) in enumerate((("tum_hucreler", "Tüm etiketli hücreler"), ("blastlar", "Yalnız blastlar"))):
        sub = t[t["kume"] == kume].set_index("etiket").reindex(attrs)
        yy = y + (0.5 - k) * 0.36
        ax.barh(yy, sub["dengeli_dogruluk"], 0.32, color=SERIES[k], label=lab)
        for a, v in zip(yy, sub["dengeli_dogruluk"]):
            ax.text(v + 0.005, a, f"{v:.2f}", va="center", fontsize=6.5, color=TEXT_PRIMARY)
    ax.axvline(0.5, color=TEXT_SECONDARY, lw=0.8, ls=":")
    ax.set_yticks(y, attrs, fontsize=7.5)
    ax.set_xlim(0.4, 1.05)
    ax.set_xlabel("Dengeli doğruluk (LA-CV, doğrulama hastaları; cell_size 3 sınıf)", fontsize=8, color=TEXT_SECONDARY)
    ax.set_title("İki aşamalı model, 1. aşama: uzman etiketlerinin tahmini", fontsize=9, color=TEXT_PRIMARY, loc="left", pad=20)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    style_axis(ax)
    fig.tight_layout()
    save_figure(fig, OUT_STAGE, "etiket_tahmini")


def plot_test() -> None:
    """
    LA TEST blast ALL/AML dengeli doğruluğu: Adım 10 modelleri (v2_kalibre, v3, v4) ve Adım 11 seçileni, hasta
    bootstrap %95 aralıklarıyla → la_test.png.
    """
    import matplotlib.pyplot as plt

    from src.dataset import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY
    from src.multicenter import style_axis
    from src.utils import save_figure

    prev = pd.read_csv(STAGE_OUTPUT_DIRS["leukemiaattri"] / "la_test_karsilastirma.csv")
    prev = prev[prev["olcu"] == "blast_dengeli_dogruluk"]
    ci = pd.read_csv(out_dir() / "la_test_ga.csv").set_index("olcu").loc["dengeli_dogruluk"]
    res = pd.read_csv(out_dir() / TEST_CSV).iloc[0]
    rows = [(f"{m} (Adım 10)", r["deger"], r["alt"], r["ust"]) for m, r in zip(prev["model"], prev.to_dict("records"))]
    rows.append((f"Adım 11: {res['yapilandirma']}, {CLASSIFIER_NAMES[res['siniflandirici']]}", ci["deger"], ci["alt"], ci["ust"]))
    fig, ax = plt.subplots(figsize=(8.5, 2.9), facecolor=SURFACE)
    y = np.arange(len(rows))[::-1]
    for yy, (lab, v, lo, hi) in zip(y, rows):
        color = SERIES[0] if lab.startswith("Adım 11") else NEUTRAL
        ax.barh(yy, v, 0.6, color=color)
        ax.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=TEXT_PRIMARY, elinewidth=0.7, capsize=2)
        ax.text(hi + 0.01, yy, f"{v:.3f}  [{lo:.2f}-{hi:.2f}]", va="center", fontsize=7, color=TEXT_PRIMARY)
    ax.axvline(0.5, color=TEXT_SECONDARY, lw=0.8, ls=":")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.5)
    ax.set_xlim(0.3, 1.1)
    ax.set_xlabel("LA TEST blast ALL/AML dengeli doğruluğu (hasta bootstrap %95 GA)", fontsize=8, color=TEXT_SECONDARY)
    ax.set_title("LeukemiaAttri TEST: 4 ALL + 5 AML hastası (laboratuvar v4 ve Adım 11 eğitiminde görüldü, hastalar görülmedi)",
                 fontsize=8.5, color=TEXT_PRIMARY, loc="left")
    style_axis(ax)
    fig.tight_layout()
    save_figure(fig, OUT_STAGE, "la_test")


def run_figures() -> None:
    """Adım 11 figürleri (görüntü içermez; mevcut tablolardan)."""
    plot_experiments()
    if (out_dir() / ATTR_CSV).exists():
        plot_attributes()
    if (out_dir() / "grup_ablasyonu.csv").exists():
        plot_importance()
    if (out_dir() / TEST_CSV).exists():
        plot_test()
    print(f"Figürler: {out_dir()}")


# ---------------------------------------------------------------------------
# Komut satırı
# ---------------------------------------------------------------------------

PARTS = {"hucre": run_cells, "kontrol": run_mask_check, "kural": write_rule, "deney": run_experiments,
         "ozet": run_summary, "onem": run_importance, "son": run_final, "gorseller": run_figures}


def main() -> None:
    """Komut satırı: python -m src.blast_type <bölüm>."""
    pd.set_option("display.width", 220)
    start = time.time()
    PARTS[sys.argv[1]]()
    print(f"\nToplam süre: {time.time() - start:.0f} sn")


if __name__ == "__main__":
    main()
