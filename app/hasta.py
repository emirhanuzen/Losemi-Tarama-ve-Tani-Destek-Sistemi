"""
Hasta modu yardımcıları: aynı hastanın birden çok görüntüsünün sonuçlarını birleştirme, deneysel hasta düzeyi blast
tipi (blast_tipi_v1) ve hasta düzeyi PDF rapor.

Bu modül yeni bir görüntü işleme veya sınıflandırma algoritması içermez. Kullanılan fonksiyonlar:
- Görüntü analizi: src.pipeline.run_pipeline (her görüntü ayrı; arayüzde önbellekli).
- Hasta risk skoru: src.risk_report.compute_risk, tüm görüntülerin hücre tablosu birleştirilerek (tek görüntüdeki
  tanımın aynısı: anormal hücre / toplam hücre).
- Blast tipi: src.blast_features.segment_center (v2 maskesi) + blast_features, Adım 12'deki ALL-IDB1 dış tiplemesiyle
  (src.patient_level.idb1_chunk) aynı yol: görüntü eritrosit 30 px ölçeğine küçültülür, renk normalize edilir, her
  blast adayının merkezinde 3 × d karelik kırpımda merkez hücre ayrılır; çekirdeği kırpım kenarına değen hücreler
  (ayrılamamış bitişik blastlar) dışlanır. Hücre P(ALL) ve birleştirme kayıtlı modelin kendisinden
  (PatientBlastModel.cell_proba ve patient_level.aggregate, model meta verisindeki "goruntu" yöntemi).
- PDF: src.risk_report'un stil, özet kutusu, lejant ve sayfa altlığı yardımcıları.
"""

import io
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from src.config import (
    BLAST_RBC_PX,
    CLASS_NAMES,
    IMAGE_SIZE,
    PATIENT_MODEL_FILE,
    PATIENT_THRESHOLD,
    SCALE_WARNING,
)

ABNORMAL = ("ALL", "AML")
# Arayüzde ve PDF'te deneysel bölümün yanında aynen gösterilen uyarı
EXPERIMENTAL_WARNING = ("Yalnızca LeukemiaAttri laboratuvarında, uzman işaretli hücrelerle doğrulandı (31 hastada 27 "
                        "doğru). Arayüzün kendi segmentasyonuyla ve başka laboratuvarlarda doğrulanmadı; AML yönüne "
                        "kayma bilinen bir sınırlamadır.")
EXPERIMENTAL_TITLE = "Baskın lösemi tipi (deneysel, hasta düzeyi)"
# Eritrosit çapı bu değerin altındaysa görüntü blast_tipi_v1'in eğitim ölçeğinden (30 px) düşük çözünürlüklüdür;
# büyütme yapılmaz (Adım 12 dış tiplemesiyle aynı: yalnızca küçültme), kullanıcıya not düşülür.
LOW_RES_RBC = 0.8 * BLAST_RBC_PX


# ---------------------------------------------------------------------------
# Hasta düzeyi birleştirme (risk)
# ---------------------------------------------------------------------------

def merged_cells(results: list[dict]) -> pd.DataFrame:
    """
    Görüntülerin hücre tablolarını tek tabloda birleştirir (görüntü sırası ve adı eklenir).

    Parametreler:
        results: run_pipeline çıktıları (görüntü sırasıyla).

    Döndürür:
        Hücre tablosu + goruntu_no (1'den), goruntu sütunları.
    """
    parts = [r["hucreler"].assign(goruntu_no=i + 1, goruntu=r["goruntu_adi"]) for i, r in enumerate(results)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def patient_risk(results: list[dict]) -> dict:
    """
    Hasta düzeyi risk: tüm görüntülerdeki hücreler tek havuzda (src.risk_report.compute_risk, tek görüntüyle aynı
    tanım ve aynı model eşikleri).

    Parametreler:
        results: Aynı modelle yapılmış run_pipeline çıktıları.

    Döndürür:
        compute_risk sözlüğü + goruntu_sayisi, hucresiz_goruntu, geri_donus_goruntu, olcek_guvenilmez (ölçek tahmini
        güvenilmez görüntülerin numaraları).
    """
    from src.risk_report import compute_risk

    cells = merged_cells(results)
    fallback = [r["segmentasyon"]["geri_donus"] for r in results]
    method = "otsu" if all(fallback) else "kmeans"
    unsure = [str(i) for i, r in enumerate(results, start=1) if not r["segmentasyon"]["olcek_guvenilir"]]
    warning = f"{SCALE_WARNING} (Görüntü {', '.join(unsure)})" if unsure else None
    risk = compute_risk(cells, method, any(fallback), results[0]["model"]["esikler"], warning)
    risk["olcek_guvenilmez"] = [int(i) for i in unsure]
    risk["goruntu_sayisi"] = len(results)
    risk["hucresiz_goruntu"] = sum(r["hucreler"].empty for r in results)
    risk["geri_donus_goruntu"] = int(sum(fallback))
    return risk


def image_table(results: list[dict], blast: dict | None = None) -> pd.DataFrame:
    """
    Görüntü başına sonuç tablosu.

    Parametreler:
        results: run_pipeline çıktıları.
        blast: patient_blast_type çıktısı (verilirse görüntü başına blast sayısı ve ortalama P(ALL) eklenir).

    Döndürür:
        No, Görüntü, Hücre, ALL, AML, Healthy, Anormal oran, Risk seviyesi, Güven (+ Blast, Ort. P(ALL)) tablosu.
    """
    rows = []
    for i, r in enumerate(results, start=1):
        risk = r["risk"]
        c = risk["hucre_sayilari"]
        row = {"No": i, "Görüntü": r["goruntu_adi"], "Hücre": risk["toplam_hucre"], "ALL": c["ALL"], "AML": c["AML"],
               "Healthy": c["Healthy"], "Anormal oran": risk["anormal_oran"], "Risk seviyesi": risk["risk_seviyesi"],
               "Güven": risk["guven"]}
        if blast is not None:
            g = blast["goruntu"].set_index("goruntu_no")
            row["Blast (tipleme)"] = int(g["n_blast"].get(i, 0))
            row["Ort. P(ALL)"] = float(g["p_all"].get(i, np.nan))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Deneysel: hasta düzeyi blast tipi (blast_tipi_v1)
# ---------------------------------------------------------------------------

def load_blast_model() -> tuple:
    """
    blast_tipi_v1'i yükler (src.patient_level.PatientBlastModel; modül adıyla pickle'lanmış).

    Döndürür:
        (model, meta).
    """
    import src.patient_level  # noqa: F401 — PatientBlastModel sınıfı pickle çözümünde gerekir
    from src.classifier import load_model

    return load_model(PATIENT_MODEL_FILE)


def native_rbc(result: dict) -> float:
    """
    Orijinal görüntüdeki eritrosit çapı (px): seçilen ölçek (hazır ayar / elle) veya otomatik tahmin.

    Parametreler:
        result: run_pipeline çıktısı.

    Döndürür:
        Doğal eritrosit çapı (px).
    """
    return float(result["segmentasyon"]["eritrosit_capi_dogal"])


def blast_rows(result: dict) -> tuple[pd.DataFrame, dict]:
    """
    Bir görüntüdeki blast adaylarının (seçili sınıflandırıcının ALL veya AML dediği hücreler) yüksek çözünürlüklü
    öznitelikleri. Yol Adım 12 ALL-IDB1 dış tiplemesiyle aynıdır (modül açıklaması). Tek hücre kırpımında ise
    LeukemiaAttri değerlendirmesinin yolu kullanılır: hücre, kırpımın kenar payı içindeki kutuda ayrılır (segment_box).

    Parametreler:
        result: run_pipeline çıktısı.

    Döndürür:
        (öznitelik tablosu: hucre_no + yc_ sütunları, bilgi: aday, kullanilan, dislanan, eritrosit_dogal, olcek).
    """
    from src.blast_features import blast_features, segment_box, segment_center
    from src.preprocessing import normalize_color

    cells = result["hucreler"]
    candidates = cells[cells["sinif"].isin(ABNORMAL)]
    native = native_rbc(result)
    info = {"aday": len(candidates), "kullanilan": 0, "dislanan": 0, "eritrosit_dogal": native,
            "olcek": min(1.0, BLAST_RBC_PX / native)}
    if candidates.empty:
        return pd.DataFrame(), info
    rgb = result["on_isleme"]["orijinal"]
    h, w = rgb.shape[:2]
    s256 = IMAGE_SIZE / max(h, w)
    left, top = (IMAGE_SIZE - max(1, round(w * s256))) // 2, (IMAGE_SIZE - max(1, round(h * s256))) // 2
    s = info["olcek"]   # yalnızca küçültme (Adım 12 dış tiplemesi gibi)
    work = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb.copy()
    work = normalize_color(work, np.ones(work.shape[:2], bool))
    rbc = native * s
    half = int(1.5 * rbc)
    rows = []
    if result["segmentasyon"]["tek_hucre"]:
        from src.single_cell import cell_box
        seg = segment_box(work, cell_box(work.shape), rbc, version="v2")
        if seg is None:
            info["dislanan"] = len(candidates)
            return pd.DataFrame(), info
        info["kullanilan"] = 1
        return pd.DataFrame([{"hucre_no": int(candidates.iloc[0]["hucre_no"]), **blast_features(work, seg, rbc)}]), info
    for _, c in candidates.iterrows():
        # 256 px kutu merkezi → orijinal → çalışma ölçeği
        x = ((c["kutu_x"] + c["kutu_w"] / 2) - left) / s256 * s
        y = ((c["kutu_y"] + c["kutu_h"] / 2) - top) / s256 * s
        x0, y0 = int(max(0, x - half)), int(max(0, y - half))
        crop = work[y0:int(y + half) + 1, x0:int(x + half) + 1]
        seg = segment_center(crop, rbc, version="v2") if min(crop.shape[:2]) > half else None
        touch = seg is not None and (seg["cekirdek"][[0, -1], :].any() or seg["cekirdek"][:, [0, -1]].any())
        if seg is None or touch:
            info["dislanan"] += 1
            continue
        rows.append({"hucre_no": int(c["hucre_no"]), **blast_features(crop, seg, rbc)})
    info["kullanilan"] = len(rows)
    return pd.DataFrame(rows), info


def patient_blast_type(blast_tables: list[tuple[pd.DataFrame, dict]], model, meta: dict) -> dict:
    """
    Hasta düzeyi baskın blast tipi: blast_tipi_v1'in hücre P(ALL)'ı, modelin kayıtlı birleştirmesiyle (görüntü
    ortalamalarının ortalaması) tek skora; skor > eşik (0.5) → ALL, değilse AML.

    Parametreler:
        blast_tables: Görüntü sırasıyla blast_rows çıktıları.
        model: PatientBlastModel.
        meta: Model meta verisi.

    Döndürür:
        {tani ("ALL"/"AML"/None), skor, n_blast, n_goruntu (blastlı), aday, dislanan, dusuk_cozunurluk (görüntü no
        listesi), goruntu (goruntu_no, n_blast, p_all tablosu), birlestirme_ad, esik}.
    """
    parts, images = [], []
    low_res = []
    for i, (table, info) in enumerate(blast_tables, start=1):
        if info["eritrosit_dogal"] * info["olcek"] < LOW_RES_RBC:
            low_res.append(i)
        if table.empty:
            images.append({"goruntu_no": i, "n_blast": 0, "p_all": np.nan})
            continue
        df = table.assign(hasta=0, id=i)
        p = model.cell_proba(df)
        parts.append(df.assign(p_all=p))
        images.append({"goruntu_no": i, "n_blast": len(df), "p_all": float(p.mean())})
    out = {"aday": sum(info["aday"] for _, info in blast_tables),
           "dislanan": sum(info["dislanan"] for _, info in blast_tables), "dusuk_cozunurluk": low_res,
           "goruntu": pd.DataFrame(images), "birlestirme_ad": meta.get("birlestirme_ad", meta.get("birlestirme")),
           "esik": float(meta.get("esik", PATIENT_THRESHOLD))}
    if not parts:
        return {**out, "tani": None, "skor": float("nan"), "n_blast": 0, "n_goruntu": 0}
    df = pd.concat(parts, ignore_index=True)
    diag = model.diagnose(df.drop(columns="p_all")).iloc[0]
    return {**out, "tani": str(diag["tani"]), "skor": float(diag["skor"]), "n_blast": int(diag["n_blast"]),
            "n_goruntu": int(df["id"].nunique())}


# ---------------------------------------------------------------------------
# Hasta düzeyi PDF rapor
# ---------------------------------------------------------------------------

def thumbnail(image: np.ndarray, side: int = 240) -> np.ndarray:
    """
    PDF önizlemesi için görüntüyü uzun kenarı en fazla side px olacak şekilde küçültür.

    Parametreler:
        image: RGB görüntü.
        side: Uzun kenar (px).

    Döndürür:
        RGB görüntü.
    """
    scale = min(1.0, side / max(image.shape[:2]))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image


def patient_scale_text(results: list[dict], scale_text) -> str:
    """
    Hasta raporundaki ölçek satırı: hazır / elle ölçek tüm görüntülerde aynıdır; otomatikte görüntü başına yazılır.

    Parametreler:
        results: run_pipeline çıktıları.
        scale_text: risk_report.scale_text.

    Döndürür:
        Metin.
    """
    segs = [r["segmentasyon"] for r in results]
    if segs[0]["olcek"]["kaynak"] != "otomatik":
        return scale_text(segs[0])
    return "; ".join(f"görüntü {i}: {scale_text(s)}" for i, s in enumerate(segs, start=1))


def patient_pdf(results: list[dict], risk: dict, patient_label: str, blast: dict | None = None) -> bytes:
    """
    Hasta düzeyi PDF rapor: hasta özeti (birleşik risk), görüntü başına küçük önizleme ve sonuç satırı; deneysel blast
    tipi bölümü (verildiyse) uyarısıyla. Tek görüntü raporundaki stiller ve özet kutusu kullanılır.

    Parametreler:
        results: run_pipeline çıktıları.
        risk: patient_risk çıktısı.
        patient_label: Raporda görünecek hasta etiketi (kimlik bilgisi değil; kullanıcı girer).
        blast: patient_blast_type çıktısı veya None (deneysel bölüm kapalı).

    Döndürür:
        PDF baytları.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    from src.dataset import CLASS_COLORS
    from src.risk_report import (REPORT_DISCLAIMER, fmt_num, fmt_pct, legend_table, model_identity,
                                 model_paragraph, page_footer, register_fonts, report_styles, rgb_to_flowable,
                                 scale_keyword, scale_text, summary_table)

    styles = report_styles()
    font, bold = register_fonts()
    identity = model_identity(results[0])
    p = lambda text, st="metin": Paragraph(text, styles[st])  # noqa: E731 (kısa yardımcı)

    head = ["Önizleme", "Görüntü", "Hücre", "ALL / AML / Healthy", "Anormal oran", "Risk", "Güven"]
    if blast is not None:
        head.append("Blast · ort. P(ALL)")
    rows = [[p(f"<b>{h}</b>", "hucre") for h in head]]
    per_image = image_table(results, blast)
    for r, (_, t) in zip(results, per_image.iterrows()):
        counts = (f"<font color='{CLASS_COLORS['ALL']}'>{t['ALL']}</font> / "
                  f"<font color='{CLASS_COLORS['AML']}'>{t['AML']}</font> / "
                  f"<font color='{CLASS_COLORS['Healthy']}'>{t['Healthy']}</font>")
        row = [rgb_to_flowable(thumbnail(r["gorsel_kontur"]), 3.2), p(f"{t['No']}. {t['Görüntü']}", "hucre"),
               p(str(t["Hücre"]), "hucre"), p(counts, "hucre"), p(fmt_pct(t["Anormal oran"]), "hucre"),
               p(str(t["Risk seviyesi"]), "hucre"), p(str(t["Güven"]), "hucre")]
        if blast is not None:
            row.append(p(f"{t['Blast (tipleme)']} · {fmt_num(t['Ort. P(ALL)'], 2)}", "hucre"))
        rows.append(row)
    widths = [3.5, 3.6, 1.3, 2.6, 1.8, 1.9, 1.5] + ([2.0] if blast is not None else [])
    scale = 18.0 / sum(widths)
    table = Table(rows, colWidths=[w * scale * cm for w in widths], repeatRows=1)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#52514e")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f3ef")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))

    notes = [f"Hasta özeti, {risk['goruntu_sayisi']} görüntüdeki tüm hücrelerin tek havuzda birleştirilmesiyle "
             "hesaplandı (anormal hücre / toplam hücre). Risk eşikleri tek görüntü için seçildi; hasta düzeyinde ayrıca "
             "doğrulanmadı."]
    notes.append(f"Görüntü ölçeği: {patient_scale_text(results, scale_text)}.")
    if risk["hucresiz_goruntu"]:
        notes.append(f"{risk['hucresiz_goruntu']} görüntüde hücre bulunamadı; bu görüntüler özete hücre katmadı.")
    story = [
        p("Lösemi Tarama ve Tanı Destek Raporu — Hasta Özeti", "baslik"),
        p(f"Tarih: {datetime.now().strftime('%d.%m.%Y %H:%M')} &nbsp;&nbsp;|&nbsp;&nbsp; Hasta: {patient_label}"
          f" &nbsp;&nbsp;|&nbsp;&nbsp; Görüntü sayısı: {risk['goruntu_sayisi']} &nbsp;&nbsp;|&nbsp;&nbsp; "
          f"Model: {identity['ad']}", "kucuk"),
        Spacer(1, 6), p(REPORT_DISCLAIMER, "uyari"), Spacer(1, 6),
        p("Hasta özeti", "bolum"), summary_table(risk, styles), Spacer(1, 3),
        *[p(n, "kucuk") for n in notes],
    ]
    if blast is not None:
        story += [KeepTogether([p(EXPERIMENTAL_TITLE, "bolum"), *blast_paragraphs(blast, styles)])]
    story += [
        p("Görüntü başına sonuçlar", "bolum"), table, Spacer(1, 3), legend_table(styles),
        p("Önizlemeler hücre çekirdeği konturlarını sınıf renkleriyle gösterir.", "kucuk"),
        KeepTogether([p("Model bilgisi", "bolum"), model_paragraph(identity, styles)]),
        Spacer(1, 10), p(REPORT_DISCLAIMER, "uyari"),
    ]
    keywords = f"model: {identity['dosya']}; {scale_keyword(results[0]['segmentasyon'])}" + (f"; deneysel: {PATIENT_MODEL_FILE}" if blast is not None else "")
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.4 * cm,
                            bottomMargin=1.6 * cm, title="Lösemi Tarama Raporu — Hasta Özeti",
                            author="Lösemi Tarama ve Tanı Destek Sistemi", subject=patient_label, keywords=keywords)
    doc.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    return buf.getvalue()


def blast_summary_text(blast: dict) -> str:
    """
    Deneysel blast tipi sonucunun tek satırlık metni (arayüz ve PDF ortak).

    Parametreler:
        blast: patient_blast_type çıktısı.

    Döndürür:
        Metin (ör. "ALL — skor 0,62 (P(ALL) > 0,5 → ALL), 23 blast, 3 görüntü").
    """
    from src.risk_report import fmt_num

    if blast["tani"] is None:
        return "Değerlendirilemedi: tiplenebilecek blast adayı yok."
    return (f"{blast['tani']} — skor {fmt_num(blast['skor'], 3)} (P(ALL) > {fmt_num(blast['esik'], 1)} → ALL, "
            f"aksi hâlde AML), {blast['n_blast']} blast, {blast['n_goruntu']} görüntü")


def blast_notes(blast: dict) -> list[str]:
    """
    Deneysel bölümün açıklama notları (blast adayı tanımı, dışlananlar, düşük çözünürlük).

    Parametreler:
        blast: patient_blast_type çıktısı.

    Döndürür:
        Not cümleleri.
    """
    notes = [f"Blast adayı = seçili sınıflandırıcının ALL veya AML dediği hücreler ({blast['aday']}). "
             f"Birleştirme: {blast['birlestirme_ad']}."]
    if blast["dislanan"]:
        notes.append(f"{blast['dislanan']} aday tiplemeye alınmadı (çekirdek ayrılamadı veya bitişik hücrelerle "
                     "birleşik).")
    if blast["dusuk_cozunurluk"]:
        nums = ", ".join(str(i) for i in blast["dusuk_cozunurluk"])
        notes.append(f"Görüntü {nums}: eritrosit çapı modelin eğitim ölçeğinin ({BLAST_RBC_PX:.0f} px) belirgin "
                     "altında; düşük çözünürlükte şekil ölçümleri daha az güvenilir.")
    return notes


def blast_paragraphs(blast: dict, styles: dict) -> list:
    """
    PDF'in deneysel bölümü: sonuç, notlar ve uyarı kutusu.

    Parametreler:
        blast: patient_blast_type çıktısı.
        styles: report_styles çıktısı.

    Döndürür:
        platypus akış elemanları.
    """
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, Table, TableStyle

    warn = Table([[Paragraph(f"<b>Uyarı:</b> {EXPERIMENTAL_WARNING}", styles["metin"])]], colWidths=[18 * cm])
    warn.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#8a1c1c")),
                              ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fbeeee")),
                              ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return ([Paragraph(f"<b>Sonuç:</b> {blast_summary_text(blast)}", styles["metin"])]
            + [Paragraph(f"• {n}", styles["kucuk"]) for n in blast_notes(blast)] + [warn])


def class_names() -> list[str]:
    """Sınıf adları (CLASS_NAMES; arayüz sayfalarında içe aktarma kolaylığı)."""
    return list(CLASS_NAMES)
