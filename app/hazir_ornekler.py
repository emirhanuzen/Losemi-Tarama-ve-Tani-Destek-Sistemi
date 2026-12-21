"""
Analiz sayfasının hazır örnekleri: üç grup, her örneğin gerçek cevabı, önerilen ayarı ve beklenen sonucu.

- Grup 1: v2, Kaggle kilitli test (1 ALL, 1 AML, 1 Healthy; yalnızca kaynağı "bilinmiyor" olan görüntüler).
- Grup 2: v2 / v4 karşılaştırması, Münih TEST'ten bir sağlıklı lenfosit (app/ornekler/, CC BY 3.0; repoda).
- Grup 3: blast_tipi_v1, iki LeukemiaAttri hastası. Lisans belirsiz olduğu için görüntüler repoda YOKTUR; yalnızca
  yerel klasörden (LOCAL_PATIENT_DIR) okunur, klasör yoksa grup gösterilmez.

ÖNEMLİ: Buradaki örnekler gösterim için, sonucu net olanlar arasından bilerek seçildi (rastgele örneklem değildir).
Bu seçim ve buradaki sonuçlar hiçbir metrikte, eşik seçiminde veya model kararında kullanılmaz. Başarı ölçüleri
outputs/ altındaki kilitli test tablolarındadır.
"""

from pathlib import Path

from src.config import PROJECT_ROOT, SCALE_AUTO, SCALE_OPTIONS

# LA TEST kırpımlarının yerel kopyası (git dışı): <hasta>/blast/*.png
LOCAL_PATIENT_DIR = PROJECT_ROOT / "Losemi_Test_Ornekleri" / "2_v4_testi_Pakistan_hastalari"
LOCAL_MISSING_TEXT = "Yerel veri bulunamadı"
MUNICH_CREDIT = "Matek ve ark. 2019, TCIA, CC BY 3.0"

KAGGLE_SETTINGS = {"model": "v2", "olcek": SCALE_AUTO, "tek_hucre": False, "hasta": False, "ek_analiz": False}
# model None: seçim kullanıcıya bırakılır (önce v2, sonra v4 denenmesi istenir)
MUNICH_SETTINGS = {"model": None, "olcek": "munih", "tek_hucre": False, "hasta": False, "ek_analiz": False}
PATIENT_SETTINGS = {"model": "v4", "olcek": "la", "tek_hucre": True, "hasta": True, "ek_analiz": True}

GROUPS = {
    "kaggle": {"ad": "v2: Kaggle (kilitli test)",
               "not": "Projenin ana veri seti. v2 bu görüntüleri eğitimde görmedi."},
    "munih": {"ad": "v2 ve v4 karşılaştırması: Almanya (Münih)",
              "not": f"Görüntü: {MUNICH_CREDIT}. v4 bu veri setini eğitimde gördü; bu, bağımsız bir başarı ölçüsü değil."},
    "pakistan": {"ad": "blast_tipi_v1: Pakistan hastaları (Hasta modu)",
                 "not": "Deneysel. Sonucu net hastalar gösterim için seçildi; başarı oranı değildir."},
}

# beklenen: {model: (risk seviyesi, baskın tip veya "—")}; blast: blast_tipi_v1'in beklenen tipi.
# Değerler gerçek çalıştırma sonuçlarıdır; tests/test_arayuz.py her örnekte arayüzün aynı sonucu verdiğini sınar.
EXAMPLES = {
    "kaggle_all": {
        "grup": "kaggle", "ad": "ALL yayması", "ayar": KAGGLE_SETTINGS,
        "yol": "data/raw/ALL/acute_lymphocytic (193).jpg", "gercek": "ALL (lösemi)",
        "sonuc": "Yüksek risk, tip ALL (18 hücrenin 18'i ALL)", "beklenen": {"v2": ("Yüksek", "ALL")}},
    "kaggle_aml": {
        "grup": "kaggle", "ad": "AML yayması", "ayar": KAGGLE_SETTINGS,
        "yol": "data/raw/AML/acute_myeloid   (8).jpg", "gercek": "AML (lösemi)",
        "sonuc": "Yüksek risk, tip AML (8 hücrenin 8'i AML)", "beklenen": {"v2": ("Yüksek", "AML")}},
    "kaggle_healthy": {
        "grup": "kaggle", "ad": "Sağlıklı yayma", "ayar": KAGGLE_SETTINGS,
        "yol": "data/raw/Healthy/healthy_blood_cell  (646).jpg", "gercek": "Sağlıklı (Healthy)",
        "sonuc": "Düşük risk (4 hücrenin 3'ü Healthy, 1'i yanlışlıkla AML)", "beklenen": {"v2": ("Düşük", "—")}},
    "munih_lenfosit": {
        "grup": "munih", "ad": "Sağlıklı lenfosit", "ayar": MUNICH_SETTINGS,
        "yol": "app/ornekler/munih_LYT_3721.png", "gercek": "Sağlıklı (lenfosit)",
        "sonuc": "v2: AML, Yüksek risk (yanlış). v4: Healthy, Düşük risk (doğru)",
        "beklenen": {"v2": ("Yüksek", "AML"), "v4": ("Düşük", "—")}},
    # hasta_08 ve hasta_34: LA TEST'in 9 hastasından, "LeukemiaAttri 100x + tek hücre kırpımı" ayarında hem v4 baskın
    # tipi hem blast_tipi_v1'i doğru olan ve herhangi bir görüntü çıkarıldığında blast_tipi_v1 sonucu değişmeyen birer
    # hasta. Yalnızca GÖSTERİM amaçlı seçildiler; hiçbir metrikte veya model kararında kullanılmazlar.
    "hasta_all": {
        "grup": "pakistan", "ad": "ALL hastası (hasta_08)", "ayar": PATIENT_SETTINGS,
        "klasor": "hasta_08_ALL", "gercek": "ALL (lösemi)",
        "sonuc": "Yüksek risk; v4 ALL, blast_tipi_v1 ALL (skor 0,665)", "beklenen": {"v4": ("Yüksek", "ALL")},
        "blast": "ALL"},
    "hasta_aml": {
        "grup": "pakistan", "ad": "AML hastası (hasta_34)", "ayar": PATIENT_SETTINGS,
        "klasor": "hasta_34_AML", "gercek": "AML (lösemi)",
        "sonuc": "Yüksek risk; v4 AML, blast_tipi_v1 AML (skor 0,278)", "beklenen": {"v4": ("Yüksek", "AML")},
        "blast": "AML"},
}


def example_files(key: str) -> list[Path]:
    """
    Örneğin görüntü dosyalarını döndürür.

    Parametreler:
        key: EXAMPLES anahtarı.

    Döndürür:
        Var olan dosyaların listesi (tek görüntüde en fazla 1; hastada blast/ klasöründeki tüm PNG'ler); yoksa boş.
    """
    ex = EXAMPLES[key]
    if "klasor" in ex:
        return sorted((LOCAL_PATIENT_DIR / ex["klasor"] / "blast").glob("*.png"))
    path = PROJECT_ROOT / ex["yol"]
    return [path] if path.exists() else []


def group_examples(group: str) -> list[str]:
    """
    Bir grubun dosyaları bulunan örneklerini döndürür.

    Parametreler:
        group: GROUPS anahtarı.

    Döndürür:
        EXAMPLES anahtarları; hiçbirinin dosyası yoksa boş liste (grup gösterilmez).
    """
    return [k for k, ex in EXAMPLES.items() if ex["grup"] == group and example_files(k)]


def settings_text(settings: dict) -> str:
    """
    Örnek ayarlarını tek satırda yazar (ör. "v2 · Otomatik ölçek · Tek görüntü").

    Parametreler:
        settings: EXAMPLES[...]["ayar"] sözlüğü.

    Döndürür:
        Ayar metni; modeli kullanıcıya bırakılan örnekte "model: siz seçin (v2, sonra v4)" ile başlar.
    """
    scale = ("Otomatik ölçek" if settings["olcek"] == SCALE_AUTO
             else f"{SCALE_OPTIONS[settings['olcek']]['ad']} ölçeği")
    parts = [settings["model"] or "model: siz seçin (v2, sonra v4)", scale]
    if settings["tek_hucre"]:
        parts.append("Tek hücre kırpımı")
    parts.append("Hasta modu" if settings["hasta"] else "Tek görüntü")
    if settings["ek_analiz"]:
        parts.append("Ek analiz (blast_tipi_v1)")
    return " · ".join(parts)
