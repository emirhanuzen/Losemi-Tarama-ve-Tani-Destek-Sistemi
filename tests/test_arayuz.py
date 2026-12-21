"""
Streamlit arayüzünün uçtan uca testi (streamlit.testing.v1.AppTest; tarayıcı gerekmez).

Kontroller:
1. Ana uygulama (varsayılan Analiz sayfası) ve dört sayfanın her biri hatasız açılıyor.
2. Model seçicinin varsayılanı v2. Kayıtlı 7 test görüntüsünün hepsi seçilebilen HER modelle (v2, v4) analiz ediliyor:
   - risk seviyesi v2'de outputs/risk/ornek_raporlar_kalibre.csv ile, diğer modellerde aynı görüntünün doğrudan
     src.pipeline.run_pipeline(model_key=...) sonucuyla aynı;
   - sayfada kullanılan model yazıyor; PDF indirme butonu geçerli bir PDF veriyor ve PDF'te model dosyası adı var.
3. İlk örnekte "Üç yöntemi karşılaştır" anahtarı ve hücre seçimi çalışıyor; adım şeridi tamamlanmış görünüyor.
4. Hasta modu (her iki modelle; kayıtlı görüntülerle):
   - hasta özeti (risk seviyesi, toplam hücre) tüm görüntülerin hücreleri birleştirilerek arayüz dışında
     hesaplananla (src.pipeline.run_pipeline + app.hasta.patient_risk) aynı; görüntü başına tablo her görüntü için
     bir satır;
   - deneysel bölüm varsayılan olarak kapalı (sonuç ve uyarı yok, PDF'te blast_tipi_v1 yok);
   - açılınca deneysel tanı arayüz dışında hesaplananla (app.hasta.blast_rows + patient_blast_type) aynı, uyarı metni
     görünüyor, hasta PDF'i geçerli ve blast_tipi_v1'i belirtiyor;
   - okunamayan bir görüntü hasta analizini durdurmuyor (hata mesajı + kalan görüntülerle özet).
5. Bozuk dosya anlaşılır hata mesajı veriyor; hücresiz görüntü uygulamayı çökertmeden uyarı veriyor.
6. Görünüm: hero metrik kartları outputs/ CSV'lerindeki değerleri gösteriyor; kenar çubuğunda varsayılan model hazır;
   model kartlarında üç rozet; boş durumda işlem hattı şeridi; ek analiz kartı.
7. Görüntü ölçeği: varsayılan otomatik; üç ana kart, "Elle gir" kartlarda yok ama Gelişmiş ayarlar'da var; hazır ayar
   ve elle giriş pipeline'a geçiyor (sayfada ve PDF'te ölçek kaynağı yazıyor); tek hücre kırpımı ve hasta modu
   çalışıyor; tam eritrositi olmayan görüntüde ölçek uyarısı çıkıyor.
8. Model yükleme hataları: dosya yok / DLL engeli mesajları; dosyası olmayan model ve takılan yükleme sonsuz bekleme
   yerine açık hata ve "Yeniden dene" ile duruyor.
9. Hazır örnekler (bölüm 8): üç grup ve bilgileri, seçilince uygulanan ayarlar ve beklenen sonuçlar, v2 / v4
   karşılaştırması, yerel hasta verisi yokken 3. grubun gizlenmesi.

Çalıştırma (proje kökünden):
    python -m tests.test_arayuz          # hepsi
    python -m tests.test_arayuz 2 6      # yalnızca seçilen bölümler (birbirinden bağımsız, aynı anda çalıştırılabilir)
Çıkış kodu: tüm kontroller geçerse 0, aksi hâlde 1.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit.testing.v1.app_test as app_test_module
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app" / "streamlit_app.py")
PAGES = ["sayfa_analiz", "sayfa_performans", "sayfa_yontem", "sayfa_hakkinda"]
TIMEOUT = 300   # sn; ilk analizde model yükleme ve büyük görüntüler (2592x1944) dahil
INPUT_KEY = "analiz_girdisi"
MODEL_KEY = "model_secimi"
MODE_KEY = "analiz_modu"
PATIENT_MODE = "Hasta modu (çoklu görüntü)"
EXTRA_BUTTON = "ek_analiz_dugme"
PATIENT_KEY = "hasta_girdisi"
SINGLE_PDF_LABEL = "PDF raporu indir"
PATIENT_PDF_LABEL = "Hasta raporu (PDF)"
PATIENT_EXAMPLES = 3   # v2 ile hasta modunda seçilen ilk örnek sayısı (v4 ile 7 örneğin hepsi)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class RecordingMediaStorage(MemoryMediaFileStorage):
    """
    AppTest'in her çalıştırmada oluşturduğu bellek içi medya deposunu kaydeder.

    AppTest çalıştırma bitince sahte runtime'ı bıraktığı için indirme butonunun dosyasına sonradan
    ulaşmanın yolu, depoyu oluşturulurken yakalamaktır.
    """

    instances: list["RecordingMediaStorage"] = []

    def __init__(self, *args, **kwargs):
        """Depoyu oluşturur ve sınıf listesine ekler (parametreler MemoryMediaFileStorage ile aynı)."""
        super().__init__(*args, **kwargs)
        RecordingMediaStorage.instances.append(self)


app_test_module.MemoryMediaFileStorage = RecordingMediaStorage


def run_page(root: str, module: str) -> None:
    """
    AppTest.from_function için: tek bir sayfa modülünün page() fonksiyonunu çalıştırır.

    Parametreler:
        root: Proje kökü (sys.path'e eklenir).
        module: app paketi içindeki sayfa modülünün adı.
    """
    import importlib
    import sys as _sys

    if root not in _sys.path:
        _sys.path.insert(0, root)
    importlib.import_module(f"app.{module}").page()


def problems(at: AppTest) -> list[str]:
    """
    Bir çalıştırmadaki yakalanmış istisnaları ve st.error mesajlarını toplar.

    Parametreler:
        at: Çalıştırılmış AppTest.

    Döndürür:
        Sorun metinleri listesi (boşsa sorun yok).
    """
    return [f"istisna: {e.value}" for e in at.exception] + [f"hata: {e.value}" for e in at.error]


def risk_level_shown(at: AppTest) -> str | None:
    """
    Sayfadaki risk seviyesi kartının değerini bulur (kartın data-risk özniteliği).

    Parametreler:
        at: Çalıştırılmış AppTest.

    Döndürür:
        Risk seviyesi (ör. "Yüksek") veya kart yoksa None.
    """
    for md in at.markdown:
        if "data-risk='" in md.value:
            return md.value.split("data-risk='", 1)[1].split("'", 1)[0]
    return None


def strip_done(at: AppTest) -> bool:
    """Adım şeridi sayfada ve tüm adımlar tamamlanmış (data-adim = adım sayısı, yani 6) mı."""
    from app.ortak import PIPELINE_STEPS
    return any(f"data-adim='{len(PIPELINE_STEPS)}'" in md.value for md in at.markdown)


def html_bodies(at: AppTest) -> list[str]:
    """
    Sayfadaki st.html öğelerinin içerikleri.

    Parametreler:
        at: Çalıştırılmış AppTest.

    Döndürür:
        HTML metinleri listesi.
    """
    return [getattr(h.proto, "body", "") for h in at.get("html")]


def pdf_from_button(at: AppTest, label: str = SINGLE_PDF_LABEL) -> bytes | None:
    """
    PDF indirme butonunun sunduğu dosyanın baytlarını AppTest'in bellek içi medya deposundan okur.

    Parametreler:
        at: Çalıştırılmış AppTest.
        label: Butonun etiketi (tek görüntü veya hasta raporu).

    Döndürür:
        PDF baytları veya buton yoksa None.
    """
    buttons = [b for b in at.download_button if b.proto.label == label]
    if not buttons:
        return None
    url = buttons[0].proto.url
    return RecordingMediaStorage.instances[-1].get_file(url.rsplit("/", 1)[-1]).content


def check_pages() -> list[str]:
    """
    Ana uygulamayı ve her sayfayı ayrı ayrı çalıştırır.

    Döndürür:
        Hata metinleri listesi.
    """
    errors = []
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    found = problems(at)
    print(f"  ana uygulama: {'OK' if not found else found}")
    errors += [f"ana uygulama: {p}" for p in found]
    for module in PAGES:
        at = AppTest.from_function(run_page, args=(str(ROOT), module), default_timeout=TIMEOUT).run()
        found = problems(at)
        n_img = len(at.get("image"))
        print(f"  {module}: {'OK' if not found else found} (başlık: {at.title[0].value if at.title else '-'}, "
              f"görsel öğesi: {n_img})")
        errors += [f"{module}: {p}" for p in found]
    return errors


def check_default_model() -> list[str]:
    """
    Model seçicinin bulunduğunu ve varsayılanın v2 olduğunu doğrular.

    Döndürür:
        Hata metinleri listesi.
    """
    from src.config import DEFAULT_ANALYSIS_MODEL

    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    selector = at.radio(key=MODEL_KEY)
    ok = selector.value == DEFAULT_ANALYSIS_MODEL == "v2" and list(selector.options) == ["v2 (varsayılan)",
                                                                                         "v4 (araştırma modeli)"]
    print(f"  model seçici: {'OK' if ok else 'BAŞARISIZ'} (seçenekler {list(selector.options)}, varsayılan "
          f"{selector.value})")
    return [] if ok else [f"model seçici: değer {selector.value}, seçenekler {list(selector.options)}"]


def example_images() -> pd.DataFrame:
    """
    Kayıtlı 7 test görüntüsü (outputs/risk/ornek_secimi_kalibre.csv; reports/ornekler/ PDF'lerinin görüntüleri).
    Arayüzdeki hazır örneklerden bağımsızdır; analiz ve hasta modunu geniş bir kümeyle sınamak için kullanılır.

    Döndürür:
        dosya_yolu, etiket, ornek_turu, metin sütunlu tablo (yalnızca kaynağı "bilinmiyor" olanlar).
    """
    table = pd.read_csv(ROOT / "outputs" / "risk" / "ornek_secimi_kalibre.csv")
    table = table[table["kaynak"] == "bilinmiyor"].reset_index(drop=True)
    table["metin"] = [f"{t} — {Path(p).name}" for t, p in zip(table["ornek_turu"], table["dosya_yolu"])]
    return table[["dosya_yolu", "etiket", "ornek_turu", "metin"]]


def expected_levels(model_key: str, examples: pd.DataFrame) -> dict[str, str]:
    """
    Hazır örneklerin beklenen risk seviyelerini döndürür.

    v2 için kayıtlı örnek rapor tablosu (outputs/risk/ornek_raporlar_kalibre.csv) kullanılır. Diğer modellerin kayıtlı
    tablosu yok; beklenen seviye, aynı görüntünün arayüz dışında src.pipeline.run_pipeline ile o modelle analiz
    sonucudur (arayüz ile pipeline tutarlılığı).

    Parametreler:
        model_key: config.ANALYSIS_MODELS anahtarı.
        examples: example_images çıktısı.

    Döndürür:
        {görüntü dosya adı: risk seviyesi} sözlüğü.
    """
    if model_key == "v2":
        table = pd.read_csv(ROOT / "outputs" / "risk" / "ornek_raporlar_kalibre.csv")
        return dict(zip(table["goruntu"], table["seviye_pipeline"]))
    from src.pipeline import run_pipeline
    from src.utils import resolve_path
    return {Path(p).name: run_pipeline(resolve_path(p), model_key=model_key)["risk"]["risk_seviyesi"]
            for p in examples["dosya_yolu"]}


def check_examples(model_key: str, interactions: bool) -> list[str]:
    """
    7 kayıtlı görüntünün her birini arayüzde seçilen modelle analiz eder; risk seviyesini, gösterilen modeli ve PDF'i
    doğrular.

    Parametreler:
        model_key: Model seçicide seçilecek config.ANALYSIS_MODELS anahtarı.
        interactions: True ise ilk örnekte yöntem karşılaştırması ve hücre seçimi de denenir.

    Döndürür:
        Hata metinleri listesi.
    """
    from app.ortak import example_bytes
    from src.config import ANALYSIS_MODELS

    spec = ANALYSIS_MODELS[model_key]
    examples = example_images()
    expected = expected_levels(model_key, examples)
    errors = []
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.radio(key=MODEL_KEY).set_value(model_key)
    for i, row in examples.iterrows():
        start = time.time()
        at.session_state[INPUT_KEY] = {"veri": example_bytes(row["dosya_yolu"]), "ad": Path(row["dosya_yolu"]).name,
                                       "model": model_key}
        at.run(timeout=TIMEOUT)
        name = Path(row["dosya_yolu"]).name
        found = problems(at)
        level = risk_level_shown(at)
        pdf = pdf_from_button(at)
        ok_pdf = pdf is not None and pdf.startswith(b"%PDF") and len(pdf) > 10_000
        ok_pdf_model = pdf is not None and spec["dosya"].encode() in pdf
        ok_level = level == expected.get(name)
        ok_shown = any(m.value.startswith(f"Kullanılan model: **{spec['ad']}**") for m in at.markdown)
        ok_strip = strip_done(at)
        print(f"  [{i + 1}/{len(examples)}] {row['metin']}: risk {level} (beklenen {expected.get(name)}), "
              f"PDF {'OK' if ok_pdf else 'YOK'} ({0 if pdf is None else len(pdf) // 1024} KB, model "
              f"{'yazıyor' if ok_pdf_model else 'YAZMIYOR'}), sayfada model {'OK' if ok_shown else 'YOK'}, "
              f"adım şeridi {'tamam' if ok_strip else 'EKSİK'}, "
              f"{time.time() - start:.1f} sn" + (f", sorun: {found}" if found else ""))
        errors += [f"{model_key} {name}: {p}" for p in found]
        if not ok_level:
            errors.append(f"{model_key} {name}: risk seviyesi {level}, beklenen {expected.get(name)}")
        if not ok_pdf:
            errors.append(f"{model_key} {name}: PDF indirme butonu geçerli PDF vermedi")
        if not ok_pdf_model:
            errors.append(f"{model_key} {name}: PDF'te model dosyası adı ({spec['dosya']}) yok")
        if not ok_shown:
            errors.append(f"{model_key} {name}: sayfada kullanılan model yazmıyor")
        if not ok_strip:
            errors.append(f"{model_key} {name}: adım şeridi tamamlanmış görünmüyor")
        if i == 0 and interactions:
            errors += check_interactions(at)
    return errors


def check_interactions(at: AppTest) -> list[str]:
    """
    Analiz edilmiş bir görüntüde üç yöntem karşılaştırmasını ve hücre seçimini dener.

    Parametreler:
        at: Bir örneğin analiz edildiği AppTest.

    Döndürür:
        Hata metinleri listesi.
    """
    errors = []
    at.toggle(key="yontem_karsilastir").set_value(True)
    at.run(timeout=TIMEOUT)
    methods = [m.value for m in at.markdown if " çekirdek" in m.value and m.value.startswith("**")
               and "—" in m.value]
    found = problems(at)
    print(f"    üç yöntem karşılaştırması: {methods}" + (f", sorun: {found}" if found else ""))
    if len(methods) != 3 or found:
        errors.append(f"yöntem karşılaştırması: {len(methods)} yöntem, {found}")
    cell_box = at.selectbox(key="hucre_secimi")
    cell_box.set_value(cell_box.options and int(cell_box.options[-1].split()[1])).run(timeout=TIMEOUT)
    found = problems(at)
    tables = [d.value for d in at.dataframe]
    n_feat = max((len(t) for t in tables if "Öznitelik" in t.columns), default=0)
    print(f"    hücre seçimi: öznitelik tablosu {n_feat} satır" + (f", sorun: {found}" if found else ""))
    if n_feat < 10 or found:
        errors.append(f"hücre seçimi: öznitelik tablosu {n_feat} satır, {found}")
    at.toggle(key="yontem_karsilastir").set_value(False)
    return errors


def encode_png(image: np.ndarray) -> bytes:
    """
    RGB görüntüyü PNG baytlarına çevirir.

    Parametreler:
        image: RGB uint8 görüntü.

    Döndürür:
        PNG baytları.
    """
    return cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))[1].tobytes()


def patient_expected(paths: list[str], model_key: str) -> tuple[dict, dict]:
    """
    Hasta modunun beklenen sonuçları, arayüz dışında aynı fonksiyonlarla: her görüntü src.pipeline.run_pipeline,
    hasta riski app.hasta.patient_risk, deneysel tanı app.hasta.blast_rows + patient_blast_type.

    Parametreler:
        paths: Görüntülerin göreli yolları (seçim sırasıyla).
        model_key: Sınıflandırıcı.

    Döndürür:
        (hasta risk sözlüğü, deneysel blast tipi sözlüğü).
    """
    from app.hasta import blast_rows, load_blast_model, patient_blast_type, patient_risk
    from src.pipeline import run_pipeline
    from src.utils import resolve_path

    results = [run_pipeline(resolve_path(p), model_key=model_key) for p in paths]
    model, meta = load_blast_model()
    return patient_risk(results), patient_blast_type([blast_rows(r) for r in results], model, meta)


def patient_shown(at: AppTest) -> dict:
    """
    Hasta modu sonucunun sayfada görünen değerleri.

    Parametreler:
        at: Çalıştırılmış AppTest.

    Döndürür:
        {risk, toplam_hucre (görüntü tablosunun Hücre toplamı), satir (tablo satır sayısı), deneysel_sonuc (markdown
        metni veya None), uyari (deneysel uyarı görünüyor mu), pdf}.
    """
    from app.hasta import EXPERIMENTAL_WARNING

    tables = [d.value for d in at.dataframe if "Görüntü" in d.value.columns and "Hücre" in d.value.columns]
    table = tables[0] if tables else pd.DataFrame(columns=["Hücre"])
    result = next((m.value for m in at.markdown if m.value.startswith("Sonuç: **")), None)
    return {"risk": risk_level_shown(at), "toplam_hucre": int(table["Hücre"].sum()), "satir": len(table),
            "deneysel_sonuc": result, "uyari": any(EXPERIMENTAL_WARNING in w.value for w in at.warning),
            "pdf": pdf_from_button(at, PATIENT_PDF_LABEL)}


def extra_card_state(at) -> tuple[str | None, str | None]:
    """
    Ek analiz kartının (blast_tipi_v1) sayfadaki durumu.

    Parametreler:
        at: Çalıştırılmış AppTest.

    Döndürür:
        (data-acik, data-mod) değerleri; kart yoksa (None, None).
    """
    import re

    card = next((b for b in html_bodies(at) if "class='ek-kart'" in b), "")
    on = re.search(r"data-acik='(\w+)'", card)
    mode = re.search(r"data-mod='(\w+)'", card)
    return (on.group(1) if on else None), (mode.group(1) if mode else None)


def check_patient(model_key: str, n_examples: int | None) -> list[str]:
    """
    Hasta modunu kayıtlı görüntülerle dener: özet, görüntü tablosu, deneysel bölüm (kapalı / açık) ve PDF.

    Parametreler:
        model_key: Sınıflandırıcı.
        n_examples: Seçilecek ilk örnek sayısı (None = hepsi).

    Döndürür:
        Hata metinleri listesi.
    """
    from app.hasta import blast_summary_text
    from app.ortak import example_bytes

    examples = example_images()
    chosen = list(examples.index[:n_examples] if n_examples else examples.index)
    paths = list(examples.loc[chosen, "dosya_yolu"])
    risk, blast = patient_expected(paths, model_key)
    errors = []
    start = time.time()
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.radio(key=MODEL_KEY).set_value(model_key)
    at.radio(key=MODE_KEY).set_value(PATIENT_MODE).run()
    at.session_state[PATIENT_KEY] = {"goruntuler": [{"veri": example_bytes(p), "ad": Path(p).name} for p in paths],
                                     "model": model_key, "etiket": "Hasta 1"}
    at.run(timeout=TIMEOUT)
    found = problems(at)
    off = patient_shown(at)
    ok_off = (off["deneysel_sonuc"] is None and not off["uyari"] and extra_card_state(at)[0] == "hayir"
              and off["pdf"] is not None and b"blast_tipi_v1" not in off["pdf"])
    ok_sum = (off["risk"] == risk["risk_seviyesi"] and off["toplam_hucre"] == risk["toplam_hucre"]
              and off["satir"] == len(paths))
    print(f"  {model_key}, {len(paths)} görüntü: risk {off['risk']} (beklenen {risk['risk_seviyesi']}), hücre "
          f"{off['toplam_hucre']} (beklenen {risk['toplam_hucre']}), tablo {off['satir']} satır, deneysel bölüm "
          f"{'kapalı' if ok_off else 'HATALI'}, adım şeridi {'tamam' if strip_done(at) else 'EKSİK'}, "
          f"{time.time() - start:.1f} sn" + (f", sorun: {found}" if found else ""))
    errors += [f"hasta {model_key}: {p}" for p in found]
    if not ok_sum:
        errors.append(f"hasta {model_key}: özet {off['risk']}/{off['toplam_hucre']}/{off['satir']}, beklenen "
                      f"{risk['risk_seviyesi']}/{risk['toplam_hucre']}/{len(paths)}")
    if not ok_off:
        errors.append(f"hasta {model_key}: deneysel bölüm varsayılan olarak kapalı değil veya PDF hatalı")
    if not strip_done(at):
        errors.append(f"hasta {model_key}: adım şeridi tamamlanmış görünmüyor")

    at.button(key=EXTRA_BUTTON).click().run(timeout=TIMEOUT)   # ek analiz kartı: tek kontrol noktası
    found = problems(at)
    on = patient_shown(at)
    expected = f"Sonuç: **{blast_summary_text(blast)}**"
    pdf = on["pdf"]
    ok_pdf = pdf is not None and pdf.startswith(b"%PDF") and b"blast_tipi_v1" in pdf
    print(f"    deneysel açık: {on['deneysel_sonuc']} (beklenen {expected}), uyarı "
          f"{'var' if on['uyari'] else 'YOK'}, hasta PDF {'OK' if ok_pdf else 'HATALI'} "
          f"({0 if pdf is None else len(pdf) // 1024} KB)" + (f", sorun: {found}" if found else ""))
    errors += [f"hasta {model_key} deneysel: {p}" for p in found]
    if on["deneysel_sonuc"] != expected:
        errors.append(f"hasta {model_key}: deneysel sonuç {on['deneysel_sonuc']}, beklenen {expected}")
    if not on["uyari"]:
        errors.append(f"hasta {model_key}: deneysel uyarı metni görünmüyor")
    if not ok_pdf:
        errors.append(f"hasta {model_key}: hasta PDF'i geçersiz veya blast_tipi_v1'i belirtmiyor")
    return errors


def check_patient_bad_image() -> list[str]:
    """
    Hasta modunda okunamayan bir görüntünün analizi durdurmadığını doğrular (hata mesajı + kalan görüntüyle özet).

    Döndürür:
        Hata metinleri listesi.
    """
    from app.ortak import example_bytes

    row = example_images().iloc[0]
    good = {"veri": example_bytes(row["dosya_yolu"]), "ad": Path(row["dosya_yolu"]).name}
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.session_state[MODE_KEY] = PATIENT_MODE
    at.session_state[PATIENT_KEY] = {"goruntuler": [{"veri": b"bozuk", "ad": "bozuk.png"}, good], "model": "v2",
                                     "etiket": "Deneme"}
    at.run(timeout=TIMEOUT)
    msgs = [e.value for e in at.error]
    shown = patient_shown(at)
    ok = (not at.exception and any(m.startswith("bozuk.png") and "okunamadı" in m for m in msgs)
          and shown["satir"] == 1 and shown["pdf"] is not None)
    print(f"  hasta modunda bozuk görüntü: {'OK' if ok else 'BAŞARISIZ'} ({msgs[:1]}, tablo {shown['satir']} satır)")
    return [] if ok else [f"hasta bozuk görüntü: mesajlar {msgs}, tablo {shown['satir']}, istisna "
                          f"{[e.value for e in at.exception]}"]


def check_bad_inputs() -> list[str]:
    """
    Bozuk dosyanın anlaşılır hata verdiğini ve hücresiz görüntünün çökmeden uyarı verdiğini doğrular.

    Döndürür:
        Hata metinleri listesi.
    """
    errors = []
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.session_state[INPUT_KEY] = {"veri": b"bu bir goruntu degil", "ad": "bozuk.png"}
    at.run(timeout=TIMEOUT)
    msgs = [e.value for e in at.error]
    ok = not at.exception and any("okunamadı" in m for m in msgs)
    print(f"  bozuk dosya: {'OK' if ok else 'BAŞARISIZ'} ({msgs[:1]})")
    if not ok:
        errors.append(f"bozuk dosya: beklenen hata mesajı yok ({msgs}, {[e.value for e in at.exception]})")

    blank = np.full((400, 400, 3), (232, 190, 200), np.uint8)   # düz pembe zemin: çekirdek yok
    at.session_state[INPUT_KEY] = {"veri": encode_png(blank), "ad": "bos_zemin.png"}
    at.run(timeout=TIMEOUT)
    msgs = [e.value for e in at.error]
    level = risk_level_shown(at)
    ok = not at.exception and level == "Değerlendirilemedi" and any("bulunamadı" in m for m in msgs)
    print(f"  hücresiz görüntü: {'OK' if ok else 'BAŞARISIZ'} (risk {level}, PDF "
          f"{'var' if pdf_from_button(at) else 'yok'})")
    if not ok:
        errors.append(f"hücresiz görüntü: risk {level}, mesajlar {msgs}, istisna {[e.value for e in at.exception]}")
    return errors


def check_layout() -> list[str]:
    """
    Görünüm öğelerini doğrular: hero metrik kartları (4 kart, değerler outputs/ CSV'leriyle aynı), kenar çubuğu
    sistem durumu (varsayılan model hazır, yeşil nokta), model kartı rozetleri, boş durumdaki işlem hattı şeridi ve
    ek analiz kartı. Hazır örnekler ayrı bölümdedir (check_ready_examples).

    Döndürür:
        Hata metinleri listesi.
    """
    from app.ortak import fmt_dec, hero_metrics, kaggle_test_f1, patient_level_score
    from src.config import ANALYSIS_MODELS

    errors = []
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    bodies = html_bodies(at)
    hero = next((b for b in bodies if "hero-metrikler" in b), "")
    n_cards = hero.count("class='hero-kart'")
    f1_ok = f">{fmt_dec(kaggle_test_f1()[0])}<" in hero
    patient_ok = f">{fmt_dec(patient_level_score()[0])}<" in hero
    print(f"  hero: {n_cards} metrik kartı (beklenen {len(hero_metrics())}), Kaggle F1 {'OK' if f1_ok else 'YOK'}, "
          f"hasta düzeyi {'OK' if patient_ok else 'YOK'}")
    if n_cards != 4 or not (f1_ok and patient_ok):
        errors.append(f"hero: {n_cards} kart, F1 {f1_ok}, hasta {patient_ok}")

    status = next((b for b in bodies if "durum-satir" in b), "")
    ready = "data-model='v2' data-durum='hazir'" in status
    print(f"  kenar çubuğu durumu: v2 {'hazır' if ready else 'HAZIR DEĞİL'}")
    if not ready:
        errors.append("kenar çubuğu: v2 hazır görünmüyor")

    captions = at.radio(key=MODEL_KEY).proto.captions
    badges_ok = len(captions) == len(ANALYSIS_MODELS) and all(
        c.count("-badge[") == 3 and "Kaggle F1" in c and "Dış özgüllük" in c for c in captions)
    print(f"  model kartı rozetleri: {'OK' if badges_ok else 'EKSİK'}")
    if not badges_ok:
        errors.append(f"model rozetleri: {captions}")

    idle = any("data-adim='-1'" in m.value for m in at.markdown)
    print(f"  boş durum şeridi: {'OK' if idle else 'YOK'}")
    if not idle:
        errors.append("boş durumda işlem hattı şeridi yok")

    import re

    extra = next((b for b in bodies if "class='ek-kart'" in b), "")
    on, mode = extra_card_state(at)
    n_pills = len(re.findall(r"class='hap hap-(?:turuncu|mor|gri)'", extra))
    blast_row = "data-model='blast_tipi_v1' data-durum='kapali'" in status
    extra_ok = (on == "hayir" and mode == "tek" and "Hasta modunda kullanılır" in extra and n_pills == 4
                and f"Hasta düzeyi {fmt_dec(patient_level_score()[0])}" in extra and blast_row)
    print(f"  ek analiz kartı (Tek görüntü modunda): {'OK' if extra_ok else 'HATALI'} (kapalı, soluk, {n_pills} rozet, "
          f"kenar çubuğu satırı {'var' if blast_row else 'YOK'})")
    if not extra_ok:
        errors.append(f"ek analiz kartı: açık {on}, mod {mode}, rozet {n_pills}, kenar satırı {blast_row}")
    at.button(key=EXTRA_BUTTON).click().run(timeout=TIMEOUT)
    on, mode = extra_card_state(at)
    side = next((b for b in html_bodies(at) if "durum-satir" in b), "")
    switched = (on == "evet" and mode == "hasta" and at.radio(key=MODE_KEY).value == PATIENT_MODE
                and "class='hap hap-acik'" in next((b for b in html_bodies(at) if "class='ek-kart'" in b), "")
                and "data-model='blast_tipi_v1' data-durum='acik'" in side and not problems(at))
    at.button(key=EXTRA_BUTTON).click().run(timeout=TIMEOUT)
    closed = extra_card_state(at)[0] == "hayir" and at.radio(key=MODE_KEY).value == PATIENT_MODE
    print(f"  ek analiz kartına tıklama: açar + Hasta moduna geçer {'OK' if switched else 'HATALI'}, ikinci tıklama "
          f"kapatır {'OK' if closed else 'HATALI'}")
    if not (switched and closed):
        errors.append(f"ek analiz kartı tıklaması: açma/geçiş {switched}, kapatma {closed}")
    at.radio(key=MODE_KEY).set_value("Tek görüntü").run()
    return errors


def check_scale() -> list[str]:
    """
    Görüntü ölçeği seçeneğini doğrular (yapay tek hücre görüntüsü ve bir hazır örnekle; üçüncü taraf görüntü gerekmez):
    varsayılan ve kart listesi, hazır ayar, elle giriş, tek hücre kırpımı, hasta modu, PDF metni, güvenilmez ölçek
    uyarısı, geçersiz elle değer.

    Döndürür:
        Hata metinleri listesi.
    """
    from app.ortak import example_bytes
    from src.config import SCALE_WARNING
    from src.pipeline import resolve_scale

    errors = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        """Tek bir koşulu yazdırır; sağlanmıyorsa hata listesine ekler."""
        print(f"  {name}: {'OK' if ok else 'BAŞARISIZ'}" + (f" ({detail})" if detail else ""))
        if not ok:
            errors.append(f"ölçek, {name}: {detail}")

    def note(at: AppTest) -> str:
        """Sonuç başlığındaki "Görüntü ölçeği: ..." satırı."""
        return next((c.value for c in at.caption if c.value.startswith("Görüntü ölçeği:")), "")

    # Yapay kırpım: soluk zemin, ortada mor çekirdek (90 px görüntü, çap 36 px); hiç eritrosit yok
    crop = np.full((90, 90, 3), (225, 205, 215), np.uint8)
    cv2.circle(crop, (45, 45), 18, (95, 45, 140), -1, cv2.LINE_AA)
    data = encode_png(crop)

    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    cards = at.radio(key="olcek_secimi")
    expander = [e.label for e in at.expander]
    check("varsayılan ve kartlar", cards.value == "oto" and len(cards.options) == 3 and "Elle gir" not in cards.options
          and "Gelişmiş ayarlar" in expander and not at.checkbox(key="olcek_elle_acik").value
          and not at.toggle(key="olcek_tek_hucre").value, f"{cards.value}, {list(cards.options)}")

    def analyze(scale: dict | None) -> AppTest:
        """Yapay kırpımı verilen ölçekle Tek görüntü modunda analiz eder."""
        at.session_state[INPUT_KEY] = {"veri": data, "ad": "kirpim.png", "model": "v2",
                                       **({"olcek": scale} if scale else {})}
        return at.run(timeout=TIMEOUT)

    analyze(None)
    warned = any(SCALE_WARNING in b for b in html_bodies(at)) or any(SCALE_WARNING in w.value for w in at.warning)
    check("eritrositsiz görüntüde uyarı", warned and not at.exception, note(at))
    for crop_on in (False, True):
        analyze({"scale": "la", "manual_diameter": None, "single_cell": crop_on})
        shown = note(at)
        pdf = pdf_from_button(at)
        warned = any(SCALE_WARNING in b for b in html_bodies(at)) or any(SCALE_WARNING in w.value for w in at.warning)
        ok = ("30,0 px (kaynak: hazır ayar, LeukemiaAttri 100x" in shown and ("tek hücre kırpımı" in shown) == crop_on
              and pdf is not None
              and (b"olcek: la 30.0 px" + (b" tek_hucre" if crop_on else b"")) in pdf and not warned and not problems(at))
        check(f"hazır ayar{' + tek hücre kırpımı' if crop_on else ''}", ok, f"{shown} {problems(at)}")

    # Widget yoluyla: hazır örnek + Gelişmiş ayarlar'dan elle giriş (kart seçimini geçersiz kılar)
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.button(key="ornek_kart_kaggle_all").click().run(timeout=TIMEOUT)
    at.radio(key="olcek_secimi").set_value("munih")
    at.checkbox(key="olcek_elle_acik").check().run(timeout=TIMEOUT)
    at.number_input(key="olcek_elle_px").set_value(12.0).run(timeout=TIMEOUT)
    at.button(key="analiz_et").click().run(timeout=TIMEOUT)
    pdf = pdf_from_button(at)
    check("elle giriş", "12,0 px (kaynak: elle)" in note(at) and pdf is not None
          and b"olcek: elle 12.0 px" in pdf and not problems(at), f"{note(at)} {problems(at)}")
    at.checkbox(key="olcek_elle_acik").uncheck().run(timeout=TIMEOUT)
    check("ölçek değişince not", any("görüntü ölçeği bu analizdekinden farklı" in i.value for i in at.info))
    at.button(key="analiz_et").click().run(timeout=TIMEOUT)
    # Kaggle yaymasına bilerek yanlış ölçek: hücreler elenir, uygulama çökmeden "Değerlendirilemedi" der
    check("Münih kartı", "96,0 px (kaynak: hazır ayar, Münih" in note(at) and not at.exception
          and risk_level_shown(at) == "Değerlendirilemedi", f"{note(at)}, risk {risk_level_shown(at)}")

    # Hasta modu: seçim aynı bileşenden geçer
    at.radio(key="olcek_secimi").set_value("la")
    at.radio(key=MODE_KEY).set_value(PATIENT_MODE).run(timeout=TIMEOUT)
    at.session_state[PATIENT_KEY] = {"goruntuler": [{"veri": example_bytes(p), "ad": Path(p).name}
                                                    for p in example_images()["dosya_yolu"][:2]], "model": "v2",
                                     "etiket": "Deneme", "olcek": {"scale": at.radio(key="olcek_secimi").value,
                                                                   "manual_diameter": None, "single_cell": False}}
    at.run(timeout=TIMEOUT)
    pdf = pdf_from_button(at, PATIENT_PDF_LABEL)
    check("hasta modu", "30,0 px (kaynak: hazır ayar" in note(at) and pdf is not None
          and b"olcek: la 30.0 px" in pdf and not problems(at), f"{note(at)} {problems(at)}")
    at.session_state[PATIENT_KEY] = {"goruntuler": [
        {"veri": example_bytes(example_images().iloc[0]["dosya_yolu"]), "ad": "ornek.jpg"},
        {"veri": data, "ad": "kirpim.png"}], "model": "v2", "etiket": "Deneme"}
    at.run(timeout=TIMEOUT)
    check("hasta modunda uyarı", any(SCALE_WARNING in w.value and "2)" in w.value for w in at.warning),
          str([w.value for w in at.warning]))
    try:
        resolve_scale("elle", None)
        check("geçersiz elle değer", False, "hata verilmedi")
    except ValueError:
        check("geçersiz elle değer", True)
    return errors


def dominant_shown(at: AppTest) -> str:
    """Yorum kartındaki "Baskın lösemi tipi" satırı (yoksa boş)."""
    return next((m.value for m in at.markdown if m.value.startswith("**Baskın lösemi tipi")), "")


def settings_shown(at: AppTest) -> tuple:
    """Widget'lardaki (model, mod hasta mı, ölçek, kırpım, elle giriş, ek analiz) durumu."""
    return (at.radio(key=MODEL_KEY).value, at.radio(key=MODE_KEY).value == PATIENT_MODE,
            at.radio(key="olcek_secimi").value, at.toggle(key="olcek_tek_hucre").value,
            at.checkbox(key="olcek_elle_acik").value, extra_card_state(at)[0] == "evet")


def check_ready_examples() -> list[str]:
    """
    Hazır örnek gruplarını sınar: üç bilgi satırı; seçilince uygulanan ayarlar, bilgi kutusu ve beklenen sonuç; ayarın
    sonradan elle değiştirilebilmesi; Münih örneğinde önce v2, sonra v4 ve yan yana karşılaştırma; yerel klasör yokken
    Pakistan grubunun gizlenmesi. Yerel hasta verisi olmayan bilgisayarda hasta örnekleri atlanır (yazdırılır).

    Döndürür:
        Hata metinleri listesi.
    """
    import app.hazir_ornekler as ready

    errors = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        """Tek bir koşulu yazdırır; sağlanmıyorsa hata listesine ekler."""
        print(f"  {name}: {'OK' if ok else 'BAŞARISIZ'}" + (f" ({detail})" if detail else ""))
        if not ok:
            errors.append(f"hazır örnek, {name}: {detail}")

    def cards(at: AppTest) -> set[str]:
        """Sayfadaki örnek kartlarının anahtarları."""
        return {b.key.removeprefix("ornek_kart_") for b in at.button if b.key and b.key.startswith("ornek_kart_")}

    def expect(at: AppTest, key: str, model_key: str) -> None:
        """Gösterilen risk seviyesi ve baskın tipin örnekte yazan beklenen sonuçla aynı olduğunu sınar."""
        level, kind = ready.EXAMPLES[key]["beklenen"][model_key]
        shown, text = risk_level_shown(at), dominant_shown(at)
        ok = shown == level and (kind == "—" or kind in text.split(":**", 1)[-1]) and strip_done(at) and not problems(at)
        check(f"{key}, {model_key} sonucu", ok, f"risk {shown}, {text} {problems(at) or ''}")

    kinds = pd.read_csv(ROOT / "outputs" / "risk" / "ornek_secimi_kalibre.csv").set_index("dosya_yolu")["kaynak"]
    split = pd.read_csv(ROOT / "outputs" / "external" / "munich_bolum.csv").set_index("id")["bolum"]
    kaggle = [ex["yol"] for ex in ready.EXAMPLES.values() if ex["grup"] == "kaggle"]
    check("kaynaklar", all(kinds[p] == "bilinmiyor" for p in kaggle) and split["LYT/LYT_3721.tiff"] == "test"
          and (ROOT / "app" / "ornekler" / "KAYNAK.txt").exists(), "Kaggle 'bilinmiyor', Münih TEST, atıf dosyası")

    local = bool(ready.group_examples("pakistan"))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    visible = {k for k, ex in ready.EXAMPLES.items() if ex["grup"] != "pakistan" or local}
    facts = [b for b in html_bodies(at) if "class='ornek-bilgi'" in b]
    page = " ".join(html_bodies(at))
    check("gruplar ve bilgiler", cards(at) == visible and len(facts) == len(visible)
          and all(x in f for f in facts for x in ("Gerçek cevap", "Önerilen ayar", "Beklenen sonuç"))
          and ready.MUNICH_CREDIT in page and not problems(at), f"{len(facts)} kart, yerel hasta verisi {local}")

    # Önce ayarları bozup örneğin hepsini geri aldığını sına
    at.radio(key=MODEL_KEY).set_value("v4")
    at.toggle(key="olcek_tek_hucre").set_value(True)
    at.checkbox(key="olcek_elle_acik").check().run(timeout=TIMEOUT)
    for key in ("kaggle_all", "kaggle_aml", "kaggle_healthy"):
        at.button(key=f"ornek_kart_{key}").click().run(timeout=TIMEOUT)
        box = [i.value for i in at.info if i.value.startswith("Bu örnek için uygulanan ayarlar")]
        check(f"{key} ayarları", settings_shown(at) == ("v2", False, "oto", False, False, False)
              and any("v2 · Otomatik ölçek · Tek görüntü" in b and "sonradan" not in b for b in box),
              f"{settings_shown(at)} {box}")
        expect(at, key, "v2")
    at.radio(key="olcek_secimi").set_value("la").run(timeout=TIMEOUT)
    check("ayar elle değişir", at.radio(key="olcek_secimi").value == "la" and not problems(at)
          and any("Ayarları sonradan değiştirdiniz" in i.value for i in at.info))

    # Münih: model seçilmez, analiz kullanıcıya bırakılır
    at.radio(key=MODEL_KEY).set_value("v2")
    at.button(key="ornek_kart_munih_lenfosit").click().run(timeout=TIMEOUT)
    check("Münih ayarları", settings_shown(at) == ("v2", False, "munih", False, False, False)
          and risk_level_shown(at) is None and any(m.value.startswith("Önce v2 ile analiz edin, sonra v4 kartına geçip")
                                                   for m in at.markdown), str(settings_shown(at)))
    for model_key in ("v2", "v4"):
        at.radio(key=MODEL_KEY).set_value(model_key).run(timeout=TIMEOUT)
        at.button(key="analiz_et").click().run(timeout=TIMEOUT)
        expect(at, "munih_lenfosit", model_key)
    at.button(key="ornek_kart_munih_lenfosit").click().run(timeout=TIMEOUT)
    check("Münih seçimi modeli değiştirmez", at.radio(key=MODEL_KEY).value == "v4")
    at.button(key="ornek_karsilastir_dugme").click().run(timeout=TIMEOUT)
    levels = [m.value.split("data-risk='", 1)[1].split("'", 1)[0] for m in at.markdown if "data-risk='" in m.value]
    cells = [m.value for m in at.markdown if m.value.startswith("Hücre 1:")]
    check("v2 / v4 karşılaştır", levels == ["Yüksek", "Düşük"] and len(cells) == 2 and "**AML**" in cells[0]
          and "**Healthy**" in cells[1] and not problems(at), f"{levels} {cells} {problems(at) or ''}")

    if local:
        for key in ("hasta_all", "hasta_aml"):
            at.button(key=f"ornek_kart_{key}").click().run(timeout=TIMEOUT)
            box = " ".join(i.value for i in at.info)
            check(f"{key} ayarları", settings_shown(at) == ("v4", True, "la", True, False, True)
                  and "Tek hücre kırpımı · Hasta modu · Ek analiz" in box, str(settings_shown(at)))
            level, kind = ready.EXAMPLES[key]["beklenen"]["v4"]
            blast = next((m.value for m in at.markdown if m.value.startswith("Sonuç: **")), "")
            check(f"{key} sonucu", risk_level_shown(at) == level and kind in dominant_shown(at).split(":**", 1)[-1]
                  and blast.startswith(f"Sonuç: **{ready.EXAMPLES[key]['blast']} ") and not problems(at)
                  and pdf_from_button(at, PATIENT_PDF_LABEL) is not None,
                  f"risk {risk_level_shown(at)}, {dominant_shown(at)}, {blast} {problems(at) or ''}")
        at.button(key="ornek_kart_kaggle_all").click().run(timeout=TIMEOUT)
        check("hastadan Kaggle'a dönüş", settings_shown(at) == ("v2", False, "oto", False, False, False)
              and not problems(at), str(settings_shown(at)))
    else:
        print("  hasta örnekleri: ATLANDI (yerel veri yok)")

    original = ready.LOCAL_PATIENT_DIR
    try:
        ready.LOCAL_PATIENT_DIR = ROOT / "olmayan_klasor"
        at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
        for mode in ("Tek görüntü", PATIENT_MODE):
            at.radio(key=MODE_KEY).set_value(mode).run(timeout=TIMEOUT)
            hidden = (not any(k.startswith("hasta_") for k in cards(at)) and len(cards(at)) == 4
                      and ready.GROUPS["pakistan"]["ad"] not in " ".join(html_bodies(at))
                      and any("Yerel veri bulunamadı" in c.value for c in at.caption) and not problems(at))
            check(f"yerel veri yokken 3. grup gizli ({mode})", hidden, str(sorted(cards(at))))
    finally:
        ready.LOCAL_PATIENT_DIR = original
    return errors


def check_model_load_errors() -> list[str]:
    """
    Model yükleme hatalarının sonsuz bekleme yerine açık bir mesajla gösterildiğini doğrular:
    - describe_load_error: dosya yok ve Smart App Control (DLL engeli) mesajları;
    - dosyası olmayan bir model seçilince "bulunamadı" hatası ve "Yeniden dene" butonu;
    - takılan bir yüklemede (MODEL_LOAD_TIMEOUT 1 sn'ye indirilir, yükleme 4 sn sürer) zaman aşımı mesajı, sayfa
      sınır kadar bekleyip durur.
    Deneme modelleri yalnızca bu kontrol süresince config.ANALYSIS_MODELS'e eklenir.

    Döndürür:
        Hata metinleri listesi.
    """
    import app.ortak as ortak
    import src.pipeline as pipeline
    from src.config import ANALYSIS_MODELS

    errors = []
    missing = ortak.describe_load_error(FileNotFoundError(2, "No such file"), "v2")
    blocked = ortak.describe_load_error(ImportError("DLL load failed while importing _openmp_helpers: An Application "
                                                    "Control policy has blocked this file."), "v2")
    ok = "bulunamadı" in missing["baslik"] and "scikit-learn yüklenemedi" in blocked["baslik"] and "WSL" in blocked["metin"]
    print(f"  hata açıklamaları (dosya yok, DLL engeli): {'OK' if ok else 'BAŞARISIZ'}")
    if not ok:
        errors.append(f"hata açıklamaları: {missing}, {blocked}")

    original_info, original_timeout = pipeline.model_info, ortak.MODEL_LOAD_TIMEOUT
    ANALYSIS_MODELS["deneme_yok"] = {"dosya": "olmayan_model_dosyasi", "ad": "Deneme (dosya yok)", "aciklama": "test"}
    ANALYSIS_MODELS["deneme_yavas"] = {**ANALYSIS_MODELS["v2"], "ad": "Deneme (yavaş)"}

    def slow_info(model_key: str = "v2") -> dict:
        """Takılan yüklemeyi taklit eder: deneme_yavas için 4 sn bekler."""
        if model_key == "deneme_yavas":
            time.sleep(4)
        return original_info(model_key)

    try:
        at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
        start = time.time()
        at.radio(key=MODEL_KEY).set_value("deneme_yok").run(timeout=TIMEOUT)
        msgs = [e.value for e in at.error]
        retry = any(b.key == "model_yeniden_dene_deneme_yok" for b in at.button)
        ok = not at.exception and any("bulunamadı" in m and "olmayan_model_dosyasi" in m for m in msgs) and retry
        print(f"  dosyası olmayan model: {'OK' if ok else 'BAŞARISIZ'} ({time.time() - start:.1f} sn, "
              f"yeniden dene butonu {'var' if retry else 'YOK'})")
        if not ok:
            errors.append(f"dosyası olmayan model: {msgs}, {[e.value for e in at.exception]}")

        pipeline.model_info, ortak.MODEL_LOAD_TIMEOUT = slow_info, 1
        start = time.time()
        at.radio(key=MODEL_KEY).set_value("deneme_yavas").run(timeout=TIMEOUT)
        took = time.time() - start
        msgs = [e.value for e in at.error]
        ok = not at.exception and any("sn içinde yüklenemedi" in m and "WSL" in m for m in msgs) and took < 4
        print(f"  takılan yükleme: {'OK' if ok else 'BAŞARISIZ'} (sayfa {took:.1f} sn bekledi, sınır 1 sn)")
        if not ok:
            errors.append(f"takılan yükleme: {took:.1f} sn, {msgs}")
    finally:
        pipeline.model_info, ortak.MODEL_LOAD_TIMEOUT = original_info, original_timeout
        ANALYSIS_MODELS.pop("deneme_yok", None)
        ANALYSIS_MODELS.pop("deneme_yavas", None)
    return errors


def check_all_examples() -> list[str]:
    """Model seçiciyi ve kayıtlı 7 görüntüyü seçilebilen her modelle dener; hata metinlerini döndürür."""
    from src.config import ANALYSIS_MODELS

    errors = check_default_model()
    for k, model_key in enumerate(ANALYSIS_MODELS):
        print(f" Model {ANALYSIS_MODELS[model_key]['ad']}")
        errors += check_examples(model_key, interactions=k == 0)
    return errors


def check_patients() -> list[str]:
    """Hasta modunu iki modelle ve bozuk bir görüntüyle dener; hata metinlerini döndürür."""
    return check_patient("v2", PATIENT_EXAMPLES) + check_patient("v4", None) + check_patient_bad_image()


SECTIONS = {
    "1": ("Sayfalar", check_pages),
    "2": ("Model seçici ve 7 kayıtlı görüntü", check_all_examples),
    "3": ("Hasta modu", check_patients),
    "4": ("Hatalı girdiler", check_bad_inputs),
    "5": ("Görünüm öğeleri", check_layout),
    "6": ("Görüntü ölçeği", check_scale),
    "7": ("Model yükleme hataları", check_model_load_errors),
    "8": ("Hazır örnekler", check_ready_examples),
}


def main(argv: list[str] | None = None) -> int:
    """
    Kontrolleri çalıştırır ve özeti yazdırır.

    Parametreler:
        argv: Çalıştırılacak bölüm numaraları (SECTIONS); boşsa hepsi. Bölümler birbirinden bağımsızdır.

    Döndürür:
        Çıkış kodu (0 başarılı, 1 başarısız).
    """
    start = time.time()
    chosen = (sys.argv[1:] if argv is None else argv) or list(SECTIONS)
    unknown = [c for c in chosen if c not in SECTIONS]
    if unknown:
        print(f"Bilinmeyen bölüm: {unknown}; geçerli: {list(SECTIONS)}")
        return 1
    errors = []
    for key in chosen:
        title, func = SECTIONS[key]
        print(f"{key}) {title}")
        errors += func()
    print(f"\nSüre: {time.time() - start:.0f} sn")
    if errors:
        print(f"BAŞARISIZ: {len(errors)} sorun")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("TÜM KONTROLLER GEÇTİ" if len(chosen) == len(SECTIONS) else f"SEÇİLEN KONTROLLER GEÇTİ: {', '.join(chosen)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
