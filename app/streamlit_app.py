"""
Streamlit arayüzü: Analiz, Model Performansı, Yöntem ve Hakkında sayfaları.

Çalıştırma (proje kökünden):
    streamlit run app/streamlit_app.py
Tarayıcıda: http://localhost:8501
"""

import sys
from pathlib import Path

import streamlit as st

# src ve app paketlerini import edebilmek için proje kökünü yola ekle
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import sayfa_analiz, sayfa_hakkinda, sayfa_performans, sayfa_yontem  # noqa: E402
from app.ortak import APP_NAME, inject_css, sidebar_brand, sidebar_footer, start_model_load  # noqa: E402


def main() -> None:
    """
    Sayfa ayarlarını yapar, stil dosyasını ekler, varsayılan modeli arka planda yüklemeye başlar; kenar çubuğunu
    (marka, ikonlu menü, sistem durumu ve uyarı) çizip seçili sayfayı çalıştırır. Streamlit'in hazır menüsü gizlenir
    (position="hidden"), menü st.page_link ile marka bloğunun altına kurulur; seçili sayfa vurgulanır (app/stil.css).
    Sistem durumu sayfa çalıştıktan sonra yeniden çizilir (sayfada yüklenen model hemen "hazır" görünsün).
    """
    st.set_page_config(page_title=APP_NAME, page_icon=":material/biotech:", layout="wide")
    inject_css()
    start_model_load()   # varsayılan model (v2) arka planda; ilk analizde beklenmesin
    pages = [
        st.Page(sayfa_analiz.page, title="Analiz", icon=":material/biotech:", url_path="analiz", default=True),
        st.Page(sayfa_performans.page, title="Model Performansı", icon=":material/monitoring:",
                url_path="performans"),
        st.Page(sayfa_yontem.page, title="Yöntem", icon=":material/account_tree:", url_path="yontem"),
        st.Page(sayfa_hakkinda.page, title="Hakkında", icon=":material/info:", url_path="hakkinda"),
    ]
    nav = st.navigation(pages, position="hidden")
    with st.sidebar:
        sidebar_brand()
        for p in pages:
            # Streamlit etkin bağlantıyı DOM'da işaretlemediği için açık sayfanın bağlantısı anahtarlı kapsayıcıya
            # konur; app/stil.css .st-key-menu_aktif onu mavi gradyanla vurgular.
            if p.url_path == nav.url_path:
                with st.container(key="menu_aktif"):
                    st.page_link(p)
            else:
                st.page_link(p)
        status = st.empty()
    sidebar_footer(status)
    nav.run()
    sidebar_footer(status)


main()
