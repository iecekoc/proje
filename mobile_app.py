import streamlit as st
import cv2
import numpy as np
from realtime_model import RealtimeSkinAnalyzer
import time

st.set_page_config(
    page_title="Cilt Analizi - Mobil",
    page_icon="📱",
    layout="centered"
)

# Basit ve mobil uyumlu arayüz
st.title("📱 Cilt Analiz Asistanı")
st.caption("Kamerayı cilt probleminize doğrultun, anında öneri alın")


# Model yükle
@st.cache_resource
def load_analyzer():
    analyzer = RealtimeSkinAnalyzer()
    if not analyzer.load_model():
        analyzer.create_model()
    return analyzer


analyzer = load_analyzer()

# Kamera seçeneği
img_file = st.camera_input("📸 Fotoğraf çekin")

if img_file is not None:
    with st.spinner("Analiz ediliyor..."):
        # Görüntüyü oku
        bytes_data = img_file.getvalue()
        img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Analiz yap
        result = analyzer.analyze_frame(img_rgb)

        if result:
            col1, col2 = st.columns(2)

            with col1:
                st.image(img_rgb, caption="Çekilen fotoğraf", use_column_width=True)

            with col2:
                confidence = result['confidence']
                if confidence >= 0.6:
                    st.success(f"### {result['class']}")
                else:
                    st.warning(f"### {result['class']} (Düşük güven)")

                st.metric("Güven Oranı", f"%{confidence * 100:.1f}")

            # Çözüm önerileri
            with st.expander("💡 Çözüm Önerilerini Göster", expanded=True):
                solution_text = analyzer.get_solution_text(result['class'])
                st.markdown(solution_text)

                if "ACİL" in solution_text:
                    st.error("⚠️ ACİL DURUM! Hemen doktora başvurun!")

            # Paylaş butonu
            if st.button("📤 Sonuçları Paylaş"):
                st.info("Paylaşım özelliği yakında eklenecek")
else:
    st.info("👆 Analiz için bir fotoğraf çekin")

    st.markdown("---")
    st.markdown("""
    ### Nasıl Kullanılır?
    1. **Fotoğraf çekin** butonuna tıklayın
    2. Cilt probleminizi net gösterin
    3. Analiz sonuçlarını bekleyin
    4. Çözüm önerilerini uygulayın

    ### Önemli Uyarı
    Bu uygulama tıbbi teşhis koymaz. Kesin teşhis için doktora danışın.
    """)