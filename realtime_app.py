import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import time
from realtime_model import RealtimeSkinAnalyzer  # <-- BURASI DÜZELDİ
import plotly.graph_objects as go
from collections import deque
import threading

# Sayfa yapılandırması
st.set_page_config(
    page_title="Gerçek Zamanlı Cilt Analizi",
    page_icon="🎥",
    layout="wide"
)

# CSS stilleri
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(90deg, #00b09b, #96c93d);
        color: white;
        border-radius: 10px;
        margin-bottom: 30px;
        animation: gradient 3s ease infinite;
    }
    @keyframes gradient {
        0% {background-position: 0% 50%;}
        50% {background-position: 100% 50%;}
        100% {background-position: 0% 50%;}
    }
    .emergency-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        margin: 10px 0;
    }
    .solution-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
        margin: 10px 0;
    }
    .info-box {
        padding: 15px;
        border-radius: 8px;
        background-color: #e3f2fd;
        border-left: 5px solid #2196f3;
        margin: 10px 0;
    }
    .confidence-high {
        color: #4caf50;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ff9800;
        font-weight: bold;
    }
    .confidence-low {
        color: #f44336;
        font-weight: bold;
    }
    .camera-feed {
        border: 3px solid #00b09b;
        border-radius: 10px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# Başlık
st.markdown("""
<div class='main-header'>
    <h1>🎥 Gerçek Zamanlı Cilt Analiz Sistemi</h1>
    <p>Kameranızı açın, cilt probleminizi anında analiz edelim ve çözüm önerileri sunalım</p>
</div>
""", unsafe_allow_html=True)

# Uyarı mesajı
st.markdown("""
<div class='emergency-box'>
    <h4>⚠️ ÖNEMLİ TIBBİ UYARI</h4>
    <p>Bu sistem yapay zeka destekli bir ön tanı aracıdır. Kesin teşhis ve tedavi için 
    mutlaka bir dermatoloji uzmanına danışınız. Acil durumlarda (şiddetli ağrı, hızlı yayılma, 
    kanama vb.) vakit kaybetmeden sağlık kuruluşuna başvurunuz!</p>
</div>
""", unsafe_allow_html=True)

# Session state başlatma
if 'analyzer' not in st.session_state:
    st.session_state.analyzer = RealtimeSkinAnalyzer()
    # Model yükle
    if not st.session_state.analyzer.load_model():
        st.session_state.analyzer.create_model()
        st.info("Yeni model oluşturuldu. Eğitim verisi ile eğitilmesi önerilir.")

if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = deque(maxlen=10)

if 'camera_active' not in st.session_state:
    st.session_state.camera_active = False

if 'last_analysis' not in st.session_state:
    st.session_state.last_analysis = None



# Sidebar
with st.sidebar:
    st.header("🎛️ Kontrol Paneli")

    # Kamera kontrolü
    camera_button = st.button(
        "📷 Kamerayı Başlat" if not st.session_state.camera_active else "⏹️ Kamerayı Durdur"
    )

    if camera_button:
        st.session_state.camera_active = not st.session_state.camera_active

    # Analiz ayarları
    st.subheader("⚙️ Analiz Ayarları")
    analysis_interval = st.slider(
        "Analiz Sıklığı (saniye)",
        min_value=1.0,
        max_value=5.0,
        value=2.0,
        step=0.5
    )

    confidence_threshold = st.slider(
        "Güven Eşiği",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.05
    )

    # Gelişmiş ayarlar
    with st.expander("🔬 Gelişmiş Ayarlar"):
        show_all_predictions = st.checkbox("Tüm tahminleri göster", value=True)
        save_snapshots = st.checkbox("Anlık görüntüleri kaydet", value=False)
        enable_sound = st.checkbox("Sesli uyarı", value=False)

    # Kullanım kılavuzu
    with st.expander("📖 Kullanım Kılavuzu"):
        st.markdown("""
        **Nasıl Kullanılır:**
        1. 'Kamerayı Başlat' butonuna tıklayın
        2. Cilt probleminizi kameraya net bir şekilde gösterin
        3. 2-3 saniye sabit tutun
        4. Analiz sonuçlarını ve çözüm önerilerini inceleyin

        **İpuçları:**
        - İyi aydınlatma sağlayın
        - Kamerayı net odaklayın
        - Bölgeyi temiz tutun
        - Makyajsız analiz daha doğrudur
        """)

# Ana içerik
col1, col2 = st.columns([3, 2])

with col1:
    st.header("📹 Canlı Kamera Görüntüsü")

    # Kamera görüntüsü için placeholder
    camera_placeholder = st.empty()

    # Analiz durumu
    status_placeholder = st.empty()

    if st.session_state.camera_active:
        # Kamerayı aç
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Kamera açılamadı! Lütfen kamera bağlantınızı kontrol edin.")
            st.session_state.camera_active = False
        else:
            # Son analiz zamanı
            last_analysis_time = time.time()

            try:
                while st.session_state.camera_active:
                    # Kare yakala
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Kare yakalanamadı!")
                        break

                    # Görüntüyü RGB'ye çevir
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    # Analiz zamanı kontrolü
                    current_time = time.time()
                    if current_time - last_analysis_time >= analysis_interval:
                        # Analiz yap
                        result = st.session_state.analyzer.analyze_frame(frame_rgb)

                        if result:
                            # Geçmişe ekle
                            st.session_state.analysis_history.append(result)
                            st.session_state.last_analysis = result

                            # Güven skoruna göre renk
                            confidence = result['confidence']
                            if confidence >= 0.8:
                                conf_color = (0, 255, 0)  # Yeşil
                                conf_text = "YÜKSEK GÜVEN"
                            elif confidence >= 0.6:
                                conf_color = (0, 255, 255)  # Sarı
                                conf_text = "ORTA GÜVEN"
                            else:
                                conf_color = (0, 0, 255)  # Kırmızı
                                conf_text = "DÜŞÜK GÜVEN"

                            # Görüntüye metin ekle
                            cv2.putText(frame_rgb, f"Teşhis: {result['class']}",
                                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                            cv2.putText(frame_rgb, f"Güven: %{confidence * 100:.1f}",
                                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, conf_color, 2)
                            cv2.putText(frame_rgb, conf_text,
                                        (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, conf_color, 2)

                        last_analysis_time = current_time

                    # Görüntüyü göster
                    camera_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)

                    # Durum güncelle
                    status_placeholder.info("🔄 Analiz devam ediyor... Kamerayı sabit tutun")

                    # Kısa bekleme
                    time.sleep(0.1)

            except Exception as e:
                st.error(f"Kamera hatası: {str(e)}")
            finally:
                cap.release()
                camera_placeholder.empty()
                status_placeholder.warning("⏸️ Kamera durduruldu")
    else:
        camera_placeholder.info("👆 Kamerayı başlatmak için sol menüdeki butona tıklayın")
        status_placeholder.empty()

with col2:
    st.header("🔍 Anlık Analiz Sonuçları")

    if st.session_state.last_analysis:
        result = st.session_state.last_analysis

        # Teşhis sonucu
        confidence = result['confidence']
        if confidence >= confidence_threshold:
            st.success(f"### 🏥 Teşhis: {result['class']}")

            # Güven göstergesi
            if confidence >= 0.8:
                st.markdown(f"<p class='confidence-high'>Güven: %{confidence * 100:.1f} (Yüksek)</p>",
                            unsafe_allow_html=True)
            elif confidence >= 0.6:
                st.markdown(f"<p class='confidence-medium'>Güven: %{confidence * 100:.1f} (Orta)</p>",
                            unsafe_allow_html=True)
            else:
                st.markdown(f"<p class='confidence-low'>Güven: %{confidence * 100:.1f} (Düşük)</p>",
                            unsafe_allow_html=True)
        else:
            st.warning(f"### 🤔 Düşük güven: {result['class']} (%{confidence * 100:.1f})")

        # Çözüm önerileri
        st.markdown("---")
        st.markdown("### 💡 Çözüm Önerileri")

        solution_text = st.session_state.analyzer.get_solution_text(result['class'])

        # Acil durum kontrolü
        if 'ACİL' in solution_text or 'hemen' in solution_text.lower():
            st.markdown(f"<div class='emergency-box'>{solution_text}</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='solution-box'>{solution_text}</div>",
                        unsafe_allow_html=True)

        # Tüm tahminler
        if show_all_predictions:
            st.markdown("---")
            st.markdown("### 📊 Detaylı Olasılıklar")

            # Plotly grafiği
            fig = go.Figure(data=[
                go.Bar(
                    x=list(st.session_state.analyzer.class_names),
                    y=result['all_predictions'],
                    marker_color=['#4CAF50' if i == np.argmax(result['all_predictions'])
                                  else '#FF9800' for i in range(len(result['all_predictions']))]
                )
            ])
            fig.update_layout(
                title="Sınıf Olasılıkları",
                xaxis_tickangle=-45,
                height=400,
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)

        # Analiz geçmişi
        with st.expander("📜 Analiz Geçmişi"):
            for i, hist in enumerate(reversed(list(st.session_state.analysis_history))):
                st.write(f"{i + 1}. {hist['class']} - %{hist['confidence'] * 100:.1f}")

    else:
        st.info("Henüz analiz yapılmadı. Kamerayı başlatın ve cilt probleminizi gösterin.")

# Alt bilgi ve kaynaklar
st.markdown("---")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    ### 📚 Kaynaklar
    - [Türk Dermatoloji Derneği](https://www.turkdermatoloji.org.tr/)
    - [American Academy of Dermatology](https://www.aad.org/)
    - [DermNet NZ](https://dermnetnz.org/)
    """)

with col2:
    st.markdown("""
    ### 🏥 Acil Durumlar
    - Nefes darlığı
    - Yaygın şişlik
    - Hızlı büyüyen lezyon
    - Kanama veya akıntı
    """)

with col3:
    st.markdown("""
    ### ⚕️ Düzenli Kontrol
    - Yılda 1 kez dermatoloji kontrolü
    - Kendi kendine cilt muayenesi
    - Risk faktörlerini bilin
    - Güneşten korunun
    """)

# Footer
st.markdown("---")
st.markdown(
    "<center>© 2024 Gerçek Zamanlı Cilt Analiz Sistemi v2.0 - "
    "Tıbbi teşhis amaçlı değildir | Yapay zeka destekli ön tanı sistemi</center>",
    unsafe_allow_html=True
)

# Otomatik kapanma için cleanup
if st.session_state.camera_active:
    st.session_state.camera_active = False