import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
from PIL import Image
import os
import json


class RealtimeSkinAnalyzer:
    def __init__(self):
        self.model = None
        self.class_names = [
            'Akne (Sivilce)',
            'Rozasea (Gül Hastalığı)',
            'Egzama (Atopik Dermatit)',
            'Sedef Hastalığı (Psoriasis)',
            'Melanom (Cilt Kanseri)',
            'Benign (İyi Huylu Lezyon)',
            'Kurdeşen (Ürtiker)',
            'Mantar Enfeksiyonu',
            'Vitiligo',
            'Sağlıklı Cilt'
        ]

        # Detaylı çözüm önerileri
        self.solutions = {
            'Akne (Sivilce)': {
                'acil': 'Sivilceleri sıkmayın! Bu enfeksiyona ve izlere yol açabilir.',
                'tedavi': [
                    'Benzoyl peroksit veya salisilik asit içeren temizleyiciler kullanın',
                    'Günde 2 kez hafif bir yüz temizleyicisi ile yıkayın',
                    'Komodojenik olmayan (gözenek tıkamayan) ürünler tercih edin',
                    'Reçeteli topikal retinoidler için dermatoloğa danışın'
                ],
                'evde_cozum': [
                    'Çay ağacı yağı (seyreltilmiş) sürün',
                    'Bal ve tarçın maskesi uygulayın',
                    'Yeşil çay kompresi yapın',
                    'Bol su için ve yağlı yiyeceklerden kaçının'
                ],
                'uzman': 'Dermatoloji uzmanı',
                'aciliyet': 'Orta - 1-2 hafta içinde doktora görünün'
            },

            'Rozasea (Gül Hastalığı)': {
                'acil': 'Tetkikleyicilerden kaçının: baharatlı yiyecekler, alkol, sıcak içecekler, güneş.',
                'tedavi': [
                    'Hafif, nazik temizleyiciler kullanın',
                    'Güneş koruyucu (SPF 30+) her gün uygulayın',
                    'Metronidazol veya azelaik asit kremleri',
                    'Lazer tedavileri için dermatoloğa danışın'
                ],
                'evde_cozum': [
                    'Soğuk kompres uygulayın',
                    'Yeşil tonlu makyaj ürünleri kızarıklığı gizleyebilir',
                    'Aloe vera jeli sürün',
                    'Stres yönetimi yapın'
                ],
                'uzman': 'Dermatoloji uzmanı',
                'aciliyet': 'Orta - 1 ay içinde doktora görünün'
            },

            'Egzama (Atopik Dermatit)': {
                'acil': 'Kaşıntıyı kontrol altına alın! Kaşımak durumu kötüleştirir.',
                'tedavi': [
                    'Kortikosteroid kremler (doktor önerisiyle)',
                    'Nemlendiricileri bolca kullanın',
                    'Antihistaminikler kaşıntıyı azaltabilir',
                    'Tetkikleyicilerden kaçının (yün, sabun, stres)'
                ],
                'evde_cozum': [
                    'Yulaf ezmesi banyosu yapın',
                    'Hindistan cevizi yağı sürün',
                    'Nemli pansuman uygulayın',
                    'Pamuklu giysiler tercih edin'
                ],
                'uzman': 'Dermatoloji veya Alerji uzmanı',
                'aciliyet': 'Orta - Şiddetliyse hemen doktora'
            },

            'Sedef Hastalığı (Psoriasis)': {
                'acil': 'Kaşımayın! Sedefte Koebner fenomeni (yaralanma bölgesinde yeni lezyon) oluşabilir.',
                'tedavi': [
                    'Topikal kortikosteroidler',
                    'D vitamini analogları (kalsipotriol)',
                    'Fototerapi (ışık tedavisi)',
                    'Sistemik ilaçlar (biyolojik ajanlar)'
                ],
                'evde_cozum': [
                    'Deniz tuzu banyosu yapın',
                    'Aloe vera uygulayın',
                    'Omega-3 takviyesi alın',
                    'Stresi azaltın ve sağlıklı beslenin'
                ],
                'uzman': 'Dermatoloji uzmanı',
                'aciliyet': 'Yüksek - En kısa sürede doktora'
            },

            'Melanom (Cilt Kanseri)': {
                'acil': 'ACİL! Bu potansiyel olarak ölümcül bir cilt kanseri olabilir. Hemen tıbbi yardım alın!',
                'tedavi': [
                    'Cerrahik eksizyon (şüpheli benin alınması)',
                    'İmmünoterapi',
                    'Hedefe yönelik tedaviler',
                    'Radyoterapi veya kemoterapi'
                ],
                'evde_cozum': [
                    'Güneşten korunun, yüksek SPF kullanın',
                    'Kendi kendinize ben muayenesi yapın',
                    'Benlerinizi düzenli fotoğraflayın',
                    'ABCDE kuralını hatırlayın: Asimetri, Sınır, Renk, Çap, Değişim'
                ],
                'uzman': 'Dermatoloji (Dermatoskopi uzmanı) ve Onkoloji',
                'aciliyet': 'ÇOK YÜKSEK - HEMEN doktora başvurun!'
            },

            'Benign (İyi Huylu Lezyon)': {
                'acil': 'Genellikle zararsızdır ancak değişiklikleri izleyin.',
                'tedavi': [
                    'Genellikle tedavi gerektirmez',
                    'Kozmetik nedenlerle alınabilir',
                    'Düzenli izlem yeterlidir',
                    'Değişiklik olursa dermatoloğa başvurun'
                ],
                'evde_cozum': [
                    'Güneşten koruyun',
                    'Tahrişten kaçının',
                    'Aylık kendi kendinize kontrol yapın',
                    'Fotoğraflayarak takip edin'
                ],
                'uzman': 'Dermatoloji (kontrol amaçlı)',
                'aciliyet': 'Düşük - Rutin kontrol yeterli'
            },

            'Kurdeşen (Ürtiker)': {
                'acil': 'Nefes darlığı, dilde şişme varsa ACİL SERVİS!',
                'tedavi': [
                    'Antihistaminikler (cetirizin, loratadin)',
                    'Şiddetli vakalarda kortikosteroidler',
                    'Tetkikleyiciyi belirleyip kaçının',
                    'Soğuk kompres'
                ],
                'evde_cozum': [
                    'Soğuk duş alın',
                    'Yulaf ezmesi banyosu yapın',
                    'Rahat, pamuklu giysiler giyin',
                    'Stresi azaltın'
                ],
                'uzman': 'Alerji ve İmmünoloji uzmanı',
                'aciliyet': 'Akutsa hemen, kronikse rutin'
            },

            'Mantar Enfeksiyonu': {
                'acil': 'Bulaşıcıdır! Havlu ve kişisel eşyaları ortak kullanmayın.',
                'tedavi': [
                    'Topikal antifungal kremler (klotrimazol, terbinafin)',
                    'Yaygınsa oral antifungal ilaçlar',
                    'Bölgeyi kuru tutun',
                    'Antifungal tozlar kullanın'
                ],
                'evde_cozum': [
                    'Elma sirkesi (seyreltilmiş) uygulayın',
                    'Hindistan cevizi yağı sürün',
                    'Çay ağacı yağı (seyreltilmiş)',
                    'Pamuklu çorap giyin, ayakları kuru tutun'
                ],
                'uzman': 'Dermatoloji',
                'aciliyet': 'Orta - 1-2 hafta içinde doktora'
            },

            'Vitiligo': {
                'acil': 'Kozmetik bir sorun, genellikle acil değil.',
                'tedavi': [
                    'Topikal kortikosteroidler',
                    'Topikal kalsinörin inhibitörleri',
                    'Fototerapi (Narrow-band UVB)',
                    'Deri grefti (stabil vakalarda)'
                ],
                'evde_cozum': [
                    'Güneş koruyucu kullanın (beyaz lekeler yanar)',
                    'Kapatıcı makyaj ürünleri',
                    'D vitamini takviyesi',
                    'Psikolojik destek'
                ],
                'uzman': 'Dermatoloji',
                'aciliyet': 'Düşük - Rutin kontrol'
            },

            'Sağlıklı Cilt': {
                'acil': 'Cildiniz sağlıklı görünüyor!',
                'tedavi': [
                    'Düzenli cilt bakımı yapın',
                    'Güneş koruyucu kullanın',
                    'Nemlendirici uygulayın',
                    'Sağlıklı beslenin'
                ],
                'evde_cozum': [
                    'Bol su için',
                    'Düzenli uyuyun',
                    'Stresten uzak durun',
                    'Sigara ve alkolden kaçının'
                ],
                'uzman': 'Yıllık dermatoloji kontrolü',
                'aciliyet': 'Acil değil - rutin kontrol yeterli'
            }
        }

        self.img_size = (224, 224)

    def create_model(self):
        """Daha gelişmiş model oluştur"""
        base_model = tf.keras.applications.EfficientNetB0(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet'
        )
        base_model.trainable = False

        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dense(len(self.class_names), activation='softmax')
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC()]
        )

        self.model = model
        return model

    def preprocess_frame(self, frame):
        """Kareyi ön işleme tabi tut"""
        # RGB'ye dönüştür
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
        elif frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Boyutlandır
        frame = cv2.resize(frame, self.img_size)

        # Normalize et
        frame = frame.astype('float32') / 255.0

        return frame

    def analyze_frame(self, frame):
        """Tek bir kareyi analiz et"""
        if self.model is None:
            return None

        # Ön işleme
        processed = self.preprocess_frame(frame)

        # Tahmin
        predictions = self.model.predict(np.expand_dims(processed, axis=0), verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]

        return {
            'class': self.class_names[predicted_class],
            'confidence': float(confidence),
            'all_predictions': predictions[0],
            'solution': self.solutions.get(self.class_names[predicted_class], {})
        }

    def get_solution_text(self, disease_name):
        """Hastalık için çözüm önerisi metni oluştur"""
        solution = self.solutions.get(disease_name, {})

        if not solution:
            return "Bu hastalık için çözüm önerisi bulunamadı."

        text = f"⚠️ **ACİL UYARI:** {solution.get('acil', 'Bilgi yok')}\n\n"
        text += f"🏥 **TEDAVİ YÖNTEMLERİ:**\n"
        for tedavi in solution.get('tedavi', []):
            text += f"• {tedavi}\n"

        text += f"\n🏠 **EVDE UYGULANABİLECEK ÇÖZÜMLER:**\n"
        for cozum in solution.get('evde_cozum', []):
            text += f"• {cozum}\n"

        text += f"\n👨‍⚕️ **GİDİLECEK UZMAN:** {solution.get('uzman', 'Dermatoloji')}\n"
        text += f"⏰ **ACİLİYET DURUMU:** {solution.get('aciliyet', 'Belirsiz')}"

        return text

    def save_model(self, path='realtime_skin_model.h5'):
        if self.model:
            self.model.save(path)

    def load_model(self, path='realtime_skin_model.h5'):
        if os.path.exists(path):
            self.model = keras.models.load_model(path)
            return True
        return False

# Test kodu
if __name__ == "__main__":
    print("Model sınıfı başarıyla yüklendi!")
    analyzer = RealtimeSkinAnalyzer()
    print("Model oluşturuluyor...")
    model = analyzer.create_model()
    print("Model özeti:")
    model.summary()
    print("Test başarılı!")