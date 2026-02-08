# ⚖️ Dijital Mevzuat Danışmanı (Legal-KMK)

**Dijital Mevzuat Danışmanı**, Kat Mülkiyeti Kanunu (KMK) hakkında sorularınızı cevaplayan yapay zeka destekli bir asistan uygulamasıdır. Google Gemini API ve RAG (Retrieval-Augmented Generation) teknolojilerini kullanarak, kanun metnine sadık kalarak vatandaşların sorularını yanıtlar.

Bu proje, bir Data Scientist Bootcamp bitirme projesi olarak hazırlanmıştır.

## 🚀 Özellikler

- **Belgeye Dayalı Cevaplama (RAG):** Sadece kanun metninden (KMK) bilgi alır, halüsinasyon görmez.
- **Şeffaf Kaynak:** Her cevabın hangi maddeye dayandığını belirtir.
- **Kullanıcı Dostu Arayüz:** Streamlit ile basit ve anlaşılır bir web arayüzü sunar.
- **MLOps Entegrasyonu:** MLflow ile deney takibi ve Ragas ile performans değerlendirmesi yapılır.
- **Türkçe Odaklı:** Tamamen Türkçe içerik ve dokümantasyon.

## 📂 Proje Yapısı

```
legal-kmk/
├── .env.example       # Örnek çevre değişkenleri dosyası
├── Makefile           # Proje komutları (kurulum, çalıştırma vb.)
├── README.md          # Proje dokümantasyonu
├── requirements.txt   # Gerekli Python kütüphaneleri
├── app/
│   └── streamlit_app.py  # Web arayüzü (Streamlit)
├── data/
│   ├── raw/           # Ham veri (PDF)
│   └── chroma/        # Vektör veritabanı (Otomatik oluşur)
├── src/
│   └── legal_rag/     # Ana Python paketi
│       ├── config.py     # Ayarlar
│       ├── ingestion.py  # Veri hazırlığı ve vektörleştirme
│       ├── rag.py        # RAG motoru ve LLM entegrasyonu
│       └── evaluate.py   # Ragas ile değerlendirme scipti
└── tests/
    └── test_rag.py    # Basit doğrulama testi
```

## 🛠️ Kurulum

Bu projeyi yerel bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyin. (Linux/WSL/MacOS önerilir)

### 1. Projeyi Klonlayın
```bash
git clone https://github.com/kullaniciadi/legal-kmk.git
cd legal-kmk
```

### 2. Sanal Ortamı Kurun
`Makefile` kullanarak kolayca kurulum yapabilirsiniz:
```bash
make setup
```
Bu komut `.venv` adında bir sanal ortam oluşturur ve kütüphaneleri yükler.

### 3. API Anahtarını Ayarlayın
Google Gemini API anahtarına ihtiyacınız var. `.env` dosyasını oluşturun:
```bash
cp .env.example .env
nano .env
```
`.env` dosyasını açıp `GOOGLE_API_KEY` kısmına kendi anahtarınızı yapıştırın.

## 🏃 Kullanım

### 1. Veri Hazırlığı (Ingestion)
Kanun metnini okuyup vektör veritabanına kaydetmek için:
```bash
make ingest
```
*Not: Bu işlem veritabanını `data/chroma` klasörüne kaydeder.*

### 2. Uygulamayı Çalıştırma
Streamlit arayüzünü başlatmak için:
```bash
make run
```
Tarayıcınızda otomatik olarak `http://localhost:8501` adresi açılacaktır.

## 📊 Değerlendirme (Evaluation)

Sistemin başarısını ölçmek için Ragas ve MLflow kullanılır.

```bash
make eval
```
Bu komut örnek sorular sorar, cevapları `evaluation_results.csv` dosyasına kaydeder ve MLflow üzerinde metrikleri (faithfulness, answer_relevancy) loglar.

MLflow arayüzünü görmek için:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## ⚠️ Sınırlamalar

- Bu sistem bir avukat değildir, sadece bilgilendirme amaçlıdır.
- Cevaplar, kullanılan dil modelinin (Gemini) yetenekleriyle sınırlıdır.
- Şu an sadece Kat Mülkiyeti Kanunu'nu kapsar.

## 📝 Lisans

Bu proje eğitim amaçlı hazırlanmıştır.
