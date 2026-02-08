"""
Konfigürasyon (Ayarlar) Dosyası

Bu dosya projenin tüm ayarlarını tek bir yerde toplar.
Ortam değişkenlerini (.env) yükler ve sabitleri tanımlar.
"""

import os
from dotenv import load_dotenv

# .env dosyasını yükle
load_dotenv()

# API Anahtarları
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    # Uyarı: API key yoksa uygulama çalışmayabilir
    print("UYARI: GOOGLE_API_KEY bulunamadı. Lütfen .env dosyasını kontrol edin.")

# Model Ayarları
EMBEDDING_MODEL_NAME = "models/gemini-embedding-001" # Google Gemini Embedding
LLM_MODEL_NAME = "gemini-2.0-flash" # Hızlı ve uygun maliyetli model
CHROMA_PERSIST_DIRECTORY = os.path.join(os.getcwd(), "data/chroma")
DATA_PATH = os.path.join(os.getcwd(), "data/raw/kat-mulkiyeti-kanunu.pdf")

# RAG Ayarları
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVER_K = 10 # Kaç tane ilgili doküman getirilecek - Madde 20'yi yakalamak için artırıldı

# MLflow
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIMENT_NAME = "Legal_RAG_Experiment"
