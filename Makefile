# Makefile: Proje otomasyonu için komutlar

# Değişkenler
VENV = .venv
PYTHON = $(VENV)/bin/python
PIP = $(VENV)/bin/pip

# .PHONY hedefler dosyalarla çakışmaz
.PHONY: setup ingest run eval clean help

# Varsayılan hedef
help:
	@echo "Komutlar:"
	@echo "  make setup   : Sanal ortamı kurar ve kütüphaneleri yükler"
	@echo "  make ingest  : PDF'i okur ve vektör veritabanını oluşturur"
	@echo "  make run     : Streamlit uygulamasını başlatır"
	@echo "  make eval    : RAG sistemini değerlendirir (Ragas + MLflow)"
	@echo "  make clean   : Geçici dosyaları ve veritabanını temizler"

# Kurulum
setup:
	test -d $(VENV) || python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "Kurulum tamamlandı! .env dosyanızı oluşturmayı unutmayın."

# Veri Hazırlığı
ingest:
	$(PYTHON) src/legal_rag/ingestion.py

# Uygulamayı Çalıştır
run:
	$(VENV)/bin/streamlit run app/streamlit_app.py

# Değerlendirme
eval:
	$(PYTHON) src/legal_rag/evaluate.py

# Temizlik
clean:
	rm -rf __pycache__
	rm -rf $(VENV)
	rm -rf data/chroma
	rm -rf mlruns
	rm -f mlflow.db
	find . -type d -name "__pycache__" -exec rm -rf {} +
