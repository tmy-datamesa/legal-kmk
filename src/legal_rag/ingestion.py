import os
import sys
import logging
from langchain_community.document_loaders import PyPDFLoader
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

# Config modülünü bulmak için path ayarı
# Eğer script doğrudan çalıştırılırsa, üst dizini path'e ekleriz
if __name__ == "__main__":
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.legal_rag import config
else:
    from . import config

# Loglama Ayarları
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def main():
    """
    Ana veri hazırlığı fonksiyonu.
    1. PDF dosyasını okur.
    2. Metni küçük parçalara böler.
    3. Gemini Embeddings ile vektörleştirir.
    4. ChromaDB'ye kaydeder.
    """
    
    # 0. Ön Kontroller
    if not config.GOOGLE_API_KEY:
        logger.error("HATA: GOOGLE_API_KEY bulunamadı! Lütfen .env dosyasını kontrol edin.")
        sys.exit(1)
        
    if not os.path.exists(config.DATA_PATH):
        logger.error(f"HATA: Veri dosyası bulunamadı: {config.DATA_PATH}")
        sys.exit(1)
    
    logger.info("=== Veri Hazırlığı Başlıyor ===")
    
    # 1. PDF Yükleme
    logger.info(f"PDF yükleniyor: {config.DATA_PATH}")
    try:
        loader = PyPDFLoader(config.DATA_PATH)
        documents = loader.load()
        logger.info(f"Yüklenen toplam sayfa sayısı: {len(documents)}")
    except Exception as e:
        logger.error(f"PDF yüklenirken hata oluştu: {e}")
        sys.exit(1)

    # 2. Metin Parçalama (Chunking)
    logger.info("Metin parçalanıyor...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, # Daha geniş bağlam için artırıldı
        chunk_overlap=400,
        separators=["\n\n", "\n", " ", ""] # Standart ayırıcılar yeterli olabilir
    )
    
    chunks = text_splitter.split_documents(documents)
    logger.info(f"Oluşturulan metin parçası (chunk) sayısı: {len(chunks)}")
    
    if not chunks:
        logger.error("HATA: Hiçbir metin parçası oluşturulamadı!")
        sys.exit(1)

    # 3. Vektör Veritabanı Oluşturma
    logger.info(f"Vektör veritabanı oluşturuluyor: {config.CHROMA_PERSIST_DIRECTORY}")
    
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model=config.EMBEDDING_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY
        )
        
        # Eğer klasör varsa temizle (opsiyonel, temiz kurulum için)
        if os.path.exists(config.CHROMA_PERSIST_DIRECTORY):
            logger.info("Eski veritabanı dosyaları temizleniyor...")
            import shutil
            shutil.rmtree(config.CHROMA_PERSIST_DIRECTORY)
        
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=config.CHROMA_PERSIST_DIRECTORY
        )
        
        # Yeni versiyonlarda persist() otomatik olabilir ama garanti olsun
        # vectorstore.persist() 
        
        logger.info("Vektör veritabanı başarıyla kaydedildi.")
        
    except Exception as e:
        logger.error(f"Vektör veritabanı oluşturulurken hata: {e}")
        sys.exit(1)
        
    logger.info("=== İşlem Başarıyla Tamamlandı ===")

if __name__ == "__main__":
    main()
