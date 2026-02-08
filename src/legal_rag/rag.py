import google.generativeai as genai
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import logging
import os
import sys

# Local imports handling
try:
    from . import config
except ImportError:
    # Eğer bu dosya doğrudan çalıştırılırsa veya path sorunu varsa
    import config

logger = logging.getLogger(__name__)

class LegalMevzuatAsistani:
    """
    RAG (Retrieval-Augmented Generation) Sınıfı.
    Soruları cevaplamak için ChromaDB'den ilgili metinleri getirir ve Gemini'ye sorar.
    """
    
    def __init__(self):
        self._setup_logging()
        
        # API Key kontrolü
        if not config.GOOGLE_API_KEY:
            logger.error("API Key eksik!")
            raise ValueError("Google API Key bulunamadı! .env dosyasını kontrol edin.")

        logger.info("RAG servisi başlatılıyor...")
        
        # Gemini Konfigürasyonu
        genai.configure(api_key=config.GOOGLE_API_KEY)
        self.model = genai.GenerativeModel(config.LLM_MODEL_NAME)
        
        # Embedding ve Vector Store Bağlantısı
        try:
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model=config.EMBEDDING_MODEL_NAME,
                google_api_key=config.GOOGLE_API_KEY,
                task_type="retrieval_query"
            )
            
            if not os.path.exists(config.CHROMA_PERSIST_DIRECTORY):
                logger.warning(f"Vektör veritabanı bulunamadı: {config.CHROMA_PERSIST_DIRECTORY}. Lütfen önce 'make ingest' çalıştırın.")
            
            self.vectorstore = Chroma(
                persist_directory=config.CHROMA_PERSIST_DIRECTORY,
                embedding_function=self.embeddings
            )
            self.retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": config.RETRIEVER_K}
            )
            logger.info("RAG servisi hazır.")
            
        except Exception as e:
            logger.error(f"Başlatma hatası: {e}")
            raise e

    def _setup_logging(self):
        logging.basicConfig(level=logging.INFO)

    def get_relevant_context(self, query):
        """Soruyla ilgili metin parçalarını getirir."""
        try:
            docs = self.retriever.invoke(query)
            if not docs:
                return []
            return docs
        except Exception as e:
            logger.error(f"Retrieval hatası: {e}")
            return []

    def answer(self, query):
        """Soruyu cevaplar."""
        logger.info(f"Soru alındı: {query}")
        
        # 1. İlgili dokümanları bul
        docs = self.get_relevant_context(query)
        
        if not docs:
            return "Veritabanında ilgili bilgi bulunamadı. Lütfen 'make ingest' komutunu çalıştırdığınızdan emin olun."
            
        context_text = "\n\n".join([f"--- İLGİLİ METİN PARÇASI {i+1} ---\n{doc.page_content}" for i, doc in enumerate(docs)])
        
        # 2. Prompt Hazırlama
        system_instruction = """
        Sen Türkiye Cumhuriyeti Kat Mülkiyeti Kanunu konusunda uzman, yardımcı bir hukuk asistanısın.
        Görev: Kullanıcının sorusunu SADECE aşağıda verilen "KANUN METNİ"ni kullanarak cevapla.
        
        Kurallar:
        1. Asla kendi genel bilgini kullanma. Sadece verilen metne sadık kal.
        2. Eğer verilen metinde sorunun cevabı yoksa, kesinlikle uydurma ve "Bu konuda verilen metinlerde bilgi bulunmamaktadır." de.
        3. Cevabına ilgili madde numarasını belirterek başla (Örn: "Kat Mülkiyeti Kanunu Madde 20..."). Metinden madde numarasını tespit etmeye çalış.
        4. Hukuki terimleri mümkün olduğunca sadeleştirerek, günlük dilde açıkla.
        5. Cevabın net, anlaşılır ve profesyonel olsun.
        6. Kullanıcı ile TÜRKÇE konuş.
        """
        
        full_prompt = f"{system_instruction}\n\nKANUN METNİ:\n{context_text}\n\nSORU: {query}\nCEVAP:"
        
        # 3. Cevap Üretme
        try:
            response = self.model.generate_content(full_prompt)
            logger.info("Cevap üretildi.")
            
            # Kaynakları da ekle (opsiyonel, UI tarafında da yapılabilir ama burada hazır olsun)
            # return {"answer": response.text, "source_documents": docs}
            # Basitlik için sadece text dönüyoruz şimdilik. 
            # İleride structured return yapılabilir.
            return response.text
        except Exception as e:
            logger.error(f"LLM hatası: {e}")
            return "Cevap üretilirken bir hata oluştu."
