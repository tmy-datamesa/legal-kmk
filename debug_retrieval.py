import sys
import os

# Src klasörünü path'e ekle
sys.path.append(os.path.join(os.getcwd(), 'src'))

from legal_rag.rag import LegalMevzuatAsistani

def main():
    print("=== Retrieval Debug ===")
    try:
        assistant = LegalMevzuatAsistani()
        
        query = "Giriş katta oturuyorum asansör bakım masrafı ödemek zorunda mıyım?"
        print(f"\nSORU: {query}")
        print("-" * 30)
        
        docs = assistant.get_relevant_context(query)
        print(f"Bulunan Doküman Sayısı: {len(docs)}")
        
        for i, doc in enumerate(docs):
            print(f"\n--- DOKÜMAN {i+1} ---")
            print(doc.page_content)
            print("-" * 20)
        
    except Exception as e:
        print(f"HATA: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
