import sys
import os

# Src klasörünü path'e ekle
sys.path.append(os.path.join(os.getcwd(), 'src'))

from legal_rag.rag import LegalMevzuatAsistani

def main():
    print("=== RAG Test Başlıyor ===")
    try:
        assistant = LegalMevzuatAsistani()
        
        query = "Giriş katta oturuyorum asansör bakım masrafı ödemek zorunda mıyım?"
        print(f"\nSORU: {query}")
        print("-" * 30)
        
        answer = assistant.answer(query)
        print(f"CEVAP:\n{answer}")
        print("-" * 30)
        
        print("\nTest Başarılı!")
        
    except Exception as e:
        print(f"HATA: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
