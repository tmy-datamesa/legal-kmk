import os
import sys
import pandas as pd
import mlflow
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Src modülünü path'e ekle
sys.path.append(os.path.join(os.getcwd(), 'src'))
try:
    from legal_rag.rag import LegalMevzuatAsistani
    from legal_rag import config
except ImportError:
    pass

def main():
    print("=== Değerlendirme (Evaluation) Başlıyor ===")
    
    # 1. Değerlendirme Veri Seti
    questions = [
        "Giriş katta oturuyorum asansör bakım masrafı ödemek zorunda mıyım?",
        "Kat malikleri kurulu ne zaman toplanır?",
        "Yönetici seçimi nasıl yapılır?"
    ]
    
    ground_truths = [
        "Kat Mülkiyeti Kanunu Madde 20 uyarınca giriş katta oturanlar da asansör masraflarına katılmak zorundadır.",
        "Kat malikleri kurulu, yılda en az bir defa, yönetim planında gösterilen zamanda toplanır.",
        "Yönetici, kat maliklerinin hem sayı hem arsa payı bakımından çoğunluğu tarafından seçilir."
    ]

    # 2. Modelden Cevap Alma
    print("Sorulara cevap üretiliyor...")
    assistant = LegalMevzuatAsistani()
    
    answers = []
    contexts = []
    
    for q in questions:
        try:
            print(f"Soru: {q}")
            ans = assistant.answer(q)
            answers.append(ans)
            
            docs = assistant.get_relevant_context(q)
            ctx_list = [doc.page_content for doc in docs]
            contexts.append(ctx_list)
        except Exception as e:
            print(f"Hata: {e}")
            answers.append("Hata")
            contexts.append([])

    # 3. Veri Setini Hazırlama
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    dataset = Dataset.from_dict(data)

    # 4. Ragas Değerlendirmesi
    print("Ragas ile metrikler hesaplanıyor...")
    
    # Eval Modelleri
    eval_llm = ChatGoogleGenerativeAI(model=config.LLM_MODEL_NAME, google_api_key=config.GOOGLE_API_KEY)
    eval_embeddings = GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL_NAME, google_api_key=config.GOOGLE_API_KEY)

    try:
        # Not: Ragas versiyonuna göre parametreler değişebilir.
        # Bu yaklaşım güncel versiyonlar içindir.
        result = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=eval_llm,
            embeddings=eval_embeddings
        )
        
        print("\nSonuçlar:")
        print(result)
        
        # 5. MLflow Kayıt
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
        
        with mlflow.start_run(run_name="RAG_Eval"):
            mlflow.log_params({"chunk_size": config.CHUNK_SIZE, "k": config.RETRIEVER_K})
            mlflow.log_metrics(result)
            
            df = result.to_pandas()
            df.to_csv("evaluation_results.csv", index=False)
            mlflow.log_artifact("evaluation_results.csv")
            
        print("MLflow kaydı tamamlandı.")
        
    except Exception as e:
        print(f"Evaluasyon hatası: {e}")

if __name__ == "__main__":
    main()
