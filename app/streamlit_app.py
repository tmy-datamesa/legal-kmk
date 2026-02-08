import streamlit as st
import sys
import os

# Proje kök dizinini path'e ekle (src modülünü bulabilmek için)
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.legal_rag.rag import LegalMevzuatAsistani

# Sayfa Ayarları
st.set_page_config(
    page_title="Dijital Mevzuat Danışmanı",
    page_icon="⚖️",
    layout="centered"
)

# Başlık ve Açıklama
st.title("⚖️ Dijital Mevzuat Danışmanı")
st.markdown("""
**Kat Mülkiyeti Kanunu (KMK)** hakkında sorularınızı sorun, yapay zeka kanun metnine dayanarak cevaplasın.
*Not: Bu sistem hukuki tavsiye vermez, sadece kanun metninden ilgili kısımları derler.*
""")

# Yan Menü
with st.sidebar:
    st.header("Hakkında")
    st.info("""
    Bu proje, **Google Gemini** ve **RAG (Retrieval-Augmented Generation)** teknolojileri kullanılarak geliştirilmiştir.
    
    **Kaynak:** 634 Sayılı Kat Mülkiyeti Kanunu
    """)
    st.divider()
    st.caption("Geliştirici: Junior Data Scientist Adayı")

# RAG Motorunu Başlat (Cache ile hızlandırma)
@st.cache_resource
def get_rag_assistant():
    try:
        return LegalMevzuatAsistani()
    except Exception as e:
        st.error(f"Sistem başlatılamadı: {e}")
        return None

rag = get_rag_assistant()

if not rag:
    st.stop()

# Sohbet Arayüzü
if "messages" not in st.session_state:
    st.session_state.messages = []

# Geçmiş mesajları göster
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Kullanıcı Girişi
if prompt := st.chat_input("Sorunuzu buraya yazın... (Örn: Aidat ödemezsem ne olur?)"):
    # Kullanıcı mesajını ekle
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Asistan Cevabı
    with st.chat_message("assistant"):
        with st.spinner("Kanun maddeleri taranıyor..."):
            try:
                # 1. Cevabı al
                response_text = rag.answer(prompt)
                
                # 2. Cevabı göster
                st.markdown(response_text)
                
                # 3. Geçmişe ekle
                st.session_state.messages.append({"role": "assistant", "content": response_text})
                
                # 4. Kaynakları göster (Advanced - Opsiyonel)
                # İsterseniz burada "Hangi maddelere baktım?" diye bir expander açabilirsiniz.
                # context_docs = rag.get_relevant_context(prompt) ...
                
            except Exception as e:
                st.error(f"Bir hata oluştu: {e}")

