import os
import hashlib
import streamlit as st
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_classic.chains import RetrievalQA
from langchain_core.language_models.llms import BaseLLM as LLM
from typing import Optional

from transcript_loader import get_video_transcript
import google.generativeai as genai

# -------------------------------
# Load env
# -------------------------------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# -------------------------------
# Streamlit setup
# -------------------------------
st.set_page_config(page_title="YouTube Q&A", layout="wide")
st.title("🎥 YouTube Video Q&A - LangChain + Gemini")

# -------------------------------
# Vector DB folder
# -------------------------------
VECTOR_DIR = "vectorstores"
os.makedirs(VECTOR_DIR, exist_ok=True)

def get_video_hash(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()


# -------------------------------
# Custom Gemini LLM Wrapper
# -------------------------------
class GeminiLLM(LLM):
    """LangChain LLM wrapper for Google Gemini API"""
    
    genai_model: object = None
    model: str = "gemini-3-flash-preview"
    temperature: float = 0.7
    api_key: str

    def __init__(self, api_key: str, model: str = "gemini-3-flash-preview", temperature: float = 0.7):
        super().__init__(api_key=api_key, model=model, temperature=temperature)
        genai.configure(api_key=api_key)
        self.genai_model = genai.GenerativeModel(model)

    @property
    def _llm_type(self) -> str:
        return "gemini"

    def _generate(self, prompts: list[str], stop: Optional[list[str]] = None, **kwargs):
        """Generate responses for a list of prompts."""
        from langchain_core.outputs import Generation, LLMResult
        
        generations = []
        for prompt in prompts:
            response = self.genai_model.generate_content(prompt)
            text = response.text
            generations.append([Generation(text=text)])
        
        return LLMResult(generations=generations)


# -------------------------------
# Input
# -------------------------------
video_url = st.text_input("🔗 Enter YouTube video URL:")

if video_url:
    try:
        with st.spinner("📄 Processing transcript..."):
            video_hash = get_video_hash(video_url)
            store_path = os.path.join(VECTOR_DIR, video_hash)

            # Embeddings
            embeddings = HuggingFaceEmbeddings()

            # Load / Create DB
            if os.path.exists(store_path):
                vectorstore = FAISS.load_local(
                    store_path,
                    embeddings,
                    allow_dangerous_deserialization=True
                )
                st.success("✅ Loaded saved transcript.")
            else:
                transcript = get_video_transcript(video_url)

                splitter = CharacterTextSplitter(
                    separator=" ",
                    chunk_size=1000,
                    chunk_overlap=100,
                )
                texts = splitter.split_text(transcript)
                vectorstore = FAISS.from_texts(texts, embeddings)
                vectorstore.save_local(store_path)
                st.success("📦 Transcript saved.")

            # -------------------------------
            # LLM Setup
            # -------------------------------
            llm = GeminiLLM(api_key=GEMINI_API_KEY)

            # QA Chain
            qa = RetrievalQA.from_chain_type(
                llm=llm,
                retriever=vectorstore.as_retriever(),
                return_source_documents=True,
            )

            # Question
            question = st.text_input("❓ Ask a question about the video:")

            if question:
                result = qa.invoke({"query": question})
                st.markdown("### 💡 Answer")
                st.write(result["result"])

                with st.expander("🧾 Source Transcript"):
                    for doc in result["source_documents"]:
                        st.write(doc.page_content[:300] + "...")

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
