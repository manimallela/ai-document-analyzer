# app.py
"""
AI-Powered Smart Document Analyzer with per-document Selectable Summarization, QA (Gemini only), and Metadata Export
Author: <your-name>
----------------------------------------------------
Features:
1. Upload PDF, DOCX, TXT, or images
2. Extract text with OCR as needed
3. Build per-document vector stores for semantic search
4. Select which documents to summarize, ask questions on, or export metadata from
5. Summarize with Gemini AI only
6. Ask questions with Gemini AI chat only
7. Export document metadata as JSON or TXT (metadata export is below Ask Questions)
"""

import os
import re
import json
import tempfile
from pathlib import Path
from typing import List
from datetime import datetime

import streamlit as st
from PyPDF2 import PdfReader
from docx import Document as DocxDocument
from PIL import Image
import pytesseract
import google.generativeai as genai

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# ----------------- STREAMLIT CONFIG --------------------
st.set_page_config("Smart Document Analyzer", page_icon="📄", layout="wide")

# ----------------- GOOGLE GEMINI CONFIG --------------------
GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)
else:
    st.warning("⚠️ Add your GOOGLE_API_KEY to .streamlit/secrets.toml or environment variable.")

# ----------------- HELPERS -------------------
def read_pdf(file: Path) -> str:
    try:
        with open(file, "rb") as f:
            reader = PdfReader(f)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as e:
        st.error(f"PDF read error: {e}")
        return ""

def read_docx(file: Path) -> str:
    try:
        doc = DocxDocument(file)
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        st.error(f"DOCX read error: {e}")
        return ""

def ocr_image(image: Image.Image) -> str:
    try:
        return pytesseract.image_to_string(image)
    except Exception as e:
        st.error(f"OCR error: {e}")
        return ""

def read_image(file: Path) -> str:
    try:
        img = Image.open(file)
        return ocr_image(img)
    except Exception as e:
        st.error(f"Image read error: {e}")
        return ""

def load_file(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = Path(tmp.name)
    try:
        if suffix == ".pdf":
            text = read_pdf(tmp_path)
        elif suffix in {".docx", ".doc"}:
            text = read_docx(tmp_path)
        elif suffix in {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}:
            text = read_image(tmp_path)
        elif suffix == ".txt":
            text = tmp_path.read_text(encoding="utf-8", errors="ignore")
        else:
            text = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        tmp_path.unlink(missing_ok=True)
        return text
    except Exception as e:
        st.error(f"Error loading file {uploaded_file.name}: {e}")
        tmp_path.unlink(missing_ok=True)
        return ""

@st.cache_data(show_spinner=False)
def make_chunks(text: str, chunk_size=1000, chunk_overlap=150) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", " ", ""]
    )
    return splitter.split_text(text)

@st.cache_resource(show_spinner=False)
def build_vector_store(chunks: List[str], model_choice: str):
    if not chunks:
        return None

    model_map = {
        "all-MiniLM-L6-v2 (fast, small)": "sentence-transformers/all-MiniLM-L6-v2",
        "paraphrase-MiniLM-L6-v2 (optimized for sentence similarity)": "sentence-transformers/paraphrase-MiniLM-L6-v2",
        "all-mpnet-base-v2 (slightly slower, better accuracy)": "sentence-transformers/all-mpnet-base-v2"
    }
    model_name = model_map.get(model_choice, "sentence-transformers/all-MiniLM-L6-v2")

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"}
    )
    return FAISS.from_texts(chunks, embeddings)

def create_conversation_chain(vstore):
    if not GOOGLE_API_KEY:
        return None
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.1,
        max_tokens=2048,
        timeout=30,
        max_retries=2,
    )
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key="answer")
    return ConversationalRetrievalChain.from_llm(
        llm=llm, retriever=vstore.as_retriever(search_type="similarity", search_kwargs={"k": 6}), memory=memory, return_source_documents=True
    )

def generate_summary_with_gemini(text: str) -> str:
    if not GOOGLE_API_KEY:
        return "Google API key not configured."
    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        prompt = f"""
Please provide a comprehensive executive summary of the following document content. Focus on key points, main themes, important findings, actionable insights, and include critical data if relevant. Keep the summary 200-400 words.

Document Content:
{text[:15000]}
"""
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error generating summary: {e}"

# ----------------- SESSION STATES -------------------
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "all_doc_texts" not in st.session_state:
    st.session_state.all_doc_texts = {}
if "all_doc_chunks" not in st.session_state:
    st.session_state.all_doc_chunks = {}
if "all_vstores" not in st.session_state:
    st.session_state.all_vstores = {}
if "all_doc_metadata" not in st.session_state:
    st.session_state.all_doc_metadata = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "summary" not in st.session_state:
    st.session_state.summary = ""

# ----------------- UI -----------------
st.title("📄 AI-Powered Smart Document Analyzer")
st.markdown("*Powered by Google Gemini*")

with st.sidebar:
    st.header("📁 Upload Documents")
    uploads = st.file_uploader(
        "Choose docs (PDF, DOCX, TXT, images)", 
        type=["pdf", "docx", "doc", "txt", "png", "jpg", "jpeg", "tiff", "bmp"], 
        accept_multiple_files=True
    )
    if uploads:
        st.subheader("📂 Uploaded Files")
        for u in uploads:
            st.write(f"✅ {u.name}  —  *{Path(u.name).suffix.lower()[1:].upper()}* file")


    st.markdown("---")
    st.header("⚙️ Configuration")
    embedding_model = st.selectbox(
        "Select Local Embedding Model",
        [
            "all-MiniLM-L6-v2 (fast, small)",
            "paraphrase-MiniLM-L6-v2 (optimized for sentence similarity)",
            "all-mpnet-base-v2 (slightly slower, better accuracy)"
        ],
        index=0
    )

    chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk Overlap", 50, 500, 150, 50)

    st.markdown("---")
    if st.button("🚀 Process Documents", type="primary") and uploads and GOOGLE_API_KEY:
        with st.spinner("Processing documents..."):
            st.session_state.processed_files.clear()
            st.session_state.all_doc_texts.clear()
            st.session_state.all_doc_chunks.clear()
            st.session_state.all_vstores.clear()
            st.session_state.all_doc_metadata.clear()
            st.session_state.chat_history.clear()
            for u in uploads:
                text = load_file(u)
                if text.strip():
                    st.session_state.processed_files.append(u.name)
                    st.session_state.all_doc_texts[u.name] = text
                    chunks = make_chunks(text, chunk_size, chunk_overlap)
                    st.session_state.all_doc_chunks[u.name] = chunks
                    vstore = build_vector_store(chunks, embedding_model)
                    st.session_state.all_vstores[u.name] = vstore
                    meta = {
                        "file_name": u.name,
                        "size_bytes": u.size if hasattr(u, 'size') else None,
                        "type": Path(u.name).suffix.lower(),
                        "upload_time": datetime.now().isoformat(" ", "seconds"),
                        "num_words": len(text.split()),
                        "num_chars": len(text),
                        "num_chunks": len(chunks),
                    }
                    if meta["type"] == ".pdf":
                        try:
                            with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tf:
                                tf.write(u.getvalue())
                                tf.flush()
                                pdf_reader = PdfReader(tf.name)
                                meta["num_pages"] = len(pdf_reader.pages)
                        except Exception:
                            meta["num_pages"] = None
                    st.session_state.all_doc_metadata[u.name] = meta
            st.success(f"✅ Processed {len(st.session_state.processed_files)} documents!")

            # Show extracted text for image files right after processing
            for doc_name, doc_text in st.session_state.all_doc_texts.items():
                ext = Path(doc_name).suffix.lower()
                if ext in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
                    st.subheader(f"🖼 Extracted Text from {doc_name}")
                    if doc_text.strip():
                        st.text_area("Extracted OCR Text", doc_text, height=200)
                        st.download_button(
                            label="💾 Download Extracted Text",
                            data=doc_text,
                            file_name=f"{Path(doc_name).stem}_ocr.txt",
                            mime="text/plain"
                        )
                    else:
                        st.info(f"No readable text found in {doc_name}.")

col1, col2 = st.columns([2, 1])

with col1:
    st.header("💬 Ask Questions")
    if len(st.session_state.processed_files) == 0:
        st.info("Upload and process documents to ask questions.")
    else:
        selected_docs = st.multiselect(
            "Select document(s) to query:",
            st.session_state.processed_files,
            default=st.session_state.processed_files[:1]
        )
        user_question = st.text_input("Enter your question about selected documents:")
        
        if st.button("🔍 Ask Question") and user_question and selected_docs:
            with st.spinner("Processing question..."):
                answers = []
                for doc_name in selected_docs:
                    vstore = st.session_state.all_vstores.get(doc_name)
                    if vstore is None:
                        answers.append(f"**{doc_name}**: No vector store available.")
                        continue
                    chain = create_conversation_chain(vstore)
                    try:
                        result = chain({"question": user_question})
                        answer_text = result['answer']
                        answers.append(f"**{doc_name}**:\n{answer_text}")
                    except Exception as e:
                        answers.append(f"**{doc_name}**: Error - {e}")
                full_answer = "\n\n".join(answers)
                st.session_state.chat_history.append((user_question, full_answer))
                st.markdown(full_answer)

        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history.clear()
            st.rerun()

        # ✅ Always show chat history (not just after Clear)
        if st.session_state.chat_history:
            st.markdown("### Chat History")
            for q, a in reversed(st.session_state.chat_history[-10:]):
                st.markdown(f"**Q:** {q}")
                st.markdown(f"**A:** {a}")
                st.markdown("---")





    st.markdown("#### 📎 Export Document Metadata")
    if "all_doc_metadata" in st.session_state and st.session_state.all_doc_metadata:
        selected_meta_doc = st.selectbox(
            "Select document to export metadata:",
            list(st.session_state.all_doc_metadata.keys()),
            key="meta_select_box"
        )
        meta = st.session_state.all_doc_metadata[selected_meta_doc]
        st.code(json.dumps(meta, indent=2), language="json")
        st.download_button(
            "⬇️ Download Metadata (JSON)",
            data=json.dumps(meta, indent=2),
            file_name=f"{Path(meta['file_name']).stem}_metadata.json",
            mime="application/json",
            key="dl_meta_json"
        )
        txt_lines = [f"{k}: {v}" for k, v in meta.items()]
        st.download_button(
            "⬇️ Download Metadata (TXT)",
            data="\n".join(txt_lines),
            file_name=f"{Path(meta['file_name']).stem}_metadata.txt",
            mime="text/plain",
            key="dl_meta_txt"
        )
    else:
        st.info("No metadata available. Process and select a document first.")

with col2:
    st.header("📊 Document Summarization")
    if len(st.session_state.processed_files) == 0:
        st.info("Upload and process documents to generate summaries.")
    else:
        selected_doc = st.selectbox("Select document to summarize:", st.session_state.processed_files)
        if st.button("📝 Generate Summary") and selected_doc:
            with st.spinner("Generating summary..."):
                doc_text = st.session_state.all_doc_texts[selected_doc]
                summary_text = generate_summary_with_gemini(doc_text)
                st.session_state.summary = summary_text
        if st.session_state.summary:
            st.subheader("Executive Summary")
            st.write(st.session_state.summary)
            summary_data = {
                "summary": st.session_state.summary,
                "document": selected_doc,
            }
            st.download_button("💾 Download Summary (JSON)", data=json.dumps(summary_data, indent=2), file_name="summary.json", mime="application/json")
            st.download_button("📄 Download Summary (TXT)", data=st.session_state.summary, file_name="summary.txt", mime="text/plain")

st.markdown(
    """
    <style>
    div.stTextInput > div > div > input {
        background-color: #000000 !important;
        color: #FFFFFF !important;
        caret-color: #FFFFFF !important;
    }
    ::placeholder {
        color: #AAAAAA !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

