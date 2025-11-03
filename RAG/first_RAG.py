import os
import re
import time
import requests
import numpy as np
import pdfplumber
import chromadb
import json
from dotenv import load_dotenv
from typing import List, Dict
from datetime import datetime


# ------------------- Load Environment -------------------
load_dotenv()
API_KEY = os.getenv("HF_TOKEN")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}/pipeline/feature-extraction"
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

client = chromadb.CloudClient(
  api_key='ck-BNnsZMPnR4Ch6Kf5u8SxRASNawe3adnpXGKHUsKKc51e',
  tenant='3346f286-f2da-43ec-9370-1f5c2aa8e5f6',
  database='chromaDB'
)


# ------------------- Step 1: Embedding Function -------------------
def get_embedding(text, retries=3, delay=5):
    """Convert text into embedding using Hugging Face API (with retry)."""
    if not text.strip():
        return np.zeros(384)

    payload = {"inputs": text}
    for i in range(retries):
        try:
            response = requests.post(API_URL, headers=HEADERS, json=payload, timeout=30)
            if response.status_code == 200:
                arr = np.array(response.json())
                if arr.ndim == 2:
                    return np.mean(arr, axis=0)
                return arr
            else:
                print(f"⚠️ HF API Error {response.status_code}: retrying ({i+1}/{retries})...")
                time.sleep(delay)
        except requests.exceptions.RequestException as e:
            print(f"⚠️ Connection error: {e}, retrying...")
            time.sleep(delay)
    return np.zeros(384)


# ------------------- Utility Functions -------------------
def clean_text(text: str) -> str:
    """Remove unwanted characters, extra spaces, and normalize formatting."""
    text = re.sub(r"[^\x00-\x7F]+", " ", text)         # remove non-ASCII chars
    text = re.sub(r"[ ]{2,}", " ", text)               # remove extra spaces
    text = re.sub(r"\n{3,}", "\n\n", text)             # compress long gaps
    text = re.sub(r"[^\w\s.,;:!?()\-]", "", text)      # remove unwanted symbols
    return text.strip()


# ------------------- Main Class -------------------
class DocumentPipeline:
    def __init__(self, collection_name):
        # ✅ Use global client defined above
        global client  
        self.client = client

        print("✅ Connected to Chroma Cloud successfully!")
        self.collection = self.client.get_or_create_collection(collection_name)

    # ---------- Loaders ----------
    def load_file(self, file_path: str) -> str:
        """Load PDF or TXT and clean the text."""
        print(f"📄 Loading {file_path}")
        if file_path.endswith(".pdf"):
            text = ""
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n\n"
        elif file_path.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        else:
            raise ValueError("Unsupported file type. Use .pdf or .txt")

        cleaned = clean_text(text)
        out_path = file_path.replace(".pdf", "_cleaned.txt").replace(".txt", "_cleaned.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(cleaned)
        print(f"✅ Cleaned text saved to {out_path}")
        return cleaned

    # ---------- Chunking ----------
    def chunk_text(self, text: str, chunk_size, overlap, mode="by_word") -> List[str]:
        """Split text into overlapping chunks by characters, words, or sentences."""
        if mode == "by_char":
            chunks, start = [], 0
            while start < len(text):
                end = min(start + chunk_size, len(text))
                chunks.append(text[start:end])
                start += chunk_size - overlap

        elif mode == "by_word":
            words = text.split()
            chunks, start = [], 0
            while start < len(words):
                end = min(start + chunk_size, len(words))
                chunks.append(" ".join(words[start:end]))
                start += chunk_size - overlap

        elif mode == "sentence_boundary":
            sentences = re.split(r'(?<=[.!?]) +', text)
            chunks, current = [], ""
            for s in sentences:
                if len(current.split()) + len(s.split()) <= chunk_size:
                    current += " " + s
                else:
                    chunks.append(current.strip())
                    current = s
            if current:
                chunks.append(current.strip())
        else:
            raise ValueError("Mode must be 'by_char', 'by_word', or 'sentence_boundary'")

        print(f"✅ Created {len(chunks)} chunks (chunk_size={chunk_size}, overlap={overlap}, mode={mode})")
        return chunks

    # ---------- Metadata ----------
    def add_metadata(self, chunks: List[str], source_file: str, title="Untitled Document"):
        return [
            {"text": chunk, "source": os.path.basename(source_file), "chunk_id": i + 1, "title": title}
            for i, chunk in enumerate(chunks)
        ]

    # ---------- Store in Chroma ----------
    def store_embeddings(self, data_list: List[Dict]):
        print("🧠 Generating and storing embeddings...")
        embeddings = [get_embedding(d["text"]) for d in data_list]
        ids = [f"{d['source']}_chunk_{d['chunk_id']}" for d in data_list]

        self.collection.add(
            documents=[d["text"] for d in data_list],
            embeddings=embeddings,
            ids=ids,
            metadatas=data_list
        )
        print(f"✅ Stored {len(data_list)} chunks with embeddings in ChromaDB.")

    # ---------- Retriever ----------
    def retrieve_chunks(self, query: str, top_k=3):
        """Retrieve top-k most relevant chunks for the query."""
        query_emb = get_embedding(query)
        results = self.collection.query(query_embeddings=[query_emb], n_results=top_k)
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        return documents, metadatas

    # ---------- LLM Generator ----------
    def generate_llm_response(self, query: str, retrieved_chunks: List[str]) -> str:
        """Generate final response using retrieved context and LLM."""
        context = "\n\n".join(retrieved_chunks)
        prompt = f"""
        You are an intelligent assistant. Use the provided document context to answer the user's question accurately and concisely.
        If the information is not available, say "The document does not provide enough information."

        Context:
        {context}

        Question:
        {query}

        Answer:
        """

        model_url = "https://router.huggingface.co/v1/chat/completions"
        headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

        payload = {
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "messages": [
                {"role": "system", "content": "You are a helpful document QA assistant."},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 400,
            "temperature": 0.3
        }

        try:
            response = requests.post(model_url, headers=headers, json=payload, timeout=60)
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"].strip()
            else:
                print(f"⚠️ LLM API Error: {response.status_code} - {response.text}")
                return "Error generating response."
        except Exception as e:
            print(f"⚠️ Exception: {e}")
            return "Error generating response."


    # ---------- Logger ----------
    def log_rag_result(self, user_query: str, llm_response: str, retrieved_chunks: List[str]):
        """Save RAG results to a text file."""
        log_entry = {
            "user_query": user_query,
            "llm_response": llm_response,
            "retrieved_chunk": " | ".join([chunk[:200] for chunk in retrieved_chunks]),
            "timeframe": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        with open("rag_results_log.txt", "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False, indent=4))
            f.write("\n\n")

        print("📝 Result logged to rag_results_log.txt")

    # ---------- Full RAG Pipeline ----------
    def rag_query(self, query: str, top_k=3):
        """Perform full RAG pipeline: retrieve + generate + log."""
        start_time = time.time()

        # Step 1: Retrieve
        retrieved_chunks, metadatas = self.retrieve_chunks(query, top_k=top_k)

        # Step 2: Generate answer
        llm_response = self.generate_llm_response(query, retrieved_chunks)

        # Step 3: Log results
        self.log_rag_result(query, llm_response, retrieved_chunks)

        end_time = time.time()

        print("\n💬 LLM Response:")
        print(llm_response)
        print(f"\n⏱️ Total Time: {end_time - start_time:.2f}s")


# ------------------- Main Runner -------------------
if __name__ == "__main__":
    file_path = r"E:\P99Trainee\Python\AI\Embeddings\CV_Shreyash_Mankame.pdf"

    dp = DocumentPipeline(collection_name="RAG_store")

    # Step 1: Load and clean
    text = dp.load_file(file_path)

    # Step 2: Chunk the document
    chunks = dp.chunk_text(text, chunk_size=200, overlap=50, mode="by_word")

    # Step 3: Add metadata
    data = dp.add_metadata(chunks, file_path, title="Sample Document")

    # Step 4: Store embeddings in Chroma
    dp.store_embeddings(data)

    # Step 5: Full RAG Flow
    query = input("\n🔎 Enter your question for the document: ")
    dp.rag_query(query)
