import os
import re
import time
import requests
import numpy as np
import pdfplumber
import chromadb
from dotenv import load_dotenv


# ------------------- Load Environment -------------------
load_dotenv()
API_KEY = os.getenv("HF_TOKEN")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}/pipeline/feature-extraction"
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

# ------------------- Step 1: Embedding Function -------------------
def get_embedding(text, retries=3, delay=5):
    """Convert text into embedding using Hugging Face API (with retry and fallback)."""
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

# ------------------- Step 2: Load and Clean Text -------------------
def load_and_clean_pdf(file_path):
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n\n"  # preserve spacing between pages
    return clean_text(text, file_path)


def load_and_clean_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return clean_text(text, file_path)


def clean_text(text, file_path):
    # Keep paragraph breaks but remove junk
    text = re.sub(r"[^\x00-\x7F]+", " ", text)         # remove non-ASCII chars
    text = re.sub(r"[ ]{2,}", " ", text)               # remove extra spaces
    text = re.sub(r"\n{3,}", "\n\n", text)             # compress long gaps
    text = re.sub(r"[^\w\s.,;:!?()\-]", "", text)      # remove unwanted symbols

    text = text.strip()

    cleaned_path = file_path.replace(".pdf", "_cleaned.txt").replace(".txt", "_cleaned.txt")
    with open(cleaned_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"✅ Cleaned text saved to {cleaned_path}")
    return text


# ------------------- Step 3: Chunking -------------------
def chunk_text(text, chunk_size=400, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    print(f"✅ Created {len(chunks)} chunks (chunk_size={chunk_size}, overlap={overlap})")
    return chunks

# ------------------- Step 4: Metadata -------------------
def prepare_chunks_with_metadata(chunks, source_file, title="Untitled Document"):
    return [
        {"text": chunk, "source": os.path.basename(source_file), "chunk_id": i + 1, "title": title}
        for i, chunk in enumerate(chunks)
    ]

# ------------------- Step 5: Store in ChromaDB -------------------
client = chromadb.Client()
collection = client.get_or_create_collection("document_store")

def store_embeddings(data_list):
    print("🧠 Generating embeddings...")
    embeddings = [get_embedding(d["text"]) for d in data_list]
    ids = [f"{d['source']}_chunk_{d['chunk_id']}" for d in data_list]

    collection.add(
        documents=[d["text"] for d in data_list],
        embeddings=embeddings,
        ids=ids,
        metadatas=data_list
    )
    print(f"✅ Stored {len(data_list)} chunks with embeddings in ChromaDB.")

# ------------------- Step 6: Search -------------------
def search(query, top_k=3):
    query_emb = get_embedding(query)
    results = collection.query(query_embeddings=[query_emb], n_results=top_k)

    print(f"\n🔍 Top matches for: '{query}'\n")

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    # Convert Chroma distances to similarity (1 - distance)
    similarities = [1 - d for d in distances]

    for i, (text, meta, score) in enumerate(zip(documents, metadatas, similarities)):
        print(f"{i+1}. Source: {meta['source']} | Chunk ID: {meta['chunk_id']}")
        print(f"   Title: {meta['title']}")
        print(f"   → Similarity: {score:.4f}")
        print(f"   Text: {text[:250]}...\n")


# ------------------- Step 7: Run Pipeline -------------------
if __name__ == "__main__":
    file_path = ("E:\P99Trainee\Python\AI\Embeddings\CV_Shreyash_Mankame.pdf").strip()

    # 1️⃣ Load and clean
    if file_path.endswith(".pdf"):
        text = load_and_clean_pdf(file_path)
    elif file_path.endswith(".txt"):
        text = load_and_clean_txt(file_path)
    else:
        raise ValueError("Unsupported file type. Use .pdf or .txt")

    # 2️⃣ Chunk the text
    chunks = chunk_text(text, chunk_size=400, overlap=50)

    # 3️⃣ Add metadata
    data = prepare_chunks_with_metadata(chunks, file_path, title="Sample Document")

    # 4️⃣ Store in ChromaDB
    store_embeddings(data)

    # 5️⃣ Search query
    query = input("\n🔎 Enter your search query: ")
    search(query)
