# --------------------------------------------------------
# 🧩 Document Vector Store with Real Embeddings
# --------------------------------------------------------
# Prerequisites:
# pip install pdfplumber chromadb requests numpy python-dotenv scikit-learn
# --------------------------------------------------------

import os
import re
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
headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

# ------------------- Step 1: Embedding Function -------------------
def get_embedding(text):
    """Convert text into a 384-dim embedding using Hugging Face API"""
    if not text.strip():
        return np.zeros(384)

    data = {"inputs": text}
    response = requests.post(API_URL, headers=headers, json=data)

    if response.status_code != 200:
        print(f"❌ Error: {response.status_code} - {response.text}")
        return np.zeros(384)

    arr = np.array(response.json())

    # Handle shape variations
    if arr.ndim == 1:
        return arr
    elif arr.ndim == 2:
        return np.mean(arr, axis=0)
    else:
        print("⚠️ Unexpected embedding shape:", arr.shape)
        return np.zeros(384)

# ------------------- Step 2: Load and Clean Text -------------------
def load_and_clean_pdf(file_path):
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    # Clean unwanted characters
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9.,;:!?()\s]', '', text)
    text = text.strip()

    cleaned_path = file_path.replace(".pdf", "_cleaned.txt")
    with open(cleaned_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"✅ Cleaned text saved to {cleaned_path}")
    return text

def load_and_clean_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    text = re.sub(r'\s+', ' ', text).strip()
    print(f"✅ Loaded and cleaned {file_path}")
    return text

# ------------------- Step 3: Chunking -------------------
def chunk_text(text, chunk_size=400, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    print(f"✅ Created {len(chunks)} chunks (chunk_size={chunk_size}, overlap={overlap})")
    return chunks

# ------------------- Step 4: Metadata -------------------
def prepare_chunks_with_metadata(chunks, source_file, title="Untitled Document"):
    data = []
    for i, chunk in enumerate(chunks):
        data.append({
            "text": chunk,
            "source": os.path.basename(source_file),
            "chunk_id": i + 1,
            "title": title
        })
    return data

# ------------------- Step 5: Store in ChromaDB -------------------
client = chromadb.Client()
collection = client.create_collection(name="document_store")

def store_embeddings(data_list):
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
    for i, (text, meta) in enumerate(zip(results["documents"][0], results["metadatas"][0]), 1):
        print(f"{i}. Source: {meta['source']} | Chunk ID: {meta['chunk_id']}")
        print(f"   Title: {meta['title']}")
        print(f"   Text: {text[:250]}...\n")

# ------------------- Step 7: Run Pipeline -------------------
if __name__ == "__main__":
    # 📂 Choose your file
    file_path="CV_Shreyash_Mankame.pdf"

    # 1️⃣ Load and clean
    if file_path.endswith(".pdf"):
        text = load_and_clean_pdf(file_path)
    else:
        text = load_and_clean_txt(file_path)

    # 2️⃣ Chunk the text
    chunks = chunk_text(text, chunk_size=400, overlap=50)

    # 3️⃣ Add metadata
    data = prepare_chunks_with_metadata(chunks, file_path, title="Sample Document")

    # 4️⃣ Store in ChromaDB
    store_embeddings(data)

    # 5️⃣ Search
    search("What does the report say about Shreyash Mankame?")
