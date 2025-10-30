import os
import requests
import numpy as np  
from dotenv import load_dotenv
import chromadb  

load_dotenv()
API_KEY = os.getenv('HF_TOKEN')
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2" 
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}/pipeline/feature-extraction"
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

# 2️⃣ Function: Turn text into a smart vector (embedding) using AI!
def get_embedding(text):
    if not text.strip():
        return np.zeros(384)

    data = {"inputs": text}
    response = requests.post(API_URL, headers=headers, json=data)
    
    if response.status_code != 200:
        print(f"❌ Error getting embedding: {response.status_code} - {response.text}")
        return np.zeros(384)
    
    output = response.json()

    arr = np.array(output)

    # If it's a single vector (shape [384]), no need to average
    if arr.ndim == 1:
        return arr
    
    # If it's token embeddings (shape [num_tokens, 384]), mean-pool
    if arr.ndim == 2:
        return np.mean(arr, axis=0)
    
    # If something unexpected, return zeros
    print("⚠️ Unexpected embedding shape:", arr.shape)
    return np.zeros(384)


# 3️⃣ Our sample text (like a tiny document about cats!)
text = "Cats are fluffy. They love to play. Dogs are fun too, but cats are independent."

# 4️⃣ Split into small chunks (sentences) - keep it simple
chunks = [chunk.strip() for chunk in text.split('.') if chunk.strip()]
print("Our chunks (sentences):", chunks)

# CromaDB Local
client = chromadb.Client() 
collection = client.create_collection(name="cat_store")  

# Turn chunks into embeddings and save them
print("🔄 Getting smart embeddings...")
vectors = []
for i, chunk in enumerate(chunks):
    emb = get_embedding(chunk)
    vectors.append(emb)
    print(f"  - Chunk {i}: Got {len(emb)}-dim vector!")

ids = [f"chunk_{i}" for i in range(len(chunks))]

collection.add(  # Add to the store
    documents=chunks,  # The original text
    embeddings=vectors,  # The AI vectors
    ids=ids  # Unique names
)

print("✅ Stored the chunks with real embeddings!")

def search(query, top_k=2):
    # Get embedding for query
    query_emb = get_embedding(query)
    print(f"🔍 Query '{query}' embedding ready!")
    
    # Ask Chroma for similar ones (it uses cosine similarity automatically)
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=top_k
    )
    
    # Get back the texts and IDs
    found_texts = results['documents'][0]
    found_ids = results['ids'][0]
    found_scores = results['distances'][0]  # Lower distance = more similar (cosine)
    
    # Pair them up with scores (1 - distance for similarity score)
    results_list = []
    for id_, text, dist in zip(found_ids, found_texts, found_scores):
        sim_score = 1 - dist  # Convert distance to similarity (0-1)
        results_list.append((id_, text, sim_score))
    
    return results_list


query = "What about fluffy animals?"  # Your search words
results = search(query, top_k=3)  # Get top 3

print(f"\n🎉 Top matches for '{query}':")
for i, (id_, text, score) in enumerate(results, 1):
    print(f"  {i}. {id_}: '{text}' (Similarity: {score:.2f})")
