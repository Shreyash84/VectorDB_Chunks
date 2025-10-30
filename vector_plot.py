import os
import requests
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from dotenv import load_dotenv

# 1️⃣ Load API key from .env file
load_dotenv()
API_KEY = os.getenv('HF_TOKEN')
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}/pipeline/feature-extraction"
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

# 3️⃣ Function: convert a text into vector (embedding)
def get_embedding(text):
    data = {"inputs": text}  # just one input sentence
    response = requests.post(API_URL, headers=headers, json=data)

    if response.status_code != 200:
        print("Error:", response.text)
        return None

    # Response is a list of lists (token embeddings)
    embedding = np.array(response.json())  # tconvert to numpy array
    return embedding

# 4️⃣ Example sentences
sentences = [
    "The stock market rallied strongly today.",
    "Artificial intelligence is transforming industries.",
    "A new iPhone was launched by Apple.",
    "The weather is sunny and perfect for a picnic.",
    "Investors are optimistic about the upcoming budget."
]

# 5️⃣ Generate embeddings
embeddings = []
for s in sentences:
    vec = get_embedding(s)
    if vec is not None:
        embeddings.append(vec)
        
#Convert list to numpy array
embeddings = np.array(embeddings)

# Reduce dimensions from 384 → 2 using PCA

pca = PCA(n_components=2)
reduced_embeddings = pca.fit_transform(embeddings)

#plot
plt.figure(figsize=(8,6))
plt.scatter(reduced_embeddings[:,0], reduced_embeddings[:,1], color='blue')

# Add labels to each point
for i, sentence in enumerate(sentences):
    plt.text(reduced_embeddings[i,0] + 0.02, reduced_embeddings[i,1] + 0.02, sentence[:25] + "...", fontsize=9)
    
plt.title("Sentence Embeddings (PCA Projection)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid(True)
plt.show()
