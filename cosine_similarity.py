import os
import requests
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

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

embeddings = np.array(embeddings)

# User input

user_sentence = input("Enter your sentence: ")
user_embedding = get_embedding(user_sentence)

#cosine similarity
similarities = cosine_similarity([user_embedding], embeddings)[0]

# 7️⃣ Display similarity results
print("\n🔍 Similarity with reference sentences:\n")
for i, (sent, score) in enumerate(zip(sentences, similarities)):
    print(f"{i+1}. {sent}\n   → Similarity: {score:.4f}\n")

# 8️⃣ Find the most similar sentence
best_match_index = np.argmax(similarities)
print(f"✅ Most similar sentence: '{sentences[best_match_index]}' (Score: {similarities[best_match_index]:.4f})")