
from pathlib import Path
import pickle

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# Step 1: Locate and load saved embeddings
PROJECT_ROOT = Path(__file__).resolve().parents[3]

file_path = PROJECT_ROOT / "data" / "processed" / "policy_embeddings.pkl"

with open(file_path, "rb") as file:
    records = pickle.load(file)

print("Total records loaded:", len(records))

# Step 2: Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 3: Convert PyTorch embeddings into a NumPy float32 array
corpus_embeddings = torch.stack([
    record["embedding"]
    for record in records
]).cpu().numpy().astype("float32")

# Step 4: Normalize the embeddings
faiss.normalize_L2(corpus_embeddings)

# Step 5: Create and populate the FAISS index
embedding_dimension = corpus_embeddings.shape[1]

index = faiss.IndexFlatIP(embedding_dimension)
index.add(corpus_embeddings)

print("Total vectors in FAISS index:", index.ntotal)

# Step 6: Convert the user's question into an embedding
query = "Does my policy cover ambulance expenses?"

query_embedding = model.encode(
    [query],
    convert_to_numpy=True
).astype("float32")

# Normalize the query embedding too
faiss.normalize_L2(query_embedding)

# Step 7: Search for the top 3 relevant chunks
k = 3

scores, indices = index.search(query_embedding, k)

# Step 8: Display the results
print("\nUser question:", query)
print("\nTop 3 relevant policy passages:\n")

for score, idx in zip(scores[0], indices[0]):
    record = records[idx]

    print("Similarity score:", round(float(score), 4))
    print("Page number:", record["page_number"])
    print("Policy text:")
    print(record["text"])
    print("-" * 60)
