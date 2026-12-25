
from pathlib import Path
import pickle
import torch

from sentence_transformers import SentenceTransformer, util

# Step 1: Locate the saved records
PROJECT_ROOT = Path(__file__).resolve().parents[3]

file_path = PROJECT_ROOT / "data" / "processed" / "policy_embeddings.pkl"

# Step 2: Load the saved records
with open(file_path, "rb") as file:
    records = pickle.load(file)

print("Total records loaded:", len(records))

# Step 3: Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 4: Convert all stored embeddings into one tensor
corpus_embeddings = torch.stack([
    record["embedding"]
    for record in records
])

# Step 5: Define a user's question
query = "Does my policy cover ambulance expenses?"

# Step 6: Convert the question into an embedding
query_embedding = model.encode(
    query,
    convert_to_tensor=True
)

# Step 7: Calculate similarity with all policy chunks
similarity_scores = util.cos_sim(
    query_embedding,
    corpus_embeddings
)[0]

# Step 8: Find the top 3 most relevant chunks
top_results = torch.topk(similarity_scores, k=5)

# Step 9: Display the results
print("\nUser question:", query)
print("\nTop 3 relevant policy passages:\n")

for score, index in zip(top_results.values, top_results.indices):

    record = records[index.item()]

    print("Similarity score:", round(score.item(), 4))
    print("Page number:", record["page_number"])
    print("Policy text:")
    print(record["text"])
    print("-" * 60)
