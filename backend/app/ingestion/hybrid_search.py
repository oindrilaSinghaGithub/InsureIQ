from pathlib import Path
import pickle
import torch
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from sentence_transformers import util
from rank_bm25 import BM25Okapi


# Step 1: Load policy records
PROJECT_ROOT = Path(__file__).resolve().parents[3]

file_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "policy_embeddings.pkl"
)

with open(file_path, "rb") as file:
    records = pickle.load(file)

print("Total records loaded:", len(records))


# Step 2: Prepare FAISS index
corpus_embeddings = torch.stack([
    record["embedding"] for record in records
]).cpu().numpy().astype("float32")

faiss.normalize_L2(corpus_embeddings)

index = faiss.IndexFlatIP(corpus_embeddings.shape[1])
index.add(corpus_embeddings)


# Step 3: Prepare BM25 index
documents = [record["text"] for record in records]

tokenized_documents = [
    document.lower().split()
    for document in documents
]

bm25 = BM25Okapi(tokenized_documents)


# Step 4: Define the user query
query = "Does my policy cover ambulance expenses?"


# Step 5: Retrieve results using FAISS
model = SentenceTransformer("all-MiniLM-L6-v2")

query_embedding = model.encode(
    query,
    convert_to_tensor=False
)

query_embedding = np.asarray(
    query_embedding,
    dtype="float32"
).reshape(1, -1)

faiss.normalize_L2(query_embedding)

k = 5

faiss_scores, faiss_indices = index.search(
    query_embedding, k
)

faiss_ranking = faiss_indices[0].tolist()


# Step 6: Retrieve results using BM25
tokenized_query = query.lower().split()

bm25_scores = bm25.get_scores(tokenized_query)

bm25_ranking = np.argsort(bm25_scores)[::-1][:k].tolist()


# Step 7: Apply Reciprocal Rank Fusion
rrf_scores = {}

rrf_constant = 60

rankings = [faiss_ranking, bm25_ranking]

for ranking in rankings:
    for rank, document_index in enumerate(ranking, start=1):

        if document_index not in rrf_scores:
            rrf_scores[document_index] = 0

        rrf_scores[document_index] += (
            1 / (rrf_constant + rank)
        )


# Step 8: Sort documents by combined RRF score
hybrid_ranking = sorted(
    rrf_scores.items(),
    key=lambda item: item[1],
    reverse=True
)


# Step 9: Display final results
print("\nUser question:", query)
print("\nTop 3 Hybrid Retrieval Results:\n")

for document_index, rrf_score in hybrid_ranking[:3]:

    record = records[document_index]

    print("RRF score:", round(rrf_score, 5))
    print("Page number:", record["page_number"])
    print("Policy text:")
    print(record["text"])
    print("-" * 60)