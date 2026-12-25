from pathlib import Path
import pickle

from rank_bm25 import BM25Okapi

# Step 1: Locate the saved policy records
PROJECT_ROOT = Path(__file__).resolve().parents[3]

file_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "policy_embeddings.pkl"
)

# Step 2: Load the records
with open(file_path, "rb") as file:
    records = pickle.load(file)

print("Total records loaded:", len(records))

# Step 3: Extract text from each record
documents = [
    record["text"]
    for record in records
]

# Step 4: Tokenize the documents
tokenized_documents = [
    document.lower().split()
    for document in documents
]

# Step 5: Build the BM25 index
bm25 = BM25Okapi(tokenized_documents)

# Step 6: Search using a query
query = "Does my policy cover ambulance expenses?"

tokenized_query = query.lower().split()

scores = bm25.get_scores(tokenized_query)

# Step 7: Get the top 3 results
top_indices = scores.argsort()[-3:][::-1]

# Step 8: Display results
print("\nUser question:", query)
print("\nTop 3 BM25 results:\n")

for index in top_indices:
    record = records[index]

    print("BM25 score:", round(scores[index], 4))
    print("Page number:", record["page_number"])
    print("Policy text:")
    print(record["text"])
    print("-" * 60)