
from pathlib import Path
import pickle

# Step 1: Locate the saved embeddings
PROJECT_ROOT = Path(__file__).resolve().parents[3]

file_path = PROJECT_ROOT / "data" / "processed" / "policy_embeddings.pkl"

# Step 2: Load the records
with open(file_path, "rb") as file:
    records = pickle.load(file)

# Step 3: Verify the loaded records
print("Total records loaded:", len(records))

print("\nFirst record:")
print("Text:", records[0]["text"][:200])
print("Page number:", records[0]["page_number"])
print("Embedding shape:", records[0]["embedding"].shape)
