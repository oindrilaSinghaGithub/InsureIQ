import pickle
from pathlib import Path

from sentence_transformers import SentenceTransformer
from pdf_parser import extract_text_from_pdf
from chunker import create_chunks

# Step 1: Locate the policy PDF
PROJECT_ROOT = Path(__file__).resolve().parents[3]

pdf_path = PROJECT_ROOT / "data" / "sample_documents" / "health_policy.pdf"

# Step 2: Extract text from the PDF
pages = extract_text_from_pdf(pdf_path)

# Step 3: Convert extracted pages into chunks
chunks = create_chunks(pages, chunk_size=500, overlap=50)

print("Total chunks:", len(chunks))

# Step 4: Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 5: Extract text from all chunks
chunk_texts = [
    chunk["text"]
    for chunk in chunks
]

# Step 6: Generate embeddings
embeddings = model.encode(
    chunk_texts,
    convert_to_tensor=True
)

# Step 7: Inspect the embeddings
print("\nEmbedding shape:", embeddings.shape)
print("Total embeddings:", len(embeddings))

# Step 8: Connect each embedding with its original chunk
records = []

for i, chunk in enumerate(chunks):
    record = {
        "text": chunk["text"],
        "page_number": chunk["page_number"],
        "embedding": embeddings[i]
    }

    records.append(record)

# Step 9: Inspect the records
print("\nTotal records:", len(records))

print("\nFirst record:")
print("Text:", records[0]["text"][:200])
print("Page number:", records[0]["page_number"])
print("Embedding shape:", records[0]["embedding"].shape)

# Step 10: Save records to disk
output_path = PROJECT_ROOT / "data" / "processed"

output_path.mkdir(parents=True, exist_ok=True)

with open(output_path / "policy_embeddings.pkl", "wb") as file:
    pickle.dump(records, file)

print("\nRecords saved successfully!")