
from pathlib import Path
from pdf_parser import extract_text_from_pdf
from chunker import create_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[3]

pdf_path = PROJECT_ROOT / "data" / "sample_documents" / "health_policy.pdf"

pages = extract_text_from_pdf(pdf_path)

chunks = create_chunks(pages, chunk_size=500, overlap=50)

print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks[:3]):

    print(f"\nChunk {i + 1}:")
    print("Page number:", chunk["page_number"])
    print("Word count:", len(chunk["text"].split()))
    print(chunk["text"][:300])
    print("-------------------")
# Validate chunks
print("\n--- Validation ---")

empty_chunks = [
    chunk for chunk in chunks
    if not chunk["text"].strip()
]

print("Empty chunks:", len(empty_chunks))

print("Unique pages:", len(set(
    chunk["page_number"] for chunk in chunks
)))

print("First chunk page:", chunks[0]["page_number"])
print("Last chunk page:", chunks[-1]["page_number"])