
from pathlib import Path
from pdf_parser import extract_text_from_pdf

PROJECT_ROOT = Path(__file__).resolve().parents[3]

pdf_path = PROJECT_ROOT / "data" / "sample_documents" / "health_policy.pdf"

pages = extract_text_from_pdf(pdf_path)

print("Total pages extracted:", len(pages))

page = pages[18]

print("\nPage number:", page["page_number"])
print("Number of blocks:", len(page["blocks"]))

print("\nFirst 3 blocks:\n")

for block in page["blocks"][:3]:
    print(block)
    print("----------------")

print(pages[18]["blocks"][0])