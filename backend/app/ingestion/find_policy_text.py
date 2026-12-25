from pathlib import Path
from pdf_parser import extract_text_from_pdf

PROJECT_ROOT = Path(__file__).resolve().parents[3]

pdf_path = (
    PROJECT_ROOT
    / "data"
    / "sample_documents"
    / "health_policy.pdf"
)

pages = extract_text_from_pdf(pdf_path)

keywords = [
    "Cumulative Bonus",
    "Unproven",
    "Experimental Treatment"
]

for page in pages:

    for keyword in keywords:

        if keyword.lower() in page["text"].lower():

            print("\nKeyword:", keyword)
            print("Page:", page["page_number"])

            index = page["text"].lower().find(keyword.lower())

            print(
                page["text"][max(0, index-100):index+400]
            )