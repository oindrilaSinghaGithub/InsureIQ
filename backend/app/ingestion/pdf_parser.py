
import pymupdf
import re


def clean_text(text):
    text = re.sub(r"[ \t]+", " ", text)

    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]

    return "\n".join(lines)


def extract_text_from_pdf(pdf_path):
    document = pymupdf.open(pdf_path)
    extracted_pages = []

    for page_number, page in enumerate(document):
        blocks = page.get_text("blocks", sort=False)

        left_column = []
        right_column = []

        for block in blocks:
            x0, y0, x1, y1, text = block[:5]

            if not text.strip():
                continue

            if y0 > 520:
                continue

            if x0 < page.rect.width / 2:
                left_column.append(block)
            else:
                right_column.append(block)

        left_column.sort(key=lambda b: b[1])
        right_column.sort(key=lambda b: b[1])

        ordered_blocks = left_column + right_column

        page_text = []
        page_blocks = []

        for block in ordered_blocks:
            cleaned = clean_text(block[4])

            if cleaned:
                page_text.append(cleaned)

                page_blocks.append({
                    "page_number": page_number + 1,
                    "text": cleaned
                })

        extracted_pages.append({
            "page_number": page_number + 1,
            "text": "\n".join(page_text),
            "blocks": page_blocks
        })

    document.close()
    return extracted_pages
