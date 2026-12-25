
def create_chunks(pages, chunk_size=500, overlap=50):

    all_chunks = []

    for page in pages:

        # Get the text and page number
        text = page["text"]
        page_number = page["page_number"]

        words = text.split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            all_chunks.append({
                "text": chunk_text,
                "page_number": page_number
            })

            start += chunk_size - overlap

    return all_chunks
