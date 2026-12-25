from evaluation_dataset import evaluation_questions
from rag_pipeline import retrieve_and_rerank


def calculate_recall_at_k(retrieved_pages, relevant_pages, k=3):

    top_k_pages = retrieved_pages[:k]

    relevant_retrieved = set(top_k_pages) & set(relevant_pages)

    return len(relevant_retrieved) / len(relevant_pages)


def calculate_mrr(retrieved_pages, relevant_pages):

    for rank, page in enumerate(retrieved_pages, start=1):

        if page in relevant_pages:
            return 1 / rank

    return 0


total_recall = 0
total_mrr = 0

print("\n========== INSUREIQ EVALUATION ==========\n")

for item in evaluation_questions:

    question = item["question"]
    relevant_pages = item["relevant_pages"]

    results = retrieve_and_rerank(question)

    retrieved_pages = [
        result["page_number"]
        for result in results
    ]

    recall = calculate_recall_at_k(
        retrieved_pages,
        relevant_pages,
        k=3
    )

    mrr = calculate_mrr(
        retrieved_pages,
        relevant_pages
    )

    total_recall += recall
    total_mrr += mrr

    print("Question:", question)
    print("Expected pages:", relevant_pages)
    print("Retrieved pages:", retrieved_pages)
    print("Recall@3:", round(recall, 3))
    print("MRR:", round(mrr, 3))
    print("----------------------------------------")


count = len(evaluation_questions)

print("\n========== FINAL RESULTS ==========")
print("Total questions:", count)
print("Average Recall@3:", round(total_recall / count, 3))
print("Average MRR:", round(total_mrr / count, 3))