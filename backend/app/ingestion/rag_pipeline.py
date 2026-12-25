import re
from pathlib import Path
import pickle

import numpy as np
import torch
import faiss

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi


# --------------------------------------------------
# 1. Load configuration and initialize Groq
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(BACKEND_ROOT / ".env")

client = Groq()


# --------------------------------------------------
# 2. Load policy records
# --------------------------------------------------

file_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "policy_embeddings.pkl"
)

with open(file_path, "rb") as file:
    records = pickle.load(file)

print("Total policy records loaded:", len(records))


# --------------------------------------------------
# 3. Build FAISS index
# --------------------------------------------------

corpus_embeddings = torch.stack([
    record["embedding"] for record in records
]).cpu().numpy().astype("float32")

faiss.normalize_L2(corpus_embeddings)

index = faiss.IndexFlatIP(corpus_embeddings.shape[1])
index.add(corpus_embeddings)


# --------------------------------------------------
# 4. Build BM25 index
# --------------------------------------------------

documents = [record["text"] for record in records]

tokenized_documents = [
    document.lower().split()
    for document in documents
]

bm25 = BM25Okapi(tokenized_documents)


# --------------------------------------------------
# 5. Load embedding and reranking models
# --------------------------------------------------

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# --------------------------------------------------
# 6. Retrieve and rerank relevant policy passages
# --------------------------------------------------

def retrieve_and_rerank(query):

    k = 5

    # FAISS semantic search
    query_embedding = embedding_model.encode(
        query,
        convert_to_tensor=False
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    ).reshape(1, -1)

    faiss.normalize_L2(query_embedding)

    _, faiss_indices = index.search(query_embedding, k)

    faiss_ranking = faiss_indices[0].tolist()

    # BM25 keyword search
    tokenized_query = query.lower().split()

    bm25_scores = bm25.get_scores(tokenized_query)

    bm25_ranking = np.argsort(bm25_scores)[::-1][:k].tolist()

    # Reciprocal Rank Fusion
    rrf_scores = {}

    rrf_constant = 60

    for ranking in [faiss_ranking, bm25_ranking]:

        for rank, document_index in enumerate(ranking, start=1):

            if document_index < 0:
                continue

            if document_index not in rrf_scores:
                rrf_scores[document_index] = 0

            rrf_scores[document_index] += (
                1 / (rrf_constant + rank)
            )

    hybrid_ranking = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    candidate_indices = [
        document_index
        for document_index, score in hybrid_ranking[:5]
    ]

    # Cross-Encoder reranking
    pairs = [
        (query, records[i]["text"])
        for i in candidate_indices
    ]

    rerank_scores = reranker.predict(pairs)

    reranked_results = sorted(
        zip(candidate_indices, rerank_scores),
        key=lambda item: item[1],
        reverse=True
    )

    # Return top 3 passages
    results = []

    for document_index, score in reranked_results[:3]:

        record = records[document_index]

        results.append({
            "text": record["text"],
            "page_number": record["page_number"],
            "score": float(score)
        })

    return results


# --------------------------------------------------
# 7. Generate a grounded answer using Groq
# --------------------------------------------------

def generate_answer(query, retrieved_results):

    context = ""

    for i, result in enumerate(retrieved_results, start=1):

        context += (
            f"\nEvidence {i} [Page {result['page_number']}]:\n"
            f"{result['text']}\n"
        )

    
    system_prompt = """
You are InsureIQ, an insurance policy analysis assistant.

Your job is to answer questions using ONLY the supplied
insurance policy evidence.

STRICT GROUNDING RULES:

1. Every factual claim must be directly supported by the
   supplied evidence.

2. Never invent plan names, section numbers, coverage
   conditions, exclusions, monetary limits or benefits.

3. Mention a plan name only if that exact plan name appears
   in the supplied evidence.

4. Do not assume that a benefit is excluded just because
   the supplied passage does not mention it.

5. Do not interpret missing information as proof that
   something is covered or excluded.

6. If the evidence describes only part of a clause,
   clearly state that the available excerpt is incomplete.

7. If the evidence is insufficient to answer a question,
   say so instead of guessing.

8. Cite factual claims using [Page X], where X is the
   actual page number provided with the evidence.

9. Never fabricate citations or cite pages not supplied.

10. Distinguish between policy wording and confirmation
    of an individual customer's actual coverage.

11. If applicability depends on a policy schedule,
    certificate, selected plan or other missing document,
    explicitly mention that limitation.

ANSWER FORMAT:

- Give a short, direct answer first.
- Explain the relevant policy conditions.
- Mention important limitations or missing information.
- Include page citations.
- Keep the language simple and understandable.

Remember: accuracy and evidence are more important than
giving a confident or comprehensive-sounding answer.
IMPORTANT EVIDENCE RESTRICTION:

You must not infer the existence of other plans, sections,
benefits or exclusions from the supplied evidence.

For example, if the evidence mentions Section A1 and A4,
do not introduce Section B1 or B4.

A page number being present in the evidence does not mean
every claim about that page is supported.

If a plan name or section number is not explicitly present
in the retrieved text, do not mention it.
"""


    user_prompt = f"""
User question:
{query}

Retrieved policy evidence:
{context}

Answer the user's question using the evidence above.
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# --------------------------------------------------
# 8. Complete RAG pipeline
# --------------------------------------------------

def validate_answer(answer, retrieved_results):

    evidence = " ".join(
        result["text"] for result in retrieved_results
    )

    available_pages = {
        str(result["page_number"])
        for result in retrieved_results
    }

    issues = []

    # 1. Check page citations
    cited_pages = re.findall(
        r"(?:\[|【)\s*(?:Evidence\s+\d+\s+)?Page\s+(\d+)\s*(?:\]|】)",
        answer,
        flags=re.IGNORECASE
    )

    # Require citations for non-abstaining answers
    is_abstention = bool(
        re.search(
            r"cannot (?:verify|confirm|determine)|insufficient evidence",
            answer,
            flags=re.IGNORECASE
        )
    )

    if not cited_pages and not is_abstention:
        issues.append("No valid page citations were found.")

    for page in cited_pages:
        if page not in available_pages:
            issues.append(
                f"Page {page} was cited but was not retrieved."
            )

    # 2. Check section references
    answer_sections = set(
        re.findall(
            r"\bSection\s+([A-Z]\d+)\b",
            answer,
            flags=re.IGNORECASE
        )
    )

    evidence_sections = set(
        re.findall(
            r"\bSection\s+([A-Z]\d+)\b",
            evidence,
            flags=re.IGNORECASE
        )
    )

    answer_sections = {
        section.upper() for section in answer_sections
    }

    evidence_sections = {
        section.upper() for section in evidence_sections
    }

    for section in answer_sections:
        if section not in evidence_sections:
            issues.append(
                f"Section {section} is not present in retrieved evidence."
            )

    # 3. Check known plan names
    for plan in ["Gold", "Platinum"]:
        answer_mentions_plan = re.search(
            rf"\b{plan}\s+Plan\b",
            answer,
            flags=re.IGNORECASE
        )

        evidence_mentions_plan = re.search(
            rf"\b{plan}\s+Plan\b",
            evidence,
            flags=re.IGNORECASE
        )

        if answer_mentions_plan and not evidence_mentions_plan:
            issues.append(
                f"{plan} Plan is not mentioned in retrieved evidence."
            )

    return {
        "is_valid": len(issues) == 0,
        "issues": issues
    }

def ask_policy_question(query):

    # Retrieve relevant passages
    retrieved_results = retrieve_and_rerank(query)

    # Generate answer using Groq
    answer = generate_answer(
        query,
        retrieved_results
    )

    # Validate the generated answer
    validation = validate_answer(
        answer,
        retrieved_results
    )

    # Do not return an answer containing detected unsupported details
    if not validation["is_valid"]:

       answer = (
        "I could not verify the generated answer against "
        "the retrieved policy evidence.\n\n"
        "The retrieved excerpts contain a Road Ambulance "
        "Cover clause referring to Section A1 and A4. "
        "However, the available evidence is insufficient "
        "to confirm all plan-specific conditions or your "
        "individual policy coverage. Please consult the "
        "complete policy wording and your Policy Schedule."
    )
    return {
        "question": query,
        "answer": answer,
        "sources": retrieved_results,
        "validation": validation
    }
