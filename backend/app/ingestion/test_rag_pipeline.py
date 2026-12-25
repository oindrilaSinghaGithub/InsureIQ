
from rag_pipeline import ask_policy_question

query = "Does my policy cover ambulance expenses?"

result = ask_policy_question(query)

print("\n" + "=" * 60)
print("USER QUESTION")
print("=" * 60)
print(result["question"])

print("\n" + "=" * 60)
print("INSUREIQ ANSWER")
print("=" * 60)
print(result["answer"])

print("\n" + "=" * 60)
print("RETRIEVED SOURCES")
print("=" * 60)

for source in result["sources"]:
    print("\nPage:", source["page_number"])
    print("Reranker score:", round(source["score"], 4))
    print("Text:", source["text"][:500])
    print("-" * 60)

print("\n" + "=" * 60)
print("ANSWER VALIDATION")
print("=" * 60)

print("Valid:", result["validation"]["is_valid"])

for issue in result["validation"]["issues"]:
    print("Warning:", issue)