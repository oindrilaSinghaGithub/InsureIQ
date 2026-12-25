
from typing import TypedDict, Literal

from langgraph.graph import StateGraph, START, END
from app.ingestion.rag_pipeline import (
    client,
    retrieve_and_rerank,
    generate_answer
)

# 1. Define the information passed between graph nodes
class AgentState(TypedDict):
    query: str
    intent: str
    response: str


# 2. LLM-based query router
def classify_query(state: AgentState):
    query = state["query"]

    prompt = f"""
    Classify the user's insurance policy query into exactly one category:

    - coverage: Questions about coverage, exclusions, benefits, limits,
      waiting periods, or whether an expense is covered.
    - compare: Questions asking to compare two insurance policies.
    - summary: Requests to summarize an insurance policy.

    User query: {query}

    Return ONLY one word: coverage, compare, or summary.
    """

    result = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    intent = result.choices[0].message.content.strip().lower()

    # Basic safeguard against unexpected LLM output
    if intent not in ["coverage", "compare", "summary"]:
        intent = "coverage"

    print("Detected intent:", intent)

    return {"intent": intent}


# 3. Define the three route nodes
def coverage_node(state: AgentState):
    query = state["query"]

    # Retrieve relevant policy passages
    retrieved_results = retrieve_and_rerank(query)

    # Generate an answer using the retrieved evidence
    answer = generate_answer(query, retrieved_results)

    return {"response": answer}


def compare_node(state: AgentState):
    from pathlib import Path

    documents_folder = (
        Path(__file__).resolve().parents[3]
        / "data"
        / "sample_documents"
    )

    policy_files = list(documents_folder.glob("*.pdf"))

    if len(policy_files) < 2:
        return {
            "response": (
                "Policy comparison requires at least two insurance policy PDFs. "
                "Currently, only one policy is available. "
                "Please upload another policy to enable comparison."
            )
        }

    return {
        "response": (
            "Two policy documents are available. "
            "The comparison engine will be connected next."
        )
    }

def summarize_policy():
    from app.ingestion.rag_pipeline import records

    # Collect policy text from existing chunks
    policy_text = "\n\n".join(
        record["text"] for record in records
    )

    prompt = f"""
    Summarize the following health insurance policy.

    Cover these points:
    1. Main coverage and benefits
    2. Hospitalization conditions
    3. Waiting periods
    4. Major exclusions
    5. Important limits and conditions

    Use only the provided policy text.
    If information is unavailable, mention that clearly.

    POLICY TEXT:
    {policy_text[:30000]}
    """

    result = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return result.choices[0].message.content
def summary_node(state: AgentState):
    summary = summarize_policy()
    return {"response": summary}

# 4. Decide which node should execute
def route_query(state: AgentState) -> Literal["coverage", "compare", "summary"]:
    return state["intent"]


# 5. Construct the LangGraph workflow
workflow = StateGraph(AgentState)

workflow.add_node("classifier", classify_query)
workflow.add_node("coverage", coverage_node)
workflow.add_node("compare", compare_node)
workflow.add_node("summary", summary_node)

workflow.add_edge(START, "classifier")

workflow.add_conditional_edges(
    "classifier",
    route_query,
    {
        "coverage": "coverage",
        "compare": "compare",
        "summary": "summary"
    }
)

workflow.add_edge("coverage", END)
workflow.add_edge("compare", END)
workflow.add_edge("summary", END)

# 6. Compile the graph
agent = workflow.compile()


# 7. Test the agent
if __name__ == "__main__":
    question = input("Ask InsureIQ: ")

    result = agent.invoke({
        "query": question,
        "intent": "",
        "response": ""
    })

    print("\nAgent response:")
    print(result["response"])
