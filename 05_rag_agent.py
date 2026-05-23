"""RAG agent with self-reflection: retrieve → grade relevance → rewrite query if needed → generate."""
import os
from typing import Annotated, TypedDict, Literal
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ---------------------------------------------------------------------------
# Mock document store
# ---------------------------------------------------------------------------

DOCUMENTS = {
    "python_fastapi": (
        "FastAPI is a modern, fast (high-performance) web framework for building APIs with Python 3.8+. "
        "It uses Python type hints and builds on Starlette and Pydantic. FastAPI provides automatic "
        "interactive API docs (Swagger UI and ReDoc). It supports async/await natively."
    ),
    "python_django": (
        "Django is a high-level Python web framework that encourages rapid development. It follows the "
        "Model-View-Template pattern and includes an ORM, admin interface, and authentication system built-in. "
        "Django is batteries-included and suited for content-heavy applications."
    ),
    "python_basics": (
        "Python is an interpreted, high-level, general-purpose programming language. Created by Guido van "
        "Rossum and first released in 1991. Python's design philosophy emphasizes code readability with "
        "significant whitespace. Supports multiple programming paradigms."
    ),
    "async_python": (
        "Python's asyncio library provides infrastructure for writing single-threaded concurrent code. "
        "The async/await syntax was introduced in Python 3.5. Event loops, coroutines, tasks, and futures "
        "are the core building blocks. Use asyncio for I/O-bound work, not CPU-bound."
    ),
    "docker_basics": (
        "Docker is a platform for developing, shipping, and running applications in containers. Containers "
        "package code and dependencies together. Dockerfile defines the image. docker-compose orchestrates "
        "multi-container applications locally."
    ),
}


def retrieve_documents(query: str) -> list[dict]:
    """Mock retrieval: returns docs whose keywords match the query."""
    query_lower = query.lower()
    results = []
    for doc_id, content in DOCUMENTS.items():
        score = sum(1 for word in query_lower.split() if word in content.lower())
        if score > 0:
            results.append({"id": doc_id, "content": content, "score": score})
    return sorted(results, key=lambda x: x["score"], reverse=True)[:3]


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class RAGState(TypedDict):
    query: str
    original_query: str
    retrieved_docs: list[dict]
    relevance_grade: str  # "relevant" or "not_relevant"
    rewrite_count: int
    final_answer: str


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def retrieve(state: RAGState) -> dict:
    """Retrieve documents for the current query."""
    docs = retrieve_documents(state["query"])
    print(f"  [retrieve] query='{state['query']}' → {len(docs)} docs found")
    return {"retrieved_docs": docs}


def grade_relevance(state: RAGState) -> dict:
    """Grade whether retrieved documents are relevant to the query."""
    if not state["retrieved_docs"]:
        return {"relevance_grade": "not_relevant"}

    docs_text = "\n\n".join(d["content"] for d in state["retrieved_docs"])

    response = llm.invoke([
        SystemMessage(content=(
            "You are a relevance grader. Given a user question and retrieved documents, "
            "determine if the documents are relevant to answer the question. "
            "Respond with ONLY one word: 'relevant' or 'not_relevant'."
        )),
        HumanMessage(content=f"Question: {state['query']}\n\nDocuments:\n{docs_text}"),
    ])

    grade = response.content.strip().lower()
    if grade not in ("relevant", "not_relevant"):
        grade = "relevant"

    print(f"  [grade_relevance] grade={grade}")
    return {"relevance_grade": grade}


def rewrite_query(state: RAGState) -> dict:
    """Reformulate the query to improve retrieval."""
    rewrite_count = state.get("rewrite_count", 0) + 1

    response = llm.invoke([
        SystemMessage(content=(
            "You are a query rewriter. The original query did not retrieve relevant documents. "
            "Reformulate the query to be more specific, use different keywords, or decompose it. "
            "Return ONLY the rewritten query, nothing else."
        )),
        HumanMessage(content=f"Original query: {state['original_query']}\nCurrent query: {state['query']}"),
    ])

    new_query = response.content.strip()
    print(f"  [rewrite_query] '{state['query']}' → '{new_query}'")
    return {"query": new_query, "rewrite_count": rewrite_count}


def generate_answer(state: RAGState) -> dict:
    """Generate final answer using retrieved documents."""
    docs_text = "\n\n".join(
        f"[{d['id']}]: {d['content']}"
        for d in state["retrieved_docs"]
    ) if state["retrieved_docs"] else "No relevant documents found."

    response = llm.invoke([
        SystemMessage(content=(
            "You are a helpful assistant. Answer the user's question using ONLY the provided documents. "
            "If the documents don't contain the answer, say so. Cite document IDs."
        )),
        HumanMessage(content=f"Question: {state['original_query']}\n\nDocuments:\n{docs_text}"),
    ])

    print(f"  [generate] answer generated ({len(response.content)} chars)")
    return {"final_answer": response.content}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def route_after_grading(state: RAGState) -> Literal["generate", "rewrite", "generate_no_docs"]:
    if state["relevance_grade"] == "relevant":
        return "generate"
    elif state.get("rewrite_count", 0) >= 2:
        # Give up after 2 rewrites, generate with what we have
        return "generate_no_docs"
    return "rewrite"


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

workflow = StateGraph(RAGState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_relevance", grade_relevance)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("generate", generate_answer)

# Fallback node for no relevant docs
def generate_fallback(state: RAGState) -> dict:
    return {"final_answer": f"I could not find relevant information to answer: {state['original_query']}"}

workflow.add_node("generate_no_docs", generate_fallback)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_relevance")
workflow.add_conditional_edges("grade_relevance", route_after_grading, {
    "generate": "generate",
    "rewrite": "rewrite_query",
    "generate_no_docs": "generate_no_docs",
})
workflow.add_edge("rewrite_query", "retrieve")
workflow.add_edge("generate", END)
workflow.add_edge("generate_no_docs", END)

app = workflow.compile()


if __name__ == "__main__":
    questions = [
        "How does FastAPI handle async requests?",
        "What is the difference between Django and FastAPI?",
        "How do I deploy a Kubernetes cluster on Mars?",  # no relevant docs → rewrite
    ]

    for question in questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print("-"*60)
        result = app.invoke({
            "query": question,
            "original_query": question,
            "retrieved_docs": [],
            "relevance_grade": "",
            "rewrite_count": 0,
            "final_answer": "",
        })
        print(f"\nAnswer:\n{result['final_answer']}")
