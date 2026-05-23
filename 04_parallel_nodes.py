"""Parallel fan-out / fan-in: query goes to 3 agents simultaneously, results merged."""
import os
from typing import Annotated, TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


class ParallelState(TypedDict):
    query: str
    web_result: str
    database_result: str
    docs_result: str
    final_answer: str


# ---------------------------------------------------------------------------
# Specialist retrieval nodes (run in parallel via fan-out)
# ---------------------------------------------------------------------------

def web_agent(state: ParallelState) -> dict:
    """Simulate web search agent."""
    response = llm.invoke([
        SystemMessage(content="You are a web search agent. Return a concise mock search result."),
        HumanMessage(content=f"Search the web for: {state['query']}"),
    ])
    return {"web_result": response.content}


def database_agent(state: ParallelState) -> dict:
    """Simulate database query agent."""
    response = llm.invoke([
        SystemMessage(content="You are a database agent. Return a concise mock database result."),
        HumanMessage(content=f"Query the database for: {state['query']}"),
    ])
    return {"database_result": response.content}


def docs_agent(state: ParallelState) -> dict:
    """Simulate internal documentation agent."""
    response = llm.invoke([
        SystemMessage(content="You are a docs search agent. Return a concise mock documentation excerpt."),
        HumanMessage(content=f"Search internal docs for: {state['query']}"),
    ])
    return {"docs_result": response.content}


# ---------------------------------------------------------------------------
# Synthesis node (fan-in)
# ---------------------------------------------------------------------------

def synthesize(state: ParallelState) -> dict:
    """Merge and synthesize results from all 3 agents."""
    combined = f"""
Query: {state['query']}

Web results:
{state['web_result']}

Database results:
{state['database_result']}

Documentation results:
{state['docs_result']}
""".strip()

    response = llm.invoke([
        SystemMessage(content=(
            "You are a synthesis agent. You receive results from web, database, and docs agents. "
            "Produce a comprehensive, concise answer combining all sources. "
            "Cite which source each fact came from (web/database/docs)."
        )),
        HumanMessage(content=combined),
    ])
    return {"final_answer": response.content}


# ---------------------------------------------------------------------------
# Build graph with parallel branches
# ---------------------------------------------------------------------------

workflow = StateGraph(ParallelState)
workflow.add_node("web_agent", web_agent)
workflow.add_node("database_agent", database_agent)
workflow.add_node("docs_agent", docs_agent)
workflow.add_node("synthesize", synthesize)

# Fan-out: START → three agents simultaneously
workflow.set_entry_point("web_agent")  # LangGraph runs all entry-connected nodes in parallel

# For true parallelism, add all three from the start
# Using a router entry node that fans out:
def entry(state: ParallelState) -> dict:
    return {}  # pass-through, triggers parallel execution

workflow2 = StateGraph(ParallelState)
workflow2.add_node("entry", entry)
workflow2.add_node("web_agent", web_agent)
workflow2.add_node("database_agent", database_agent)
workflow2.add_node("docs_agent", docs_agent)
workflow2.add_node("synthesize", synthesize)

workflow2.set_entry_point("entry")

# Fan-out from entry to all three agents
workflow2.add_edge("entry", "web_agent")
workflow2.add_edge("entry", "database_agent")
workflow2.add_edge("entry", "docs_agent")

# Fan-in: all three converge on synthesize
workflow2.add_edge("web_agent", "synthesize")
workflow2.add_edge("database_agent", "synthesize")
workflow2.add_edge("docs_agent", "synthesize")
workflow2.add_edge("synthesize", END)

app = workflow2.compile()


if __name__ == "__main__":
    import time

    queries = [
        "What are the pricing plans for our SaaS product?",
        "How do I reset my password?",
    ]

    for query in queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print("="*60)

        t = time.perf_counter()
        result = app.invoke({
            "query": query,
            "web_result": "",
            "database_result": "",
            "docs_result": "",
            "final_answer": "",
        })
        elapsed = time.perf_counter() - t

        print(f"\nWeb:      {result['web_result'][:100]}...")
        print(f"Database: {result['database_result'][:100]}...")
        print(f"Docs:     {result['docs_result'][:100]}...")
        print(f"\nSynthesized answer:\n{result['final_answer']}")
        print(f"\nCompleted in {elapsed:.2f}s")
