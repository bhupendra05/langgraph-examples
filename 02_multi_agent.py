"""Multi-agent system: Supervisor routes to specialist agents (researcher, coder, writer)."""
import os
from typing import Annotated, TypedDict, Literal
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

# ---------------------------------------------------------------------------
# Tools for each specialist
# ---------------------------------------------------------------------------

@tool
def web_search(query: str) -> str:
    """Search the web for factual information."""
    return f"[Search results for '{query}']: Python was created by Guido van Rossum in 1991. FastAPI is built on Starlette and Pydantic."

@tool
def arxiv_lookup(topic: str) -> str:
    """Look up recent papers on a topic."""
    return f"[Papers on '{topic}']: 'Attention Is All You Need' (Vaswani et al., 2017), 'BERT' (Devlin et al., 2018)"

@tool
def run_code(code: str) -> str:
    """Execute Python code in a sandbox."""
    try:
        local_ns: dict = {}
        exec(code, {"__builtins__": {"print": print, "range": range, "len": len, "sum": sum}}, local_ns)
        return f"Code executed successfully. Locals: {list(local_ns.keys())}"
    except Exception as e:
        return f"Error: {e}"

@tool
def lint_code(code: str) -> str:
    """Check code for style issues."""
    issues = []
    for i, line in enumerate(code.splitlines(), 1):
        if len(line) > 79:
            issues.append(f"Line {i}: too long ({len(line)} chars)")
        if "\t" in line:
            issues.append(f"Line {i}: tab character found, use spaces")
    return "No issues found." if not issues else "\n".join(issues)

@tool
def format_markdown(text: str) -> str:
    """Format text as clean Markdown."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return "\n\n".join(paragraphs)

@tool
def check_grammar(text: str) -> str:
    """Check text for obvious grammar issues."""
    issues = []
    sentences = text.split(". ")
    for s in sentences:
        if s and s[0].islower():
            issues.append(f"Sentence should start with capital: '{s[:40]}...'")
    return "Grammar looks good." if not issues else "\n".join(issues)


# ---------------------------------------------------------------------------
# Specialist agents
# ---------------------------------------------------------------------------

researcher_tools = [web_search, arxiv_lookup]
coder_tools = [run_code, lint_code]
writer_tools = [format_markdown, check_grammar]

researcher_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(researcher_tools)
coder_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(coder_tools)
writer_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2).bind_tools(writer_tools)
supervisor_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class MultiAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], "messages"]
    next_agent: str
    final_response: str


# ---------------------------------------------------------------------------
# Supervisor node
# ---------------------------------------------------------------------------

SUPERVISOR_SYSTEM = """You are a supervisor coordinating specialist agents.
Given the user's task, decide which specialist to call next:
- "researcher": for factual questions, research, finding information
- "coder": for writing, reviewing, or executing code
- "writer": for drafting, editing, formatting text or documentation
- "FINISH": when the task is complete

Respond with ONLY one word: researcher, coder, writer, or FINISH."""

def supervisor_node(state: MultiAgentState) -> dict:
    messages = [SystemMessage(content=SUPERVISOR_SYSTEM)] + state["messages"]
    response = supervisor_llm.invoke(messages)
    next_agent = response.content.strip().lower()
    if next_agent not in ("researcher", "coder", "writer", "finish"):
        next_agent = "FINISH"
    return {"next_agent": next_agent}


def researcher_node(state: MultiAgentState) -> dict:
    system = SystemMessage(content="You are a research specialist. Find accurate information using your tools.")
    response = researcher_llm.invoke([system] + state["messages"])
    return {"messages": [response]}


def coder_node(state: MultiAgentState) -> dict:
    system = SystemMessage(content="You are a senior software engineer. Write clean, working Python code.")
    response = coder_llm.invoke([system] + state["messages"])
    return {"messages": [response]}


def writer_node(state: MultiAgentState) -> dict:
    system = SystemMessage(content="You are a technical writer. Produce clear, well-structured content.")
    response = writer_llm.invoke([system] + state["messages"])
    return {"messages": [response], "final_response": response.content}


def route(state: MultiAgentState) -> Literal["researcher", "coder", "writer", "end"]:
    next_agent = state.get("next_agent", "FINISH")
    if next_agent == "finish":
        return "end"
    return next_agent  # type: ignore


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

researcher_tool_node = ToolNode(researcher_tools)
coder_tool_node = ToolNode(coder_tools)
writer_tool_node = ToolNode(writer_tools)

workflow = StateGraph(MultiAgentState)
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("researcher", researcher_node)
workflow.add_node("researcher_tools", researcher_tool_node)
workflow.add_node("coder", coder_node)
workflow.add_node("coder_tools", coder_tool_node)
workflow.add_node("writer", writer_node)
workflow.add_node("writer_tools", writer_tool_node)

workflow.set_entry_point("supervisor")
workflow.add_conditional_edges("supervisor", route, {
    "researcher": "researcher",
    "coder": "coder",
    "writer": "writer",
    "end": END,
})

# Each specialist loops back to supervisor after finishing
def specialist_route(specialist: str):
    def _route(state):
        last = state["messages"][-1]
        return f"{specialist}_tools" if hasattr(last, "tool_calls") and last.tool_calls else "supervisor"
    return _route

workflow.add_conditional_edges("researcher", specialist_route("researcher"))
workflow.add_conditional_edges("coder", specialist_route("coder"))
workflow.add_conditional_edges("writer", specialist_route("writer"))
workflow.add_edge("researcher_tools", "researcher")
workflow.add_edge("coder_tools", "coder")
workflow.add_edge("writer_tools", "writer")

app = workflow.compile()

# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tasks = [
        "Research the history of Python and write a short 2-paragraph summary.",
        "Write a Python function that returns the nth Fibonacci number, then lint it.",
    ]

    for task in tasks:
        print(f"\n{'='*60}")
        print(f"Task: {task}")
        print("="*60)
        result = app.invoke({
            "messages": [HumanMessage(content=task)],
            "next_agent": "",
            "final_response": "",
        })
        final = result.get("final_response") or result["messages"][-1].content
        print(f"Result: {final[:400]}")
