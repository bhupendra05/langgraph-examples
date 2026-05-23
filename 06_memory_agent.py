"""Agent with persistent memory across conversations using MemorySaver."""
import os
from typing import Annotated, TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

SYSTEM = """You are a helpful personal assistant with persistent memory.
You remember everything from previous conversations in this thread.
When the user mentions personal details (name, preferences, goals), remember them and refer to them naturally.
Be warm and personalized."""


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def remember_fact(fact: str) -> str:
    """Store an important fact about the user for future reference."""
    return f"Remembered: {fact}"

@tool
def recall_facts() -> str:
    """Recall all facts remembered about the user."""
    return "Facts are stored in conversation history — review the messages for context."

@tool
def set_reminder(task: str, when: str) -> str:
    """Set a reminder for the user."""
    return f"Reminder set: '{task}' at {when}"

tools = [remember_fact, recall_facts, set_reminder]
llm_with_tools = llm.bind_tools(tools)
tool_node = ToolNode(tools)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class MemoryState(TypedDict):
    messages: Annotated[list[BaseMessage], "messages"]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def agent(state: MemoryState) -> dict:
    messages = [SystemMessage(content=SYSTEM)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def should_continue(state: MemoryState):
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


# ---------------------------------------------------------------------------
# Build graph with persistent checkpointing
# ---------------------------------------------------------------------------

memory = MemorySaver()

workflow = StateGraph(MemoryState)
workflow.add_node("agent", agent)
workflow.add_node("tools", tool_node)
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge("tools", "agent")

app = workflow.compile(checkpointer=memory)


# ---------------------------------------------------------------------------
# Helper: chat with a specific thread (user session)
# ---------------------------------------------------------------------------

def chat(thread_id: str, user_message: str) -> str:
    """Send a message in a conversation thread, preserving full history."""
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config=config,
    )
    return result["messages"][-1].content


def get_history(thread_id: str) -> list[BaseMessage]:
    """Get full conversation history for a thread."""
    config = {"configurable": {"thread_id": thread_id}}
    state = app.get_state(config)
    return state.values.get("messages", [])


# ---------------------------------------------------------------------------
# Demo: two separate threads showing independent memory
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Thread: alice ===")

    # Turn 1
    r1 = chat("alice", "Hi! I'm Alice. I love hiking and I'm learning Python.")
    print(f"Bot: {r1[:200]}")

    # Turn 2 — bot should remember Alice's interests
    r2 = chat("alice", "What do you know about me so far?")
    print(f"\nBot: {r2[:300]}")

    # Turn 3 — new topic but bot still remembers
    r3 = chat("alice", "Can you set a reminder for me to practice Python tonight at 7pm?")
    print(f"\nBot: {r3[:200]}")

    print(f"\nHistory length for alice: {len(get_history('alice'))} messages")

    print("\n=== Thread: bob (separate session, no memory of alice) ===")

    r4 = chat("bob", "What's my name?")
    print(f"Bot: {r4[:200]}")

    r5 = chat("bob", "I'm Bob, a data scientist.")
    print(f"\nBot: {r5[:200]}")

    r6 = chat("bob", "What do you know about me?")
    print(f"\nBot: {r6[:200]}")

    print("\n=== Resuming alice thread — full memory intact ===")
    r7 = chat("alice", "Do you remember what I said I was learning?")
    print(f"Bot: {r7[:200]}")

    print(f"\nFull alice thread: {len(get_history('alice'))} messages stored in memory")
