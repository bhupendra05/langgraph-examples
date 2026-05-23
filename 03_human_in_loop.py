"""Human-in-the-loop: agent proposes an action, pauses for approval, continues or revises."""
import os
from typing import Annotated, TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

SYSTEM_PROMPT = """You are a database administrator assistant.
When the user asks you to perform a database operation, first PROPOSE the exact SQL you will run.
Start your proposal with "PROPOSED ACTION:" on its own line, then show the SQL.
After the human approves, confirm the action was executed."""


class HILState(TypedDict):
    messages: Annotated[list, "messages"]
    proposed_action: str
    approved: bool
    revision_count: int


def agent_propose(state: HILState) -> dict:
    """Agent reasons about the task and proposes an action."""
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)

    # Extract proposed action if present
    content = response.content
    proposed = ""
    if "PROPOSED ACTION:" in content:
        lines = content.split("\n")
        idx = next((i for i, l in enumerate(lines) if "PROPOSED ACTION:" in l), -1)
        if idx >= 0:
            proposed = "\n".join(lines[idx:]).strip()

    return {
        "messages": [response],
        "proposed_action": proposed,
    }


def human_approval(state: HILState) -> dict:
    """Interrupt point: ask the human for approval."""
    print("\n" + "="*60)
    print("AGENT PROPOSED THE FOLLOWING ACTION:")
    print("-"*60)
    print(state["proposed_action"] or state["messages"][-1].content)
    print("-"*60)

    while True:
        answer = input("Approve? (y/n/q to quit): ").strip().lower()
        if answer in ("y", "yes"):
            return {"approved": True}
        elif answer in ("n", "no"):
            return {"approved": False}
        elif answer in ("q", "quit"):
            print("Cancelled.")
            return {"approved": False, "revision_count": 99}  # force exit
        print("Please enter y or n.")


def agent_execute(state: HILState) -> dict:
    """Execute the approved action."""
    exec_message = HumanMessage(content="The action has been approved. Please confirm it is done and summarize what was executed.")
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"] + [exec_message]
    response = llm.invoke(messages)
    return {"messages": [response]}


def agent_revise(state: HILState) -> dict:
    """Revise the proposal based on rejection."""
    revision_count = state.get("revision_count", 0) + 1
    revise_message = HumanMessage(
        content=f"Your proposed action was rejected (revision #{revision_count}). "
                "Please reconsider and propose a safer or different approach."
    )
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"] + [revise_message]
    response = llm.invoke(messages)

    proposed = ""
    if "PROPOSED ACTION:" in response.content:
        lines = response.content.split("\n")
        idx = next((i for i, l in enumerate(lines) if "PROPOSED ACTION:" in l), -1)
        if idx >= 0:
            proposed = "\n".join(lines[idx:]).strip()

    return {
        "messages": [response],
        "proposed_action": proposed,
        "revision_count": revision_count,
    }


def route_after_approval(state: HILState):
    if state["approved"]:
        return "execute"
    elif state.get("revision_count", 0) >= 3:
        return "end"  # too many rejections
    return "revise"


# Build graph
memory = MemorySaver()
workflow = StateGraph(HILState)
workflow.add_node("propose", agent_propose)
workflow.add_node("human_approval", human_approval)
workflow.add_node("execute", agent_execute)
workflow.add_node("revise", agent_revise)

workflow.set_entry_point("propose")
workflow.add_edge("propose", "human_approval")
workflow.add_conditional_edges("human_approval", route_after_approval, {
    "execute": "execute",
    "revise": "revise",
    "end": END,
})
workflow.add_edge("execute", END)
workflow.add_edge("revise", "human_approval")

# Compile with checkpointing for resumability
app = workflow.compile(checkpointer=memory, interrupt_before=["human_approval"])


def run_interactive(task: str, thread_id: str = "default"):
    """Run the HIL agent interactively."""
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "messages": [HumanMessage(content=task)],
        "proposed_action": "",
        "approved": False,
        "revision_count": 0,
    }

    print(f"\nTask: {task}")

    # Run until first interrupt
    for event in app.stream(initial_state, config):
        for node, output in event.items():
            if node != "__interrupt__":
                print(f"  [{node}] running...")

    # Handle human approval in a loop
    while True:
        state = app.get_state(config)
        if state.next == ():  # graph finished
            break

        print("\n" + "="*60)
        current = app.get_state(config).values
        print("PROPOSED ACTION:")
        print(current.get("proposed_action") or current["messages"][-1].content)
        print("-"*60)

        answer = input("Approve? (y/n/q): ").strip().lower()
        if answer in ("q", "quit"):
            print("Cancelled.")
            break

        approved = answer in ("y", "yes")
        app.update_state(config, {"approved": approved})

        for event in app.stream(None, config):
            for node, output in event.items():
                if node != "__interrupt__":
                    print(f"  [{node}] running...")

    final = app.get_state(config).values
    print("\nFinal agent message:")
    print(final["messages"][-1].content)


if __name__ == "__main__":
    run_interactive(
        "Delete all records from the 'sessions' table where last_login is older than 90 days.",
        thread_id="hil-demo-1"
    )
