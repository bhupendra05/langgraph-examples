# LangGraph Examples

Six real-world LangGraph patterns from simple ReAct agents to multi-agent systems, human-in-the-loop workflows, parallel fan-out, RAG with self-reflection, and persistent memory.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."
```

## Examples

| File | Pattern | Key Concept |
|------|---------|-------------|
| `01_simple_agent.py` | ReAct agent | Tool use + reason/act/observe loop |
| `02_multi_agent.py` | Supervisor + specialists | Agent routing, role separation |
| `03_human_in_loop.py` | Human approval | `interrupt_before`, `MemorySaver` |
| `04_parallel_nodes.py` | Fan-out / fan-in | Parallel node execution |
| `05_rag_agent.py` | RAG + self-reflection | Conditional edges, query rewriting |
| `06_memory_agent.py` | Persistent memory | Thread-based checkpointing |

## LangGraph Core Concepts

### Nodes
Functions that read from state and return partial state updates:

```python
def my_node(state: MyState) -> dict:
    result = do_work(state["input"])
    return {"output": result}  # only return what changed
```

### State
A TypedDict that flows through the graph. Every node receives and returns parts of it:

```python
class MyState(TypedDict):
    messages: list
    result: str
```

### Edges
Connect nodes. Three types:
1. **Simple edge**: `graph.add_edge("node_a", "node_b")` — always goes A → B
2. **Conditional edge**: `graph.add_conditional_edges("node", router_fn)` — router decides next node
3. **Entry point**: `graph.set_entry_point("node")` — where execution starts

### Conditional Edges

```python
def router(state: MyState) -> Literal["path_a", "path_b", "end"]:
    if condition(state):
        return "path_a"
    return "path_b"

graph.add_conditional_edges("decider", router, {
    "path_a": "node_a",
    "path_b": "node_b",
    "end": END,
})
```

### ToolNode

`ToolNode` handles tool execution automatically — pass it your list of tools and add it as a node:

```python
from langgraph.prebuilt import ToolNode
tool_node = ToolNode([search, calculate])
graph.add_node("tools", tool_node)
```

### Checkpointing (Memory)

Use `MemorySaver` (in-memory) or `SqliteSaver` (persistent) for multi-turn conversations:

```python
from langgraph.checkpoint.memory import MemorySaver
memory = MemorySaver()
app = graph.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "user-123"}}
app.invoke({"messages": [msg]}, config=config)  # remembers history
```

## When to Use Each Pattern

| Scenario | Pattern | Example |
|----------|---------|---------|
| Single task, multiple tools | ReAct agent (01) | Customer support bot |
| Complex multi-step task | Supervisor + specialists (02) | Research → code → write pipeline |
| Dangerous/irreversible actions | Human-in-loop (03) | DB migrations, email sending |
| Independent sub-tasks | Parallel fan-out (04) | Multi-source research |
| Question answering over docs | RAG + reflection (05) | Knowledge base Q&A |
| Multi-turn conversations | Memory agent (06) | Personal assistant |

## Graph Visualization

```python
from IPython.display import Image
Image(app.get_graph().draw_mermaid_png())
```
