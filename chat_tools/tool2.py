from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage, HumanMessage

# ── 1. Define the tool (same as notebook) ────────────────────────────────────
@tool
def factorial(a: int) -> int:
    """Calculate factorial of a

    Args:
        a: int
    """
    fact = 1
    i = a
    while i > 0:
        fact *= i
        i -= 1
    return fact


# ── 2. Set up LLM + tools (same as notebook) ─────────────────────────────────
tools = [factorial]
llm = ChatOllama(model="qwen3.5:2b")
llm_with_tools = llm.bind_tools(tools)

sys_msg = SystemMessage(content="You are a helpful assistant in calculating factorial of given number")


# ── 3. Define the graph node (same as notebook) ───────────────────────────────
def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}


# ── 4. Build the LangGraph graph (same as notebook) ──────────────────────────
builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_edge("assistant", "tools")

graph = builder.compile()


# ── 5. FastAPI app ────────────────────────────────────────────────────────────
app = FastAPI(
    title="Factorial Agent API",
    description="A LangGraph-powered agent that calculates factorials via chat.",
    version="1.0.0",
)


# ── 6. Request/Response models (Pydantic) ─────────────────────────────────────
class ChatRequest(BaseModel):
    message: str  # e.g. "Calculate factorial of 5"

class MessageItem(BaseModel):
    role: str      # "human", "ai", or "tool"
    content: str

class ChatResponse(BaseModel):
    messages: list[MessageItem]
    result: str | None  # The final tool output, if any


# ── 7. The endpoint ───────────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the factorial agent and get back the full conversation
    along with the computed result.
    """
    try:
        input_messages = [HumanMessage(content=request.message)]
        output = graph.invoke({"messages": input_messages})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Parse the message objects into a serializable format
    formatted = []
    result = None

    for m in output["messages"]:
        role = m.__class__.__name__.replace("Message", "").lower()  # HumanMessage → human
        content = m.content if isinstance(m.content, str) else str(m.content)
        formatted.append(MessageItem(role=role, content=content))

        # The tool message holds the actual computed value
        if role == "tool":
            result = content

    return ChatResponse(messages=formatted, result=result)


# ── 8. Health check ───────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}