from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import MessagesState, StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import HumanMessage, SystemMessage

@tool
def multiply(a: int, b: int) -> int:
    """Multiply a and b.
 
    Args:
        a: first int
        b: second int
    """
    return a * b

@tool
def add(a: int, b: int) -> int:
    """Adds a and b.
 
    Args:
        a: first int
        b: second int
    """
    return a + b

@tool
def divide(a: int, b: int) -> float:
    """Divide a and b.
 
    Args:
        a: first int
        b: second int
    """
    return a / b

tools = [add, multiply, divide]
llm = ChatOllama(model="qwen3.5:2b")
llm_with_tools = llm.bind_tools(tools)

sys_msg = SystemMessage("You are a helpful assistant tasked with performing arithmetic on a set of inputs.")

def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

builder = StateGraph(MessagesState)

# Define nodes: these do the work
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

# Define edges: these determine how the control flow moves
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
    # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
    tools_condition,
)
builder.add_edge("tools", "assistant")
graph = builder.compile()

#-------------------Request / Response models------------------
class ChatRequest(BaseModel):
    message: str  # e.g. "Calculate factorial of 5"

class MessageItem(BaseModel):
    role: str      # "human", "ai", or "tool"
    content: str

class ChatResponse(BaseModel):
    messages: list[MessageItem]
    result: str | None
    
app = FastAPI()

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the agent and get back the full conversation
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