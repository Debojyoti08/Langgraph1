from fastapi import FastAPI, HTTPException
import os
from pydantic import BaseModel
from typing import TypedDict, Annotated, List, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv

load_dotenv()
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

llm = ChatOllama(model="qwen3.5:2b")

class AgentState(MessagesState):
    next_agent: str
    
@tool
def search_web(query: str) -> str:
    """Search the web for information on given topic"""
    search = TavilySearchResults(max_results = 3)
    results = search.invoke(query)
    return str(results)

@tool
def write_summary(content: str) -> str:
    """Write a summary of given content"""
    summary = f"Summary of findings: \n\n {content[:500]}..."
    return summary

def research_agent(state: AgentState):
    """Researcher agent that searches for information"""
    
    messages = state["messages"]
    
    system_msg = SystemMessage(
        content="You are a research assistant. Use search_web tool to find information about user request."
    )
    
    researcher_llm = llm.bind_tools([search_web])
    response = researcher_llm.invoke([system_msg] + messages)
    
    return {"messages": [response], "next_agent": "writer"}

def writer_agent(state: AgentState):
    """Write agent that creates summaries"""
    
    messages = state["messages"]
    
    system_msg = SystemMessage(
        content="You are a technical writer. Review the conversation and create a clear, concise summary of the findings."
    )
    
    response = llm.invoke([system_msg] + messages)
    return {"messages": [response], "next_agent": "end"}

def execute_tools(state: AgentState):
    """Execute any pending tool calls"""
    tool_node = ToolNode([search_web, write_summary])
    return tool_node.invoke(state)  

def use_tools(state: AgentState) -> Literal["tools", "writer"]:
    """Check if the last message has tool calls"""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "writer"

workflow = StateGraph(MessagesState)

workflow.add_node("researcher", research_agent)
workflow.add_node("tools", execute_tools)      
workflow.add_node("writer", writer_agent)

workflow.set_entry_point("researcher")

# Conditional: if researcher made tool calls, run them first
workflow.add_conditional_edges(
    "researcher",
    use_tools,
    {"tools": "tools", "writer": "writer"}
)

workflow.add_edge("tools", "writer")          
workflow.add_edge("writer", END)

final_workflow = workflow.compile()

app = FastAPI()

class ChatRequest(BaseModel):
    message: str
    
class MessageItem(BaseModel):
    role: str
    content: str
    
class ChatResponse(BaseModel):
    messages: list[MessageItem]
    result: str | None
    
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the factorial agent and get back the full conversation
    along with the computed result.
    """
    try:
        input_messages = [HumanMessage(content=request.message)]
        output = final_workflow.invoke({"messages": input_messages})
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