from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import START, END, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages
from langchain_core.tools import BaseTool
from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage
import os
from dotenv import load_dotenv

load_dotenv()

os.environ['LANGSMITH_API_KEY'] = os.getenv('LANGSMITH_API_KEY')
os.environ['GROQ_API_KEY'] = os.getenv('GROQ_API_KEY')
os.environ["LANGSMITH_TRACING"] = "true"
os.environ['LANGCHAIN_TRACING_V2'] = os.getenv('LANGCHAIN_TRACING_V2')  # this is a string 'true', LangChain will parse it correctly

from langsmith import Client
client = Client()

from langchain_groq import ChatGroq

llm = init_chat_model(model="llama-3.1-8b-instant", model_provider="groq")

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def make_tool_graph():
    from langchain_core.tools import tool

    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers together."""
        return a + b

    tools = [add]
    llm_with_tool = llm.bind_tools(tools)

    def call_llm_model(state: State):
        return {"messages": [llm_with_tool.invoke(state["messages"])]}

    builder = StateGraph(State)
    builder.add_node("tool_calling_llm", call_llm_model)
    builder.add_node("tools", ToolNode(tools))

    # START -> tool_calling_llm
    builder.add_edge(START, "tool_calling_llm")

    # Conditional: tool_calling_llm -> tools
    builder.add_conditional_edges("tool_calling_llm", tools_condition)

    # Tools node: forward to END and backward to tool_calling_llm
    builder.add_edge("tools", END)               # forward arrow
    builder.add_edge("tools", "tool_calling_llm")  # backward loop

    return builder.compile()

# The final graph
tool_agent = make_tool_graph()
