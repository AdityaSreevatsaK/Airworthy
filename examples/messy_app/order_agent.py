"""Looks up orders with a LangChain agent."""

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from sample_data import ORDERS
from settings import OPENAI_API_KEY


@tool
def find_order(ticket_id: str) -> str:
    """Find the delivery note for a ticket."""
    return ORDERS.get(ticket_id, "No order found.")


llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=OPENAI_API_KEY,
    temperature=0,  # facts only
)
agent = create_agent(llm, tools=[find_order], system_prompt="You look up orders and explain delivery problems.")


def explain_delivery(ticket):
    try:
        result = agent.invoke({"messages": [("user", f"What happened to the order for {ticket['id']}?")]})
    except Exception:
        return "We are checking your order and will write again soon."
    return result["messages"][-1].content
