"""Writes the end-of-day summary with a LangChain chain on Groq."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

prompt = ChatPromptTemplate.from_messages([
    ("system", "Summarise these support tickets for the shop manager in two lines."),
    ("user", "{tickets}"),
])

summary_model = ChatGroq(model="llama-3.3-70b-versatile", api_key="not-needed-for-the-demo")
chain = prompt | summary_model | StrOutputParser()


def summarise(tickets):
    try:
        return chain.invoke({"tickets": "\n".join(t["text"] for t in tickets)})
    except Exception:
        return "No summary today."
