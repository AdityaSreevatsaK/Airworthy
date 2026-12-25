"""A small assistant with the safeguards in place. Invented for this example."""

import logging

import groq
import openai
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

import prompts
import settings

logger = logging.getLogger(__name__)
FALLBACK = "Sorry, I cannot answer right now. Please try again later."


def make_client():
    return openai.OpenAI(api_key=settings.key("OPENAI_API_KEY"), timeout=settings.TIMEOUT_SECONDS)


def answer(question, client=None):
    client = client or make_client()
    try:
        response = client.chat.completions.create(
            model=settings.CHAT_MODEL,
            messages=[{"role": "system", "content": prompts.ANSWER}, {"role": "user", "content": question}],
            max_completion_tokens=settings.MAX_ANSWER_TOKENS,
        )
    except openai.APIError as error:
        logger.error("answer failed: %s", type(error).__name__)
        return FALLBACK
    logger.info("answer model=%s tokens=%s", response.model, response.usage.total_tokens)
    return response.choices[0].message.content


async def classify(question):
    client = groq.AsyncGroq(api_key=settings.key("GROQ_API_KEY"))
    try:
        response = await client.with_options(timeout=settings.TIMEOUT_SECONDS).chat.completions.create(
            model=settings.FAST_MODEL,
            messages=[{"role": "system", "content": prompts.CLASSIFY}, {"role": "user", "content": question}],
            max_completion_tokens=5,
        )
    except groq.APIError as error:
        logger.error("classify failed: %s", type(error).__name__)
        return "other"
    logger.info("classify tokens=%s", response.usage.total_tokens)
    return response.choices[0].message.content


def ask_agent(question, tools):
    llm = ChatOpenAI(
        model=settings.CHAT_MODEL,
        api_key=settings.key("OPENAI_API_KEY"),
        timeout=settings.TIMEOUT_SECONDS,
        max_tokens=settings.MAX_ANSWER_TOKENS,
    )
    agent = create_agent(llm, tools=tools, system_prompt=prompts.AGENT)
    try:
        result = agent.invoke(
            {"messages": [("user", question)]},
            config={"recursion_limit": settings.AGENT_STEPS},
        )
    except Exception as error:
        logger.error("agent failed: %s", type(error).__name__)
        return FALLBACK
    logger.info("agent finished in %s messages", len(result["messages"]))
    return result["messages"][-1].content
