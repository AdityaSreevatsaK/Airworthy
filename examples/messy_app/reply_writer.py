"""Drafts a reply to a customer. Uses the OpenAI SDK directly."""

from openai import OpenAI

from settings import OPENAI_API_KEY, SHOP_NAME

client = OpenAI(api_key=OPENAI_API_KEY)  # one client for the whole app


def draft_reply(ticket):
    # The tone matters here: the shop likes short, friendly answers.
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": f"You are a friendly support agent for {SHOP_NAME}. Keep it short."},
            {
                "role": "user",
                "content": f"Customer {ticket['customer_name']} ({ticket['email']}) wrote: {ticket['text']}",
            },
        ],
        temperature=0.4,  # a little variety, not too much
    )
    return response.choices[0].message.content
