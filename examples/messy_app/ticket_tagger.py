"""Tags tickets by topic. Uses the async Groq SDK."""

import asyncio

from groq import APIError, AsyncGroq

groq_client = AsyncGroq(api_key="not-needed-for-the-demo")


async def tag_ticket(ticket):
    try:
        result = await groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "Reply with one topic word for this ticket: " + ticket["text"]}],
            temperature=0  # same ticket, same tag
        )
    except APIError:
        return "untagged"  # tagging is a nice-to-have, so carry on
    return result.choices[0].message.content


async def tag_all(tickets):
    return await asyncio.gather(*(tag_ticket(t) for t in tickets))
