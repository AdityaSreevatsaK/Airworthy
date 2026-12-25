"""Runs the sample support helper from start to finish."""

import asyncio

from daily_summary import summarise
from order_agent import explain_delivery
from reply_writer import draft_reply
from sample_data import TICKETS
from ticket_tagger import tag_all


def main():
    tags = asyncio.run(tag_all(TICKETS))
    for ticket, tag in zip(TICKETS, tags):
        print(f"{ticket['id']} [{tag}]")
        print("  reply:   ", draft_reply(ticket))
        print("  delivery:", explain_delivery(ticket))
    print("Summary:", summarise(TICKETS))


if __name__ == "__main__":
    main()
