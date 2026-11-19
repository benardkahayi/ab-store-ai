"""Decide when a customer message needs human support.

Deterministic keyword rules (English and Kiswahili), checked in priority
order. The assistant has no verified payment or order data, so these topics
always get a human-support flag even when the AI answers.

Keep patterns specific: a false positive only shows the human-support option,
but too many make the flag meaningless. Add phrases as real conversations
show what customers actually write.
"""

import re

# Order matters: the first matching reason is returned.
ESCALATION_RULES: list[tuple[str, list[str]]] = [
    ("human_requested", [
        r"\b(talk|speak|chat) (to|with) (a |an )?(human|person|agent|someone|staff)\b",
        r"\b(human (support|agent|being)|real person|customer (service|care) agent)\b",
        r"\bmhudumu\b",
        r"\b(kuongea|kuzungumza|niongee|nizungumze) na mtu\b",
        r"\bmtu halisi\b",
    ]),
    ("refund", [
        r"\brefund",
        r"\bmoney back\b",
        r"\b(return|get back) my money\b",
        r"\bkurudishiwa (pesa|fedha|hela)\b",
        r"\bnirudishiwe\b",
        r"\b(rudisha|nirudishie) (pesa|fedha|hela)\b",
    ]),
    ("payment", [
        r"\bi (have )?(already )?paid\b",
        r"\bpayment\b",
        r"\b(sent|transferred) (the )?money\b",
        r"\bnimelipa\b",
        r"\bnimetuma (pesa|fedha|hela)\b",
        r"\bmalipo\b",
    ]),
    ("complaint", [
        r"\bcomplain",
        r"\b(damaged|broken|defective|wrong (item|product|order)|missing (item|items|goods|parts))\b",
        r"\b(scam|fraud|cheated)\b",
        r"\bmalalamiko\b",
        r"\bnalalamika\b",
        r"\b(imeharibika|zimeharibika|mbovu|imevunjika)\b",
        r"\b(nimetapeliwa|utapeli)\b",
        r"\bbidhaa (isiyo sahihi|tofauti)\b",
    ]),
    ("order_status", [
        r"\bwhere is my (order|package|parcel|shipment|goods|cargo)\b",
        r"\btrack (my|the|our) (order|package|parcel|shipment|cargo|goods)\b",
        r"\btracking (number|code|id|information|details)\b",
        r"\border status\b",
        r"\b(has|have) not (arrived|been delivered)\b",
        r"\b(hasn't|haven't) (arrived|been delivered)\b",
        r"\b(mzigo|oda|bidhaa|mizigo) (yangu|wangu|zangu) (iko|uko|ziko|ipo|upo|zipo) wapi\b",
        r"\b(haujafika|haijafika|hazijafika|bado haujafika)\b",
        r"\boda yangu\b",
    ]),
]

_COMPILED_RULES = [
    (reason, [re.compile(pattern, re.IGNORECASE) for pattern in patterns])
    for reason, patterns in ESCALATION_RULES
]


def detect_handoff_reason(message: str) -> str | None:
    """Return the escalation reason for a customer message, or None."""
    text = " ".join(str(message).split())
    for reason, patterns in _COMPILED_RULES:
        if any(pattern.search(text) for pattern in patterns):
            return reason
    return None
