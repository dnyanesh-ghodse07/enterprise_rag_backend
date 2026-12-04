"""Greetings skip retrieval, so only whole-message greetings may match."""

import pytest

from app.core.query_intelligence.classifier import QueryType, classify_query


@pytest.mark.parametrize(
    "query",
    [
        "Highest revenue year?",
        "Hiring policy for contractors",
        "History of SLA changes",
        "Types of leave available",
        "Greatest risks in FY2024",
        "Hi, what is the travel limit?",
        "Hello, summarize the SLA",
        "Thanks, what about FY2023?",
        "Ok and what is the meal limit?",
        "Sure, explain the PR to PO lifecycle",
        "Good morning, who approves travel?",
        "Hey Rio, what is the refund policy?",
        "How are you handling GDPR requests?",
        "What's up with the SLA penalties?",
        "Thank you policy",
    ],
)
def test_questions_are_searched(query):
    assert classify_query(query).query_type != QueryType.CONVERSATIONAL


@pytest.mark.parametrize(
    "query",
    [
        "hi",
        "Hi!",
        "  hello  ",
        "Hey there!",
        "hi rio",
        "Hi Rio AI!",
        "hiii",
        "Good morning",
        "goodmorning",
        "Hello, good morning!",
        "Hi, how are you?",
        "thanks",
        "Thank you so much!",
        "Thanks a lot.",
        "thx",
        "ty",
        "ok thanks",
        "Ok, got it, thanks!",
        "Great, thank you",
        "bye",
        "Goodbye!",
        "See you later",
        "How are you?",
        "What's up?",
        "whats up",
        "What’s up?",
        "sure",
        "cool",
        "thanks 👍",
    ],
)
def test_greetings_skip_search(query):
    assert classify_query(query).query_type == QueryType.CONVERSATIONAL
