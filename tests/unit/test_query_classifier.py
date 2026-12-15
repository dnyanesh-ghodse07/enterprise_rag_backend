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


@pytest.mark.parametrize(
    "query",
    [
        "What documents do I have?",
        "what files do we have",
        "How many documents do I have?",
        "How many files are there?",
        "Which files are available?",
        "What documents have I uploaded?",
        "What documents did I upload?",
        "What documents are in my knowledge base?",
        "List documents",
        "List all my documents",
        "Show me my files",
        "Can you list all of the documents, please?",
        "Show uploaded documents",
        "available documents",
        "Do I have any documents?",
        "Do we have any files uploaded?",
        "What are my documents?",
        "Give me a list of my documents",
        "Can you give me a list of all the files?",
        "Tell me what documents I have",
        "Tell me how many files we have uploaded",
        "Show me documents I uploaded",
        "List the files I have uploaded",
        "Hi, what documents do I have?",
        "Hey Rio, list my documents",
    ],
)
def test_document_list_questions_use_the_database(query):
    assert classify_query(query).query_type == QueryType.META


@pytest.mark.parametrize(
    "query",
    [
        "What documents do I need for a visa?",
        "What documents do I have to submit for a visa?",
        "Which documents are required for onboarding?",
        "Which files are available to contractors?",
        "List documents that mention GDPR",
        "How many pages do contracts need?",
        "How long are uploaded files kept?",
        "Do I have any documents about travel?",
        "Do I have to sign any documents?",
        "What are the documents required for a visa?",
        "Give me a list of documents that mention GDPR",
        "Tell me what documents I have to submit",
        "Show me documents I uploaded about travel",
        "Hi, what documents do I need for a visa?",
    ],
)
def test_questions_about_document_content_are_searched(query):
    assert classify_query(query).query_type not in (
        QueryType.META,
        QueryType.CONVERSATIONAL,
    )
