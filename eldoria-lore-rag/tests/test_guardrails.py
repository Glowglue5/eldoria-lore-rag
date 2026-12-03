import pytest
from src.engine import LoreRAGEngine

@pytest.fixture(scope="module")
def rag():
    return LoreRAGEngine()

@pytest.mark.parametrize("question,expected_grounded", [
    ("What are the races?", True),
    ("What are the currencies in the realm?", True),
    ("What is the Law of Resonance?", True),
    ("What does the Iron Vanguard do?", True),
    ("What is the biggest foe of the Ironhide Orcs?", True),
    ("What is the currency in the Eldoria?", True),
    ("What is the currency on Mars?", False),
    ("How do I bake a chocolate cake?", False),
])
def test_guardrails(rag, question, expected_grounded):
    result = rag.ask(question)
    assert result["grounded"] is expected_grounded



