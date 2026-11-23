"""
LLM-as-Judge evaluator for answer quality.

Uses a separate LLM to evaluate the quality of generated answers.
This is the industry standard for evaluating AI output quality.

METRICS:
  Correctness:   Are the facts in the answer correct?
  Completeness:  Does the answer cover all key points?
  Faithfulness:  Is the answer grounded in the sources?
  Relevance:     Does the answer address the question?
  
Each metric is scored 1-5:
  1 = Very poor
  2 = Poor
  3 = Acceptable
  4 = Good
  5 = Excellent
"""

import json
import logging
from dataclasses import dataclass

from openai import AsyncOpenAI

from app.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Result from the LLM judge evaluation."""
    correctness: float       # 1-5
    completeness: float      # 1-5
    faithfulness: float      # 1-5
    relevance: float         # 1-5
    overall_score: float     # Average of all metrics
    explanation: str         # Judge's reasoning
    has_hallucination: bool  # Any unsupported claims?
    key_facts_found: list[str]   # Which key facts were present
    key_facts_missing: list[str] # Which key facts were missing


JUDGE_SYSTEM_PROMPT = """You are an expert evaluator for AI-generated answers.

Your job is to evaluate the quality of an AI assistant's answer by comparing it against a known correct answer and the source documents.

EVALUATION CRITERIA:
1. Correctness (1-5): Are the facts accurate? Any wrong numbers, names, or dates?
2. Completeness (1-5): Does it cover all key points from the expected answer?
3. Faithfulness (1-5): Is every claim supported by the provided sources? No hallucination?
4. Relevance (1-5): Does it actually answer the question asked?

SCORING GUIDE:
  5 = Excellent, professional quality
  4 = Good, minor issues
  3 = Acceptable, some gaps
  2 = Poor, significant issues
  1 = Very poor, mostly wrong or off-topic

You MUST respond with valid JSON matching this schema:
{
  "correctness": <1-5>,
  "completeness": <1-5>,
  "faithfulness": <1-5>,
  "relevance": <1-5>,
  "explanation": "<brief explanation of scores>",
  "has_hallucination": <true/false>,
  "key_facts_found": ["<fact1>", "<fact2>"],
  "key_facts_missing": ["<fact3>"]
}"""


class LLMJudge:
    """
    LLM-as-Judge for evaluating answer quality.
    
    USAGE:
        judge = LLMJudge()
        result = await judge.evaluate(
            question="What was Q4 revenue?",
            generated_answer="Revenue was $50M...",
            expected_answer="Q4 revenue was $50 million.",
            key_facts=["$50 million", "Q4"],
            sources=["Q4 Report page 7: Revenue reached $50M..."],
        )
    """
    
    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = model
    
    async def evaluate(
        self,
        question: str,
        generated_answer: str,
        expected_answer: str,
        key_facts: list[str],
        sources: list[str] | None = None,
    ) -> EvaluationResult:
        """
        Evaluate a generated answer against the expected answer.
        
        Calls the LLM judge and parses the structured response.
        """
        source_text = "\n".join(sources) if sources else "No sources provided"
        
        user_prompt = f"""Evaluate the following AI-generated answer:

                    QUESTION: {question}

                    EXPECTED ANSWER: {expected_answer}

                    KEY FACTS THAT SHOULD BE PRESENT: {json.dumps(key_facts)}

                    SOURCE DOCUMENTS:
                    {source_text}

                    AI'S ANSWER:
                    {generated_answer}

                    Evaluate and return JSON."""
        
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=500,
            )
            
            result = json.loads(response.choices[0].message.content)
            
            return EvaluationResult(
                correctness=float(result.get("correctness", 0)),
                completeness=float(result.get("completeness", 0)),
                faithfulness=float(result.get("faithfulness", 0)),
                relevance=float(result.get("relevance", 0)),
                overall_score=(
                    result.get("correctness", 0) +
                    result.get("completeness", 0) +
                    result.get("faithfulness", 0) +
                    result.get("relevance", 0)
                ) / 4,
                explanation=result.get("explanation", ""),
                has_hallucination=result.get("has_hallucination", False),
                key_facts_found=result.get("key_facts_found", []),
                key_facts_missing=result.get("key_facts_missing", []),
            )
        
        except Exception as e:
            logger.error(f"Judge evaluation failed: {e}")
            return EvaluationResult(
                correctness=0, completeness=0, faithfulness=0, relevance=0,
                overall_score=0, explanation=f"Evaluation failed: {str(e)}",
                has_hallucination=False, key_facts_found=[], key_facts_missing=key_facts,
            )
    
    async def evaluate_batch(
        self,
        test_cases: list[dict],
        generated_answers: list[str],
    ) -> list[EvaluationResult]:
        """Evaluate a batch of answers against the golden test set."""
        import asyncio
        
        tasks = [
            self.evaluate(
                question=tc["question"],
                generated_answer=answer,
                expected_answer=tc["expected_answer"],
                key_facts=tc.get("key_facts", []),
            )
            for tc, answer in zip(test_cases, generated_answers)
        ]
        
        return await asyncio.gather(*tasks)
