"""Anchored sub-query decomposer for ARAG.

Performs a one-shot decomposition of the original question into 2–5 stable
sub-queries. These sub-queries act as a fixed "reference frame" for the
entire retrieval process — similar to FAIR-RAG's checklist / required findings,
but embedded directly into the A-RAG agent context.

Design principles:
  - Called exactly once at the start of `agent.run()`.
  - Output is stored in `AgentContext.original_subqueries` and never modified.
  - Each sub-query should be independently searchable (keyword- or
    embedding-friendly).
  - The decomposition is "anchored": it captures the essential information
    needs of the original question so that later coverage tracking and
    gap-driven expansion have a stable baseline to compare against.
"""

import json
import logging
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from arag.core.llm import LLMClient

logger = logging.getLogger(__name__)

# ── Prompt template ──────────────────────────────────────────────────────

DECOMPOSE_PROMPT = """\
You are a question analysis assistant.  Given a user question, decompose it
into 2–5 **independent sub-queries** that together cover all the information
needed to fully answer the original question.

Rules:
1. Each sub-query must be a self-contained, searchable question or information need.
2. Sub-queries should be non-overlapping — avoid redundancy.
3. Preserve entity names, dates, and technical terms verbatim from the original question.
4. For simple factoid questions, 2 sub-queries are usually sufficient.
5. For complex / multi-hop questions, use 3–5 sub-queries.
6. Output ONLY a JSON array of strings — no extra text.

Example
-------
Original question: "What was the GDP of the country where the 2024 Olympics were held?"

Output:
["Which country hosted the 2024 Olympics?", "What was the GDP of that country?"]

Now decompose the following question:

"{question}"
"""


class SubqueryDecomposer:
    """One-shot anchored sub-query decomposer.

    Usage::

        decomposer = SubqueryDecomposer(llm_client)
        subqueries, cost = decomposer.decompose("What is ...")
    """

    def __init__(self, llm_client: "LLMClient"):
        self.llm = llm_client

    # ── public API ───────────────────────────────────────────────────────

    def decompose(self, question: str) -> tuple[List[str], float]:
        """Decompose *question* into 2–5 anchored sub-queries.

        Returns:
            (subqueries, cost)  where *subqueries* is a list[str] and
            *cost* is the API cost in USD.
        """
        prompt = DECOMPOSE_PROMPT.format(question=question)

        messages = [{"role": "user", "content": prompt}]

        try:
            response = self.llm.chat(
                messages=messages,
                tools=None,          # no function-calling needed
                temperature=0.0,     # deterministic decomposition
            )
            cost = response["cost"]
            raw_content = response["message"].get("content", "").strip()

            subqueries = self._parse_subqueries(raw_content)

            # Guard-rails: clamp to [2, 5]
            if len(subqueries) < 2:
                logger.warning(
                    "Decomposer returned %d sub-queries (< 2), falling back "
                    "to original question as single sub-query.",
                    len(subqueries),
                )
                subqueries = [question]
            elif len(subqueries) > 5:
                logger.warning(
                    "Decomposer returned %d sub-queries (> 5), truncating to 5.",
                    len(subqueries),
                )
                subqueries = subqueries[:5]

            return subqueries, cost

        except Exception as e:
            logger.error("Sub-query decomposition failed: %s", e)
            # Graceful degradation: treat the whole question as a single sub-query
            return [question], 0.0

    # ── internal helpers ─────────────────────────────────────────────────

    @staticmethod
    def _parse_subqueries(raw: str) -> List[str]:
        """Best-effort extraction of a JSON string-array from LLM output."""
        # Strip markdown code fences if present
        text = raw.strip()
        if text.startswith("```"):
            # Remove opening fence (```json or ```)
            text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
        text = text.strip()

        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass

        # Fallback: try to find a JSON array anywhere in the text
        import re
        match = re.search(r'\[.*?\]', text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            except json.JSONDecodeError:
                pass

        # Last resort: split by newlines and treat numbered items as sub-queries
        lines = [
            re.sub(r'^\d+[\.\)]\s*', '', line).strip()
            for line in text.splitlines()
            if line.strip()
        ]
        return [l for l in lines if l]
