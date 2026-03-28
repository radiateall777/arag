"""Bridge query generator for ARAG.

When a sub-query is classified as a *bridge gap* (i.e. the missing piece is an
intermediate entity / relation rather than the final answer attribute), the
standard gap-aware expansion may still produce queries that aim at the end-point
attribute.  The bridge query generator instead produces queries that focus on
**finding the intermediate entity first** — "先补桥，再问终点".

This corresponds to research.md RP2-Module 2 (桥接查询生成器).

Design:
  - Uses LLM with few-shot examples to generate bridge-oriented queries.
  - Receives the bridge gap sub-query, the original question, and existing
    evidence so that it can anchor queries around known entities.
  - Outputs 2-3 short, entity-focused queries suitable for keyword_search
    and semantic_search.
"""

import json
import logging
from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from arag.core.llm import LLMClient

logger = logging.getLogger(__name__)

BRIDGE_QUERY_PROMPT = """\
You are a bridge-entity retrieval specialist for a multi-hop QA system.

The system has identified a "bridge gap": an intermediate piece of information
is missing, preventing it from answering the original question.  Your job is to
generate **short, entity-focused search queries** that will help locate the
intermediate (bridge) entity or relation — NOT the final answer.

## Context

Original question: {original_query}
Bridge gap sub-query: {bridge_gap}

### Evidence collected so far
{evidence_block}

## Few-shot examples

Example 1
  Original: "Where was the author of Jacob born?"
  Bridge gap: "Who is the author of Jacob?"
  Good queries: ["author of Jacob novel", "Jacob written by", "who wrote Jacob book"]

Example 2
  Original: "What year did the company that acquired Instagram end its free tier?"
  Bridge gap: "Which company acquired Instagram?"
  Good queries: ["Instagram acquisition company", "who bought Instagram", "Instagram acquired by"]

Example 3
  Original: "What is the population of the country where the 2024 Olympics were held?"
  Bridge gap: "Which country hosted the 2024 Olympics?"
  Good queries: ["2024 Olympics host country", "2024 Olympic Games location"]

## Rules

1. Generate 2-3 short queries (≤10 words each).
2. Focus on finding the **bridge entity** (person, organisation, place, etc.),
   NOT the final attribute (birth year, population, etc.).
3. Use entity names and aliases from the evidence when available.
4. Vary query style: include at least one keyword-style and one natural-language
   query to maximise recall across both search tools.
5. Output ONLY a JSON array of strings — no extra text.
"""


class BridgeQueryGenerator:
    """Generate bridge-entity-focused queries for bridge gap sub-queries.

    Usage::

        gen = BridgeQueryGenerator(llm_client)
        result = gen.generate(
            bridge_gap="Who is the author of Jacob?",
            original_query="Where was the author of Jacob born?",
            evidence_summaries=["Jacob is a 1987 novel published by ..."],
        )
        # result -> {"queries": ["author of Jacob novel", ...], "cost": 0.0005}
    """

    def __init__(self, llm_client: "LLMClient"):
        self.llm = llm_client
        self._cache: Dict[str, List[str]] = {}

    def generate(
        self,
        bridge_gap: str,
        original_query: str,
        evidence_summaries: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Generate bridge-focused queries.

        Returns:
            {"queries": List[str], "cost": float}
        """
        cache_key = f"{original_query}|||{bridge_gap}"
        if cache_key in self._cache:
            return {"queries": self._cache[cache_key], "cost": 0.0}

        evidence_block = (
            "\n".join(f"  - {s}" for s in (evidence_summaries or [])[:8])
            or "  (none yet)"
        )

        prompt = BRIDGE_QUERY_PROMPT.format(
            original_query=original_query,
            bridge_gap=bridge_gap,
            evidence_block=evidence_block,
        )

        messages = [{"role": "user", "content": prompt}]
        cost = 0.0

        try:
            response = self.llm.chat(messages=messages, tools=None, temperature=0.0)
            cost = response.get("cost", 0.0)
            raw = response["message"].get("content", "").strip()
            queries = self._parse_response(raw)

            if not queries:
                queries = [bridge_gap]

            self._cache[cache_key] = queries
            return {"queries": queries, "cost": cost}

        except Exception as e:
            logger.warning("BridgeQueryGenerator failed: %s — falling back.", e)
            return {"queries": [bridge_gap], "cost": cost}

    @staticmethod
    def _parse_response(raw: str) -> List[str]:
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
        text = text.strip()

        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(q).strip() for q in parsed if str(q).strip()]
        except json.JSONDecodeError:
            pass

        import re
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, list):
                    return [str(q).strip() for q in parsed if str(q).strip()]
            except json.JSONDecodeError:
                pass

        return []
