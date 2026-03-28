"""Gap-aware query expander for ARAG.

When the coverage scorer identifies uncovered sub-queries, the expander
generates targeted new search queries that focus *only* on the remaining
information gaps — instead of blindly rephrasing the entire original question.

This corresponds to research.md Module 4 (缺口感知扩展器):
    Q^{(t+1)} = g(q, U_t, E_t, H_t)

Design:
  - Uses LLM to generate 1-3 focused queries per uncovered sub-query.
  - Receives the original question, uncovered sub-queries, existing evidence
    summaries, and search history to avoid redundant queries.
  - Output is a flat list of query strings ready for injection into the
    agent's next-round prompt.
"""

import json
import logging
from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from arag.core.llm import LLMClient

logger = logging.getLogger(__name__)

EXPAND_PROMPT = """\
You are a retrieval query planner for a multi-hop question-answering system.

The system has decomposed a complex question into sub-queries and is searching
for evidence iteratively. Some sub-queries are still NOT covered by retrieved
evidence. Your job is to generate **new, targeted search queries** that will
help fill the remaining gaps.

## Context

Original question: {original_query}

### Uncovered sub-queries (still need evidence)
{uncovered_block}

### Evidence collected so far
{evidence_block}

### Previous searches already performed
{history_block}

## Rules

1. Generate 1-2 search queries **per uncovered sub-query**.
2. Each query must be short (≤15 words), specific, and directly searchable.
3. Do NOT repeat any previous search query (even rephrased).
4. Do NOT generate queries for sub-queries that are already covered.
5. If existing evidence partially answers a gap, refine the query to target
   the *remaining* missing piece only.
6. For bridge-type gaps (intermediate entities), prioritise finding the
   intermediate entity first before asking about its attributes.
7. Output ONLY a JSON array of objects, each with "subquery" (the uncovered
   sub-query text) and "queries" (list of 1-2 new search strings).

Example output:
[
  {{"subquery": "Who directed the film Inception?", "queries": ["Inception film director", "who directed Inception movie"]}},
  {{"subquery": "What year was that director born?", "queries": ["Christopher Nolan birth year"]}}
]

Now generate targeted queries for the uncovered sub-queries above.
"""


class GapAwareExpander:
    """Generate targeted search queries for uncovered sub-queries.

    Usage::

        expander = GapAwareExpander(llm_client)
        result = expander.expand(
            original_query="...",
            uncovered_subqueries=["sq1", "sq2"],
            evidence_summaries=["sent1", "sent2"],
            search_history=["prev query 1", "prev query 2"],
        )
        # result -> {"queries": [...], "cost": 0.001, "expansion_map": {...}}
    """

    def __init__(self, llm_client: "LLMClient"):
        self.llm = llm_client
        self._cache: Dict[str, List[str]] = {}

    def expand(
        self,
        original_query: str,
        uncovered_subqueries: List[str],
        evidence_summaries: List[str] | None = None,
        search_history: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Generate targeted queries for the uncovered sub-queries.

        Returns:
            {
                "queries": List[str],          # flat list of new queries
                "expansion_map": Dict[str, List[str]],  # subquery -> queries
                "cost": float,
            }
        """
        if not uncovered_subqueries:
            return {"queries": [], "expansion_map": {}, "cost": 0.0}

        cache_key = f"{original_query}|||{'|||'.join(sorted(uncovered_subqueries))}"
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return {"queries": cached, "expansion_map": {}, "cost": 0.0}

        uncovered_block = "\n".join(
            f"  - {sq}" for sq in uncovered_subqueries
        )
        evidence_block = (
            "\n".join(f"  - {s}" for s in (evidence_summaries or [])[:10])
            or "  (none yet)"
        )
        history_block = (
            "\n".join(f"  - {h}" for h in (search_history or [])[-10:])
            or "  (none yet)"
        )

        prompt = EXPAND_PROMPT.format(
            original_query=original_query,
            uncovered_block=uncovered_block,
            evidence_block=evidence_block,
            history_block=history_block,
        )

        messages = [{"role": "user", "content": prompt}]
        cost = 0.0

        try:
            response = self.llm.chat(messages=messages, tools=None, temperature=0.0)
            cost = response.get("cost", 0.0)
            raw = response["message"].get("content", "").strip()
            parsed = self._parse_response(raw)

            all_queries: List[str] = []
            expansion_map: Dict[str, List[str]] = {}
            for item in parsed:
                sq = item.get("subquery", "")
                qs = item.get("queries", [])
                expansion_map[sq] = qs
                all_queries.extend(qs)

            self._cache[cache_key] = all_queries
            return {"queries": all_queries, "expansion_map": expansion_map, "cost": cost}

        except Exception as e:
            logger.warning("GapAwareExpander failed: %s — falling back to passthrough.", e)
            fallback = list(uncovered_subqueries)
            return {"queries": fallback, "expansion_map": {}, "cost": cost}

    @staticmethod
    def _parse_response(raw: str) -> List[Dict[str, Any]]:
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
        text = text.strip()

        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass

        import re
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass

        return []
