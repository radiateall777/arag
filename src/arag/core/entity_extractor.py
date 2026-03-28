"""Bridge entity extractor and sub-query resolver for ARAG.

After chunks are read and evidence is deposited, this module uses a lightweight
LLM call to extract discovered bridge entities from the evidence (e.g.
"publisher" -> "Acornsoft").  It also provides a resolver that replaces
pronoun / deictic references in sub-queries with the concrete entity names
so that downstream query generators produce more targeted searches.
"""

import json
import logging
from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from arag.core.llm import LLMClient

logger = logging.getLogger(__name__)

# ── Prompts ───────────────────────────────────────────────────────────────

EXTRACT_PROMPT = """\
You are an entity extraction specialist for a multi-hop QA system.

Given the original question and its sub-queries, identify any **bridge entities**
that have been discovered in the collected evidence.  A bridge entity is an
intermediate entity (person, organisation, place, work, etc.) that connects
two hops of the question.

## Context

Original question: {original_query}

Sub-queries:
{subquery_block}

### Evidence collected so far
{evidence_block}

## Rules

1. For each sub-query that asks about an intermediate entity, check if the
   evidence already reveals the answer.  If so, output it.
2. Output ONLY a JSON object mapping a short role label to the entity name.
   The role label should describe WHAT the entity is (e.g. "publisher",
   "author", "director", "country").
3. If no bridge entities are found, output an empty JSON object: {{}}.
4. Do NOT include the final answer attribute (year, population, etc.) — only
   intermediate entities.
5. Do NOT include markdown formatting or backticks around the JSON.

## Examples

Example 1
  Question: "What year did the publisher of Labyrinth end?"
  Sub-queries: ["Who is the publisher of Labyrinth?", "What year did that publisher end?"]
  Evidence: ["labyrinth is a video game published in 1984 by acornsoft for the bbc micro"]
  Output: {{"publisher": "Acornsoft"}}

Example 2
  Question: "Where was the director of Inception born?"
  Sub-queries: ["Who directed Inception?", "Where was that director born?"]
  Evidence: ["inception is a 2010 film written and directed by christopher nolan"]
  Output: {{"director": "Christopher Nolan"}}

Example 3
  Question: "What is the capital of France?"
  Sub-queries: ["What is the capital of France?"]
  Evidence: []
  Output: {{}}

Now extract bridge entities from the evidence above.
"""

RESOLVE_PROMPT = """\
You are a coreference resolution specialist.

Given a sub-query that contains pronoun or deictic references (like "that \
publisher", "the author", "that country"), replace them with the actual \
entity name provided below.

Sub-query: {subquery_text}
Discovered entities: {entities_json}
Original question: {original_query}

Rules:
1. Replace ONLY references that clearly correspond to a discovered entity.
2. Keep the rest of the sub-query unchanged.
3. Output ONLY the resolved sub-query text — no extra explanation.
4. If no replacement is needed, output the original sub-query unchanged.
"""


class BridgeEntityExtractor:
    """Extract bridge entities from evidence and resolve sub-query references.

    Usage::

        extractor = BridgeEntityExtractor(llm_client)
        result = extractor.extract(
            original_query="What year did the publisher of Labyrinth end?",
            subqueries=["Who is the publisher of Labyrinth?", ...],
            evidence_sentences=["labyrinth is a video game published by acornsoft ..."],
        )
        # result -> {"entities": {"publisher": "Acornsoft"}, "cost": 0.0003}
    """

    def __init__(self, llm_client: "LLMClient"):
        self.llm = llm_client
        self._extract_cache: Dict[str, Dict[str, str]] = {}

    def extract(
        self,
        original_query: str,
        subqueries: List[str],
        evidence_sentences: List[str],
    ) -> Dict[str, Any]:
        """Extract bridge entities from collected evidence.

        Returns:
            {"entities": Dict[str, str], "cost": float}
        """
        if not evidence_sentences:
            return {"entities": {}, "cost": 0.0}

        cache_key = f"{original_query}|||{'|||'.join(evidence_sentences[-10:])}"
        if cache_key in self._extract_cache:
            return {"entities": self._extract_cache[cache_key], "cost": 0.0}

        subquery_block = "\n".join(
            f"  {i+1}. {sq}" for i, sq in enumerate(subqueries)
        )
        evidence_block = (
            "\n".join(f"  - {s}" for s in evidence_sentences[-15:])
            or "  (none yet)"
        )

        prompt = EXTRACT_PROMPT.format(
            original_query=original_query,
            subquery_block=subquery_block,
            evidence_block=evidence_block,
        )

        messages = [{"role": "user", "content": prompt}]
        cost = 0.0

        try:
            response = self.llm.chat(messages=messages, tools=None, temperature=0.0)
            cost = response.get("cost", 0.0)
            raw = response["message"].get("content", "").strip()
            entities = self._parse_entities(raw)
            self._extract_cache[cache_key] = entities
            return {"entities": entities, "cost": cost}
        except Exception as e:
            logger.warning("BridgeEntityExtractor.extract failed: %s", e)
            return {"entities": {}, "cost": cost}

    def resolve(
        self,
        subquery_text: str,
        discovered_entities: Dict[str, str],
        original_query: str,
    ) -> Dict[str, Any]:
        """Resolve pronoun/deictic references in a sub-query using discovered entities.

        Returns:
            {"resolved": str, "cost": float}
        """
        if not discovered_entities:
            return {"resolved": subquery_text, "cost": 0.0}

        entities_json = json.dumps(discovered_entities, ensure_ascii=False)

        prompt = RESOLVE_PROMPT.format(
            subquery_text=subquery_text,
            entities_json=entities_json,
            original_query=original_query,
        )

        messages = [{"role": "user", "content": prompt}]
        cost = 0.0

        try:
            response = self.llm.chat(messages=messages, tools=None, temperature=0.0)
            cost = response.get("cost", 0.0)
            resolved = response["message"].get("content", "").strip()
            if not resolved:
                resolved = subquery_text
            return {"resolved": resolved, "cost": cost}
        except Exception as e:
            logger.warning("BridgeEntityExtractor.resolve failed: %s", e)
            return {"resolved": subquery_text, "cost": cost}

    @staticmethod
    def _parse_entities(raw: str) -> Dict[str, str]:
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
        text = text.strip()

        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items() if v}
        except json.JSONDecodeError:
            pass

        import re
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                if isinstance(parsed, dict):
                    return {str(k): str(v) for k, v in parsed.items() if v}
            except json.JSONDecodeError:
                pass

        return {}
