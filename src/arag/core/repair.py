"""Repair Retrieval Module.

Classifies uncovered sub-queries into bridge vs. target gaps to dynamically
guide the agent's retrieval strategy.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from arag.core.llm import LLMClient

logger = logging.getLogger(__name__)


@dataclass
class GapClassification:
    gap_type: str  # "bridge_gap" or "target_gap"
    reasoning: str


class GapClassifier:
    """Classifies an uncovered subquery as either a bridge_gap or a target_gap.

    Definitions:
    - bridge_gap: answering this sub-query reveals an intermediate entity /
      relation / context that is needed before the final answer can be found.
    - target_gap: answering this sub-query would directly produce the final
      answer or final requested attribute for the original query.
    """

    _VALID_GAP_TYPES = {"bridge_gap", "target_gap"}

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        self._cache: Dict[str, GapClassification] = {}

    def classify(
        self,
        original_query: str,
        uncovered_subquery: str,
        evidence_summaries: Optional[List[str]] = None,
        discovered_entities: Optional[Dict[str, str]] = None,
    ) -> Tuple[GapClassification, float]:
        """
        Classify the gap and return (classification, llm_cost).

        Args:
            original_query: The user's original question.
            uncovered_subquery: The currently uncovered sub-query.
            evidence_summaries: Optional evidence collected so far.
            discovered_entities: Optional already discovered bridge entities.

        Returns:
            (GapClassification, cost)
        """
        evidence_summaries = evidence_summaries or []
        discovered_entities = discovered_entities or {}

        cache_key = self._make_cache_key(
            original_query=original_query,
            uncovered_subquery=uncovered_subquery,
            evidence_summaries=evidence_summaries,
            discovered_entities=discovered_entities,
        )
        if cache_key in self._cache:
            return self._cache[cache_key], 0.0

        prompt = self._build_prompt(
            original_query=original_query,
            uncovered_subquery=uncovered_subquery,
            evidence_summaries=evidence_summaries,
            discovered_entities=discovered_entities,
        )

        messages = [{"role": "user", "content": prompt}]
        cost = 0.0

        try:
            response = self.llm.chat(messages=messages, tools=None, temperature=0.0)
            cost = response.get("cost", 0.0)
            content = response["message"].get("content", "").strip()

            data = self._parse_json_object(content)

            gap_type = str(data.get("gap_type", "")).strip()
            reasoning = str(data.get("reasoning", "")).strip()

            if gap_type not in self._VALID_GAP_TYPES:
                gap_type = self._heuristic_default_gap_type(
                    original_query=original_query,
                    uncovered_subquery=uncovered_subquery,
                    discovered_entities=discovered_entities,
                )
                if not reasoning:
                    reasoning = "Invalid or missing gap_type from model; used heuristic fallback."

            if not reasoning:
                reasoning = self._default_reasoning(gap_type, uncovered_subquery)

            classification = GapClassification(
                gap_type=gap_type,
                reasoning=reasoning,
            )

        except Exception as e:
            fallback_gap_type = self._heuristic_default_gap_type(
                original_query=original_query,
                uncovered_subquery=uncovered_subquery,
                discovered_entities=discovered_entities,
            )
            logger.warning(
                "Error classifying gap: %s. Falling back to %s.",
                e,
                fallback_gap_type,
            )
            classification = GapClassification(
                gap_type=fallback_gap_type,
                reasoning=f"Fallback due to parsing/classification error: {e}",
            )

        self._cache[cache_key] = classification
        return classification, cost

    def _build_prompt(
        self,
        original_query: str,
        uncovered_subquery: str,
        evidence_summaries: List[str],
        discovered_entities: Dict[str, str],
    ) -> str:
        evidence_block = (
            "\n".join(f"  - {s}" for s in evidence_summaries[:8])
            or "  (none yet)"
        )
        entities_block = (
            json.dumps(discovered_entities, ensure_ascii=False, sort_keys=True)
            if discovered_entities
            else "{}"
        )

        return (
            "You are a retrieval diagnostician for an advanced Question Answering system.\n"
            "Your task is to classify an uncovered sub-query as either a 'bridge_gap' or a 'target_gap'.\n\n"
            "Definitions:\n"
            "1. bridge_gap:\n"
            "   - Answering this sub-query does NOT directly answer the original question.\n"
            "   - Instead, it reveals an intermediate entity, relation, or context needed for a later hop.\n"
            "   - Example: original question = 'Where was the author of X born?'\n"
            "     uncovered sub-query = 'Who is the author of X?'\n"
            "     -> this is bridge_gap.\n"
            "2. target_gap:\n"
            "   - Answering this sub-query WOULD directly provide the final answer or final requested attribute\n"
            "     needed to answer the original question.\n"
            "   - Example: original question = 'Where was the author of X born?'\n"
            "     uncovered sub-query = 'Where was that author born?'\n"
            "     -> this is target_gap.\n\n"
            "Decision rule:\n"
            "- If answering the uncovered sub-query alone would directly answer the original question, classify it as target_gap.\n"
            "- If answering the uncovered sub-query only uncovers a bridge entity / relation required for a later step, classify it as bridge_gap.\n\n"
            f"Original Query: {original_query}\n"
            f"Uncovered Sub-query: {uncovered_subquery}\n\n"
            "Evidence collected so far:\n"
            f"{evidence_block}\n\n"
            "Discovered entities so far:\n"
            f"{entities_block}\n\n"
            "Respond ONLY with a valid JSON object with exactly these keys:\n"
            '{\n'
            '  "gap_type": "bridge_gap" or "target_gap",\n'
            '  "reasoning": "brief explanation mentioning whether this sub-query is intermediate or final"\n'
            '}\n'
            "Do not include markdown formatting or backticks."
        )

    @staticmethod
    def _make_cache_key(
        original_query: str,
        uncovered_subquery: str,
        evidence_summaries: List[str],
        discovered_entities: Dict[str, str],
    ) -> str:
        payload = {
            "original_query": original_query,
            "uncovered_subquery": uncovered_subquery,
            "evidence_summaries": evidence_summaries[:8],
            "discovered_entities": discovered_entities,
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    @classmethod
    def _parse_json_object(cls, content: str) -> Dict[str, str]:
        text = cls._strip_fences(content)

        # Try whole-text parse first
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # Fallback: extract first plausible JSON object
        candidate = cls._extract_first_json_object(text)
        if candidate:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed

        raise ValueError("Could not parse classification JSON object")

    @staticmethod
    def _strip_fences(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
        if text.endswith("```"):
            text = re.sub(r"\n?```$", "", text)
        return text.strip()

    @staticmethod
    def _extract_first_json_object(text: str) -> Optional[str]:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        return text[start:end + 1]

    def _heuristic_default_gap_type(
        self,
        original_query: str,
        uncovered_subquery: str,
        discovered_entities: Dict[str, str],
    ) -> str:
        """
        Conservative fallback:
        - Prefer bridge_gap when the original query is clearly multi-hop and the
          uncovered subquery looks like an entity-finding / bridge-finding step.
        - Otherwise default to target_gap.
        """
        oq = self._normalize(original_query)
        sq = self._normalize(uncovered_subquery)

        bridge_markers = [
            "who is the author",
            "who wrote",
            "who directed",
            "who is the publisher",
            "which company",
            "what company",
            "which country",
            "what country",
            "which city",
            "what city",
            "who created",
            "which fictional private detective",
            "what fictional private detective",
            "who is the director",
            "who is the composer",
            "who is the actor",
            "who designed",
            "who is the designer",
            "who is the architect",
        ]

        target_markers = [
            "where was",
            "when was",
            "what year",
            "what is the population",
            "what is the capital",
            "what is the gdp",
            "what is the runtime",
            "what year did",
            "when did",
            "where did",
        ]

        # If we already have a discovered entity and the subquery asks about
        # an attribute of "that X", it is likely target_gap.
        if discovered_entities and re.search(
            r"\b(that|this|the same)\s+(author|writer|director|publisher|company|country|city|character|detective)\b",
            sq,
        ):
            return "target_gap"

        if any(marker in sq for marker in bridge_markers) and any(
            marker in oq for marker in target_markers
        ):
            return "bridge_gap"

        # If the subquery itself asks for an endpoint attribute, bias target.
        if any(marker in sq for marker in target_markers):
            return "target_gap"

        # Heuristic: "who/which/what [entity]" tends to be bridge-like in multi-hop originals
        if re.match(
            r"^(who|which|what)\s+(is|was\s+the|company|country|city|author|writer|director|publisher|character|detective|designer|architect|designed)",
            sq,
        ) and any(marker in oq for marker in target_markers):
            return "bridge_gap"

        return "target_gap"

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.casefold()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _default_reasoning(gap_type: str, uncovered_subquery: str) -> str:
        if gap_type == "bridge_gap":
            return (
                f'The sub-query "{uncovered_subquery}" is classified as bridge_gap '
                "because it asks for an intermediate entity or relation needed before the final answer."
            )
        return (
            f'The sub-query "{uncovered_subquery}" is classified as target_gap '
            "because it asks directly for the final requested attribute or answer."
        )