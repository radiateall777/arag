"""Bridge entity extractor and sub-query resolver for ARAG.

Improved version:
- Extracts structured bridge candidates instead of a loose role->entity map only
- Uses more precise role labels (e.g. "fictional_private_detective", "story_author")
- Validates that extracted entities are explicitly grounded in evidence
- Includes subqueries in cache key
- Adds safer parsing and more conservative resolution
"""

import hashlib
import json
import logging
import re
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from arag.core.llm import LLMClient

logger = logging.getLogger(__name__)

# ── Prompts ───────────────────────────────────────────────────────────────

EXTRACT_PROMPT = """\
You are an entity extraction specialist for a multi-hop QA system.

Given the original question, its sub-queries, and the evidence collected so far,
identify any discovered **bridge entities** needed to continue the reasoning chain.

A bridge entity is an intermediate entity (person, organisation, place, work, etc.)
that connects one hop of the question to the next hop.

## Context

Original question: {original_query}

Sub-queries:
{subquery_block}

### Evidence collected so far
{evidence_block}

## Output format

Output ONLY a JSON array. Each item must be an object with this schema:

[
  {{
    "subquery_index": 1,
    "role": "publisher",
    "entity": "Acornsoft"
  }}
]

## Rules

1. Extract ONLY intermediate entities that are explicitly revealed by the evidence.
2. The "role" must be precise and specific to the sub-query meaning.
   - Good: "publisher", "director", "country", "fictional_private_detective",
           "story_author", "character_creator"
   - Bad: "author" when the evidence actually distinguishes story author vs character creator
3. The "entity" must appear explicitly in the evidence.
4. Do NOT output final answer attributes such as years, dates, populations, counts, yes/no, etc.
5. Do NOT guess. If the evidence does not explicitly reveal a bridge entity, omit it.
6. If no bridge entities are found, output [].
7. Do NOT include markdown formatting or backticks.

## Examples

Example 1
Question: "What year did the publisher of Labyrinth end?"
Sub-queries:
1. Who is the publisher of Labyrinth?
2. What year did that publisher end?
Evidence:
- labyrinth is a video game published in 1984 by acornsoft for the bbc micro
Output:
[
  {{"subquery_index": 1, "role": "publisher", "entity": "Acornsoft"}}
]

Example 2
Question: "Where was the director of Inception born?"
Sub-queries:
1. Who directed Inception?
2. Where was that director born?
Evidence:
- inception is a 2010 film written and directed by christopher nolan
Output:
[
  {{"subquery_index": 1, "role": "director", "entity": "Christopher Nolan"}}
]

Example 3
Question: "The fictional private detective that appears in \\"The Adventure of the Seven Clocks\\" was written by whom?"
Sub-queries:
1. Which fictional private detective appears in "The Adventure of the Seven Clocks"?
2. Who created that fictional private detective?
Evidence:
- "the adventure of the seven clocks" is a sherlock holmes story by adrian conan doyle and john dickson carr
- sherlock holmes is a fictional private detective created by british author sir arthur conan doyle
Output:
[
  {{"subquery_index": 1, "role": "fictional_private_detective", "entity": "Sherlock Holmes"}}
]

Example 4
Question: "In which city did the designer of the Southeast Library die?"
Sub-queries:
1. Who designed the Southeast Library?
2. In which city did the designer identified in step 1 die?
Evidence:
- southeast library's building was designed by master architect ralph rapson
Output:
[
  {{"subquery_index": 1, "role": "designer", "entity": "Ralph Rapson"}}
]

Now extract bridge entities from the evidence above.
"""

RESOLVE_PROMPT = """\
You are a coreference resolution specialist.

Rewrite the current sub-query by replacing only explicit deictic or noun-phrase
references with the correct discovered entity.

Original question: {original_query}
Current sub-query: {subquery_text}
Candidate entities: {entities_json}

Rules:
1. Replace ONLY references that clearly correspond to one of the candidate entities.
2. Prefer the entity whose role best matches the noun phrase in the sub-query.
3. Do NOT change the relation being asked. Preserve the meaning of the sub-query.
4. Do NOT replace with an entity that is unrelated to the noun phrase in the sub-query.
5. Output ONLY the resolved sub-query text.
6. If no safe replacement is possible, output the original sub-query unchanged.
"""

class BridgeEntityExtractor:
    """Extract bridge entities from evidence and resolve sub-query references.

    Backward-compatible return shape:
        extract(...) -> {"entities": Dict[str, str], "cost": float, "bridges": List[Dict[str, Any]]}
        resolve(...) -> {"resolved": str, "cost": float}
    """

    def __init__(self, llm_client: "LLMClient"):
        self.llm = llm_client
        self._extract_cache: Dict[str, Dict[str, Any]] = {}

    def extract(
        self,
        original_query: str,
        subqueries: List[str],
        evidence_sentences: List[str],
    ) -> Dict[str, Any]:
        """Extract bridge entities from collected evidence.

        Returns:
            {
              "entities": Dict[str, str],   # backward-compatible flattened map
              "bridges": List[Dict[str, Any]],  # structured bridge candidates
              "cost": float
            }
        """
        if not evidence_sentences:
            return {"entities": {}, "bridges": [], "cost": 0.0}

        cache_key = self._make_cache_key(
            original_query=original_query,
            subqueries=subqueries,
            evidence_sentences=evidence_sentences,
        )
        if cache_key in self._extract_cache:
            cached = self._extract_cache[cache_key]
            return {"entities": cached["entities"], "bridges": cached["bridges"], "cost": 0.0}

        subquery_block = "\n".join(f"  {i+1}. {sq}" for i, sq in enumerate(subqueries))
        evidence_sample = evidence_sentences[-25:]
        evidence_block = "\n".join(f"  - {s}" for s in evidence_sample) or "  (none yet)"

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

            bridges = self._parse_bridge_candidates(raw)
            bridges = self._validate_bridges(
                bridges=bridges,
                subqueries=subqueries,
                evidence_sentences=evidence_sample,
            )
            entities = self._flatten_bridges(bridges)

            payload = {"entities": entities, "bridges": bridges}
            self._extract_cache[cache_key] = payload
            return {"entities": entities, "bridges": bridges, "cost": cost}

        except Exception as e:
            logger.warning("BridgeEntityExtractor.extract failed: %s", e)
            return {"entities": {}, "bridges": [], "cost": cost}

    def resolve(
        self,
        subquery_text: str,
        discovered_entities: Dict[str, str],
        original_query: str,
    ) -> Dict[str, Any]:
        """Resolve pronoun/deictic references in a sub-query.

        This method is intentionally conservative:
        - first tries a rule-based replacement using the best-matching role
        - falls back to LLM only when needed
        - validates the resolved output before returning it
        """
        if not discovered_entities:
            return {"resolved": subquery_text, "cost": 0.0}

        candidate_entities = self._filter_entities_for_subquery(
            subquery_text=subquery_text,
            discovered_entities=discovered_entities,
        )
        if not candidate_entities:
            candidate_entities = discovered_entities

        rule_resolved = self._rule_based_resolve(
            subquery_text=subquery_text,
            candidate_entities=candidate_entities,
        )
        if rule_resolved != subquery_text:
            return {"resolved": rule_resolved, "cost": 0.0}

        entities_json = json.dumps(candidate_entities, ensure_ascii=False, sort_keys=True)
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
                return {"resolved": subquery_text, "cost": cost}

            if not self._is_valid_resolved_query(
                original=subquery_text,
                resolved=resolved,
                candidate_entities=candidate_entities,
            ):
                logger.info("Rejecting low-confidence resolved query: %r", resolved)
                return {"resolved": subquery_text, "cost": cost}

            return {"resolved": resolved, "cost": cost}
        except Exception as e:
            logger.warning("BridgeEntityExtractor.resolve failed: %s", e)
            return {"resolved": subquery_text, "cost": cost}

    # ── Cache / parsing ───────────────────────────────────────────────────

    @staticmethod
    def _make_cache_key(
        original_query: str,
        subqueries: List[str],
        evidence_sentences: List[str],
    ) -> str:
        payload = {
            "original_query": original_query,
            "subqueries": subqueries,
            "evidence_sentences": evidence_sentences[-25:],
        }
        digest = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return digest

    @staticmethod
    def _strip_fences(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
        if text.endswith("```"):
            text = re.sub(r"\n?```$", "", text)
        return text.strip()

    @classmethod
    def _parse_bridge_candidates(cls, raw: str) -> List[Dict[str, Any]]:
        text = cls._strip_fences(raw)

        # Prefer JSON array output
        for candidate_text in cls._extract_json_candidates(text):
            try:
                parsed = json.loads(candidate_text)
                if isinstance(parsed, list):
                    return [x for x in parsed if isinstance(x, dict)]
                if isinstance(parsed, dict):
                    # Backward compatibility with old {"role": "entity"} format
                    return [
                        {"subquery_index": None, "role": str(k), "entity": str(v)}
                        for k, v in parsed.items()
                        if v
                    ]
            except json.JSONDecodeError:
                continue

        return []

    @staticmethod
    def _extract_json_candidates(text: str) -> List[str]:
        """Extract likely JSON blocks without using a greedy regex."""
        candidates: List[str] = []

        # Whole text
        candidates.append(text)

        # Bracketed array blocks
        for opener, closer in (("[", "]"), ("{", "}")):
            start = text.find(opener)
            end = text.rfind(closer)
            if start != -1 and end != -1 and end > start:
                candidates.append(text[start : end + 1])

        return list(dict.fromkeys(candidates))  # de-dup, preserve order

    # ── Validation ────────────────────────────────────────────────────────

    def _validate_bridges(
        self,
        bridges: List[Dict[str, Any]],
        subqueries: List[str],
        evidence_sentences: List[str],
    ) -> List[Dict[str, Any]]:
        if not bridges:
            return []

        evidence_text = "\n".join(evidence_sentences)
        validated: List[Dict[str, Any]] = []
        seen = set()

        for item in bridges:
            role = str(item.get("role", "")).strip()
            entity = str(item.get("entity", "")).strip()
            subquery_index = item.get("subquery_index", None)

            if not role or not entity:
                continue
            if self._looks_like_final_attribute(entity):
                continue
            if not self._entity_in_evidence(entity, evidence_text):
                continue

            role = self._normalize_role(role)

            # Validate subquery index if present
            if subquery_index is not None:
                try:
                    subquery_index = int(subquery_index)
                except (TypeError, ValueError):
                    subquery_index = None

            if subquery_index is not None and not (1 <= subquery_index <= len(subqueries)):
                subquery_index = None

            # Reject very generic roles when we can detect a more specific one from the subquery
            role = self._refine_role_from_subquery(role, subquery_index, subqueries, entity, evidence_text)

            key = (subquery_index, role, entity.casefold())
            if key in seen:
                continue
            seen.add(key)

            validated.append(
                {
                    "subquery_index": subquery_index,
                    "role": role,
                    "entity": entity,
                }
            )

        return validated

    @staticmethod
    def _normalize_role(role: str) -> str:
        role = role.strip().lower()
        role = role.replace("-", "_").replace(" ", "_")
        role = re.sub(r"[^a-z0-9_]+", "_", role)
        role = re.sub(r"_+", "_", role).strip("_")
        return role

    def _refine_role_from_subquery(
        self,
        role: str,
        subquery_index: Optional[int],
        subqueries: List[str],
        entity: str,
        evidence_text: str,
    ) -> str:
        if subquery_index is None:
            return role

        sq = subqueries[subquery_index - 1].lower()

        # Make "author" more precise when the subquery gives a better slot name.
        if role == "author":
            if "detective" in sq or "character" in sq:
                return "character_creator"
            if "story" in sq or "novel" in sq or "book" in sq or "film" in sq:
                return "story_author"

        if "fictional private detective" in sq:
            return "fictional_private_detective"
        if "designer" in sq or "architect" in sq or "designed" in sq:
            return "designer"
        if "publisher" in sq:
            return "publisher"
        if "director" in sq:
            return "director"
        if "country" in sq:
            return "country"

        return role

    @staticmethod
    def _looks_like_final_attribute(value: str) -> bool:
        v = value.strip()
        if not v:
            return True
        if re.fullmatch(r"\d{4}", v):  # year
            return True
        if re.fullmatch(r"\d+(?:[,\.\-]\d+)*", v):  # mostly numeric
            return True
        if v.lower() in {"yes", "no", "true", "false", "unknown"}:
            return True
        return False

    @staticmethod
    def _normalize_text_for_match(text: str) -> str:
        text = text.casefold()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _entity_in_evidence(cls, entity: str, evidence_text: str) -> bool:
        entity_norm = cls._normalize_text_for_match(entity)
        evidence_norm = cls._normalize_text_for_match(evidence_text)
        return bool(entity_norm and entity_norm in evidence_norm)

    @staticmethod
    def _flatten_bridges(bridges: List[Dict[str, Any]]) -> Dict[str, str]:
        entities: Dict[str, str] = {}

        for item in bridges:
            role = item["role"]
            entity = item["entity"]
            subquery_index = item.get("subquery_index")

            key = role
            if key in entities and entities[key] != entity:
                # Preserve both without overwriting
                suffix = f"_{subquery_index}" if subquery_index is not None else f"_{len(entities)+1}"
                key = f"{role}{suffix}"

            entities[key] = entity

        return entities

    # ── Resolution ────────────────────────────────────────────────────────

    def _filter_entities_for_subquery(
        self,
        subquery_text: str,
        discovered_entities: Dict[str, str],
    ) -> Dict[str, str]:
        """Keep only roles that plausibly match the current sub-query."""
        sq = self._normalize_text_for_match(subquery_text)
        scores: List[tuple[int, str, str]] = []

        stop = {"the", "that", "this", "same", "of", "a", "an", "who", "what", "which"}

        for role, entity in discovered_entities.items():
            role_text = role.replace("_", " ")
            role_tokens = [t for t in self._normalize_text_for_match(role_text).split() if t not in stop]
            if not role_tokens:
                continue

            score = sum(1 for token in role_tokens if token in sq)
            if role_text in sq:
                score += 2

            if score > 0:
                scores.append((score, role, entity))

        if not scores:
            return discovered_entities if len(discovered_entities) == 1 else {}

        max_score = max(s for s, _, _ in scores)
        return {role: entity for s, role, entity in scores if s == max_score}

    def _rule_based_resolve(
        self,
        subquery_text: str,
        candidate_entities: Dict[str, str],
    ) -> str:
        """Resolve only explicit noun-phrase references conservatively."""
        resolved = subquery_text

        for role, entity in candidate_entities.items():
            role_text = role.replace("_", " ")
            escaped_role = re.escape(role_text)

            patterns = [
                rf"\bthat\s+{escaped_role}\b",
                rf"\bthis\s+{escaped_role}\b",
                rf"\bthe\s+same\s+{escaped_role}\b",
                rf"\bthe\s+{escaped_role}\b",
            ]

            for pattern in patterns:
                new_resolved = re.sub(pattern, entity, resolved, flags=re.IGNORECASE)
                if new_resolved != resolved:
                    return new_resolved

        return resolved

    @staticmethod
    def _is_valid_resolved_query(
        original: str,
        resolved: str,
        candidate_entities: Dict[str, str],
    ) -> bool:
        resolved_clean = resolved.strip()
        original_clean = original.strip()

        if not resolved_clean:
            return False
        if resolved_clean == original_clean:
            return True

        # Resolved query must include at least one candidate entity explicitly.
        resolved_norm = BridgeEntityExtractor._normalize_text_for_match(resolved_clean)
        contains_entity = any(
            BridgeEntityExtractor._normalize_text_for_match(entity) in resolved_norm
            for entity in candidate_entities.values()
        )
        return contains_entity