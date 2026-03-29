"""Gap-aware query expander for ARAG.

Improved version:
- cache key includes uncovered subqueries, evidence summaries, and search history
- cache stores both flat queries and expansion_map
- validates / cleans LLM output
- avoids returning raw uncovered subqueries as fallback
- deduplicates queries and filters already-searched queries
- supplements missing uncovered subqueries with heuristic fallbacks
- uses safer JSON parsing
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from arag.core.llm import LLMClient

logger = logging.getLogger(__name__)

EXPAND_PROMPT = """\
You are a retrieval query planner for a multi-hop question-answering system.

The system has decomposed a complex question into sub-queries and is searching
for evidence iteratively. Some sub-queries are still NOT covered by retrieved
evidence. Your job is to generate new, targeted search queries that will help
fill the remaining gaps.

## Context

Original question: {original_query}

### Uncovered sub-queries (still need evidence)
{uncovered_block}

### Evidence collected so far
{evidence_block}

### Previous searches already performed
{history_block}

## Rules

1. Generate 1-2 search queries per uncovered sub-query.
2. Each query must be short (<=15 words), specific, and directly searchable.
3. Do NOT repeat any previous search query.
4. Do NOT generate queries for sub-queries that are already covered.
5. If existing evidence partially answers a gap, refine the query to target
   the remaining missing piece only.
6. For bridge-type gaps (intermediate entities), prioritise finding the
   intermediate entity first before asking about its attributes.
7. Avoid vague references like "that director", "that company", "that country".
8. Output ONLY a JSON array of objects, each with:
   - "subquery": the uncovered sub-query text
   - "queries": list of 1-2 new search strings

Example output:
[
  {{"subquery": "Who directed the film Inception?", "queries": ["Inception film director", "who directed Inception movie"]}},
  {{"subquery": "What year was that director born?", "queries": ["Christopher Nolan birth year"]}}
]

Now generate targeted queries for the uncovered sub-queries above.
"""

class GapAwareExpander:
    """Generate targeted search queries for uncovered sub-queries.

    Returns:
        {
            "queries": List[str],                     # flat list of new queries
            "expansion_map": Dict[str, List[str]],   # subquery -> queries
            "cost": float,
        }
    """

    _STOPWORDS = {
        "the", "a", "an", "of", "for", "to", "in", "on", "at", "by", "with",
        "and", "or", "is", "was", "were", "are", "be", "been", "being",
        "that", "this", "these", "those", "it", "its", "his", "her", "their",
        "from", "as", "into", "what", "which", "who", "whom", "when", "where",
        "why", "how", "did", "does", "do"
    }

    def __init__(self, llm_client: "LLMClient"):
        self.llm = llm_client
        self._cache: Dict[str, Dict[str, Any]] = {}

    def expand(
        self,
        original_query: str,
        uncovered_subqueries: List[str],
        evidence_summaries: List[str] | None = None,
        search_history: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Generate targeted queries for the uncovered sub-queries."""
        if not uncovered_subqueries:
            return {"queries": [], "expansion_map": {}, "cost": 0.0}

        evidence_summaries = evidence_summaries or []
        search_history = search_history or []

        cache_key = self._make_cache_key(
            original_query=original_query,
            uncovered_subqueries=uncovered_subqueries,
            evidence_summaries=evidence_summaries,
            search_history=search_history,
        )
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return {
                "queries": cached["queries"],
                "expansion_map": cached["expansion_map"],
                "cost": 0.0,
            }

        uncovered_block = "\n".join(f"  - {sq}" for sq in uncovered_subqueries)
        evidence_block = (
            "\n".join(f"  - {s}" for s in evidence_summaries[:10])
            or "  (none yet)"
        )
        history_block = (
            "\n".join(f"  - {h}" for h in search_history[-10:])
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
            expansion_map = self._build_expansion_map(
                parsed=parsed,
                uncovered_subqueries=uncovered_subqueries,
                evidence_summaries=evidence_summaries,
                search_history=search_history,
            )
            all_queries = self._flatten_expansion_map(expansion_map)

            payload = {
                "queries": all_queries,
                "expansion_map": expansion_map,
            }
            self._cache[cache_key] = payload

            return {
                "queries": all_queries,
                "expansion_map": expansion_map,
                "cost": cost,
            }

        except Exception as e:
            logger.warning("GapAwareExpander failed: %s — using fallbacks.", e)
            expansion_map = {
                sq: self._fallback_queries_for_subquery(
                    subquery=sq,
                    original_query=original_query,
                    evidence_summaries=evidence_summaries,
                    search_history=search_history,
                )
                for sq in uncovered_subqueries
            }
            return {
                "queries": self._flatten_expansion_map(expansion_map),
                "expansion_map": expansion_map,
                "cost": cost,
            }

    @staticmethod
    def _make_cache_key(
        original_query: str,
        uncovered_subqueries: List[str],
        evidence_summaries: List[str],
        search_history: List[str],
    ) -> str:
        payload = {
            "original_query": original_query,
            "uncovered_subqueries": uncovered_subqueries,
            "evidence_summaries": evidence_summaries[:10],
            "search_history": search_history[-10:],
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    @classmethod
    def _parse_response(cls, raw: str) -> List[Dict[str, Any]]:
        text = cls._strip_fences(raw)

        for candidate_text in cls._extract_json_candidates(text):
            try:
                parsed = json.loads(candidate_text)
            except json.JSONDecodeError:
                continue

            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]

        return []

    @staticmethod
    def _strip_fences(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
        if text.endswith("```"):
            text = re.sub(r"\n?```$", "", text)
        return text.strip()

    @staticmethod
    def _extract_json_candidates(text: str) -> List[str]:
        candidates: List[str] = [text]

        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and end > start:
            candidates.append(text[start:end + 1])

        return list(dict.fromkeys(candidates))

    def _build_expansion_map(
        self,
        parsed: List[Dict[str, Any]],
        uncovered_subqueries: List[str],
        evidence_summaries: List[str],
        search_history: List[str],
    ) -> Dict[str, List[str]]:
        uncovered_set = set(uncovered_subqueries)
        history_norm = {self._normalize_query(q) for q in search_history}

        expansion_map: Dict[str, List[str]] = {sq: [] for sq in uncovered_subqueries}

        for item in parsed:
            sq = str(item.get("subquery", "")).strip()
            if sq not in uncovered_set:
                continue

            raw_queries = item.get("queries", [])
            if not isinstance(raw_queries, list):
                continue

            cleaned_queries: List[str] = []
            for q in raw_queries:
                q2 = self._clean_query(str(q))
                if not q2:
                    continue
                if self._looks_like_bad_query(q2, sq):
                    continue
                if self._normalize_query(q2) in history_norm:
                    continue
                cleaned_queries.append(q2)

            cleaned_queries = self._dedupe_preserve_order(cleaned_queries)[:2]
            if cleaned_queries:
                expansion_map[sq].extend(cleaned_queries)

        # Fill any missing / empty subqueries with heuristic fallbacks
        for sq in uncovered_subqueries:
            current = self._dedupe_preserve_order(expansion_map.get(sq, []))
            if not current:
                current = self._fallback_queries_for_subquery(
                    subquery=sq,
                    original_query="",
                    evidence_summaries=evidence_summaries,
                    search_history=search_history,
                )
            expansion_map[sq] = current[:2]

        return expansion_map

    def _fallback_queries_for_subquery(
        self,
        subquery: str,
        original_query: str,
        evidence_summaries: List[str],
        search_history: List[str],
    ) -> List[str]:
        history_norm = {self._normalize_query(q) for q in search_history}

        role = self._extract_role_phrase(subquery)
        anchor = self._extract_anchor_phrase(subquery, evidence_summaries)

        candidates = [
            f"{anchor} {role}".strip(),
            f"{anchor} {self._relation_hint(subquery)}".strip(),
            f"who is the {role} of {anchor}".strip() if role and anchor else "",
            f"what is the {role} of {anchor}".strip() if role and anchor else "",
        ]

        cleaned: List[str] = []
        for q in candidates:
            q2 = self._clean_query(q)
            if not q2:
                continue
            if self._looks_like_bad_query(q2, subquery):
                continue
            if self._normalize_query(q2) in history_norm:
                continue
            cleaned.append(q2)

        cleaned = self._dedupe_preserve_order(cleaned)

        # Very last resort: short anchor-based search, not raw subquery
        if not cleaned and anchor:
            q = self._clean_query(anchor)
            if q and len(q.split()) >= 2 and self._normalize_query(q) not in history_norm:
                cleaned.append(q)

        # If still empty, use a compressed content-word version
        if not cleaned:
            compressed = self._compress_subquery(subquery)
            if compressed and self._normalize_query(compressed) not in history_norm:
                cleaned.append(compressed)

        return cleaned[:2]

    def _flatten_expansion_map(self, expansion_map: Dict[str, List[str]]) -> List[str]:
        all_queries: List[str] = []
        seen = set()

        for _, queries in expansion_map.items():
            for q in queries:
                key = self._normalize_query(q)
                if key in seen:
                    continue
                seen.add(key)
                all_queries.append(q)

        return all_queries

    def _clean_query(self, query: str) -> str:
        q = query.strip().strip('"').strip("'")
        q = re.sub(r"\s+", " ", q)
        q = re.sub(r"[ \t]+([?.,!;:])", r"\1", q)

        if q.endswith((".", "!", ";", ":")):
            q = q[:-1].strip()

        words = q.split()
        if len(words) > 15:
            q = " ".join(words[:15])

        return q.strip()

    def _looks_like_bad_query(self, query: str, subquery: str) -> bool:
        q = query.strip().lower()
        if not q:
            return True

        # Don't just pass through the raw uncovered subquery
        if self._normalize_query(q) == self._normalize_query(subquery):
            return True

        # Avoid unresolved deictic references
        if re.search(
            r"\b(that|this|those|these)\s+(director|author|publisher|company|country|city|person|actor|writer|character|film|book)\b",
            q,
        ):
            return True

        # Too short to search well
        if len(q.split()) < 2:
            return True

        return False

    @staticmethod
    def _normalize_query(query: str) -> str:
        q = query.casefold()
        q = re.sub(r"[^a-z0-9]+", " ", q)
        return re.sub(r"\s+", " ", q).strip()

    def _extract_role_phrase(self, subquery: str) -> str:
        patterns = [
            r"\b(author|writer|publisher|director|producer|composer|screenwriter|actor|actress|singer|band|company|country|city|detective|character|private detective|designer|architect)\b",
            r"\b(host country|host city|parent company|fictional private detective)\b",
            r"\bwho (?:is|was) the ([^?]+)",
            r"\bwhat is the ([^?]+)",
            r"\bwhich ([^?]+)",
        ]

        for pattern in patterns:
            m = re.search(pattern, subquery, flags=re.IGNORECASE)
            if not m:
                continue
            phrase = m.group(1).strip().lower()
            phrase = re.sub(r"^(the|a|an)\s+", "", phrase)
            phrase = re.sub(r"\s+", " ", phrase).strip()
            if phrase:
                return phrase

        return ""

    def _extract_anchor_phrase(self, subquery: str, evidence_summaries: List[str]) -> str:
        quoted = re.findall(r'"([^"]+)"', subquery)
        if quoted:
            return quoted[0].strip()

        spans = re.findall(r"\b(?:[A-Z][\w'’-]*(?:\s+[A-Z0-9][\w'’-]*)+)\b", subquery)
        if spans:
            return spans[0].strip()

        for ev in evidence_summaries[:3]:
            ev_quoted = re.findall(r'"([^"]+)"', ev)
            if ev_quoted:
                return ev_quoted[0].strip()

        return ""

    @staticmethod
    def _relation_hint(subquery: str) -> str:
        sq = subquery.lower()
        if "author" in sq or "writer" in sq:
            return "written by"
        if "director" in sq:
            return "directed by"
        if "publisher" in sq:
            return "published by"
        if "acquired" in sq or "bought" in sq:
            return "acquired by"
        if "host" in sq:
            return "host"
        if "created" in sq:
            return "created by"
        if "designer" in sq or "architect" in sq or "designed" in sq:
            return "designed by"
        return ""

    def _compress_subquery(self, subquery: str) -> str:
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’-]*", subquery)
        kept: List[str] = []
        for token in tokens:
            low = token.lower()
            if low in self._STOPWORDS:
                continue
            kept.append(token)
        return self._clean_query(" ".join(kept[:8]))

    @staticmethod
    def _dedupe_preserve_order(items: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for item in items:
            key = item.casefold()
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
        return out