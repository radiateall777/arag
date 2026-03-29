"""Bridge query generator for ARAG.

Improved version:
- cache key includes evidence summaries
- validates and cleans LLM-generated queries
- safer JSON parsing
- stronger fallback query generation
- avoids directly returning raw bridge_gap when parsing fails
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

BRIDGE_QUERY_PROMPT = """\
You are a bridge-entity retrieval specialist for a multi-hop QA system.

The system has identified a "bridge gap": an intermediate piece of information
is missing, preventing it from answering the original question. Your job is to
generate short, bridge-focused search queries that help find the intermediate
entity or relation first — NOT the final answer.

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
  Good queries: ["2024 Olympics host country", "who hosted 2024 Olympics", "2024 Olympic Games location"]

## Rules

1. Generate 2-3 short queries.
2. Each query should be concise and ideally <= 10 words.
3. Focus on the bridge entity or bridge relation, NOT the final answer attribute.
4. Use entity names and aliases from the evidence when available.
5. Include a mix of styles:
   - at least one keyword-style query
   - at least one natural-language query
6. Avoid vague deictic references like "that company" or "that country".
7. Output ONLY a JSON array of strings — no extra text.
"""


class BridgeQueryGenerator:
    """Generate bridge-entity-focused queries for bridge gap sub-queries.

    Returns:
        {"queries": List[str], "cost": float}
    """

    _STOPWORDS = {
        "the", "a", "an", "of", "for", "to", "in", "on", "at", "by", "with",
        "and", "or", "is", "was", "were", "are", "be", "been", "being",
        "that", "this", "these", "those", "it", "its", "his", "her", "their",
        "from", "as", "into", "what", "which", "who", "whom", "when", "where",
        "why", "how", "did", "does", "do"
    }

    # likely final-attribute terms that should not dominate a bridge query
    _FINAL_ATTRIBUTE_HINTS = {
        "year", "date", "born", "birth", "died", "death", "population",
        "capital", "gdp", "age", "runtime", "duration", "height", "weight",
        "score", "net worth", "price", "cost", "revenue", "founded",
        "closed", "ended", "end", "start", "starting", "located", "location"
    }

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
        evidence_summaries = evidence_summaries or []
        cache_key = self._make_cache_key(
            original_query=original_query,
            bridge_gap=bridge_gap,
            evidence_summaries=evidence_summaries,
        )
        if cache_key in self._cache:
            return {"queries": self._cache[cache_key], "cost": 0.0}

        evidence_block = (
            "\n".join(f"  - {s}" for s in evidence_summaries[:8])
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

            parsed_queries = self._parse_response(raw)
            queries = self._finalize_queries(
                parsed_queries,
                bridge_gap=bridge_gap,
                original_query=original_query,
                evidence_summaries=evidence_summaries,
            )

            self._cache[cache_key] = queries
            return {"queries": queries, "cost": cost}

        except Exception as e:
            logger.warning("BridgeQueryGenerator failed: %s — falling back.", e)
            fallback = self._fallback_queries(
                bridge_gap=bridge_gap,
                original_query=original_query,
                evidence_summaries=evidence_summaries,
            )
            return {"queries": fallback, "cost": cost}

    @staticmethod
    def _make_cache_key(
        original_query: str,
        bridge_gap: str,
        evidence_summaries: List[str],
    ) -> str:
        payload = {
            "original_query": original_query,
            "bridge_gap": bridge_gap,
            "evidence_summaries": evidence_summaries[:8],
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    @classmethod
    def _parse_response(cls, raw: str) -> List[str]:
        text = cls._strip_fences(raw)

        for candidate_text in cls._extract_json_candidates(text):
            try:
                parsed = json.loads(candidate_text)
            except json.JSONDecodeError:
                continue

            if isinstance(parsed, list):
                return [str(q).strip() for q in parsed if str(q).strip()]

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

        # de-dup preserve order
        return list(dict.fromkeys(candidates))

    def _finalize_queries(
        self,
        queries: List[str],
        bridge_gap: str,
        original_query: str,
        evidence_summaries: List[str],
    ) -> List[str]:
        cleaned: List[str] = []

        for q in queries:
            q2 = self._clean_query(q)
            if not q2:
                continue
            if self._looks_like_bad_bridge_query(q2, bridge_gap=bridge_gap):
                continue
            cleaned.append(q2)

        cleaned = self._dedupe_preserve_order(cleaned)

        # If LLM output is weak, supplement with heuristic fallbacks.
        if len(cleaned) < 2:
            cleaned.extend(
                self._fallback_queries(
                    bridge_gap=bridge_gap,
                    original_query=original_query,
                    evidence_summaries=evidence_summaries,
                )
            )
            cleaned = self._dedupe_preserve_order(cleaned)

        # Enforce 2-3 queries
        cleaned = cleaned[:3]
        if len(cleaned) < 2:
            # ultra-safe final fallback
            cleaned = self._fallback_queries(
                bridge_gap=bridge_gap,
                original_query=original_query,
                evidence_summaries=evidence_summaries,
            )[:3]

        return cleaned

    def _fallback_queries(
        self,
        bridge_gap: str,
        original_query: str,
        evidence_summaries: List[str],
    ) -> List[str]:
        """Build conservative bridge-focused queries without returning raw bridge_gap."""
        anchor_terms = self._extract_anchor_terms(bridge_gap, evidence_summaries)
        role_phrase = self._extract_role_phrase(bridge_gap)

        keyword_query_parts = []
        if anchor_terms:
            keyword_query_parts.extend(anchor_terms[:4])
        if role_phrase:
            keyword_query_parts.append(role_phrase)

        keyword_query = " ".join(self._dedupe_preserve_order(keyword_query_parts)).strip()

        relation_query = self._relation_style_query(bridge_gap, anchor_terms, role_phrase)
        natural_query = self._natural_language_query(bridge_gap, anchor_terms, role_phrase)

        candidates = [
            self._clean_query(keyword_query),
            self._clean_query(relation_query),
            self._clean_query(natural_query),
        ]
        candidates = [q for q in candidates if q]
        candidates = [q for q in candidates if not self._looks_like_bad_bridge_query(q, bridge_gap)]

        candidates = self._dedupe_preserve_order(candidates)

        if len(candidates) < 2:
            # minimal but useful backstops
            if anchor_terms and role_phrase:
                candidates.append(self._clean_query(f"{role_phrase} of {' '.join(anchor_terms[:3])}"))
            if anchor_terms:
                candidates.append(self._clean_query(" ".join(anchor_terms[:5])))

        return self._dedupe_preserve_order([q for q in candidates if q])[:3]

    def _extract_anchor_terms(self, bridge_gap: str, evidence_summaries: List[str]) -> List[str]:
        """Extract likely subject/entity anchors from the bridge gap and evidence."""
        quoted = re.findall(r'"([^"]+)"', bridge_gap)
        if quoted:
            return [q.strip() for q in quoted if q.strip()]

        # Proper-ish multiword spans from bridge gap
        spans = re.findall(r"\b(?:[A-Z][\w'’-]*(?:\s+[A-Z0-9][\w'’-]*)+)\b", bridge_gap)
        if spans:
            return [s.strip() for s in spans if s.strip()]

        # If evidence contains quoted titles, use them
        for ev in evidence_summaries[:3]:
            ev_quoted = re.findall(r'"([^"]+)"', ev)
            if ev_quoted:
                return [q.strip() for q in ev_quoted if q.strip()]

        # Fallback to content words from bridge gap
        tokens = self._content_tokens(bridge_gap)
        return tokens[:5]

    def _extract_role_phrase(self, bridge_gap: str) -> str:
        """Extract a compact bridge role such as 'author', 'director', 'host country'."""
        bg = bridge_gap.strip()

        patterns = [
            r"\b(author|writer|publisher|director|producer|composer|screenwriter|actor|actress|singer|band|company|country|city|novel|book|film|movie|detective|character|private detective|designer|architect)\b",
            r"\b(host country|host city|parent company|fictional private detective)\b",
            r"\bwho (?:is|was) the ([^?]+)",
            r"\bwhich ([^?]+)",
        ]

        for pattern in patterns:
            m = re.search(pattern, bg, flags=re.IGNORECASE)
            if not m:
                continue
            phrase = m.group(1).strip().lower()
            phrase = re.sub(r"^(the|a|an)\s+", "", phrase)
            phrase = re.sub(r"\s+", " ", phrase).strip()
            if phrase:
                return phrase

        return ""

    def _relation_style_query(
        self,
        bridge_gap: str,
        anchor_terms: List[str],
        role_phrase: str,
    ) -> str:
        anchor = anchor_terms[0] if anchor_terms else ""
        bg_lower = bridge_gap.lower()

        if "author" in bg_lower or "writer" in bg_lower:
            return f"{anchor} written by" if anchor else "written by"
        if "director" in bg_lower:
            return f"{anchor} directed by" if anchor else "directed by"
        if "designer" in bg_lower or "architect" in bg_lower or "designed" in bg_lower:
            return f"{anchor} designed by" if anchor else "designed by"
        if "publisher" in bg_lower:
            return f"{anchor} published by" if anchor else "published by"
        if "acquired" in bg_lower or "bought" in bg_lower:
            return f"{anchor} acquired by" if anchor else "acquired by"
        if "host" in bg_lower and ("country" in bg_lower or "city" in bg_lower):
            return f"{anchor} host {role_phrase}".strip()
        if role_phrase and anchor:
            return f"{anchor} {role_phrase}"
        return anchor

    def _natural_language_query(
        self,
        bridge_gap: str,
        anchor_terms: List[str],
        role_phrase: str,
    ) -> str:
        anchor = anchor_terms[0] if anchor_terms else ""
        bg_lower = bridge_gap.lower()

        if role_phrase and anchor:
            if any(x in bg_lower for x in ("who is", "who was", "which")):
                return f"who is the {role_phrase} of {anchor}"
            return f"{role_phrase} of {anchor}"

        if anchor:
            return f"what is {anchor}"

        return bridge_gap

    def _clean_query(self, query: str) -> str:
        q = query.strip().strip('"').strip("'")
        q = re.sub(r"\s+", " ", q)
        q = re.sub(r"[ \t]+([?.,!;:])", r"\1", q)

        # remove trailing punctuation except question mark where natural-language query is useful
        if q.endswith((".", "!", ";", ":")):
            q = q[:-1].strip()

        # shorten very long queries heuristically
        words = q.split()
        if len(words) > 10:
            q = " ".join(words[:10])

        return q.strip()

    def _looks_like_bad_bridge_query(self, query: str, bridge_gap: str) -> bool:
        q = query.strip().lower()
        if not q:
            return True

        # avoid unresolved deictic references
        if re.search(r"\b(that|this|those|these)\s+(company|country|person|director|author|publisher|city|film|book)\b", q):
            return True

        # too close to the raw bridge gap without useful simplification
        if q == bridge_gap.strip().lower():
            return True

        # overly final-attribute-focused query
        hint_hits = sum(1 for hint in self._FINAL_ATTRIBUTE_HINTS if hint in q)
        if hint_hits >= 2:
            return True

        # very short noise
        if len(q.split()) < 2:
            return True

        return False

    def _content_tokens(self, text: str) -> List[str]:
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’-]*", text)
        out: List[str] = []
        for token in tokens:
            t = token.lower()
            if t in self._STOPWORDS:
                continue
            if t in self._FINAL_ATTRIBUTE_HINTS:
                continue
            out.append(token)
        return out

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