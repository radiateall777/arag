"""Bridge utility scorer for ARAG.

Scores candidate evidence sentences for their bridge utility — how useful they
are for completing a bridge gap in a multi-hop reasoning chain.

This standalone scorer can be used to re-rank candidate sentences / chunks
before deciding which chunks to read.

Scoring intuition:
    utility(d) =
        α' * Rel(d, q_b)
      + β' * Link(d, E_t)
      + γ' * NextHop(d)
      + δ  * LexicalOverlap(d)

Where:
  - Rel:        cosine similarity of candidate to the bridge gap query
  - Link:       candidate-to-evidence similarity (max / top-k mean), more robust
                than comparing only to the mean evidence vector
  - NextHop:    cosine similarity to the next-hop query, enabled only when the
                next-hop query looks resolved / concrete
  - Lexical:    light lexical overlap bonus for exact bridge/entity matching

Differences from the original version:
  - validates and normalizes weights
  - renormalizes active weights when Link / NextHop are unavailable
  - uses evidence max / top-k mean instead of only mean evidence vector
  - guards against unresolved deictic next-hop queries
  - handles empty texts / embedding failures more robustly
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class BridgeCandidate:
    """A candidate sentence/chunk being evaluated for bridge utility."""
    text: str
    chunk_id: str
    metadata: Dict[str, Any] | None = None


@dataclass
class BridgeScoredCandidate:
    """Result of bridge utility scoring."""
    text: str
    chunk_id: str
    utility: float
    rel_score: float
    link_score: float
    nexthop_score: float
    lexical_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "chunk_id": self.chunk_id,
            "utility": round(self.utility, 4),
            "rel_score": round(self.rel_score, 4),
            "link_score": round(self.link_score, 4),
            "nexthop_score": round(self.nexthop_score, 4),
            "lexical_score": round(self.lexical_score, 4),
        }


class BridgeUtilityScorer:
    """Score candidate sentences/chunks by bridge utility.

    Usage::

        scorer = BridgeUtilityScorer(embedding_model)
        scored = scorer.score(
            candidates=[BridgeCandidate("some text", "42")],
            bridge_query="Who is the author of Jacob?",
            evidence_sentences=["Jacob is a 1987 novel..."],
            next_hop_query="Where was that author born?",
        )
    """

    DEFAULT_WEIGHTS = (0.5, 0.2, 0.3)  # α, β, γ before active renormalization

    def __init__(
        self,
        embedding_model,
        weights: Tuple[float, float, float] | None = None,
        lexical_bonus: float = 0.05,
        link_top_k: int = 3,
        allow_unresolved_nexthop: bool = False,
    ):
        self.embedding_model = embedding_model
        self.alpha, self.beta, self.gamma = self._validate_weights(
            weights or self.DEFAULT_WEIGHTS
        )
        self.lexical_bonus = max(0.0, float(lexical_bonus))
        self.link_top_k = max(1, int(link_top_k))
        self.allow_unresolved_nexthop = allow_unresolved_nexthop

    def score(
        self,
        candidates: List[BridgeCandidate],
        bridge_query: str,
        evidence_sentences: List[str] | None = None,
        next_hop_query: str | None = None,
    ) -> List[BridgeScoredCandidate]:
        """Score candidates and return them sorted by descending utility."""
        if not candidates:
            return []

        # Filter out empty candidate texts but preserve candidate object mapping.
        valid_pairs = [(idx, c) for idx, c in enumerate(candidates) if (c.text or "").strip()]
        if not valid_pairs:
            return []

        valid_indices = [idx for idx, _ in valid_pairs]
        valid_candidates = [c for _, c in valid_pairs]
        cand_texts = [c.text.strip() for c in valid_candidates]

        # Encode candidates
        cand_embs = self._safe_encode(cand_texts)
        if cand_embs.size == 0:
            logger.warning("BridgeUtilityScorer: candidate embedding failed; returning empty result.")
            return []

        num_candidates = len(valid_candidates)

        # Rel(d, q_b): always active
        bridge_emb = self._safe_encode_single(bridge_query)
        rel_scores = self._safe_cosine_scores(cand_embs, bridge_emb)

        # Link(d, E_t): active only when evidence exists and is encodable
        evidence_sentences = [s.strip() for s in (evidence_sentences or []) if (s or "").strip()]
        link_active = False
        link_scores = np.zeros(num_candidates, dtype=np.float32)

        if evidence_sentences:
            ev_embs = self._safe_encode(evidence_sentences)
            if ev_embs.size > 0:
                link_active = True
                # Candidate-to-evidence similarity matrix: [num_candidates, num_evidence]
                sim_matrix = np.dot(cand_embs, ev_embs.T)
                if sim_matrix.ndim == 2 and sim_matrix.shape[1] > 0:
                    k = min(self.link_top_k, sim_matrix.shape[1])
                    if k == 1:
                        link_scores = np.max(sim_matrix, axis=1)
                    else:
                        # Mean of top-k similarities is more robust than a plain evidence mean vector
                        topk = np.partition(sim_matrix, -k, axis=1)[:, -k:]
                        link_scores = np.mean(topk, axis=1)

        # NextHop(d): active only when next hop looks concrete / resolved
        nexthop_active = False
        nexthop_scores = np.zeros(num_candidates, dtype=np.float32)

        if next_hop_query and self._should_use_nexthop(next_hop_query):
            nh_emb = self._safe_encode_single(next_hop_query)
            if nh_emb.size > 0:
                nexthop_active = True
                nexthop_scores = self._safe_cosine_scores(cand_embs, nh_emb)

        # Small lexical overlap bonus for exact bridge/entity anchoring
        lexical_scores = self._lexical_overlap_scores(
            candidate_texts=cand_texts,
            bridge_query=bridge_query,
            next_hop_query=next_hop_query if nexthop_active else None,
        )

        # Renormalize weights across active components only
        a, b, g = self._active_weights(
            rel_active=True,
            link_active=link_active,
            nexthop_active=nexthop_active,
        )

        utilities = (
            a * rel_scores
            + b * link_scores
            + g * nexthop_scores
            + self.lexical_bonus * lexical_scores
        )

        results: List[BridgeScoredCandidate] = []
        for i, cand in enumerate(valid_candidates):
            results.append(
                BridgeScoredCandidate(
                    text=cand.text,
                    chunk_id=cand.chunk_id,
                    utility=float(utilities[i]),
                    rel_score=float(rel_scores[i]),
                    link_score=float(link_scores[i]),
                    nexthop_score=float(nexthop_scores[i]),
                    lexical_score=float(lexical_scores[i]),
                )
            )

        results.sort(key=lambda r: r.utility, reverse=True)
        return results

    # ── Weight handling ────────────────────────────────────────────────────

    @staticmethod
    def _validate_weights(weights: Sequence[float]) -> Tuple[float, float, float]:
        if len(weights) != 3:
            raise ValueError("weights must be a tuple/list of length 3: (alpha, beta, gamma)")

        try:
            alpha, beta, gamma = (float(weights[0]), float(weights[1]), float(weights[2]))
        except Exception as e:
            raise ValueError(f"weights must be numeric: {e}") from e

        if alpha < 0 or beta < 0 or gamma < 0:
            raise ValueError("weights must be non-negative")

        s = alpha + beta + gamma
        if s <= 0:
            raise ValueError("at least one weight must be positive")

        return alpha / s, beta / s, gamma / s

    def _active_weights(
        self,
        rel_active: bool,
        link_active: bool,
        nexthop_active: bool,
    ) -> Tuple[float, float, float]:
        alpha = self.alpha if rel_active else 0.0
        beta = self.beta if link_active else 0.0
        gamma = self.gamma if nexthop_active else 0.0

        s = alpha + beta + gamma
        if s <= 0:
            # Rel should always be active, but keep a safe fallback.
            return 1.0, 0.0, 0.0

        return alpha / s, beta / s, gamma / s

    # ── Embedding helpers ─────────────────────────────────────────────────

    def _safe_encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        try:
            embs = self.embedding_model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            arr = np.asarray(embs, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim != 2:
                raise ValueError(f"Unexpected embedding shape: {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError("Embedding output contains NaN/Inf")
            return arr
        except Exception as e:
            logger.warning("BridgeUtilityScorer.encode failed: %s", e)
            return np.zeros((0, 0), dtype=np.float32)

    def _safe_encode_single(self, text: str) -> np.ndarray:
        text = (text or "").strip()
        if not text:
            return np.zeros((0,), dtype=np.float32)

        arr = self._safe_encode([text])
        if arr.size == 0:
            return np.zeros((0,), dtype=np.float32)
        return arr[0]

    @staticmethod
    def _safe_cosine_scores(cand_embs: np.ndarray, query_emb: np.ndarray) -> np.ndarray:
        if cand_embs.size == 0 or query_emb.size == 0:
            return np.zeros(cand_embs.shape[0] if cand_embs.ndim == 2 else 0, dtype=np.float32)
        return np.dot(cand_embs, query_emb)

    # ── Next-hop usage control ────────────────────────────────────────────

    def _should_use_nexthop(self, next_hop_query: str) -> bool:
        if self.allow_unresolved_nexthop:
            return True
        return not self._looks_unresolved(next_hop_query)

    @staticmethod
    def _looks_unresolved(text: str) -> bool:
        t = text.strip().lower()
        # Conservative: skip next-hop similarity if the query still has obvious deictic refs.
        return bool(
            re.search(
                r"\b(that|this|those|these|same)\s+"
                r"(author|writer|director|publisher|company|country|city|person|actor|character|detective|band|film|book)\b",
                t,
            )
        )

    # ── Lexical overlap ───────────────────────────────────────────────────

    def _lexical_overlap_scores(
        self,
        candidate_texts: List[str],
        bridge_query: str,
        next_hop_query: Optional[str] = None,
    ) -> np.ndarray:
        bridge_terms = self._content_terms(bridge_query)
        next_terms = self._content_terms(next_hop_query) if next_hop_query else set()

        # Emphasize bridge terms, lightly include next-hop terms if active.
        anchor_terms = set(bridge_terms)
        if next_terms:
            anchor_terms |= next_terms

        if not anchor_terms:
            return np.zeros(len(candidate_texts), dtype=np.float32)

        scores = np.zeros(len(candidate_texts), dtype=np.float32)
        for i, text in enumerate(candidate_texts):
            cand_terms = self._content_terms(text)
            if not cand_terms:
                continue

            overlap = len(anchor_terms & cand_terms)
            # Normalize by query-side term count to keep the bonus bounded
            scores[i] = overlap / max(1, len(anchor_terms))

        return scores

    @staticmethod
    def _content_terms(text: Optional[str]) -> set[str]:
        if not text:
            return set()

        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’-]*", text.lower())
        stopwords = {
            "the", "a", "an", "of", "for", "to", "in", "on", "at", "by", "with",
            "and", "or", "is", "was", "were", "are", "be", "been", "being",
            "that", "this", "these", "those", "same", "it", "its", "his", "her",
            "their", "from", "as", "into", "what", "which", "who", "whom",
            "when", "where", "why", "how", "did", "does", "do"
        }
        return {t for t in tokens if t not in stopwords}