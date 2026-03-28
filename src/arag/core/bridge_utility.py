"""Bridge utility scorer for ARAG.

Scores candidate evidence sentences for their *bridge utility* — how useful
they are for completing a bridge gap in a multi-hop reasoning chain.

This corresponds to research.md RP2-Module 4 (桥接效用打分器):
    u(d) = α · Rel(d, q_b) + β · Link(d, E_t) + γ · NextHop(d)

The three scoring components:
  - Rel:     cosine similarity of candidate to the bridge gap query.
  - Link:    cosine similarity of candidate to the mean of existing evidence
             (measures consistency with the known reasoning chain).
  - NextHop: cosine similarity of candidate to the *next* sub-query in the
             anchored list, measuring whether the candidate can help reach
             the next hop.

Note: evidence.py already applies a similar weighted formula *during* evidence
extraction (inline in EvidenceBuilder).  This module provides a standalone
scorer that can be called at any point — e.g. to re-rank search candidates
before deciding which chunks to read.
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "chunk_id": self.chunk_id,
            "utility": round(self.utility, 4),
            "rel_score": round(self.rel_score, 4),
            "link_score": round(self.link_score, 4),
            "nexthop_score": round(self.nexthop_score, 4),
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

    DEFAULT_WEIGHTS = (0.5, 0.2, 0.3)  # α, β, γ

    def __init__(
        self,
        embedding_model,
        weights: tuple[float, float, float] | None = None,
    ):
        self.embedding_model = embedding_model
        self.alpha, self.beta, self.gamma = weights or self.DEFAULT_WEIGHTS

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

        cand_texts = [c.text for c in candidates]
        cand_embs = self.embedding_model.encode(
            cand_texts, normalize_embeddings=True, show_progress_bar=False
        )

        # Rel(d, q_b)
        bridge_emb = self.embedding_model.encode(
            [bridge_query], normalize_embeddings=True, show_progress_bar=False
        )[0]
        rel_scores = np.dot(cand_embs, bridge_emb)

        # Link(d, E_t)
        if evidence_sentences:
            ev_embs = self.embedding_model.encode(
                evidence_sentences, normalize_embeddings=True, show_progress_bar=False
            )
            mean_ev = np.mean(ev_embs, axis=0)
            norm = np.linalg.norm(mean_ev)
            if norm > 0:
                mean_ev = mean_ev / norm
            link_scores = np.dot(cand_embs, mean_ev)
        else:
            link_scores = np.zeros(len(candidates))

        # NextHop(d)
        if next_hop_query:
            nh_emb = self.embedding_model.encode(
                [next_hop_query], normalize_embeddings=True, show_progress_bar=False
            )[0]
            nexthop_scores = np.dot(cand_embs, nh_emb)
        else:
            nexthop_scores = np.zeros(len(candidates))

        utilities = (
            self.alpha * rel_scores
            + self.beta * link_scores
            + self.gamma * nexthop_scores
        )

        results = []
        for i, cand in enumerate(candidates):
            results.append(BridgeScoredCandidate(
                text=cand.text,
                chunk_id=cand.chunk_id,
                utility=float(utilities[i]),
                rel_score=float(rel_scores[i]),
                link_score=float(link_scores[i]),
                nexthop_score=float(nexthop_scores[i]),
            ))

        results.sort(key=lambda r: r.utility, reverse=True)
        return results
