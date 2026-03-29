"""Read chunk tool - retrieve and summarize document content (hybrid score rank + strong/weak merge)."""

import json
import logging
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

from arag.tools.base import BaseTool
from arag.tools.prompts import prompt_decide_alpha_dat_style
from arag.tools.semantic_search import SemanticSearchTool

# 无 semantic 索引时，read_chunk 独占嵌入调用，与并发 worker 串行化
_read_chunk_embed_fallback_lock = threading.Lock()

if TYPE_CHECKING:
    from arag.core.context import AgentContext
    from arag.core.llm import LLMClient
    from sentence_transformers import SentenceTransformer

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False

logger = logging.getLogger(__name__)


def compute_alpha_from_scores(bm25_score: int, semantic_score: int) -> float:
    """
    DAT 风格分数 → α：用相对贡献比例，并向 0.5 收缩，避免一边 5 分另一边非 5 时把 α 钉死在 0/1。
    """
    try:
        b = float(max(0, min(5, int(round(float(bm25_score))))))
        s = float(max(0, min(5, int(round(float(semantic_score))))))
    except (TypeError, ValueError):
        return 0.5
    if b <= 0.0 and s <= 0.0:
        return 0.5
    ratio = s / (b + s)
    # 收缩：ratio∈[0,1] 映射到以 0.5 为中心的较窄区间，保留方向但不过度压死某一通道
    shrink = 0.5
    alpha = 0.5 + (1.0 - shrink) * (ratio - 0.5)
    return float(round(max(0.22, min(0.78, alpha)), 3))


def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """从模型回复中取出第一个 JSON object。"""
    if not text:
        return None
    s = text.strip()
    if "```" in s:
        parts = re.split(r"```(?:json)?\s*", s, flags=re.IGNORECASE)
        for p in parts:
            p = p.strip()
            if p.startswith("{"):
                s = p
                break
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(s[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _clamp_effectiveness_score(val: Any, field: str) -> Optional[int]:
    try:
        v = int(round(float(val)))
    except (TypeError, ValueError):
        logger.warning("[read_chunk] invalid %s in alpha JSON: %r", field, val)
        return None
    if v < 0 or v > 5:
        logger.warning("[read_chunk] %s out of 0..5, clamping: %s", field, v)
        return max(0, min(5, v))
    return v


def _tokenize_alnum(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _norm_to_01_with_bounds(val: float, lo: float, hi: float) -> float:
    """用全库（或其它固定）上下界把单点原始分映射到 [0,1]，避免在小候选集上重算分布。"""
    if hi <= lo:
        return 0.5
    x = (float(val) - lo) / (hi - lo)
    return float(max(0.0, min(1.0, x)))


def _bm25_raw_scores(
    query: str,
    doc_texts: List[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Okapi BM25 score per document; same tokenization for query and docs."""
    corpus = [_tokenize_alnum(t) for t in doc_texts]
    q_terms = _tokenize_alnum(query)
    n_docs = len(corpus)
    scores = np.zeros(n_docs, dtype=float)
    if not q_terms or n_docs == 0:
        return scores

    doc_freq: Dict[str, int] = {}
    for doc in corpus:
        for t in set(doc):
            doc_freq[t] = doc_freq.get(t, 0) + 1

    dl = np.array([len(d) for d in corpus], dtype=float)
    avgdl = float(np.mean(dl)) if n_docs else 0.0
    if avgdl <= 0:
        return scores

    idf: Dict[str, float] = {}
    for t in set(q_terms):
        df = doc_freq.get(t, 0)
        idf[t] = float(np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0))

    for i, doc in enumerate(corpus):
        if not doc:
            continue
        tf: Dict[str, int] = {}
        for w in doc:
            tf[w] = tf.get(w, 0) + 1
        dl_i = len(doc)
        s = 0.0
        for t in q_terms:
            f = tf.get(t, 0)
            if f == 0:
                continue
            denom = f + k1 * (1.0 - b + b * (dl_i / avgdl))
            s += idf.get(t, 0.0) * f * (k1 + 1.0) / denom
        scores[i] = s
    return scores


class ReadChunkTool(BaseTool):
    """Read and summarize multiple chunks: hybrid relevance → strong/weak (τ = s₁ − kσ) → merge."""

    def __init__(
        self,
        chunks_file: str,
        llm_client: "LLMClient",
        embedding_model: "SentenceTransformer",
        strong_weak_k: float = 0.5,
        hybrid_alpha: float = 0.5,
        semantic_search_tool: Optional["SemanticSearchTool"] = None,
    ):
        self.chunks_file = chunks_file
        self.llm_client = llm_client
        self.embedding_model = embedding_model
        # 与 SemanticSearch 共用同一模型实例；若传入工具则用语料库句向量索引算语义分，避免对全文重复 encode
        self._semantic_search = semantic_search_tool
        self.strong_weak_k = float(strong_weak_k)
        self.hybrid_alpha_constructor = float(max(0.0, min(1.0, hybrid_alpha)))
        env_alpha = os.getenv("READ_CHUNK_HYBRID_ALPHA")
        if env_alpha is not None and str(env_alpha).strip() != "":
            self._fixed_hybrid_alpha: Optional[float] = float(
                max(0.0, min(1.0, float(env_alpha)))
            )
        else:
            self._fixed_hybrid_alpha = None
        self._embed_batch_size = max(
            1, int(os.getenv("READ_CHUNK_EMBED_BATCH", "32"))
        )
        self._alpha_judge_max_chars = max(
            500, int(os.getenv("READ_CHUNK_ALPHA_JUDGE_MAX_CHARS", "8000"))
        )
        self._last_alpha_meta: Dict[str, Any] = {}

        self.chunks = self._load_chunks()
        self.chunks_dict = {c["id"]: c["text"] for c in self.chunks}

        if not HAS_TIKTOKEN:
            raise ImportError("tiktoken required. Install: pip install tiktoken")
        self.tokenizer = tiktoken.encoding_for_model("gpt-4o")

    @property
    def _embed_lock(self):
        if self._semantic_search is not None:
            return SemanticSearchTool._embedding_lock
        return _read_chunk_embed_fallback_lock

    def _load_chunks(self) -> List[Dict[str, Any]]:
        with open(self.chunks_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if data and isinstance(data[0], dict):
            return data

        chunks = []
        for item in data:
            if isinstance(item, str):
                parts = item.split(":", 1)
                if len(parts) == 2:
                    chunks.append({"id": parts[0], "text": parts[1]})
        return chunks

    @property
    def name(self) -> str:
        return "read_chunk"

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "read_chunk",
                "description": """Read the complete content of document chunks by their IDs.

This tool returns the full text of the specified chunks, allowing you to examine the complete context and details that are not visible in search snippets.

IMPORTANT: Search results (keyword_search and semantic_search) only show abbreviated snippets marked with "..." - they are NOT sufficient for answering questions. You MUST use read_chunk to get the full content before formulating your answer.

STRATEGY:
- Always read promising chunks identified by your searches
- Make sure to read the most relevant chunks to gather complete information
- If information seems incomplete or truncated, read adjacent chunks (± 1)
- Reading full text is essential for accurate answers

Note: Previously read chunks will be marked as already seen to avoid redundant information.""",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "The original user query or current research question. "
                                "Used for BM25 + embedding: hybrid scores use full-corpus BM25/semantic scales; "
                                "dynamic α comes from DAT scores on the BM25-top1 vs semantic-top1 within this call's chunk_ids "
                                "(unless READ_CHUNK_HYBRID_ALPHA is set)."
                            ),
                        },
                        "chunk_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of chunk IDs to retrieve (e.g., ['0', '24', '172'])",
                        },
                    },
                    "required": ["query", "chunk_ids"],
                },
            },
        }

    def _corpus_ids_and_texts(self) -> Tuple[List[str], List[str]]:
        ids = [str(c["id"]) for c in self.chunks]
        texts = [str(c.get("text") or "") for c in self.chunks]
        return ids, texts

    def _chunk_semantic_scores_from_index(
        self, query: str, chunk_ids: List[str]
    ) -> np.ndarray:
        """
        使用 semantic_search 已建好的句向量矩阵：只 encode(query)，不对 chunk 全文再编码。
        每个 chunk 的分数取该 chunk 下所有句子的相似度最大值（与 semantic_search 聚合方式一致）。
        """
        st = self._semantic_search
        if st is None:
            raise RuntimeError("semantic_search_tool required for index-based scoring")
        with self._embed_lock:
            q_emb = self.embedding_model.encode(
                query, normalize_embeddings=True, show_progress_bar=False
            )
        qv = np.asarray(q_emb, dtype=float).ravel()
        sims = np.dot(st.embeddings, qv)
        best: Dict[str, float] = {}
        stc = st.sentence_to_chunk
        n = min(len(sims), len(stc))
        for i in range(n):
            key = str(stc[i])
            s = float(sims[i])
            prev = best.get(key)
            if prev is None or s > prev:
                best[key] = s
        return np.array(
            [float(best.get(str(cid), 0.0)) for cid in chunk_ids], dtype=float
        )

    def _corpus_semantic_raw_by_encoding(
        self, query: str, doc_texts: List[str]
    ) -> np.ndarray:
        """无索引时对文档全文批量 encode（仅 query + 各 doc 各一次）。"""
        if not doc_texts:
            return np.zeros(0, dtype=float)
        with self._embed_lock:
            q_emb = self.embedding_model.encode(
                query, normalize_embeddings=True, show_progress_bar=False
            )
            qv = np.asarray(q_emb, dtype=float).ravel()
            parts: List[np.ndarray] = []
            bs = self._embed_batch_size
            for i in range(0, len(doc_texts), bs):
                batch = doc_texts[i : i + bs]
                emb = self.embedding_model.encode(
                    batch,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                parts.append(np.asarray(emb, dtype=float))
        doc_embs = np.vstack(parts)
        return np.dot(doc_embs, qv)

    def _corpus_semantic_raw(
        self, query: str, corpus_ids: List[str], corpus_texts: List[str]
    ) -> np.ndarray:
        if self._semantic_search is not None:
            return self._chunk_semantic_scores_from_index(query, corpus_ids)
        return self._corpus_semantic_raw_by_encoding(query, corpus_texts)

    def _llm_generate_hybrid_alpha(
        self,
        query: str,
        kw_id: str,
        kw_text: str,
        sem_id: str,
        sem_text: str,
    ) -> Tuple[Optional[float], Dict[str, Any]]:
        """
        DAT 风格：模型对 BM25 top-1 / 语义 top-1 各打 0–5 分（JSON），再按规则算 α。
        """
        lim = self._alpha_judge_max_chars
        extra: Dict[str, Any] = {}

        def _clip(t: str) -> str:
            t = t or ""
            if len(t) <= lim:
                return t
            return t[: lim - 1] + "…\n\n[truncated]"

        bm25_block = f"Chunk ID: {kw_id}\n{_clip(kw_text)}"
        sem_block = f"Chunk ID: {sem_id}\n{_clip(sem_text)}"
        user = prompt_decide_alpha_dat_style(query, bm25_block, sem_block)

        messages = [{"role": "user", "content": user}]
        try:
            response_text, _ = self.llm_client.generate(
                messages=messages, temperature=0.0
            )
            obj = _extract_first_json_object(response_text or "")
            if not isinstance(obj, dict):
                logger.warning("[read_chunk] alpha DAT: no JSON object in response")
                return None, extra

            bs = _clamp_effectiveness_score(obj.get("bm25_score"), "bm25_score")
            ss = _clamp_effectiveness_score(obj.get("semantic_score"), "semantic_score")
            if bs is None or ss is None:
                return None, extra

            extra["bm25_effectiveness_score"] = bs
            extra["semantic_effectiveness_score"] = ss
            extra["alpha_dat_reason"] = str(obj.get("reason", ""))[:2000]

            alpha = compute_alpha_from_scores(bs, ss)
            alpha = float(max(0.0, min(1.0, alpha)))
            return alpha, extra
        except Exception as e:
            logger.warning("[read_chunk] LLM hybrid alpha (DAT) failed: %s", e)
            return None, extra

    def _resolve_hybrid_alpha(
        self,
        query: str,
        chunks_data: List[Dict[str, str]],
        corpus_ids: List[str],
        corpus_texts: List[str],
        raw_bm25_full: np.ndarray,
        raw_sem_full: np.ndarray,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        在当前 read_chunk 候选集内：BM25 最高分 chunk 与语义最高分 chunk 作为 DAT 对；
        全库原始分由调用方事先算好并传入。设置 READ_CHUNK_HYBRID_ALPHA 时返回固定值。
        """
        meta: Dict[str, Any] = {
            "hybrid_alpha_mode": "fixed_env",
            "keyword_top1_id": None,
            "semantic_top1_id": None,
        }
        if self._fixed_hybrid_alpha is not None:
            return self._fixed_hybrid_alpha, meta

        if not corpus_ids or raw_bm25_full.size != len(corpus_ids):
            return self.hybrid_alpha_constructor, meta
        if raw_sem_full.shape[0] != len(corpus_ids):
            return self.hybrid_alpha_constructor, meta

        meta["hybrid_alpha_mode"] = "llm_dat_scores_candidate_top1_pair"
        id_to_idx = {str(corpus_ids[i]): i for i in range(len(corpus_ids))}
        cand_idxs: List[int] = []
        for c in chunks_data:
            cid = str(c["id"])
            if cid in id_to_idx:
                cand_idxs.append(id_to_idx[cid])
        if not cand_idxs:
            meta["hybrid_alpha_mode"] = "no_candidate_in_corpus_map"
            return self.hybrid_alpha_constructor, meta

        if len(cand_idxs) == 1:
            only_i = cand_idxs[0]
            meta["hybrid_alpha_mode"] = "single_candidate_balanced"
            meta["keyword_top1_id"] = corpus_ids[only_i]
            meta["semantic_top1_id"] = corpus_ids[only_i]
            return 0.5, meta

        bm25_cand = raw_bm25_full[np.array(cand_idxs, dtype=int)]
        sem_cand = raw_sem_full[np.array(cand_idxs, dtype=int)]
        kw_local = int(np.argmax(bm25_cand))
        sem_local = int(np.argmax(sem_cand))
        kw_i = cand_idxs[kw_local]
        sem_i = cand_idxs[sem_local]

        meta["keyword_top1_id"] = corpus_ids[kw_i]
        meta["semantic_top1_id"] = corpus_ids[sem_i]

        if kw_i == sem_i:
            meta["hybrid_alpha_mode"] = "same_candidate_top1_balanced"
            return 0.5, meta

        kw_text = corpus_texts[kw_i]
        sem_text = corpus_texts[sem_i]
        generated, dat_extra = self._llm_generate_hybrid_alpha(
            query, corpus_ids[kw_i], kw_text, corpus_ids[sem_i], sem_text
        )
        meta.update(dat_extra)
        if generated is None:
            logger.warning(
                "[read_chunk] LLM alpha (DAT) unusable, fallback hybrid_alpha=%s",
                self.hybrid_alpha_constructor,
            )
            meta["hybrid_alpha_mode"] = "llm_dat_fallback_constructor"
            return self.hybrid_alpha_constructor, meta

        return generated, meta

    def _step2_hybrid_scores(
        self, query: str, chunks_data: List[Dict[str, str]]
    ) -> List[Tuple[Dict[str, str], float]]:
        """
        全库上算 BM25 与语义原始分，用全库 min/max 将各候选映射到 [0,1] 后再线性混合（避免仅在候选集内重算 BM25 / min-max）。
        α 由当前候选集内的 BM25-top1 与语义-top1 的 DAT 分数决定。
        """
        if not chunks_data:
            return []

        corpus_ids, corpus_texts = self._corpus_ids_and_texts()
        if not corpus_ids:
            return []

        raw_bm25_full = _bm25_raw_scores(query, corpus_texts)
        try:
            raw_sem_full = self._corpus_semantic_raw(query, corpus_ids, corpus_texts)
        except Exception as e:
            logger.warning("[read_chunk] full-corpus semantic scores failed: %s", e)
            raw_sem_full = np.zeros(len(corpus_ids), dtype=float)

        if raw_sem_full.shape[0] != len(corpus_ids):
            raw_sem_full = np.zeros(len(corpus_ids), dtype=float)

        alpha, meta = self._resolve_hybrid_alpha(
            query,
            chunks_data,
            corpus_ids,
            corpus_texts,
            raw_bm25_full,
            raw_sem_full,
        )
        self._last_alpha_meta = dict(meta)
        self._last_alpha_meta["hybrid_alpha_effective"] = alpha

        bm25_lo = float(np.min(raw_bm25_full))
        bm25_hi = float(np.max(raw_bm25_full))
        sem_lo = float(np.min(raw_sem_full))
        sem_hi = float(np.max(raw_sem_full))

        id_to_idx = {str(corpus_ids[i]): i for i in range(len(corpus_ids))}
        hybrid = np.zeros(len(chunks_data), dtype=float)
        for i, c in enumerate(chunks_data):
            idx = id_to_idx.get(str(c["id"]))
            if idx is None:
                hybrid[i] = 0.0
                continue
            bm25_n = _norm_to_01_with_bounds(
                float(raw_bm25_full[idx]), bm25_lo, bm25_hi
            )
            sem_n = _norm_to_01_with_bounds(
                float(raw_sem_full[idx]), sem_lo, sem_hi
            )
            hybrid[i] = alpha * sem_n + (1.0 - alpha) * bm25_n

        order = list(np.argsort(-hybrid))
        ranked = [
            (chunks_data[i]["id"], round(float(hybrid[i]), 4)) for i in order
        ]
        logger.debug(
            "[read_chunk] step2_hybrid: alpha=%.4f kw_top1=%s sem_top1=%s mode=%s order=%s",
            alpha,
            meta.get("keyword_top1_id"),
            meta.get("semantic_top1_id"),
            meta.get("hybrid_alpha_mode"),
            ranked,
        )
        return [(chunks_data[i], float(hybrid[i])) for i in order]

    def _step3_split_strong_weak(
        self, scored_chunks: List[Tuple[Dict[str, str], float]]
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], float]:
        """
        τ = s₁ − k·σ，s₁ 为当前候选最高 hybrid 分，σ 为候选 hybrid 分的标准差，k = strong_weak_k。
        strong: s_i ≥ τ；weak: s_i < τ。
        """
        if not scored_chunks:
            return [], [], 0.0

        scores = np.array([s for _, s in scored_chunks], dtype=float)
        s1 = float(np.max(scores))
        sigma = float(np.std(scores))
        if not np.isfinite(sigma):
            sigma = 0.0
        k = self.strong_weak_k
        tau = s1 - k * sigma

        strong: List[Dict[str, str]] = []
        weak: List[Dict[str, str]] = []
        for chunk, score in scored_chunks:
            if score >= tau:
                strong.append(chunk)
            else:
                weak.append(chunk)

        logger.debug(
            "[read_chunk] step3_strong_weak: k=%.3f s1=%.4f sigma=%.4f tau=%.4f | "
            "n_strong=%d n_weak=%d strong_ids=%s weak_ids=%s",
            k,
            s1,
            sigma,
            tau,
            len(strong),
            len(weak),
            [c["id"] for c in strong],
            [c["id"] for c in weak],
        )
        return strong, weak, tau

    def _step4_merge_weak(self, query: str, weak_chunks: List[Dict[str, str]]) -> str:
        """Step 4: Symmetric merge of all weak chunks into a single weak_evidence."""
        if not weak_chunks:
            return ""

        combined_weak_text = "\n\n".join(
            [f"--- Chunk {c['id']} ---\n{c['text']}" for c in weak_chunks]
        )

        prompt = f"""You are an expert researcher. I have a query and a set of lower-relevance document chunks ('weak chunks', below a relevance threshold).
Please synthesize these weak chunks into a single, concise 'weak_evidence' summary that captures any information that MIGHT be useful for the query, removing redundancies.

Query: "{query}"

Weak Chunks:
{combined_weak_text}

Provide ONLY the synthesized weak_evidence summary."""

        messages = [{"role": "user", "content": prompt}]
        try:
            response_text, _ = self.llm_client.generate(messages=messages, temperature=0.0)
            return response_text.strip()
        except Exception as e:
            logger.error("Error in step 4 merge_weak: %s", e)
            return "Failed to synthesize weak evidence."

    def _step5_merge_strong_with_weak(
        self,
        query: str,
        strong_chunks: List[Dict[str, str]],
        weak_evidence: str,
    ) -> str:
        """Step 5: Asymmetric merge of strong chunks anchored with weak_evidence."""
        if not strong_chunks:
            return weak_evidence

        strong_text = "\n\n".join(
            [f"--- Strong Chunk {c['id']} ---\n{c['text']}" for c in strong_chunks]
        )

        prompt = f"""You are an expert at synthesizing context for a research query.
You are given a core set of highly relevant 'strong chunks', and a synthesized 'weak_evidence' summary that contains peripheral but potentially useful context.

Your task is to integrate the weak_evidence into the strong chunks to produce a final, comprehensive, and well-structured evidence text that best answers the query.
Preserve specific details, entities, and citations from the strong chunks. Interpolate the weak_evidence where it adds context, bridges gaps, or provides alternative perspectives.

Query: "{query}"

Strong Chunks:
{strong_text}

Weak Evidence:
{weak_evidence}

Provide the final synthesized evidence text. Make it factual and directly useful for answering the query."""

        messages = [{"role": "user", "content": prompt}]
        try:
            response_text, _ = self.llm_client.generate(messages=messages, temperature=0.0)
            return response_text.strip()
        except Exception as e:
            logger.error("Error in step 5 merge_strong: %s", e)
            return strong_text

    def execute(
        self,
        context: "AgentContext",
        query: str = None,
        chunk_ids: List[str] = None,
        chunk_id: str = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Read chunks and summarize via hybrid-score rank + strong/weak merge pipeline.

        Args:
            context: Agent execution context
            query: The research query
            chunk_ids: List of chunk IDs to read
            chunk_id: Single chunk ID (for backward compatibility)
        """
        if not query:
            return "Error: Missing 'query' argument required for read_chunk summarization.", {
                "error": "missing_query"
            }

        if chunk_ids is None:
            if chunk_id is not None:
                chunk_ids = [str(chunk_id)]
            else:
                return "Error: No chunk IDs provided", {"retrieved_tokens": 0}

        chunk_ids = [str(cid) for cid in chunk_ids]

        chunks_data = []
        new_chunks_read = []
        already_read = []

        for cid in chunk_ids:
            if context.is_chunk_read(cid):
                already_read.append(cid)
            else:
                context.mark_chunk_as_read(cid)
                new_chunks_read.append(cid)

            if cid in self.chunks_dict:
                chunks_data.append({"id": cid, "text": self.chunks_dict[cid]})

        if not chunks_data:
            return f"No chunks found for IDs: {chunk_ids}", {"retrieved_tokens": 0}

        self._last_alpha_meta = {}

        if len(chunks_data) == 1:
            chunk = chunks_data[0]
            final_evidence = f"[Chunk {chunk['id']}]\n{chunk['text']}"
            total_tokens = len(self.tokenizer.encode(final_evidence))

            context.add_retrieval_log(
                tool_name="read_chunk",
                tokens=total_tokens,
                metadata={
                    "query": query,
                    "chunk_ids_requested": chunk_ids,
                    "pipeline_skipped": True,
                    "new_chunks_read": new_chunks_read,
                    "already_read": already_read,
                },
            )
            return final_evidence, {
                "retrieved_tokens": total_tokens,
                "new_chunks_count": len(new_chunks_read),
                "already_read_count": len(already_read),
            }

        try:
            scored_chunks = self._step2_hybrid_scores(query, chunks_data)
            strong_chunks, weak_chunks, threshold = self._step3_split_strong_weak(
                scored_chunks
            )
            weak_evidence = self._step4_merge_weak(query, weak_chunks)
            final_evidence = self._step5_merge_strong_with_weak(
                query, strong_chunks, weak_evidence
            )

            tool_result = (
                f"--- Synthesized Evidence from Chunks: {', '.join([c['id'] for c in chunks_data])} ---\n\n"
                f"{final_evidence}"
            )
            total_tokens = len(self.tokenizer.encode(tool_result))

        except Exception as e:
            logger.exception(
                "[read_chunk] pipeline failed: %s — falling back to raw concatenation", e
            )
            tool_result = "\n".join([f"[Chunk {c['id']}]\n{c['text']}" for c in chunks_data])
            total_tokens = len(self.tokenizer.encode(tool_result))
            strong_chunks = chunks_data
            weak_chunks = []
            threshold = 0.0

        alpha_meta = dict(self._last_alpha_meta)
        eff_alpha = alpha_meta.get(
            "hybrid_alpha_effective",
            self.hybrid_alpha_constructor,
        )

        meta_base = {
            "query": query,
            "chunk_ids_requested": chunk_ids,
            "strong_weak_threshold": threshold,
            "hybrid_alpha": eff_alpha,
            "hybrid_alpha_mode": alpha_meta.get("hybrid_alpha_mode"),
            "keyword_top1_id": alpha_meta.get("keyword_top1_id"),
            "semantic_top1_id": alpha_meta.get("semantic_top1_id"),
            "strong_count": len(strong_chunks),
            "weak_count": len(weak_chunks),
            "new_chunks_read": new_chunks_read,
            "already_read": already_read,
        }
        for _k in (
            "bm25_effectiveness_score",
            "semantic_effectiveness_score",
            "alpha_dat_reason",
        ):
            if _k in alpha_meta:
                meta_base[_k] = alpha_meta[_k]

        context.add_retrieval_log(
            tool_name="read_chunk",
            tokens=total_tokens,
            metadata=meta_base,
        )

        tool_log = {
            "retrieved_tokens": total_tokens,
            "new_chunks_count": len(new_chunks_read),
            "already_read_count": len(already_read),
            "strong_weak_threshold": threshold,
            "hybrid_alpha": eff_alpha,
            "hybrid_alpha_mode": alpha_meta.get("hybrid_alpha_mode"),
            "keyword_top1_id": alpha_meta.get("keyword_top1_id"),
            "semantic_top1_id": alpha_meta.get("semantic_top1_id"),
            "bm25_effectiveness_score": alpha_meta.get("bm25_effectiveness_score"),
            "semantic_effectiveness_score": alpha_meta.get("semantic_effectiveness_score"),
            "alpha_dat_reason": alpha_meta.get("alpha_dat_reason"),
            "strong_chunks": [c["id"] for c in strong_chunks],
            "weak_chunks": [c["id"] for c in weak_chunks],
        }

        return tool_result, tool_log
