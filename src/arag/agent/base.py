"""Base agent implementation for ARAG."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

import tiktoken

from arag.core.bridge_query_generator import BridgeQueryGenerator
from arag.core.context import AgentContext
from arag.core.coverage import CoverageScorer
from arag.core.decomposer import SubqueryDecomposer
from arag.core.entity_extractor import BridgeEntityExtractor
from arag.core.gap_aware_expander import GapAwareExpander
from arag.core.llm import LLMClient
from arag.core.repair import GapClassifier
from arag.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class BaseAgent:
    """Base agent with tool calling capabilities."""

    def __init__(
        self,
        llm_client: LLMClient,
        tools: ToolRegistry,
        system_prompt: str | None = None,
        max_loops: int = 10,
        max_token_budget: int = 128000,
        min_search_rounds: int = 2,
        verbose: bool = False,
    ):
        self.llm = llm_client
        self.tools = tools
        self.system_prompt = system_prompt or "You are a helpful assistant."
        self.max_loops = max_loops
        self.max_token_budget = max_token_budget
        self.min_search_rounds = min_search_rounds
        self.verbose = verbose
        self.tokenizer = tiktoken.encoding_for_model("gpt-4o")

    def _calculate_message_tokens(self, messages: List[Dict[str, Any]]) -> int:
        total = len(self.tokenizer.encode(self.system_prompt))
        for msg in messages:
            content = msg.get("content", "")
            if content:
                total += len(self.tokenizer.encode(str(content)))
        return total

    def _force_final_answer(
        self,
        messages: List[Dict[str, Any]],
        context: AgentContext,
        total_cost: float,
        reason: str,
    ) -> tuple[str, float]:
        """Force the model to give a final answer when limits are reached."""
        unresolved_lines: List[str] = []
        for idx, sq in enumerate(getattr(context, "original_subqueries", []) or []):
            try:
                resolved = context.get_resolved_subquery(idx)
            except Exception:
                resolved = sq
            unresolved_lines.append(f"- {resolved}")

        try:
            unchased = context.get_unchased_entities()
        except Exception:
            unchased = {}

        original_q = (getattr(context, "original_query", None) or "").strip()
        question_reminder = ""
        if original_q:
            question_reminder = (
                "\n\n## Original question (answer this directly)\n"
                f"{original_q}\n"
                "Your final answer must respond to exactly what is asked above, "
                "using the evidence you gathered."
            )

        force_prompt = (
            f"You have reached a system limit: {reason}\n\n"
            "You MUST now provide the best possible answer.\n"
            "Do NOT call any more tools.\n"
            "Use gathered evidence as your primary basis, but you MAY make reasonable inferences to fill minor gaps.\n"
            "Always prefer giving a concrete answer over saying you don't know.\n"
            "IMPORTANT: Start your answer with the direct, concise answer on the very first line "
            "(e.g. '1986' or 'University of Glasgow'). No markdown, no hedging. Keep it under 3 sentences.\n\n"
            f"Unchased bridge entities: {json.dumps(unchased, ensure_ascii=False)}\n"
            "Known sub-queries:\n"
            + ("\n".join(unresolved_lines) if unresolved_lines else "  (none)")
            + question_reminder
        )

        messages.append({"role": "user", "content": force_prompt})

        try:
            response = self.llm.chat(messages=messages, tools=None, temperature=0.0)
            total_cost += response["cost"]
            final_answer = response["message"].get("content", "")

            if self.verbose:
                print(f"Forced answer: {final_answer[:200]}...")
                print(f"Total cost: ${total_cost:.6f}")
        except Exception as e:
            if self.verbose:
                print(f"Error getting forced answer: {e}")
            final_answer = f"Error: {reason} and failed to generate final answer."

        return final_answer, total_cost

    @staticmethod
    def _normalize_search_key(func_name: str, func_args: dict) -> Optional[tuple]:
        """Return a hashable key for deduplicating search calls."""
        if func_name == "keyword_search":
            kws = func_args.get("keywords", [])
            return ("keyword_search", tuple(sorted(str(k).lower() for k in kws)))
        if func_name == "semantic_search":
            return ("semantic_search", str(func_args.get("query", "")).lower().strip())
        return None

    def _collect_candidate_chunk_ids(self, trajectory: List[Dict[str, Any]]) -> List[str]:
        """Collect candidate chunk ids ranked by frequency, early appearance, and rank."""
        stats: Dict[str, Dict[str, int]] = {}

        for entry in trajectory:
            if entry.get("tool_name") not in ("keyword_search", "semantic_search"):
                continue

            loop_no = int(entry.get("loop", 10**9))
            result = entry.get("tool_result", "")
            for rank, match in enumerate(re.finditer(r"Chunk ID:\s*(\d+)", result)):
                cid = match.group(1)
                if cid not in stats:
                    stats[cid] = {"count": 0, "first_loop": loop_no, "first_rank": rank}
                stats[cid]["count"] += 1
                stats[cid]["first_loop"] = min(stats[cid]["first_loop"], loop_no)
                stats[cid]["first_rank"] = min(stats[cid]["first_rank"], rank)

        ranked = sorted(
            stats.items(),
            key=lambda kv: (-kv[1]["count"], kv[1]["first_loop"], kv[1]["first_rank"]),
        )
        return [cid for cid, _ in ranked]

    @staticmethod
    def _collect_pending_auto_queries(
        context: AgentContext,
        current_loop: int,
        previous_searches: set,
    ) -> List[str]:
        """Gather suggested queries from expansion_history that haven't been executed yet."""
        pending: List[str] = []
        for expansion in context.expansion_history:
            if expansion.get("loop", 0) != current_loop:
                continue
            for q in expansion.get("generated_queries", []):
                q_lower = q.lower().strip()
                if context.is_auto_executed(q):
                    continue
                sem_key = ("semantic_search", q_lower)
                if sem_key in previous_searches:
                    continue
                pending.append(q)
        return pending[:4]

    def _extract_chunk_ids_from_result(self, tool_result: str) -> List[str]:
        """Extract Chunk IDs from a search result string."""
        return [m.group(1) for m in re.finditer(r"Chunk ID:\s*(\d+)", tool_result or "")]

    @staticmethod
    def _compress_read_result_for_llm(
        tool_result: str,
        evidence_deposited: int,
        max_chars_per_chunk: int = 1500,
    ) -> str:
        """Compress chunk read results to reduce context noise.

        Chunks that deposited evidence are kept (trimmed to max_chars_per_chunk).
        Chunks that contributed no evidence are collapsed to a one-line summary.
        """
        blocks = re.split(r"\n={50,}\n", tool_result)
        compressed_parts: List[str] = []

        for block in blocks:
            block = block.strip()
            if not block:
                continue

            cid_m = re.search(r"\[Chunk (\d+)\]", block)
            if not cid_m:
                compressed_parts.append(block[:200])
                continue
            cid = cid_m.group(1)

            if "(This chunk has been read before)" in block:
                continue

            content_start = block.find("-" * 40)
            if content_start == -1:
                content_start = block.find("\n")
            if content_start == -1:
                content_start = 0
            else:
                content_start = block.find("\n", content_start)
                if content_start == -1:
                    content_start = 0

            content = block[content_start:].strip()

            if evidence_deposited > 0 or len(content) < max_chars_per_chunk:
                if len(content) > max_chars_per_chunk:
                    half = max_chars_per_chunk // 2
                    content = content[:half] + "\n...[trimmed]...\n" + content[-half:]
                compressed_parts.append(f"[Chunk {cid}]\n{content}")
            else:
                first_200 = content[:200].replace("\n", " ")
                compressed_parts.append(
                    f"[Chunk {cid}] (low relevance, summary): {first_200}..."
                )

        return "\n\n".join(compressed_parts)

    @staticmethod
    def _extract_chunk_ids_with_scores(tool_result: str, tool_name: str) -> List[Dict[str, Any]]:
        """Extract chunk IDs with their relevance scores from search results.

        Returns a list of dicts with 'chunk_id', 'score', and 'rank' keys,
        sorted by score descending.
        """
        results: List[Dict[str, Any]] = []
        if not tool_result:
            return results

        blocks = re.split(r"\n\n+", tool_result)
        for rank, block in enumerate(blocks):
            cid_m = re.search(r"Chunk ID:\s*(\d+)", block)
            if not cid_m:
                continue
            cid = cid_m.group(1)

            score = 0.0
            if tool_name == "semantic_search":
                sim_m = re.search(r"Similarity:\s*([\d.]+)", block)
                if sim_m:
                    score = float(sim_m.group(1))
            elif tool_name == "keyword_search":
                kw_m = re.search(r"\(matched:\s*(.+?)\)", block)
                if kw_m:
                    matched_count = len(kw_m.group(1).split(","))
                    score = 0.3 + 0.1 * matched_count
            results.append({"chunk_id": cid, "score": score, "rank": rank})

        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    @staticmethod
    def _split_into_sentences(text: str) -> List[str]:
        """Split text into informative sentences (len > 30, non-separator)."""
        out: List[str] = []
        for sent in re.split(r"(?<=[.!?])\s+", text):
            sent = sent.strip()
            if len(sent) > 30 and not re.fullmatch(r"[-=\s]+", sent):
                out.append(sent)
        return out

    @staticmethod
    def _extract_sentences_from_trajectory(
        trajectory: List[Dict[str, Any]],
        loop_count: int,
        max_sentences: int = 25,
    ) -> List[str]:
        """Extract informative sentences from search snippets and read_chunk
        results in the trajectory.

        Search snippets are placed FIRST because they are already matched to
        the query and contain the most relevant information.  Chunk sentences
        are sampled from both head and tail to avoid position bias where
        relevant content near the end of a large chunk is truncated.
        """
        snippet_sentences: List[str] = []
        for entry in trajectory:
            if entry.get("loop", 0) != loop_count:
                continue
            if entry.get("tool_name") not in ("keyword_search", "semantic_search"):
                continue
            result_text = entry.get("tool_result", "")
            for m in re.finditer(r"Matched:\s*\.{3}\s*(.+?)(?:\s*\.{3}|$)", result_text):
                snippet = m.group(1).strip()
                if len(snippet) > 20:
                    snippet_sentences.append(snippet)

        chunk_sentences: List[str] = []
        for entry in trajectory:
            if entry.get("tool_name") != "read_chunk":
                continue
            if entry.get("loop", 0) != loop_count:
                continue
            result_text = entry.get("tool_result", "")
            for block in re.split(r"[-=]{10,}", result_text):
                block = block.strip()
                if not block or block.startswith("[Chunk") or block.startswith("("):
                    continue
                block_sents = BaseAgent._split_into_sentences(block)
                chunk_sentences.extend(block_sents)

        # De-dup snippet sentences
        seen = set()
        unique_snippets: List[str] = []
        for s in snippet_sentences:
            key = s.lower().strip()
            if key not in seen:
                seen.add(key)
                unique_snippets.append(s)

        snippet_budget = min(len(unique_snippets), max(5, max_sentences // 3))
        chunk_budget = max_sentences - snippet_budget

        # Sample chunk sentences from both head and tail to avoid position bias
        if len(chunk_sentences) <= chunk_budget:
            sampled_chunks = chunk_sentences
        else:
            head_n = chunk_budget // 2
            tail_n = chunk_budget - head_n
            sampled_chunks = chunk_sentences[:head_n] + chunk_sentences[-tail_n:]

        return unique_snippets[:snippet_budget] + sampled_chunks

    _BRIDGE_PATTERNS = [
        (r"designed\s+by\s+(?:master\s+)?(?:architect\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", "designer"),
        (r"written\s+(?:and\s+)?(?:directed\s+)?by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", "author"),
        (r"directed\s+by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", "director"),
        (r"published\s+(?:in\s+\d{4}\s+)?by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z&]+)*)", "publisher"),
        (r"composed\s+by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", "composer"),
        (r"created\s+by\s+(?:\w+\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", "creator"),
        (r"founded\s+by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", "founder"),
        (r"invented\s+by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", "inventor"),
        (r"performed\s+by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", "performer"),
        (r"(?:is|was)\s+a\s+.*?\bby\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", "creator"),
    ]

    @classmethod
    def _extract_entities_from_trajectory_regex(
        cls,
        trajectory: List[Dict[str, Any]],
        context: "AgentContext",
    ) -> Dict[str, str]:
        """Rule-based fallback: extract bridge entities from chunk text via
        regex patterns like 'designed by <Name>'.

        Only returns entities that are relevant to uncovered subqueries and
        not yet discovered.
        """
        subqueries = context.original_subqueries
        if not subqueries:
            return {}

        sq_lower = [sq.lower() for sq in subqueries]

        role_to_sq_keywords = {
            "designer": {"design", "designer", "designed", "architect"},
            "author": {"author", "wrote", "written", "writer"},
            "director": {"direct", "directed", "director"},
            "publisher": {"publish", "publisher", "published"},
            "composer": {"compose", "composed", "composer"},
            "creator": {"create", "created", "creator"},
            "founder": {"found", "founded", "founder"},
            "inventor": {"invent", "invented", "inventor"},
            "performer": {"perform", "performed", "performer", "artist", "singer"},
        }

        relevant_roles: set = set()
        for role, keywords in role_to_sq_keywords.items():
            for sq in sq_lower:
                if any(kw in sq for kw in keywords):
                    relevant_roles.add(role)
                    break

        if not relevant_roles:
            return {}

        full_text_parts: List[str] = []
        for entry in trajectory:
            if entry.get("tool_name") != "read_chunk":
                continue
            result = entry.get("tool_result", "")
            for block in re.split(r"[-=]{10,}", result):
                block = block.strip()
                if block and not block.startswith("[Chunk") and not block.startswith("("):
                    full_text_parts.append(block)

        full_text = " ".join(full_text_parts)
        if not full_text:
            return {}

        found: Dict[str, str] = {}
        for pattern, role in cls._BRIDGE_PATTERNS:
            if role not in relevant_roles:
                continue
            if role in context.discovered_entities:
                continue
            for m in re.finditer(pattern, full_text, re.IGNORECASE):
                entity = m.group(1).strip()
                entity = re.sub(r"\s+", " ", entity)
                if len(entity) < 3 or len(entity) > 80:
                    continue
                words = entity.split()
                if not all(w[0].isupper() for w in words if len(w) > 2):
                    raw = m.group(1)
                    title_cased = " ".join(w.capitalize() for w in raw.split())
                    entity = title_cased
                if role not in found:
                    found[role] = entity
                    break

        return found

    def _collect_new_chunk_ids_from_loop(
        self,
        trajectory: List[Dict[str, Any]],
        context: AgentContext,
        loop_count: int,
        min_semantic_score: float = 0.30,
    ) -> List[str]:
        """Collect unread chunk ids from this loop's searches, ranked by score.

        Chunks from semantic_search below *min_semantic_score* are excluded
        to avoid reading clearly irrelevant results.
        """
        scored: Dict[str, float] = {}

        for entry in trajectory:
            if entry.get("loop") != loop_count:
                continue
            tool_name = entry.get("tool_name", "")
            if tool_name not in ("keyword_search", "semantic_search"):
                continue

            items = self._extract_chunk_ids_with_scores(
                entry.get("tool_result", ""), tool_name
            )
            for item in items:
                cid = item["chunk_id"]
                if context.is_chunk_read(cid):
                    continue
                if tool_name == "semantic_search" and item["score"] < min_semantic_score:
                    continue
                if cid not in scored or item["score"] > scored[cid]:
                    scored[cid] = item["score"]

        ranked = sorted(scored.keys(), key=lambda c: scored[c], reverse=True)
        return ranked

    def _auto_read_recent_search_chunks(
        self,
        context: AgentContext,
        trajectory: List[Dict[str, Any]],
        loop_count: int,
        batch_size: int = 3,
    ) -> Dict[str, Any]:
        """Auto-read unread chunks produced by this loop's searches."""
        unread = self._collect_new_chunk_ids_from_loop(
            trajectory=trajectory,
            context=context,
            loop_count=loop_count,
        )[:batch_size]

        if not unread:
            return {"read_count": 0, "results_text": "", "tool_log": {}}

        try:
            tool_result, tool_log = self.tools.execute(
                "read_chunk", context, chunk_ids=unread
            )
        except Exception as e:
            tool_result = f"Error: {e}"
            tool_log = {"retrieved_tokens": 0, "error": str(e)}

        trajectory.append(
            {
                "loop": loop_count,
                "tool_name": "read_chunk",
                "arguments": {"chunk_ids": unread},
                "tool_result": tool_result,
                "auto_executed": True,
                **tool_log,
            }
        )

        if self.verbose:
            print(
                f"    [AutoRead] read_chunk({unread}): "
                f"{tool_log.get('evidence_deposited', 0)} evidence"
            )

        return {
            "read_count": len(unread),
            "results_text": f"### Auto-read recent search chunks: {unread}\n{tool_result}",
            "tool_log": tool_log,
        }

    def _auto_read_until_evidence_or_exhausted(
        self,
        context: AgentContext,
        trajectory: List[Dict[str, Any]],
        loop_count: int,
        batch_size: int = 2,
        max_batches: int = 1,
    ) -> Dict[str, Any]:
        """Retry reading additional unread chunks if current loop still yielded no evidence."""
        results_parts: List[str] = []
        total_read = 0
        last_tool_log: Dict[str, Any] = {}

        for _ in range(max_batches):
            unread = self._collect_new_chunk_ids_from_loop(
                trajectory=trajectory,
                context=context,
                loop_count=loop_count,
            )[:batch_size]
            if not unread:
                break

            try:
                tool_result, tool_log = self.tools.execute(
                    "read_chunk", context, chunk_ids=unread
                )
            except Exception as e:
                tool_result = f"Error: {e}"
                tool_log = {"retrieved_tokens": 0, "error": str(e)}

            trajectory.append(
                {
                    "loop": loop_count,
                    "tool_name": "read_chunk",
                    "arguments": {"chunk_ids": unread},
                    "tool_result": tool_result,
                    "auto_executed": True,
                    **tool_log,
                }
            )

            total_read += len(unread)
            last_tool_log = tool_log
            results_parts.append(f"### Auto-read retry: {unread}\n{tool_result}")

            if self.verbose:
                print(
                    f"    [AutoReadRetry] read_chunk({unread}): "
                    f"{tool_log.get('evidence_deposited', 0)} evidence"
                )

            if tool_log.get("evidence_deposited", 0) > 0:
                break

        return {
            "read_count": total_read,
            "results_text": "\n\n".join(results_parts),
            "tool_log": last_tool_log,
        }

    def _has_blocking_pending_work(
        self,
        context: AgentContext,
        trajectory: List[Dict[str, Any]],
    ) -> bool:
        unread_candidates = [
            cid
            for cid in self._collect_candidate_chunk_ids(trajectory)
            if not context.is_chunk_read(cid)
        ]
        return bool(unread_candidates[:5]) or bool(context.get_unchased_entities())

    def _collect_entity_target_queries(
        self,
        context: AgentContext,
        coverage,
        entity_name: str,
    ) -> List[str]:
        """Collect only unresolved target-hop queries that reference the entity."""
        target_queries: List[str] = []
        uncovered_idx = {sq.subquery_idx for sq in coverage.uncovered_subqueries}

        for idx in range(len(context.original_subqueries)):
            if idx not in uncovered_idx:
                continue

            resolved = context.get_resolved_subquery(idx)
            if entity_name.lower() not in resolved.lower():
                continue

            gap_type = context.get_subquery_classification(idx)
            if gap_type == "target_gap":
                target_queries.append(resolved)

        return target_queries[:2]

    def _auto_chase_bridge_entities(
        self,
        context: AgentContext,
        trajectory: List[Dict[str, Any]],
        previous_searches: set,
        loop_count: int,
        query: str,
        entity_extractor: BridgeEntityExtractor,
        coverage,
    ) -> Dict[str, Any]:
        """Proactively search and read chunks for newly discovered bridge entities."""
        unchased = context.get_unchased_entities()
        if not unchased:
            return {"search_count": 0, "read_count": 0, "results_text": "", "cost": 0.0}

        results_parts: List[str] = []
        total_search_count = 0
        total_cost = 0.0
        all_chunk_ids: List[str] = []

        for idx, sq in enumerate(context.original_subqueries):
            if idx not in context.resolved_subqueries:
                resolve_result = entity_extractor.resolve(
                    subquery_text=sq,
                    discovered_entities=context.discovered_entities,
                    original_query=query,
                )
                total_cost += resolve_result["cost"]
                resolved = resolve_result["resolved"]
                if resolved != sq:
                    context.set_resolved_subquery(idx, resolved)
                    if self.verbose:
                        print(f"    [AutoChase] Resolved: '{sq}' → '{resolved}'")

        for role, entity_name in unchased.items():
            context.mark_entity_chased(role)
            if self.verbose:
                print(f"    [AutoChase] Chasing entity: {role} = '{entity_name}'")

            chase_queries = self._collect_entity_target_queries(
                context=context,
                coverage=coverage,
                entity_name=entity_name,
            )
            if not chase_queries:
                chase_queries = [entity_name]

            kw_args = [entity_name]
            kw_key = ("keyword_search", tuple(sorted(w.lower() for w in kw_args)))
            if kw_key not in previous_searches:
                previous_searches.add(kw_key)
                total_search_count += 1
                try:
                    result, log = self.tools.execute(
                        "keyword_search", context, keywords=kw_args
                    )
                except Exception as e:
                    result, log = f"Error: {e}", {"retrieved_tokens": 0}

                all_chunk_ids.extend(self._extract_chunk_ids_from_result(result))
                results_parts.append(f"### keyword_search: [{entity_name}]\n{result}")
                trajectory.append(
                    {
                        "loop": loop_count,
                        "tool_name": "keyword_search",
                        "arguments": {"keywords": kw_args},
                        "tool_result": result,
                        "auto_executed": True,
                        **log,
                    }
                )
                if self.verbose:
                    preview = result[:200] + "..." if len(result) > 200 else result
                    print(f"    [AutoChase] keyword_search([{entity_name}]): {preview}")

            for q in chase_queries[:2]:
                sem_key = ("semantic_search", q.lower().strip())
                if sem_key in previous_searches:
                    continue
                previous_searches.add(sem_key)
                total_search_count += 1
                try:
                    result, log = self.tools.execute(
                        "semantic_search", context, query=q
                    )
                except Exception as e:
                    result, log = f"Error: {e}", {"retrieved_tokens": 0}

                all_chunk_ids.extend(self._extract_chunk_ids_from_result(result))
                results_parts.append(f"### semantic_search: \"{q}\"\n{result}")
                trajectory.append(
                    {
                        "loop": loop_count,
                        "tool_name": "semantic_search",
                        "arguments": {"query": q},
                        "tool_result": result,
                        "auto_executed": True,
                        **log,
                    }
                )
                if self.verbose:
                    preview = result[:200] + "..." if len(result) > 200 else result
                    print(f"    [AutoChase] semantic_search(\"{q}\"): {preview}")

        seen = set()
        unique_ids: List[str] = []
        for cid in all_chunk_ids:
            if cid not in seen and not context.is_chunk_read(cid):
                seen.add(cid)
                unique_ids.append(cid)

        total_read = 0
        unread = unique_ids[:5]
        if unread:
            try:
                result, log = self.tools.execute(
                    "read_chunk", context, chunk_ids=unread
                )
            except Exception as e:
                result, log = f"Error: {e}", {"retrieved_tokens": 0}

            results_parts.append(f"### read_chunk: {unread}\n{result}")
            trajectory.append(
                {
                    "loop": loop_count,
                    "tool_name": "read_chunk",
                    "arguments": {"chunk_ids": unread},
                    "tool_result": result,
                    "auto_executed": True,
                    **log,
                }
            )
            total_read += len(unread)

            if self.verbose:
                print(
                    f"    [AutoChase] read_chunk({unread}): "
                    f"{log.get('evidence_deposited', 0)} evidence deposited"
                )

            if log.get("evidence_deposited", 0) == 0 and len(unique_ids) > len(unread):
                retry_ids = [cid for cid in unique_ids if not context.is_chunk_read(cid)][:5]
                if retry_ids:
                    try:
                        retry_result, retry_log = self.tools.execute(
                            "read_chunk", context, chunk_ids=retry_ids
                        )
                    except Exception as e:
                        retry_result, retry_log = f"Error: {e}", {"retrieved_tokens": 0}

                    results_parts.append(f"### read_chunk retry: {retry_ids}\n{retry_result}")
                    trajectory.append(
                        {
                            "loop": loop_count,
                            "tool_name": "read_chunk",
                            "arguments": {"chunk_ids": retry_ids},
                            "tool_result": retry_result,
                            "auto_executed": True,
                            **retry_log,
                        }
                    )
                    total_read += len(retry_ids)

        return {
            "search_count": total_search_count,
            "read_count": total_read,
            "results_text": "\n\n".join(results_parts),
            "cost": total_cost,
        }

    def _auto_execute_queries(
        self,
        queries: List[str],
        context: AgentContext,
        trajectory: List[Dict[str, Any]],
        previous_searches: set,
        loop_count: int,
    ) -> Dict[str, Any]:
        """Auto-execute suggested queries via keyword_search + semantic_search, then auto-read."""
        results_parts: List[str] = []
        executed_count = 0
        all_chunk_ids: List[str] = []

        for q in queries:
            if context.is_auto_executed(q):
                continue
            context.mark_auto_executed(q)

            search_key = ("semantic_search", q.lower().strip())
            if search_key not in previous_searches:
                previous_searches.add(search_key)
                try:
                    tool_result, tool_log = self.tools.execute(
                        "semantic_search", context, query=q
                    )
                except Exception as e:
                    tool_result = f"Error: {e}"
                    tool_log = {"retrieved_tokens": 0, "error": str(e)}

                executed_count += 1
                all_chunk_ids.extend(self._extract_chunk_ids_from_result(tool_result))
                results_parts.append(f"### Auto-search: \"{q}\"\n{tool_result}")
                trajectory.append(
                    {
                        "loop": loop_count,
                        "tool_name": "semantic_search",
                        "arguments": {"query": q},
                        "tool_result": tool_result,
                        "auto_executed": True,
                        **tool_log,
                    }
                )
                if self.verbose:
                    preview = tool_result[:200] + "..." if len(tool_result) > 200 else tool_result
                    print(f"    [AutoExec] semantic_search(\"{q}\"): {preview}")

            kw_terms = [w for w in q.split() if len(w) > 3 and w[0].isupper()]
            if kw_terms:
                kw_key = ("keyword_search", tuple(sorted(t.lower() for t in kw_terms)))
                if kw_key not in previous_searches:
                    previous_searches.add(kw_key)
                    try:
                        tool_result, tool_log = self.tools.execute(
                            "keyword_search", context, keywords=kw_terms
                        )
                    except Exception as e:
                        tool_result = f"Error: {e}"
                        tool_log = {"retrieved_tokens": 0, "error": str(e)}

                    executed_count += 1
                    all_chunk_ids.extend(self._extract_chunk_ids_from_result(tool_result))
                    results_parts.append(f"### Auto-keyword: {kw_terms}\n{tool_result}")
                    trajectory.append(
                        {
                            "loop": loop_count,
                            "tool_name": "keyword_search",
                            "arguments": {"keywords": kw_terms},
                            "tool_result": tool_result,
                            "auto_executed": True,
                            **tool_log,
                        }
                    )
                    if self.verbose:
                        preview = tool_result[:200] + "..." if len(tool_result) > 200 else tool_result
                        print(f"    [AutoExec] keyword_search({kw_terms}): {preview}")

        seen = set()
        unique_ids: List[str] = []
        for cid in all_chunk_ids:
            if cid not in seen and not context.is_chunk_read(cid):
                seen.add(cid)
                unique_ids.append(cid)
        unread = unique_ids[:5]

        if unread:
            try:
                tool_result, tool_log = self.tools.execute(
                    "read_chunk", context, chunk_ids=unread
                )
            except Exception as e:
                tool_result = f"Error: {e}"
                tool_log = {"retrieved_tokens": 0}

            results_parts.append(f"### Auto-read: {unread}\n{tool_result}")
            trajectory.append(
                {
                    "loop": loop_count,
                    "tool_name": "read_chunk",
                    "arguments": {"chunk_ids": unread},
                    "tool_result": tool_result,
                    "auto_executed": True,
                    **tool_log,
                }
            )
            if self.verbose:
                print(f"    [AutoExec] read_chunk({unread}): {tool_log.get('evidence_deposited', 0)} evidence")

            if tool_log.get("evidence_deposited", 0) == 0 and len(unique_ids) > len(unread):
                retry_ids = [cid for cid in unique_ids if not context.is_chunk_read(cid)][:5]
                if retry_ids:
                    try:
                        retry_result, retry_log = self.tools.execute(
                            "read_chunk", context, chunk_ids=retry_ids
                        )
                    except Exception as e:
                        retry_result = f"Error: {e}"
                        retry_log = {"retrieved_tokens": 0}

                    results_parts.append(f"### Auto-read retry: {retry_ids}\n{retry_result}")
                    trajectory.append(
                        {
                            "loop": loop_count,
                            "tool_name": "read_chunk",
                            "arguments": {"chunk_ids": retry_ids},
                            "tool_result": retry_result,
                            "auto_executed": True,
                            **retry_log,
                        }
                    )

        return {
            "search_count": executed_count,
            "results_text": "\n\n".join(results_parts),
        }

    def run(self, query: str) -> Dict[str, Any]:
        context = AgentContext()
        context.set_original_query(query)
        trajectory: List[Dict[str, Any]] = []
        total_cost = 0.0
        loop_count = 0
        tool_schemas = self.tools.get_all_schemas()

        previous_searches: set = set()
        search_count = 0

        if self.verbose:
            print(f"\n{'=' * 60}")
            print(f"Question: {query}")
            print(f"{'=' * 60}\n")

        decomposer = SubqueryDecomposer(self.llm)
        subqueries, decompose_cost = decomposer.decompose(query)
        total_cost += decompose_cost
        context.set_original_subqueries(subqueries)

        if self.verbose:
            print(f"Anchored sub-queries ({len(subqueries)}):")
            for i, sq in enumerate(subqueries, 1):
                print(f"  {i}. {sq}")
            print(f"Decomposition cost: ${decompose_cost:.6f}\n")

        subquery_block = "\n".join(f"  {i}. {sq}" for i, sq in enumerate(subqueries, 1))
        augmented_query = (
            f"{query}\n\n"
            f"## Anchored Sub-queries\n"
            f"The following sub-queries capture the key information needs. "
            f"Use them to guide your search strategy:\n{subquery_block}"
        )

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": augmented_query},
        ]

        scorer = CoverageScorer(coverage_threshold=0.5)
        gap_classifier = GapClassifier(llm_client=self.llm)
        gap_expander = GapAwareExpander(llm_client=self.llm)
        bridge_generator = BridgeQueryGenerator(llm_client=self.llm)
        entity_extractor = BridgeEntityExtractor(llm_client=self.llm)
        coverage_history: List[float] = []

        for loop_idx in range(self.max_loops):
            loop_count = loop_idx + 1

            current_tokens = self._calculate_message_tokens(messages)
            if current_tokens > self.max_token_budget:
                if self.verbose:
                    print(
                        f"Token budget exceeded ({current_tokens} > {self.max_token_budget}), forcing answer..."
                    )

                final_answer, total_cost = self._force_final_answer(
                    messages, context, total_cost, "Token budget exceeded"
                )

                return {
                    "answer": final_answer,
                    "trajectory": trajectory,
                    "total_cost": total_cost,
                    "loops": loop_count,
                    "token_budget_exceeded": True,
                    **context.get_summary(),
                }

            if self.verbose:
                print(f"Loop {loop_count}/{self.max_loops} (Tokens: {current_tokens}/{self.max_token_budget})")

            coverage = scorer.score(context)
            coverage_history.append(coverage.ratio)

            has_blocking_work = self._has_blocking_pending_work(context, trajectory)

            if (
                coverage.is_fully_covered
                and loop_count > 1
                and search_count >= self.min_search_rounds
                and not has_blocking_work
            ):
                if self.verbose:
                    print("\n[Stopping Condition Met] All anchored sub-queries covered! Forcing final answer.")
                context.set_stop_signal(
                    {
                        "reason": "evidence_complete",
                        "loop": loop_count,
                        "coverage_ratio": coverage.ratio,
                    }
                )
                final_answer, total_cost = self._force_final_answer(
                    messages, context, total_cost, "All anchored sub-queries fully covered"
                )
                return {
                    "answer": final_answer,
                    "trajectory": trajectory,
                    "total_cost": total_cost,
                    "loops": loop_count,
                    "stop_reason": "evidence_complete",
                    **context.get_summary(),
                }

            stagnation_window = 3
            has_unchased = bool(context.get_unchased_entities())
            if len(coverage_history) >= stagnation_window and not has_unchased and not has_blocking_work:
                recent_gain = coverage_history[-1] - coverage_history[-stagnation_window]
                if (
                    recent_gain < 0.01
                    and len(context.read_chunk_ids) > 0
                    and search_count >= self.min_search_rounds
                ):
                    if self.verbose:
                        print(
                            f"\n[Stopping Condition Met] Coverage stagnated over last 2 rounds "
                            f"(Gain: {recent_gain:.3f}). Forcing final answer."
                        )
                    context.set_stop_signal(
                        {
                            "reason": "evidence_stagnation",
                            "loop": loop_count,
                            "coverage_ratio": coverage.ratio,
                            "recent_gain": recent_gain,
                        }
                    )
                    final_answer, total_cost = self._force_final_answer(
                        messages, context, total_cost, "Coverage stagnated"
                    )
                    return {
                        "answer": final_answer,
                        "trajectory": trajectory,
                        "total_cost": total_cost,
                        "loops": loop_count,
                        "stop_reason": "evidence_stagnation",
                        **context.get_summary(),
                    }

            redundancy_min_deposits = 4
            redundancy_ratio_threshold = 0.7
            if (
                len(context.evidence_deposit_stats) >= redundancy_min_deposits
                and not has_unchased
                and not has_blocking_work
                and loop_count > 2
                and len(context.read_chunk_ids) > 0
                and search_count >= self.min_search_rounds
            ):
                redundancy_ratio = context.get_recent_redundancy_ratio(
                    window=redundancy_min_deposits
                )
                if redundancy_ratio >= redundancy_ratio_threshold:
                    if self.verbose:
                        print(
                            f"\n[Stopping Condition Met] High evidence redundancy "
                            f"({redundancy_ratio:.1%} of recent evidence is near-duplicate). "
                            f"Forcing final answer."
                        )
                    context.set_stop_signal(
                        {
                            "reason": "high_redundancy",
                            "loop": loop_count,
                            "coverage_ratio": coverage.ratio,
                            "redundancy_ratio": redundancy_ratio,
                        }
                    )
                    final_answer, total_cost = self._force_final_answer(
                        messages, context, total_cost, "High evidence redundancy"
                    )
                    return {
                        "answer": final_answer,
                        "trajectory": trajectory,
                        "total_cost": total_cost,
                        "loops": loop_count,
                        "stop_reason": "high_redundancy",
                        **context.get_summary(),
                    }

            temp_guidance_parts: List[str] = []

            candidate_ids = self._collect_candidate_chunk_ids(trajectory)
            unread_candidates = [cid for cid in candidate_ids if not context.is_chunk_read(cid)][:5]

            if search_count >= 2 and len(context.read_chunk_ids) == 0:
                if unread_candidates:
                    nudge = (
                        "## Action Required: Read Chunks\n"
                        "You have performed multiple searches but have NOT read any chunks yet. "
                        "Search snippets are abbreviated and insufficient for answering.\n"
                        f"You MUST call read_chunk now with the most promising Chunk IDs: {unread_candidates}\n"
                        "Do NOT perform any more searches until you have read these chunks."
                    )
                    temp_guidance_parts.append(nudge)
                    if self.verbose:
                        print(f"[Nudge] Injecting read_chunk reminder for chunks {unread_candidates}")
            elif search_count >= 2 and unread_candidates and not coverage.is_fully_covered:
                nudge = (
                    "## Reminder: Unread Chunks Available\n"
                    "Your searches returned chunks you haven't read yet. "
                    "Do NOT re-read chunks you already read. Instead, read these NEW chunks:\n"
                    f"Unread Chunk IDs: {unread_candidates}\n"
                    "Call read_chunk on these before performing more searches."
                )
                temp_guidance_parts.append(nudge)
                if self.verbose:
                    print(f"[Nudge] Unread chunks available: {unread_candidates}")

            if loop_count > 1 and not coverage.is_fully_covered:
                status_text_parts = [
                    "## Coverage Status Update",
                    "Based on the accumulated evidence, you still need to find information for the following missing gaps:\n",
                ]

                if self.verbose:
                    print(f"\n[Coverage Status] {len(coverage.uncovered_subqueries)} sub-queries remaining:")

                if context.discovered_entities:
                    entity_lines = "\n".join(
                        f"  - **{role}** = {entity}"
                        for role, entity in context.discovered_entities.items()
                    )
                    status_text_parts.append(
                        "\n## Discovered Bridge Entities\n"
                        "You have already identified these intermediate entities:\n"
                        + entity_lines + "\n"
                        "Use these entities in your next searches. "
                        "Do NOT search for information you already found. "
                        "Instead, search for the NEXT hop using the entity name above."
                    )

                if context.discovered_entities:
                    for sq in coverage.uncovered_subqueries:
                        if sq.subquery_idx not in context.resolved_subqueries:
                            resolve_result = entity_extractor.resolve(
                                subquery_text=sq.subquery_text,
                                discovered_entities=context.discovered_entities,
                                original_query=query,
                            )
                            total_cost += resolve_result["cost"]
                            resolved = resolve_result["resolved"]
                            if resolved != sq.subquery_text:
                                context.set_resolved_subquery(sq.subquery_idx, resolved)
                                if self.verbose:
                                    print(f"  [Backfill] '{sq.subquery_text}' → '{resolved}'")

                evidence_summaries = [e.sentence for e in context.evidence_bank][-15:]
                search_hist = [h.get("query", h.get("keywords", "")) for h in context.search_history]

                for entry in trajectory:
                    if entry["tool_name"] == "semantic_search":
                        q = entry.get("arguments", {}).get("query", "")
                        if q and q not in search_hist:
                            search_hist.append(q)
                    elif entry["tool_name"] == "keyword_search":
                        kws = entry.get("arguments", {}).get("keywords", [])
                        kw_str = ", ".join(kws)
                        if kw_str and kw_str not in search_hist:
                            search_hist.append(kw_str)

                bridge_gaps: List[str] = []
                target_gaps: List[str] = []

                for sq in coverage.uncovered_subqueries:
                    effective_text = context.get_resolved_subquery(sq.subquery_idx)
                    classification, clf_cost = gap_classifier.classify(
                        original_query=query,
                        uncovered_subquery=effective_text,
                        evidence_summaries=evidence_summaries,
                        discovered_entities=context.discovered_entities,
                    )
                    total_cost += clf_cost
                    context.set_subquery_classification(sq.subquery_idx, classification.gap_type)

                    if classification.gap_type == "bridge_gap":
                        bridge_gaps.append(effective_text)
                    else:
                        target_gaps.append(effective_text)

                    if self.verbose:
                        print(f"  - [{classification.gap_type}] {effective_text}")
                        print(f"    Reasoning: {classification.reasoning}")

                expanded_target_queries: List[str] = []
                if target_gaps and not bridge_gaps:
                    expand_result = gap_expander.expand(
                        original_query=query,
                        uncovered_subqueries=target_gaps,
                        evidence_summaries=evidence_summaries,
                        search_history=search_hist,
                    )
                    total_cost += expand_result["cost"]
                    expanded_target_queries = expand_result["queries"]
                    context.add_expansion(
                        {
                            "loop": loop_count,
                            "type": "gap_aware",
                            "uncovered": target_gaps,
                            "generated_queries": expanded_target_queries,
                        }
                    )
                    if self.verbose and expanded_target_queries:
                        print(
                            f"  [GapAwareExpander] Generated {len(expanded_target_queries)} queries: "
                            f"{expanded_target_queries}"
                        )
                elif target_gaps and bridge_gaps:
                    if self.verbose:
                        print(
                            f"  [GapAwareExpander] Skipping target gap expansion — "
                            f"{len(bridge_gaps)} bridge gap(s) must be resolved first"
                        )

                expanded_bridge_queries: List[str] = []
                for bg in bridge_gaps:
                    bg_result = bridge_generator.generate(
                        bridge_gap=bg,
                        original_query=query,
                        evidence_summaries=evidence_summaries,
                    )
                    total_cost += bg_result["cost"]
                    expanded_bridge_queries.extend(bg_result["queries"])
                    context.add_expansion(
                        {
                            "loop": loop_count,
                            "type": "bridge",
                            "bridge_gap": bg,
                            "generated_queries": bg_result["queries"],
                        }
                    )
                    if self.verbose and bg_result["queries"]:
                        print(f"  [BridgeQueryGenerator] For '{bg}': {bg_result['queries']}")

                unread_ids = [
                    cid for cid in self._collect_candidate_chunk_ids(trajectory)
                    if not context.is_chunk_read(cid)
                ][:5]
                unread_hint = ""
                if unread_ids:
                    unread_hint = (
                        f"\n**Unread chunks from previous searches**: {unread_ids} — "
                        f"read these FIRST before doing more searches."
                    )

                if bridge_gaps:
                    status_text_parts.append(
                        "\n**IMPORTANT: Bridge gaps must be resolved FIRST.** "
                        "Do NOT search for target gap attributes until you have "
                        "identified the bridge entity. Focus ALL your searches on "
                        "finding the intermediate entity, read the results, then "
                        "search for the target attribute using that entity.\n"
                    )

                for sq in coverage.uncovered_subqueries:
                    effective_text = context.get_resolved_subquery(sq.subquery_idx)
                    gap_type = context.get_subquery_classification(sq.subquery_idx)

                    if gap_type == "bridge_gap":
                        suggested = [q for q in expanded_bridge_queries] if expanded_bridge_queries else []
                        advice = (
                            "**[Bridge Gap — RESOLVE THIS FIRST]** This is an intermediate prerequisite. "
                            "You MUST find the bridge entity first, then use it to answer the next hop.\n"
                        )
                        if suggested:
                            advice += "Suggested bridge queries:\n"
                            advice += "\n".join(f"  - `{q}`" for q in suggested[:3])
                            advice += "\n"
                        advice += (
                            "Use BOTH keyword_search AND semantic_search with the suggested queries above. "
                            "Do NOT repeat the same searches you already performed."
                            + unread_hint
                        )
                    else:
                        if bridge_gaps:
                            advice = (
                                "**[Target Gap — BLOCKED]** Cannot search for this yet. "
                                "Resolve the bridge gap(s) above first to discover the "
                                "intermediate entity, then search for this target attribute."
                            )
                        else:
                            suggested = [q for q in expanded_target_queries] if expanded_target_queries else []
                            advice = "**[Target Gap]** This is the final target attribute.\n"
                            if suggested:
                                advice += "Suggested targeted queries:\n"
                                advice += "\n".join(f"  - `{q}`" for q in suggested[:3])
                                advice += "\n"
                            advice += (
                                "Use BOTH keyword_search AND semantic_search with these queries. "
                                "If you already have candidate chunks from earlier searches, "
                                "call read_chunk on the NEW unread ones first."
                                + unread_hint
                            )

                    display_text = effective_text if effective_text != sq.subquery_text else sq.subquery_text
                    status_text_parts.append(f"- {display_text}")
                    status_text_parts.append(f"  Strategy: {advice}")

                status_text_parts.append(
                    "\nFocus your next tool calls EXCLUSIVELY on finding these missing pieces. "
                    "Utilize the specific strategy and suggested queries provided for each gap."
                )
                temp_guidance_parts.append("\n".join(status_text_parts))

            temp_guidance_added = False
            if temp_guidance_parts:
                combined_guidance = "\n\n".join(temp_guidance_parts)
                messages.append({"role": "user", "content": combined_guidance})
                temp_guidance_added = True
                if self.verbose:
                    print()

            try:
                response = self.llm.chat(messages=messages, tools=tool_schemas)
            except Exception as e:
                if temp_guidance_added:
                    messages.pop()
                if self.verbose:
                    print(f"LLM error: {e}")
                break

            if temp_guidance_added:
                messages.pop()

            total_cost += response["cost"]
            message = response["message"]
            messages.append(message)

            if self.verbose and message.get("content"):
                print(f"Assistant: {message['content'][:200]}...")

            tool_calls = message.get("tool_calls")
            if not tool_calls:
                if search_count < self.min_search_rounds:
                    if self.verbose:
                        print(
                            f"  [MinSearchGuard] Only {search_count}/{self.min_search_rounds} "
                            "search rounds done. Forcing continuation."
                        )
                    force_msg = (
                        f"You have completed {search_count} search tool call(s); "
                        f"the policy requires at least {self.min_search_rounds} distinct "
                        "keyword_search and/or semantic_search calls (different queries or keywords) "
                        "before any final answer. read_chunk does not count toward this minimum. "
                        "Continue investigating: refine queries, try alternate angles, and read "
                        "chunks as needed. Do NOT output a final answer until the requirement is met."
                    )
                    messages.append({"role": "user", "content": force_msg})
                    continue

                # Low-coverage guard: when most sub-queries are still
                # uncovered, do not accept the LLM answer — force it to
                # keep searching with explicit guidance about what is
                # missing.
                if (
                    not coverage.is_fully_covered
                    and coverage.ratio < 0.5
                    and loop_count < self.max_loops - 1
                ):
                    uncov_descs = []
                    for sq in coverage.uncovered_subqueries:
                        resolved = context.get_resolved_subquery(sq.subquery_idx)
                        uncov_descs.append(f"  - {resolved}")
                    entity_hint = ""
                    if context.discovered_entities:
                        entity_hint = (
                            "\nYou have already discovered these bridge entities: "
                            + ", ".join(
                                f"{r} = {e}"
                                for r, e in context.discovered_entities.items()
                            )
                            + ". Use them in your searches."
                        )
                    force_msg = (
                        f"Coverage is only {coverage.ratio:.0%} — "
                        f"{len(coverage.uncovered_subqueries)} out of "
                        f"{len(context.original_subqueries)} sub-queries "
                        f"still lack evidence. You MUST continue searching.\n"
                        f"Uncovered sub-queries:\n"
                        + "\n".join(uncov_descs)
                        + entity_hint
                        + "\nTry different keywords, synonyms, or entity names. "
                        "Do NOT give a final answer yet."
                    )
                    if self.verbose:
                        print(
                            f"  [LowCoverageGuard] Coverage {coverage.ratio:.0%} < 50%. "
                            "Forcing continuation."
                        )
                    messages.append({"role": "user", "content": force_msg})
                    continue

                if not coverage.is_fully_covered:
                    pending_queries = self._collect_pending_auto_queries(
                        context, loop_count, previous_searches
                    )
                    if pending_queries:
                        if self.verbose:
                            print(
                                f"  [AutoExec] LLM gave up but {len(pending_queries)} "
                                "suggested queries remain. Auto-executing..."
                            )
                        auto_results = self._auto_execute_queries(
                            pending_queries,
                            context,
                            trajectory,
                            previous_searches,
                            loop_count,
                        )
                        search_count += auto_results["search_count"]
                        if auto_results["results_text"]:
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "## Auto-Executed Search Results\n"
                                        "The system automatically ran the suggested queries "
                                        "and read the top chunks. "
                                        "Review the results below and answer the question.\n\n"
                                        + auto_results["results_text"]
                                    ),
                                }
                            )
                        continue

                unchased = context.get_unchased_entities()
                if unchased and not coverage.is_fully_covered:
                    if self.verbose:
                        print(f"  [BridgeGuard] Unchased entities remain: {unchased}. Forcing auto-chase...")
                    chase_result = self._auto_chase_bridge_entities(
                        context=context,
                        trajectory=trajectory,
                        previous_searches=previous_searches,
                        loop_count=loop_count,
                        query=query,
                        entity_extractor=entity_extractor,
                        coverage=coverage,
                    )
                    search_count += chase_result["search_count"]
                    total_cost += chase_result["cost"]
                    if chase_result["results_text"]:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "## Bridge Entity Chase Results\n"
                                    "Bridge entities were discovered but not yet explored. "
                                    "The system automatically searched and read the relevant "
                                    "chunks. Use these results to answer:\n\n"
                                    + chase_result["results_text"]
                                ),
                            }
                        )
                    continue

                # Rule-based entity extraction fallback: when the LLM-based
                # extractor failed to discover entities, try regex patterns
                # on the raw chunk text from the trajectory.
                if not coverage.is_fully_covered:
                    fallback_entities = self._extract_entities_from_trajectory_regex(
                        trajectory, context
                    )
                    if fallback_entities:
                        for role, entity in fallback_entities.items():
                            if role not in context.discovered_entities:
                                context.add_discovered_entity(role, entity)
                                if self.verbose:
                                    print(f"  [RegexFallback] Discovered: {role} = {entity}")
                        new_unchased = context.get_unchased_entities()
                        if new_unchased:
                            if self.verbose:
                                print(f"  [RegexFallback] Unchased entities: {new_unchased}. Auto-chasing...")
                            latest_cov = scorer.score(context)
                            chase_result = self._auto_chase_bridge_entities(
                                context=context,
                                trajectory=trajectory,
                                previous_searches=previous_searches,
                                loop_count=loop_count,
                                query=query,
                                entity_extractor=entity_extractor,
                                coverage=latest_cov,
                            )
                            search_count += chase_result["search_count"]
                            total_cost += chase_result["cost"]
                            if chase_result["results_text"]:
                                messages.append(
                                    {
                                        "role": "user",
                                        "content": (
                                            "## Regex Fallback Entity Chase Results\n"
                                            "The system discovered bridge entities via pattern matching "
                                            "and automatically searched for the next-hop information. "
                                            "Review the results below and answer the question:\n\n"
                                            + chase_result["results_text"]
                                        ),
                                    }
                                )
                            continue

                final_answer = message.get("content", "")
                return {
                    "answer": final_answer,
                    "trajectory": trajectory,
                    "total_cost": total_cost,
                    "loops": loop_count,
                    **context.get_summary(),
                }

            for tc in tool_calls:
                func_name = tc["function"]["name"]
                try:
                    func_args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError:
                    func_args = {}

                search_key = self._normalize_search_key(func_name, func_args)
                if search_key is not None:
                    if search_key in previous_searches:
                        dup_result = (
                            "DUPLICATE SEARCH BLOCKED: You already executed this exact search. "
                            "Try different keywords/query, or call 'read_chunk' on promising Chunk IDs instead."
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": dup_result,
                            }
                        )
                        trajectory.append(
                            {
                                "loop": loop_count,
                                "tool_name": func_name,
                                "arguments": func_args,
                                "tool_result": dup_result,
                                "retrieved_tokens": 0,
                                "duplicate_blocked": True,
                            }
                        )
                        if self.verbose:
                            print(f"  [BLOCKED] Duplicate search: {func_name} {func_args}")
                        continue
                    previous_searches.add(search_key)
                    search_count += 1

                if self.verbose:
                    print(f"Tool: {func_name}")
                    print(f"  Args: {func_args}")

                try:
                    tool_result, tool_log = self.tools.execute(func_name, context, **func_args)
                except Exception as e:
                    tool_result = f"Error executing tool: {str(e)}"
                    tool_log = {"retrieved_tokens": 0, "error": str(e)}

                if self.verbose:
                    output_preview = tool_result[:300] + "..." if len(tool_result) > 300 else tool_result
                    print(f"  Result: {output_preview}")
                    if tool_log.get("retrieved_tokens", 0) > 0:
                        print(f"  Tokens: {tool_log['retrieved_tokens']}")
                    print()

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": tool_result,
                    }
                )

                trajectory.append(
                    {
                        "loop": loop_count,
                        "tool_name": func_name,
                        "arguments": func_args,
                        "tool_result": tool_result,
                        **tool_log,
                    }
                )

            # Detect when ALL search calls this loop were duplicate-blocked.
            # If so, the LLM is stuck repeating itself — try regex entity
            # extraction + auto-chase as a forced pivot.
            this_loop_entries = [
                t for t in trajectory if t.get("loop") == loop_count
            ]
            search_attempts = [
                t for t in this_loop_entries
                if t.get("tool_name") in ("keyword_search", "semantic_search")
            ]
            all_blocked = (
                len(search_attempts) > 0
                and all(t.get("duplicate_blocked") for t in search_attempts)
            )
            if all_blocked and not coverage.is_fully_covered:
                fallback_entities = self._extract_entities_from_trajectory_regex(
                    trajectory, context
                )
                new_fb = False
                for role, entity in fallback_entities.items():
                    if role not in context.discovered_entities:
                        context.add_discovered_entity(role, entity)
                        new_fb = True
                        if self.verbose:
                            print(f"  [DupRedirect] Regex discovered: {role} = {entity}")

                new_unchased = context.get_unchased_entities()
                if new_fb and new_unchased:
                    latest_cov = scorer.score(context)
                    chase_result = self._auto_chase_bridge_entities(
                        context=context,
                        trajectory=trajectory,
                        previous_searches=previous_searches,
                        loop_count=loop_count,
                        query=query,
                        entity_extractor=entity_extractor,
                        coverage=latest_cov,
                    )
                    search_count += chase_result["search_count"]
                    total_cost += chase_result["cost"]
                    if chase_result["results_text"]:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "## Duplicate Redirect — Entity Chase Results\n"
                                    "All your searches were duplicates. The system discovered "
                                    "bridge entities via pattern matching and automatically "
                                    "searched for the next-hop information:\n\n"
                                    + chase_result["results_text"]
                                ),
                            }
                        )

            search_happened_this_loop = any(
                t.get("loop") == loop_count
                and t.get("tool_name") in ("keyword_search", "semantic_search")
                and not t.get("duplicate_blocked")
                for t in trajectory
            )
            read_happened_this_loop = any(
                t.get("loop") == loop_count and t.get("tool_name") == "read_chunk"
                for t in trajectory
            )

            if search_happened_this_loop:
                auto_read_result = self._auto_read_recent_search_chunks(
                    context=context,
                    trajectory=trajectory,
                    loop_count=loop_count,
                    batch_size=3,
                )
                ev_count = auto_read_result.get("tool_log", {}).get("evidence_deposited", 0)
                if auto_read_result["results_text"]:
                    compressed = self._compress_read_result_for_llm(
                        auto_read_result["results_text"], ev_count
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "## Auto-Read Recent Search Results\n"
                                "The system automatically read the top-ranked chunks returned by this round's searches.\n\n"
                                + compressed
                            ),
                        }
                    )

                remaining_unread = self._collect_new_chunk_ids_from_loop(
                    trajectory=trajectory,
                    context=context,
                    loop_count=loop_count,
                )
                need_retry_read = (
                    (not read_happened_this_loop and auto_read_result["read_count"] > 0)
                    and ev_count == 0
                    and len(remaining_unread) > 0
                )

                if need_retry_read:
                    retry_result = self._auto_read_until_evidence_or_exhausted(
                        context=context,
                        trajectory=trajectory,
                        loop_count=loop_count,
                        batch_size=2,
                        max_batches=1,
                    )
                    retry_ev = retry_result.get("tool_log", {}).get("evidence_deposited", 0)
                    if retry_result["results_text"]:
                        compressed_retry = self._compress_read_result_for_llm(
                            retry_result["results_text"], retry_ev
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "## Auto-Read Retry Results\n"
                                    "The system read additional unread chunks from this round to find evidence.\n\n"
                                    + compressed_retry
                                ),
                            }
                        )

            new_evidence_this_loop = any(
                t["tool_name"] == "read_chunk"
                and t.get("evidence_deposited", 0) > 0
                and t["loop"] == loop_count
                for t in trajectory
            )

            chunks_read_this_loop = any(
                t["tool_name"] == "read_chunk"
                and t.get("new_chunks_count", 0) > 0
                and t["loop"] == loop_count
                for t in trajectory
            )

            should_extract_entities = new_evidence_this_loop or chunks_read_this_loop

            if should_extract_entities:
                evidence_sentences = [e.sentence for e in context.evidence_bank][-15:]
                trajectory_sentences = self._extract_sentences_from_trajectory(
                    trajectory, loop_count
                )
                if not evidence_sentences:
                    evidence_sentences = trajectory_sentences
                else:
                    evidence_sentences.extend(trajectory_sentences[:10])

                extract_result = entity_extractor.extract(
                    original_query=query,
                    subqueries=subqueries,
                    evidence_sentences=evidence_sentences,
                )
                total_cost += extract_result["cost"]
                new_entities_found = False

                for role, entity_name in extract_result["entities"].items():
                    if role not in context.discovered_entities:
                        context.add_discovered_entity(role, entity_name)
                        new_entities_found = True
                        if self.verbose:
                            print(f"  [EntityExtract] Discovered: {role} = {entity_name}")

                if new_entities_found and context.get_unchased_entities():
                    latest_coverage = scorer.score(context)
                    if self.verbose:
                        print("\n  [AutoChase] New bridge entities found — auto-chasing next hop...")
                    chase_result = self._auto_chase_bridge_entities(
                        context=context,
                        trajectory=trajectory,
                        previous_searches=previous_searches,
                        loop_count=loop_count,
                        query=query,
                        entity_extractor=entity_extractor,
                        coverage=latest_coverage,
                    )
                    search_count += chase_result["search_count"]
                    total_cost += chase_result["cost"]

                    if chase_result["results_text"]:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "## Bridge Entity Auto-Chase Results\n"
                                    "The system discovered intermediate entities and automatically "
                                    "searched for the next-hop information. Review the results below "
                                    "and use them to answer the question:\n\n"
                                    + chase_result["results_text"]
                                ),
                            }
                        )

                    if chase_result["read_count"] > 0:
                        if context.evidence_bank:
                            post_chase_evidence = [e.sentence for e in context.evidence_bank][-15:]
                        else:
                            post_chase_evidence = self._extract_sentences_from_trajectory(
                                trajectory, loop_count
                            )
                        if post_chase_evidence:
                            re_extract = entity_extractor.extract(
                                original_query=query,
                                subqueries=subqueries,
                                evidence_sentences=post_chase_evidence,
                            )
                            total_cost += re_extract["cost"]
                            for role2, entity2 in re_extract["entities"].items():
                                if role2 not in context.discovered_entities:
                                    context.add_discovered_entity(role2, entity2)
                                    if self.verbose:
                                        print(f"  [EntityExtract] Post-chase discovered: {role2} = {entity2}")

        if self.verbose:
            print(f"Max loops reached ({self.max_loops}), forcing answer...")

        final_answer, total_cost = self._force_final_answer(
            messages, context, total_cost, "Maximum loops exceeded"
        )

        return {
            "answer": final_answer,
            "trajectory": trajectory,
            "total_cost": total_cost,
            "loops": loop_count,
            "max_loops_exceeded": True,
            **context.get_summary(),
        }