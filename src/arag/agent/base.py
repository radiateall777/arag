"""Base agent implementation for ARAG."""

import json
import logging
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
        system_prompt: str = None,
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
    
    def _force_final_answer(self, messages: List[Dict[str, Any]], context: AgentContext,
                           total_cost: float, reason: str) -> tuple:
        """Force the model to give a final answer when limits are reached."""
        force_prompt = (
            "You have reached the limit. "
            "You MUST now provide a final answer based on the information you have gathered so far. "
            "Do NOT call any more tools. Synthesize the available information and respond directly."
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
            return ("keyword_search", tuple(sorted(k.lower() for k in kws)))
        if func_name == "semantic_search":
            return ("semantic_search", func_args.get("query", "").lower().strip())
        return None

    def _collect_candidate_chunk_ids(self, trajectory: List[Dict]) -> List[str]:
        """Extract unique Chunk IDs seen in search results but never read."""
        import re
        seen_ids: Dict[str, int] = {}
        for entry in trajectory:
            if entry["tool_name"] in ("keyword_search", "semantic_search"):
                for m in re.finditer(r"Chunk ID:\s*(\d+)", entry.get("tool_result", "")):
                    cid = m.group(1)
                    if cid not in seen_ids:
                        seen_ids[cid] = 0
                    seen_ids[cid] += 1
        return [cid for cid, _ in sorted(seen_ids.items(), key=lambda x: -x[1])]

    @staticmethod
    def _collect_pending_auto_queries(
        context: AgentContext,
        current_loop: int,
        previous_searches: set,
    ) -> List[str]:
        """Gather suggested queries from expansion_history that haven't been executed yet."""
        pending = []
        for expansion in context.expansion_history:
            if expansion.get("loop", 0) != current_loop:
                continue
            for q in expansion.get("generated_queries", []):
                q_lower = q.lower().strip()
                if context.is_auto_executed(q):
                    continue
                # Also skip if already in previous_searches (LLM-initiated)
                sem_key = ("semantic_search", q_lower)
                if sem_key in previous_searches:
                    continue
                pending.append(q)
        return pending[:4]

    def _extract_chunk_ids_from_result(self, tool_result: str) -> List[str]:
        """Extract Chunk IDs from a search result string."""
        import re
        return [m.group(1) for m in re.finditer(r"Chunk ID:\s*(\d+)", tool_result)]

    def _auto_chase_bridge_entities(
        self,
        context: AgentContext,
        trajectory: List[Dict],
        previous_searches: set,
        loop_count: int,
        query: str,
        entity_extractor: "BridgeEntityExtractor",
    ) -> Dict[str, Any]:
        """Proactively search and read chunks for newly discovered bridge entities.

        When bridge entities are discovered (e.g. "Acornsoft" for the publisher of
        Labyrinth), this method automatically:
          1. Resolves pronoun references in uncovered sub-queries
          2. Executes keyword_search with the entity name
          3. Executes semantic_search with entity-resolved sub-queries
          4. Reads the top unread chunks from those results
        This makes multi-hop chasing system-driven rather than LLM-dependent.
        """
        unchased = context.get_unchased_entities()
        if not unchased:
            return {"search_count": 0, "read_count": 0, "results_text": "", "cost": 0.0}

        results_parts: List[str] = []
        total_search_count = 0
        total_cost = 0.0
        all_chunk_ids: List[str] = []

        # Resolve sub-queries with the newly discovered entities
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

            # Collect resolved sub-queries that reference this entity
            chase_queries: List[str] = []
            for idx in range(len(context.original_subqueries)):
                resolved = context.get_resolved_subquery(idx)
                if entity_name.lower() in resolved.lower():
                    chase_queries.append(resolved)

            if not chase_queries:
                chase_queries = [f"{entity_name}"]

            # --- keyword_search with entity name ---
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
                trajectory.append({
                    "loop": loop_count, "tool_name": "keyword_search",
                    "arguments": {"keywords": kw_args},
                    "tool_result": result, "auto_executed": True, **log,
                })
                if self.verbose:
                    preview = result[:200] + "..." if len(result) > 200 else result
                    print(f"    [AutoChase] keyword_search([{entity_name}]): {preview}")

            # --- semantic_search for each resolved sub-query ---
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
                trajectory.append({
                    "loop": loop_count, "tool_name": "semantic_search",
                    "arguments": {"query": q},
                    "tool_result": result, "auto_executed": True, **log,
                })
                if self.verbose:
                    preview = result[:200] + "..." if len(result) > 200 else result
                    print(f"    [AutoChase] semantic_search(\"{q}\"): {preview}")

        # --- auto-read top unread chunks ---
        seen = set()
        unique_ids = []
        for cid in all_chunk_ids:
            if cid not in seen and not context.is_chunk_read(cid):
                seen.add(cid)
                unique_ids.append(cid)
        unread = unique_ids[:5]

        total_read = 0
        if unread:
            total_read = len(unread)
            try:
                result, log = self.tools.execute(
                    "read_chunk", context, chunk_ids=unread
                )
            except Exception as e:
                result, log = f"Error: {e}", {"retrieved_tokens": 0}

            results_parts.append(f"### read_chunk: {unread}\n{result}")
            trajectory.append({
                "loop": loop_count, "tool_name": "read_chunk",
                "arguments": {"chunk_ids": unread},
                "tool_result": result, "auto_executed": True, **log,
            })
            if self.verbose:
                print(f"    [AutoChase] read_chunk({unread}): {log.get('evidence_deposited', 0)} evidence deposited")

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
        trajectory: List[Dict],
        previous_searches: set,
        loop_count: int,
    ) -> Dict[str, Any]:
        """Auto-execute suggested queries via keyword_search + semantic_search, then auto-read."""
        results_parts = []
        executed_count = 0
        all_chunk_ids: List[str] = []

        for q in queries:
            if context.is_auto_executed(q):
                continue
            context.mark_auto_executed(q)

            # --- semantic_search ---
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
                trajectory.append({
                    "loop": loop_count,
                    "tool_name": "semantic_search",
                    "arguments": {"query": q},
                    "tool_result": tool_result,
                    "auto_executed": True,
                    **tool_log,
                })
                if self.verbose:
                    preview = tool_result[:200] + "..." if len(tool_result) > 200 else tool_result
                    print(f"    [AutoExec] semantic_search(\"{q}\"): {preview}")

            # --- keyword_search with key terms from query ---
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
                    trajectory.append({
                        "loop": loop_count,
                        "tool_name": "keyword_search",
                        "arguments": {"keywords": kw_terms},
                        "tool_result": tool_result,
                        "auto_executed": True,
                        **tool_log,
                    })
                    if self.verbose:
                        preview = tool_result[:200] + "..." if len(tool_result) > 200 else tool_result
                        print(f"    [AutoExec] keyword_search({kw_terms}): {preview}")

        # --- auto-read top unread chunks ---
        seen = set()
        unique_ids = []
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
            trajectory.append({
                "loop": loop_count, "tool_name": "read_chunk",
                "arguments": {"chunk_ids": unread},
                "tool_result": tool_result, "auto_executed": True, **tool_log,
            })
            if self.verbose:
                print(f"    [AutoExec] read_chunk({unread}): {tool_log.get('evidence_deposited', 0)} evidence")

        return {
            "search_count": executed_count,
            "results_text": "\n\n".join(results_parts),
        }

    def run(self, query: str) -> Dict[str, Any]:
        context = AgentContext()
        context.set_original_query(query)
        trajectory = []
        total_cost = 0.0
        loop_count = 0
        tool_schemas = self.tools.get_all_schemas()
        
        # Track previous search calls to prevent duplicates
        previous_searches: set = set()
        search_count = 0
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Question: {query}")
            print(f"{'='*60}\n")
        
        # ── Step 0: Anchored sub-query decomposition (one-shot) ──────
        decomposer = SubqueryDecomposer(self.llm)
        subqueries, decompose_cost = decomposer.decompose(query)
        total_cost += decompose_cost
        context.set_original_subqueries(subqueries)
        
        if self.verbose:
            print(f"Anchored sub-queries ({len(subqueries)}):")
            for i, sq in enumerate(subqueries, 1):
                print(f"  {i}. {sq}")
            print(f"Decomposition cost: ${decompose_cost:.6f}\n")
        
        # Build the initial user message with anchored sub-queries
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
        coverage_history = []
        
        for loop_idx in range(self.max_loops):
            loop_count = loop_idx + 1
            
            current_tokens = self._calculate_message_tokens(messages)
            if current_tokens > self.max_token_budget:
                if self.verbose:
                    print(f"Token budget exceeded ({current_tokens} > {self.max_token_budget}), forcing answer...")
                
                final_answer, total_cost = self._force_final_answer(
                    messages, context, total_cost, "Token budget exceeded"
                )
                
                return {
                    "answer": final_answer,
                    "trajectory": trajectory,
                    "total_cost": total_cost,
                    "loops": loop_count,
                    "token_budget_exceeded": True,
                    **context.get_summary()
                }
            
            if self.verbose:
                print(f"Loop {loop_count}/{self.max_loops} (Tokens: {current_tokens}/{self.max_token_budget})")
            
            # Evaluate coverage state for targeted refinement
            coverage = scorer.score(context)
            coverage_history.append(coverage.ratio)
            
            # ── Evidence-based Stopping Strategy ───────────────────────────
            # 1. Full Coverage Reached
            if coverage.is_fully_covered and loop_count > 1:
                if self.verbose:
                    print(f"\n[Stopping Condition Met] All anchored sub-queries covered! Forcing final answer.")
                context.set_stop_signal({
                    "reason": "evidence_complete",
                    "loop": loop_count,
                    "coverage_ratio": coverage.ratio,
                })
                final_answer, total_cost = self._force_final_answer(
                    messages, context, total_cost, "All anchored sub-queries fully covered"
                )
                return {
                    "answer": final_answer,
                    "trajectory": trajectory,
                    "total_cost": total_cost,
                    "loops": loop_count,
                    "stop_reason": "evidence_complete",
                    **context.get_summary()
                }
            
            # 2. Diminishing Returns (Stagnant over last 2 loops)
            #    Skip stagnation check if there are unchased bridge entities.
            stagnation_window = 3  # len >= 3 gives last 2 loop intervals
            has_unchased = bool(context.get_unchased_entities())
            if len(coverage_history) >= stagnation_window and not has_unchased:
                recent_gain = coverage_history[-1] - coverage_history[-stagnation_window]
                if recent_gain < 0.01 and len(context.read_chunk_ids) > 0:
                    if self.verbose:
                        print(f"\n[Stopping Condition Met] Coverage stagnated over last 2 rounds (Gain: {recent_gain:.3f}). Forcing final answer.")
                    context.set_stop_signal({
                        "reason": "evidence_stagnation",
                        "loop": loop_count,
                        "coverage_ratio": coverage.ratio,
                        "recent_gain": recent_gain,
                    })
                    final_answer, total_cost = self._force_final_answer(
                        messages, context, total_cost, "Coverage stagnated"
                    )
                    return {
                        "answer": final_answer,
                        "trajectory": trajectory,
                        "total_cost": total_cost,
                        "loops": loop_count,
                        "stop_reason": "evidence_stagnation",
                        **context.get_summary()
                    }
            
            # 3. High Redundancy — most newly extracted evidence is
            #    near-duplicate of what we already have.
            redundancy_min_deposits = 4
            redundancy_ratio_threshold = 0.7
            if (
                len(context.evidence_deposit_stats) >= redundancy_min_deposits
                and not has_unchased
                and loop_count > 2
                and len(context.read_chunk_ids) > 0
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
                    context.set_stop_signal({
                        "reason": "high_redundancy",
                        "loop": loop_count,
                        "coverage_ratio": coverage.ratio,
                        "redundancy_ratio": redundancy_ratio,
                    })
                    final_answer, total_cost = self._force_final_answer(
                        messages, context, total_cost, "High evidence redundancy"
                    )
                    return {
                        "answer": final_answer,
                        "trajectory": trajectory,
                        "total_cost": total_cost,
                        "loops": loop_count,
                        "stop_reason": "high_redundancy",
                        **context.get_summary()
                    }
            
            temp_guidance_parts = []
            
            # ── "Unread chunks" nudge ──────────────────────────────────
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
                    "Based on the accumulated evidence, you still need to find information for the following missing gaps:\n"
                ]
                
                if self.verbose:
                    print(f"\n[Coverage Status] {len(coverage.uncovered_subqueries)} sub-queries remaining:")
                
                # ── Sub-query entity backfill ─────────────────────────
                # If bridge entities have been discovered, resolve pronoun
                # references in uncovered sub-queries so that downstream
                # expanders generate more targeted searches.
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
                
                # Classify each uncovered sub-query and collect them by type
                bridge_gaps: List[str] = []
                target_gaps: List[str] = []
                
                for sq in coverage.uncovered_subqueries:
                    effective_text = context.get_resolved_subquery(sq.subquery_idx)
                    classification, clf_cost = gap_classifier.classify(query, effective_text)
                    total_cost += clf_cost
                    context.set_subquery_classification(sq.subquery_idx, classification.gap_type)
                    
                    if classification.gap_type == "bridge_gap":
                        bridge_gaps.append(effective_text)
                    else:
                        target_gaps.append(effective_text)
                    
                    if self.verbose:
                        print(f"  - [{classification.gap_type}] {effective_text}")
                        print(f"    Reasoning: {classification.reasoning}")
                
                # Collect evidence summaries for the expanders
                evidence_summaries = [
                    e.sentence for e in context.evidence_bank
                ][-15:]
                search_hist = [
                    h.get("query", h.get("keywords", ""))
                    for h in context.search_history
                ]
                # Also extract previous search terms from trajectory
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
                
                # ── Gap-aware expansion for target gaps ──────────────
                expanded_target_queries: List[str] = []
                if target_gaps:
                    expand_result = gap_expander.expand(
                        original_query=query,
                        uncovered_subqueries=target_gaps,
                        evidence_summaries=evidence_summaries,
                        search_history=search_hist,
                    )
                    total_cost += expand_result["cost"]
                    expanded_target_queries = expand_result["queries"]
                    context.add_expansion({
                        "loop": loop_count,
                        "type": "gap_aware",
                        "uncovered": target_gaps,
                        "generated_queries": expanded_target_queries,
                    })
                    if self.verbose and expanded_target_queries:
                        print(f"  [GapAwareExpander] Generated {len(expanded_target_queries)} queries: {expanded_target_queries}")
                
                # ── Bridge query generation for bridge gaps ──────────
                expanded_bridge_queries: List[str] = []
                for bg in bridge_gaps:
                    bg_result = bridge_generator.generate(
                        bridge_gap=bg,
                        original_query=query,
                        evidence_summaries=evidence_summaries,
                    )
                    total_cost += bg_result["cost"]
                    expanded_bridge_queries.extend(bg_result["queries"])
                    context.add_expansion({
                        "loop": loop_count,
                        "type": "bridge",
                        "bridge_gap": bg,
                        "generated_queries": bg_result["queries"],
                    })
                    if self.verbose and bg_result["queries"]:
                        print(f"  [BridgeQueryGenerator] For '{bg}': {bg_result['queries']}")
                
                # ── Build structured guidance for the LLM ────────────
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
                
                for sq in coverage.uncovered_subqueries:
                    effective_text = context.get_resolved_subquery(sq.subquery_idx)
                    gap_type = context.get_subquery_classification(sq.subquery_idx)
                    
                    if gap_type == "bridge_gap":
                        suggested = [q for q in expanded_bridge_queries] if expanded_bridge_queries else []
                        advice = (
                            "**[Bridge Gap]** This is an intermediate prerequisite missing link. "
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
                        suggested = [q for q in expanded_target_queries] if expanded_target_queries else []
                        advice = (
                            "**[Target Gap]** This is the final target attribute.\n"
                        )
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
                    
                    # Show resolved text (with entity backfill) to the LLM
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
                # ── Guard 1: Minimum search rounds ────────────────────
                if search_count < self.min_search_rounds and not coverage.is_fully_covered:
                    if self.verbose:
                        print(f"  [MinSearchGuard] Only {search_count}/{self.min_search_rounds} search rounds done. Forcing continuation.")
                    force_msg = (
                        "You have NOT completed enough search rounds. "
                        "You MUST continue searching — use the suggested queries "
                        "from the coverage guidance above. "
                        "Do NOT provide a final answer yet."
                    )
                    messages.append({"role": "user", "content": force_msg})
                    continue
                
                # ── Guard 2: Auto-execute suggested queries ───────────
                if not coverage.is_fully_covered:
                    pending_queries = self._collect_pending_auto_queries(
                        context, loop_count, previous_searches
                    )
                    if pending_queries:
                        if self.verbose:
                            print(f"  [AutoExec] LLM gave up but {len(pending_queries)} suggested queries remain. Auto-executing...")
                        auto_results = self._auto_execute_queries(
                            pending_queries, context, trajectory,
                            previous_searches, loop_count,
                        )
                        search_count += auto_results["search_count"]
                        if auto_results["results_text"]:
                            messages.append({
                                "role": "user",
                                "content": (
                                    "## Auto-Executed Search Results\n"
                                    "The system automatically ran the suggested queries "
                                    "and read the top chunks. "
                                    "Review the results below and answer the question.\n\n"
                                    + auto_results["results_text"]
                                ),
                            })
                        continue
                
                # ── Guard 3: Unchased bridge entities ─────────────────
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
                    )
                    search_count += chase_result["search_count"]
                    total_cost += chase_result["cost"]
                    if chase_result["results_text"]:
                        messages.append({
                            "role": "user",
                            "content": (
                                "## Bridge Entity Chase Results\n"
                                "Bridge entities were discovered but not yet explored. "
                                "The system automatically searched and read the relevant "
                                "chunks. Use these results to answer:\n\n"
                                + chase_result["results_text"]
                            ),
                        })
                    continue
                
                final_answer = message.get("content", "")
                return {
                    "answer": final_answer,
                    "trajectory": trajectory,
                    "total_cost": total_cost,
                    "loops": loop_count,
                    **context.get_summary()
                }
            
            # Execute tool calls
            for tc in tool_calls:
                func_name = tc["function"]["name"]
                try:
                    func_args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError:
                    func_args = {}
                
                # ── Duplicate search detection ─────────────────────────
                search_key = self._normalize_search_key(func_name, func_args)
                if search_key is not None:
                    if search_key in previous_searches:
                        dup_result = (
                            f"DUPLICATE SEARCH BLOCKED: You already executed this exact search. "
                            f"Try different keywords/query, or call 'read_chunk' on promising Chunk IDs instead."
                        )
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": dup_result,
                        })
                        trajectory.append({
                            "loop": loop_count,
                            "tool_name": func_name,
                            "arguments": func_args,
                            "tool_result": dup_result,
                            "retrieved_tokens": 0,
                            "duplicate_blocked": True,
                        })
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
                
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": tool_result,
                })
                
                traj_entry = {
                    "loop": loop_count,
                    "tool_name": func_name,
                    "arguments": func_args,
                    "tool_result": tool_result,
                    **tool_log
                }
                trajectory.append(traj_entry)
            
            # ── Bridge entity extraction (after all tool calls) ───────
            new_evidence_this_loop = any(
                t["tool_name"] == "read_chunk"
                and t.get("evidence_deposited", 0) > 0
                and t["loop"] == loop_count
                for t in trajectory
            )
            if new_evidence_this_loop and context.evidence_bank:
                evidence_sentences = [e.sentence for e in context.evidence_bank][-15:]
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
            
                # ── Bridge entity auto-chase ─────────────────────────
                # When new bridge entities are discovered, proactively search
                # and read next-hop information instead of waiting for the LLM.
                if new_entities_found and context.get_unchased_entities():
                    if self.verbose:
                        print(f"\n  [AutoChase] New bridge entities found — auto-chasing next hop...")
                    chase_result = self._auto_chase_bridge_entities(
                        context=context,
                        trajectory=trajectory,
                        previous_searches=previous_searches,
                        loop_count=loop_count,
                        query=query,
                        entity_extractor=entity_extractor,
                    )
                    search_count += chase_result["search_count"]
                    total_cost += chase_result["cost"]
                    
                    if chase_result["results_text"]:
                        messages.append({
                            "role": "user",
                            "content": (
                                "## Bridge Entity Auto-Chase Results\n"
                                "The system discovered intermediate entities and automatically "
                                "searched for the next-hop information. Review the results below "
                                "and use them to answer the question:\n\n"
                                + chase_result["results_text"]
                            ),
                        })
                    
                    # Re-extract entities from newly read chunks
                    if chase_result["read_count"] > 0 and context.evidence_bank:
                        evidence_sentences = [e.sentence for e in context.evidence_bank][-15:]
                        re_extract = entity_extractor.extract(
                            original_query=query,
                            subqueries=subqueries,
                            evidence_sentences=evidence_sentences,
                        )
                        total_cost += re_extract["cost"]
                        for role2, entity2 in re_extract["entities"].items():
                            if role2 not in context.discovered_entities:
                                context.add_discovered_entity(role2, entity2)
                                if self.verbose:
                                    print(f"  [EntityExtract] Post-chase discovered: {role2} = {entity2}")
        
        # Max loops reached - force final answer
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
            **context.get_summary()
        }
