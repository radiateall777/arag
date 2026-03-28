"""Base agent implementation for ARAG."""

import json
import logging
from typing import Any, Dict, List, Optional

import tiktoken

from arag.core.context import AgentContext
from arag.core.coverage import CoverageScorer
from arag.core.decomposer import SubqueryDecomposer
from arag.core.llm import LLMClient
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
        verbose: bool = False,
    ):
        self.llm = llm_client
        self.tools = tools
        self.system_prompt = system_prompt or "You are a helpful assistant."
        self.max_loops = max_loops
        self.max_token_budget = max_token_budget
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
    
    def run(self, query: str) -> Dict[str, Any]:
        context = AgentContext()
        trajectory = []
        total_cost = 0.0
        loop_count = 0
        tool_schemas = self.tools.get_all_schemas()
        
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
            stagnation_window = 3  # len >= 3 gives last 2 loop intervals
            if len(coverage_history) >= stagnation_window:
                recent_gain = coverage_history[-1] - coverage_history[-stagnation_window]
                if recent_gain < 0.01:
                    if self.verbose:
                        print(f"\n[Stopping Condition Met] Coverage stagnated over last 2 rounds (Gain: {recent_gain:.3f}). Forcing final answer.")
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
            
            temp_guidance_added = False
            
            if loop_count > 1 and not coverage.is_fully_covered:
                uncovered_text = "\n".join(f"- {sq.subquery_text}" for sq in coverage.uncovered_subqueries)
                status_text = f"## Coverage Status Update\n" \
                              f"Based on the accumulated evidence, you still need to find information for the following missing gaps:\n" \
                              f"{uncovered_text}\n\n" \
                              f"Focus your next tool calls EXCLUSIVELY on finding these missing pieces. Do not search for information you have already found."
                
                guidance_msg = {"role": "user", "content": status_text}
                messages.append(guidance_msg)
                temp_guidance_added = True
                
                if self.verbose:
                    print(f"\n[Coverage Status] {len(coverage.uncovered_subqueries)} sub-queries remaining:")
                    for sq in coverage.uncovered_subqueries:
                        print(f"  - {sq.subquery_text}")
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
                # No tool calls - agent is done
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
                
                # Record trajectory (same format as original A-RAG)
                traj_entry = {
                    "loop": loop_count,
                    "tool_name": func_name,
                    "arguments": func_args,
                    "tool_result": tool_result,
                    **tool_log  # includes retrieved_tokens, chunks_found, etc.
                }
                trajectory.append(traj_entry)
        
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
