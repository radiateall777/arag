#!/usr/bin/env python3
"""
Evaluation script for ARAG predictions.

Usage:
    python scripts/eval.py \
        --predictions results/predictions.jsonl \
        --workers 10

    # 默认启用断点续评：已成功 LLM 判分的行会跳过，仅重试失败项或 pred/gold 有变化的行
    # 全部重判：
    python scripts/eval.py -p results/predictions.jsonl --reeval-all
"""

import hashlib
import os
import json
import re
import string
import argparse
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import requests
from tqdm import tqdm

from arag import LLMClient, Config

logger = logging.getLogger(__name__)


def normalize_answer(s):
    """Normalize answer for comparison."""
    if s is None:
        return ""
    if not isinstance(s, str):
        s = str(s)
    
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    
    def white_space_fix(text):
        return " ".join(text.split())
    
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    
    def lower(text):
        return text.lower()
    
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def _eval_content_signature(pred_answer: str, gold_answer: str) -> str:
    """用于判断预测或标准答案是否变化；变化则需重新 LLM 判分。"""
    h = hashlib.sha256()
    h.update((pred_answer or "").encode("utf-8"))
    h.update(b"\xff")
    h.update((str(gold_answer) if gold_answer is not None else "").encode("utf-8"))
    return h.hexdigest()


def _cache_hit_for_row(pred: Dict[str, Any], pred_answer: str, gold_answer: str) -> bool:
    """已成功 LLM 判分且 pred/gold 未变，可跳过 API。"""
    if not (pred_answer and str(pred_answer).strip()):
        return False
    if pred.get("eval_judge_ok") is not True:
        return False
    stored = pred.get("eval_content_signature")
    if not stored:
        return False
    return stored == _eval_content_signature(pred_answer, gold_answer)


class Evaluator:
    """Evaluator for ARAG predictions."""
    
    def __init__(self, llm_client, predictions_path):
        self.llm_client = llm_client
        self.predictions_path = predictions_path
        self.prediction_results = self.load_predictions()
    
    def load_predictions(self):
        """Load predictions from file."""
        if self.predictions_path.endswith('.jsonl'):
            prediction_results = []
            with open(self.predictions_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        prediction_results.append(json.loads(line))
        else:
            with open(self.predictions_path, 'r', encoding='utf-8') as f:
                prediction_results = json.load(f)
        return prediction_results
    
    def calculate_llm_accuracy(self, pred_answer, gold_answer):
        """Use LLM to judge if prediction is correct."""
        system_prompt = "You are an expert evaluator."
        user_prompt = f"""Please evaluate if the generated answer is correct by comparing it with the gold answer.
Generated answer: {pred_answer}
Gold answer: {gold_answer}

The generated answer should be considered correct if it:
1. Contains the key information from the gold answer
2. Is factually accurate and consistent with the gold answer
3. Does not contain any contradicting information

Respond with ONLY 'correct' or 'incorrect'.
Response:"""
        
        response, _ = self.llm_client.generate(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0
        )
        
        if (response or "").strip().lower() == "correct":
            return 1.0
        else:
            return 0.0
    
    def calculate_contain(self, pred_answer, gold_answer):
        """Check if gold answer is contained in prediction."""
        if not pred_answer or not gold_answer:
            return 0
        s1 = normalize_answer(pred_answer)
        s2 = normalize_answer(gold_answer)
        if s2 in s1:
            return 1
        else:
            return 0
    
    def evaluate_single(
        self,
        idx: int,
        prediction: Dict[str, Any],
        *,
        resume: bool,
    ) -> Tuple[int, float, float, str, bool]:
        """
        评测单条。返回 (idx, llm_acc, contain_acc, status, used_llm_api)。
        used_llm_api=False 表示命中本地缓存，未调用判分 API。
        """
        pred_answer = prediction.get("pred_answer", "")
        gold_answer = prediction.get("gold_answer") or prediction.get("answer", "")
        
        if not isinstance(pred_answer, str):
            prediction["eval_judge_ok"] = False
            prediction.pop("eval_content_signature", None)
            return idx, 0.0, 0.0, "failed", False
        
        has_answer = pred_answer and pred_answer.strip() != ""
        
        if resume and has_answer and _cache_hit_for_row(prediction, pred_answer, gold_answer):
            llm_acc = float(prediction.get("llm_accuracy", 0.0))
            ca = prediction.get("contain_accuracy", 0)
            contain_acc = float(ca)
            status = prediction.get("status") or "answered"
            return idx, llm_acc, contain_acc, status, False
        
        if has_answer:
            judge_ok = False
            try:
                llm_acc = self.calculate_llm_accuracy(pred_answer, gold_answer)
                judge_ok = True
            except requests.Timeout as e:
                qid = prediction.get("qid") or prediction.get("id")
                logger.warning(
                    "LLM judge timeout (idx=%s qid=%s): %s", idx, qid, e
                )
                llm_acc = 0.0
            except requests.RequestException as e:
                qid = prediction.get("qid") or prediction.get("id")
                logger.warning(
                    "LLM judge request failed (idx=%s qid=%s): %s", idx, qid, e
                )
                llm_acc = 0.0
            except Exception as e:
                qid = prediction.get("qid") or prediction.get("id")
                logger.warning(
                    "LLM judge error (idx=%s qid=%s): %s", idx, qid, e
                )
                llm_acc = 0.0
            contain_acc = float(self.calculate_contain(pred_answer, gold_answer))
            status = "answered"
            prediction["eval_judge_ok"] = judge_ok
            if judge_ok:
                prediction["eval_content_signature"] = _eval_content_signature(
                    pred_answer, gold_answer
                )
            else:
                prediction.pop("eval_content_signature", None)
        else:
            llm_acc = 0.0
            contain_acc = float(self.calculate_contain(pred_answer, gold_answer))
            status = "failed"
            prediction["eval_judge_ok"] = False
            prediction.pop("eval_content_signature", None)
        
        return idx, llm_acc, contain_acc, status, True
    
    def evaluate(
        self,
        max_workers: int,
        output_dir: str = None,
        *,
        resume: bool = True,
    ) -> Tuple[float, float]:
        """Run evaluation with concurrent processing."""
        llm_scores = [0.0] * len(self.prediction_results)
        contain_scores = [0.0] * len(self.prediction_results)
        statuses = [""] * len(self.prediction_results)
        
        cached = 0
        to_run: List[int] = []
        for idx, pred in enumerate(self.prediction_results):
            pa = pred.get("pred_answer", "")
            ga = pred.get("gold_answer") or pred.get("answer", "")
            if resume and isinstance(pa, str) and pa.strip() and _cache_hit_for_row(pred, pa, ga):
                llm_scores[idx] = float(pred.get("llm_accuracy", 0.0))
                ca = pred.get("contain_accuracy", 0)
                contain_scores[idx] = float(ca)
                statuses[idx] = pred.get("status") or "answered"
                pred["llm_accuracy"] = llm_scores[idx]
                pred["contain_accuracy"] = contain_scores[idx]
                pred["status"] = statuses[idx]
                cached += 1
            else:
                to_run.append(idx)
        
        if cached:
            logger.info(
                "Resume: 跳过已成功判分的样本 %s 条，待评测（含失败重试、无答案本地计分）%s 条",
                cached,
                len(to_run),
            )
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    self.evaluate_single, idx, self.prediction_results[idx], resume=resume
                ): idx
                for idx in to_run
            }
            
            completed = 0
            total = len(self.prediction_results)
            pbar = tqdm(total=total, desc="Evaluating", unit="sample")
            for _ in range(cached):
                pbar.update(1)
            
            llm_api_calls = 0
            
            for future in as_completed(futures):
                idx, llm_acc, contain_acc, status, used_llm = future.result()
                llm_scores[idx] = llm_acc
                contain_scores[idx] = contain_acc
                statuses[idx] = status
                self.prediction_results[idx]["llm_accuracy"] = llm_acc
                self.prediction_results[idx]["contain_accuracy"] = contain_acc
                self.prediction_results[idx]["status"] = status
                
                if used_llm:
                    llm_api_calls += 1
                completed += 1
                
                denom = cached + completed
                answered_total = sum(1 for s in statuses if s == "answered")
                if answered_total > 0:
                    current_llm_acc = sum(llm_scores[i] for i, s in enumerate(statuses) if s == "answered") / answered_total
                    current_contain_acc = sum(contain_scores[i] for i, s in enumerate(statuses) if s == "answered") / answered_total
                else:
                    current_llm_acc = 0.0
                    current_contain_acc = 0.0
                
                answer_rate = answered_total / denom if denom else 0.0
                pbar.set_postfix({
                    'Answered': f'{answer_rate:.1%}',
                    'LLM_Acc': f'{current_llm_acc:.3f}',
                    'Contain': f'{current_contain_acc:.3f}',
                    'LLM_API': llm_api_calls,
                })
                pbar.update(1)
            pbar.close()
        
        if cached and not to_run:
            logger.info("全部样本均已缓存，未调用判分 API。")
        
        # Statistics
        total_samples = len(self.prediction_results)
        answered_samples = sum(1 for s in statuses if s == "answered")
        failed_samples = sum(1 for s in statuses if s == "failed")
        answer_rate = answered_samples / total_samples if total_samples > 0 else 0
        
        if answered_samples > 0:
            llm_accuracy = sum(llm_scores) / answered_samples
            contain_accuracy = sum(contain_scores) / answered_samples
        else:
            llm_accuracy = 0.0
            contain_accuracy = 0.0
        
        # Cost and token statistics
        total_cost = sum(p.get('total_cost', 0) for p in self.prediction_results)
        total_retrieved_tokens = sum(p.get('total_retrieved_tokens', 0) for p in self.prediction_results)
        avg_cost = total_cost / len(self.prediction_results) if self.prediction_results else 0
        avg_retrieved_tokens = total_retrieved_tokens / len(self.prediction_results) if self.prediction_results else 0
        avg_loops = sum(p.get('loops', 0) for p in self.prediction_results) / len(self.prediction_results) if self.prediction_results else 0
        
        logger.info(f"Evaluation Results:")
        logger.info(f"  Total Samples: {total_samples}")
        logger.info(f"  Answered: {answered_samples} ({answer_rate:.2%})")
        logger.info(f"  Failed: {failed_samples}")
        logger.info(f"  LLM Accuracy: {llm_accuracy:.4f}")
        logger.info(f"  Contain Accuracy: {contain_accuracy:.4f}")
        logger.info(f"  Total Cost: ${total_cost:.4f}")
        logger.info(f"  Avg Loops: {avg_loops:.2f}")
        
        # Save results
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            actual_output_dir = output_dir
        else:
            actual_output_dir = os.path.dirname(self.predictions_path)
        
        base_name = os.path.basename(self.predictions_path)
        
        # Save predictions with evaluation
        output_predictions_path = os.path.join(actual_output_dir, base_name)
        if self.predictions_path.endswith('.jsonl'):
            with open(output_predictions_path, "w", encoding="utf-8") as f:
                for pred in self.prediction_results:
                    f.write(json.dumps(pred, ensure_ascii=False) + '\n')
        else:
            with open(output_predictions_path, "w", encoding="utf-8") as f:
                json.dump(self.prediction_results, f, ensure_ascii=False, indent=4)
        
        # Save summary
        if base_name.endswith('.jsonl'):
            summary_name = base_name.replace('.jsonl', '_eval_summary.json')
        elif base_name.endswith('.json'):
            summary_name = base_name.replace('.json', '_eval_summary.json')
        else:
            summary_name = "eval_summary.json"
        
        summary_path = os.path.join(actual_output_dir, summary_name)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump({
                "total_samples": total_samples,
                "answered_samples": answered_samples,
                "failed_samples": failed_samples,
                "answer_rate": round(answer_rate, 4),
                "llm_accuracy": llm_accuracy,
                "contain_accuracy": contain_accuracy,
                "correct_by_llm": int(sum(llm_scores)),
                "correct_by_contain": int(sum(contain_scores)),
                "total_cost": round(total_cost, 6),
                "avg_cost_per_question": round(avg_cost, 6),
                "total_retrieved_tokens": int(total_retrieved_tokens),
                "avg_retrieved_tokens": round(avg_retrieved_tokens, 1),
                "avg_loops": round(avg_loops, 2)
            }, f, ensure_ascii=False, indent=4)
        
        logger.info(f"Summary saved to: {summary_path}")
        
        return llm_accuracy, contain_accuracy


def main():
    parser = argparse.ArgumentParser(description="Evaluate ARAG predictions")
    parser.add_argument("--predictions", "-p", required=True, help="Predictions file path (.json or .jsonl)")
    parser.add_argument("--workers", "-w", type=int, default=10, help="Number of concurrent workers")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output directory")
    parser.add_argument(
        "--reeval-all",
        action="store_true",
        help="忽略已有判分缓存，对所有样本重新调用 LLM 判分",
    )
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    logger.info("%s", "\n" + "=" * 60)
    logger.info("ARAG Evaluation")
    logger.info("%s", "=" * 60)
    logger.info("Predictions: %s", args.predictions)
    logger.info("Workers: %s", args.workers)
    logger.info("Resume cache: %s", not args.reeval_all)
    logger.info("%s", "=" * 60 + "\n")
    
    # Create LLM client from environment variables
    llm_client = LLMClient(
        model=os.getenv('ARAG_MODEL', 'gpt-4o-mini'),
        api_key=os.getenv('ARAG_API_KEY'),
        base_url=os.getenv('ARAG_BASE_URL', 'https://api.openai.com/v1')
    )
    
    evaluator = Evaluator(llm_client, args.predictions)
    llm_acc, contain_acc = evaluator.evaluate(
        max_workers=args.workers,
        output_dir=args.output,
        resume=not args.reeval_all,
    )
    
    logger.info("%s", "\n" + "=" * 60)
    logger.info("Results")
    logger.info("%s", "=" * 60)
    logger.info("LLM Accuracy: %.4f", llm_acc)
    logger.info("Contain Accuracy: %.4f", contain_acc)
    logger.info("%s", "=" * 60 + "\n")


if __name__ == "__main__":
    main()
