#!/usr/bin/env python3
"""
Evaluation script for ARAG predictions.

Usage:
    python scripts/eval.py \
        --predictions results/predictions.jsonl \
        --workers 10

    # 默认启用断点续评；评测结果写入独立精简文件（不修改原始 predictions）：
    #   默认同目录 <predictions_stem>_eval_scores.jsonl，可用 --eval-scores / --output 指定
    #   侧车仅含「已完结」样本：LLM 判分成功（answered）或无答案已本地计分（failed）；
    #   未跑完（pending）与判分失败待续跑（judge_failed）不会写入该文件。
    # 环境变量：EVAL_WAIT_TIMEOUT、EVAL_NO_PROGRESS_ROUNDS、EVAL_REQUEST_TIMEOUT、
    #   EVAL_JUDGE_MAX_RETRIES、EVAL_JUDGE_RETRY_DELAY_SEC、EVAL_JUDGE_RETRY_BACKOFF（见 .env.example）
    # 全部重判：  python scripts/eval.py -p results/predictions.jsonl --reeval-all
"""

import hashlib
import os
import json
import time
import re
import string
import argparse
import logging
from pathlib import Path
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Any, Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

from arag import LLMClient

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
    """可跳过 LLM 判分：eval_judge_ok 为真且签名一致；旧版行须带 eval_content_signature 且一致（无签名不缓存，避免把超时误记的 0 分当有效）。"""
    if not (pred_answer and str(pred_answer).strip()):
        return False
    sig = _eval_content_signature(pred_answer, gold_answer)

    if pred.get("eval_judge_ok") is False:
        return False

    if pred.get("eval_judge_ok") is True:
        stored = pred.get("eval_content_signature")
        return bool(stored) and stored == sig

    # 旧版 eval 写入的 llm_accuracy / contain_accuracy / status，无 eval_judge_ok
    if (
        pred.get("status") == "answered"
        and "llm_accuracy" in pred
        and "contain_accuracy" in pred
    ):
        old_sig = pred.get("eval_content_signature")
        return bool(old_sig) and old_sig == sig

    return False


def _upgrade_legacy_eval_fields(
    pred: Dict[str, Any], pred_answer: str, gold_answer: str
) -> None:
    """在命中旧版缓存时补全字段，便于下次用签名判断 pred/gold 是否变化。"""
    if pred.get("eval_judge_ok") is not True:
        pred["eval_judge_ok"] = True
    pred["eval_content_signature"] = _eval_content_signature(pred_answer, gold_answer)


def _write_jsonl_atomic(path: str, rows: List[Dict[str, Any]]) -> None:
    """整文件原子替换，避免写到一半损坏。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, p)


def default_eval_scores_path(predictions_path: str, output_dir: str = None) -> str:
    """默认：与 predictions 同 stem，文件名 <stem>_eval_scores.jsonl。"""
    pp = Path(predictions_path)
    name = f"{pp.stem}_eval_scores.jsonl"
    if output_dir:
        return str(Path(output_dir) / name)
    parent = pp.parent if str(pp.parent) != "." else Path(".")
    return str(parent / name)


def load_eval_scores_by_qid(eval_scores_path: str) -> Dict[str, Dict[str, Any]]:
    """读取已存在的评测结果文件，按 qid 索引（用于续跑）。"""
    out: Dict[str, Dict[str, Any]] = {}
    p = Path(eval_scores_path)
    if not p.is_file():
        return out
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            qid = obj.get("qid") if obj.get("qid") is not None else obj.get("id")
            if qid is None:
                continue
            out[str(qid)] = obj
    return out


def merge_eval_scores_into_predictions(
    predictions: List[Dict[str, Any]], by_qid: Dict[str, Dict[str, Any]]
) -> None:
    """把侧车文件中的分数合并进内存中的 prediction（不写回原始 predictions 文件）。"""
    merge_keys = (
        "llm_accuracy",
        "contain_accuracy",
        "status",
        "eval_judge_ok",
        "eval_content_signature",
    )
    for pred in predictions:
        qid = pred.get("qid") if pred.get("qid") is not None else pred.get("id")
        if qid is None:
            continue
        ev = by_qid.get(str(qid))
        if not ev:
            continue
        if ev.get("status") in ("pending", "judge_failed"):
            continue
        for k in merge_keys:
            if k not in ev:
                continue
            val = ev[k]
            if val is None:
                if k == "llm_accuracy":
                    pred.pop("llm_accuracy", None)
                elif k == "eval_content_signature":
                    pred.pop(k, None)
                continue
            pred[k] = val
        if ev.get("eval_judge_ok") is False:
            pred.pop("llm_accuracy", None)
            pred.pop("eval_content_signature", None)
        if "llm_accuracy" not in ev:
            pred.pop("llm_accuracy", None)


def build_lean_eval_rows(
    predictions: List[Dict[str, Any]],
    llm_scores: List[Optional[float]],
    contain_scores: List[float],
    statuses: List[str],
) -> List[Dict[str, Any]]:
    """
    构建写入侧车 JSONL 的行：仅包含已完结的样本。
    - answered：LLM 判分已成功（写 llm_accuracy）
    - failed：无有效预测，仅本地 contain 计分
    不包含 pending、judge_failed（未成功评测的不写入文件）。
    """
    rows: List[Dict[str, Any]] = []
    for idx, pred in enumerate(predictions):
        st = statuses[idx] if idx < len(statuses) else ""
        if st not in ("answered", "failed"):
            continue
        qid = pred.get("qid") if pred.get("qid") is not None else pred.get("id")
        ga = pred.get("gold_answer") if pred.get("gold_answer") is not None else pred.get("answer", "")
        pa = pred.get("pred_answer", "")
        if not isinstance(pa, str):
            pa = ""
        row: Dict[str, Any] = {
            "qid": qid,
            "question": pred.get("question", ""),
            "gold_answer": ga,
            "pred_answer": pa,
            "contain_accuracy": contain_scores[idx],
            "status": st,
        }
        if st == "answered":
            if pred.get("eval_judge_ok") is True and llm_scores[idx] is not None:
                row["llm_accuracy"] = llm_scores[idx]
        if "eval_judge_ok" in pred:
            row["eval_judge_ok"] = pred["eval_judge_ok"]
        sig = pred.get("eval_content_signature")
        if sig:
            row["eval_content_signature"] = sig
        rows.append(row)
    return rows


class Evaluator:
    """Evaluator for ARAG predictions."""
    
    def __init__(self, llm_client, predictions_path: str, eval_scores_path: str):
        self.llm_client = llm_client
        self.predictions_path = predictions_path
        self.eval_scores_path = eval_scores_path
        self.prediction_results = self.load_predictions()

    def _save_eval_checkpoint(
        self,
        llm_scores: List[Optional[float]],
        contain_scores: List[float],
        statuses: List[str],
    ) -> None:
        rows = build_lean_eval_rows(
            self.prediction_results, llm_scores, contain_scores, statuses
        )
        _write_jsonl_atomic(self.eval_scores_path, rows)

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
    ) -> Tuple[int, Optional[float], float, str, bool]:
        """
        评测单条。返回 (idx, llm_acc, contain_acc, status, used_llm_api)。
        used_llm_api=False 表示命中本地缓存，未调用判分 API。
        llm_acc 为 None 表示有预测但判分在重试用尽后仍失败（不计入 LLM 准确率分母）。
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
            qid = prediction.get("qid") or prediction.get("id")
            max_retries = max(1, int(os.getenv("EVAL_JUDGE_MAX_RETRIES", "5")))
            delay = float(os.getenv("EVAL_JUDGE_RETRY_DELAY_SEC", "2"))
            backoff = float(os.getenv("EVAL_JUDGE_RETRY_BACKOFF", "2"))

            judge_ok = False
            llm_acc: Optional[float] = None
            last_err: Optional[Exception] = None

            for attempt in range(max_retries):
                try:
                    llm_acc = self.calculate_llm_accuracy(pred_answer, gold_answer)
                    judge_ok = True
                    break
                except (requests.Timeout, requests.RequestException) as e:
                    last_err = e
                    logger.warning(
                        "LLM judge attempt %s/%s failed (idx=%s qid=%s): %s",
                        attempt + 1,
                        max_retries,
                        idx,
                        qid,
                        e,
                    )
                    if attempt + 1 < max_retries:
                        time.sleep(delay)
                        delay *= backoff
                except Exception as e:
                    logger.warning(
                        "LLM judge error (idx=%s qid=%s, no retry): %s",
                        idx,
                        qid,
                        e,
                    )
                    last_err = e
                    break

            if not judge_ok and last_err is not None:
                logger.error(
                    "LLM judge exhausted retries or aborted (idx=%s qid=%s): %s",
                    idx,
                    qid,
                    last_err,
                )

            contain_acc = float(self.calculate_contain(pred_answer, gold_answer))
            status = "answered" if judge_ok else "judge_failed"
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
        if resume:
            by_qid = load_eval_scores_by_qid(self.eval_scores_path)
            if by_qid:
                merge_eval_scores_into_predictions(self.prediction_results, by_qid)
                logger.info(
                    "已从评测侧车文件加载 %s 条: %s",
                    len(by_qid),
                    self.eval_scores_path,
                )

        llm_scores: List[Optional[float]] = [None] * len(self.prediction_results)
        contain_scores = [0.0] * len(self.prediction_results)
        statuses = [""] * len(self.prediction_results)
        
        cached = 0
        to_run: List[int] = []
        for idx, pred in enumerate(self.prediction_results):
            pa = pred.get("pred_answer", "")
            ga = pred.get("gold_answer") or pred.get("answer", "")
            if resume and isinstance(pa, str) and pa.strip() and _cache_hit_for_row(pred, pa, ga):
                la = pred.get("llm_accuracy")
                llm_scores[idx] = float(la) if la is not None else None
                ca = pred.get("contain_accuracy", 0)
                contain_scores[idx] = float(ca)
                statuses[idx] = pred.get("status") or "answered"
                pred["llm_accuracy"] = llm_scores[idx]
                pred["contain_accuracy"] = contain_scores[idx]
                pred["status"] = statuses[idx]
                if pred.get("eval_judge_ok") is not True:
                    _upgrade_legacy_eval_fields(pred, pa, ga)
                cached += 1
            else:
                to_run.append(idx)
        
        if cached:
            logger.info(
                "Resume: 跳过已成功判分的样本 %s 条，待评测（含失败重试、无答案本地计分）%s 条",
                cached,
                len(to_run),
            )

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        actual_output_dir = os.path.dirname(self.eval_scores_path) or "."
        eval_base_name = os.path.basename(self.eval_scores_path)
        total = len(self.prediction_results)

        if cached and not to_run:
            logger.info("全部样本均已缓存，未调用判分 API。")
            self._save_eval_checkpoint(llm_scores, contain_scores, statuses)

        pending_after = 0
        if to_run:
            wait_timeout = float(os.getenv("EVAL_WAIT_TIMEOUT", "90"))
            max_stale = int(os.getenv("EVAL_NO_PROGRESS_ROUNDS", "0"))
            stale_waits = 0
            executor = ThreadPoolExecutor(max_workers=max_workers)
            future_to_idx: Dict[Any, int] = {}
            pending = set()
            try:
                for idx in to_run:
                    fut = executor.submit(
                        self.evaluate_single,
                        idx,
                        self.prediction_results[idx],
                        resume=resume,
                    )
                    future_to_idx[fut] = idx
                pending = set(future_to_idx.keys())
                llm_api_calls = 0
                pbar = tqdm(total=total, desc="Evaluating", unit="sample")
                for _ in range(cached):
                    pbar.update(1)
                try:
                    while pending:
                        done, pending = wait(
                            pending,
                            timeout=wait_timeout,
                            return_when=FIRST_COMPLETED,
                        )
                        if not done:
                            stale_waits += 1
                            logger.warning(
                                "判分等待 %.0fs 内无任务结束（剩余 %s 个）；已写入检查点: %s",
                                wait_timeout,
                                len(pending),
                                self.eval_scores_path,
                            )
                            self._save_eval_checkpoint(llm_scores, contain_scores, statuses)
                            if max_stale > 0 and stale_waits >= max_stale:
                                logger.error(
                                    "已连续 %s 次无进展，退出；未完成项下次会自动续跑",
                                    max_stale,
                                )
                                break
                            continue
                        stale_waits = 0
                        for future in done:
                            idx = future_to_idx[future]
                            try:
                                idx2, llm_acc, contain_acc, status, used_llm = future.result()
                            except Exception:
                                logger.exception("评测任务失败 idx=%s", idx)
                                pred = self.prediction_results[idx]
                                pa = pred.get("pred_answer", "")
                                ga = pred.get("gold_answer") or pred.get("answer", "")
                                if isinstance(pa, str) and pa.strip():
                                    llm_acc = None
                                    contain_acc = float(self.calculate_contain(pa, ga))
                                    status = "judge_failed"
                                else:
                                    llm_acc = 0.0
                                    contain_acc = float(
                                        self.calculate_contain(pa, ga)
                                        if isinstance(pa, str)
                                        else 0
                                    )
                                    status = "failed"
                                pred["eval_judge_ok"] = False
                                pred.pop("eval_content_signature", None)
                                used_llm = True
                            else:
                                if idx2 != idx:
                                    logger.warning("idx mismatch future %s vs %s", idx2, idx)
                                if used_llm:
                                    llm_api_calls += 1
                            llm_scores[idx] = llm_acc
                            contain_scores[idx] = contain_acc
                            statuses[idx] = status
                            pred = self.prediction_results[idx]
                            if status == "answered":
                                pred["llm_accuracy"] = llm_acc
                            else:
                                pred.pop("llm_accuracy", None)
                            pred["contain_accuracy"] = contain_acc
                            pred["status"] = status
                            denom = sum(1 for s in statuses if s)
                            llm_judged_total = sum(1 for s in statuses if s == "answered")
                            with_pred_total = sum(
                                1 for s in statuses if s in ("answered", "judge_failed")
                            )
                            if llm_judged_total > 0:
                                current_llm_acc = sum(
                                    llm_scores[i]
                                    for i, s in enumerate(statuses)
                                    if s == "answered" and llm_scores[i] is not None
                                ) / llm_judged_total
                            else:
                                current_llm_acc = 0.0
                            if with_pred_total > 0:
                                current_contain_acc = sum(
                                    contain_scores[i]
                                    for i, s in enumerate(statuses)
                                    if s in ("answered", "judge_failed")
                                ) / with_pred_total
                            else:
                                current_contain_acc = 0.0
                            answer_rate = with_pred_total / denom if denom else 0.0
                            pbar.set_postfix(
                                {
                                    "Answered": f"{answer_rate:.1%}",
                                    "LLM_Acc": f"{current_llm_acc:.3f}",
                                    "Contain": f"{current_contain_acc:.3f}",
                                    "LLM_API": llm_api_calls,
                                }
                            )
                            pbar.update(1)
                            self._save_eval_checkpoint(llm_scores, contain_scores, statuses)
                except KeyboardInterrupt:
                    logger.warning("用户中断，正在保存已写入的评测结果…")
                    self._save_eval_checkpoint(llm_scores, contain_scores, statuses)
                    raise
                finally:
                    pbar.close()
            finally:
                executor.shutdown(wait=False, cancel_futures=False)
            pending_after = len(pending)
            if pending_after:
                logger.warning(
                    "尚有 %s 个判分任务未结束（可能仍在请求 API）；已保存进度，可稍后重跑同一文件续评",
                    pending_after,
                )
        
        # Statistics（LLM 准确率仅统计判分成功的样本；超时/重试用尽记为 judge_failed，不计入分母）
        total_samples = len(self.prediction_results)
        llm_judged_samples = sum(1 for s in statuses if s == "answered")
        judge_failed_samples = sum(1 for s in statuses if s == "judge_failed")
        failed_samples = sum(1 for s in statuses if s == "failed")
        answered_samples = llm_judged_samples + judge_failed_samples
        answer_rate = answered_samples / total_samples if total_samples > 0 else 0

        if llm_judged_samples > 0:
            llm_accuracy = sum(
                llm_scores[i]
                for i, s in enumerate(statuses)
                if s == "answered" and llm_scores[i] is not None
            ) / llm_judged_samples
        else:
            llm_accuracy = 0.0

        if answered_samples > 0:
            contain_accuracy = sum(
                contain_scores[i]
                for i, s in enumerate(statuses)
                if s in ("answered", "judge_failed")
            ) / answered_samples
        else:
            contain_accuracy = 0.0
        
        # Cost and token statistics
        total_cost = sum(p.get('total_cost', 0) for p in self.prediction_results)
        total_retrieved_tokens = sum(p.get('total_retrieved_tokens', 0) for p in self.prediction_results)
        avg_cost = total_cost / len(self.prediction_results) if self.prediction_results else 0
        avg_retrieved_tokens = total_retrieved_tokens / len(self.prediction_results) if self.prediction_results else 0
        avg_loops = sum(p.get('loops', 0) for p in self.prediction_results) / len(self.prediction_results) if self.prediction_results else 0
        
        logger.info("Evaluation Results:")
        logger.info("  Total Samples: %s", total_samples)
        logger.info(
            "  With prediction: %s (%s) | LLM judged: %s | Judge failed: %s | No prediction: %s",
            answered_samples,
            f"{answer_rate:.2%}",
            llm_judged_samples,
            judge_failed_samples,
            failed_samples,
        )
        logger.info("  LLM Accuracy (judged only): %s", f"{llm_accuracy:.4f}")
        logger.info("  Contain Accuracy: %s", f"{contain_accuracy:.4f}")
        if judge_failed_samples:
            logger.warning(
                "有 %s 条判分未成功（已重试）；未记 LLM 分，请稍后重跑同一命令续判。",
                judge_failed_samples,
            )
        logger.info(f"  Total Cost: ${total_cost:.4f}")
        logger.info(f"  Avg Loops: {avg_loops:.2f}")
        
        self._save_eval_checkpoint(llm_scores, contain_scores, statuses)

        summary_stem = Path(eval_base_name).stem
        summary_path = os.path.join(actual_output_dir, f"{summary_stem}_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump({
                "total_samples": total_samples,
                "answered_samples": answered_samples,
                "llm_judged_samples": llm_judged_samples,
                "judge_failed_samples": judge_failed_samples,
                "failed_samples": failed_samples,
                "answer_rate": round(answer_rate, 4),
                "llm_accuracy": llm_accuracy,
                "contain_accuracy": contain_accuracy,
                "correct_by_llm": int(
                    sum(s for s in llm_scores if s is not None)
                ),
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
    parser.add_argument("--output", "-o", type=str, default=None, help="评测输出目录（侧车文件与 summary 默认写在此）")
    parser.add_argument(
        "--eval-scores",
        type=str,
        default=None,
        help="精简评测结果 jsonl 路径（默认：<predictions_stem>_eval_scores.jsonl）",
    )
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
    eval_scores_path = args.eval_scores or default_eval_scores_path(
        args.predictions, args.output
    )
    logger.info("Predictions (只读): %s", args.predictions)
    logger.info("Eval scores 输出: %s", eval_scores_path)
    logger.info("Workers: %s", args.workers)
    logger.info("Resume cache: %s", not args.reeval_all)
    logger.info("%s", "=" * 60 + "\n")
    
    # Create LLM client from environment variables
    llm_client = LLMClient(
        model=os.getenv('ARAG_MODEL', 'gpt-4o-mini'),
        api_key=os.getenv('ARAG_API_KEY'),
        base_url=os.getenv('ARAG_BASE_URL', 'https://api.openai.com/v1'),
    )
    _eval_to = os.getenv("EVAL_REQUEST_TIMEOUT")
    if _eval_to:
        llm_client.request_timeout = float(_eval_to)
        logger.info("EVAL_REQUEST_TIMEOUT=%s（判分 HTTP 超时）", _eval_to)
    logger.info(
        "判分重试: EVAL_JUDGE_MAX_RETRIES=%s, EVAL_JUDGE_RETRY_DELAY_SEC=%s, EVAL_JUDGE_RETRY_BACKOFF=%s",
        os.getenv("EVAL_JUDGE_MAX_RETRIES", "5"),
        os.getenv("EVAL_JUDGE_RETRY_DELAY_SEC", "2"),
        os.getenv("EVAL_JUDGE_RETRY_BACKOFF", "2"),
    )
    
    evaluator = Evaluator(llm_client, args.predictions, eval_scores_path)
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
