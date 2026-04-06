"""
pipeline/evaluator.py
=================================
Keyword extraction evaluation framework.

Metrics:
  - Precision @ K
  - Recall @ K
  - F1-Score @ K
  - ROUGE-1 (precision/recall/F1 on token overlap)
  - Average Precision (AP) / MAP
  - Jaccard similarity

Used for comparing extracted keywords against ground-truth labels.
"""

import re
from collections import Counter
from typing import Optional


class KeywordEvaluator:
    """
    Evaluation toolkit for comparing extracted keywords
    against ground-truth keyword sets.

    Handles:
      - Exact match
      - Stem-match (partial)
      - Fuzzy matching (for near-duplicates)
    """

    def evaluate(self, predicted: list, ground_truth: list,
                 k: int = None, fuzzy: bool = True) -> dict:
        """
        Compute all evaluation metrics.

        Parameters
        ----------
        predicted    : list of (keyword, score) tuples or plain strings
        ground_truth : list of gold-standard keyword strings
        k            : evaluate @K (default: all predicted)
        fuzzy        : use stem matching in addition to exact

        Returns
        -------
        dict with precision, recall, f1, rouge1, ap, jaccard
        """
        # Normalize inputs
        pred_kws = self._normalize_list(predicted)
        gold_kws = self._normalize_list(ground_truth)

        if k:
            pred_kws = pred_kws[:k]

        if not pred_kws or not gold_kws:
            return self._zero_metrics()

        # Match function
        if fuzzy:
            match_fn = self._stem_match
        else:
            match_fn = lambda a, b: a == b

        # Precision / Recall / F1
        tp = sum(
            1 for p in pred_kws
            if any(match_fn(p, g) for g in gold_kws)
        )
        precision = tp / len(pred_kws) if pred_kws else 0.0
        recall    = tp / len(gold_kws) if gold_kws else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        # ROUGE-1 (token-level overlap)
        rouge = self._rouge1(pred_kws, gold_kws)

        # Average Precision
        ap = self._average_precision(pred_kws, gold_kws, match_fn)

        # Jaccard (set overlap)
        pred_set = set(pred_kws)
        gold_set = set(gold_kws)
        jaccard = (len(pred_set & gold_set) /
                   len(pred_set | gold_set)) if (pred_set | gold_set) else 0.0

        return {
            "precision":        round(precision, 4),
            "recall":           round(recall, 4),
            "f1_score":         round(f1, 4),
            "rouge1_precision": round(rouge["precision"], 4),
            "rouge1_recall":    round(rouge["recall"],    4),
            "rouge1_f1":        round(rouge["f1"],        4),
            "average_precision":round(ap, 4),
            "jaccard":          round(jaccard, 4),
            "tp_count":         tp,
            "predicted_count":  len(pred_kws),
            "gold_count":       len(gold_kws),
        }

    def compare_methods(self, method_results: dict,
                        ground_truth: list, k: int = 15) -> dict:
        """
        Evaluate multiple extraction methods against ground truth.

        Returns
        -------
        dict {method_name: metrics_dict}
        """
        comparison = {}
        for method, result in method_results.items():
            kws = result.keywords if hasattr(result, 'keywords') else result
            comparison[method] = self.evaluate(kws, ground_truth, k=k)
        return comparison

    def best_method(self, comparison: dict, metric: str = "f1_score") -> str:
        """Return the method with the highest value for a given metric."""
        return max(comparison, key=lambda m: comparison[m].get(metric, 0))

    # ── ROUGE-1 ───────────────────────────────────────────────────────────────

    def _rouge1(self, predicted: list, reference: list) -> dict:
        """
        ROUGE-1: Unigram recall/precision/F1 between predicted and
        reference keyword sets (token-level).
        """
        pred_tokens = Counter(
            token
            for kw in predicted
            for token in kw.split()
        )
        ref_tokens = Counter(
            token
            for kw in reference
            for token in kw.split()
        )

        if not pred_tokens or not ref_tokens:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        overlap = sum((pred_tokens & ref_tokens).values())
        precision = overlap / sum(pred_tokens.values())
        recall    = overlap / sum(ref_tokens.values())
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)

        return {"precision": precision, "recall": recall, "f1": f1}

    # ── Average Precision ─────────────────────────────────────────────────────

    def _average_precision(self, predicted: list, ground_truth: list,
                           match_fn) -> float:
        """
        AP = average of precision@K for each rank K where a relevant
        item appears in the ranked predicted list.
        """
        if not ground_truth:
            return 0.0

        hits = 0
        sum_precision = 0.0

        for k, pred in enumerate(predicted, 1):
            if any(match_fn(pred, g) for g in ground_truth):
                hits += 1
                sum_precision += hits / k

        return sum_precision / len(ground_truth)

    # ── Normalization / Matching ──────────────────────────────────────────────

    def _normalize_list(self, items) -> list:
        """Convert (keyword, score) tuples or plain strings to lowercase strings."""
        result = []
        for item in items:
            if isinstance(item, (tuple, list)):
                result.append(str(item[0]).lower().strip())
            else:
                result.append(str(item).lower().strip())
        return [r for r in result if r]

    def _stem_match(self, a: str, b: str) -> bool:
        """
        Check if two keyphrases match after basic stemming.
        Also handles substring match for compound phrases.
        """
        if a == b:
            return True
        # Token-level overlap: if 50%+ tokens match
        a_tokens = set(self._basic_stem(t) for t in a.split())
        b_tokens = set(self._basic_stem(t) for t in b.split())
        if not a_tokens or not b_tokens:
            return False
        overlap = len(a_tokens & b_tokens)
        return overlap / max(len(a_tokens), len(b_tokens)) >= 0.6

    def _basic_stem(self, word: str) -> str:
        for suffix in ["ing", "tion", "tions", "ed", "er", "ly", "al", "ic",
                       "ment", "ness", "istic"]:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[: -len(suffix)]
        return word

    def _zero_metrics(self) -> dict:
        return {
            "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
            "rouge1_precision": 0.0, "rouge1_recall": 0.0, "rouge1_f1": 0.0,
            "average_precision": 0.0, "jaccard": 0.0,
            "tp_count": 0, "predicted_count": 0, "gold_count": 0,
        }


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    evaluator = KeywordEvaluator()

    predicted = [
        ("deep learning", 0.95), ("transformer architecture", 0.90),
        ("natural language processing", 0.85), ("bert model", 0.80),
        ("attention mechanism", 0.75), ("neural network", 0.70),
        ("text classification", 0.65), ("machine translation", 0.60),
        ("pre-trained model", 0.55), ("fine-tuning", 0.50),
    ]
    ground_truth = [
        "deep learning", "transformer", "nlp", "bert",
        "attention mechanism", "pre-training", "text classification",
        "knowledge distillation",
    ]

    metrics = evaluator.evaluate(predicted, ground_truth, k=10, fuzzy=True)
    print("\n📊 Evaluation Metrics:")
    print(f"  Precision@10  : {metrics['precision']:.4f}")
    print(f"  Recall@10     : {metrics['recall']:.4f}")
    print(f"  F1-Score@10   : {metrics['f1_score']:.4f}")
    print(f"  ROUGE-1 F1    : {metrics['rouge1_f1']:.4f}")
    print(f"  Avg Precision : {metrics['average_precision']:.4f}")
    print(f"  Jaccard       : {metrics['jaccard']:.4f}")
    print(f"  TP / Pred / Gold: {metrics['tp_count']} / {metrics['predicted_count']} / {metrics['gold_count']}")
