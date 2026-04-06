"""
pipeline/ranker.py
=================================
Ensemble ranking, semantic deduplication, and unified scoring.

Features:
  - Merge outputs from multiple extraction methods
  - Semantic deduplication (Jaccard + edit distance)
  - Composite scoring: Relevance × Frequency × Position
  - Keyword overlap analysis (Jaccard similarity)
  - Domain classification
"""

import re
from collections import defaultdict
from typing import Optional


# ── Research domain vocabulary ────────────────────────────────────────────────
DOMAIN_VOCAB = {
    "Computer Science / AI": [
        "neural","network","deep","learning","transformer","bert","gpt","model",
        "algorithm","machine","classification","nlp","natural language","embedding",
        "attention","gradient","optimizer","training","inference","dataset",
        "accuracy","precision","recall","f1","benchmark","cuda","gpu",
        "convolutional","recurrent","lstm","gnn","graph","semantic",
    ],
    "Computer Vision": [
        "image","visual","pixel","segmentation","detection","recognition",
        "resnet","vgg","yolo","cnn","object","feature","convolution",
        "pooling","augmentation","bounding box","localization","gan",
    ],
    "Biomedical / Healthcare": [
        "clinical","patient","medical","drug","disease","dna","gene","protein",
        "genomic","diagnosis","therapy","treatment","health","cancer","cell",
        "biological","mrna","sequence","mutation","biomarker",
    ],
    "Cybersecurity": [
        "attack","malware","firewall","intrusion","vulnerability","exploit",
        "cryptography","encryption","authentication","threat","ransomware",
        "phishing","network security","zero trust","blockchain",
    ],
    "Finance / Economics": [
        "stock","market","portfolio","trading","risk","return","asset",
        "investment","financial","forecast","regression","volatility",
        "economic","exchange","derivative","hedge","fund",
    ],
    "Robotics / IoT": [
        "robot","sensor","actuator","autonomous","pid","lidar","slam",
        "control","embedded","microcontroller","iot","raspberry","arduino",
        "motion","path planning","localization","odometry",
    ],
}


class EnsembleRanker:
    """
    Combines outputs from multiple keyword extractors into a single
    ranked list using configurable ensemble strategies.
    """

    def __init__(self,
                 method_weights: dict = None,
                 dedup_threshold: float = 0.6,
                 position_boost: bool = True):
        """
        Parameters
        ----------
        method_weights : dict of {method_name: weight}
            e.g. {'tfidf': 1.0, 'yake': 1.2, 'textrank': 0.8, 'keybert': 1.5}
        dedup_threshold : float
            Jaccard similarity above which two phrases are considered duplicates
        position_boost : bool
            Whether to apply position-based scoring boosts
        """
        self.method_weights = method_weights or {
            "tfidf":    1.0,
            "yake":     1.2,
            "textrank": 0.9,
            "keybert":  1.5,
        }
        self.dedup_threshold = dedup_threshold
        self.position_boost  = position_boost

    # ── Main Ranking Interface ────────────────────────────────────────────────

    def rank(self, extraction_results: dict,
             top_n: int = 20,
             text: str = "") -> list:
        """
        Produce unified ranked keyword list from multiple method outputs.

        Parameters
        ----------
        extraction_results : dict {method_name: ExtractionResult}
        top_n              : number of final keywords
        text               : original text (for position scoring)

        Returns
        -------
        list of dicts with keys: keyword, score, methods, rank
        """
        # Step 1: Merge all method scores
        merged = self._merge_scores(extraction_results)

        # Step 2: Apply position boost
        if position_boost := (self.position_boost and text):
            merged = self._apply_position_boost(merged, text)

        # Step 3: Semantic deduplication
        deduped = self._deduplicate(list(merged.items()))

        # Step 4: Sort and format
        deduped.sort(key=lambda x: x[1]["score"], reverse=True)

        results = []
        for rank_num, (keyword, data) in enumerate(deduped[:top_n], 1):
            results.append({
                "rank":    rank_num,
                "keyword": keyword,
                "score":   round(data["score"], 5),
                "methods": data["methods"],
                "frequency": data.get("frequency", 0),
            })

        return results

    # ── Merge Strategy ────────────────────────────────────────────────────────

    def _merge_scores(self, extraction_results: dict) -> dict:
        """
        Weighted merge: score = Σ (method_weight × normalized_score).
        Normalizes each method's scores to [0, 1] before merging.
        """
        merged = defaultdict(lambda: {"score": 0.0, "methods": [], "frequency": 0})

        for method_name, result in extraction_results.items():
            if not result.keywords:
                continue

            weight = self.method_weights.get(method_name, 1.0)
            scores = [s for _, s in result.keywords]
            max_s  = max(scores) if scores else 1.0
            min_s  = min(scores) if scores else 0.0
            rng    = max_s - min_s if max_s != min_s else 1.0

            for kw, score in result.keywords:
                norm_score = (score - min_s) / rng
                merged[kw]["score"]   += weight * norm_score
                merged[kw]["frequency"] += 1
                if method_name not in merged[kw]["methods"]:
                    merged[kw]["methods"].append(method_name)

        return dict(merged)

    # ── Position Boost ────────────────────────────────────────────────────────

    def _apply_position_boost(self, merged: dict, text: str) -> dict:
        """
        Keywords appearing in early positions (title, abstract) get a boost.
        Position score = 1 - (first_occurrence_index / doc_length)
        """
        text_lower = text.lower()
        doc_len = len(text_lower) or 1

        for kw in merged:
            idx = text_lower.find(kw.lower())
            if idx != -1:
                position_score = 1.0 - (idx / doc_len)
                # Light boost: ×1.0 to ×1.3 based on position
                boost = 1.0 + 0.3 * position_score
                merged[kw]["score"] *= boost

        return merged

    # ── Semantic Deduplication ────────────────────────────────────────────────

    def _deduplicate(self, items: list) -> list:
        """
        Remove near-duplicate keyphrases using Jaccard similarity.
        Keeps the higher-scored phrase when duplicates are found.
        """
        items.sort(key=lambda x: x[1]["score"], reverse=True)
        kept = []

        for item in items:
            kw = item[0]
            is_duplicate = False

            for kept_kw, _ in kept:
                if self._jaccard(kw, kept_kw) >= self.dedup_threshold:
                    is_duplicate = True
                    break
                # Also check substring containment for short phrases
                if kw in kept_kw or kept_kw in kw:
                    is_duplicate = True
                    break

            if not is_duplicate:
                kept.append(item)

        return kept

    def _jaccard(self, a: str, b: str) -> float:
        """Jaccard similarity between two strings (word sets)."""
        set_a = set(a.lower().split())
        set_b = set(b.lower().split())
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    # ── Keyword Overlap Analysis ──────────────────────────────────────────────

    def compute_overlap_matrix(self, extraction_results: dict) -> dict:
        """
        Compute pairwise Jaccard overlap between methods' keyword sets.
        Returns dict suitable for heatmap visualization.
        """
        method_sets = {
            m: set(kw for kw, _ in r.keywords)
            for m, r in extraction_results.items()
            if r.keywords
        }
        methods = list(method_sets.keys())
        matrix = {}

        for m1 in methods:
            matrix[m1] = {}
            for m2 in methods:
                if m1 == m2:
                    matrix[m1][m2] = 1.0
                else:
                    a, b = method_sets[m1], method_sets[m2]
                    union = len(a | b)
                    matrix[m1][m2] = round(len(a & b) / union, 3) if union else 0.0

        return matrix

    def get_common_keywords(self, extraction_results: dict,
                            min_methods: int = 2) -> list:
        """Keywords appearing in at least min_methods extraction results."""
        kw_methods = defaultdict(list)
        for method, result in extraction_results.items():
            for kw, _ in result.keywords:
                kw_methods[kw].append(method)

        return [
            (kw, methods)
            for kw, methods in kw_methods.items()
            if len(methods) >= min_methods
        ]

    # ── Domain Detection ──────────────────────────────────────────────────────

    def detect_domain(self, keywords: list, text: str = "") -> tuple:
        """
        Classify research paper into a domain based on keyword vocabulary overlap.

        Returns
        -------
        (domain_name: str, confidence: float, all_scores: dict)
        """
        text_lower = (text + " " + " ".join(k for k, _ in keywords)).lower()
        domain_scores = {}

        for domain, vocab in DOMAIN_VOCAB.items():
            hits = sum(1 for term in vocab if term in text_lower)
            domain_scores[domain] = round(hits / len(vocab), 3)

        best_domain = max(domain_scores, key=domain_scores.get)
        confidence = domain_scores[best_domain]

        if confidence < 0.05:
            return ("General / Interdisciplinary", confidence, domain_scores)
        return (best_domain, confidence, domain_scores)


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from extractor_engine import KeywordExtractionEngine, ExtractionResult

    text = """
    BERT-based transformer models achieve state-of-the-art results on NLP tasks.
    Fine-tuning pre-trained language models for downstream classification tasks
    enables transfer learning without task-specific architectures. Attention
    mechanisms in neural networks improve performance on machine translation,
    sentiment analysis, and text summarization benchmarks.
    """
    engine = KeywordExtractionEngine()
    raw = engine.extract(text, methods=engine.available_methods, top_n=15)

    ranker = EnsembleRanker()
    ranked = ranker.rank(raw, top_n=15, text=text)
    domain, conf, _ = ranker.detect_domain([(r["keyword"], r["score"]) for r in ranked], text)

    print(f"Domain: {domain} ({conf:.1%})")
    print("\nTop Keywords (Ensemble):")
    for r in ranked[:10]:
        print(f"  {r['rank']}. {r['keyword']:<35} score={r['score']:.4f}  via={r['methods']}")
