"""
pipeline/extractor_engine.py
=================================
Multi-model keyword extraction engine..

Supported models:
  (A) Statistical  → TF-IDF, YAKE
  (B) Graph-Based  → TextRank (PageRank)
  (C) Embedding    → KeyBERT (sentence-transformers) [optional]
  (D) Hybrid       → Ensemble of above

Each method returns: List[Tuple[str, float]] – (keyword, score)
"""

import re
import math
from collections import Counter, defaultdict
from typing import Optional
from dataclasses import dataclass


@dataclass
class ExtractionResult:
    """Container for a single extraction method's output."""
    method: str
    keywords: list          # list of (keyword, score) tuples
    metadata: dict = None   # method-specific info


class KeywordExtractionEngine:
    """
    Unified multi-model keyword extraction engine.

    Usage
    -----
    engine = KeywordExtractionEngine()
    results = engine.extract(text, methods=['tfidf', 'yake', 'textrank'], top_n=15)
    """

    AVAILABLE_METHODS = ["tfidf", "yake", "textrank", "keybert"]

    def __init__(self):
        self._keybert_model = None    # lazy-loaded
        self._yake_available = False
        self._keybert_available = False
        self._check_dependencies()

    def _check_dependencies(self):
        try:
            import yake
            self._yake_available = True
        except ImportError:
            pass

        try:
            from keybert import KeyBERT
            self._keybert_available = True
        except ImportError:
            pass

    @property
    def available_methods(self) -> list:
        methods = ["tfidf", "textrank"]
        if self._yake_available:
            methods.append("yake")
        if self._keybert_available:
            methods.append("keybert")
        return methods

    # ── Main Interface ────────────────────────────────────────────────────────

    def extract(self, text: str, methods: list = None,
                top_n: int = 15,
                noun_phrases: list = None) -> dict:
        """
        Run extraction with one or more methods.

        Returns dict: {method_name: ExtractionResult}
        """
        if methods is None:
            methods = ["tfidf", "yake", "textrank"]

        results = {}
        for method in methods:
            try:
                result = self._run_method(text, method, top_n, noun_phrases)
                results[method] = result
            except Exception as e:
                results[method] = ExtractionResult(
                    method=method,
                    keywords=[],
                    metadata={"error": str(e)}
                )
        return results

    def _run_method(self, text: str, method: str, top_n: int,
                   noun_phrases: list) -> ExtractionResult:
        method = method.lower()
        if method == "tfidf":
            kws = self._tfidf(text, top_n)
        elif method == "yake":
            kws = self._yake(text, top_n)
        elif method == "textrank":
            kws = self._textrank(text, top_n)
        elif method == "keybert":
            kws = self._keybert(text, top_n, noun_phrases)
        else:
            raise ValueError(f"Unknown method: {method}")

        return ExtractionResult(method=method, keywords=kws)

    # ── (A) TF-IDF ────────────────────────────────────────────────────────────

    def _tfidf(self, text: str, top_n: int) -> list:
        """
        TF-IDF computed per sentence (each sentence = mini-document).
        Scores words by local term frequency × cross-sentence rarity.
        """
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        if not sentences:
            sentences = [text]

        N = len(sentences)

        # Preprocess
        def _preprocess(t):
            t = t.lower()
            t = re.sub(r'[^\w\s]', ' ', t)
            tokens = t.split()
            return [tok for tok in tokens
                    if tok.isalpha()
                    and len(tok) > 2
                    and tok not in _STOP_WORDS]

        # Term frequency across whole doc
        all_tokens = _preprocess(text)
        tf_counts = Counter(all_tokens)
        total = len(all_tokens) or 1
        tf = {w: c / total for w, c in tf_counts.items()}

        # Document frequency (across sentences)
        df = defaultdict(int)
        for sent in sentences:
            for w in set(_preprocess(sent)):
                df[w] += 1

        # IDF with smoothing
        idf = {w: math.log((N + 1) / (df.get(w, 0) + 1)) + 1 for w in tf}

        # TF-IDF
        scores = {w: tf[w] * idf[w] for w in tf}
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]

    # ── (A) YAKE ─────────────────────────────────────────────────────────────

    def _yake(self, text: str, top_n: int) -> list:
        """
        YAKE – Yet Another Keyword Extractor.
        Uses statistical features: term frequency, position, co-occurrence.
        Handles keyphrases (1–3 words) natively.
        Lower YAKE score = more relevant (we invert for UI consistency).
        """
        if not self._yake_available:
            raise RuntimeError("YAKE not installed: pip install yake")

        import yake
        kw_extractor = yake.KeywordExtractor(
            lan="en",
            n=3,               # max ngram size
            dedupLim=0.7,      # deduplication threshold
            windowsSize=2,     # co-occurrence window
            top=top_n * 2,     # extract extra for dedup
        )
        raw = kw_extractor.extract_keywords(text)

        if not raw:
            return []

        # YAKE scores are lower = better, so invert
        max_score = max(s for _, s in raw) + 1e-9
        results = [(kw, round(1.0 - (s / max_score), 6)) for kw, s in raw]
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_n]

    # ── (B) TextRank ─────────────────────────────────────────────────────────

    def _textrank(self, text: str, top_n: int,
                  window: int = 3, damping: float = 0.85,
                  iterations: int = 40) -> list:
        """
        TextRank – graph-based keyword extraction using PageRank.
        Builds word co-occurrence graph (within sliding window),
        then runs iterative PageRank until convergence.
        """
        tokens = _preprocess_tokens(text)
        if len(tokens) < 3:
            return []

        unique = list(set(tokens))
        n = len(unique)

        # Build co-occurrence graph
        cooc = defaultdict(lambda: defaultdict(float))
        for i, word in enumerate(tokens):
            for j in range(i + 1, min(i + window + 1, len(tokens))):
                nb = tokens[j]
                if word != nb:
                    cooc[word][nb] += 1.0
                    cooc[nb][word] += 1.0

        # PageRank iteration
        scores = {w: 1.0 / n for w in unique}
        for _ in range(iterations):
            prev = dict(scores)
            for word in unique:
                nbs = cooc[word]
                if not nbs:
                    scores[word] = (1 - damping) / n
                    continue
                rank_sum = sum(
                    (nbs[nb] / max(sum(cooc[nb].values()), 1e-9)) * prev[nb]
                    for nb in nbs
                )
                scores[word] = (1 - damping) / n + damping * rank_sum

        return sorted(
            [(w, round(s, 6)) for w, s in scores.items()],
            key=lambda x: x[1], reverse=True
        )[:top_n]

    # ── (C) KeyBERT ──────────────────────────────────────────────────────────

    def _keybert(self, text: str, top_n: int,
                 candidate_phrases: list = None) -> list:
        """
        KeyBERT – Transformer-based semantic keyword extraction.
        Uses sentence-transformers to encode document and candidate phrases,
        then finds phrases most semantically similar to the document.
        """
        if not self._keybert_available:
            raise RuntimeError(
                "KeyBERT not installed: pip install keybert sentence-transformers"
            )

        from keybert import KeyBERT

        if self._keybert_model is None:
            # Lazy load – downloads ~90MB on first use
            self._keybert_model = KeyBERT(model="all-MiniLM-L6-v2")

        # Use candidate phrases if available (noun phrases from spaCy)
        kwargs = dict(
            keyphrase_ngram_range=(1, 3),
            stop_words="english",
            top_n=top_n,
            use_mmr=True,      # Maximal Marginal Relevance for diversity
            diversity=0.5,
        )
        if candidate_phrases:
            kwargs["candidates"] = candidate_phrases

        results = self._keybert_model.extract_keywords(text, **kwargs)
        return [(kw, round(score, 6)) for kw, score in results]


# ── Module-level helpers ──────────────────────────────────────────────────────

_STOP_WORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","are","was","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","that","this","these","those","i","we","you","he","she",
    "it","they","me","us","him","her","them","all","each","every","both",
    "few","more","most","other","some","such","no","not","only","same","so",
    "than","too","very","just","also","as","if","into","about","after",
    "before","between","through","during","up","down","out","over","under",
    "again","then","once","here","there","paper","show","shows","proposed",
    "approach","method","methods","based","using","use","used","results",
    "result","fig","figure","table","et","al","however","thus","therefore",
    "although","while","since","often","many","much","well","new","work",
    "study","studies","data","number","model","models","system","systems",
}


def _preprocess_tokens(text: str) -> list:
    """Lightweight token preprocessor for graph-based methods."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    tokens = text.split()
    return [t for t in tokens
            if t.isalpha() and len(t) > 2 and t not in _STOP_WORDS]


# ── CLI Test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = """
    Deep learning has revolutionized natural language processing. Transformer
    architectures like BERT achieve state-of-the-art results on NLP benchmarks.
    Convolutional neural networks and recurrent networks are used for text
    classification, sentiment analysis, and machine translation tasks.
    Transfer learning enables fine-tuning pre-trained language models.
    Attention mechanisms improve sequence-to-sequence modelling accuracy.
    """
    engine = KeywordExtractionEngine()
    print(f"Available methods: {engine.available_methods}")
    results = engine.extract(sample, methods=engine.available_methods, top_n=10)
    for method, result in results.items():
        print(f"\n🔑 {method.upper()}")
        for rank, (kw, sc) in enumerate(result.keywords[:8], 1):
            print(f"  {rank}. {kw} ({sc:.4f})")
