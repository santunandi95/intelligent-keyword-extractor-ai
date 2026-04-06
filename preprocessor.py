"""
pipeline/preprocessor.py
=================================
Advanced NLP preprocessing pipeline.

Features:
  - spaCy-based tokenization with POS tagging
  - Named Entity Recognition (NER)
  - Noun phrase / keyphrase chunking
  - Dependency parsing for compound phrases
  - Fallback to custom NLTK/regex when spaCy unavailable
"""

import re
import math
import string
from collections import Counter
from typing import Optional


# ── Extended academic stop words ──────────────────────────────────────────────
ACADEMIC_STOP_WORDS = {
    # Common English
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","are","was","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","need","that","this","these","those","i","we","you","he",
    "she","it","they","me","us","him","her","them","my","our","your","his",
    "its","their","what","which","who","when","where","why","how","all",
    "each","every","both","few","more","most","other","some","such","no",
    "not","only","same","so","than","too","very","just","also","as","if",
    "into","about","after","before","between","through","during","above",
    "below","up","down","out","off","over","under","again","further","then",
    "once","here","there","own","paper","show","shows","proposed","approach",
    "method","methods","based","using","use","used","results","result","fig",
    "figure","table","et","al","however","thus","therefore","although","while",
    "since","often","many","much","well","new","work","study","section",
    "studies","data","number","model","models","system","systems","algorithm",
    # Academic filler
    "present","propose","introduce","describe","discuss","analyze","analyse",
    "consider","demonstrate","achieve","provide","develop","compare","evaluate",
    "perform","apply","implement","show","found","find","observe","suggest",
    "indicate","note","point","refer","include","contain","list","give","take",
    "make","become","remain","require","allow","enable","support","improve",
    # Numeric / formatting
    "first","second","third","one","two","three","four","five","six","seven",
    "eight","nine","ten","i","ii","iii","iv","v","vi","section","chapter",
    "equation","eq","table","fig","figure","page","pp","vol","no",
}

# POS tags we want (spaCy tags)
DESIRED_POS = {"NOUN", "PROPN", "ADJ"}      # nouns, proper nouns, adjectives
DESIRED_DEP = {"nsubj", "dobj", "pobj", "nmod", "compound", "amod", "ROOT"}


class AdvancedPreprocessor:
    """
    Production NLP preprocessing pipeline with spaCy.

    Falls back gracefully to regex-based processing if spaCy
    model is not installed.
    """

    def __init__(self, model_name: str = "en_core_web_sm",
                 use_stemming: bool = False,
                 min_token_len: int = 3):
        self.model_name = model_name
        self.use_stemming = use_stemming
        self.min_token_len = min_token_len
        self._nlp = None
        self._spacy_available = False
        self._load_spacy()

    def _load_spacy(self):
        """Load spaCy model, gracefully handle missing model."""
        try:
            import spacy
            try:
                self._nlp = spacy.load(self.model_name)
                self._spacy_available = True
            except OSError:
                # Model not downloaded – try smaller one
                try:
                    self._nlp = spacy.load("en_core_web_sm")
                    self._spacy_available = True
                except OSError:
                    self._spacy_available = False
        except ImportError:
            self._spacy_available = False

    @property
    def spacy_available(self) -> bool:
        return self._spacy_available

    # ── Main Processing Entry Points ─────────────────────────────────────────

    def process(self, text: str) -> dict:
        """
        Full NLP processing pipeline.

        Returns
        -------
        dict with keys:
          tokens        – list of clean tokens (str)
          noun_phrases  – list of noun phrases (str)
          entities      – list of named entities (str, label)
          sentences     – list of sentence strings
          pos_tags      – list of (token, pos) tuples
        """
        if self._spacy_available:
            return self._process_spacy(text)
        else:
            return self._process_fallback(text)

    # ── spaCy Processing ──────────────────────────────────────────────────────

    def _process_spacy(self, text: str) -> dict:
        """Full spaCy NLP pipeline."""
        # Truncate very long texts to avoid memory issues
        if len(text) > 500_000:
            text = text[:500_000]

        doc = self._nlp(text)

        # Tokens: nouns, proper nouns, adjectives (not stopwords, not punct)
        tokens = [
            token.lemma_.lower() for token in doc
            if token.pos_ in DESIRED_POS
            and not token.is_stop
            and not token.is_punct
            and not token.like_num
            and len(token.text) >= self.min_token_len
            and token.text.lower() not in ACADEMIC_STOP_WORDS
            and token.is_alpha
        ]

        # Noun phrases (chunks)
        noun_phrases = []
        for chunk in doc.noun_chunks:
            clean_chunk = self._clean_phrase(chunk.text)
            if clean_chunk and len(clean_chunk.split()) <= 4:
                noun_phrases.append(clean_chunk)

        # Named entities
        entities = []
        for ent in doc.ents:
            if ent.label_ in ("ORG", "PRODUCT", "GPE", "WORK_OF_ART", "NORP", "FAC"):
                entities.append((ent.text.strip(), ent.label_))

        # Sentences
        sentences = [sent.text.strip() for sent in doc.sents
                     if len(sent.text.strip()) > 20]

        # POS tags for analysis
        pos_tags = [
            (token.text, token.pos_)
            for token in doc
            if not token.is_space and not token.is_punct
        ]

        return {
            "tokens": tokens,
            "noun_phrases": list(set(noun_phrases)),
            "entities": entities,
            "sentences": sentences,
            "pos_tags": pos_tags,
            "method": "spaCy",
        }

    # ── Fallback Processing ───────────────────────────────────────────────────

    def _process_fallback(self, text: str) -> dict:
        """Regex + NLTK-based processing (no spaCy needed)."""
        cleaned = self._clean_text_basic(text)
        raw_tokens = cleaned.split()
        tokens = [
            t for t in raw_tokens
            if t.isalpha()
            and len(t) >= self.min_token_len
            and t not in ACADEMIC_STOP_WORDS
        ]

        if self.use_stemming:
            tokens = [self._simple_stem(t) for t in tokens]

        # Simple noun phrase extraction (capitalized sequences)
        noun_phrases = self._extract_np_regex(text)

        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        sentences = [s for s in sentences if len(s) > 20]

        return {
            "tokens": tokens,
            "noun_phrases": noun_phrases,
            "entities": [],
            "sentences": sentences,
            "pos_tags": [],
            "method": "fallback",
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _clean_text_basic(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'\d+', ' ', text)
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def _clean_phrase(self, phrase: str) -> str:
        """Normalize a noun phrase."""
        phrase = phrase.lower().strip()
        words = phrase.split()
        words = [w for w in words if w not in ACADEMIC_STOP_WORDS and w.isalpha()]
        return " ".join(words) if len(words) >= 1 else ""

    def _extract_np_regex(self, text: str) -> list:
        """Extract capitalized multi-word sequences as candidate phrases."""
        pattern = re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b')
        matches = pattern.findall(text)
        return list({m.lower() for m in matches if len(m.split()) <= 4})

    def _simple_stem(self, word: str) -> str:
        """Lightweight rule-based stemmer."""
        for suffix in ["ational","tional","izing","ising","ation","ness",
                       "ment","ists","ism","ing","ed","er","ly","al","ic"]:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[: -len(suffix)]
        return word

    def get_token_frequencies(self, tokens: list) -> dict:
        """Return word frequency distribution."""
        return dict(Counter(tokens).most_common(200))

    def get_sentence_positions(self, sentences: list) -> dict:
        """Map each sentence to a position score (0.0–1.0)."""
        n = len(sentences)
        if n == 0:
            return {}
        return {i: 1.0 - (i / n) for i in range(n)}


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    proc = AdvancedPreprocessor()
    sample = """
    Deep learning has revolutionized Natural Language Processing.
    Transformer architectures like BERT and GPT achieve state-of-the-art performance
    on benchmark datasets including SemEval, CoNLL, and GLUE.
    """
    result = proc.process(sample)
    print(f"Method: {result['method']}")
    print(f"Tokens ({len(result['tokens'])}): {result['tokens'][:10]}")
    print(f"Noun phrases: {result['noun_phrases'][:5]}")
    print(f"Entities: {result['entities'][:5]}")
