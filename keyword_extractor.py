"""
Keyword Extractor from Research Papers using AI
================================================
Core extraction engine supporting TF-IDF, RAKE, TextRank
Author: B.Tech AI Project
"""

import re
import math
import string
from collections import Counter, defaultdict

# ─────────────────────────────────────────────
# 1. PDF TEXT EXTRACTION
# ─────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract raw text from a PDF file using PyPDF2."""
    try:
        import PyPDF2
        text = ""
        with open(pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text.strip()
    except ImportError:
        raise ImportError("PyPDF2 not installed. Run: pip install PyPDF2")
    except Exception as e:
        raise RuntimeError(f"Failed to read PDF: {e}")


def extract_text_from_string(raw_text: str) -> str:
    """Accept plain text directly (for demo/testing)."""
    return raw_text.strip()


# ─────────────────────────────────────────────
# 2. TEXT PREPROCESSING
# ─────────────────────────────────────────────

# Common English stop words (subset)
STOP_WORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","are","was","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","need","dare","ought","used","that","this","these","those",
    "i","we","you","he","she","it","they","me","us","him","her","them",
    "my","our","your","his","its","their","what","which","who","when","where",
    "why","how","all","each","every","both","few","more","most","other",
    "some","such","no","not","only","same","so","than","too","very","just",
    "also","as","if","into","about","after","before","between","through",
    "during","above","below","up","down","out","off","over","under","again",
    "further","then","once","here","there","own","same","paper","show","shows",
    "proposed","approach","method","methods","based","using","use","used",
    "results","result","fig","figure","table","et","al","however","thus",
    "therefore","although","while","since","often","many","much","well",
    "new","work","study","section","studies","data","number","model","models",
    "system","systems"
}


def clean_text(text: str) -> str:
    """Remove special characters, numbers, and extra whitespace."""
    text = text.lower()
    text = re.sub(r'\d+', ' ', text)                  # remove numbers
    text = re.sub(r'[^\w\s]', ' ', text)              # remove punctuation
    text = re.sub(r'\s+', ' ', text)                  # collapse spaces
    return text.strip()


def tokenize(text: str) -> list[str]:
    """Split cleaned text into word tokens."""
    return text.split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Filter out stop words and very short tokens."""
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 2]


def simple_stem(word: str) -> str:
    """
    Lightweight rule-based stemmer (Porter-like, no external lib).
    For production, replace with NLTK's PorterStemmer.
    """
    suffixes = ["ational","tional","enci","anci","izer","ising","izing",
                "ation","ations","ness","ment","ments","ful","less",
                "ists","ism","ing","ed","er","ly","al","ic"]
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def preprocess(text: str, use_stemming: bool = False) -> list[str]:
    """Full preprocessing pipeline."""
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    if use_stemming:
        tokens = [simple_stem(t) for t in tokens]
    return tokens


# ─────────────────────────────────────────────
# 3. TF-IDF KEYWORD EXTRACTION
# ─────────────────────────────────────────────

def compute_tfidf(text: str, top_n: int = 15) -> list[tuple[str, float]]:
    """
    Compute TF-IDF scores for a single document.
    Treats each sentence as a mini-document for IDF computation.
    Returns sorted list of (keyword, score).
    """
    # Split into sentences (mini-docs)
    sentences = re.split(r'[.!?]', text)
    sentences = [s for s in sentences if len(s.strip()) > 10]
    if not sentences:
        sentences = [text]

    # Preprocess each sentence
    processed_sentences = [preprocess(s) for s in sentences]
    N = len(processed_sentences)

    # Compute TF for whole document
    all_tokens = preprocess(text)
    tf_counts = Counter(all_tokens)
    total_words = len(all_tokens) or 1
    tf = {word: count / total_words for word, count in tf_counts.items()}

    # Compute IDF
    df = defaultdict(int)
    for sent_tokens in processed_sentences:
        unique_in_sent = set(sent_tokens)
        for word in unique_in_sent:
            df[word] += 1

    idf = {}
    for word in tf:
        idf[word] = math.log((N + 1) / (df.get(word, 0) + 1)) + 1

    # TF-IDF score
    tfidf_scores = {word: tf[word] * idf[word] for word in tf}
    sorted_keywords = sorted(tfidf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_keywords[:top_n]


# ─────────────────────────────────────────────
# 4. RAKE KEYWORD EXTRACTION
# ─────────────────────────────────────────────

def rake_extract(text: str, top_n: int = 15) -> list[tuple[str, float]]:
    """
    RAKE: Rapid Automatic Keyword Extraction.
    Splits text by stop words & punctuation to get candidate phrases,
    then scores them by word frequency and co-occurrence.
    """
    # Build stop word pattern
    stop_pattern = r'\b(?:' + '|'.join(re.escape(w) for w in STOP_WORDS) + r')\b'

    # Split text into candidate phrases
    phrase_list = re.split(
        stop_pattern + r'|[.!?,;:\-\(\)\[\]\{\}\"\'\/\\]',
        text.lower()
    )

    # Filter & clean candidates
    candidates = []
    for phrase in phrase_list:
        phrase = phrase.strip()
        words = phrase.split()
        words = [w for w in words if len(w) > 2 and w.isalpha()]
        if 1 <= len(words) <= 5:
            candidates.append(" ".join(words))

    # Word frequency & degree
    word_freq = Counter()
    word_degree = Counter()
    for phrase in candidates:
        words = phrase.split()
        for word in words:
            word_freq[word] += 1
            word_degree[word] += len(words) - 1  # degree = co-occurrence count

    # Word score = degree / frequency
    word_score = {}
    for word in word_freq:
        word_score[word] = (word_degree[word] + word_freq[word]) / word_freq[word]

    # Phrase score = sum of word scores
    phrase_scores = {}
    for phrase in set(candidates):
        if not phrase:
            continue
        score = sum(word_score.get(w, 0) for w in phrase.split())
        phrase_scores[phrase] = round(score, 4)

    sorted_phrases = sorted(phrase_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_phrases[:top_n]


# ─────────────────────────────────────────────
# 5. TEXTRANK KEYWORD EXTRACTION
# ─────────────────────────────────────────────

def textrank_extract(text: str, top_n: int = 15, window: int = 3,
                     damping: float = 0.85, iterations: int = 30) -> list[tuple[str, float]]:
    """
    TextRank for keyword extraction.
    Builds a co-occurrence graph and applies PageRank.
    """
    tokens = preprocess(text)
    if len(tokens) < 3:
        return []

    unique_words = list(set(tokens))
    word_idx = {w: i for i, w in enumerate(unique_words)}
    n = len(unique_words)

    # Build co-occurrence matrix
    cooc = defaultdict(lambda: defaultdict(float))
    for i, word in enumerate(tokens):
        for j in range(i + 1, min(i + window + 1, len(tokens))):
            neighbor = tokens[j]
            if word != neighbor:
                cooc[word][neighbor] += 1.0
                cooc[neighbor][word] += 1.0

    # PageRank
    scores = {w: 1.0 / n for w in unique_words}
    for _ in range(iterations):
        new_scores = {}
        for word in unique_words:
            neighbors = cooc[word]
            if not neighbors:
                new_scores[word] = (1 - damping) / n
                continue
            total_neighbor_weight = sum(neighbors.values())
            rank_sum = sum(
                (neighbors[nb] / max(sum(cooc[nb].values()), 1)) * scores[nb]
                for nb in neighbors
            )
            new_scores[word] = (1 - damping) / n + damping * rank_sum
        scores = new_scores

    sorted_keywords = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(w, round(s, 6)) for w, s in sorted_keywords[:top_n]]


# ─────────────────────────────────────────────
# 6. MAIN EXTRACTION INTERFACE
# ─────────────────────────────────────────────

def extract_keywords(text: str, method: str = "tfidf", top_n: int = 15) -> list[tuple[str, float]]:
    """
    Unified keyword extraction interface.

    Parameters
    ----------
    text   : raw input text
    method : 'tfidf' | 'rake' | 'textrank'
    top_n  : number of keywords to return

    Returns
    -------
    List of (keyword, score) tuples sorted by relevance
    """
    method = method.lower()
    if method == "tfidf":
        return compute_tfidf(text, top_n)
    elif method == "rake":
        return rake_extract(text, top_n)
    elif method == "textrank":
        return textrank_extract(text, top_n)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose: tfidf, rake, textrank")


# ─────────────────────────────────────────────
# 7. COMMAND-LINE DEMO
# ─────────────────────────────────────────────

SAMPLE_TEXT = """
Deep learning has revolutionized the field of natural language processing (NLP).
Convolutional neural networks and recurrent neural networks have been widely used
for text classification, sentiment analysis, and machine translation tasks.
The transformer architecture introduced by Vaswani et al. achieved state-of-the-art
results on multiple benchmark datasets. BERT (Bidirectional Encoder Representations
from Transformers) uses pre-training on large text corpora and fine-tuning for
downstream tasks. Transfer learning enables models to leverage knowledge from
pre-trained representations. Attention mechanisms allow the model to focus on
relevant parts of the input sequence, improving performance on language understanding.
Recent advances include GPT (Generative Pre-trained Transformer) models that
demonstrate emergent capabilities in few-shot and zero-shot learning scenarios.
Graph neural networks have also been applied to NLP tasks for knowledge representation.
"""


if __name__ == "__main__":
    print("=" * 60)
    print("  KEYWORD EXTRACTOR – Research Paper AI Tool")
    print("=" * 60)
    print("\n📄 Sample Research Text (truncated):")
    print(SAMPLE_TEXT[:200], "...\n")

    for method in ["tfidf", "rake", "textrank"]:
        print(f"\n🔑 [{method.upper()}] Top Keywords:")
        print("-" * 40)
        keywords = extract_keywords(SAMPLE_TEXT, method=method, top_n=10)
        for rank, (kw, score) in enumerate(keywords, 1):
            print(f"  {rank:>2}. {kw:<30} score: {score:.4f}")

    print("\n✅ Extraction complete!")
