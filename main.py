"""
api/main.py
=================================
FastAPI REST API for the Keyword Extractor system..

Endpoints:
  POST /extract         – Extract keywords from text
  POST /extract/file    – Extract keywords from uploaded PDF/DOCX
  GET  /health          – Health check
  GET  /methods         – List available methods

Run: uvicorn api.main:app --reload --port 8000
Docs: http://localhost:8000/docs
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import sys, os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.document_ingestion import DocumentIngestion
from pipeline.preprocessor import AdvancedPreprocessor
from pipeline.extractor_engine import KeywordExtractionEngine
from pipeline.ranker import EnsembleRanker
from pipeline.evaluator import KeywordEvaluator

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Intelligent Keyword Extractor API",
    description="""
## Keyword Extraction from Research Papers

Production-ready NLP API supporting multiple extraction algorithms:
- **TF-IDF** – Statistical baseline
- **YAKE** – Improved statistical keyphrase extractor
- **TextRank** – Graph-based PageRank method
- **KeyBERT** – Transformer-based semantic similarity (optional)
- **Ensemble** – Weighted combination of all methods

Built for B.Tech Final Year Project: *Intelligent Keyword Extraction using NLP and Transformer Models*
    """,
    version="2.0.0",
    contact={"name": "B.Tech AI Project", "email": "project@example.com"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Singleton pipeline ────────────────────────────────────────────────────────
_ingestion    = DocumentIngestion()
_preprocessor = AdvancedPreprocessor()
_engine       = KeywordExtractionEngine()
_ranker       = EnsembleRanker()
_evaluator    = KeywordEvaluator()


# ── Request / Response Models ─────────────────────────────────────────────────
class TextRequest(BaseModel):
    text: str = Field(..., min_length=50, description="Research paper text")
    methods: list[str] = Field(
        default=["tfidf", "yake", "textrank"],
        description="Extraction methods to use"
    )
    top_n: int = Field(default=15, ge=1, le=50, description="Number of keywords")
    ensemble: bool = Field(default=True, description="Use ensemble ranking")

class EvaluateRequest(BaseModel):
    text: str
    ground_truth: list[str] = Field(..., description="Gold-standard keyword list")
    methods: list[str] = Field(default=["tfidf", "yake", "textrank"])
    top_n: int = Field(default=15, ge=1, le=50)

class KeywordItem(BaseModel):
    rank:    int
    keyword: str
    score:   float
    methods: list[str]

class ExtractionResponse(BaseModel):
    status:        str
    method_count:  int
    top_domain:    str
    domain_conf:   float
    keywords:      list[KeywordItem]
    per_method:    dict
    spacy_active:  bool
    word_count:    int


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    """System health check."""
    return {
        "status": "healthy",
        "available_methods": _engine.available_methods,
        "spacy_active": _preprocessor.spacy_available,
    }


@app.get("/methods", tags=["System"])
def list_methods():
    """List all available extraction methods."""
    return {
        "available": _engine.available_methods,
        "all": KeywordExtractionEngine.AVAILABLE_METHODS,
        "descriptions": {
            "tfidf":    "Term Frequency – Inverse Document Frequency (statistical)",
            "yake":     "YAKE – statistical keyphrase extractor with position features",
            "textrank": "TextRank – graph-based PageRank on word co-occurrence",
            "keybert":  "KeyBERT – transformer sentence embeddings + cosine similarity",
        }
    }


@app.post("/extract", response_model=ExtractionResponse, tags=["Extraction"])
def extract_from_text(req: TextRequest):
    """Extract keywords from raw text input."""
    return _run_pipeline(
        text=req.text,
        methods=req.methods,
        top_n=req.top_n,
        use_ensemble=req.ensemble,
    )


@app.post("/extract/file", response_model=ExtractionResponse, tags=["Extraction"])
async def extract_from_file(
    file: UploadFile = File(..., description="PDF, DOCX, or TXT file"),
    methods: str = Query(default="tfidf,yake,textrank",
                         description="Comma-separated methods"),
    top_n: int = Query(default=15, ge=1, le=50),
    ensemble: bool = Query(default=True),
):
    """
    Extract keywords from an uploaded research paper (PDF/DOCX/TXT).
    """
    allowed = {"pdf", "docx", "txt"}
    ext = file.filename.split(".")[-1].lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {allowed}")

    content = await file.read()
    try:
        doc = _ingestion.ingest(content, file.filename)
        text = _ingestion.get_weighted_text(doc, exclude_references=True)
    except Exception as e:
        raise HTTPException(422, f"Document parsing failed: {e}")

    method_list = [m.strip() for m in methods.split(",")]
    return _run_pipeline(text=text, methods=method_list, top_n=top_n, use_ensemble=ensemble)


@app.post("/evaluate", tags=["Evaluation"])
def evaluate_extraction(req: EvaluateRequest):
    """
    Evaluate extraction quality against ground-truth keywords.
    Returns Precision@K, Recall, F1, ROUGE-1, Average Precision, Jaccard.
    """
    raw = _engine.extract(req.text, methods=req.methods, top_n=req.top_n)
    comparison = _evaluator.compare_methods(raw, req.ground_truth, k=req.top_n)
    ensemble_kws = _ranker.rank(raw, top_n=req.top_n, text=req.text)
    comparison["ensemble"] = _evaluator.evaluate(
        [(r["keyword"], r["score"]) for r in ensemble_kws],
        req.ground_truth, k=req.top_n
    )
    best = _evaluator.best_method(comparison, "f1_score")
    return {"best_method": best, "metrics": comparison}


# ── Internal pipeline runner ──────────────────────────────────────────────────
def _run_pipeline(text: str, methods: list, top_n: int, use_ensemble: bool) -> dict:
    # Validate methods
    valid = [m for m in methods if m in _engine.available_methods]
    if not valid:
        valid = ["tfidf"]

    # NLP preprocessing
    nlp = _preprocessor.process(text)

    # Extraction
    raw = _engine.extract(text, methods=valid, top_n=top_n + 5,
                          noun_phrases=nlp.get("noun_phrases", []))

    # Ensemble ranking
    ensemble = _ranker.rank(raw, top_n=top_n, text=text)

    # Domain detection
    kw_pairs = [(r["keyword"], r["score"]) for r in ensemble]
    domain, conf, _ = _ranker.detect_domain(kw_pairs, text)

    # Format per-method results
    per_method = {
        m: [{"keyword": kw, "score": round(sc, 5)}
            for kw, sc in res.keywords[:top_n]]
        for m, res in raw.items()
        if res.keywords
    }

    return ExtractionResponse(
        status="success",
        method_count=len(valid),
        top_domain=domain,
        domain_conf=round(conf, 3),
        keywords=[KeywordItem(**k) for k in ensemble],
        per_method=per_method,
        spacy_active=_preprocessor.spacy_available,
        word_count=len(text.split()),
    )


# ── Dev runner ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
