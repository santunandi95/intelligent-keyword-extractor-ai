# Intelligent Keyword Extractor AI.. 🔬

An advanced, production-grade Natural Language Processing (NLP) pipeline designed to extract high-quality keywords and keyphrases from research papers, articles, and technical documents.

This project was built to deliver robust keyword extraction using a mix of statistical, graph-based, and state-of-the-art transformer models, complete with a clean UI, batch processing, evaluation metrics, and API support.

## 🌟 Key Features

*   **Multi-Algorithm Extraction:** Utilizes TF-IDF, YAKE, TextRank, and KeyBERT (optional transformer-based extraction).
*   **Ensemble Ranking:** intelligently merges outputs from multiple algorithms, applying position boosting (e.g., higher weights for terms in the abstract) and Jaccard-based deduplication.
*   **Advanced Document Ingestion:** Extracts text from PDF, DOCX, and TXT files using `PyMuPDF` (with `PyPDF2` fallback). Can automatically ignore citation/reference sections.
*   **Rich NLP Preprocessing:** Powered by `spaCy` to perform precise tokenization, Part-Of-Speech (POS) tagging, Named Entity Recognition (NER), and noun-phrase chunking.
*   **Comprehensive Evaluation Mode:** Compare extracted keywords against ground-truth labels using Precision, Recall, F1-Score, ROUGE-1, and Average Precision.
*   **Batch Processing:** Run extractions over multiple documents concurrently and generate combined summary reports.
*   **Interactive UI & Visualizations:** Built with Streamlit, featuring Plotly charts (Bar, Radar, Overlap Heatmaps) and WordClouds.
*   **Export Options:** Export results seamlessly in CSV, JSON, TXT, or DOCX formats.
*   **REST API:** A FastAPI-based backend is provided for integrating the pipeline into other applications.

---

## 🏗️ System Architecture & Implementation Details

The project is structured into a modular pipeline, separating ingestion, preprocessing, extraction, ranking, evaluation, and visualization.

### 1. Document Ingestion (`pipeline/document_ingestion.py`)
Handles parsing of uploaded documents (PDF, DOCX, TXT). It analyzes the structure to identify key sections such as abstracts, introductions, and conclusions, while removing extraneous content like citations, references, and equations to improve extraction accuracy.

### 2. Preprocessing (`pipeline/preprocessor.py`)
Cleans and standardizes text before passing it to the extraction algorithms. It leverages `spaCy` for high-quality NLP tokenization, stopwords removal, NER, and noun-phrase detection. A fallback robust regex-based method is also available.

### 3. Extraction Engine (`pipeline/extractor_engine.py` & `keyword_extractor.py`)
The unified engine invokes different extraction methods:
*   **TF-IDF:** Extract words based on Term Frequency-Inverse Document Frequency.
*   **YAKE:** A statistical, unsupervised method that considers casing, position, word frequency, and immediate context.
*   **TextRank:** Applied via graph-based PageRank computing relationships on word co-occurrence networks.
*   **KeyBERT (Optional):** Uses sentence-transformers (e.g., Sentence-BERT) to create embeddings and uses cosine similarity to find phrases most similar to the document.

### 4. Ensemble Ranker (`pipeline/ranker.py`)
Because no single algorithm is perfect for all texts, the ensemble ranker aggregates outputs. It assigns weighted scores based on algorithmic confidence, adjusts scores depending on where the word was found (Position Boost), and removes visually or functionally similar keywords (Jaccard similarity Deduplication). Additionally, it attempts to detect the scientific domain of the text.

### 5. Evaluator (`pipeline/evaluator.py`)
Contains algorithms to process against lists of Ground-Truth keywords. Useful for academic or formal model analysis, computing Precision@K, F1 Score, Recall, and fuzzy matched variants using ROUGE-1.

### 6. Utils (`utils/visualizer.py` & `utils/exporter.py`)
*   **Visualizer:** Generates interactive figures via `Plotly` and `wordcloud` to make the results easily ingestible.
*   **Exporter:** Handlers for formatting Pandas DataFrames into downloadable files (CSV, JSON, DOCX).

### 7. Interface (`app.py` & `api/main.py`)
*   **`app.py`:** The main entry point for the Streamlit web application.
*   **`api/main.py`:** A `FastAPI` endpoint application providing API routes (`/extract`, `/ingest`) for programmatic usage.

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.10+ installed.

### Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd "Keyword Extractor"
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *Note: If you wish to use transformer-based extraction (KeyBERT), uncomment `keybert` and `sentence-transformers` in `requirements.txt` before installing.*

3. **Install the spaCy language model:**
   For optimal NLP preprocessing, download the English model:
   ```bash
   python -m spacy download en_core_web_sm
   ```

### Running the Application

**To run the Streamlit user interface:**
```bash
streamlit run app.py
```
*The app will automatically launch in your default web browser.*

**To run the FastAPI backend:**
```bash
uvicorn api.main:app --reload
```
*The API will be available at `http://localhost:8000`.*

**To run the simple command-line demo:**
```bash
python keyword_extractor.py
```

---

## 🛠️ Usage Notes & Tips

*   **PDF Extraction Quality:** For complex layouts with figures and multi-column text, the application uses PyMuPDF (`fitz`), which provides highly accurate layout parsing compared to standard parsers.
*   **Processing Speed:** TF-IDF, YAKE, and TextRank run exceptionally quickly on CPU. KeyBERT is hardware-reliant and might increase processing times smoothly without a GPU.
*   **Ensemble Mode:** It is highly recommended to leave Ensemble Mode **active** in the UI for the most refined and deduplicated keyword lists.

---
*Created as an advanced B.Tech Final Year Artificial Intelligence Project. #Santubhai95*
