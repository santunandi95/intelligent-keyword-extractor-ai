"""
pipeline/document_ingestion.py
=================================
Handles PDF and DOCX ingestion, section detection, and text cleaning.
Supports:
  - PyMuPDF (fitz)  ← preferred, best quality
  - PyPDF2          ← fallback
  - python-docx     ← for DOCX files
"""

import re
import io
from dataclasses import dataclass, field
from typing import Optional


# ── Section patterns (common research paper headings) ───────────────────────
SECTION_PATTERNS = {
    "abstract":    re.compile(r'\babstract\b', re.I),
    "introduction":re.compile(r'\b(introduction|1[\.\s]introduction)\b', re.I),
    "background":  re.compile(r'\b(background|related work|literature review)\b', re.I),
    "methodology": re.compile(r'\b(method(ology)?|approach|proposed|framework)\b', re.I),
    "results":     re.compile(r'\b(result[s]?|experiment[s]?|evaluation)\b', re.I),
    "discussion":  re.compile(r'\b(discussion|analysis)\b', re.I),
    "conclusion":  re.compile(r'\b(conclusion[s]?|summary|future work)\b', re.I),
    "references":  re.compile(r'\b(reference[s]?|bibliography)\b', re.I),
}

# Patterns to remove
CITATION_PATTERN   = re.compile(r'\[\d+[\d,\s\-]*\]')          # [1], [2,3], [1-4]
EQUATION_PATTERN   = re.compile(r'\$.*?\$|\\\(.*?\\\)')         # LaTeX equations
URL_PATTERN        = re.compile(r'http[s]?://\S+')
HEADER_FOOTER      = re.compile(r'^\s*\d+\s*$', re.MULTILINE)  # page numbers
DOI_PATTERN        = re.compile(r'\bDOI:\s*\S+', re.I)


@dataclass
class DocumentSection:
    """Represents a detected section of a research paper."""
    name: str
    text: str
    char_start: int = 0
    char_end: int = 0
    importance_weight: float = 1.0  # abstract/conclusion = higher weight


@dataclass
class ParsedDocument:
    """Complete parsed document with metadata and sections."""
    filename: str
    raw_text: str
    clean_text: str
    sections: dict = field(default_factory=dict)  # {section_name: DocumentSection}
    word_count: int = 0
    page_count: int = 0
    has_abstract: bool = False
    parse_method: str = "unknown"


class DocumentIngestion:
    """
    Production-ready document ingestion pipeline.

    Supports PDF (PyMuPDF preferred, PyPDF2 fallback) and DOCX files.
    Performs:
      - Text extraction
      - Section detection
      - Citation/equation removal
      - Clean text normalization
    """

    SECTION_WEIGHTS = {
        "abstract":     2.5,   # highest – most condensed info
        "conclusion":   2.0,
        "introduction": 1.5,
        "results":      1.3,
        "methodology":  1.2,
        "discussion":   1.1,
        "background":   1.0,
        "references":   0.0,   # exclude from keyword analysis
    }

    def ingest(self, source, filename: str = "document.pdf") -> ParsedDocument:
        """
        Main ingestion entry point.

        Parameters
        ----------
        source : bytes | str | file-like object
            Raw file bytes, file path, or Streamlit UploadedFile
        filename : str
            Original filename (used to detect format)
        """
        ext = filename.lower().split(".")[-1]

        if ext == "pdf":
            return self._parse_pdf(source, filename)
        elif ext in ("docx", "doc"):
            return self._parse_docx(source, filename)
        elif ext == "txt":
            return self._parse_txt(source, filename)
        else:
            raise ValueError(f"Unsupported format: {ext}. Supported: pdf, docx, txt")

    # ── PDF Parsing ──────────────────────────────────────────────────────────

    def _parse_pdf(self, source, filename: str) -> ParsedDocument:
        """Try PyMuPDF first, fallback to PyPDF2."""
        raw_text = ""
        page_count = 0
        method = "unknown"

        # PyMuPDF (fitz) – best quality
        try:
            import fitz  # PyMuPDF
            if isinstance(source, (bytes, bytearray)):
                doc = fitz.open(stream=source, filetype="pdf")
            elif hasattr(source, 'read'):
                data = source.read()
                doc = fitz.open(stream=data, filetype="pdf")
            else:
                doc = fitz.open(source)

            page_count = len(doc)
            texts = []
            for page in doc:
                texts.append(page.get_text("text"))
            raw_text = "\n".join(texts)
            doc.close()
            method = "PyMuPDF"

        except ImportError:
            # PyPDF2 fallback
            try:
                import PyPDF2
                if isinstance(source, (bytes, bytearray)):
                    reader = PyPDF2.PdfReader(io.BytesIO(source))
                elif hasattr(source, 'read'):
                    reader = PyPDF2.PdfReader(source)
                else:
                    with open(source, 'rb') as f:
                        reader = PyPDF2.PdfReader(f)

                page_count = len(reader.pages)
                raw_text = "\n".join(
                    p.extract_text() or "" for p in reader.pages
                )
                method = "PyPDF2"
            except ImportError:
                raise ImportError(
                    "No PDF library found. Install PyMuPDF: pip install PyMuPDF"
                )

        return self._build_parsed_doc(raw_text, filename, page_count, method)

    # ── DOCX Parsing ─────────────────────────────────────────────────────────

    def _parse_docx(self, source, filename: str) -> ParsedDocument:
        try:
            from docx import Document
            if isinstance(source, (bytes, bytearray)):
                doc = Document(io.BytesIO(source))
            elif hasattr(source, 'read'):
                doc = Document(io.BytesIO(source.read()))
            else:
                doc = Document(source)

            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            raw_text = "\n".join(paragraphs)
            return self._build_parsed_doc(raw_text, filename, 0, "python-docx")
        except ImportError:
            raise ImportError("python-docx not installed: pip install python-docx")

    # ── Plain Text ────────────────────────────────────────────────────────────

    def _parse_txt(self, source, filename: str) -> ParsedDocument:
        if isinstance(source, (bytes, bytearray)):
            raw_text = source.decode("utf-8", errors="ignore")
        elif hasattr(source, 'read'):
            raw_text = source.read().decode("utf-8", errors="ignore")
        elif isinstance(source, str):
            raw_text = source
        else:
            raw_text = str(source)
        return self._build_parsed_doc(raw_text, filename, 0, "plaintext")

    # ── Build ParsedDocument ──────────────────────────────────────────────────

    def _build_parsed_doc(self, raw_text: str, filename: str,
                          page_count: int, method: str) -> ParsedDocument:
        clean = self._clean_text(raw_text)
        sections = self._detect_sections(clean)
        has_abstract = "abstract" in sections

        doc = ParsedDocument(
            filename=filename,
            raw_text=raw_text,
            clean_text=clean,
            sections=sections,
            word_count=len(clean.split()),
            page_count=page_count,
            has_abstract=has_abstract,
            parse_method=method,
        )
        return doc

    # ── Text Cleaning ─────────────────────────────────────────────────────────

    def _clean_text(self, text: str) -> str:
        """Remove noise: citations, equations, URLs, headers, extra whitespace."""
        text = CITATION_PATTERN.sub(' ', text)
        text = EQUATION_PATTERN.sub(' ', text)
        text = URL_PATTERN.sub(' ', text)
        text = DOI_PATTERN.sub(' ', text)
        text = HEADER_FOOTER.sub(' ', text)

        # Remove reference list lines (lines starting with [N] Author...)
        text = re.sub(r'^\s*\[\d+\]\s+.+', ' ', text, flags=re.MULTILINE)

        # Remove excessive newlines / whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]{2,}', ' ', text)
        text = re.sub(r'\s*-\s*\n\s*', '', text)  # hyphen line breaks
        return text.strip()

    # ── Section Detection ─────────────────────────────────────────────────────

    def _detect_sections(self, text: str) -> dict:
        """
        Split text into named sections using heading pattern matching.
        Returns dict of {section_name: DocumentSection}
        """
        lines = text.split('\n')
        sections = {}
        current_section = "body"
        section_texts = {current_section: []}

        for line in lines:
            line_clean = line.strip()
            detected = None
            for sec_name, pattern in SECTION_PATTERNS.items():
                if pattern.match(line_clean) and len(line_clean) < 80:
                    detected = sec_name
                    break
            if detected:
                current_section = detected
                if detected not in section_texts:
                    section_texts[detected] = []
            else:
                section_texts[current_section].append(line)

        char_pos = 0
        for sec_name, sec_lines in section_texts.items():
            sec_text = "\n".join(sec_lines).strip()
            if not sec_text:
                continue
            weight = self.SECTION_WEIGHTS.get(sec_name, 1.0)
            sections[sec_name] = DocumentSection(
                name=sec_name,
                text=sec_text,
                char_start=char_pos,
                char_end=char_pos + len(sec_text),
                importance_weight=weight,
            )
            char_pos += len(sec_text) + 1

        return sections

    def get_weighted_text(self, doc: ParsedDocument, exclude_references: bool = True) -> str:
        """
        Return concatenated text weighted by section importance.
        Abstract and conclusion are repeated (duplicated) to boost their keywords.
        """
        parts = []
        for sec_name, section in doc.sections.items():
            if exclude_references and sec_name == "references":
                continue
            weight = section.importance_weight
            # Repeat high-importance sections to increase keyword frequency
            repetitions = max(1, int(weight))
            for _ in range(repetitions):
                parts.append(section.text)

        return "\n".join(parts) if parts else doc.clean_text


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ingestion = DocumentIngestion()
    sample = """
    Abstract
    This paper presents a novel approach to keyword extraction using transformers.

    Introduction
    Keyword extraction is a fundamental NLP task. [1] It enables...

    Methodology
    We propose a hybrid pipeline combining TF-IDF and BERT embeddings.

    Results
    Our model achieves 89.3% precision on the SemEval-2010 dataset.

    Conclusion
    The proposed approach outperforms state-of-the-art baselines.

    References
    [1] Vaswani et al., Attention is All You Need, 2017.
    """
    doc = ingestion._build_parsed_doc(sample, "test.txt", 0, "manual")
    print(f"Sections: {list(doc.sections.keys())}")
    print(f"Word count: {doc.word_count}")
    print(f"Has abstract: {doc.has_abstract}")
