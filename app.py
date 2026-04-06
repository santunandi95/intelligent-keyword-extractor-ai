"""
app.py – Advanced Keyword Extractor AI
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import time
import io

st.set_page_config(
    page_title="Intelligent Keyword Extractor AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:linear-gradient(135deg,#0f0c29 0%,#302b63 50%,#24243e 100%);min-height:100vh;}
.hero{text-align:center;padding:2rem 1rem 1.5rem;background:linear-gradient(135deg,rgba(99,179,237,.12),rgba(159,122,234,.12),rgba(236,72,153,.12));border-radius:20px;border:1px solid rgba(255,255,255,.08);backdrop-filter:blur(20px);margin-bottom:1.5rem;}
.hero h1{font-size:2.4rem;font-weight:800;background:linear-gradient(90deg,#63B3ED,#9F7AEA,#EC4899);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0;}
.hero p{color:rgba(255,255,255,.6);font-size:1rem;margin:.4rem 0 0;}
.glass{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);border-radius:16px;padding:1.4rem;backdrop-filter:blur(12px);margin-bottom:1rem;}
.metric-box{background:linear-gradient(135deg,rgba(159,122,234,.2),rgba(99,179,237,.1));border:1px solid rgba(159,122,234,.3);border-radius:12px;padding:1rem;text-align:center;}
.metric-value{font-size:1.9rem;font-weight:800;color:#9F7AEA;}
.metric-label{font-size:.75rem;color:rgba(255,255,255,.5);text-transform:uppercase;letter-spacing:.8px;margin-top:2px;}
.pill{display:inline-block;padding:5px 14px;margin:4px;border-radius:50px;font-size:.8rem;font-weight:600;transition:transform .2s;}
.ph{background:linear-gradient(135deg,#9F7AEA,#6B46C1);color:#fff;box-shadow:0 4px 14px rgba(159,122,234,.4);}
.pm{background:linear-gradient(135deg,#63B3ED,#2B6CB0);color:#fff;box-shadow:0 4px 14px rgba(99,179,237,.35);}
.pl{background:linear-gradient(135deg,#68D391,#276749);color:#fff;box-shadow:0 4px 14px rgba(104,211,145,.35);}
.py{background:linear-gradient(135deg,#F6AD55,#C05621);color:#fff;box-shadow:0 4px 14px rgba(246,173,85,.35);}
.section-title{font-size:1.05rem;font-weight:700;color:#E2E8F0;padding-bottom:.4rem;border-bottom:1px solid rgba(255,255,255,.08);margin-bottom:.8rem;}
.score-bar{background:rgba(255,255,255,.08);border-radius:6px;height:7px;width:100%;margin-top:3px;}
.score-fill{height:7px;border-radius:6px;background:linear-gradient(90deg,#9F7AEA,#63B3ED);}
.compare-table{width:100%;border-collapse:collapse;font-size:.83rem;color:#CBD5E0;}
.compare-table th{background:rgba(159,122,234,.25);color:#E2E8F0;padding:9px 12px;text-align:left;font-weight:700;font-size:.78rem;text-transform:uppercase;}
.compare-table td{padding:8px 12px;border-bottom:1px solid rgba(255,255,255,.06);}
.compare-table tr:hover td{background:rgba(255,255,255,.03);}
.info-box{background:rgba(99,179,237,.08);border:1px solid rgba(99,179,237,.25);border-left:4px solid #63B3ED;border-radius:8px;padding:.8rem 1rem;color:rgba(255,255,255,.75);font-size:.83rem;margin-bottom:.8rem;}
.domain-badge{display:inline-block;padding:4px 14px;border-radius:20px;font-size:.8rem;font-weight:700;background:linear-gradient(135deg,rgba(99,179,237,.25),rgba(159,122,234,.25));border:1px solid rgba(159,122,234,.4);color:#E2E8F0;}
.warn-box{background:rgba(246,173,85,.1);border:1px solid rgba(246,173,85,.3);border-left:4px solid #F6AD55;border-radius:8px;padding:.7rem 1rem;color:rgba(255,255,255,.75);font-size:.82rem;margin-bottom:.8rem;}
[data-testid="stSidebar"]{background:rgba(15,12,41,.9)!important;border-right:1px solid rgba(255,255,255,.07);}
[data-testid="stSidebar"] label{color:#CBD5E0!important;}
.stTextArea textarea{background:rgba(255,255,255,.04)!important;border:1px solid rgba(255,255,255,.12)!important;color:#E2E8F0!important;border-radius:10px!important;font-size:.87rem!important;}
.stButton>button{width:100%;border-radius:10px!important;font-weight:700!important;font-size:.95rem!important;border:none!important;background:linear-gradient(135deg,#9F7AEA,#6B46C1)!important;color:white!important;transition:all .25s ease!important;}
.stButton>button:hover{transform:translateY(-2px)!important;box-shadow:0 8px 20px rgba(159,122,234,.5)!important;}
.stDownloadButton>button{border-radius:8px!important;background:rgba(255,255,255,.07)!important;color:#E2E8F0!important;border:1px solid rgba(255,255,255,.15)!important;}
div[data-testid="stDecoration"],footer{display:none;}
</style>
""", unsafe_allow_html=True)

# ── Imports ───────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pipeline():
    from pipeline.document_ingestion import DocumentIngestion
    from pipeline.preprocessor import AdvancedPreprocessor
    from pipeline.extractor_engine import KeywordExtractionEngine
    from pipeline.ranker import EnsembleRanker
    from pipeline.evaluator import KeywordEvaluator
    from utils.visualizer import KeywordVisualizer
    from utils.exporter import KeywordExporter
    return {
        "ingestion":   DocumentIngestion(),
        "preprocessor":AdvancedPreprocessor(),
        "engine":      KeywordExtractionEngine(),
        "ranker":      EnsembleRanker(),
        "evaluator":   KeywordEvaluator(),
        "viz":         KeywordVisualizer(),
        "exporter":    KeywordExporter(),
    }

pipe = load_pipeline()

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# ── Sample texts ──────────────────────────────────────────────────────────────
SAMPLES = {
    "🤖 Deep Learning & NLP": """
Deep learning has revolutionized natural language processing. Transformer architectures
like BERT and GPT achieve state-of-the-art performance on benchmark datasets including
GLUE, SQuAD, and CoNLL. Fine-tuning pre-trained language models enables transfer
learning for text classification, sentiment analysis, named entity recognition, and
machine translation. Attention mechanisms allow models to focus on relevant input tokens.
Convolutional and recurrent neural networks were foundational approaches before
transformers dominated. Self-supervised pre-training on large corpora enables few-shot
learning and emergent capabilities in billion-parameter language models.
    """,
    "👁️ Computer Vision": """
Image recognition and object detection advanced significantly with convolutional neural
networks. ResNet, VGG, and Inception architectures demonstrate high accuracy on ImageNet
benchmarks. YOLO enables real-time multi-object detection. Semantic segmentation assigns
class labels to every pixel for scene understanding in autonomous vehicles. Generative
adversarial networks synthesize photo-realistic images. Vision transformers apply
self-attention to image patches achieving competitive performance. Depth estimation and
3D reconstruction enable robotics and augmented reality applications.
    """,
    "🔐 Cybersecurity & Blockchain": """
Blockchain technology provides decentralised immutable ledger systems for secure
transactions. Cryptographic hash functions ensure data integrity across distributed nodes.
Smart contracts enable automated execution without intermediaries. Consensus mechanisms
including proof-of-work and proof-of-stake validate peer-to-peer transactions.
Zero-knowledge proofs allow verification without revealing sensitive information.
Intrusion detection systems analyse network traffic patterns for anomaly detection.
Federated learning enables privacy-preserving model training without centralising data.
    """,
}

METHOD_INFO = {
    "tfidf":    {"label":"TF-IDF",    "icon":"📊","color":"#9F7AEA","desc":"Term Frequency × Inverse Document Frequency — statistical baseline"},
    "yake":     {"label":"YAKE",      "icon":"⚡","color":"#F6AD55","desc":"Statistical keyphrase extractor with position & co-occurrence features"},
    "textrank": {"label":"TextRank",  "icon":"🕸️","color":"#68D391","desc":"Graph-based PageRank on word co-occurrence network"},
    "keybert":  {"label":"KeyBERT",   "icon":"🤗","color":"#63B3ED","desc":"Transformer embeddings + cosine similarity (requires sentence-transformers)"},
}

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🔬 Intelligent Keyword Extractor AI</h1>
  <p>Production-grade NLP pipeline · TF-IDF · YAKE · TextRank · KeyBERT · Ensemble Ranking</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Pipeline Settings")
    st.markdown("---")

    available = pipe["engine"].available_methods
    all_method_labels = {v["label"]: k for k, v in METHOD_INFO.items()}

    selected_labels = st.multiselect(
        "Extraction Methods",
        options=[METHOD_INFO[m]["label"] for m in METHOD_INFO],
        default=[METHOD_INFO[m]["label"] for m in available],
        help="Select one or more NLP algorithms to run.",
    )
    selected_methods = [all_method_labels[l] for l in selected_labels
                        if all_method_labels[l] in available]

    if not selected_methods:
        selected_methods = ["tfidf"]

    top_n = st.slider("Top-N Keywords", 5, 30, 15, 1)
    ensemble_mode = st.checkbox("🔗 Ensemble Ranking", value=True,
        help="Merge all method outputs using weighted ensemble scoring.")

    st.markdown("---")
    st.markdown("### 🔍 Advanced Options")
    use_position_boost = st.checkbox("Position Boost (abstract→higher)", value=True)
    dedup_thresh = st.slider("Dedup Threshold", 0.3, 0.9, 0.6, 0.05,
        help="Jaccard similarity above which two keywords are considered duplicates.")
    exclude_refs = st.checkbox("Exclude References Section", value=True)

    st.markdown("---")
    st.markdown("### 📚 System Info")
    spacy_ok = pipe["preprocessor"].spacy_available
    st.markdown(f"""
<div style="color:rgba(255,255,255,.55);font-size:.8rem;line-height:1.7">
  <b style="color:#9F7AEA">spaCy NLP:</b> {'✅ Active' if spacy_ok else '⚠️ Fallback'}<br>
  <b style="color:#F6AD55">YAKE:</b> {'✅' if 'yake' in available else '❌ pip install yake'}<br>
  <b style="color:#63B3ED">KeyBERT:</b> {'✅' if 'keybert' in available else '❌ pip install keybert'}<br>
  <b style="color:#68D391">Methods active:</b> {len(available)}/4
</div>
""", unsafe_allow_html=True)

# ── Main Tabs ─────────────────────────────────────────────────────────────────
tab_main, tab_batch, tab_eval, tab_history, tab_about = st.tabs([
    "🔬 Analysis", "📦 Batch", "📊 Evaluation", "🕐 History", "📖 About"
])

# ═══════════════════════════════════════════════════════════════════
# TAB 1 – MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════
with tab_main:
    # Input section
    inp_text, inp_pdf, inp_sample = st.tabs(["✍️ Paste Text", "📄 Upload PDF/DOCX", "🧪 Sample"])

    input_text = ""

    with inp_text:
        raw = st.text_area("Paste your research paper / abstract",
                           height=200, placeholder="Paste text here…", key="paste_box")
        if raw.strip():
            input_text = raw

    with inp_pdf:
        uploaded = st.file_uploader("Upload PDF or DOCX", type=["pdf","docx","txt"],
                                    key="single_upload")
        if uploaded:
            with st.spinner("📖 Parsing document…"):
                try:
                    doc = pipe["ingestion"].ingest(uploaded.read(), uploaded.name)
                    input_text = pipe["ingestion"].get_weighted_text(
                        doc, exclude_references=exclude_refs)
                    st.success(f"✅ Extracted **{doc.word_count:,}** words from `{uploaded.name}` via {doc.parse_method}")
                    has_abs = "✅" if doc.has_abstract else "❌"
                    st.caption(f"Sections found: {', '.join(doc.sections.keys())} | Abstract: {has_abs} | Pages: {doc.page_count}")
                    with st.expander("📋 Preview extracted text"):
                        st.text(input_text[:1200] + ("…" if len(input_text)>1200 else ""))
                except Exception as e:
                    st.error(f"⚠️ Error: {e}")

    with inp_sample:
        choice = st.selectbox("Choose a sample topic:", list(SAMPLES.keys()))
        st.markdown(f'<div class="info-box">📝 Demo text about <b>{choice}</b>. Click <b>Extract Keywords</b> to analyse.</div>',
                    unsafe_allow_html=True)
        with st.expander("👁️ Preview"):
            st.write(SAMPLES[choice][:600])
        if st.button("Use This Sample ✓", key="use_sample"):
            st.session_state["sample_text"] = SAMPLES[choice]
        if "sample_text" in st.session_state and not input_text:
            input_text = st.session_state["sample_text"]

    # Extract button
    st.markdown("")
    extract_btn = st.button("🚀 Extract Keywords", key="extract_btn")

    if extract_btn and not input_text.strip():
        st.warning("⚠️ Please provide text — paste, upload, or choose a sample.")

    if extract_btn and input_text.strip():
        # Update ranker settings from sidebar
        pipe["ranker"].dedup_threshold = dedup_thresh
        pipe["ranker"].position_boost = use_position_boost

        with st.spinner("🧠 Running NLP pipeline…"):
            t0 = time.time()

            # Step 1: NLP preprocessing
            nlp_result = pipe["preprocessor"].process(input_text)

            # Step 2: Extraction
            raw_results = pipe["engine"].extract(
                input_text,
                methods=selected_methods,
                top_n=top_n + 5,
                noun_phrases=nlp_result.get("noun_phrases", []),
            )

            # Step 3: Ensemble ranking
            ensemble_kws = pipe["ranker"].rank(raw_results, top_n=top_n, text=input_text)

            # Step 4: Domain detection
            kw_pairs = [(r["keyword"], r["score"]) for r in ensemble_kws]
            domain, conf, domain_scores = pipe["ranker"].detect_domain(kw_pairs, input_text)

            # Step 5: Overlap matrix
            overlap_matrix = pipe["ranker"].compute_overlap_matrix(raw_results)

            elapsed = time.time() - t0

        # Save to history
        st.session_state.last_result = {
            "text": input_text,
            "ensemble": ensemble_kws,
            "raw_results": raw_results,
            "nlp": nlp_result,
            "domain": domain,
            "conf": conf,
            "overlap": overlap_matrix,
        }
        st.session_state.history.append({
            "time":    time.strftime("%H:%M:%S"),
            "words":   len(input_text.split()),
            "domain":  domain,
            "methods": selected_methods,
            "top3":    [r["keyword"] for r in ensemble_kws[:3]],
        })

        st.markdown("---")

        # ── Stats row ──────────────────────────────────────────────────────
        tokens = nlp_result.get("tokens", [])
        c1,c2,c3,c4,c5 = st.columns(5)
        for col, (val, lbl) in zip([c1,c2,c3,c4,c5], [
            (f"{len(input_text.split()):,}", "Total Words"),
            (str(len(tokens)),               "NLP Tokens"),
            (str(len(set(tokens))),          "Unique Tokens"),
            (str(len(ensemble_kws)),         "Keywords Found"),
            (f"{elapsed:.1f}s",              "Processing Time"),
        ]):
            col.markdown(f'<div class="metric-box"><div class="metric-value">{val}</div><div class="metric-label">{lbl}</div></div>',
                         unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Domain badge + NLP info ────────────────────────────────────────
        col_d, col_n = st.columns([1, 1])
        with col_d:
            st.markdown(f"""
<div class="glass">
  <div class="section-title">🔭 Research Domain</div>
  <span class="domain-badge">{domain}</span>
  <span style="color:rgba(255,255,255,.5);font-size:.8rem;margin-left:8px">confidence: {conf:.0%}</span>
  <br><br>
  {'<br>'.join(f'<span style="color:rgba(255,255,255,.45);font-size:.75rem">{d}: {s:.0%}</span>' for d,s in sorted(domain_scores.items(),key=lambda x:-x[1])[:4])}
</div>""", unsafe_allow_html=True)
        with col_n:
            entities = nlp_result.get("entities", [])[:6]
            noun_phrases = nlp_result.get("noun_phrases", [])[:6]
            st.markdown(f"""
<div class="glass">
  <div class="section-title">🧬 NLP Insights ({nlp_result.get('method','fallback')})</div>
  <span style="color:#9F7AEA;font-size:.78rem;font-weight:600">Named Entities:</span><br>
  {'&nbsp;'.join(f'<span class="pill ph">{e[0]}</span>' for e in entities) or '<i style="color:rgba(255,255,255,.3)">none detected</i>'}
  <br><br>
  <span style="color:#63B3ED;font-size:.78rem;font-weight:600">Noun Phrases:</span><br>
  {'&nbsp;'.join(f'<span class="pill pm">{np}</span>' for np in noun_phrases) or '<i style="color:rgba(255,255,255,.3)">none detected</i>'}
</div>""", unsafe_allow_html=True)

        # ── Ensemble Results ───────────────────────────────────────────────
        if ensemble_mode:
            st.markdown('<div class="section-title" style="margin:1rem 0 .5rem">🏆 Ensemble Ranked Keywords</div>',
                        unsafe_allow_html=True)

            # Keyword pills
            pills_html = ""
            for i, r in enumerate(ensemble_kws):
                css = "ph" if i < top_n//3 else ("pm" if i < 2*(top_n//3) else "pl")
                pills_html += f'<span class="pill {css}">{r["keyword"]}</span>'
            st.markdown(f'<div class="glass">{pills_html}</div>', unsafe_allow_html=True)

            # Table
            st.markdown("""
<div class="glass"><div class="section-title">📋 Ranked Table</div>
<table class="compare-table">
  <tr><th>#</th><th>Keyword</th><th>Score</th><th>Relevance</th><th>Methods</th></tr>""",
                unsafe_allow_html=True)

            max_s = ensemble_kws[0]["score"] if ensemble_kws else 1
            rows_html = ""
            for r in ensemble_kws:
                pct = int(min(r["score"]/max_s*100, 100))
                bar = f'<div class="score-bar"><div class="score-fill" style="width:{pct}%"></div></div>'
                m_badges = " ".join(
                    f'<span style="background:rgba(159,122,234,.25);padding:1px 6px;border-radius:4px;font-size:.7rem">{m}</span>'
                    for m in r["methods"]
                )
                rows_html += f"""
<tr>
  <td style="color:#9F7AEA;font-weight:700">{r['rank']}</td>
  <td><b>{r['keyword']}</b></td>
  <td style="color:#68D391">{r['score']:.4f}</td>
  <td>{bar}</td>
  <td>{m_badges}</td>
</tr>"""
            st.markdown(rows_html + "</table></div>", unsafe_allow_html=True)

        # ── Per-method results ─────────────────────────────────────────────
        if len(selected_methods) > 1:
            st.markdown("---")
            st.markdown("### 🔬 Per-Method Results")
            method_cols = st.columns(len(selected_methods))
            for col, m in zip(method_cols, selected_methods):
                info = METHOD_INFO.get(m, {"label":m,"icon":"🔑","desc":""})
                result = raw_results.get(m)
                kws = result.keywords if result and result.keywords else []
                with col:
                    st.markdown(f'<div class="glass"><div class="section-title">{info["icon"]} {info["label"]}</div>'
                                f'<div style="color:rgba(255,255,255,.4);font-size:.75rem;margin-bottom:.8rem">{info["desc"]}</div>',
                                unsafe_allow_html=True)
                    pills = ""
                    for i, (kw, sc) in enumerate(kws[:top_n]):
                        css = "ph" if i < top_n//3 else ("pm" if i < 2*(top_n//3) else "pl")
                        pills += f'<span class="pill {css}">{kw}</span>'
                    st.markdown(pills + "</div>", unsafe_allow_html=True)

        # ── Visualizations ─────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📊 Visualizations")
        viz = pipe["viz"]

        vcol1, vcol2 = st.columns([3, 2])
        with vcol1:
            kw_pairs = [(r["keyword"], r["score"]) for r in ensemble_kws]
            fig_bar = viz.bar_chart(kw_pairs, "Ensemble Keyword Scores", "ensemble", top_n)
            if fig_bar:
                st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

        with vcol2:
            wc_bytes = viz.wordcloud_image(kw_pairs)
            if wc_bytes:
                st.markdown("**☁️ Word Cloud**")
                st.image(wc_bytes, use_container_width=True)
            else:
                st.info("Install `wordcloud` to enable word cloud: `pip install wordcloud`")

        if len(selected_methods) >= 2:
            col_r, col_h = st.columns(2)
            with col_r:
                fig_radar = viz.radar_chart(raw_results, ensemble_kws, "Multi-Method Radar")
                if fig_radar:
                    st.plotly_chart(fig_radar, use_container_width=True, config={"displayModeBar": False})
            with col_h:
                if overlap_matrix:
                    fig_heat = viz.overlap_heatmap(overlap_matrix, "Keyword Overlap Heatmap")
                    if fig_heat:
                        st.plotly_chart(fig_heat, use_container_width=True, config={"displayModeBar": False})

        # ── Export ─────────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📥 Export Results")
        exp = pipe["exporter"]
        ecol1, ecol2, ecol3, ecol4 = st.columns(4)

        with ecol1:
            st.download_button("⬇️ CSV", exp.to_csv(ensemble_kws),
                               "keywords.csv", "text/csv", key="dl_csv")
        with ecol2:
            st.download_button("⬇️ JSON", exp.to_json(ensemble_kws, {"domain": domain}),
                               "keywords.json", "application/json", key="dl_json")
        with ecol3:
            st.download_button("⬇️ TXT Report", exp.to_txt(ensemble_kws, domain=domain),
                               "keywords_report.txt", "text/plain", key="dl_txt")
        with ecol4:
            docx_bytes = exp.to_docx(ensemble_kws, domain=domain)
            if docx_bytes:
                st.download_button("⬇️ DOCX Report", docx_bytes,
                                   "keywords_report.docx",
                                   "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                   key="dl_docx")
            else:
                st.caption("Install `python-docx` for Word export")

# ═══════════════════════════════════════════════════════════════════
# TAB 2 – BATCH PROCESSING
# ═══════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown("### 📦 Batch PDF Processing")
    st.markdown('<div class="info-box">Upload multiple research papers. The system will extract keywords from each and generate a combined summary report.</div>',
                unsafe_allow_html=True)

    batch_files = st.file_uploader("Upload Research Papers (PDF/DOCX/TXT)",
                                   type=["pdf","docx","txt"],
                                   accept_multiple_files=True, key="batch_upload")

    batch_top_n = st.slider("Keywords per document", 5, 20, 10, key="batch_topn")

    if batch_files and st.button("🚀 Process Batch", key="batch_btn"):
        all_batch_results = []

        progress = st.progress(0)
        status_area = st.empty()

        for idx, f in enumerate(batch_files):
            status_area.markdown(f"⏳ Processing **{f.name}** ({idx+1}/{len(batch_files)})…")
            try:
                doc = pipe["ingestion"].ingest(f.read(), f.name)
                text = pipe["ingestion"].get_weighted_text(doc, exclude_references=True)
                raw = pipe["engine"].extract(text, methods=["tfidf","yake","textrank"],
                                             top_n=batch_top_n+3)
                ranked = pipe["ranker"].rank(raw, top_n=batch_top_n, text=text)
                domain, conf, _ = pipe["ranker"].detect_domain(
                    [(r["keyword"],r["score"]) for r in ranked], text)

                all_batch_results.append({
                    "filename": f.name,
                    "words":    doc.word_count,
                    "domain":   domain,
                    "top_keywords": [r["keyword"] for r in ranked[:5]],
                    "all_keywords": ranked,
                })
            except Exception as e:
                all_batch_results.append({
                    "filename": f.name,
                    "error": str(e),
                })

            progress.progress((idx+1)/len(batch_files))

        status_area.markdown(f"✅ Processed **{len(batch_files)}** documents!")

        # Summary table
        st.markdown("#### 📊 Batch Summary")
        rows = []
        for r in all_batch_results:
            if "error" in r:
                rows.append({"File": r["filename"], "Words": "—",
                             "Domain": "Error", "Top Keywords": r["error"][:60]})
            else:
                rows.append({
                    "File":         r["filename"],
                    "Words":        f"{r['words']:,}",
                    "Domain":       r["domain"],
                    "Top Keywords": " · ".join(r["top_keywords"]),
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # Combined export
        if any("all_keywords" in r for r in all_batch_results):
            combined = []
            for r in all_batch_results:
                if "all_keywords" in r:
                    for kw in r["all_keywords"]:
                        combined.append({**kw, "source": r["filename"]})

            combined_csv = pd.DataFrame([{
                "Source": c["source"], "Keyword": c["keyword"], "Score": c["score"]
            } for c in combined]).to_csv(index=False).encode("utf-8")

            st.download_button("⬇️ Download Batch CSV", combined_csv,
                               "batch_keywords.csv", "text/csv", key="dl_batch")

# ═══════════════════════════════════════════════════════════════════
# TAB 3 – EVALUATION
# ═══════════════════════════════════════════════════════════════════
with tab_eval:
    st.markdown("### 📊 Keyword Extraction Evaluation")
    st.markdown('<div class="info-box">Enter ground-truth keywords to evaluate extraction quality. Metrics: Precision@K, Recall, F1, ROUGE-1, Average Precision.</div>',
                unsafe_allow_html=True)

    result = st.session_state.last_result

    if result is None:
        st.markdown('<div class="warn-box">⚠️ Run an extraction first (Analysis tab) to evaluate results.</div>',
                    unsafe_allow_html=True)
    else:
        gt_input = st.text_area(
            "Ground-Truth Keywords (one per line or comma-separated)",
            height=140,
            placeholder="deep learning\ntransformer architecture\nattention mechanism\n...",
            key="gt_input"
        )
        eval_k = st.slider("Evaluate @K", 5, 30, 15, key="eval_k")
        fuzzy  = st.checkbox("Fuzzy Matching (stem-based)", value=True)

        if st.button("📊 Evaluate", key="eval_btn") and gt_input.strip():
            # Parse ground truth
            gt_list = [
                kw.strip()
                for kw in re.split(r'[\n,]', gt_input)
                if kw.strip()
            ]

            evaluator = pipe["evaluator"]
            comparison = evaluator.compare_methods(result["raw_results"], gt_list, k=eval_k)
            ensemble_metrics = evaluator.evaluate(
                [(r["keyword"],r["score"]) for r in result["ensemble"]],
                gt_list, k=eval_k, fuzzy=fuzzy
            )
            comparison["ensemble"] = ensemble_metrics

            # Best method
            best = evaluator.best_method(comparison, "f1_score")
            st.success(f"🏆 Best method by F1: **{best.upper()}**  (F1={comparison[best]['f1_score']:.4f})")

            # Metrics table
            metric_rows = []
            for method, m in comparison.items():
                metric_rows.append({
                    "Method":    method.upper(),
                    "Precision": f"{m['precision']:.4f}",
                    "Recall":    f"{m['recall']:.4f}",
                    "F1-Score":  f"{m['f1_score']:.4f}",
                    "ROUGE-1":   f"{m['rouge1_f1']:.4f}",
                    "Avg Prec":  f"{m['average_precision']:.4f}",
                    "Jaccard":   f"{m['jaccard']:.4f}",
                    "TP":        m["tp_count"],
                })
            st.dataframe(pd.DataFrame(metric_rows), use_container_width=True)

            # Charts
            col_e1, col_e2 = st.columns(2)
            with col_e1:
                fig_f1 = pipe["viz"].evaluation_chart(comparison, "f1_score")
                if fig_f1:
                    st.plotly_chart(fig_f1, use_container_width=True, config={"displayModeBar": False})
            with col_e2:
                fig_prec = pipe["viz"].evaluation_chart(comparison, "precision")
                if fig_prec:
                    st.plotly_chart(fig_prec, use_container_width=True, config={"displayModeBar": False})

# ═══════════════════════════════════════════════════════════════════
# TAB 4 – HISTORY
# ═══════════════════════════════════════════════════════════════════
with tab_history:
    st.markdown("### 🕐 Extraction History")
    history = st.session_state.history

    if not history:
        st.markdown('<div class="info-box">No extractions yet. Run an analysis to populate history.</div>',
                    unsafe_allow_html=True)
    else:
        if st.button("🗑️ Clear History", key="clear_hist"):
            st.session_state.history = []
            st.rerun()

        for i, h in enumerate(reversed(history), 1):
            with st.expander(f"#{len(history)-i+1}  |  {h['time']}  |  {h['domain']}  |  {h['words']:,} words"):
                st.markdown(f"**Methods used:** {', '.join(m.upper() for m in h['methods'])}")
                st.markdown("**Top 3 Keywords:**")
                for kw in h["top3"]:
                    st.markdown(f"  - `{kw}`")

# ═══════════════════════════════════════════════════════════════════
# TAB 5 – ABOUT
# ═══════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("### 📖 About This System")

    cola, colb = st.columns(2)
    with cola:
        st.markdown("""
<div class="glass">
<div class="section-title">🏗️ System Architecture</div>
<div style="color:rgba(255,255,255,.7);font-size:.85rem;line-height:1.9">
<b style="color:#9F7AEA">1. Document Ingestion</b><br>
  PyMuPDF · PyPDF2 · python-docx<br>
  Section detection (abstract/intro/conclusion)<br>
  Citation & equation removal<br><br>
<b style="color:#63B3ED">2. NLP Preprocessing</b><br>
  spaCy tokenization + POS tagging<br>
  Named Entity Recognition (NER)<br>
  Noun phrase chunking<br><br>
<b style="color:#68D391">3. Extraction Engine</b><br>
  TF-IDF · YAKE · TextRank · KeyBERT<br>
  Configurable per-method parameters<br><br>
<b style="color:#F6AD55">4. Ensemble Ranker</b><br>
  Weighted score merging<br>
  Position boost (abstract priority)<br>
  Jaccard-based deduplication<br><br>
<b style="color:#FC8181">5. Evaluation & Export</b><br>
  Precision · Recall · F1 · ROUGE-1<br>
  CSV · JSON · TXT · DOCX · XLSX
</div>
</div>""", unsafe_allow_html=True)

    with colb:
        st.markdown("""
<div class="glass">
<div class="section-title">🎓 Project Details</div>
<div style="color:rgba(255,255,255,.7);font-size:.85rem;line-height:1.9">
<b style="color:#9F7AEA">Title:</b><br>
Intelligent Keyword Extraction from Research Papers<br>
using NLP and Transformer Models<br><br>
<b style="color:#63B3ED">Course:</b><br>
Basic AI Tools & Applications · B.Tech Final Year<br><br>
<b style="color:#68D391">Tech Stack:</b><br>
Python 3.10+ · spaCy · scikit-learn<br>
YAKE · KeyBERT · sentence-transformers<br>
PyMuPDF · Streamlit · Plotly · WordCloud<br><br>
<b style="color:#F6AD55">Algorithms:</b><br>
Statistical: TF-IDF, YAKE<br>
Graph-based: TextRank (PageRank)<br>
Embedding: KeyBERT (Sentence-BERT)<br>
Ensemble: Weighted rank fusion<br><br>
<b style="color:#FC8181">Real-World Applications:</b><br>
Academic search engines · Research recommendation<br>
Resume parsing · Document indexing
</div>
</div>""", unsafe_allow_html=True)

    # Viva questions
    st.markdown("### 🎤 Viva / Interview Questions")
    vivaQ = {
        "Theory": [
            "What is the difference between keyword extraction and keyphrase extraction?",
            "Explain TF-IDF with the formula. What does IDF handle?",
            "How does YAKE score keyphrases differently from TF-IDF?",
            "Describe the TextRank algorithm. How does PageRank apply to NLP?",
            "What is sentence-level embedding? How does KeyBERT use it?",
            "What is Maximal Marginal Relevance (MMR) and why is it important in KeyBERT?",
            "What are the challenges of keyword extraction from research papers?",
        ],
        "Evaluation": [
            "What is Precision@K and when would you use it?",
            "Explain ROUGE-1, ROUGE-2, and ROUGE-L differences.",
            "Why is fuzzy matching needed for keyword evaluation?",
            "What does Average Precision (AP) measure? How is MAP computed?",
            "How do you handle noisy ground-truth labels in evaluation?",
        ],
        "System Design": [
            "How would you scale this system to process 10,000 PDFs per day?",
            "How would you handle multi-language research papers?",
            "Explain the tradeoffs between statistical vs. transformer-based approaches.",
            "How would you integrate this system with a vector database for search?",
            "Describe how RAG (Retrieval Augmented Generation) could enhance this system.",
        ],
    }
    for category, questions in vivaQ.items():
        with st.expander(f"📌 {category} Questions"):
            for i, q in enumerate(questions, 1):
                st.markdown(f"**Q{i}.** {q}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;margin-top:3rem;padding:1.5rem;
            border-top:1px solid rgba(255,255,255,.07);
            color:rgba(255,255,255,.3);font-size:.77rem;">
  🔬 Intelligent Keyword Extractor AI &nbsp;|&nbsp;
  #Santubhai95 &nbsp;|&nbsp;
  NLP · Transformers · Streamlit · Python
</div>
""", unsafe_allow_html=True)

import re
