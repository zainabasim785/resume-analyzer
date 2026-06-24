import os
import re
import tempfile
from typing import Any

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from sentence_transformers import SentenceTransformer

load_dotenv()

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Resume Analyzer",
    page_icon=None,
    layout="wide",
)

groq_api_key = os.environ.get("GROQ_API_KEY", "")
model_choice  = "llama-3.3-70b-versatile"

# ─────────────────────────────────────────────────────────────
# DESIGN SYSTEM
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

/* Reset & base */
html, body, [class*="css"], .stApp {
    background-color: #09090B !important;
    color: #FAFAFA !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2.5rem !important; max-width: 1100px !important; }

/* ── Wordmark ── */
.wordmark {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #52525B;
    margin-bottom: 0;
}
.page-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.6rem;
    font-weight: 300;
    color: #FAFAFA;
    line-height: 1.15;
    letter-spacing: -0.03em;
    margin: 0.4rem 0 0.6rem 0;
}
.page-sub {
    font-size: 0.9rem;
    font-weight: 400;
    color: #52525B;
    letter-spacing: 0.01em;
    margin: 0 0 2.5rem 0;
}

/* ── Section labels ── */
.section-label {
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #52525B;
    margin-bottom: 0.75rem;
    display: block;
}

/* ── Input panels ── */
.panel {
    background: #111113;
    border: 1px solid #27272A;
    border-radius: 6px;
    padding: 1.6rem;
    margin-bottom: 1rem;
}

/* ── Result box ── */
.result-box {
    background: #111113;
    border: 1px solid #27272A;
    border-radius: 6px;
    padding: 1.5rem 1.75rem;
    white-space: pre-wrap;
    color: #A1A1AA;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.92rem;
    line-height: 1.75;
    margin-bottom: 0.5rem;
}
.result-box.accent-green  { border-left: 2px solid #22C55E; }
.result-box.accent-amber  { border-left: 2px solid #F59E0B; }
.result-box.accent-default { border-left: 2px solid #3F3F46; }

/* ── Score block ── */
.score-wrap {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    padding: 2rem 0 1rem 0;
}
.score-num {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 5rem;
    font-weight: 300;
    letter-spacing: -0.04em;
    color: #FAFAFA;
    line-height: 1;
}
.score-denom {
    font-size: 1.4rem;
    font-weight: 300;
    color: #52525B;
}
.score-label {
    font-size: 0.7rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #52525B;
    margin-top: 0.4rem;
}

/* ── Divider ── */
.rule { border: none; border-top: 1px solid #27272A; margin: 2rem 0; }

/* ── Streamlit input overrides ── */
.stTextArea textarea {
    background: #111113 !important;
    color: #FAFAFA !important;
    border: 1px solid #27272A !important;
    border-radius: 6px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.92rem !important;
    caret-color: #FAFAFA !important;
}
.stTextArea textarea:focus {
    border-color: #52525B !important;
    box-shadow: none !important;
}
.stTextArea textarea::placeholder { color: #3F3F46 !important; }

div[data-testid="stFileUploadDropzone"] {
    background: #111113 !important;
    border: 1px dashed #27272A !important;
    border-radius: 6px !important;
}
div[data-testid="stFileUploadDropzone"]:hover {
    border-color: #52525B !important;
}
div[data-testid="stFileUploadDropzone"] * { color: #52525B !important; }

/* ── Sidebar ── */
div[data-testid="stSidebar"] {
    background: #0D0D0F !important;
    border-right: 1px solid #18181B !important;
}
div[data-testid="stSidebar"] * { color: #A1A1AA !important; }
div[data-testid="stSidebar"] .stSuccess { background: #14532D22 !important; border-color: #166534 !important; }

/* ── Buttons ── */
.stButton > button {
    background: #FAFAFA !important;
    color: #09090B !important;
    border: none !important;
    border-radius: 5px !important;
    padding: 0.65rem 1.8rem !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.02em !important;
    transition: background 0.15s ease, box-shadow 0.15s ease !important;
}
.stButton > button:hover {
    background: #E4E4E7 !important;
    box-shadow: 0 0 0 3px #27272A !important;
}

/* ── Progress bar ── */
.stProgress > div > div > div { background: #FAFAFA !important; }
.stProgress > div > div { background: #27272A !important; }

/* ── Tabs ── */
div[data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid #27272A !important;
    gap: 0 !important;
}
button[data-baseweb="tab"] {
    background: transparent !important;
    color: #52525B !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 400 !important;
    letter-spacing: 0.03em !important;
    padding: 0.75rem 1.25rem !important;
    border-bottom: 2px solid transparent !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #FAFAFA !important;
    border-bottom-color: #FAFAFA !important;
    background: transparent !important;
}

/* ── Download button ── */
.stDownloadButton > button {
    background: transparent !important;
    color: #52525B !important;
    border: 1px solid #27272A !important;
    border-radius: 5px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.8rem !important;
    font-weight: 400 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    padding: 0.5rem 1.2rem !important;
}
.stDownloadButton > button:hover {
    color: #FAFAFA !important;
    border-color: #52525B !important;
}

/* ── Alert overrides ── */
.stAlert { border-radius: 6px !important; border-width: 1px !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown('<p class="wordmark">Resume Analyzer</p>', unsafe_allow_html=True)
st.markdown('<h1 class="page-title">Match your resume<br>to any role.</h1>', unsafe_allow_html=True)
st.markdown('<p class="page-sub">Three-pass AI evaluation — extraction, alignment, and coaching — in seconds.</p>', unsafe_allow_html=True)
st.markdown('<hr class="rule">', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<span class="section-label">Status</span>', unsafe_allow_html=True)

    if groq_api_key:
        st.success("API key loaded")
    else:
        st.error("API key missing")
        st.caption("Add GROQ_API_KEY to your .env file.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<span class="section-label">Pipeline</span>', unsafe_allow_html=True)
    st.markdown("""
    <div style="display:flex;flex-direction:column;gap:10px;padding-top:4px;">
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:6px;height:6px;border-radius:50%;background:#3F3F46;flex-shrink:0;"></div>
            <span style="font-size:0.82rem;color:#52525B;">Load &amp; embed PDF</span>
        </div>
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:6px;height:6px;border-radius:50%;background:#3F3F46;flex-shrink:0;"></div>
            <span style="font-size:0.82rem;color:#52525B;">RAG retrieval</span>
        </div>
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:6px;height:6px;border-radius:50%;background:#3F3F46;flex-shrink:0;"></div>
            <span style="font-size:0.82rem;color:#52525B;">Pass 1 — Extraction</span>
        </div>
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:6px;height:6px;border-radius:50%;background:#3F3F46;flex-shrink:0;"></div>
            <span style="font-size:0.82rem;color:#52525B;">Pass 2 — Alignment</span>
        </div>
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:6px;height:6px;border-radius:50%;background:#3F3F46;flex-shrink:0;"></div>
            <span style="font-size:0.82rem;color:#52525B;">Pass 3 — Coaching</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        '<span style="font-size:0.72rem;color:#3F3F46;letter-spacing:0.05em;">Embeddings run locally.<br>First run downloads ~80 MB.</span>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# INPUTS
# ─────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown('<span class="section-label">Resume — PDF</span>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload resume",
        type=["pdf"],
        label_visibility="collapsed",
    )
    if uploaded_file:
        st.caption(f"{uploaded_file.name}  —  {uploaded_file.size // 1024} KB")

with col2:
    st.markdown('<span class="section-label">Job Description</span>', unsafe_allow_html=True)
    job_description = st.text_area(
        "Job description",
        height=180,
        placeholder="Paste the job description here...",
        label_visibility="collapsed",
    )


# ─────────────────────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return SentenceTransformer("all-MiniLM-L6-v2")


def setup_resume_rag(pdf_bytes: bytes, status_cb) -> dict[str, Any]:
    status_cb("Loading PDF...")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    docs   = loader.load()
    os.unlink(tmp_path)

    status_cb(f"Splitting into chunks... ({len(docs)} page(s))")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks   = splitter.split_documents(docs)

    status_cb(f"Building vector index... ({len(chunks)} chunks)")
    texts = [c.page_content for c in chunks if c.page_content.strip()]
    if not texts:
        raise ValueError("No readable text found in the uploaded PDF.")

    model   = get_embeddings()
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    full_text = "\n\n".join(texts)
    return {"texts": texts, "vectors": vectors, "full_text": full_text}


def get_resume_context(vectorstore: dict[str, Any], job_desc: str) -> str:
    """Return the most job-relevant chunks for the alignment pass."""
    model        = get_embeddings()
    query_vector = model.encode(job_desc, convert_to_numpy=True, normalize_embeddings=True)
    scores       = vectorstore["vectors"] @ query_vector
    # Take up to 10 chunks so the alignment pass has richer context
    k = min(10, len(vectorstore["texts"]))
    top_indices  = np.argsort(scores)[-k:][::-1]
    return "\n\n".join(vectorstore["texts"][idx] for idx in top_indices)


def invoke_text(llm: ChatGroq, prompt: str) -> str:
    response = llm.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)


def run_crew(full_resume: str, resume_context: str, job_desc: str, api_key: str, model: str, status_cb) -> tuple[str, str, str]:
    os.environ["GROQ_API_KEY"] = api_key
    llm = ChatGroq(model=model, temperature=0.5, groq_api_key=api_key)

    extraction_prompt = (
        "You are a resume extraction specialist.\n\n"
        "Full resume text:\n"
        f"{full_resume}\n\n"
        "Extract all relevant information from the COMPLETE resume above. Use these headings exactly:\n"
        "Skills\nExperience\nEducation\nAchievements\n\n"
        "Under each heading, provide thorough bullet points. Do not omit anything."
    )
    status_cb("Pass 1 — Extracting resume information...")
    extracted = invoke_text(llm, extraction_prompt).strip()

    match_prompt = (
        "You are an experienced technical recruiter.\n\n"
        "Resume summary:\n"
        f"{extracted}\n\n"
        "Job description:\n"
        f"{job_desc}\n\n"
        "Compare the resume against the job description. Use these headings exactly:\n"
        "Matching areas\nGaps / missing requirements\nATS keyword gaps\n\n"
        "Be specific and concise."
    )
    status_cb("Pass 2 — Matching against job description...")
    matched = invoke_text(llm, match_prompt).strip()

    coaching_prompt = (
        "You are a strict, honest career coach tasked with scoring resume fit.\n\n"
        "Job description (the target role):\n"
        f"{job_desc}\n\n"
        "Full resume summary:\n"
        f"{extracted}\n\n"
        "Detailed match analysis:\n"
        f"{matched}\n\n"
        "Instructions:\n"
        "1. Assign a realistic match score from 0 to 100 based strictly on how well the resume "
        "meets the job requirements. Be critical — do NOT inflate the score. "
        "A perfect 100 means every requirement is met. Score below 50 if significant gaps exist.\n"
        "2. Provide 3 to 5 specific, actionable improvement tips tailored to the gaps identified.\n\n"
        "Your response MUST start with ONLY this line (replace N with the actual integer):\n"
        "N / 100 - one sentence justification\n"
        "Then on new lines, list the improvement tips."
    )
    status_cb("Pass 3 — Generating score and recommendations...")
    coaching = invoke_text(llm, coaching_prompt).strip()
    return extracted, matched, coaching


def extract_score(text: str) -> int | None:
    """Parse score from the first line of coaching output, e.g. '58 / 100 - ...' """
    first_line = text.split("\n")[0].strip()
    m = re.match(r'^([0-9]{1,3})\s*/\s*100', first_line)
    if m:
        val = int(m.group(1))
        if 0 <= val <= 100:
            return val
    # fallback: search anywhere in text
    m2 = re.search(r'\b([0-9]{1,3})\s*/\s*100\b', text)
    if m2:
        val = int(m2.group(1))
        if 0 <= val <= 100:
            return val
    return None


# ─────────────────────────────────────────────────────────────
# ACTION BUTTON
# ─────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
_, btn_col, _ = st.columns([1.5, 1, 1.5])
with btn_col:
    analyze_clicked = st.button("Run Analysis", use_container_width=True)

if analyze_clicked:
    errors = []
    if not groq_api_key:
        errors.append("API key not found. Add GROQ_API_KEY to your .env file.")
    if not uploaded_file:
        errors.append("Please upload a resume PDF.")
    if not job_description.strip():
        errors.append("Please paste a job description.")
    if errors:
        for e in errors:
            st.error(e)
        st.stop()

    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    progress_bar = st.progress(0)
    status_text  = st.empty()

    def update_status(msg: str):
        status_text.markdown(
            f'<p style="font-size:0.85rem;color:#52525B;letter-spacing:0.02em;margin:0.25rem 0;">{msg}</p>',
            unsafe_allow_html=True,
        )

    try:
        update_status("Loading and embedding resume...")
        progress_bar.progress(10)
        vectorstore = setup_resume_rag(uploaded_file.read(), update_status)

        update_status("Retrieving relevant sections...")
        progress_bar.progress(35)
        resume_context = get_resume_context(vectorstore, job_description)

        progress_bar.progress(50)
        extracted, matched, coaching = run_crew(
            vectorstore["full_text"], resume_context, job_description,
            groq_api_key, model_choice,
            update_status,
        )
        progress_bar.progress(100)
        status_text.empty()

    except Exception as exc:
        progress_bar.empty()
        status_text.empty()
        st.error(f"Something went wrong: {exc}")
        st.exception(exc)
        st.stop()

    # ─────────────────────────────────────────────────────────
    # RESULTS
    # ─────────────────────────────────────────────────────────
    score = extract_score(coaching)
    if score is not None:
        accent = "#22C55E" if score >= 70 else ("#F59E0B" if score >= 45 else "#EF4444")
        st.markdown(
            f'<div class="score-wrap">'
            f'<span class="score-num" style="color:{accent};">{score}</span>'
            f'<span class="score-denom">/ 100</span>'
            f'</div>'
            f'<p class="score-label">Overall Match Score</p>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Extraction", "Alignment", "Coaching"])

    with tab1:
        st.markdown(
            '<span class="section-label" style="display:block;margin-bottom:1rem;">Skills · Experience · Education · Achievements</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="result-box accent-default">{extracted}</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown(
            '<span class="section-label" style="display:block;margin-bottom:1rem;">Matching Areas · Gaps · ATS Keyword Analysis</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="result-box accent-amber">{matched}</div>', unsafe_allow_html=True)

    with tab3:
        st.markdown(
            '<span class="section-label" style="display:block;margin-bottom:1rem;">Score · Improvement Recommendations</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="result-box accent-green">{coaching}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    full_report  = f"RESUME ANALYSIS REPORT\n{'='*50}\n\n"
    full_report += f"EXTRACTION\n{'-'*30}\n{extracted}\n\n"
    full_report += f"ALIGNMENT\n{'-'*30}\n{matched}\n\n"
    full_report += f"COACHING\n{'-'*30}\n{coaching}\n"

    st.download_button(
        label="Download Report",
        data=full_report,
        file_name="resume_analysis.txt",
        mime="text/plain",
    )


# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown(
    "<div style='border-top:1px solid #18181B;margin-top:4rem;padding-top:1.25rem;'>"
    "<p style='font-size:0.72rem;letter-spacing:0.12em;text-transform:uppercase;"
    "color:#27272A;text-align:center;'>Resume Analyzer &nbsp;&middot;&nbsp; Groq &nbsp;&middot;&nbsp; LangChain &nbsp;&middot;&nbsp; HuggingFace</p>"
    "</div>",
    unsafe_allow_html=True,
)
