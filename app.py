"""
ADR Insight AI — AI ADR Detection from WebMD Patient Reviews
Streamlit dashboard (card-based UI matching the ADR Insight AI mockup)

This keeps the exact preprocessing / ADR-extraction / inference pipeline
from the original app.py (mirroring Copy_of_team1_final_project.ipynb)
and wraps it in a styled dashboard: gradient header, input card, results
cards (predicted category, confidence gauge, extracted ADRs, probability
breakdown), a detected-vs-official side-effects comparison table, and an
explanation panel.

Expected files in the working directory (same as before):
  - webmd_final.csv
  - transformation.pkl
  - label_encoder.pkl
  - dropout_dnn.keras

If those files (or the ML packages) aren't available, the app falls back
to DEMO_MODE automatically so you can preview / iterate on the UI without
the model in place. Real predictions require the artifacts above.

Required packages for full functionality:
  streamlit pandas numpy joblib tensorflow scikit-learn nltk spacy
  contractions rapidfuzz
"""

import re
import textwrap

# Render HTML safely without Markdown treating indentation as a code block.
def render_html(html):
    clean_html = textwrap.dedent(str(html)).strip()
    st.markdown(clean_html, unsafe_allow_html=True)

from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# ------------------------------------------------------------------
# Optional heavy ML dependencies. If any of these (or the artifact
# files) fail to load, the app runs in DEMO_MODE with mocked output
# so the dashboard can still be viewed/edited.
# ------------------------------------------------------------------
ML_IMPORTS_OK = True
try:
    import joblib
    from tensorflow import keras
    import contractions
    import nltk
    import spacy
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer, PorterStemmer
    from nltk.sentiment import SentimentIntensityAnalyzer
except Exception:
    ML_IMPORTS_OK = False


def render_html(html: str):
    """st.markdown(..., unsafe_allow_html=True), but safe against the
    Markdown 'indented text = code block' rule. Because these HTML
    snippets are written inline in already-indented Python code, they
    carry leading whitespace on every line. Markdown treats 4+ leading
    spaces as a code block, which is exactly why raw '<div class=...>'
    tags were showing up as literal text instead of rendering. Dedenting
    first guarantees every line starts at column 0.
    """
    st.markdown(textwrap.dedent(html), unsafe_allow_html=True)


# ============================================================
# Page config + global CSS (this is what creates the "dashboard" look)
# ============================================================

st.set_page_config(
    page_title="ADR Insight AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    #MainMenu, footer, header {visibility: hidden;}
    .block-container {padding-top: 0.45rem; padding-bottom: 0.6rem; max-width: 1600px;}

    html, body, [class*="css"] { font-family: 'Segoe UI', Inter, sans-serif; }

    /* Trim Streamlit's default vertical gaps between stacked elements so
       the whole dashboard is compact enough to fit without scrolling. */
    div[data-testid="stVerticalBlock"] { gap: 0.4rem; }
    div[data-testid="stElementContainer"] { margin-bottom: 0 !important; }

    /* ---------- Header banner ---------- */
    .app-header {
        background: linear-gradient(90deg, #4c1d95 0%, #5b21b6 35%, #2563eb 100%);
        border-radius: 16px;
        padding: 14px 26px;
        color: white;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 12px;
        box-shadow: 0 8px 24px rgba(76, 29, 149, 0.25);
    }
    .app-header-left { display: flex; align-items: center; gap: 12px; }
    .app-header-icon {
        background: rgba(255,255,255,0.15);
        border: 1px solid rgba(255,255,255,0.3);
        border-radius: 12px;
        width: 38px; height: 38px;
        display: flex; align-items: center; justify-content: center;
        font-size: 18px;
        flex-shrink: 0;
    }
    .app-header-title { font-size: 13px; font-weight: 700; line-height: 1.1; }
    .app-header-sub { font-size: 10.5px; opacity: 0.8; }
    .app-header-center { text-align: center; flex-grow: 1; }
    .app-header-center h1 { font-size: 21px; font-weight: 800; margin: 0; }
    .app-header-center p { font-size: 11.5px; opacity: 0.85; margin: 2px 0 0 0; }
    .app-header-badge {
        background: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.35);
        border-radius: 999px;
        padding: 5px 12px;
        font-size: 10.5px;
        font-weight: 600;
        white-space: nowrap;
    }

    /* ---------- Cards (pure-HTML cards built in a single st.markdown call) ---------- */
    .card {
        background: white;
        border-radius: 14px;
        padding: 14px 16px;
        border: 1px solid #eef0f4;
        box-shadow: 0 2px 10px rgba(20, 20, 43, 0.04);
        margin-bottom: 12px;
    }

    /* ---------- Cards that must contain native Streamlit widgets ----------
       st.container(border=True, key="xyz") puts the class "st-key-xyz"
       directly on the bordered wrapper element itself (not on a parent
       whose children we then have to select) — so we style that class
       directly. Styling a "> div" child instead (as an earlier version
       of this file did) matched *every* direct child block (each
       markdown call, each column row) independently, which is what
       produced multiple stray boxes stacked on top of each other. */
    div[class*="st-key-input_card"],
    div[class*="st-key-results_card"] {
        background: white !important;
        border-radius: 14px !important;
        border: 1px solid #eef0f4 !important;
        box-shadow: 0 2px 10px rgba(20, 20, 43, 0.04) !important;
        padding: 14px 16px !important;
    }
    div[class*="st-key-confidence_card"] {
        background: #fafafe !important;
        border-radius: 12px !important;
        border: 1px solid #eef0f4 !important;
        padding: 10px 12px !important;
    }

    .card-header {
        display: flex; align-items: center; justify-content: space-between;
        margin-bottom: 2px;
    }
    .card-title-row { display: flex; align-items: center; gap: 7px; }
    .card-icon-badge {
        width: 22px; height: 22px; border-radius: 7px;
        display: flex; align-items: center; justify-content: center;
        font-size: 11px; color: white; flex-shrink: 0;
    }
    .card-title { font-size: 14px; font-weight: 700; color: #1e1b2e; }
    .card-subtitle { font-size: 11px; color: #8a8a99; margin: 1px 0 6px 0; }
    .card-timestamp { font-size: 10.5px; color: #9a9aa8; }

    /* ---------- Mini result tiles ---------- */
    .mini-card {
        background: #fafafe;
        border: 1px solid #eef0f4;
        border-radius: 12px;
        padding: 10px 12px;
    }
    .mini-card-label {
        font-size: 11px; font-weight: 700; color: #55556b;
        display: flex; align-items: center; gap: 5px; margin-bottom: 8px;
    }

    .predicted-box {
        border-radius: 10px;
        padding: 10px 12px;
        color: white;
        display: flex; align-items: center; gap: 10px;
    }
    .predicted-box .icon { font-size: 20px; }
    .predicted-box .label { font-size: 13px; font-weight: 800; }
    .predicted-box .desc { font-size: 10.5px; opacity: 0.9; margin-top: 1px; }

    .adr-box {
        background: #f0fdf4;
        border: 1px solid #d3f5de;
        border-radius: 10px;
        padding: 10px;
        text-align: center;
    }
    .adr-box .check { font-size: 18px; color: #16a34a; }
    .adr-box .term { font-size: 13.5px; font-weight: 800; color: #14532d; margin: 4px 0 1px 0; }
    .adr-box .desc { font-size: 10.5px; color: #4b6f57; }

    .prob-row { display: flex; align-items: center; gap: 6px; margin-bottom: 6px; font-size: 11px; }
    .prob-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
    .prob-label { flex: 1; color: #40405a; }
    .prob-bar-bg { flex: 1.3; background: #eef0f5; border-radius: 6px; height: 7px; overflow: hidden; }
    .prob-bar-fill { height: 100%; border-radius: 6px; }
    .prob-pct { width: 40px; text-align: right; font-weight: 700; color: #2b2b40; }

    .placeholder-box {
        border: 1.5px dashed #dcdcea;
        border-radius: 12px;
        padding: 22px 16px;
        text-align: center;
        color: #9a9aa8;
        font-size: 12.5px;
    }

    /* ---------- Confidence ring (pure CSS, no chart library needed) ---------- */
    .confidence-wrap { text-align: center; }
    .confidence-ring {
        width: 84px; height: 84px; border-radius: 50%;
        margin: 2px auto 4px auto;
        display: flex; align-items: center; justify-content: center;
    }
    .confidence-ring-inner {
        width: 64px; height: 64px; border-radius: 50%;
        background: #fafafe;
        display: flex; flex-direction: column;
        align-items: center; justify-content: center;
    }
    .confidence-ring-inner .pct { font-size: 16px; font-weight: 800; color: #16a34a; line-height: 1; }
    .confidence-label { font-size: 11px; font-weight: 700; color: #16a34a; margin-top: 1px; }
    .confidence-desc { font-size: 10px; color: #8a8a99; margin-top: 2px; padding: 0 4px; }

    /* ---------- Comparison table ---------- */
    .comp-table { width: 100%; border-collapse: collapse; font-size: 12px; }
    .comp-table th {
        text-align: left; color: #8a8a99; font-weight: 600;
        font-size: 10.5px; text-transform: uppercase; letter-spacing: .03em;
        padding: 5px 8px; border-bottom: 1px solid #eef0f4;
    }
    .comp-table td { padding: 7px 8px; border-bottom: 1px solid #f3f3f8; vertical-align: middle; }
    .pill {
        display: inline-block; padding: 2px 9px; border-radius: 999px;
        font-size: 10.5px; font-weight: 600; margin: 1px 3px 1px 0;
    }
    .pill-blue { background: #eaf1ff; color: #2563eb; }
    .pill-gray { background: #f1f1f6; color: #4b5563; }
    .pill-green { background: #eafaf0; color: #16a34a; }
    .match-yes { color: #16a34a; font-weight: 700; }
    .match-no { color: #b5b5c3; }

    .info-box {
        background: #eef4ff;
        border: 1px solid #dbe6ff;
        border-radius: 12px;
        padding: 12px;
        font-size: 12px;
        color: #33415c;
        line-height: 1.5;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #7c3aed, #2563eb);
        color: white; border: none; border-radius: 10px;
        padding: 8px 0; font-weight: 700; font-size: 13px;
        width: 100%;
    }
    div.stButton > button:hover { opacity: 0.92; color: white; }

    /* Compact the native widgets so the input card is short */
    div[data-testid="stSelectbox"] label,
    div[data-testid="stTextArea"] label { font-size: 12px !important; font-weight: 600; }
    div[data-testid="stTextArea"] textarea { font-size: 12.5px; }

    /* Landscape refinements: keep all analytics compact in the right panel. */
    .comparison-landscape {margin-top:6px; margin-bottom:6px; padding:11px 12px;}
    .landscape-table {margin-top:6px; table-layout:fixed;}
    .landscape-table th {padding:6px 7px; font-size:9px;}
    .landscape-table td {padding:7px; font-size:9px;}
    .comparison-note {font-size:9px; color:#8996a9; margin-top:6px;}
    .explanation-landscape {padding:10px 12px; margin-bottom:4px;}
    .landscape-info {padding:9px 10px; font-size:10px; line-height:1.45;}
    .pill {padding:2px 6px; margin:1px 2px 1px 0; font-size:9px;}
    div[data-testid="stHorizontalBlock"] {gap:0.55rem;}
    div[data-testid="stVerticalBlock"] {gap:0.35rem;}


/* Predicted category now sits directly below the Analyze button. */
/* Keep the two main analysis cards visually balanced in landscape mode. */
.side-result-card {
    min-height: 215px;
    height: 215px;
    box-sizing: border-box;
}

.extracted-adr-box {
    min-height: 150px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.right-analysis-header {
    margin-bottom: 8px;
}

.prediction-under-input {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 12px;
    margin-top: 10px;
    box-shadow: 0 3px 12px rgba(0,0,0,.05);
}

/* Keep the right-side result cards compact in landscape view. */
.extracted-full-card {
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# Header
# ============================================================

render_html("""
<div class="app-header">
    <div class="app-header-left">
        <div class="app-header-icon">🛡️</div>
        <div>
            <div class="app-header-title">ADR Insight AI</div>
            <div class="app-header-sub">Healthcare Intelligence</div>
        </div>
    </div>
    <div class="app-header-center">
        <h1>AI ADR Detection from WebMD Patient Reviews</h1>
        <p>Advanced NLP &amp; Deep Learning to identify Adverse Drug Reactions from patient experiences</p>
    </div>
    <div class="app-header-badge">💙 AI Powered • Secure • Reliable</div>
</div>
""")


# ============================================================
# One-time resource loading (cached). Falls back to DEMO_MODE
# if the ML stack or artifact files aren't available.
# ============================================================

DEMO_MODE = False

if ML_IMPORTS_OK:
    @st.cache_resource
    def load_nltk_resources():
        for pkg in ["stopwords", "wordnet", "omw-1.4", "vader_lexicon"]:
            nltk.download(pkg, quiet=True)
        stop_words = set(stopwords.words("english"))
        keep_words = {"no", "not", "nor", "never", "none", "without", "but", "however"}
        stop_words = stop_words - keep_words
        lemmatizer = WordNetLemmatizer()
        sia = SentimentIntensityAnalyzer()
        return stop_words, lemmatizer, sia

    @st.cache_resource
    def build_adr_vocabulary():
        canonical_synonyms = {
            "allergic reaction": ["allergic", "allergy", "allergic reaction"],
            "brain fog": ["brain fog", "mental fog", "foggy thinking"],
            "palpitations": ["heart racing", "rapid heartbeat", "palpitations"],
            "panic attack": ["panic attack", "panic"],
            "confusion": ["confused", "confusion", "disorientation", "disoriented"],
            "memory loss": ["memory loss", "forgetfulness"],
            "nausea": ["nausea", "nauseous", "queasy", "sick stomach"],
            "vomiting": ["vomiting", "throwing up", "threw up", "puking"],
            "diarrhea": ["diarrhea", "loose stools"],
            "constipation": ["constipation", "constipated"],
            "headache": ["headache", "head pain", "migraine"],
            "lightheadedness": ["lightheadedness", "light headedness", "lightheaded", "light headed"],
            "dizziness": ["dizziness", "dizzy"],
            "drowsiness": ["drowsiness", "drowsy", "sleepiness", "sleepy"],
            "insomnia": ["trouble sleeping", "insomnia", "difficulty sleeping",
                         "could not sleep", "cannot sleep"],
            "fatigue": ["tiredness", "fatigue", "tired", "exhausted", "weakness"],
            "dry mouth": ["dry mouth", "mouth dryness"],
            "dry throat": ["dry throat"],
            "dry nose": ["dry nose"],
            "dry eyes": ["dry eyes"],
            "loss of appetite": ["loss of appetite", "decreased appetite", "appetite loss"],
            "weight gain": ["weight gain"],
            "weight loss": ["weight loss"],
            "blurred vision": ["blurred vision", "blurry vision", "vision blurry"],
            "stomach upset": ["upset stomach", "stomach upset", "stomach pain",
                              "abdominal pain", "stomach cramps"],
            "itching": ["itching", "itchy", "pruritus"],
            "rash": ["rash", "skin rash", "hives"],
            "swelling": ["swelling", "edema", "swollen"],
            "gas": ["gas", "bloating", "flatulence"],
            "anxiety": ["anxiety", "anxious", "nervousness", "anxiety reaction", "restlessness"],
            "depression": ["depression", "depressed", "sadness"],
            "cough": ["cough"],
            "fever": ["fever"],
            "shaking": ["shaking", "tremor", "shakiness"],
            "joint pain": ["joint pain"],
            "back pain": ["back pain"],
            "muscle pain": ["muscle pain", "muscle aches", "muscle cramps"],
            "burning sensation": ["burning", "stinging", "burning feeling"],
            "redness": ["redness", "irritation", "skin redness"],
            "runny nose": ["runny nose"],
            "stuffy nose": ["stuffy nose"],
            "sneezing": ["sneezing"],
            "sweating": ["sweating", "increased sweating", "night sweats"],
            "breast tenderness": ["breast tenderness", "breast pain"],
            "sore throat": ["sore throat", "throat irritation"],
            "taste changes": ["taste changes", "bad taste", "metallic taste"],
            "hair loss": ["hair loss"],
            "tingling": ["tingling", "numbness"],
            "hot flashes": ["hot flashes"],
            "chills": ["chills"],
            "bruising": ["bruising"],
            "nosebleeds": ["nosebleeds"],
            "chest pain": ["chest pain", "chest tightness", "pain in chest"],
            "shortness of breath": ["shortness of breath", "difficulty breathing",
                                     "trouble breathing", "cannot breathe"],
            "flushing": ["flushing", "flushed skin", "flushed face"],
            "heartburn": ["heartburn", "acid reflux"],
            "injection site reaction": [
                "injection site", "pain at the injection site", "swelling at the injection site",
                "redness at the injection site", "irritation at the injection site",
                "irritation at the application site", "bruising at the injection site",
                "pain site", "redness site", "swelling site",
            ],
            "mouth sores": ["mouth sores", "canker sores"],
            "dry skin": ["dry skin", "dryness"],
            "acne": ["acne", "pimples"],
            "hoarseness": ["hoarseness", "voice changes"],
            "eye discomfort": ["eye discomfort", "eye irritation", "eye redness", "watery eyes",
                                "redness of the eye", "feeling as if something is in the eye"],
            "swelling of extremities": ["swelling ankles", "swelling feet", "swelling hands",
                                         "swelling of the feet", "swelling of the ankles"],
            "loss of coordination": ["loss of coordination", "unsteadiness"],
            "weight change": ["weight change", "weight changes"],
            "slow heartbeat": ["slow heartbeat", "irregular heartbeat"],
            "increased urination": ["increased urination", "frequent urination"],
            "sexual dysfunction": ["decreased sexual ability", "impotence",
                                    "low libido", "decreased libido"],
            "skin irritation": ["skin irritation"],
        }
        raw_to_canonical = {
            synonym: canonical
            for canonical, synonyms in canonical_synonyms.items()
            for synonym in synonyms
        }
        stemmer = PorterStemmer()

        def stem_phrase(phrase):
            return tuple(stemmer.stem(w) for w in phrase.split())

        stemmed_synonyms = sorted(
            [(stem_phrase(synonym), canonical) for synonym, canonical in raw_to_canonical.items()],
            key=lambda x: len(x[0]),
            reverse=True,
        )
        negation_cues = {"no", "not", "never", "without", "none", "denies", "denied", "cannot"}
        return stemmer, stemmed_synonyms, negation_cues

    @st.cache_resource
    def load_spacy_sentencizer():
        nlp_sent = spacy.blank("en")
        nlp_sent.add_pipe("sentencizer")
        return nlp_sent

    @st.cache_resource
    def load_artifacts():
        transformation = joblib.load("transformation.pkl")
        label_encoder = joblib.load("label_encoder.pkl")
        model = keras.models.load_model("dropout_dnn.keras",compile=False)
        return transformation, label_encoder, model

    @st.cache_data
    def load_data():
        import os
        from pathlib import Path
        from huggingface_hub import hf_hub_download

        csv_path = Path(__file__).resolve().parent / "webmd_final.csv"

        if not csv_path.exists():
            csv_path = hf_hub_download(
                repo_id="sheshmaj/webmed-data",
                filename="webmd_final.csv",
                repo_type="dataset",
                token=os.environ.get("HF_TOKEN")
            )

        df = pd.read_csv(csv_path,usecols=["drug", "official_adrs_str"])
        drug_freq = df["drug"].value_counts()
        df = df.drop_duplicates(ignore_index=True)
        return df, drug_freq

    try:
        stop_words, lemmatizer, sia = load_nltk_resources()
        stemmer, stemmed_synonyms, negation_cues = build_adr_vocabulary()
        nlp_sent = load_spacy_sentencizer()
        transformation, label_encoder, model = load_artifacts()
        df, drug_freq = load_data()
    except Exception:
        DEMO_MODE = True
else:
    DEMO_MODE = True

if DEMO_MODE:
    # Minimal fallback data so the dashboard can still be explored.
    DEMO_DRUGS = ["abraxane vial", "lisinopril", "metformin", "sertraline", "atorvastatin"]
    df = pd.DataFrame({"drug": DEMO_DRUGS})
    drug_freq = pd.Series([120, 340, 500, 210, 410], index=DEMO_DRUGS)
    CATEGORIES = ["No ADR Mention", "Potential ADR Signal", "Known ADR"]


# ============================================================
# Preprocessing helpers (only meaningful when ML stack is loaded)
# ============================================================

def preprocess_nlp(text, stop_words, lemmatizer):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = contractions.fix(text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]
    return " ".join(tokens)


def extract_adrs_spacy_doc(doc, stemmer, stemmed_synonyms, negation_cues, window=4):
    found = set()
    for sent in doc.sents:
        tokens = [t.text.lower() for t in sent]
        word_pairs = [(i, stemmer.stem(t)) for i, t in enumerate(tokens) if t.isalpha()]
        if not word_pairs:
            continue
        original_index, stem_tokens = zip(*word_pairs)
        for stem_sequence, canonical_adr in stemmed_synonyms:
            phrase_len = len(stem_sequence)
            for i in range(len(stem_tokens) - phrase_len + 1):
                if tuple(stem_tokens[i:i + phrase_len]) == stem_sequence:
                    start_index = original_index[i]
                    words_before = tokens[max(0, start_index - window):start_index]
                    negated = any(word in negation_cues for word in words_before)
                    if not negated:
                        found.add(canonical_adr)
    return found


def get_sentiment(text, sia):
    return sia.polarity_scores(str(text))["compound"]


def average_word_length(text):
    words = str(text).split()
    return float(np.mean([len(w) for w in words])) if words else 0.0


def unique_word_ratio(text):
    words = str(text).split()
    return len(set(words)) / max(len(words), 1) if words else 0.0


NEG_WORDS = ["no", "not", "never", "without", "none",
             "don't", "didn't", "doesn't", "can't", "wasn't", "weren't"]


def negation_word_count(text):
    words = str(text).lower().split()
    return sum(word in NEG_WORDS for word in words)


# ============================================================
# Official side-effects reference (used for the comparison table).
# If your webmd_final.csv has a 'side_effects' column, that is used
# instead automatically. Extend/replace this dict with your own data.
# ============================================================

# Read official ADR information directly from the processed WebMD dataset.
# This avoids maintaining a separate hard-coded side-effect dictionary.
def get_official_side_effects(drug_name, dataframe):
    # Select records for the drug chosen in the dashboard.
    drug_rows = dataframe[
        dataframe["drug"].astype(str).str.lower() == str(drug_name).lower()
    ]

    # Collect unique official ADRs from the cleaned project column.
    official = set()
    if "official_adrs_str" in drug_rows.columns:
        for value in drug_rows["official_adrs_str"].dropna():
            for adr in str(value).split(","):
                adr = adr.strip()
                if adr:
                    official.add(adr.title())

    # Return a stable alphabetical list for consistent dashboard display.
    return sorted(official)


CATEGORY_STYLE = {
    "No ADR Mention": {"bg": "linear-gradient(135deg, #2563eb, #1d4ed8)", "icon": "🛡️", "dot": "#2563eb"},
    "Potential ADR Signal": {"bg": "linear-gradient(135deg, #f59e0b, #d97706)", "icon": "⚠️", "dot": "#f59e0b"},
    "Known ADR": {"bg": "linear-gradient(135deg, #16a34a, #15803d)", "icon": "🩺", "dot": "#16a34a"},
}
CATEGORY_DESC = {
    "No ADR Mention": "The review does not mention any adverse drug reactions.",
    "Potential ADR Signal": "The review may describe an emerging or unconfirmed reaction.",
    "Known ADR": "The review describes a reaction already documented for this drug.",
}


# ============================================================
# Layout — input card (left) + results card (right)
#
# Cards that mix raw HTML with native Streamlit widgets (selectbox,
# text_area, button) use st.container(border=True, key=...), styled
# via the "st-key-..." class it puts directly on that wrapper.
# Pure-HTML cards go through render_html(), which dedents the string
# first so Markdown never mistakes an indented <div> for a code block.
# ============================================================

# Fixed defaults for the rating-based features (previously an
# "Optional: Additional Patient Information" expander). Removed from
# the UI per request; the model still receives neutral values so the
# feature vector shape is unchanged.
effectiveness, satisfaction, useful_count = 3, 3, 0

left, right = st.columns([0.36, 0.64], gap="small")

with left:
    with st.container(border=True, key="input_card"):
        render_html("""
            <div class="card-title-row">
                <div class="card-icon-badge" style="background:#7c3aed;">💬</div>
                <div class="card-title">① Enter Patient Review</div>
            </div>
            <div class="card-subtitle">Provide the drug name and patient review to analyze for potential ADRs.</div>
        """)

        drug = st.selectbox("Drug Name", sorted(df["drug"].dropna().unique()))
        review = st.text_area("Patient Review", height=110, placeholder="Type a new patient review...")
        analyze_clicked = st.button("🧬  Analyze for Adverse Drug Reaction (ADR)")

if analyze_clicked:
    if not review.strip():
        st.warning("Please enter a review.")
    else:
        if DEMO_MODE:
            import random
            category = random.choices(CATEGORIES, weights=[0.7, 0.2, 0.1])[0]
            probs = np.random.dirichlet([8, 2, 1] if category == "No ADR Mention"
                                         else ([2, 6, 2] if category == "Potential ADR Signal" else [1, 2, 6]))
            extracted = set()
            for canonical, syns in {"headache": ["headache", "head pain"],
                                     "nausea": ["nausea", "nauseous"],
                                     "fatigue": ["tired", "fatigue"]}.items():
                if any(s in review.lower() for s in syns):
                    extracted.add(canonical)
        else:
            review_nlp = preprocess_nlp(review, stop_words, lemmatizer)
            review_doc = nlp_sent(review_nlp)
            extracted = extract_adrs_spacy_doc(review_doc, stemmer, stemmed_synonyms, negation_cues)

            rating_gap = effectiveness - satisfaction
            low_satisfaction_flag = int(satisfaction <= 2)
            log_useful_count = float(np.log1p(useful_count))
            sentence_count = len(list(nlp_sent(review).sents))
            drug_frequency = int(drug_freq.get(drug, 0))

            sample = pd.DataFrame({
                "review_nlp": [review_nlp],
                "review_length": [len(review.split())],
                "review_char_count": [len(review)],
                "sentence_count": [sentence_count],
                "sentiment_score": [get_sentiment(review, sia)],
                "rating_gap": [rating_gap],
                "low_satisfaction_flag": [low_satisfaction_flag],
                "log_useful_count": [log_useful_count],
                "avg_word_length": [average_word_length(review)],
                "unique_word_ratio": [unique_word_ratio(review)],
                "negation_count": [negation_word_count(review)],
                "drug_frequency": [drug_frequency],
            })

            X = transformation.transform(sample)
            if hasattr(X, "toarray"):
                X = X.toarray()

            prediction = model(X, training=False).numpy()
            pred = np.argmax(prediction, axis=1)[0]
            category = label_encoder.inverse_transform([pred])[0]
            cats = label_encoder.inverse_transform(np.arange(len(prediction[0])))
            probs = prediction[0]
            CATEGORIES_ORDERED = list(cats)

        # Normalize into a consistent dict regardless of mode
        if DEMO_MODE:
            cat_prob = dict(zip(CATEGORIES, probs))
        else:
            cat_prob = dict(zip(CATEGORIES_ORDERED, probs))

        st.session_state["result"] = {
            "drug": drug,
            "category": category,
            "cat_prob": cat_prob,
            "extracted": extracted,
            "timestamp": datetime.now().strftime("%b %d, %Y at %I:%M %p"),
        }

# ============================================================
# Predicted Category — directly under Analyze button
# ============================================================

# Read the latest prediction from session state.
result = st.session_state.get("result")

# Keep only the model's predicted category under the input panel.
with left:
    if result:
        category = result["category"]
        style = CATEGORY_STYLE.get(category, CATEGORY_STYLE["No ADR Mention"])
        desc = CATEGORY_DESC.get(category, "")

        render_html(f"""
            <div class="prediction-under-input">
                <div class="card-header">
                    <div class="card-title-row">
                        <div class="card-icon-badge" style="background:#16a34a;">✅</div>
                        <div class="card-title">Prediction Results</div>
                    </div>
                </div>
                <div class="card-subtitle">AI model prediction for this review.</div>
                <div class="mini-card">
                    <div class="mini-card-label">🏷️ Predicted Category</div>
                    <div class="predicted-box" style="background:{style['bg']};">
                        <div class="icon">{style['icon']}</div>
                        <div>
                            <div class="label">{category}</div>
                            <div class="desc">{desc}</div>
                        </div>
                    </div>
                </div>
            </div>
        """)

# ============================================================
# ② RIGHT SIDE — CONFIDENCE + EXTRACTED ADR SIDE BY SIDE
# ============================================================

# Read the latest prediction so the right-side cards use the same result.
result = st.session_state.get("result")

with right:
    if not result:
        # Before analysis, show one clean placeholder instead of empty result cards.
        render_html(
            '<div class="card"><div class="placeholder-box">Enter a review and click <b>Analyze</b> to see the ADR analysis.</div></div>'
        )
    else:
        # Read the prediction information needed by both cards.
        category = result["category"]
        cat_prob = result["cat_prob"]
        extracted = result["extracted"]
        confidence = max(cat_prob.values()) * 100

        # Convert the confidence score into a simple interpretation.
        conf_label = (
            "High Confidence" if confidence >= 80
            else ("Moderate Confidence" if confidence >= 50 else "Low Confidence")
        )

        # Create two equal columns so confidence and extracted ADR stay side by side.
        confidence_col, extracted_col = st.columns([1, 1], gap="small")

        with confidence_col:
            # Display only the circular confidence visualization; probability bars are intentionally removed.
            render_html(f"""
                <div class="mini-card side-result-card">
                    <div class="mini-card-label">📈 Prediction Confidence</div>
                    <div class="confidence-wrap">
                        <div class="confidence-ring" style="background: conic-gradient(#16a34a {confidence:.1f}%, #e5f7ea 0);">
                            <div class="confidence-ring-inner">
                                <div class="pct">{confidence:.1f}%</div>
                            </div>
                        </div>
                        <div class="confidence-label">{conf_label}</div>
                        <div class="confidence-desc">Confidence of the AI model's predicted category.</div>
                    </div>
                </div>
            """)

        with extracted_col:
            # Build the extracted-ADR content using the reactions found by the NLP pipeline.
            if extracted:
                terms = ", ".join(sorted(t.title() for t in extracted))
                adr_content = f"""
                    <div class="adr-box extracted-adr-box" style="background:#fff7ed; border-color:#fde3c4;">
                        <div class="check" style="color:#d97706;">⚠️</div>
                        <div class="term" style="color:#7c4a03;">{terms}</div>
                        <div class="desc" style="color:#8a6534;">Adverse drug reaction(s) detected in this review.</div>
                    </div>
                """
            else:
                adr_content = """
                    <div class="adr-box extracted-adr-box">
                        <div class="check">✅</div>
                        <div class="term">None</div>
                        <div class="desc">No adverse drug reactions were detected in this review.</div>
                    </div>
                """

            # Dedent nested HTML so Streamlit renders it instead of printing the tags.
            adr_content = textwrap.dedent(adr_content).strip()

            # Display the extracted ADR beside the confidence circle.
            render_html(f"""
                <div class="mini-card side-result-card">
                    <div class="mini-card-label">🔍 Extracted Adverse Drug Reaction(s)</div>
                    {adr_content}
                </div>
            """)


# ============================================================
# ============================================================
# ③ DETECTED ADRs VS OFFICIAL SIDE EFFECTS
# Show this only after a successful prediction.
# ============================================================

if result:
    with right:
        # Use the drug that was actually analyzed.
        active_drug = result["drug"]

        # Retrieve the official side effects stored in the WebMD project dataset.
        official = get_official_side_effects(active_drug, df)

        # Convert extracted ADRs into readable labels.
        detected = (
            sorted(term.title() for term in result["extracted"])
            if result["extracted"]
            else []
        )

        # Compare extracted reactions with the official side-effect list.
        matches = []

        for detected_adr in detected:
            if any(
                detected_adr.lower() == official_adr.lower()
                or detected_adr.lower() in official_adr.lower()
                or official_adr.lower() in detected_adr.lower()
                for official_adr in official
            ):
                matches.append(detected_adr)

        # Create a native Streamlit card so no HTML is printed as text.
        with st.container(border=True):
            # Display a smaller comparison heading so it matches the other dashboard cards.
            st.markdown(
                """
                <div style="
                    font-size:16px;
                    font-weight:700;
                    color:#172033;
                    margin-bottom:8px;
                ">
                    ⚖️ Detected ADRs vs Official Side Effects
                </div>
                """,
                unsafe_allow_html=True
            )

            # Create the four comparison columns.
            c1, c2, c3, c4 = st.columns([1.5, 2.8, 0.8, 1.0], gap="small")

            with c1:
                st.caption("DETECTED ADR(S) FROM REVIEW")

                if detected:
                    for adr in detected:
                        st.markdown(f"`{adr}`")
                else:
                    st.markdown("`None Detected`")

            with c2:
                st.caption(f"OFFICIAL SIDE EFFECTS FOR {active_drug.upper()}")

                if official:
                    # Keep the display compact by showing the first ten official effects.
                    st.markdown(" · ".join(official[:10]))

                    if len(official) > 10:
                        st.caption(f"+{len(official) - 10} more")
                else:
                    st.markdown("No official ADR information available.")

            with c3:
                st.caption("MATCH")

                if detected and matches:
                    st.success(f"✓ {len(matches)}")
                elif detected:
                    st.warning("No")
                else:
                    st.markdown("—")

            with c4:
                st.caption("MATCH TYPE")

                if detected and matches:
                    st.success("Known ADR")
                elif detected:
                    st.warning("Potential")
                else:
                    st.markdown("—")

            st.caption(
                "ⓘ Official side effects are retrieved from the ADR information "
                "stored in the WebMD project dataset."
            )


# ============================================================
# ④ WHAT DOES THIS MEAN?
# Keep this directly under the comparison card.
# ============================================================

if result:
    with right:
        # Start with the AI model's overall category.
        explanation = (
            f"The AI model classified the overall patient review as "
            f"**{result['category']}** for **{result['drug'].title()}**."
        )

        # Explain official matches separately from the AI model prediction.
        if matches:
            explanation += (
                f" The extracted reaction(s) **{', '.join(matches)}** "
                f"match the official side-effect information stored for this drug."
            )

        # Identify extracted reactions that do not match the official list.
        unmatched = [
            adr
            for adr in detected
            if adr not in matches
        ]

        # Explain unmatched ADRs as potential signals.
        if unmatched:
            explanation += (
                f" The reaction(s) **{', '.join(unmatched)}** were detected "
                f"in the review but were not found in the stored official "
                f"side-effect list."
            )

        # Explain when no ADR term was extracted.
        if not detected:
            explanation += (
                " No specific adverse drug reaction was extracted from the review."
            )

        # Use a native Streamlit card to prevent raw HTML from appearing.
        with st.container(border=True):
            # Display a smaller explanation heading for a consistent dashboard design.
            st.markdown(
                """
                <div style="
                    font-size:16px;
                    font-weight:700;
                    color:#172033;
                    margin-bottom:8px;
                ">
                    💡 What does this mean?
                </div>
                """,
                unsafe_allow_html=True
            )
            st.info(explanation)


# ============================================================
# ⑤ DEMO-MODE NOTICE
# ============================================================

# Warn clearly if the trained artifacts are unavailable and simulated output is used.
if DEMO_MODE:
    st.info(
        "Running in **demo mode** — model artifacts (`transformation.pkl`, `label_encoder.pkl`, "
        "`dropout_dnn.keras`, `webmd_final.csv`) or ML packages weren't found, so predictions "
        "shown are simulated. Place the real files in the working directory and install "
        "`tensorflow scikit-learn nltk spacy contractions rapidfuzz` to get live predictions.",
        icon="🧪",
    )
