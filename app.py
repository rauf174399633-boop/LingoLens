"""
LingoLens - app.py
------------------
Streamlit frontend for the LingoLens language detector.

Pages (sidebar):
    Home         - KPI cards, dataset preview, language distribution
    Dataset      - deeper data checks (missing values, duplicates, lengths)
    Models       - 3 supervised models: metrics, bar chart, confusion matrix
    Unsupervised - KMeans clusters vs real languages (purity, ARI, heatmap)
    Live Demo    - type a sentence, detect language with confidence
    About        - project summary and how it works

Run:
    streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"
DATA_CANDIDATES = [
    BASE / "data" / "Language Detection.csv",
    BASE / "data" / "language_detection.csv",
]

NAVY = "#1E3A5F"
ORANGE = "#C85A32"
GREEN = "#2E6F5E"
GRAY = "#64748B"

st.set_page_config(page_title="LingoLens", page_icon="🌐", layout="wide")

st.markdown(
    """
    <style>
    .kpi-card {
        background: #F1F5F9; border: 1px solid #CBD5E1; border-radius: 12px;
        padding: 16px 18px; margin-bottom: 8px;
    }
    .kpi-value { font-size: 30px; font-weight: 700; color: #1E3A5F; }
    .kpi-label { font-size: 13px; color: #64748B; }
    .result-card {
        background: #0F172A; border-radius: 14px; padding: 24px 26px; color: white;
    }
    .result-small { color: #94A3B8; font-size: 14px; }
    .result-lang { font-size: 44px; font-weight: 700; line-height: 1.2; }
    .result-conf { color: #FBBF24; font-size: 20px; font-weight: 600; }
    .result-clues { color: #CBD5E1; font-size: 14px; margin-top: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Loading helpers
# ----------------------------------------------------------------------------
def data_path():
    for p in DATA_CANDIDATES:
        if p.exists():
            return p
    return None


@st.cache_resource
def load_metrics():
    with open(MODEL_DIR / "metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_vectorizer():
    return joblib.load(MODEL_DIR / "vectorizer.joblib")


@st.cache_resource
def load_supervised_models():
    return {
        "Naive Bayes": joblib.load(MODEL_DIR / "naive_bayes.joblib"),
        "Logistic Regression": joblib.load(MODEL_DIR / "logistic_regression.joblib"),
        "Linear SVM": joblib.load(MODEL_DIR / "linear_svm.joblib"),
    }


@st.cache_data
def load_dataset():
    path = data_path()
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    text_col = [c for c in df.columns if c.lower() == "text"][0]
    lang_col = [c for c in df.columns if c.lower() == "language"][0]
    df = df.rename(columns={text_col: "Text", lang_col: "Language"})
    return df


def require_artifacts():
    if not (MODEL_DIR / "metrics.json").exists():
        st.error(
            "Model files not found. Run `python train.py` first "
            "(after placing the CSV in `data/Language Detection.csv`)."
        )
        st.stop()


def kpi(col, value, label):
    col.markdown(
        f'<div class="kpi-card"><div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div></div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Page: Home
# ----------------------------------------------------------------------------
def page_home():
    metrics = load_metrics()
    ds = metrics["dataset"]
    st.title("🌐 LingoLens - Language Detection Dashboard")
    st.caption("Type any sentence and the app tells you which language it is.")

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, f"{ds['n_rows_clean']:,}", "Sentences after cleaning")
    kpi(c2, f"{ds['n_languages']}", "Languages")
    kpi(c3, f"{ds['n_duplicates_removed']:,}", "Duplicate sentences removed")
    kpi(c4, f"{ds['n_rows_clean'] / max(ds['n_languages'], 1):,.0f}", "Average rows / language")

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Dataset preview")
        if data_path():
            df = load_dataset()
            st.dataframe(df.head(10), width="stretch")
        else:
            st.info("Dataset CSV not found in the data/ folder.")
    with right:
        st.subheader("Language distribution")
        counts = pd.Series(ds["language_counts"]).sort_values(ascending=False)
        st.bar_chart(counts)

    st.subheader("What we checked")
    st.markdown(
        "- Rows, columns and dtypes of the CSV\n"
        "- Duplicate sentences removed before splitting\n"
        "- Class distribution across all languages (the dataset is imbalanced)\n"
        "- Average sentence length"
    )


# ----------------------------------------------------------------------------
# Page: Dataset
# ----------------------------------------------------------------------------
def page_dataset():
    st.title("📊 Dataset Exploration")
    if not data_path():
        st.error("Dataset CSV not found. Save it as `data/Language Detection.csv`.")
        st.stop()

    df = load_dataset()
    metrics = load_metrics()
    ds = metrics["dataset"]

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, f"{len(df):,}", "Raw rows")
    kpi(c2, f"{ds['n_rows_clean']:,}", "Clean rows used for training")
    kpi(c3, f"{int(df.isna().sum().sum())}", "Missing cells")
    kpi(c4, f"{int(df.duplicated(subset=['Text']).sum()):,}", "Duplicate texts")

    st.subheader("Class balance")
    counts = df["Language"].value_counts().sort_values(ascending=False)
    st.bar_chart(counts)
    with st.expander("Show exact counts"):
        st.dataframe(counts.rename("rows").to_frame(), width="stretch")

    st.subheader("Sentence length (words)")
    lengths = df["Text"].astype(str).str.split().str.len()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(lengths, bins=30, color=NAVY)
    ax.set_xlabel("Words per sentence")
    ax.set_ylabel("Number of sentences")
    ax.set_title("Sentence length distribution")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    st.pyplot(fig)

    st.subheader("Random samples")
    st.dataframe(df.sample(10, random_state=42), width="stretch")


# ----------------------------------------------------------------------------
# Page: Models
# ----------------------------------------------------------------------------
def page_models():
    metrics = load_metrics()
    labels = metrics["labels"]

    st.title("🤖 Supervised Models")
    st.caption(
        "Features: TF-IDF character n-grams (1-3). "
        "Train/test split is stratified 80/20."
    )

    rows = []
    for name, m in metrics["models"].items():
        rows.append(
            {
                "Model": name,
                "Accuracy": round(m["accuracy"], 4),
                "Precision (macro)": round(m["precision_macro"], 4),
                "Recall (macro)": round(m["recall_macro"], 4),
                "F1 (macro)": round(m["f1_macro"], 4),
            }
        )
    table = pd.DataFrame(rows).sort_values("F1 (macro)", ascending=False)
    st.dataframe(table, width="stretch", hide_index=True)
    st.success(f"Best model (by macro-F1): **{metrics['best_model']}**")

    st.subheader("Visual comparison")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(metrics["models"]))
    names = list(metrics["models"].keys())
    accs = [metrics["models"][n]["accuracy"] for n in names]
    f1s = [metrics["models"][n]["f1_macro"] for n in names]
    ax.bar(x - 0.18, accs, width=0.36, label="Accuracy", color=NAVY)
    ax.bar(x + 0.18, f1s, width=0.36, label="Macro F1", color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy and Macro F1 by model")
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    st.pyplot(fig)

    st.subheader("Confusion matrix")
    chosen = st.selectbox("Choose a model", list(metrics["models"].keys()))
    cm = np.array(metrics["confusion_matrices"][chosen])
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix - {chosen}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader(f"Per-language results - {chosen}")
    per = metrics["models"][chosen]["per_class"]
    per_df = pd.DataFrame(per).T.reset_index().rename(columns={"index": "Language"})
    per_df = per_df.round(3)
    st.dataframe(per_df, width="stretch", hide_index=True)

    st.info(
        "Honest comparison: published work on n-gram language identification "
        "reports high accuracy (commonly above 95% on clean sentence datasets). "
        "Report your numbers next to that range and explain differences by "
        "split, preprocessing and n-gram range instead of claiming to beat it."
    )


# ----------------------------------------------------------------------------
# Page: Unsupervised
# ----------------------------------------------------------------------------
def page_unsupervised():
    metrics = load_metrics()
    labels = metrics["labels"]
    uns = metrics["unsupervised"]
    matrix = np.array(uns["cluster_language_matrix"])
    clusters = list(range(matrix.shape[0]))

    st.title("🧩 Unsupervised Learning - KMeans")
    st.caption(
        "KMeans grouped sentences WITHOUT seeing the language labels. "
        "We then check how well the clusters match the real languages."
    )

    c1, c2, c3 = st.columns(3)
    kpi(c1, f"{uns['purity']:.3f}", "Purity (higher is better)")
    kpi(c2, f"{uns['ari']:.3f}", "Adjusted Rand Index")
    kpi(c3, f"{uns['n_clusters']}", "Clusters (k)")

    st.subheader("Clusters vs real languages")
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(matrix, aspect="auto", cmap="Greens")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(clusters)
    ax.set_yticklabels([f"C{c}" for c in clusters], fontsize=7)
    ax.set_xlabel("True language")
    ax.set_ylabel("KMeans cluster")
    ax.set_title("Cluster vs language count matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Most common character n-grams per cluster")
    terms = uns["top_terms"]
    top_df = pd.DataFrame(
        {f"Cluster {k}": [", ".join(v)] for k, v in terms.items()}
    ).T.rename(columns={0: "Top character n-grams"})
    st.dataframe(top_df, width="stretch")

    st.info(
        "Why is unsupervised weaker than supervised? KMeans never saw the labels, "
        "so it can only group sentences by surface similarity. Similar languages "
        "(for example Spanish, Italian and Portuguese) often land in the same cluster. "
        "This is the key comparison of the project."
    )


# ----------------------------------------------------------------------------
# Page: Live Demo
# ----------------------------------------------------------------------------
def clean_text_live(text: str) -> str:
    import re

    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[0-9]+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def set_sample(text):
    st.session_state["demo_text"] = text


def predict_proba(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[0]
    scores = model.decision_function(X)
    scores = np.atleast_2d(scores)[0]
    e = np.exp(scores - scores.max())
    return e / e.sum()


def page_demo():
    metrics = load_metrics()
    vectorizer = load_vectorizer()
    models = load_supervised_models()

    st.title("✍️ Live Language Detection")
    st.caption("Type a sentence, pick a model, and press Detect Language.")

    if "demo_text" not in st.session_state:
        st.session_state["demo_text"] = ""

    model_name = st.selectbox(
        "Model",
        list(models.keys()),
        index=list(models.keys()).index(metrics["best_model"])
        if metrics["best_model"] in models
        else 0,
    )

    st.text_area(
        "Enter text",
        key="demo_text",
        height=120,
        placeholder="Type or paste any sentence...",
    )

    samples = [
        "Bonjour tout le monde, comment allez-vous?",
        "Guten Morgen, das ist ein gutes Beispiel.",
        "Me gusta mucho la música y el cine.",
        "मुझे यह किताब बहुत पसंद है।",
    ]
    chip_cols = st.columns(len(samples))
    for col, s in zip(chip_cols, samples):
        col.button(
            s[:22] + ("..." if len(s) > 22 else ""),
            on_click=set_sample,
            args=(s,),
            width="stretch",
        )

    if st.button("Detect Language", type="primary"):
        raw = st.session_state["demo_text"].strip()
        cleaned = clean_text_live(raw)
        if not cleaned:
            st.warning("Please type a sentence first.")
            return

        model = models[model_name]
        X = vectorizer.transform([cleaned])
        proba = predict_proba(model, X)
        classes = list(model.classes_)
        best_idx = int(np.argmax(proba))
        lang = classes[best_idx]
        conf = float(proba[best_idx]) * 100

        # top clues: character n-grams present in this text with highest TF-IDF
        row = X.tocoo()
        feature_names = vectorizer.get_feature_names_out()
        pairs = sorted(
            [(feature_names[j], float(v)) for j, v in zip(row.col, row.data)],
            key=lambda t: t[1],
            reverse=True,
        )
        multi = [p[0] for p in pairs if len(p[0].strip()) >= 2][:8]
        clues = multi if multi else [p[0] for p in pairs[:8]]

        # Check if input has enough known language patterns or is an untrained language/name
        known_ratio = len(row.col) / max(len(cleaned), 1)
        is_untrained = (len(row.col) == 0) or (known_ratio < 0.85 and conf < 90.0)

        left, right = st.columns([1, 1])
        with left:
            if is_untrained:
                st.markdown(
                    """
                    <div class="result-card" style="border: 1px solid #F59E0B;">
                        <div class="result-small">Prediction status</div>
                        <div class="result-lang" style="font-size: 34px; color: #FBBF24;">Unknown / Not Trained</div>
                        <div class="result-conf" style="color: #94A3B8;">Language not in trained dataset</div>
                        <div class="result-clues">
                            Sorry, this text does not match any of the 17 languages this model was trained on
                            (for example, it may be a person's name, Roman Urdu, or an unsupported script).
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-small">Predicted language</div>
                        <div class="result-lang">{lang}</div>
                        <div class="result-conf">Confidence: {conf:.1f}%</div>
                        <div class="result-clues">Top clues: {' &nbsp; '.join(
                            f"<code>{c}</code>" for c in clues[:6]
                        )}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        with right:
            st.subheader("Top 5 probabilities")
            order = np.argsort(proba)[::-1][:5]
            top_labels = [classes[i] for i in order][::-1]
            top_probs = [proba[i] * 100 for i in order][::-1]
            colors = [ORANGE if l == lang else NAVY for l in top_labels]
            fig, ax = plt.subplots(figsize=(6, 3.4))
            ax.barh(top_labels, top_probs, color=colors)
            ax.set_xlim(0, 100)
            ax.set_xlabel("Probability (%)")
            ax.set_title(f"Model: {model_name}")
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)


# ----------------------------------------------------------------------------
# Page: About
# ----------------------------------------------------------------------------
def page_about():
    metrics = load_metrics()
    st.title("ℹ️ About LingoLens")
    st.markdown(
        """
        **Problem:** given a short piece of text, automatically identify which
        language it is written in.

        **Pipeline**

        1. Load the CSV (`Text`, `Language`) and clean the text.
        2. Convert text to numbers with TF-IDF over character n-grams (1-3).
        3. Train three supervised models: Naive Bayes, Logistic Regression, Linear SVM.
        4. Group the same sentences with KMeans (unsupervised) and compare
           clusters with the real labels using purity and ARI.
        5. Save the best model and serve it in this Streamlit app.

        **Why character n-grams?** Letter combinations like `tion`, `sch` or `é`
        are different in every language. Character n-grams work for any script
        and any language without needing a word dictionary.

        **Models in one line each**

        - *Naive Bayes:* uses Bayes' theorem to combine word/letter probabilities.
        - *Logistic Regression:* learns a weight for each pattern and outputs probabilities.
        - *Linear SVM:* finds the boundary that best separates the languages.
        - *KMeans:* groups similar sentences without using labels.
        """
    )
    best = metrics["best_model"]
    m = metrics["models"][best]
    st.markdown(
        f"**Current best model:** {best} with accuracy "
        f"{m['accuracy'] * 100:.2f}% and macro-F1 {m['f1_macro'] * 100:.2f}% "
        f"on {metrics['split']['n_test']} test sentences."
    )
    st.markdown("**Limitations:** very short texts (1-2 words) and similar languages "
                "(Spanish / Italian / Portuguese) are harder to separate.")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
PAGES = {
    "Home": page_home,
    "Dataset": page_dataset,
    "Models": page_models,
    "Unsupervised": page_unsupervised,
    "Live Demo": page_demo,
    "About": page_about,
}


def main():
    if not data_path():
        st.error(
            "Dataset not found. Save the Kaggle CSV as "
            "`data/Language Detection.csv` (columns: Text, Language)."
        )
        st.stop()
    require_artifacts()

    with st.sidebar:
        st.markdown("## 🌐 LingoLens")
        st.caption("language detector")
        choice = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
        st.divider()
        st.caption("17 languages · classical NLP")

    PAGES[choice]()


if __name__ == "__main__":
    main()
