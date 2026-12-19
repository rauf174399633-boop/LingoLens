"""
LingoLens - train.py
--------------------
Trains 3 supervised models + 1 unsupervised model on the Language Detection
dataset (CSV with two columns: Text, Language).

Supervised (TF-IDF character n-grams 1-3):
    1. Multinomial Naive Bayes
    2. Logistic Regression
    3. Linear SVM (calibrated so we get probabilities)

Unsupervised:
    KMeans (k = number of languages) on the same TF-IDF features.
    We then check how well the clusters match the real language labels
    using Purity and Adjusted Rand Index (ARI).

Usage:
    python train.py
    python train.py --data "data/Language Detection.csv" --out model
"""

import argparse
import json
import re
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
NAVY = "#1E3A5F"
ORANGE = "#C85A32"
GREEN = "#2E6F5E"


# ----------------------------------------------------------------------------
# 1. Text cleaning
# ----------------------------------------------------------------------------
def clean_text(text) -> str:
    """Lowercase, remove URLs, numbers and punctuation. Keeps unicode letters."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[0-9]+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ----------------------------------------------------------------------------
# 2. Data loading
# ----------------------------------------------------------------------------
def find_column(df, wanted):
    for col in df.columns:
        if col.strip().lower() == wanted:
            return col
    raise ValueError(
        f"Column '{wanted}' not found. Columns in CSV: {list(df.columns)}"
    )


def load_data(csv_path: Path):
    df = pd.read_csv(csv_path)
    text_col = find_column(df, "text")
    lang_col = find_column(df, "language")

    df = df[[text_col, lang_col]].copy()
    df.columns = ["Text", "Language"]

    n_rows_raw = len(df)
    n_missing = int(df.isna().sum().sum())
    df = df.dropna().copy()

    df["Text"] = df["Text"].astype(str).str.strip()
    df["Language"] = df["Language"].astype(str).str.strip()
    df = df[df["Text"].str.len() > 0].copy()

    before = len(df)
    df = df.drop_duplicates(subset=["Text"]).reset_index(drop=True)
    n_duplicates = before - len(df)

    df["CleanText"] = df["Text"].map(clean_text)
    df = df[df["CleanText"].str.len() > 0].reset_index(drop=True)

    info = {
        "n_rows_raw": n_rows_raw,
        "n_rows_clean": int(len(df)),
        "n_missing_removed": n_missing,
        "n_duplicates_removed": int(n_duplicates),
        "n_languages": int(df["Language"].nunique()),
        "language_counts": {
            k: int(v) for k, v in df["Language"].value_counts().sort_index().items()
        },
    }
    return df, info


# ----------------------------------------------------------------------------
# 3. Unsupervised helpers
# ----------------------------------------------------------------------------
def cluster_purity(y_true, cluster_ids) -> float:
    """Purity = (sum over clusters of the majority true label) / total samples."""
    correct = 0
    for k in np.unique(cluster_ids):
        mask = cluster_ids == k
        correct += pd.Series(y_true[mask]).value_counts().max()
    return float(correct / len(y_true))


def top_terms_per_cluster(kmeans, feature_names, n_terms=8):
    result = {}
    for k, centroid in enumerate(kmeans.cluster_centers_):
        order = np.argsort(centroid)[::-1][:n_terms]
        result[str(k)] = [str(feature_names[i]) for i in order]
    return result


# ----------------------------------------------------------------------------
# 4. Plots (saved for the report)
# ----------------------------------------------------------------------------
def save_bar_plot(metrics, out_path):
    names = list(metrics.keys())
    accs = [metrics[m]["accuracy"] for m in names]
    f1s = [metrics[m]["f1_macro"] for m in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.18, accs, width=0.36, label="Accuracy", color=NAVY)
    ax.bar(x + 0.18, f1s, width=0.36, label="Macro F1", color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title("Supervised model comparison")
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def save_confusion_plot(cm, labels, model_name, out_path):
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix - {model_name}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def save_cluster_heatmap(matrix, clusters, languages, out_path):
    fig, ax = plt.subplots(figsize=(11, 8))
    im = ax.imshow(matrix, aspect="auto", cmap="Greens")
    ax.set_xticks(range(len(languages)))
    ax.set_xticklabels(languages, rotation=90, fontsize=7)
    ax.set_yticks(range(len(clusters)))
    ax.set_yticklabels([f"C{c}" for c in clusters], fontsize=7)
    ax.set_xlabel("True language")
    ax.set_ylabel("KMeans cluster")
    ax.set_title("Unsupervised clusters vs real languages")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train LingoLens models")
    parser.add_argument(
        "--data",
        default=str(Path(__file__).parent / "data" / "Language Detection.csv"),
        help="Path to the CSV file (columns: Text, Language)",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).parent / "model"),
        help="Folder where models, metrics and plots are saved",
    )
    parser.add_argument("--max-features", type=int, default=100000)
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Use plain LinearSVC instead of calibrated (faster, no probabilities)",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise SystemExit(
            f"Dataset not found at: {data_path}\n"
            "Download the Kaggle 'Language Detection' CSV (columns: Text, Language)\n"
            "and save it as  data/Language Detection.csv  (or pass --data path)."
        )

    print(f"Loading dataset: {data_path}")
    df, info = load_data(data_path)
    print(
        f"Rows after cleaning: {info['n_rows_clean']} | "
        f"Languages: {info['n_languages']} | "
        f"Duplicates removed: {info['n_duplicates_removed']}"
    )

    X_text = np.asarray(df["Text"].astype(str), dtype=object)
    X_clean = np.asarray(df["CleanText"].astype(str), dtype=object)
    y = np.asarray(df["Language"].astype(str), dtype=object)

    # ---- Train / test split (stratified so every language is in both parts) ----
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_clean, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # ---- Features: TF-IDF over character n-grams (1-3) ----
    print("Fitting TF-IDF (character n-grams 1-3)...")
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        min_df=2,
        sublinear_tf=True,
        max_features=args.max_features,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    print("TF-IDF shape:", X_train.shape)

    # ---- 3 supervised models ----
    if args.no_calibrate:
        svm_model = LinearSVC()
    else:
        svm_model = CalibratedClassifierCV(LinearSVC(), cv=3)

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM": svm_model,
    }

    labels = sorted(df["Language"].unique().tolist())
    metrics = {}
    confusion_matrices = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        report = classification_report(
            y_test, y_pred, labels=labels, output_dict=True, zero_division=0
        )

        metrics[name] = {
            "accuracy": float(acc),
            "precision_macro": float(prec),
            "recall_macro": float(rec),
            "f1_macro": float(f1),
            "per_class": {
                lang: {
                    "precision": float(report[lang]["precision"]),
                    "recall": float(report[lang]["recall"]),
                    "f1": float(report[lang]["f1-score"]),
                    "support": int(report[lang]["support"]),
                }
                for lang in labels
            },
        }
        confusion_matrices[name] = cm.tolist()

        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, out_dir / f"{safe_name}.joblib")
        print(f"  {name}: accuracy={acc:.4f}  macro-F1={f1:.4f}")

    # ---- Best model ----
    best_name = max(metrics, key=lambda m: metrics[m]["f1_macro"])
    best_safe = best_name.lower().replace(" ", "_")
    joblib.dump(models[best_name], out_dir / "best_model.joblib")
    joblib.dump(vectorizer, out_dir / "vectorizer.joblib")
    print(f"Best model (by macro-F1): {best_name}")

    # ---- Unsupervised: KMeans on all cleaned sentences ----
    print("Running unsupervised KMeans...")
    X_all = vectorizer.transform(X_clean)
    n_clusters = min(info["n_languages"], X_all.shape[0])
    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    clusters = kmeans.fit_predict(X_all)

    purity = cluster_purity(y, clusters)
    ari = float(adjusted_rand_score(y, clusters))
    print(f"  KMeans purity={purity:.4f}  ARI={ari:.4f}")

    # cluster vs language count matrix
    ct = pd.crosstab(pd.Series(clusters, name="cluster"), pd.Series(y, name="language"))
    ct = ct.reindex(index=range(n_clusters), columns=labels, fill_value=0)
    cluster_matrix = ct.values.tolist()

    feature_names = vectorizer.get_feature_names_out()
    top_terms = top_terms_per_cluster(kmeans, feature_names, n_terms=8)

    joblib.dump(kmeans, out_dir / "kmeans.joblib")

    # ---- Save metrics.json ----
    full_metrics = {
        "dataset": info,
        "split": {
            "n_train": int(len(X_train_text)),
            "n_test": int(len(X_test_text)),
        },
        "vectorizer": {
            "analyzer": "char",
            "ngram_range": "(1, 3)",
            "max_features": int(args.max_features),
            "vocab_size": int(len(vectorizer.vocabulary_)),
        },
        "labels": labels,
        "models": metrics,
        "best_model": best_name,
        "confusion_matrices": confusion_matrices,
        "unsupervised": {
            "algorithm": "KMeans",
            "n_clusters": int(n_clusters),
            "purity": purity,
            "ari": ari,
            "cluster_language_matrix": cluster_matrix,
            "top_terms": top_terms,
        },
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2, ensure_ascii=False)

    # ---- Plots for the report ----
    save_bar_plot(metrics, plots_dir / "model_comparison.png")
    save_confusion_plot(
        np.array(confusion_matrices[best_name]),
        labels,
        best_name,
        plots_dir / "confusion_matrix.png",
    )
    save_cluster_heatmap(
        np.array(cluster_matrix),
        list(range(n_clusters)),
        labels,
        plots_dir / "cluster_heatmap.png",
    )

    print("Done. Saved to:", out_dir)
    print("  models    : *.joblib, best_model.joblib, vectorizer.joblib, kmeans.joblib")
    print("  metrics   : metrics.json")
    print("  plots     : plots/model_comparison.png, confusion_matrix.png, cluster_heatmap.png")


if __name__ == "__main__":
    main()
