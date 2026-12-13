"""Step 4: TF-IDF baselines (Naive Bayes, SVM, Logistic Regression).

Run:  python baselines.py --data <folder with train/validation/test.csv>
Needs: pandas scikit-learn nltk matplotlib
"""
import argparse, re
from functools import lru_cache
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk, pandas as pd
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, top_k_accuracy_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=None)
def lemma(word):
    return lemmatizer.lemmatize(lemmatizer.lemmatize(word, "v"), "n")


def clean(text):
    # no stop word removal, so "no", "not" and "cannot" are kept
    return " ".join(lemma(w) for w in re.findall(r"[a-z]+|\d+", text.lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        lemma("tests")
    except LookupError:
        nltk.download("wordnet")

    d = {n: pd.read_csv(data / f"{n}.csv") for n in ("train", "validation", "test")}
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    X = {"train": vec.fit_transform(d["train"].text.map(clean))}
    for n in ("validation", "test"):
        X[n] = vec.transform(d[n].text.map(clean))
    y = {n: d[n].label for n in d}

    models = {
        "Naive Bayes": [MultinomialNB(alpha=a) for a in (0.1, 1.0)],
        "Linear SVM": [LinearSVC(C=c) for c in (0.1, 1.0)],
        "Logistic Regression": [LogisticRegression(C=c, max_iter=2000) for c in (1.0, 10.0)],
    }
    rows = []
    for name, options in models.items():
        # pick the setting on the validation split, report on the test split
        fitted = [m.fit(X["train"], y["train"]) for m in options]
        best = max(fitted, key=lambda m: f1_score(y["validation"], m.predict(X["validation"]), average="macro"))
        pred = best.predict(X["test"])
        scores = best.predict_proba(X["test"]) if hasattr(best, "predict_proba") else best.decision_function(X["test"])
        setting = f"alpha={best.alpha}" if name == "Naive Bayes" else f"C={best.C}"
        rows.append({"model": name, "setting": setting,
                     "train_accuracy": accuracy_score(y["train"], best.predict(X["train"])),
                     "accuracy": accuracy_score(y["test"], pred),
                     "macro_f1": f1_score(y["test"], pred, average="macro"),
                     "top3_accuracy": top_k_accuracy_score(y["test"], scores, k=3, labels=best.classes_)})
        slug = name.lower().replace(" ", "_")
        (out / f"report_{slug}.txt").write_text(classification_report(y["test"], pred, digits=4))
        fig, ax = plt.subplots(figsize=(11, 10))
        ConfusionMatrixDisplay.from_predictions(y["test"], pred, ax=ax, xticks_rotation=90,
                                                cmap="Blues", colorbar=False)
        ax.set_title(f"Confusion matrix: {name} (test set)")
        for t in ax.texts:
            t.set_fontsize(7)
        fig.tight_layout()
        fig.savefig(out / f"cm_{slug}.png", dpi=150)
        plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(out / "baseline_metrics.csv", index=False)
    print(table.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
