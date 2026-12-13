import os, io, zipfile, shutil
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import f1_score, confusion_matrix

# Run from any folder: python evaluate.py
# The result zips are read from ../results (or from this file's own folder), and output is saved there.
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE if os.path.exists(os.path.join(HERE, "step5_results.zip")) else os.path.join(HERE, "..", "results"))
z5, z6, z9, z10, z11 = [zipfile.ZipFile(n) for n in ("step5_results.zip", "step6_results.zip",
    "step9_results.zip", "step10_results.zip", "step10_v2_results.zip")]
read = lambda z, n: pd.read_csv(io.BytesIO(z.read(n)))
OUT = "evaluation"; shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT + "/figures"); os.makedirs(OUT + "/tables")

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": "white"})

def bars(name, title, groups, series, fmt="{:.1f}", top=None, ylabel="%"):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(groups)); w = 0.36 if len(series) == 2 else 0.5
    for k, ((label, vals), color) in enumerate(zip(series.items(), [BLUE, ORANGE])):
        pos = x + (k - (len(series) - 1) / 2) * (w + 0.02)
        ax.bar(pos, vals, w, color=color, label=label)
        for p, v in zip(pos, vals):
            ax.annotate(fmt.format(v), (p, v), xytext=(0, 3), textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, groups); ax.set_ylabel(ylabel); ax.set_ylim(0, top or max(map(max, series.values())) * 1.15)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontsize=12, pad=30 if len(series) > 1 else 12)
    if len(series) > 1:
        ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout(); fig.savefig(f"{OUT}/figures/{name}.png", dpi=200); plt.close(fig)

def save(name, df):
    df.to_csv(f"{OUT}/tables/{name}.csv", index=False)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in df.astype(object).values)

# 1 classifiers
m = read(z5, "model_comparison.csv")
t1 = m.copy(); t1[t1.columns[1:]] = (t1[t1.columns[1:]] * 100).round(2)
t1.columns = ["Model", "Train accuracy %", "Test accuracy %", "Test macro-F1 %", "Test top-3 %"]
bars("1_classifiers", "Classifiers on the DDXPlus test split (8,163 sentences)",
     ["Naive Bayes", "Linear SVM", "Logistic\nRegression", "BioBERT"],
     {"Accuracy": t1["Test accuracy %"].tolist(), "Macro-F1": t1["Test macro-F1 %"].tolist()}, top=108)
pred = read(z5, "test_predictions.csv")
conf = (pred[pred.label != pred.predicted].groupby(["label", "predicted"]).size()
        .sort_values(ascending=False).head(6).reset_index(name="count"))
conf.columns = ["True condition", "Predicted as", "Sentences"]
open(f"{OUT}/figures/2_confusion_biobert.png", "wb").write(z5.read("cm_biobert.png"))

# 2 speech
w = read(z6, "wer.csv"); w.columns = ["Model", "Clips", "WER %", "CER %"]
bars("3_speech", "Speech to text on FLEURS Urdu (299 clips, lower is better)",
     ["Whisper large-v3-turbo", "Urdu fine-tuned"], {"WER": w["WER %"].tolist(), "CER": w["CER %"].tolist()})

# 3 translation (manual check of 12 Urdu symptom sentences)
tr = pd.DataFrame({"Model": ["Marian opus-mt-ur-en", "NLLB-200 600M", "NLLB-200 1.3B"],
                   "Sentences with symptoms kept (of 12)": [4, 8, 11]})

# 4 retrieval
r = read(z9, "retrieval_scores.csv")
r["method"] = ["TF-IDF", "Sentence embeddings"]
r.columns = ["Method", "Precision@1", "Precision@3", "Correct in top 3", "MRR"]
bars("4_retrieval", "Retrieval on 36 test queries", list(r.columns[1:]),
     {a: r.iloc[i, 1:].astype(float).tolist() for i, a in enumerate(r.Method)}, fmt="{:.2f}", top=1.12, ylabel="score")

# 5 end to end
v1 = read(z10, "pipeline_log.csv")
v2 = read(z11, "pipeline_log.csv")
rows = []
for name, d, way in [("Typed English", v2, "typed"), ("Correct Urdu text", v2, "text"),
                     ("Urdu audio, first run", v1, "audio"), ("Urdu audio, fixed", v2, "audio")]:
    one = d[f"{way}_top1"] == d.label
    three = one | (d[f"{way}_top2"] == d.label) | (d[f"{way}_top3"] == d.label)
    rows.append([name, round(100 * one.mean(), 2), round(100 * f1_score(d.label, d[f"{way}_top1"], average="macro"), 2),
                 round(100 * three.mean(), 2)])
e = pd.DataFrame(rows, columns=["Input", "Top-1 %", "Macro-F1 %", "Top-3 %"])
bars("5_end_to_end", "End-to-end accuracy on the 150 test sentences",
     ["Typed\nEnglish", "Correct\nUrdu text", "Urdu audio,\nfirst run", "Urdu audio,\nfixed"],
     {"Top-1": e["Top-1 %"].tolist(), "Top-3": e["Top-3 %"].tolist()}, top=112)

# 6 which stage fails (audio, fixed)
ok_t, ok_x, ok_a = [v2[f"{k}_top1"] == v2.label for k in ("typed", "text", "audio")]
stage = pd.DataFrame({"Stage": ["Classifier (wrong even on typed English)", "Translation (wrong on correct Urdu text)",
                                "Speech (right on text, wrong on audio)"],
                      "Errors": [int((~ok_a & ~ok_t).sum()), int((~ok_a & ok_t & ~ok_x).sum()),
                                 int((~ok_a & ok_t & ok_x).sum())]})
assert stage.Errors.sum() == (~ok_a).sum()
bars("6_errors_by_stage", f"Where the {(~ok_a).sum()} audio errors come from",
     ["Classifier", "Translation", "Speech"], {"Errors": stage.Errors.tolist()}, fmt="{:.0f}", ylabel="clips")

# 7 per condition and confusion matrix
per = v2.assign(text=ok_x, audio=ok_a).groupby("label").agg(n=("id", "size"), text=("text", "sum"), audio=("audio", "sum"))
per = per.sort_values("audio", ascending=False)
short = {"Acute COPD exacerbation / infection": "COPD flare-up", "Bronchospasm / acute asthma exacerbation": "Asthma attack"}
fig, ax = plt.subplots(figsize=(7.5, 8)); y = np.arange(len(per))
for k, (col, lab, c) in enumerate([("text", "Correct Urdu text", BLUE), ("audio", "Urdu audio", ORANGE)]):
    ax.barh(y + (k - 0.5) * 0.4, 100 * per[col] / per.n, 0.38, color=c, label=lab)
ax.set_yticks(y, [short.get(i, i) for i in per.index]); ax.set_xlabel("top-1 accuracy % (8 or 9 sentences each)")
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0); ax.set_xlim(0, 100)
ax.set_title("Accuracy by condition", loc="left", fontsize=12, pad=28)
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.tight_layout(); fig.savefig(OUT + "/figures/7_by_condition.png", dpi=200); plt.close(fig)
pc = per.reset_index(); pc.columns = ["Condition", "Sentences", "Correct from text", "Correct from audio"]

labels = sorted(v2.label.unique()); names = [short.get(i, i) for i in labels]
cm = confusion_matrix(v2.label, v2.audio_top1, labels=labels)
fig, ax = plt.subplots(figsize=(9, 8.6))
ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", "#86b6ef", "#2a78d6", "#0d366b"]))
for i, j in zip(*np.nonzero(cm)):
    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else INK)
ax.set_xticks(range(18), names, rotation=90); ax.set_yticks(range(18), names); ax.tick_params(length=0)
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix: full pipeline from audio", loc="left")
fig.tight_layout(); fig.savefig(OUT + "/figures/8_confusion_pipeline.png", dpi=200); plt.close(fig)

# failure examples
bad = v2[ok_x & ~ok_a].head(3)
examples = "".join(f"- True: {x.label}. Predicted: {x.audio_top1}.\n  - From correct text: {x.en_from_text}\n  - From audio: {x.en_from_audio}\n"
                   for x in bad.itertuples())
right_conf, wrong_conf = v2[ok_a].audio_conf1.mean(), v2[~ok_a].audio_conf1.mean()

md = f"""# Evaluation

## 1. Classifier (DDXPlus test split, 8,163 sentences)
{save("classifiers", t1)}
Most frequent BioBERT confusions:

{save("biobert_confusions", conf)}
## 2. Speech to text (FLEURS Urdu test split)
{save("speech", w)}
Word error rate on the 150 synthetic test clips: 10.11%.

## 3. Translation, Urdu to English (manual check, 12 sentences)
{save("translation", tr)}
NLLB 1.3B read دست (diarrhea) as "hand"; اسہال was translated correctly. BLEU and chrF were not measured.

## 4. Retrieval (36 queries, 54 passages)
{save("retrieval", r.round(3))}
The queries and their correct conditions were written by the AI assistant.

## 5. End to end (150 sentences)
{save("end_to_end", e)}
The first audio run had no sentence splitting because Whisper returned no punctuation. The fixed run adds full stops and spelling corrections. These rules were written after looking at the same 150 clips, so the fixed score is optimistic. Compared with the first run, the fix corrected 24 clips and broke 18.

## 6. Which stage fails (audio, fixed run)
{save("errors_by_stage", stage)}
## 7. By condition
{save("by_condition", pc)}
## 8. Responsible NLP
Examples where correct text works and audio fails:

{examples}
Mean confidence of the top prediction was {right_conf:.0%} when right and {wrong_conf:.0%} when wrong, so a wrong answer can still look confident.

Limits of the data:
- DDXPlus patients are synthetic and the sentences are templated, so real speech would be harder.
- Only 18 conditions are covered. Anything else is still forced into one of them.
- The test audio is computer generated and clean, with no accents or noise.
- Each condition has only 8 or 9 end-to-end test sentences.
- Translation was checked by hand on only 12 sentences.
- The output is not a medical diagnosis.
"""
open(OUT + "/evaluation.md", "w", encoding="utf-8").write(md)
shutil.make_archive("step11_evaluation", "zip", OUT)
print(e.to_string(index=False)); print(stage.to_string(index=False)); print(conf.head(3).to_string(index=False))
print(round(right_conf, 3), round(wrong_conf, 3))
