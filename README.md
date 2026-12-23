<div align="center">

# Urdu Voice-Based Symptom Classification and Retrieval

**Speak your symptoms in Urdu. Get three possible conditions with health information.**


[![Model](https://img.shields.io/badge/Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Tahir64506/biobert-urdu-symptoms)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tahir64506/urdu-voice-symptom-classifier/blob/main/10_demo/step12_demo.ipynb)

</div>

> ⚠️ **This is not a medical diagnosis. Please see a doctor.**

## 🔄 How it works

```mermaid
flowchart LR
    A[🎙️ Urdu speech] --> B[Whisper<br>speech to text]
    B --> C[NLLB-200<br>Urdu to English]
    C --> D[BioBERT<br>18 conditions]
    D --> E[MiniLM<br>retrieval]
    E --> F[📋 Urdu reply]
```

| Stage | Model |
|---|---|
| Speech to text | Whisper large-v3-turbo |
| Translation | NLLB-200 distilled 1.3B |
| Classification | BioBERT, fine-tuned |
| Retrieval | all-MiniLM-L6-v2 |
| Interface | Gradio |

## 🖥️ Demo

![Demo app showing transcript, translation, predicted condition and Urdu reply](results/figures/demo.png)

*Example with a computer generated test clip. The prediction is correct, but the translation has visible errors.*

**Run it yourself:**
1. Click **Open in Colab** at the top.
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all**.
4. After a few minutes, open the temporary `gradio.live` link in the last cell.
5. Record your symptoms in Urdu or click an example clip.

## 📊 Results

### Classifiers
DDXPlus test split, 8,163 sentences.

| Model | Accuracy % | Macro-F1 % | Top-3 % |
|---|---|---|---|
| Naive Bayes | 92.72 | 92.91 | 98.80 |
| Linear SVM | 93.51 | 93.69 | 99.14 |
| Logistic Regression | 93.83 | 94.00 | 99.24 |
| **BioBERT** | **94.39** | **94.54** | **99.29** |

### Full system
The same 150 sentences with different inputs.

| Input | Top-1 % | Top-3 % |
|---|---|---|
| Typed English | 97.33 | 99.33 |
| Correct Urdu text | 74.67 | 92.67 |
| **Urdu audio** | **62.00** | **82.67** |

<p align="center">
  <img src="results/figures/5_end_to_end.png" width="49%" alt="End-to-end accuracy">
  <img src="results/figures/6_errors_by_stage.png" width="49%" alt="Audio errors by stage">
</p>

Of the 57 audio errors, 27 come from translation, 27 from speech and only 3 from the classifier.

<details>
<summary><b>More charts</b></summary>
<br>

![Speech to text error rates](results/figures/3_speech.png)
![Retrieval comparison](results/figures/4_retrieval.png)
![Accuracy by condition](results/figures/7_by_condition.png)
![Full pipeline confusion matrix](results/figures/8_confusion_pipeline.png)

</details>

## 📁 Project structure

| Folder | Contents |
|---|---|
| `1_data` | DDXPlus patients turned into sentences |
| `2_baselines` | Naive Bayes, SVM, Logistic Regression |
| `3_classifier` | BioBERT training |
| `4_speech` | Whisper comparison |
| `5_translation` | Marian and NLLB comparison |
| `6_test_set` | Urdu test sentences and audio |
| `7_retrieval` | Knowledge base and retrieval |
| `8_pipeline` | Full system run |
| `9_evaluation` | Tables and charts |
| `10_demo` | Gradio app |
| `results` | Saved outputs and figures |

## ▶️ Run the steps yourself

Open a notebook in Colab (**File > Open notebook > GitHub**, then paste this repo's link). Each one runs on its own.

| Step | What to run | GPU |
|---|---|---|
| BioBERT training | `3_classifier/step5_biobert.ipynb` | T4 |
| Speech to text | `4_speech/step6_whisper.ipynb` | T4 |
| Translation | `5_translation/step7_translation.ipynb` | T4 recommended |
| Urdu test set | `6_test_set/step8_urdu_test_set.ipynb` | T4 |
| Retrieval | `7_retrieval/step9_retrieval.ipynb` | Not needed |
| Full pipeline | `8_pipeline/step10_pipeline_v2.ipynb` | T4 |

Google Drive is optional. In `step5_biobert.ipynb` and `step10_pipeline_v2.ipynb`, set `SAVE_TO_DRIVE = True` to keep files in your own Drive.

For the baselines, unzip `1_data/ddxplus_sentences_hard.zip` into a folder, then run:

```bash
pip install -r requirements.txt
python 2_baselines/baselines.py --data <that folder>
```

## 🔁 Rebuild the evaluation

```bash
pip install numpy pandas matplotlib scikit-learn
python 9_evaluation/evaluate.py
```

## ⚠️ Limitations
- The training data is synthetic and templated.
- The test Urdu was written with an AI assistant and the audio is computer generated.
- The spelling and punctuation fixes were made after looking at the test clips, so the audio score is optimistic.
- Only 18 conditions are covered. Anything else is still forced into one of them.

## 🙏 Credits
- [DDXPlus dataset](https://figshare.com/articles/dataset/DDXPlus_Dataset/20043374), CC BY 4.0
- Health information passages based on NHS pages (source links are in the knowledge base)

---
<div align="center">Tahir Ali, Iqra University</div>
