# Urdu Voice-Based Symptom Classification and Retrieval

Speak your symptoms in Urdu and get three possible conditions, with related health information.

**This is not a medical diagnosis. Please see a doctor.**

## Pipeline
Urdu speech → Whisper large-v3-turbo → NLLB-200 1.3B (Urdu to English) → BioBERT (18 conditions) → MiniLM retrieval → Urdu reply

Model: https://huggingface.co/Tahir64506/biobert-urdu-symptoms

## Results
Classifier on the DDXPlus test split (8,163 sentences):

| Model | Accuracy % | Macro-F1 % | Top-3 % |
|---|---|---|---|
| Naive Bayes | 92.72 | 92.91 | 98.80 |
| Linear SVM | 93.51 | 93.69 | 99.14 |
| Logistic Regression | 93.83 | 94.00 | 99.24 |
| BioBERT | 94.39 | 94.54 | 99.29 |

Full system on 150 test sentences:

| Input | Top-1 % | Top-3 % |
|---|---|---|
| Typed English | 97.33 | 99.33 |
| Correct Urdu text | 74.67 | 92.67 |
| Urdu audio | 62.00 | 82.67 |

![End-to-end accuracy](results/figures/5_end_to_end.png)

## Run the demo
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tahir64506/urdu-voice-symptom-classifier/blob/main/10_demo/step12_demo.ipynb)

Click the button, choose **Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**. After a few minutes a temporary `gradio.live` link appears in the last cell. Open it, then record your symptoms in Urdu or click an example clip.

## Rebuild the evaluation
    pip install numpy pandas matplotlib scikit-learn
    python 9_evaluation/evaluate.py

Folders 1 to 10 are in the order the project runs. Some notebooks save files to Google Drive; change the folder paths to your own.

## Limitations
- The training data is synthetic and templated.
- The test Urdu was written with an AI assistant and the audio is computer generated.
- The spelling and punctuation fixes were made after looking at the test clips, so the audio score is optimistic.
- Only 18 conditions are covered. Anything else is still forced into one of them.

## Credits
- [DDXPlus dataset](https://figshare.com/articles/dataset/DDXPlus_Dataset/20043374), CC BY 4.0
- Health information passages based on NHS pages (source links are in the knowledge base)

Tahir Ali, Iqra University
