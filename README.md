# Toxic-Comment-Classification

Multi-label toxic comment detection for content moderation, built for the **CIS313L Artificial Intelligence Lab Project (Fall 2026)** at Daffodil International University.

**Student:** Salman Mahmud | **ID:** 242-16-073 | **Batch:** 20-B
**Live app:** [your Streamlit URL]
**Notebook:** [your Kaggle notebook link]
**Dataset:** [your Kaggle dataset link]

## What it does

Type any English comment and the app predicts which of six toxicity labels apply:
`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`.

It also shows the probability for each label and a recommended moderation action:

| Result | Action |
|---|---|
| Threat detected | 🚨 Escalate (Safety Team) |
| Severe toxic or identity hate | ⛔ Auto-hide and flag |
| Any other toxicity | ⚠️ Soft-hide and warn |
| Clean | ✅ Approve |

## How it works

1. Clean the text (lowercase, remove HTML tags and URLs, collapse whitespace).
2. Convert it to features with TF-IDF: word 1–2-grams (60,000 features) and character 2–5-grams (40,000 features).
3. Predict one probability per label with a One-vs-Rest Logistic Regression (balanced class weights).
4. Apply a separate decision threshold per label, tuned on the validation set to maximise F1.
5. Apply the hierarchy rule: if any sub-label is predicted, `toxic` is also set.

## Results (unseen test set, 66,358 comments)

| Metric | Logistic Regression | Calibrated LinearSVC |
|---|---|---|
| Macro ROC-AUC | **0.9842** | 0.9810 |
| Macro F1 | **0.6294** | 0.6184 |
| Micro F1 | **0.7278** | 0.7238 |
| Exact match | 0.9084 | **0.9128** |
| Hamming loss | 0.0209 | **0.0203** |

Logistic Regression was the best overall and is the model used in this app.

## Dataset

221,193 comments after cleaning, with 1,984 duplicate comments removed. About 90% of comments are clean, and `threat` is the rarest label at 0.31%. The data was split with multi-label stratification into 116,126 train, 38,709 validation, and 66,358 test comments.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit web app |
| `vectorizer.joblib` | Fitted TF-IDF feature extractor |
| `lr_model.joblib` | Trained Logistic Regression model |
| `thresholds.joblib` | Tuned per-label thresholds |
| `requirements.txt` | Python dependencies |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- English only; Bangla and Banglish comments are not supported.
- The model reads words, not context, so harmless idioms such as "I would kill for a coffee" can be flagged as threats.
- Rare labels (`threat`, `severe_toxic`, `identity_hate`) have lower F1 than frequent ones.
- The training labels contain some noise, which limits the achievable score.
- It can over-flag identity terms, so it should assist human moderators, not replace them.

## Future work

Transformer models (BERT or Bangla-BERT), Bangla data, cross-validation, model interpretation and bias audits, and more examples of rare classes.

## References

- Jigsaw / Conversation AI, Toxic Comment Classification Challenge (Kaggle, 2018)
- Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR, 2011
- Sechidis et al., "On the Stratification of Multi-Label Data," ECML PKDD, 2011
