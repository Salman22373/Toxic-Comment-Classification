import re
import joblib
import streamlit as st

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

@st.cache_resource
def load():
    return (joblib.load("vectorizer.joblib"),
            joblib.load("lr_model.joblib"),
            joblib.load("thresholds.joblib"))

vectorizer, model, thresholds = load()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

st.set_page_config(page_title="Toxic Comment Classification", page_icon="🛡️")
st.title("🛡️ Toxic Comment Classification")
st.caption("Multi-label toxicity classification: TF-IDF + Logistic Regression. "
           "CIS313L Lab Project, Daffodil International University.")

examples = {
    "Clean": "Thanks for sharing this tutorial, it really helped me!",
    "Insult": "You are a complete idiot.",
    "Threat": "I am going to find where you live and hurt you.",
    "Tricky idiom": "Man, I would kill for a good cup of coffee.",
}
choice = st.selectbox("Try an example (or type your own below)", ["-"] + list(examples))
text = st.text_area("Enter a comment", value=examples.get(choice, ""), height=120)

if st.button("Analyse", type="primary") and text.strip():
    probs = model.predict_proba(vectorizer.transform([clean_text(text)]))[0]
    preds = (probs >= thresholds).astype(int)
    if preds[1:].max() == 1:          # hierarchy rule
        preds[0] = 1

    if preds[3]:
        st.error("🚨 ESCALATE (Safety Team)")
    elif preds[1] or preds[5]:
        st.error("⛔ AUTO-HIDE & FLAG")
    elif preds[0]:
        st.warning("⚠️ SOFT-HIDE & WARN")
    else:
        st.success("✅ APPROVE")

    active = [LABELS[i] for i in range(6) if preds[i]]
    st.write("**Predicted labels:**", ", ".join(active) if active else "clean")
    for i, lab in enumerate(LABELS):
        st.write(f"{lab} ({probs[i]:.2%})")
        st.progress(float(probs[i]))