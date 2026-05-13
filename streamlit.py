import re
import joblib
import nltk
import streamlit as st

nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

st.title("Movie Review Sentiment Classifier")
st.write("Enter a critic review and the model will predict if it's **Fresh** or **Rotten**.")

@st.cache_resource
def load_bundle():
    return joblib.load("models(1).pkl")

bundle     = load_bundle()
vectorizer = bundle['vectorizer']
custom_sw  = bundle['custom_stopwords']

model_choice = st.selectbox("Choose a model", ["LR", "NB", "SVM","LR 2"])
model        = bundle[model_choice]

def clean(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join([w for w in text.split() if w not in custom_sw])
    return text

review = st.text_area("Paste a review here:", height=150)

if st.button("Predict"):
    if review.strip():
        cleaned  = clean(review)
        features = vectorizer.transform([cleaned])
        label    = model.predict(features)[0]

        if label == 1:
            st.success(" Fresh — Positive review")
        else:
            st.error(" Rotten — Negative review")

        try:
            proba = model.predict_proba(features)[0]
            st.write(f"Confidence: **{max(proba)*100:.1f}%**")
        except AttributeError:
            pass
    else:
        st.warning("Please enter a review first.")
