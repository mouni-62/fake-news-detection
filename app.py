import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords

# 1. Load the trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# 2. Load the TF-IDF vectorizer
with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

# 3. Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words("english"))

# 4. Clean text (same as in training)
def clean_text(text):
    if not isinstance(text, str):
        text = str(text)
    words = text.lower().split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# Streamlit UI
st.title("📰 Fake News Detection System")
st.write("Enter any news article text and check if it's Real or Fake.")

text = st.text_area("Enter the news article text here:")

if st.button("Check"):
    if text.strip() == "":
        st.error("⚠ Please enter some text before checking.")
    else:
        # Clean input (VERY IMPORTANT)
        cleaned = clean_text(text)

        # Vectorize using SAME TF-IDF used during training
        vector = tfidf.transform([cleaned])

        # Predict
        prediction = model.predict(vector)[0]

        # Output Result
        if prediction == 1:
            st.success("✅ This news appears to be REAL.")
        else:
            st.error("❌ This news appears to be FAKE.")

