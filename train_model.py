import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score
import pickle

# ---------------------------------------
# 1. DOWNLOAD STOPWORDS
# ---------------------------------------
nltk.download('stopwords')

# ---------------------------------------
# 2. LOAD THE DATA (FIX ENCODING ERROR)
# ---------------------------------------
def load_csv_safe(path):
    try:
        return pd.read_csv(path, encoding='utf-8')
    except:
        return pd.read_csv(path, encoding='latin1', encoding_errors='ignore')

df_true = load_csv_safe("true.csv")
df_fake = load_csv_safe("fake.csv")

# ---------------------------------------
# 3. ADD LABELS
# ---------------------------------------
df_true["label"] = 1
df_fake["label"] = 0

# ---------------------------------------
# 4. COMBINE DATA
# ---------------------------------------
df = pd.concat([df_true, df_fake], axis=0)
df = df.sample(frac=1).reset_index(drop=True)  # shuffle

# ---------------------------------------
# 5. CLEAN TEXT
# ---------------------------------------
stop_words = set(stopwords.words("english"))

def clean_text(text):
    if not isinstance(text, str):
        text = str(text)
    words = text.lower().split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)

# ---------------------------------------
# 6. SPLIT DATA
# ---------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"], test_size=0.2, random_state=42
)

# ---------------------------------------
# 7. TF-IDF VECTORIZER
# ---------------------------------------
tfidf = TfidfVectorizer(max_df=0.7)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# ---------------------------------------
# 8. MODEL (Passive Aggressive Classifier)
# ---------------------------------------
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X_train_tfidf, y_train)

# ---------------------------------------
# 9. ACCURACY
# ---------------------------------------
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print("Model Accuracy :", acc)

# ---------------------------------------
# 10. SAVE MODEL + TFIDF
# ---------------------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("\nTraining Finished!")
print("model.pkl and tfidf.pkl are saved.")


