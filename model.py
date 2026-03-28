import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from datasets import load_dataset

print("Loading datasets...")

# Preprocessing function (MOVE THIS UP)
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"\bnot\s+(\w+)", r"not_\1", text)
    return text

# Load IMDb
imdb = load_dataset("imdb")
imdb_df = pd.DataFrame(imdb["train"]).sample(4000, random_state=42)
imdb_df["label"] = imdb_df["label"].map({0: "negative", 1: "positive"})

# Load Twitter
twitter = load_dataset("tweet_eval", "sentiment")
twitter_df = pd.DataFrame(twitter["train"]).sample(3000, random_state=42)
twitter_df["label"] = twitter_df["label"].map({
    0: "negative",
    1: "neutral",
    2: "positive"
})

# Combine
data = pd.concat([imdb_df[["text", "label"]], twitter_df[["text", "label"]]])

print("Training model...")

# Apply preprocessing (NOW it works)
X = data["text"].apply(preprocess_text)
y = data["label"]

# Vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X_vectorized = vectorizer.fit_transform(X)
TfidfVectorizer(max_features=5000, stop_words='english')

# Train model
model = LogisticRegression(max_iter=200)
model.fit(X_vectorized, y)

print("Model ready!")

def predict_sentiment(text):
    text = preprocess_text(text)
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    confidence = model.predict_proba(text_vec).max()
    return prediction, round(confidence * 100, 2)