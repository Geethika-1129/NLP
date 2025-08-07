import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("IMDB Dataset.csv")
    return df

df = load_data()

# Ensure columns are named correctly (adjust if needed)
if 'review' not in df.columns or 'sentiment' not in df.columns:
    st.error("Dataset must contain 'review' and 'sentiment' columns.")
    st.stop()

# Preprocess data
X = df['review'].astype(str)
y = df['sentiment']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a pipeline
model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LogisticRegression(max_iter=1000))
])

# Train model
model.fit(X_train, y_train)

# Evaluate model
accuracy = accuracy_score(y_test, model.predict(X_test))

# Streamlit UI
st.title("📝 Sentiment Analysis")
st.write(f"Model Accuracy: {accuracy:.2f}")

# User input
user_review = st.text_area("Enter a review to analyze its sentiment")

if st.button("Predict Sentiment"):
    if user_review.strip() == "":
        st.warning("Please enter a valid review.")
    else:
        prediction = model.predict([user_review])[0]
        st.success(f"Predicted Sentiment: *{prediction.upper()}*")