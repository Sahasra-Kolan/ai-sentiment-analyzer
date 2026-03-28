import streamlit as st
from model import predict_sentiment

st.title("💬 AI Sentiment Analyzer (Real Data)")

user_input = st.text_area("Enter your review:")

if st.button("Analyze"):
    if user_input:
        sentiment, confidence = predict_sentiment(user_input)

        st.success(f"Sentiment: {sentiment}")
        st.info(f"Confidence: {confidence}%")
    else:
        st.warning("Please enter text")