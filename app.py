# Streamlit demo app


import streamlit as st
import joblib

st.title("🎬 Movie Review Sentiment Analysis")
st.write("Enter a movie review and get the sentiment prediction (Positive/Negative).")

model = joblib.load('sentiment_pipeline.pkl')

text = st.text_area("Enter your review here:")
if st.button("Predict"):
    if text.strip():
        label = model.predict([text])[0]
        prob = model.predict_proba([text])[0].max()
        st.write(f"**Prediction:** {label} ({prob*100:.2f}% confidence)")
    else:
        st.warning("Please enter some text before predicting.")
