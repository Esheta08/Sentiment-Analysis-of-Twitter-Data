"""Run with: streamlit run app/ui.py (the API must be running)"""
import os

import httpx
import streamlit as st

API_URL = os.environ.get("SENTIMENT_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Tweet sentiment")
st.title("Tweet sentiment")

with st.form("predict"):
    text = st.text_area("Text to classify", max_chars=1000, placeholder="I don't like this")
    submitted = st.form_submit_button("Classify")

if submitted:
    if not text.strip():
        st.warning("Enter some text first.")
        st.stop()
    try:
        response = httpx.post(f"{API_URL}/predict", json={"text": text}, timeout=10)
        response.raise_for_status()
    except httpx.HTTPError as error:
        st.error(f"The API at {API_URL} did not return a result: {error}")
        st.stop()
    result = response.json()
    st.metric("Sentiment", result["label"].capitalize())
    st.write(f"Confidence: {result['confidence']:.0%}")
    if result["uncertain"]:
        st.info("The model is unsure about this one.")
    for name, value in result["scores"].items():
        st.progress(value, text=f"{name.capitalize()}: {value:.0%}")
    st.caption(f"Model {result['model_version']}")
