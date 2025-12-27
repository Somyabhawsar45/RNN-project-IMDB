# ----------------------- IMPORTS -----------------------
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import streamlit as st

# ----------------------- LOAD MODEL -----------------------
word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}
model = load_model("simple_rnn_imdb.h5")

# ----------------------- HELPERS -----------------------
def decode_review(encoded_review):
    return " ".join([reverse_word_index.get(i - 3, "?") for i in encoded_review])

def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    padded = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded

# ----------------------- UI THEME -----------------------
st.set_page_config(page_title="IMDB RNN Sentiment App", page_icon="🎬", layout="centered")

custom_css = """
<style>
body {
    background: linear-gradient(135deg, #1b1f3b, #3c415c, #738598);
    color: white;
    font-family: 'Poppins', sans-serif;
}
.css-18e3th9 {
    padding-top: 2rem;
}
.title-container {
    text-align: center;
}
h1 {
    color: white;
    font-size: 2.8rem;
    font-weight: 700;
    text-shadow: 2px 2px 6px rgba(0,0,0,0.4);
}
.input-box textarea {
    background: rgba(255,255,255,0.9);
    border-radius: 10px;
    padding: 12px;
    border: none;
    font-size: 1.1rem;
}
.result-box {
    background: rgba(255,255,255,0.2);
    padding: 20px;
    border-radius: 15px;
    margin-top: 20px;
    backdrop-filter: blur(10px);
}
.positive {
    color: #00ff9d;
    font-weight: bold;
    font-size: 1.4rem;
}
.negative {
    color: #ff4f66;
    font-weight: bold;
    font-size: 1.4rem;
}
.pred-score {
    font-size: 1.1rem;
    opacity: 0.8;
}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# ----------------------- UI -----------------------
st.markdown("<div class='title-container'><h1>🎬 IMDB Movie Review Sentiment Classifier</h1></div>", unsafe_allow_html=True)
st.markdown("Enter a movie review below 👇 and let AI guess if it's **Positive** or **Negative** 🎭")

user_input = st.text_area("Your Review:", height=180, key="review", placeholder="Type a movie review here...")

if st.button("✨ Classify Sentiment"):
    if user_input.strip() == "":
        st.warning("⚠ Please write something before clicking classify.")
    else:
        processed = preprocess_text(user_input)
        pred = model.predict(processed)
        label = "Positive 😊" if pred[0][0] > 0.5 else "Negative 😞"
        score = float(pred[0][0])

        st.markdown(
            f"""
            <div class='result-box'>
                <p class='{"positive" if pred[0][0] > 0.5 else "negative"}'>Sentiment: {label}</p>
                <p class='pred-score'>Prediction score: {score:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

else:
    st.info("💡 Tip: Paste a few lines from any IMDB review to test!")

