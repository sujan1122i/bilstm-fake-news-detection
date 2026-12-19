
import streamlit as st
import tensorflow as tf
import pickle
import re
import gdown
from pathlib import Path
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Fake News Detection", page_icon="📰")

st.title("📰 Fake News Detection")
st.write("BiLSTM-based news classification system")

MODEL_ID = "1k4KXrD2BL-E-02MwirpaTJoDh2nJ8fQy"
MODEL_PATH = "bilstm_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

@st.cache_resource
def load_model_and_tokenizer():
    if not Path(MODEL_PATH).exists():
        gdown.download(id=MODEL_ID, output=MODEL_PATH, quiet=False)
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as file:
        tokenizer = pickle.load(file)
    return model, tokenizer

try:
    model, tokenizer = load_model_and_tokenizer()
    st.success("BiLSTM model loaded successfully!")

    title = st.text_input("Enter news headline")
    article = st.text_area("Paste the news article here", height=200)

    if st.button("Detect News"):
        if not title.strip() and not article.strip():
            st.warning("Please enter a headline or news article.")
        else:
            text = clean_text(title + " " + article)
            sequence = tokenizer.texts_to_sequences([text])
            padded = pad_sequences(
                sequence,
                maxlen=300,
                padding="post",
                truncating="post"
            )
            prediction = float(model.predict(padded, verbose=0)[0][0])

                        if prediction >= 0.5:
                           st.error("Prediction: FAKE NEWS")
                        else:
                           st.success("Prediction: REAL NEWS")

            st.write(f"Model confidence: {max(prediction, 1-prediction)*100:.2f}%")

            st.caption("This is an AI-based prediction, not a guarantee of factual accuracy.")

except Exception as e:
    st.error("Unable to load the model or tokenizer.")
    st.write(str(e))
