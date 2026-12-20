
import streamlit as st
from tensorflow.keras.preprocessing.sequence 
import pad_sequences
import pickle
import re
import gdown
import numpy as np
from pathlib import Path
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Fake News Detection", page_icon="📰")

st.title("📰 Fake News Detection")
st.write("BiLSTM-based news classification system")

MODEL_ID = "1k4KXrD2BL-E-02MwirpaTJoDh2nJ8fQy"
MODEL_PATH = "bilstm_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"

MAX_LEN = 300

# IMPORTANT:
# Set these according to your Google Colab training labels.
BINARY_LABEL_FOR_1 = "FAKE"

# For a two-output softmax model, use the actual class order
# from your training dataset.
CLASS_NAMES = ["REAL", "FAKE"]

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

@st.cache_resource
def load_model_and_tokenizer():
    if not Path(MODEL_PATH).exists():
        gdown.download(
            id=MODEL_ID,
            output=MODEL_PATH,
            quiet=False
        )

    if not Path(TOKENIZER_PATH).exists():
        raise FileNotFoundError(
            "tokenizer.pkl not found. Upload it alongside app.py."
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as file:
        tokenizer = pickle.load(file)

    return model, tokenizer

def predict_news(model, tokenizer, text):
    cleaned = clean_text(text)

    if not cleaned:
        raise ValueError("The article contains no usable text.")

    sequence = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    output = np.asarray(model.predict(padded, verbose=0)).reshape(-1)

    if len(output) == 1:
        score = float(output[0])

        if not 0 <= score <= 1:
            raise ValueError("Unexpected model output. Check the output activation.")

        label = (
            BINARY_LABEL_FOR_1
            if score >= 0.5
            else ("REAL" if BINARY_LABEL_FOR_1 == "FAKE" else "FAKE")
        )

        return label, score

    elif len(output) == 2:
        index = int(np.argmax(output))

        if len(CLASS_NAMES) != 2:
            raise ValueError("CLASS_NAMES must contain two labels.")

        label = CLASS_NAMES[index]
        confidence = float(output[index])

        return label, confidence

    else:
        raise ValueError(
            f"Unexpected model output size: {len(output)}"
        )

try:
    model, tokenizer = load_model_and_tokenizer()

    st.success("BiLSTM model loaded successfully!")

    title = st.text_input("Enter news headline")
    article = st.text_area(
        "Paste the news article here",
        height=200
    )

    if st.button("Detect News"):
        if not title.strip() and not article.strip():
            st.warning("Please enter a headline or news article.")

        else:
            combined_text = title + " " + article

            label, confidence = predict_news(
                model,
                tokenizer,
                combined_text
            )

            if label == "FAKE":
                st.error("Prediction: FAKE NEWS")
            elif label == "REAL":
                st.success("Prediction: REAL NEWS")
            else:
                st.warning(f"Prediction: {label}")

            st.write(
                f"Model confidence: {confidence * 100:.2f}%"
            )

            st.caption(
                "This is an AI-based prediction, "
                "not a guarantee of factual accuracy."
            )

except Exception as e:
    st.error("Unable to load the model or make a prediction.")
    st.exception(e)
tensorflow.keras.preprocessing.sequence
