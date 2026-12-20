
import streamlit as st
import tensorflow as tf
import pickle
import re
import gdown
import numpy as np
from pathlib import Path
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Page configuration
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection")
st.write("BiLSTM-based news classification system")

# Model configuration
MODEL_ID = "1k4KXrD2BL-E-02MwirpaTJoDh2nJ8fQy"
MODEL_PATH = "bilstm_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"

MAX_LEN = 300

# IMPORTANT:
# Confirm this mapping with your Google Colab training labels.
# If FAKE = 1 and REAL = 0, keep FAKE.
BINARY_LABEL_FOR_1 = "FAKE"

# For a two-class softmax model, set the actual class order.
CLASS_NAMES = ["REAL", "FAKE"]


# Text preprocessing
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Load model and tokenizer
@st.cache_resource
def load_model_and_tokenizer():

    if not Path(MODEL_PATH).exists():
        gdown.download(
            id=MODEL_ID,
            output=MODEL_PATH,
            quiet=False
        )

    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError("BiLSTM model file not found.")

    if not Path(TOKENIZER_PATH).exists():
        raise FileNotFoundError(
            "tokenizer.pkl not found. Please check your GitHub repository."
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as file:
        tokenizer = pickle.load(file)

    return model, tokenizer


# News prediction
def predict_news(model, tokenizer, text):

    cleaned_text = clean_text(text)

    if not cleaned_text:
        raise ValueError("Please enter valid news text.")

    sequence = tokenizer.texts_to_sequences([cleaned_text])

    padded_sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    prediction = np.asarray(
        model.predict(padded_sequence, verbose=0)
    ).reshape(-1)

    # Binary classification (Sigmoid)
    if len(prediction) == 1:

        score = float(prediction[0])

        if not 0 <= score <= 1:
            raise ValueError(
                "Invalid sigmoid output. Check your model architecture."
            )

        if BINARY_LABEL_FOR_1 == "FAKE":
            label = "FAKE" if score >= 0.5 else "REAL"
        else:
            label = "REAL" if score >= 0.5 else "FAKE"

        confidence = score if (
            (label == "FAKE" and BINARY_LABEL_FOR_1 == "FAKE")
            or (label == "REAL" and BINARY_LABEL_FOR_1 == "REAL")
        ) else 1 - score

    # Two-class classification (Softmax)
    elif len(prediction) == 2:

        index = int(np.argmax(prediction))

        if len(CLASS_NAMES) != 2:
            raise ValueError("CLASS_NAMES must contain two labels.")

        label = CLASS_NAMES[index]
        confidence = float(prediction[index])

    else:
        raise ValueError(
            "Unexpected model output. Check the BiLSTM output layer."
        )

    return label, confidence, prediction


# Main application
try:

    model, tokenizer = load_model_and_tokenizer()

    st.success("BiLSTM model loaded successfully!")

    st.subheader("Enter News Details")

    title = st.text_input("Enter news headline")

    article = st.text_area(
        "Paste the news article here",
        height=200
    )

    if st.button("Detect News", use_container_width=True):

        if not title.strip() and not article.strip():

            st.warning("Please enter a headline or news article.")

        else:

            combined_text = title + " " + article

            with st.spinner("Analyzing news article..."):

                label, confidence, raw_output = predict_news(
                    model,
                    tokenizer,
                    combined_text
                )

            st.divider()

            st.subheader("Detection Result")

            if label == "FAKE":

                st.error("🚨 Prediction: FAKE NEWS")

            elif label == "REAL":

                st.success("✅ Prediction: REAL NEWS")

            st.metric(
                "Model Confidence",
                f"{confidence * 100:.2f}%"
            )

            st.write("Raw model output:", raw_output.tolist())

            st.caption(
                "This is an AI-based prediction, "
                "not a guarantee of factual accuracy."
            )

except Exception as e:

    st.error("Unable to load the model or make a prediction.")

    st.exception(e)
