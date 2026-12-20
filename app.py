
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
MODEL_ID = "1OXbghQYnLtcVG1zoBWZHOl14GTEYYvws"
MODEL_PATH = "bilstm_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"

MAX_LEN = 300

# Training label mapping:
# 0 = FAKE
# 1 = REAL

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
        result = gdown.download(
            id=MODEL_ID,
            output=MODEL_PATH,
            quiet=False
        )
        if not result:
            raise RuntimeError("Model download failed. Check Google Drive sharing permissions.")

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

    # Sigmoid output:
    # 0 = FAKE
    # 1 = REAL
    if len(prediction) == 1:
        score = float(prediction[0])

        if not 0 <= score <= 1:
            raise ValueError("Invalid sigmoid output. Check model architecture.")

        if score >= 0.5:
            label = "REAL"
            confidence = score
        else:
            label = "FAKE"
            confidence = 1 - score

    # Two-class softmax output
    elif len(prediction) == 2:
        index = int(np.argmax(prediction))

        class_names = ["FAKE", "REAL"]
        label = class_names[index]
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
            else:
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
