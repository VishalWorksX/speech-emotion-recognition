import streamlit as st
import librosa
import numpy as np
import pickle
import io
import os

# Page configuration
st.set_page_config(page_title="Speech Emotion Recognition")

st.title("🎙️ Speech Emotion Recognition")
st.write("Upload an audio file to predict the emotion.")

# Load trained models
@st.cache_resource
def load_models():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, "ipynb")

    with open(os.path.join(MODEL_DIR, "emotion_model.pkl"), "rb") as f:
        model = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "encoder.pkl"), "rb") as f:
        encoder = pickle.load(f)

    return model, scaler, encoder


model, scaler, encoder = load_models()

# Upload audio
audio_file = st.file_uploader(
    "Upload WAV audio",
    type=["wav"]
)

if audio_file is not None:
    st.audio(audio_file)

    audio, sr = librosa.load(
        io.BytesIO(audio_file.getvalue()),
        duration=3,
        offset=0.5
    )

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    features = np.mean(mfcc.T, axis=0)
    features = scaler.transform([features])

    # Predict emotion
    prediction = model.predict(features)
    emotion = encoder.inverse_transform(prediction)

    st.success(f"Predicted Emotion: {emotion[0]}")