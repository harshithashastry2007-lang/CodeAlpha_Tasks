import streamlit as st
import librosa
import numpy as np
import joblib
import tempfile
import os
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide"
)

# ---------------- PROFESSIONAL UI STYLING ----------------
st.markdown("""
<style>

/* Main application */
.stApp {
    background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
}

/* Main title */
h1 {
    font-size: 3rem !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

/* Section headings */
h2, h3 {
    font-weight: 700 !important;
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.75);
    padding: 20px;
    border-radius: 16px;
    border: 1px solid rgba(100,116,139,0.20);
}

/* Primary button */
.stButton > button {
    width: 100%;
    border-radius: 12px;
    height: 3rem;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    transform: translateY(-2px);
}

/* Metrics */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.85);
    padding: 20px;
    border-radius: 16px;
    border: 1px solid rgba(100,116,139,0.18);
}

/* Success messages */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Remove unnecessary Streamlit spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- PROFESSIONAL HEADER ----------------
st.markdown(
    '<div style="background:linear-gradient(135deg,#312e81,#6366f1,#8b5cf6);'
    'padding:35px;border-radius:20px;text-align:center;margin-bottom:25px;'
    'box-shadow:0 10px 30px rgba(79,70,229,0.20);">'
    '<div style="font-size:45px;">🎙️</div>'
    '<h1 style="color:white;margin:5px 0;">Speech Emotion Recognition</h1>'
    '<h3 style="color:#e0e7ff;margin:8px 0;">AI-Powered Voice Emotion Analysis</h3>'
    '<p style="color:white;font-size:16px;">'
    'Discover emotions hidden in speech using Machine Learning and intelligent audio analysis.'
    '</p>'
    '</div>',
    unsafe_allow_html=True
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("emotion_model.pkl")

try:
    model = load_model()
    st.success("✅ Emotion Recognition Model Loaded Successfully")
except Exception as e:
    st.error(f"❌ Unable to load model: {e}")
    st.stop()


# ---------------- FEATURE EXTRACTION ----------------
def extract_features(file_path):
    audio, sample_rate = librosa.load(
        file_path,
        duration=3,
        offset=0.5
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    mfcc_scaled = np.mean(mfcc.T, axis=0)

    return mfcc_scaled


# ------------- AUDIO INPUT -------------

st.markdown("""
<div style="padding: 18px 0 8px 0;">
    <h2 style="margin-bottom: 5px;">🎧 Upload Voice Recording</h2>
    <p style="color: #6b7280; font-size: 15px;">
        Upload a WAV audio file and let the AI analyze the speaker's emotional tone.
    </p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose your voice recording",
    type=["wav"],
    help="Upload a WAV audio file for emotion analysis."
)

if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button(
        "🔍 Analyze Emotion",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Analyzing voice characteristics..."):

            try:

                # Save temporary audio
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav"
                ) as tmp:

                    tmp.write(uploaded_file.getvalue())
                    temp_path = tmp.name

                # Extract features
                features = extract_features(temp_path)

                # Predict
                prediction = model.predict(
                    features.reshape(1, -1)
                )[0]

                # Prediction probability
                probability = model.predict_proba(
                    features.reshape(1, -1)
                )

                confidence = np.max(probability) * 100

                # ---------------- RESULT ----------------

                emotion_emoji = {
                    "Neutral": "😐",
                    "Calm": "😌",
                    "Happy": "😊",
                    "Sad": "😢",
                    "Angry": "😠",
                    "Fearful": "😨",
                    "Disgust": "🤢",
                    "Surprised": "😲"
                }

                predicted_emotion = str(prediction).capitalize()
                emoji = emotion_emoji.get(predicted_emotion, "🎭")

                st.markdown("## 🧠 Emotion Analysis Result")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(
                        f"""
                        <div style="
                            background: rgba(255,255,255,0.85);
                            padding: 28px;
                            border-radius: 18px;
                            text-align: center;
                            border: 1px solid rgba(99,102,241,0.18);
                            box-shadow: 0 8px 24px rgba(79,70,229,0.08);
                        ">
                            <div style="font-size:42px;">{emoji}</div>
                            <div style="font-size:13px;color:#6b7280;">
                                DETECTED EMOTION
                            </div>
                            <div style="
                                font-size:32px;
                                font-weight:800;
                                margin-top:6px;
                            ">
                                {predicted_emotion}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with col2:
                    st.markdown(
                        f"""
                        <div style="
                            background: rgba(255,255,255,0.85);
                            padding: 28px;
                            border-radius: 18px;
                            text-align: center;
                            border: 1px solid rgba(99,102,241,0.18);
                            box-shadow: 0 8px 24px rgba(79,70,229,0.08);
                        ">
                            <div style="font-size:42px;">📈</div>
                            <div style="font-size:13px;color:#6b7280;">
                                MODEL CONFIDENCE
                            </div>
                            <div style="
                                font-size:32px;
                                font-weight:800;
                                margin-top:6px;
                            ">
                                {confidence:.2f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.write("")

                st.success(
                    f"🎯 The detected emotion is **{predicted_emotion.upper()}**"
                )

                                # ---------------- PROBABILITIES ----------------

                st.markdown("## 📊 Emotion Confidence Analysis")

                probabilities = probability[0]

                probability_data = {
                    str(emotion).capitalize(): float(prob) * 100
                    for emotion, prob in zip(
                        model.classes_,
                        probabilities
                    )
                }

                probability_df = pd.DataFrame({
                    "Emotion": list(probability_data.keys()),
                    "Confidence (%)": list(probability_data.values())
                })

                st.bar_chart(
                    probability_df,
                    x="Emotion",
                    y="Confidence (%)",
                    horizontal=True,
                    height=350
                )                

            except Exception as e:
                st.error(f"Error while analyzing audio: {e}")


# ---------------- ABOUT ----------------
st.divider()

st.markdown("## 💡 About the Project")

st.info("""
**Speech Emotion Recognition** is an AI-powered application that analyzes
human speech and identifies the speaker's emotional state.

The system extracts **MFCC (Mel-Frequency Cepstral Coefficients)** from audio
and uses a trained Machine Learning classification model to predict emotions
such as **Calm, Happy, Sad, Angry, Fearful, Neutral, Disgust, and Surprised**.
""")

# ---------------- TECHNOLOGIES ----------------
st.markdown("## 🛠️ Technologies Used")

st.markdown("""
**🐍 Python** • **🚀 Streamlit** • **🎵 Librosa** • **🔢 NumPy** • **🤖 Scikit-learn** • **💾 Joblib**
""")
st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#777; font-size:14px; padding:10px;">
        🎙️ Speech Emotion Recognition &nbsp;|&nbsp;
        AI & Machine Learning Project
        <br>
        Built with Python & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)