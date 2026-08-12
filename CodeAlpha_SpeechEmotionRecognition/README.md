# 🎙️ Speech Emotion Recognition

An AI-powered web application that analyzes human speech and predicts the speaker's emotional state using Machine Learning and audio signal processing.

## 🚀 Features

- Upload and analyze `.wav` voice recordings
- Extract audio features using MFCC
- Predict emotions using a trained Machine Learning model
- Display the detected emotion with confidence score
- Visualize confidence levels across different emotions
- Simple and interactive Streamlit interface

## 😊 Emotions Recognized

The model can recognize:

**Angry • Calm • Disgust • Fearful • Happy • Neutral • Sad • Surprised**

## 🧠 How It Works

1. The user uploads a WAV voice recording.
2. Librosa processes the audio file.
3. MFCC (Mel-Frequency Cepstral Coefficients) features are extracted.
4. The trained Machine Learning model analyzes the extracted features.
5. The application predicts the speaker's emotion.
6. The result and confidence analysis are displayed through the Streamlit interface.

## 🛠️ Technologies Used

- Python
- Streamlit
- Librosa
- NumPy
- Pandas
- Scikit-learn
- SoundFile
- Joblib
- Matplotlib

## 📁 Project Structure

```text
CodeAlpha_SpeechEmotionRecognition/
│
├── app.py
├── train_model.py
├── emotion_model.pkl
├── model_metrics.pkl
├── requirements.txt
└── README.md
```

## ▶️ How to Run

### 1. Install the required libraries

```bash
pip install -r requirements.txt
```

### 2. Train the model if required

```bash
python train_model.py
```

### 3. Start the Streamlit application

```bash
python -m streamlit run app.py
```

### 4. Open the application

Streamlit will provide a local URL in the terminal. Open it in your browser and upload a `.wav` voice recording to analyze its emotion.

## 📊 Output

The application displays:

- Predicted emotion
- Model confidence percentage
- Emotion confidence analysis chart

## 🎯 Project Objective

The objective of this project is to demonstrate how Machine Learning and audio signal processing can be combined to recognize emotional patterns in human speech through an interactive web application.

## 👩‍💻 Developer

**Harshitha M**  
B.E. Computer Science and Engineering (Artificial Intelligence & Machine Learning)

Passionate about Artificial Intelligence, Machine Learning, and building intelligent real-world applications.

---

⭐ **Speech Emotion Recognition | Machine Learning Project**