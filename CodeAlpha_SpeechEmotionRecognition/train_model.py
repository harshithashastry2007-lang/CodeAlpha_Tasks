import os
import librosa
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# --------------------------------------------------
# RAVDESS emotion labels
# --------------------------------------------------
EMOTIONS = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised",
}

DATASET_PATH = "dataset"


# --------------------------------------------------
# Extract MFCC features from an audio file
# --------------------------------------------------
def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(
            file_path,
            sr=22050,
            duration=3,
            offset=0.5
        )

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sample_rate,
            n_mfcc=40
        )

        # Convert variable-length MFCC into fixed 40 features
        mfcc_mean = np.mean(mfcc, axis=1)

        return mfcc_mean

    except Exception as error:
        print(f"Error processing {file_path}: {error}")
        return None


# --------------------------------------------------
# Load RAVDESS dataset
# --------------------------------------------------
def load_dataset():
    features = []
    labels = []

    print("\nLoading RAVDESS dataset...")
    print("Extracting MFCC features...\n")

    for actor_folder in sorted(os.listdir(DATASET_PATH)):

        actor_path = os.path.join(DATASET_PATH, actor_folder)

        if not os.path.isdir(actor_path):
            continue

        print(f"Processing {actor_folder}...")

        for file_name in os.listdir(actor_path):

            if not file_name.lower().endswith(".wav"):
                continue

            # RAVDESS filename example:
            # 03-01-05-01-01-01-01.wav
            parts = file_name.split("-")

            if len(parts) < 3:
                continue

            emotion_code = parts[2]

            if emotion_code not in EMOTIONS:
                continue

            file_path = os.path.join(actor_path, file_name)

            mfcc_features = extract_features(file_path)

            if mfcc_features is not None:
                features.append(mfcc_features)
                labels.append(EMOTIONS[emotion_code])

    return np.array(features), np.array(labels)


# --------------------------------------------------
# Train model
# --------------------------------------------------
X, y = load_dataset()

print("\n----------------------------------------")
print("Dataset successfully processed")
print("----------------------------------------")
print(f"Total audio samples : {len(X)}")
print(f"Number of features  : {X.shape[1]}")
print(f"Emotion classes     : {len(np.unique(y))}")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training samples    : {len(X_train)}")
print(f"Testing samples     : {len(X_test)}")


# --------------------------------------------------
# Random Forest classifier
# --------------------------------------------------
print("\nTraining Speech Emotion Recognition model...")

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training completed.")


# --------------------------------------------------
# Model evaluation
# --------------------------------------------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, average="weighted", zero_division=0
)
recall = recall_score(
    y_test, predictions, average="weighted", zero_division=0
)
f1 = f1_score(
    y_test, predictions, average="weighted", zero_division=0
)

print("\n========================================")
print("       MODEL PERFORMANCE")
print("========================================")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

print("\nClassification Report:\n")
print(classification_report(y_test, predictions, zero_division=0))


# --------------------------------------------------
# Save model and metrics
# --------------------------------------------------
joblib.dump(model, "emotion_model.pkl")

metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "classes": list(model.classes_)
}

joblib.dump(metrics, "model_metrics.pkl")

print("\n========================================")
print("MODEL SAVED SUCCESSFULLY")
print("========================================")
print("emotion_model.pkl created")
print("model_metrics.pkl created")
print("\nReady for the Streamlit application!")