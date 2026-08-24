"""Train and save an LSTM classifier for Malay pantun themes."""

from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


SEED = 42
MAX_WORDS = 12000
MAX_LEN = 120
EMBEDDING_DIM = 128
BATCH_SIZE = 16
EPOCHS = 15

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATASET_PATH = BASE_DIR / "cleaned_pantun_dataset.csv"
MODEL_DIR = PROJECT_DIR / "backend" / "models" / "lstm"
METRICS_DIR = PROJECT_DIR / "backend" / "models" / "metrics"
LABEL_COLUMN = "Tema Baharu"


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


def can_stratify(labels: np.ndarray) -> bool:
    _, counts = np.unique(labels, return_counts=True)
    return len(counts) > 1 and counts.min() >= 2


def build_model(num_classes: int) -> Sequential:
    model = Sequential(
        [
            Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM),
            Bidirectional(LSTM(64, dropout=0.25, recurrent_dropout=0.15)),
            Dense(64, activation="relu"),
            Dropout(0.35),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    set_seed()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATASET_PATH}. Run preprocess_dataset.py first."
        )

    df = pd.read_csv(DATASET_PATH)
    texts = df["pantun_text"].astype(str).tolist()
    labels = df[LABEL_COLUMN].astype(str).tolist()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)
    num_classes = len(label_encoder.classes_)

    stratify = y if can_stratify(y) else None
    train_texts, test_texts, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=stratify,
    )

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)

    x_train = pad_sequences(
        tokenizer.texts_to_sequences(train_texts), maxlen=MAX_LEN, padding="post"
    )
    x_test = pad_sequences(
        tokenizer.texts_to_sequences(test_texts), maxlen=MAX_LEN, padding="post"
    )

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )
    class_weight_map = {
        int(class_id): float(weight)
        for class_id, weight in zip(np.unique(y_train), class_weights)
    }

    model = build_model(num_classes)
    model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[
            EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=3,
                restore_best_weights=True,
            )
        ],
        class_weight=class_weight_map,
        verbose=2,
    )

    probabilities = model.predict(x_test, verbose=0)
    predictions = probabilities.argmax(axis=1)
    report = classification_report(
        y_test,
        predictions,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model_name": "LSTM",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(report["weighted avg"]["precision"]),
        "recall": float(report["weighted avg"]["recall"]),
        "f1_score": float(report["weighted avg"]["f1-score"]),
        "classes": label_encoder.classes_.tolist(),
        "total_records": int(len(df)),
        "train_records": int(len(train_texts)),
        "test_records": int(len(test_texts)),
        "max_words": MAX_WORDS,
        "max_len": MAX_LEN,
        "classification_report": report,
    }

    model.save(MODEL_DIR / "lstm_model.keras")
    joblib.dump(tokenizer, MODEL_DIR / "tokenizer.joblib")
    joblib.dump(label_encoder, MODEL_DIR / "label_encoder.joblib")
    with (MODEL_DIR / "config.json").open("w", encoding="utf-8") as file:
        json.dump({"max_words": MAX_WORDS, "max_len": MAX_LEN}, file, indent=2)
    with (METRICS_DIR / "lstm_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    print("LSTM training complete")
    print(json.dumps({k: metrics[k] for k in ["accuracy", "precision", "recall", "f1_score"]}, indent=2))


if __name__ == "__main__":
    main()
