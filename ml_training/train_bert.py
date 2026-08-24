"""Fine-tune and save a multilingual BERT-family classifier."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


SEED = 42
MODEL_NAME = os.getenv("BERT_MODEL_NAME", "distilbert-base-multilingual-cased")
MAX_LEN = int(os.getenv("BERT_MAX_LEN", "64"))
BATCH_SIZE = int(os.getenv("BERT_BATCH_SIZE", "64"))
FINE_TUNE_BATCH_SIZE = int(os.getenv("BERT_FINE_TUNE_BATCH_SIZE", "4"))
FINE_TUNE_EPOCHS = int(os.getenv("BERT_FINE_TUNE_EPOCHS", "6"))
FINE_TUNE_LR = float(os.getenv("BERT_FINE_TUNE_LR", "2e-5"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("BERT_GRADIENT_ACCUMULATION_STEPS", "4"))
TRAINING_MODE = os.getenv("BERT_TRAINING_MODE", "auto")
USE_CLASS_WEIGHTS = os.getenv("BERT_USE_CLASS_WEIGHTS", "true").lower() == "true"

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATASET_PATH = BASE_DIR / "cleaned_pantun_dataset.csv"
MODEL_DIR = PROJECT_DIR / "backend" / "models" / "bert"
METRICS_DIR = PROJECT_DIR / "backend" / "models" / "metrics"
LABEL_COLUMN = "Tema Baharu"


class PantunDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray | None, tokenizer: AutoTokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoding.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return item


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def can_stratify(labels: np.ndarray) -> bool:
    _, counts = np.unique(labels, return_counts=True)
    return len(counts) > 1 and counts.min() >= 2


def extract_embeddings(
    model: AutoModel,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    embeddings: list[np.ndarray] = []

    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(cls_embeddings)
            if step % 20 == 0:
                print(f"Extracted BERT embeddings for batch {step}/{len(loader)}")

    return np.vstack(embeddings)


def build_loader(
    texts: list[str],
    labels: np.ndarray | None,
    tokenizer: AutoTokenizer,
    batch_size: int,
    shuffle: bool = False,
) -> DataLoader:
    return DataLoader(PantunDataset(texts, labels, tokenizer), batch_size=batch_size, shuffle=shuffle)


def evaluate_sequence_model(
    model: AutoModelForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_labels: list[int] = []
    all_predictions: list[int] = []

    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            predictions = outputs.logits.argmax(dim=1)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_predictions.extend(predictions.cpu().numpy().tolist())

    return np.array(all_labels), np.array(all_predictions)


def cleanup_hybrid_artifacts() -> None:
    for artifact_name in ["classifier.joblib", "tfidf_vectorizer.joblib"]:
        artifact_path = MODEL_DIR / artifact_name
        if artifact_path.exists():
            artifact_path.unlink()


def fine_tune_sequence_classifier(
    train_texts: list[str],
    test_texts: list[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    tokenizer: AutoTokenizer,
    label_encoder: LabelEncoder,
    df: pd.DataFrame,
) -> dict:
    train_texts, val_texts, y_train, y_val = train_test_split(
        train_texts,
        y_train,
        test_size=0.1,
        random_state=SEED,
        stratify=y_train if can_stratify(y_train) else None,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_encoder.classes_),
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    device = torch.device("cuda")
    model.to(device)

    train_loader = build_loader(train_texts, y_train, tokenizer, FINE_TUNE_BATCH_SIZE, shuffle=True)
    val_loader = build_loader(val_texts, y_val, tokenizer, FINE_TUNE_BATCH_SIZE)
    test_loader = build_loader(test_texts, y_test, tokenizer, FINE_TUNE_BATCH_SIZE)

    if USE_CLASS_WEIGHTS:
        class_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.unique(y_train),
            y=y_train,
        )
        loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
        )
    else:
        loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=FINE_TUNE_LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    best_val_f1 = -1.0
    best_state = None
    patience = 2
    stalled_epochs = 0

    print(f"Fine-tuning {MODEL_NAME} on {torch.cuda.get_device_name(0)}")
    for epoch in range(FINE_TUNE_EPOCHS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}

            with torch.amp.autocast("cuda"):
                outputs = model(**batch)
                loss = loss_fn(outputs.logits, labels)
                loss = loss / GRADIENT_ACCUMULATION_STEPS

            scaler.scale(loss).backward()
            if step % GRADIENT_ACCUMULATION_STEPS == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.item()) * GRADIENT_ACCUMULATION_STEPS
            if step % 100 == 0:
                print(f"Epoch {epoch + 1}/{FINE_TUNE_EPOCHS} - step {step}/{len(train_loader)}")

        y_val_true, y_val_pred = evaluate_sequence_model(model, val_loader, device)
        val_report = classification_report(
            y_val_true,
            y_val_pred,
            target_names=label_encoder.classes_,
            output_dict=True,
            zero_division=0,
        )
        val_f1 = float(val_report["weighted avg"]["f1-score"])
        average_loss = total_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch + 1}/{FINE_TUNE_EPOCHS} - loss: {average_loss:.4f} - val_f1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stalled_epochs = 0
        else:
            stalled_epochs += 1
            if stalled_epochs >= patience:
                print("Early stopping triggered.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    y_true, predictions = evaluate_sequence_model(model, test_loader, device)
    report = classification_report(
        y_true,
        predictions,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "model_name": "BERT",
        "base_model": MODEL_NAME,
        "training_method": (
            "GPU fine-tuned BERT sequence classifier with class-weighted loss"
            if USE_CLASS_WEIGHTS
            else "GPU fine-tuned BERT sequence classifier"
        ),
        "use_class_weights": USE_CLASS_WEIGHTS,
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(report["weighted avg"]["precision"]),
        "recall": float(report["weighted avg"]["recall"]),
        "f1_score": float(report["weighted avg"]["f1-score"]),
        "classes": label_encoder.classes_.tolist(),
        "total_records": int(len(df)),
        "train_records": int(len(train_texts) + len(val_texts)),
        "validation_records": int(len(val_texts)),
        "test_records": int(len(test_texts)),
        "max_len": MAX_LEN,
        "classification_report": report,
    }

    cleanup_hybrid_artifacts()
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    joblib.dump(label_encoder, MODEL_DIR / "label_encoder.joblib")
    with (MODEL_DIR / "config.local.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "max_len": MAX_LEN,
                "base_model": MODEL_NAME,
                "prediction_mode": "sequence_classifier",
            },
            file,
            indent=2,
        )

    return metrics


def train_hybrid_classifier(
    train_texts: list[str],
    test_texts: list[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    tokenizer: AutoTokenizer,
    label_encoder: LabelEncoder,
    df: pd.DataFrame,
) -> dict:
    model = AutoModel.from_pretrained(MODEL_NAME)
    train_dataset = PantunDataset(train_texts, None, tokenizer)
    test_dataset = PantunDataset(test_texts, None, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Extracting BERT embeddings with {MODEL_NAME} on {device}")
    bert_train = extract_embeddings(model, train_loader, device)
    bert_test = extract_embeddings(model, test_loader, device)

    tfidf_vectorizer = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    min_df=1,
                    sublinear_tf=True,
                    max_features=220000,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 6),
                    min_df=1,
                    sublinear_tf=True,
                    max_features=280000,
                ),
            ),
        ]
    )
    tfidf_train = tfidf_vectorizer.fit_transform(train_texts)
    tfidf_test = tfidf_vectorizer.transform(test_texts)

    x_train = hstack([csr_matrix(bert_train), tfidf_train], format="csr")
    x_test = hstack([csr_matrix(bert_test), tfidf_test], format="csr")

    classifier = CalibratedClassifierCV(
        LinearSVC(C=1.0, dual="auto", random_state=SEED),
        cv=3,
        method="sigmoid",
    )
    classifier.fit(x_train, y_train)
    predictions = classifier.predict(x_test)
    report = classification_report(
        y_test,
        predictions,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model_name": "BERT",
        "base_model": MODEL_NAME,
        "training_method": "Hybrid BERT embeddings plus TF-IDF n-grams with calibrated LinearSVC classifier",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(report["weighted avg"]["precision"]),
        "recall": float(report["weighted avg"]["recall"]),
        "f1_score": float(report["weighted avg"]["f1-score"]),
        "classes": label_encoder.classes_.tolist(),
        "total_records": int(len(df)),
        "train_records": int(len(train_texts)),
        "test_records": int(len(test_texts)),
        "max_len": MAX_LEN,
        "classification_report": report,
    }

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    joblib.dump(classifier, MODEL_DIR / "classifier.joblib")
    joblib.dump(tfidf_vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(label_encoder, MODEL_DIR / "label_encoder.joblib")
    with (MODEL_DIR / "config.local.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "max_len": MAX_LEN,
                "base_model": MODEL_NAME,
                "prediction_mode": "hybrid_embedding_tfidf_classifier",
            },
            file,
            indent=2,
        )

    return metrics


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
    stratify = y if can_stratify(y) else None
    train_texts, test_texts, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=stratify,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    use_fine_tuning = TRAINING_MODE == "fine_tune" or (
        TRAINING_MODE == "auto" and torch.cuda.is_available()
    )
    if use_fine_tuning:
        metrics = fine_tune_sequence_classifier(
            train_texts,
            test_texts,
            y_train,
            y_test,
            tokenizer,
            label_encoder,
            df,
        )
    else:
        metrics = train_hybrid_classifier(
            train_texts,
            test_texts,
            y_train,
            y_test,
            tokenizer,
            label_encoder,
            df,
        )

    with (METRICS_DIR / "bert_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    print("BERT training complete")
    print(json.dumps({k: metrics[k] for k in ["accuracy", "precision", "recall", "f1_score"]}, indent=2))


if __name__ == "__main__":
    main()
