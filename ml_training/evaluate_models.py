"""Compare saved LSTM and BERT metrics and select the best model."""

from __future__ import annotations

import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
METRICS_DIR = PROJECT_DIR / "backend" / "models" / "metrics"
LSTM_METRICS_PATH = METRICS_DIR / "lstm_metrics.json"
BERT_METRICS_PATH = METRICS_DIR / "bert_metrics.json"
BEST_MODEL_PATH = METRICS_DIR / "best_model.json"


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def ranking_key(metrics: dict) -> tuple[float, float]:
    return (float(metrics.get("f1_score", 0)), float(metrics.get("accuracy", 0)))


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    lstm_metrics = load_json(LSTM_METRICS_PATH)
    bert_metrics = load_json(BERT_METRICS_PATH)
    candidates = [lstm_metrics, bert_metrics]
    best = max(candidates, key=ranking_key)

    comparison = {
        "best_model": best["model_name"],
        "selection_rule": "Highest weighted F1-score, then highest accuracy.",
        "recommended_model": best["model_name"],
        "lstm": {
            "accuracy": lstm_metrics["accuracy"],
            "precision": lstm_metrics["precision"],
            "recall": lstm_metrics["recall"],
            "f1_score": lstm_metrics["f1_score"],
        },
        "bert": {
            "accuracy": bert_metrics["accuracy"],
            "precision": bert_metrics["precision"],
            "recall": bert_metrics["recall"],
            "f1_score": bert_metrics["f1_score"],
        },
    }

    with BEST_MODEL_PATH.open("w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=2, ensure_ascii=False)

    print("Model comparison complete")
    print(json.dumps(comparison, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
