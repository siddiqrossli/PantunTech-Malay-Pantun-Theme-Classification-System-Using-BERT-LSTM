# Pantun Theme Classification ML Training

Training workspace for dataset preparation, LSTM training, BERT-family
transformer training, and model comparison.

## Dataset

The source Excel dataset is saved as:

```text
dataset/1.xlsx
```

The current workbook uses the `Dataset ROS (Disyorkan)` sheet. The preprocessing
step trains on the full ROS-balanced dataset:

```text
Jenis Data = Asal + Duplikasi (ROS)
```

This uses real duplicated pantun rows for balancing, giving every theme class the
same number of records without placeholder synthetic text. The generated training
text places `Baris 3 (Maksud)` and `Baris 4 (Maksud)` before the full pantun so
the models focus more strongly on the meaning lines.

The preprocessing script generates:

```text
cleaned_pantun_dataset.csv
```

## Install Requirements

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run Training Pipeline

```bash
python preprocess_dataset.py
python train_lstm.py
python train_bert.py
python evaluate_models.py
```

## Scripts

- `preprocess_dataset.py` reads the Excel file, validates columns, cleans text,
  and saves `cleaned_pantun_dataset.csv`.
- `train_lstm.py` trains and saves the Keras LSTM model, tokenizer, label
  encoder, and metrics.
- `train_bert.py` supports BERT-family checkpoints. The best current artifact
  uses `mesolitica/bert-base-standard-bahasa-cased` fine-tuned on GPU with mixed
  precision and early stopping. If CUDA is unavailable, it falls back to a hybrid
  BERT embedding and TF-IDF classifier.
- `evaluate_models.py` compares LSTM and BERT by weighted F1-score, then
  accuracy.

## Outputs

- LSTM artifacts: `../backend/models/lstm/`
- BERT artifacts: `../backend/models/bert/`
- Metrics: `../backend/models/metrics/`
