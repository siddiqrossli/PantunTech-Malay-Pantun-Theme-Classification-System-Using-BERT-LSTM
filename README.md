<div align="center">

# PantunTech: Malay Pantun Theme Classification

Classifies traditional Malay pantun into six themes and compares a BiLSTM model against a fine-tuned BERT model.

<img src="https://skillicons.dev/icons?i=py,tensorflow,pytorch,sklearn,fastapi,nextjs" alt="Python, TensorFlow, PyTorch, scikit-learn, FastAPI, Next.js" />

</div>

## Overview

A pantun is a four-line Malay poem: the first two lines set a scene and the last two carry the meaning. PantunTech reads a pantun and predicts its theme. Two models are trained on the same data, a deep learning baseline (BiLSTM) and a transformer (BERT), and the better one is picked automatically by weighted F1-score.

This repository contains the machine learning pipeline: dataset, preprocessing, training and model comparison. It was built for the CSC575 course at UiTM.

## Themes

| Theme | English |
| :--- | :--- |
| Agama & Spiritual | Religion and spirituality |
| Budi & Adab | Kindness and manners |
| Cinta & Kasih Sayang | Love and affection |
| Jenaka | Humour |
| Nasihat & Moral | Advice and morals |
| Peribahasa & Kiasan | Proverbs and figurative sayings |

## Features

- **Dataset preparation:** reads the Excel source, checks the required columns, drops incomplete rows, cleans the text while keeping Malay words, and writes `cleaned_pantun_dataset.csv`.
- **Balanced classes:** 12,678 records, 2,113 per theme, using random oversampling (ROS) of real pantun rather than synthetic text.
- **Meaning-first input:** lines 3 and 4 (the meaning) are placed before the full pantun so the models focus on them.
- **BiLSTM model:** Keras tokenizer, 120-token sequences, bidirectional LSTM with dropout.
- **BERT model:** fine-tunes a BERT-family checkpoint on GPU with mixed precision, early stopping and class weights. Without a GPU it falls back to a BERT embedding and TF-IDF classifier.
- **Model comparison:** compares both models by weighted F1-score, then accuracy, and saves the winner to `best_model.json`.
- **Evaluation:** accuracy, precision, recall and F1-score saved for each model.

## Tech stack

| Area | Tools |
| :--- | :--- |
| Language | Python |
| Deep learning | TensorFlow / Keras (BiLSTM), PyTorch with Hugging Face Transformers (BERT) |
| Machine learning | scikit-learn |
| Data | pandas, NumPy, openpyxl |
| App (launcher) | FastAPI back end and Next.js front end, started by `app.py` |

## Getting started

### Prerequisites

- Python 3.10
- An NVIDIA GPU with CUDA is recommended for BERT fine-tuning

### Install

```bash
git clone https://github.com/siddiqrossli/PantunTech-Malay-Pantun-Theme-Classification-System-Using-BERT-LSTM.git
cd PantunTech-Malay-Pantun-Theme-Classification-System-Using-BERT-LSTM/ml_training

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Train and compare the models

Run the scripts in order from `ml_training/`:

```bash
python preprocess_dataset.py   # clean the dataset
python train_lstm.py           # train the BiLSTM
python train_bert.py           # fine-tune BERT
python evaluate_models.py      # pick the best model
```

Trained models and metrics are written to `backend/models/` (`lstm/`, `bert/` and `metrics/`).

The BERT script can be tuned with environment variables such as `BERT_MODEL_NAME`, `BERT_FINE_TUNE_EPOCHS` and `BERT_MAX_LEN`.

### Run the web app

`app.py` starts the FastAPI back end on `http://127.0.0.1:8000` and the Next.js front end on `http://localhost:3000` together:

```bash
python app.py
```

It expects `backend/` and `frontend/` folders in the project root, which are not part of this repository.

## Project structure

```text
.
├── app.py                          # Starts the back end and front end together
├── run.ps1                         # Windows launcher script
├── scope.md                        # Project scope and phase checklist
└── ml_training/
    ├── dataset/1.xlsx              # Source pantun dataset
    ├── cleaned_pantun_dataset.csv  # Output of preprocessing
    ├── preprocess_dataset.py
    ├── train_lstm.py
    ├── train_bert.py
    ├── evaluate_models.py
    ├── requirements.txt
    └── README.md                   # Training notes
```

## Author

**Muhamad Siddiq Rossli** · [Portfolio](https://siddiqrossli.vercel.app/) · [GitHub](https://github.com/siddiqrossli)
