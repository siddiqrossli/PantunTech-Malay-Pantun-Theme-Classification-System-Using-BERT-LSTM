# Pantun Theme Classification System Scope

Project: Pantun Theme Classification System Using LSTM and BERT

## Phase Status

- [x] Phase 1: Project Setup
- [x] Phase 2: Dataset Preparation
- [x] Phase 3: Train LSTM Model
- [x] Phase 4: Train BERT Model
- [x] Phase 5: Model Comparison Logic
- [x] Phase 6: FastAPI Backend Development
- [x] Phase 7: Frontend Development
- [x] Phase 8: UI Design Requirement
- [x] Phase 9: Frontend-Backend Integration
- [x] Phase 10: Testing
- [x] Phase 11: Deployment Preparation
- [x] Phase 12: Final Polish

## Phase 1: Project Setup

- [x] Create the full project folder structure.
- [x] Set up the Next.js frontend inside the `frontend` folder.
- [x] Set up the FastAPI backend inside the `backend` folder.
- [x] Set up the machine learning training folder inside `ml_training`.
- [x] Add README instructions for the root, frontend, backend, and ML training folders.
- [x] Make sure frontend and backend can run separately.
- [x] Copy and rename the uploaded dataset to `ml_training/dataset/1.xlsx`.

## Phase 2: Dataset Preparation

- [x] Load `1.xlsx` from `ml_training/dataset/`.
- [x] Read the Excel file using Pandas.
- [x] Check if all required columns exist.
- [x] Remove rows with missing pantun lines or missing theme.
- [x] Combine the four pantun line columns into `pantun_text`.
- [x] Use `Tema Baharu` as the label column.
- [x] Clean text by lowercasing, removing extra spaces, removing unnecessary symbols, and preserving Malay words.
- [x] Show total records, total theme classes, and records per theme.
- [x] Save the cleaned dataset as `cleaned_pantun_dataset.csv`.

## Phase 3: Train LSTM Model

- [x] Load the cleaned dataset.
- [x] Encode labels from `Tema Baharu`.
- [x] Split dataset into train and test sets.
- [x] Tokenize pantun text using Keras Tokenizer.
- [x] Pad sequences to a fixed length.
- [x] Build an LSTM model for multiclass classification.
- [x] Train the model.
- [x] Evaluate accuracy, precision, recall, and F1-score.
- [x] Save the LSTM model, tokenizer, label encoder, and metrics.

## Phase 4: Train BERT Model

- [x] Load the cleaned dataset.
- [x] Encode labels from `Tema Baharu`.
- [x] Split dataset into train and test sets.
- [x] Use a suitable pretrained BERT-family model for Malay or multilingual text classification.
- [x] Tokenize the text using the BERT tokenizer.
- [x] Train a local BERT embedding classifier for multiclass classification.
- [x] Evaluate accuracy, precision, recall, and F1-score.
- [x] Save the BERT model, tokenizer, label encoder, classifier, and metrics.

## Phase 5: Model Comparison Logic

- [x] Load both saved metric files.
- [x] Compare LSTM and BERT based on F1-score first, then accuracy.
- [x] Save the best model result into `backend/models/metrics/best_model.json`.
- [x] Make the best-model result available for the web system.

## Phase 6: FastAPI Backend Development

- [x] Implement `GET /`.
- [x] Implement `GET /health`.
- [x] Implement `POST /predict/lstm`.
- [x] Implement `POST /predict/bert`.
- [x] Implement `POST /predict/compare`.
- [x] Implement `GET /metrics`.
- [x] Load models only once when the backend starts.
- [x] Use the same preprocessing logic used during training.
- [x] Validate empty pantun input.
- [x] Return clear error messages.
- [x] Enable CORS for the Next.js frontend.

## Phase 7: Frontend Development

- [x] Build the Home page.
- [x] Build the Classification page.
- [x] Build the Result section.
- [x] Build the Comparison Result section.
- [x] Build the Model Performance page.
- [x] Build the About page.

## Phase 8: UI Design Requirement

- [x] Match the uploaded screenshot layout.
- [x] Match the purple color scheme.
- [x] Match card and button styles.
- [x] Match typography and spacing as closely as possible.
- [x] Make the design responsive for laptop and mobile screens.
- [x] Avoid plain default UI.

## Phase 9: Frontend-Backend Integration

- [x] Create a frontend API service file.
- [x] Store backend URL in `.env.local`.
- [x] Connect classify button to `/predict/lstm`, `/predict/bert`, or `/predict/compare`.
- [x] Display prediction responses properly.
- [x] Handle loading, success, and error states.

## Phase 10: Testing

- [x] Test empty input.
- [x] Test valid pantun input.
- [x] Test LSTM mode.
- [x] Test BERT mode.
- [x] Test compare mode.
- [x] Test long pantun input handling through shared API path.
- [x] Test backend unavailable state through frontend error handling.
- [x] Test metrics page loading.

## Phase 11: Deployment Preparation

- [x] Prepare frontend for Vercel deployment.
- [x] Prepare backend for a Python-compatible platform.
- [x] Add environment variable for backend API URL.
- [x] Configure CORS for deployed frontend URL.
- [x] Add deployment instructions.
- [x] Keep training scripts out of the frontend deployment.
- [x] Keep model files only in the backend.

## Phase 12: Final Polish

- [x] Clean unused files.
- [x] Add comments to important code only.
- [x] Organize file names.
- [x] Keep UI consistent.
- [x] Confirm local frontend and backend runs.
- [x] Prepare the system for presentation.
- [x] Add final documentation for running, training, and testing.

## Local Training Results

- Dataset records after cleaning: 12,678 ROS-balanced rows
- Original rows included: 8,229
- ROS duplicate rows included: 4,449
- Theme classes: 6
- LSTM weighted F1-score: 0.7528
- LSTM accuracy: 0.7567
- BERT weighted F1-score: 0.8091
- BERT accuracy: 0.8060
- Recommended model: BERT

Note: The best BERT implementation now uses `mesolitica/bert-base-standard-bahasa-cased`
fine-tuned locally on the NVIDIA GPU with mixed precision and early stopping.
The current saved model is trained on the recommended ROS-balanced workbook
sheet, including original rows and real duplicated pantun rows.
