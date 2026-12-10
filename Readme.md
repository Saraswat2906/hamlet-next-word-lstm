# Next Word Prediction on Hamlet using LSTM

A TensorFlow/Keras stacked LSTM language model that predicts the next word in a sequence, trained on Shakespeare's Hamlet and served through a Streamlit web application.

**Live Application:** <https://lstmproject-bfsnenynt2gjazdhy39vqg.streamlit.app/>

---

## Overview

Text generation and autocomplete need a model that conditions on the words that came before. Fixed-window classifiers lose that context, and raw text cannot be fed to a network directly.

This project builds n-gram training sequences from `shakespeare-hamlet.txt` (NLTK Gutenberg corpus). A `Tokenizer` maps words to indices, and a two-layer LSTM with a softmax output predicts the next word from the preceding words.

The tokenizer and trained model are serialized and loaded by a Streamlit app. The app takes a phrase and returns the most likely next word.

---

## Architecture and Workflow

```text
Gutenberg corpus (shakespeare-hamlet.txt)
        |
        v
Tokenizer -> line-wise n-gram sequences -> pad_sequences (padding='pre')
        |
        v
Features: sequence[:-1]    Label: sequence[-1] (one-hot, num_classes=total_words)
        |
        v
Sequential: Input -> Embedding(total_words, 100) -> LSTM(150, return_sequences=True)
            -> Dropout(0.3) -> LSTM(100) -> Dense(total_words, softmax)
        |
        |--> Callbacks: TerminateOnNaN, SafeCheckpoint, CSVLogger, TensorBoard
        |--> Checkpoints and training state (model_record_LSTM/)
        |--> Exported model (next_word_lstm.h5) + tokenizer.pickle
        v
Streamlit Web App (app.py)
```

---

## Repository Structure

```text
.
├── .gitignore
├── app.py                          # Streamlit app for next word prediction
├── experiment.ipynb                # Data prep, LSTM training, checkpointing and inference test
├── hamlet.txt                      # Raw Hamlet text exported from the NLTK Gutenberg corpus
├── requirements.txt                # Project dependencies
└── model_record_LSTM/
    ├── tokenizer.pickle            # Fitted Tokenizer used by app.py
    ├── tokenizer.pkl               # Unused duplicate artifact name
    ├── training_logs/
    │   ├── state.json              # Resume state: next_epoch, best_val, wait
    │   ├── training_log.csv        # Per-epoch metrics written by CSVLogger
    │   └── tensorboard/            # TensorBoard train and validation event logs
    └── weights/
        ├── latest_checkpoint.keras # Latest model with optimizer state, used for resume
        └── next_word_lstm.h5       # Exported model loaded by app.py
```

---

## Implementation Details

### Data Preparation (`experiment.ipynb`)

- Downloads the `gutenberg` corpus with `nltk` and writes `shakespeare-hamlet.txt` to `hamlet.txt`.
- Lowercases the text and fits a `Tokenizer`. `total_words` is the vocabulary size plus 1.
- Builds n-gram sequences per line: for each line, every prefix of length 2 or more becomes a sample.
- Pads sequences to `max_sequence_len` with `padding='pre'`.
- Splits the last token off as the label, one-hot encodes it, and applies an 80/20 split with `random_state=42`.

### Model and Training (`experiment.ipynb`)

- `Sequential` model: `Embedding(total_words, 100)`, `LSTM(150, return_sequences=True)`, `Dropout(0.3)`, `LSTM(100)`, `Dense(total_words, activation='softmax')`.
- Compiled with `categorical_crossentropy`, `Adam(1e-3, clipnorm=1.0)`, metric `accuracy`.
- Trains up to `Total_Epochs=300` with `BATCH=32`, using the test split as validation data.
- Seed is fixed with `tf.keras.utils.set_random_seed(42)`.

### Checkpointing and Resume

- `SafeCheckpoint` is a custom callback. It saves `best_wt.keras` on improved `val_loss` and `latest_checkpoint.keras` every epoch.
- Writes `state.json` each epoch and stops training after `patience=30` epochs without improvement.
- With `resume=True`, training reloads `latest_checkpoint.keras` and continues from `state.json`.
- Supports local runs (`model_record_LSTM`) and Google Colab with Drive (`/content/drive/MyDrive/model_record_LSTM`).
- `TerminateOnNaN`, `CSVLogger` and `TensorBoard` run alongside it.

### Inference (`predict_next_word`)

- Converts the input text to token indices and keeps the last `max_sequence_len - 1` tokens if longer.
- Pads to `max_sequence_len - 1`, runs `model.predict`, and takes `argmax` over the softmax output.
- Maps the predicted index back to a word through `tokenizer.word_index`.
- `max_sequence_len` is recovered at runtime as `model.input_shape[1] + 1`.

### Web Application (`app.py`)

- Loads `model_record_LSTM/weights/next_word_lstm.h5` and `model_record_LSTM/tokenizer.pickle`.
- Takes a phrase in a `text_input` with the default `To be or not to`.
- The `Predict Next Word` button runs `predict_next_word` and displays the result.

---

## Application Interface

| Element               | Type         | Behavior                                  |
|-----------------------|--------------|-------------------------------------------|
| `Enter the sequence of Words` | `text_input` | Input phrase, default `To be or not to` |
| `Predict Next Word`   | Button       | Runs inference                            |
| `Next word`           | Output       | Most likely next word from the softmax    |

---

## Local Setup and Installation

1. Clone the repository:

```bash
git clone <https://github.com/Saraswat2906/hamlet-next-word-lstm.git>
cd hamlet-next-word-lstm
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app locally from the project root:

```bash
streamlit run app.py
```

4. (Optional) Retrain or inspect training logs:
   - Run `experiment.ipynb` locally or on Colab. It exports `tokenizer.pickle` and the model.
   - Launch TensorBoard:

```bash
tensorboard --logdir model_record_LSTM/training_logs/tensorboard
```

---

## Engineering Notes

- **Train/serve consistency:** `next_word_lstm.h5` and `tokenizer.pickle` must come from the same training run. A different tokenizer maps words to wrong indices.
- **Working directory:** Model paths are relative. Run `app.py` from the project root.
- **Deployment artifacts:** The app needs `next_word_lstm.h5` and `tokenizer.pickle` committed to the repository.
- **Environment:** Pin versions in `requirements.txt` so `.h5` and pickle files load across environments.

---
 

## Evaluation

### Streamlit Ouput
![Streamlit Output](image.png)

### Execution Flow of the Project
![Process flow](image-1.png)