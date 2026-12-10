# Hate Speech Detection on Twitter

An NLP-based classification project exploring three categories: **Hate Speech**, **Offensive Language**, and **Neither**. It compares multiple machine learning approaches (Naive Bayes, RoBERTa, DistilBERT) and includes a Flask demo for trying a lightweight text classifier locally.

> University project (team of 6) | M.Sc. Project Management & Data Science, HTW Berlin | CRISP-DM methodology

## Project Overview

This project follows the CRISP-DM methodology to explore hate speech classification. Tweets were labeled and used to compare several models. The repository includes notebook experiments and a local Flask demo trained from the included labeled dataset.

## Model Comparison

All five models use the same stratified train/validation/test split of `25k_dataset.csv` (24,783 rows; seed 42): 17,843 / 1,983 / 4,957 examples. Macro precision, recall, and F1 give equal weight to all three classes. The winner is selected using validation macro-F1; the test set is held out for final reporting only.

| Model | Validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 |
|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 61.0% | 87.6% | 76.8% | 59.2% | 61.8% |
| One-vs-Rest Naive Bayes | 61.4% | 87.7% | 76.9% | 60.5% | 63.2% |
| Balanced logistic regression | 73.6% | 89.1% | 72.6% | 77.5% | 74.8% |
| DistilBERT (best epoch 2) | **79.5%** | 91.4% | **77.5%** | **78.8%** | **78.1%** |
| RoBERTa (best epoch 2) | 77.7% | **91.5%** | 77.4% | 77.7% | 77.5% |

DistilBERT is selected for the interactive demo because it achieved the highest validation macro-F1; RoBERTa has marginally higher test accuracy, but lower macro-F1. These are one seeded holdout evaluation, not a multi-seed estimate. The older notebook prototypes and their previously reported percentages are not the source of these results.

The dataset is imbalanced (1,430 hate-speech, 19,190 offensive-language, and 4,163 neither examples). Accuracy alone therefore hides poor minority-class recall; for example, the Naive Bayes holdout recall for hate speech is 10.8%, compared with 48.3% for the class-balanced logistic regression baseline.

## Repository Structure

```
hatespeech_detection/
|
├── app.py                         # Flask app; lightweight baseline or selected model
├── evaluate_models.py             # Shared data split and sklearn model evaluation
├── evaluate_transformers.py       # Fine-tunes/evaluates DistilBERT and RoBERTa
├── requirements-transformers.txt  # Pinned transformer evaluation dependencies
├── index.html                     # Input form
├── result.html                    # Classification results page
├── static/style.css               # Responsive app styling
├── test_app.py                    # Flask demo tests
├── requirements.txt               # Minimal dependencies for the local demo
|
├── modelling.ipynb                # Core notebook: preprocessing, DistilBERT fine-tuning,
|                                  # feature engineering, grid search, evaluation
├── bayesnaiveclass.ipynb          # Naive Bayes classifier experiments with TF-IDF
├── Roberta_class.ipynb            # RoBERTa transformer-based classification
├── palestine_hatespeech.ipynb     # Topic-specific analysis (Palestine/Israel tweets)
|
├── naive_bayes_model.pkl          # Notebook model artifact
├── one_vs_rest_classifier.pkl     # Notebook One-vs-Rest artifact
|
├── 25k_dataset.csv                # Full 25k tweet dataset
├── train_dataset.csv              # Train split
├── test_dataset.csv               # Test split
|
└── README.md
```

## Models

### Naive Bayes (notebook baseline)

A Multinomial Naive Bayes classifier explored in the notebooks. The local Flask demo trains a class-balanced logistic regression model from the included dataset and displays relative scores for all three categories.

### DistilBERT

`evaluate_transformers.py` fine-tunes `distilbert-base-uncased` as a three-class classifier on the shared train split. The older `modelling.ipynb` uses a separate sentence-embedding prototype and is not the source of the reported fine-tuning metrics.

### RoBERTa

`evaluate_transformers.py` fine-tunes `roberta-base` with the same split, sequence length, batch size, class-weighted loss, and epoch-selection rule as DistilBERT.

## Deployment

- **Flask web app:** Local demo for trying logistic regression or the validation-selected DistilBERT model after evaluation.
- **Transformer models:** Fine-tuned checkpoints and evaluation artifacts are generated locally under the ignored `artifacts/` directory.

## Data

The project uses multiple CSV datasets derived from ~25,000 tweets. The data pipeline includes:

1. **Collection:** Tweets gathered via the Twitter API (using Tweepy), with a focus on the Palestine/Israel topic.
2. **Labeling:** Classification into Hate Speech (0), Offensive Language (1), or Neither (2).
3. **Preprocessing:** Lowercasing, URL/mention removal, spelling correction, emoji-to-text conversion, hashtag cleaning, and class balancing by downsampling in the DistilBERT notebook experiment.
4. **Splitting:** Stratified 72/8/20 train/validation/test split (seed 42) for the reported evaluation. The transformer run uses the original imbalanced dataset with class-weighted loss; the notebook's separate downsampled prototype is not used for these metrics.

## Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/Aylin1/hatespeech_detection.git
cd hatespeech_detection
python -m pip install -r requirements.txt
```

### Running the Web App

```bash
python app.py
```

On startup, the app trains a lightweight class-balanced logistic regression model from the included `25k_dataset.csv`; no separate model or vectorizer download is required. Open `http://127.0.0.1:5000`, choose one of the sample texts or enter up to 500 characters, then review the model's relative scores.

This is an educational baseline, not a reliable moderation system or a decision-making tool. Language classifiers can misread context, dialect, humor, and quoted speech.

### Running the Web App Tests

```bash
python -m unittest
```

### Reproducing the Model Comparison

```bash
python -m pip install -r requirements-transformers.txt
python evaluate_models.py
python evaluate_transformers.py
```

This downloads pinned pretrained model revisions and evaluates all five models on shared stratified train/validation/test splits. Transformer training uses three epochs, max sequence length 128, batch size 8, AdamW learning rate `2e-5`, weight decay `0.01`, and class-weighted cross-entropy. The best epoch and model are selected by validation macro-F1; final metrics use the untouched test split. Results and the selected local checkpoint are saved under the ignored `artifacts/` directory. The recorded transformer run used PyTorch 2.11.0+cu128, Transformers 5.27.0, scikit-learn 1.10.0, and an NVIDIA RTX 4070 Laptop GPU. Exact model revisions and metrics are saved in `artifacts/model_results.json`.

To try the model selected by validation macro-F1 in the interactive app:

```powershell
$env:HATE_SPEECH_MODEL = "best"
python app.py
```

Open `http://127.0.0.1:5000` and try one of the sample texts or enter up to 500 characters. The interface displays the active model and relative scores for each category. By default, `python app.py` runs the lightweight logistic-regression demo without loading transformer dependencies.

### Running the Notebooks

```bash
jupyter notebook modelling.ipynb        # Core pipeline with DistilBERT
jupyter notebook Roberta_class.ipynb    # RoBERTa experiments
jupyter notebook bayesnaiveclass.ipynb  # Naive Bayes baseline
```

## Tech Stack

- **Backend:** Flask, joblib, scikit-learn
- **NLP/ML:** Naive Bayes, One-vs-Rest, TF-IDF, DistilBERT, RoBERTa (Hugging Face Transformers)
- **Deep Learning:** TensorFlow, Keras, PyTorch
- **Data:** pandas, NumPy, TextBlob, emoji, NLTK, imbalanced-learn
- **Visualization:** Matplotlib, Seaborn
- **Deployment:** Flask local demo
- **Frontend:** HTML (Jinja2 templates)

## License

This project is for academic and research purposes.
