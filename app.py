import csv
import json
import os
from pathlib import Path

from flask import Flask, render_template, request
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "25k_dataset.csv"
LABELS = {
    0: "Hate speech",
    1: "Offensive language",
    2: "Neither",
}

app = Flask(__name__, template_folder=str(BASE_DIR))
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024
MODEL_MODE = os.environ.get("HATE_SPEECH_MODEL", "logistic").strip().lower()
model_backend = None
model_name = None
vectorizer = None
model = None
tokenizer = None
device = None


def train_classifier():
    texts = []
    labels = []

    with DATASET_PATH.open(encoding="utf-8-sig", newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        if not reader.fieldnames or not {"tweet", "class"}.issubset(reader.fieldnames):
            raise RuntimeError(
                f"{DATASET_PATH.name} must contain 'tweet' and 'class' columns."
            )

        for row_number, row in enumerate(reader, start=2):
            text = (row.get("tweet") or "").strip()
            if not text:
                continue
            try:
                label = int(row["class"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid class label on row {row_number} of {DATASET_PATH.name}."
                ) from error
            if label not in LABELS:
                raise ValueError(
                    f"Unsupported class label {label} on row {row_number} "
                    f"of {DATASET_PATH.name}."
                )
            texts.append(text)
            labels.append(label)

    if set(labels) != set(LABELS):
        raise RuntimeError(
            f"{DATASET_PATH.name} must include examples for classes "
            f"{', '.join(str(label) for label in LABELS)}."
        )

    vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=2)
    features = vectorizer.fit_transform(texts)
    model = LogisticRegression(class_weight="balanced", max_iter=500)
    model.fit(features, labels)
    return vectorizer, model


if MODEL_MODE == "logistic":
    vectorizer, model = train_classifier()
    model_backend = "classical"
    model_name = "Balanced logistic regression"
elif MODEL_MODE == "best":
    selection_path = BASE_DIR / "artifacts" / "best_model.json"
    if not selection_path.is_file():
        raise FileNotFoundError(
            "No evaluated best-model selection is available. Run "
            "`python evaluate_models.py` and `python evaluate_transformers.py` first."
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    model_name = selection["name"]
    model_backend = selection["backend"]
    artifact_path = BASE_DIR / selection["artifact"]
    if model_backend == "classical":
        vectorizer, model = joblib.load(artifact_path)
    elif model_backend == "transformer":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(
            artifact_path, local_files_only=True
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            artifact_path, local_files_only=True
        ).to(device)
        model.eval()
        if model.config.num_labels != len(LABELS):
            raise RuntimeError(
                f"The selected model must have {len(LABELS)} output labels."
            )
    else:
        raise ValueError(f"Unsupported model backend in {selection_path}: {model_backend}")
else:
    raise ValueError(
        "HATE_SPEECH_MODEL must be either 'logistic' or 'best'."
    )

print(f"Loaded {model_name} with the {model_backend} backend.")


@app.route("/")
def home():
    return render_template("index.html", model_name=model_name)


@app.route("/predict", methods=["POST"])
def predict():
    tweet = request.form.get("tweet", "").strip()
    if not tweet:
        return render_template(
            "index.html",
            model_name=model_name,
            error="Enter some text before running the analysis.",
        ), 400
    if len(tweet) > 500:
        return render_template(
            "index.html",
            model_name=model_name,
            error="Keep the text to 500 characters or fewer.",
        ), 400

    if model_backend == "transformer":
        import torch

        inputs = tokenizer(
            tweet,
            max_length=128,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
        with torch.inference_mode():
            probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0]
        probabilities = probabilities.cpu().tolist()
    else:
        probabilities = model.predict_proba(vectorizer.transform([tweet]))[0]
    class_ids = (
        range(len(LABELS))
        if model_backend == "transformer"
        else model.classes_
    )
    prediction = {
        LABELS[int(label)]: round(float(probability) * 100, 1)
        for label, probability in zip(class_ids, probabilities)
    }
    winner = max(prediction, key=prediction.get)
    return render_template(
        "result.html",
        tweet=tweet,
        prediction=prediction,
        winner=winner,
        model_name=model_name,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
