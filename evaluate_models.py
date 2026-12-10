import csv
import json
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
import joblib


DATASET_PATH = Path(__file__).resolve().with_name("25k_dataset.csv")
ARTIFACTS_DIR = Path(__file__).resolve().with_name("artifacts")
LABELS = (0, 1, 2)
SEED = 42


def load_dataset():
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
    return texts, labels


def split_dataset(texts, labels):
    train_validation_texts, test_texts, train_validation_labels, test_labels = (
        train_test_split(
            texts,
            labels,
            test_size=0.2,
            random_state=SEED,
            stratify=labels,
        )
    )
    train_texts, validation_texts, train_labels, validation_labels = train_test_split(
        train_validation_texts,
        train_validation_labels,
        test_size=0.1,
        random_state=SEED,
        stratify=train_validation_labels,
    )
    return {
        "train_texts": train_texts,
        "train_labels": train_labels,
        "validation_texts": validation_texts,
        "validation_labels": validation_labels,
        "test_texts": test_texts,
        "test_labels": test_labels,
    }


def calculate_metrics(actual, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual,
        predicted,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


def main():
    texts, labels = load_dataset()
    split = split_dataset(texts, labels)
    print(f"Dataset: {len(texts)} labeled rows")
    print(
        "Split: stratified train/validation/test = "
        f"{len(split['train_texts'])}/{len(split['validation_texts'])}/"
        f"{len(split['test_texts'])}, random_state={SEED}"
    )

    vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=2)
    train_features = vectorizer.fit_transform(split["train_texts"])
    validation_features = vectorizer.transform(split["validation_texts"])
    test_features = vectorizer.transform(split["test_texts"])

    models = (
        ("MultinomialNB", MultinomialNB()),
        ("One-vs-Rest MultinomialNB", OneVsRestClassifier(MultinomialNB())),
        (
            "Balanced logistic regression",
            LogisticRegression(class_weight="balanced", max_iter=500),
        ),
    )

    results = {
        "seed": SEED,
        "dataset_rows": len(texts),
        "split_rows": {
            "train": len(split["train_texts"]),
            "validation": len(split["validation_texts"]),
            "test": len(split["test_texts"]),
        },
        "models": {},
    }
    best_model = None
    for name, model in models:
        model.fit(train_features, split["train_labels"])
        validation_predictions = model.predict(validation_features)
        test_predictions = model.predict(test_features)
        validation_metrics = calculate_metrics(
            split["validation_labels"], validation_predictions
        )
        test_metrics = calculate_metrics(split["test_labels"], test_predictions)
        print(
            f"{name}: validation_macro_f1={validation_metrics['macro_f1']:.4f}, "
            f"test_accuracy={test_metrics['accuracy']:.4f}, "
            f"test_macro_precision={test_metrics['macro_precision']:.4f}, "
            f"test_macro_recall={test_metrics['macro_recall']:.4f}, "
            f"test_macro_f1={test_metrics['macro_f1']:.4f}"
        )
        results["models"][name] = {
            "validation": validation_metrics,
            "test": test_metrics,
        }
        if (
            best_model is None
            or validation_metrics["macro_f1"] > best_model["validation_macro_f1"]
        ):
            best_model = {
                "name": name,
                "validation_macro_f1": validation_metrics["macro_f1"],
                "estimator": model,
            }

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    classical_model_path = ARTIFACTS_DIR / "best_classical_model.joblib"
    joblib.dump((vectorizer, best_model["estimator"]), classical_model_path)
    results["best_classical_model"] = {
        "name": best_model["name"],
        "validation_macro_f1": best_model["validation_macro_f1"],
        "artifact": str(classical_model_path.relative_to(DATASET_PATH.parent)),
    }
    results_path = ARTIFACTS_DIR / "classical_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved metrics to {results_path}")
    print(f"Saved best validation model to {classical_model_path}")


if __name__ == "__main__":
    main()
