import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import sklearn
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evaluate_models import (
    ARTIFACTS_DIR,
    LABELS,
    SEED,
    calculate_metrics,
    load_dataset,
    split_dataset,
)


MODELS = {
    "DistilBERT": {
        "repo": "distilbert/distilbert-base-uncased",
        "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
        "folder": "distilbert",
    },
    "RoBERTa": {
        "repo": "FacebookAI/roberta-base",
        "revision": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
        "folder": "roberta",
    },
}
LABEL_NAMES = {
    0: "Hate speech",
    1: "Offensive language",
    2: "Neither",
}
MAX_LENGTH = 128
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(texts, labels, tokenizer, shuffle, seed):
    encoded = tokenizer(
        texts,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    dataset = TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
        torch.tensor(labels, dtype=torch.long),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def predict(model, data_loader, device):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for input_ids, attention_mask, _ in data_loader:
            outputs = model(
                input_ids=input_ids.to(device, non_blocking=True),
                attention_mask=attention_mask.to(device, non_blocking=True),
            )
            predictions.extend(outputs.logits.argmax(dim=-1).cpu().tolist())
    return predictions


def train_model(display_name, config, split, device, epochs, output_root):
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(
        config["repo"], revision=config["revision"]
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        config["repo"],
        revision=config["revision"],
        num_labels=len(LABELS),
        id2label=LABEL_NAMES,
        label2id={name: label for label, name in LABEL_NAMES.items()},
        attn_implementation="eager",
    ).to(device)
    model.config.use_cache = False

    train_loader = make_loader(
        split["train_texts"],
        split["train_labels"],
        tokenizer,
        shuffle=True,
        seed=SEED,
    )
    validation_loader = make_loader(
        split["validation_texts"],
        split["validation_labels"],
        tokenizer,
        shuffle=False,
        seed=SEED,
    )
    test_loader = make_loader(
        split["test_texts"],
        split["test_labels"],
        tokenizer,
        shuffle=False,
        seed=SEED,
    )

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(LABELS),
        y=np.asarray(split["train_labels"]),
    )
    loss_function = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    total_steps = len(train_loader) * epochs
    warmup_steps = max(1, int(total_steps * 0.1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(
            (step + 1) / warmup_steps,
            max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps)),
        ),
    )
    use_cuda_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)
    checkpoint_dir = output_root / config["folder"]
    best_validation_f1 = -1.0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_cuda_amp,
            ):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits
                loss = loss_function(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.detach().item())

        validation_predictions = predict(model, validation_loader, device)
        validation_metrics = calculate_metrics(
            split["validation_labels"], validation_predictions
        )
        average_loss = running_loss / len(train_loader)
        print(
            f"{display_name} epoch {epoch}/{epochs}: "
            f"loss={average_loss:.4f}, "
            f"validation_macro_f1={validation_metrics['macro_f1']:.4f}"
        )
        if validation_metrics["macro_f1"] > best_validation_f1:
            best_validation_f1 = validation_metrics["macro_f1"]
            best_epoch = epoch
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(checkpoint_dir, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint_dir)

    del (
        model,
        optimizer,
        scheduler,
        loss_function,
        scaler,
        train_loader,
        validation_loader,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir, local_files_only=True, attn_implementation="eager"
    ).to(device)
    test_predictions = predict(best_model, test_loader, device)
    test_metrics = calculate_metrics(split["test_labels"], test_predictions)
    result = {
        "name": display_name,
        "backend": "transformer",
        "validation_macro_f1": best_validation_f1,
        "best_epoch": best_epoch,
        "test": test_metrics,
        "artifact": str(checkpoint_dir.relative_to(ARTIFACTS_DIR.parent)),
    }
    del best_model, test_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune and fairly evaluate DistilBERT and RoBERTa."
    )
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    classical_results_path = ARTIFACTS_DIR / "classical_results.json"
    if not classical_results_path.is_file():
        raise FileNotFoundError(
            "Run `python evaluate_models.py` first to create the classical "
            "validation results and app artifact."
        )

    set_seed(SEED)
    texts, labels = load_dataset()
    split = split_dataset(texts, labels)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Device: {device}; rows: train={len(split['train_texts'])}, "
        f"validation={len(split['validation_texts'])}, "
        f"test={len(split['test_texts'])}"
    )
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    output_root = ARTIFACTS_DIR / "transformers"
    output_root.mkdir(parents=True, exist_ok=True)
    transformer_results = []
    for display_name, config in MODELS.items():
        print(f"\nFine-tuning {display_name} ({config['repo']}@{config['revision']})")
        transformer_results.append(
            train_model(display_name, config, split, device, args.epochs, output_root)
        )

    classical_results = json.loads(classical_results_path.read_text(encoding="utf-8"))
    candidates = [
        {
            "name": name,
            "backend": "classical",
            "validation_macro_f1": result["validation"]["macro_f1"],
            "test": result["test"],
            "artifact": classical_results["best_classical_model"]["artifact"],
        }
        for name, result in classical_results["models"].items()
    ]
    candidates.extend(transformer_results)
    best = max(candidates, key=lambda result: result["validation_macro_f1"])

    report = {
        "seed": SEED,
        "dataset_rows": len(texts),
        "split_rows": {
            "train": len(split["train_texts"]),
            "validation": len(split["validation_texts"]),
            "test": len(split["test_texts"]),
        },
        "transformer_settings": {
            "epochs": args.epochs,
            "batch_size": BATCH_SIZE,
            "max_length": MAX_LENGTH,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "class_weighted_loss": True,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "sklearn_version": sklearn.__version__,
            "device": str(device),
            "seed": SEED,
            "model_revisions": {
                name: f"{config['repo']}@{config['revision']}"
                for name, config in MODELS.items()
            },
        },
        "models": candidates,
        "best_model": best,
    }
    results_path = ARTIFACTS_DIR / "model_results.json"
    results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    best_model_path = ARTIFACTS_DIR / "best_model.json"
    best_model_path.write_text(json.dumps(best, indent=2), encoding="utf-8")

    print("\nFinal test-set comparison (winner selected on validation macro-F1):")
    print("Model | Accuracy | Macro precision | Macro recall | Macro F1")
    for result in candidates:
        metrics = result["test"]
        print(
            f"{result['name']} | {metrics['accuracy']:.4f} | "
            f"{metrics['macro_precision']:.4f} | "
            f"{metrics['macro_recall']:.4f} | {metrics['macro_f1']:.4f}"
        )
    print(
        f"\nSelected for interactive demo: {best['name']} "
        f"(validation macro-F1={best['validation_macro_f1']:.4f})"
    )
    print(f"Saved report to {results_path}")
    print(f"Saved selection to {best_model_path}")


if __name__ == "__main__":
    main()
