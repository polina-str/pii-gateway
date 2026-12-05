"""
Baseline NER training script for PII Gateway.
Trains cointegrated/rubert-tiny2 on wikiann/ru with optional sample limit.
"""

from pathlib import Path
import random
import numpy as np
import torch
import mlflow
import evaluate
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)
from loguru import logger
import typer

from pii_gateway.config import MODELS_DIR

app = typer.Typer()

LABEL_LIST = [
    "O", "B-PER", "I-PER", "B-ORG", "I-ORG",
    "B-LOC", "I-LOC", "B-PASSPORT", "I-PASSPORT",
    "B-INN", "I-INN", "B-SNILS", "I-SNILS",
    "B-PHONE", "I-PHONE",
]
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
MODEL_NAME = "cointegrated/rubert-tiny2"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tokenize_and_align_labels(examples, tokenizer):
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        max_length=160,
        is_split_into_words=True,
    )
    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        prev_idx = None
        label_ids = []
        for idx in word_ids:
            if idx is None:
                label_ids.append(-100)
            elif idx != prev_idx:
                label_ids.append(label[idx])
            else:
                label_ids.append(-100)
            prev_idx = idx
        labels.append(label_ids)
    tokenized["labels"] = labels
    return tokenized


def compute_metrics(p):
    seqeval = evaluate.load("seqeval")
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)
    true_preds = [
        [LABEL_LIST[p] for (p, l) in zip(pred, lab) if l != -100]
        for pred, lab in zip(predictions, labels)
    ]
    true_labels = [
        [LABEL_LIST[l] for (p, l) in zip(pred, lab) if l != -100]
        for pred, lab in zip(predictions, labels)
    ]
    res = seqeval.compute(predictions=true_preds, references=true_labels)
    return {
        "f1": res["overall_f1"],
        "precision": res["overall_precision"],
        "recall": res["overall_recall"],
    }


@app.command()
def main(
    max_samples: int = typer.Option(300, help="Max samples per split (for quick local testing)"),
    epochs: int = typer.Option(1, help="Number of training epochs"),
    batch_size: int = typer.Option(16, help="Batch size (reduce for CPU)"),
    lr: float = typer.Option(3e-5, help="Learning rate"),
    output_dir: Path = typer.Option(MODELS_DIR / "pii_ner_baseline", help="Where to save the model"),
):
    """
    Train baseline NER model on wikiann/ru dataset.
    """
    set_seed(42)
    
    logger.info(f"Loading wikiann/ru (max {max_samples} samples per split)...")
    wikiann = load_dataset("unimelb-nlp/wikiann", "ru")
    
    train_ds = wikiann["train"].shuffle(seed=42).select(
        range(min(max_samples, len(wikiann["train"])))
    )
    val_ds = wikiann["validation"].shuffle(seed=42).select(
        range(min(max_samples, len(wikiann["validation"])))
    )
    
    train_ds = train_ds.remove_columns(["langs", "spans"])
    val_ds = val_ds.remove_columns(["langs", "spans"])

    # Перемэппинг лейблов wikiann в наш LABEL_LIST
    wiki_label_names = wikiann["train"].features["ner_tags"].feature.names
    
    def remap_labels(example):
        example["ner_tags"] = [LABEL2ID[wiki_label_names[t]] for t in example["ner_tags"]]
        return example

    train_ds = train_ds.map(remap_labels)
    val_ds = val_ds.map(remap_labels)

    # Токенизация
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok_train = train_ds.map(
        lambda x: tokenize_and_align_labels(x, tokenizer), batched=True
    )
    tok_val = val_ds.map(
        lambda x: tokenize_and_align_labels(x, tokenizer), batched=True
    )

    # Модель
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # MLflow
    mlflow.set_experiment("pii-gateway-ner-local")
    with mlflow.start_run(
        run_name=f"baseline-samples{max_samples}-epochs{epochs}"
    ) as run:
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_steps=10,
            learning_rate=lr,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=epochs,
            weight_decay=0.01,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            report_to="none",
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tok_train,
            eval_dataset=tok_val,
            processing_class=tokenizer,
            data_collator=DataCollatorForTokenClassification(tokenizer),
            compute_metrics=compute_metrics,
        )

        logger.info(f"Starting training: {epochs} epochs, {max_samples} samples...")
        trainer.train()
        eval_metrics = trainer.evaluate()

        # Логирование в MLflow
        mlflow.log_params({
            "model_name": MODEL_NAME,
            "max_samples": max_samples,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "train_size": len(tok_train),
            "val_size": len(tok_val),
        })
        mlflow.log_metrics(eval_metrics)

        # Сохранение модели
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        mlflow.log_artifacts(str(output_dir), artifact_path="model")

        logger.success(f"Training complete! Model saved to: {output_dir}")
        logger.info(f"MLflow run_id: {run.info.run_id}")
        logger.info(f"Eval metrics: {eval_metrics}")


if __name__ == "__main__":
    app()
