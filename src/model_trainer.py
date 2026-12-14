import numpy as np
import pandas as pd
import torch
from typing import Dict, Tuple
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def prepare_tokenizer(model_name: str):
    """
    Mengambil Pre-trained Tokenizer bawaan model dari Hugging Face Hub.
    """
    return AutoTokenizer.from_pretrained(model_name)


def compute_metrics(eval_pred) -> Dict[str, float]:
    """
    Fungsi komputasi metrik evaluasi F1-Macro, Accuracy, Precision, dan Recall
    yang dipanggil otomatis oleh Hugging Face Trainer pada akhir epoch.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)

    precision, recall, f1_macro, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    acc = accuracy_score(labels, predictions)

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "precision": precision,
        "recall": recall,
    }


def train_model(
    model_checkpoint: str,
    train_csv_path: str,
    val_csv_path: str,
    output_dir: str,
    epochs: int = 5,
    batch_size: int = 8,
    learning_rate: float = 3e-5,
) -> Tuple[Trainer, AutoTokenizer]:
    """
    Melakukan proses pelatihan Fine-Tuning secara Apple-to-Apple
    menggunakan Hugging Face Trainer.
    """
    tokenizer = prepare_tokenizer(model_checkpoint)

    def _tokenize_sentence_pair(examples):
        # Pasangan tokenisasi: [CLS] Aspek [SEP] Teks Ulasan [SEP]
        return tokenizer(
            examples["aspect"],
            examples["comment_normalized"],
            max_length=128,
            padding="max_length",
            truncation=True,
        )

    # Load pandas CSV ke Hugging Face Dataset
    train_dataset = Dataset.from_pandas(pd.read_csv(train_csv_path)).map(
        _tokenize_sentence_pair, batched=True
    )
    val_dataset = Dataset.from_pandas(pd.read_csv(val_csv_path)).map(
        _tokenize_sentence_pair, batched=True
    )

    # Load model klasifikasi 3 kelas
    model = AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint, num_labels=3
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),  # Mixed precision jika GPU mendukung
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",  # Acuan pemilihan checkpoint terbaik
        greater_is_better=True,
        logging_dir=f"{output_dir}/logs",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print(f"[MODEL TRAINER] Memulai Fine-Tuning model: {model_checkpoint}")
    trainer.train()

    # Simpan model dan tokenizer terbaik
    best_model_path = f"{output_dir}/best_model"
    trainer.save_model(best_model_path)
    tokenizer.save_pretrained(best_model_path)
    print(
        "[MODEL TRAINER] Model terbaik berhasil disimpan di: "
        f"{best_model_path}"
    )

    return trainer, tokenizer
