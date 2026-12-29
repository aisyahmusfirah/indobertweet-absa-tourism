import numpy as np
import pandas as pd
import torch
from typing import Dict, Tuple
from datasets import Dataset
from transformers import (
    AutoConfig,
    AutoTokenizer,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def prepare_tokenizer(model_name: str):
    """
    Mengambil Pre-trained Tokenizer bawaan model dari Hugging Face Hub.
    """
    return AutoTokenizer.from_pretrained(model_name)


def load_pretrained_classifier(model_checkpoint: str):
    """
    Memuat checkpoint resmi IndoBERTweet/IndoBERT sebagai classifier 3 kelas.

    Kedua checkpoint masih berupa pytorch_model.bin format lama (bukan
    safetensors/zipfile). PyTorch baru menolak format itu saat
    weights_only=True, dan sebagian versi Transformers tidak meneruskan
    weights_only=False ke pemanggilan load_state_dict kedua di dalam
    from_pretrained, sehingga error tetap muncul. Karena itu weights
    dimuat manual sekali di sini (hanya dari repo resmi/terpercaya),
    lalu diserahkan sebagai state_dict agar from_pretrained tidak perlu
    membaca file checkpoint lagi. Transformers versi baru melarang
    state_dict digabung dengan nama model, jadi config dimuat terpisah
    dan nama model diisi None. Kelas konkret BertForSequenceClassification
    dipakai (bukan AutoModel...) karena kelas Auto tidak menerima None;
    kedua model penelitian ini memang berarsitektur BERT.
    """
    checkpoint_file = hf_hub_download(
        repo_id=model_checkpoint, filename="pytorch_model.bin"
    )
    state_dict = torch.load(
        checkpoint_file, map_location="cpu", weights_only=False
    )
    config = AutoConfig.from_pretrained(model_checkpoint)
    config.num_labels = 3
    config.id2label = {0: "Negatif", 1: "Netral", 2: "Positif"}
    config.label2id = {"Negatif": 0, "Netral": 1, "Positif": 2}
    return BertForSequenceClassification.from_pretrained(
        None,
        config=config,
        state_dict=state_dict,
        weights_only=False,
    )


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

    # Load model klasifikasi 3 kelas (lihat load_pretrained_classifier
    # untuk alasan weights dimuat manual dari checkpoint format lama).
    model = load_pretrained_classifier(model_checkpoint)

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
        # logging_dir sudah dihapus di Transformers v5 (hanya untuk
        # TensorBoard, dan report_to="none" di bawah mematikannya).
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        # Transformers v5: argumen tokenizer= diganti processing_class=
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print(f"[MODEL TRAINER] Memulai Fine-Tuning model: {model_checkpoint}")
    trainer.train()

    # Simpan riwayat loss dan metrik validasi setiap epoch ke CSV
    history_path = f"{output_dir}/training_history.csv"
    pd.DataFrame(trainer.state.log_history).to_csv(
        history_path, index=False
    )
    print(
        "[MODEL TRAINER] Riwayat pelatihan disimpan di: "
        f"{history_path}"
    )

    # Simpan model dan tokenizer terbaik
    best_model_path = f"{output_dir}/best_model"
    trainer.save_model(best_model_path)
    tokenizer.save_pretrained(best_model_path)
    print(
        "[MODEL TRAINER] Model terbaik berhasil disimpan di: "
        f"{best_model_path}"
    )

    return trainer, tokenizer