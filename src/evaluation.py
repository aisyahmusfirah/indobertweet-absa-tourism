import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
from datasets import Dataset
from sklearn.metrics import confusion_matrix
from .model_trainer import compute_metrics


def run_testing(
    trainer, test_csv_path: str, output_pred_path: str
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Menjalankan inferensi dan evaluasi pada 10% data uji (Test Set) yang
    telah diisolasi.
    Tahap Data Versioning: v5 -> v6
    """
    test_df = pd.read_csv(test_csv_path)
    required_columns = {"aspect", "comment_normalized", "label"}
    missing_columns = required_columns - set(test_df.columns)
    if missing_columns:
        raise ValueError(
            "Kolom dataset uji tidak ditemukan: "
            + ", ".join(sorted(missing_columns))
        )
    if test_df.empty:
        raise ValueError("Dataset uji tidak boleh kosong")

    tokenizer = trainer.tokenizer

    # Tokenisasi data uji
    test_dataset = Dataset.from_pandas(test_df).map(
        lambda e: tokenizer(
            e["aspect"],
            e["comment_normalized"],
            max_length=128,
            padding="max_length",
            truncation=True,
        ),
        batched=True,
    )

    print("[EVALUATION] Menjalankan prediksi pada Data Uji (Test Set)...")
    predictions = trainer.predict(test_dataset)

    y_pred = np.argmax(predictions.predictions, axis=1)
    y_true = predictions.label_ids

    test_df["y_true"] = y_true
    test_df["y_pred"] = y_pred

    # Mapping label numerik kembali ke teks untuk kemudahan analisis
    label_map_inv = {0: "Negatif", 1: "Netral", 2: "Positif"}
    test_df["sentiment_true"] = test_df["y_true"].map(label_map_inv)
    test_df["sentiment_pred"] = test_df["y_pred"].map(label_map_inv)

    test_df.to_csv(output_pred_path, index=False)

    metrics = compute_metrics((predictions.predictions, y_true))
    # Menambahkan nilai testing loss ke hasil metrik
    metrics["test_loss"] = float(predictions.metrics.get("test_loss", 0.0))

    print(f"[EVALUATION] Metrik Data Uji: {metrics}")
    return metrics, test_df


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_png_path: str,
    labels: List[str] = None,
) -> None:
    """
    Membuat dan menyimpan visualisasi 3x3 Confusion Matrix
    (Negatif, Netral, Positif).
    """
    if labels is None:
        labels = ["Negatif", "Netral", "Positif"]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Prediksi Model")
    plt.ylabel("Label Aktual (Ground Truth)")
    plt.title("Confusion Matrix 3x3 Performa Model")
    plt.tight_layout()
    plt.savefig(save_png_path, dpi=300)
    plt.close()
    print(
        "[EVALUATION] Visualisasi Confusion Matrix disimpan ke: "
        f"{save_png_path}"
    )


def export_error_analysis(
    test_pred_df: pd.DataFrame, error_csv_path: str
) -> pd.DataFrame:
    """
    Mengekstrak seluruh sampel ulasan yang salah diklasifikasikan
    (Misclassification / Noise)
    untuk analisis kebahasaan mendalam (Error Analysis).
    """
    required_columns = {"y_true", "y_pred"}
    missing_columns = required_columns - set(test_pred_df.columns)
    if missing_columns:
        raise ValueError(
            "Kolom prediksi tidak ditemukan: "
            + ", ".join(sorted(missing_columns))
        )
    if test_pred_df.empty:
        raise ValueError("Data prediksi tidak boleh kosong")

    error_df = test_pred_df[
        test_pred_df["y_true"] != test_pred_df["y_pred"]
    ].reset_index(drop=True)
    error_df.to_csv(error_csv_path, index=False)

    total_test = len(test_pred_df)
    total_error = len(error_df)
    error_rate = (total_error / total_test) * 100

    print(
        f"[EVALUATION] Error Analysis: {total_error} dari {total_test} "
        f"baris salah diprediksi ({error_rate:.2f}% error rate)."
    )
    print(f"[EVALUATION] Berkas Error Analysis disimpan ke: {error_csv_path}")
    return error_df