import argparse
import os
from pathlib import Path 
from dotenv import load_dotenv  # <-- tambah ini

load_dotenv()


ASPECTS = ["Atraksi", "Amenitas", "Aksesibilitas", "Harga"]
RAW_DATA_PATH = "data/data-raw.csv"
V3_PATH = "data/processed/data_v3_normalized.csv"
V4_PATH = "data/labeled/data_v4_labeled.csv"
AUDIT_PATH = "data/labeled/audit_sample_15pct.csv"
AUDIT_COMPLETED_PATH = "data/labeled/audit_sample_15pct_done.csv"
PAIRS_DIR = Path("data/pairs/data_v5")


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def model_output_dir(model_name: str) -> Path:
    return Path("models") / model_name.rsplit("/", 1)[-1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline ABSA Pariwisata Bahari Lampung"
    )
    parser.add_argument(
        "--step",
        required=True,
        choices=[
            "preprocess",
            "label",
            "sample_kappa",
            "check_kappa",
            "prepare",
            "train",
            "evaluate",
            "all",
        ],
        help="Tahap pipeline yang dijalankan",
    )
    parser.add_argument(
        "--model",
        default="indolem/indobertweet-base-uncased",
        choices=[
            "indolem/indobertweet-base-uncased",
            "indobenchmark/indobert-base-p1",
        ],
        help="Model pretrained yang digunakan",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        choices=[3, 5],
        help="Jumlah epoch fine-tuning",
    )
    parser.add_argument(
        "--manual-suffix",
        default="_manual",
        help="Suffix kolom label manual dalam file audit, misalnya _manual",
    )
    args = parser.parse_args()

    if args.step in ["preprocess", "all"]:
        from src.preprocessing import clean_reviews, load_raw_data

        ensure_parent(V3_PATH)
        raw_df = load_raw_data(RAW_DATA_PATH)
        clean_reviews(df=raw_df, output_path=V3_PATH)

    if args.step in ["label", "all"]:
        from src.labeling import label_with_gemini

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set environment variable GEMINI_API_KEY before "
                "running labeling."
            )
        ensure_parent(V4_PATH)
        label_with_gemini(
            input_path=V3_PATH,
            api_key=api_key,
            output_path=V4_PATH,
        )

    if args.step == "sample_kappa":
        from src.labeling import create_audit_sample

        ensure_parent(AUDIT_PATH)
        create_audit_sample(
            input_v4_path=V4_PATH,
            sample_output_path=AUDIT_PATH,
            ratio=0.15,
            seed=123,
        )

    if args.step == "check_kappa":
        import pandas as pd

        from src.labeling import calculate_kappa_score

        audit_df = pd.read_csv(AUDIT_COMPLETED_PATH)
        manual_columns = [
            f"{aspect}{args.manual_suffix}" for aspect in ASPECTS
        ]
        missing_columns = [
            column
            for column in [*ASPECTS, *manual_columns]
            if column not in audit_df.columns
        ]
        if missing_columns:
            raise ValueError(
                "Audit file is missing required prediction/manual label "
                "columns: " + ", ".join(missing_columns)
            )
        calculate_kappa_score(
            y_manual=audit_df[manual_columns].to_numpy().ravel().tolist(),
            y_llm=audit_df[ASPECTS].to_numpy().ravel().tolist(),
        )

    if args.step in ["prepare", "all"]:
        from src.dataset_prep import format_sentence_pairs, split_reviews

        PAIRS_DIR.mkdir(parents=True, exist_ok=True)
        train_df, val_df, test_df = split_reviews(
            input_v4_path=V4_PATH,
            train_path=str(PAIRS_DIR / "train_wide.csv"),
            val_path=str(PAIRS_DIR / "val_wide.csv"),
            test_path=str(PAIRS_DIR / "test_wide.csv"),
            random_state=42,
        )
        for split_name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            format_sentence_pairs(
                df=split_df,
                output_v5_path=str(PAIRS_DIR / f"{split_name}_pairs.csv"),
            )

    if args.step in ["train", "all"]:
        from src.model_trainer import train_model
        from src.utils import setup_environment

        setup_environment(seed=42)
        output_dir = model_output_dir(args.model)
        output_dir.mkdir(parents=True, exist_ok=True)
        train_model(
            model_checkpoint=args.model,
            train_csv_path=str(PAIRS_DIR / "train_pairs.csv"),
            val_csv_path=str(PAIRS_DIR / "val_pairs.csv"),
            output_dir=str(output_dir),
            epochs=args.epochs,
            batch_size=8,
            learning_rate=3e-5,
        )

    if args.step in ["evaluate", "all"]:
        from transformers import (
            AutoModelForSequenceClassification,
            Trainer,
            TrainingArguments,
        )

        from src.evaluation import (
            export_error_analysis,
            plot_confusion_matrix,
            run_testing,
        )
        from src.model_trainer import prepare_tokenizer

        best_model_dir = model_output_dir(args.model) / "best_model"
        test_pairs_path = str(PAIRS_DIR / "test_pairs.csv")
        model_tag = args.model.rsplit("/", 1)[-1]
        prediction_path = f"results/data_v6_predictions_{model_tag}.csv"
        error_path = f"results/data_v6_misclassified_{model_tag}.csv"
        confusion_matrix_path = f"results/confusion_matrix_{model_tag}.png"

        for output_path in [
            prediction_path,
            error_path,
            confusion_matrix_path,
        ]:
            ensure_parent(output_path)

        tokenizer = prepare_tokenizer(str(best_model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(
            str(best_model_dir)
        )
        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(best_model_dir / "evaluation"),
                report_to="none",
            ),
            # Transformers v5: argumen tokenizer= diganti processing_class=
            processing_class=tokenizer,
        )
        metrics, predictions_df = run_testing(
            trainer=trainer,
            test_csv_path=test_pairs_path,
            output_pred_path=prediction_path,
        )

        # Tambahkan satu baris metrik data uji ke results/metrics.csv
        import pandas as pd

        metrics_path = Path("results/metrics.csv")
        metrics_row = pd.DataFrame(
            [
                {
                    "model": args.model,
                    "epochs": args.epochs,
                    "accuracy": metrics["accuracy"],
                    "f1_macro": metrics["f1_macro"],
                    "precision_macro": metrics["precision"],
                    "recall_macro": metrics["recall"],
                    "test_loss": metrics["test_loss"],
                }
            ]
        )
        metrics_row.to_csv(
            metrics_path,
            mode="a",
            header=not metrics_path.exists(),
            index=False,
        )
        print(f"[EVALUATION] Metrik disimpan ke: {metrics_path}")
        plot_confusion_matrix(
            y_true=predictions_df["y_true"].to_numpy(),
            y_pred=predictions_df["y_pred"].to_numpy(),
            save_png_path=confusion_matrix_path,
        )
        export_error_analysis(
            test_pred_df=predictions_df,
            error_csv_path=error_path,
        )


if __name__ == "__main__":
    main()