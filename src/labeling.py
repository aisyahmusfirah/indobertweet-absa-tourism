import hashlib
import os
import json
import re
import time
from pathlib import Path

import pandas as pd
from google import genai
from sklearn.metrics import cohen_kappa_score


def label_with_gemini(
    input_path: str,
    api_key: str | None = None,
    output_path: str | None = None,
    model_name: str = "gemini-3.5-flash-lite",
    checkpoint_step: int = 25,
) -> pd.DataFrame:
    """
    Label reviews for four aspects using the Google Gemini Interactions API.
    """
    if checkpoint_step <= 0:
        raise ValueError("checkpoint_step harus lebih besar dari 0")
    if not output_path:
        raise ValueError("output_path harus diisi")

    resolved_api_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_api_key:
        raise RuntimeError(
            "API key Gemini belum tersedia; set GEMINI_API_KEY di environment."
        )

    client = genai.Client(api_key=resolved_api_key)
    df = pd.read_csv(input_path)
    input_hash = hashlib.sha256(Path(input_path).read_bytes()).hexdigest()
    checkpoint_path = Path(f"{output_path}.checkpoint.csv")
    temporary_checkpoint_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix + ".tmp"
    )

    prompt_template = """
    Bertindaklah sebagai pakar analisis sentimen pariwisata. Analisis ulasan pariwisata bahari berikut
    berdasarkan 4 aspek: "Atraksi", "Amenitas", "Aksesibilitas", dan "Harga".

    Kategori nilai sentimen yang diizinkan untuk setiap aspek:
    - "Positif"
    - "Netral"
    - "Negatif"
    - "Tidak Disebutkan"

    Jika sentimen suatu aspek campuran, gunakan "Netral". Jangan gunakan kategori
    selain empat nilai yang tercantum di atas.

    Wajib berikan keluaran HANYA berupa objek JSON valid dengan struktur persis seperti ini:
    {
      "Atraksi": "<nilai>",
      "Amenitas": "<nilai>",
      "Aksesibilitas": "<nilai>",
      "Harga": "<nilai>"
    }

    Teks ulasan: "{text}"
    """

    allowed_labels = {"Positif", "Netral", "Negatif", "Tidak Disebutkan"}
    expected_aspects = ["Atraksi", "Amenitas", "Aksesibilitas", "Harga"]
    labels_df = pd.DataFrame(
        index=df.index,
        columns=expected_aspects,
        dtype=object,
    )

    def save_checkpoint() -> None:
        checkpoint_df = labels_df.copy()
        checkpoint_df.insert(0, "_input_sha256", input_hash)
        checkpoint_df.to_csv(temporary_checkpoint_path, index=False)
        temporary_checkpoint_path.replace(checkpoint_path)

    if checkpoint_path.exists():
        checkpoint_df = pd.read_csv(checkpoint_path)
        required_checkpoint_columns = {"_input_sha256", *expected_aspects}
        if (
            len(checkpoint_df) != len(df)
            or not required_checkpoint_columns.issubset(checkpoint_df.columns)
            or not checkpoint_df["_input_sha256"].eq(input_hash).all()
        ):
            raise ValueError(
                f"Checkpoint tidak cocok dengan input saat ini: {checkpoint_path}"
            )
        labels_df.loc[:, expected_aspects] = checkpoint_df[expected_aspects].to_numpy()
        for aspect in expected_aspects:
            labels_df[aspect] = labels_df[aspect].map(
                lambda value: (
                    "Netral"
                    if isinstance(value, str) and value.strip().casefold() == "campuran"
                    else value
                )
            )
        print(f"[LABELING] Melanjutkan dari checkpoint: {checkpoint_path}")

    completed = labels_df[expected_aspects].isin(allowed_labels).all(axis=1)
    completed_count = int(completed.sum())
    newly_labeled = 0
    print(f"[LABELING] Memulai pelabelan otomatis {len(df)} baris via Gemini API...")
    if completed_count:
        print(f"[LABELING] {completed_count} baris sudah tersedia dari checkpoint.")

    for idx, row in df.iterrows():
        if completed.loc[idx]:
            continue

        prompt = prompt_template.replace(
            "{text}", str(row["comment_normalized"])
        )
        interaction = client.interactions.create(
            model=model_name,
            input=prompt,
        )
        response_text = interaction.output_text
        if not isinstance(response_text, str) or not response_text.strip():
            save_checkpoint()
            raise ValueError(
                f"Gemini mengembalikan respons kosong pada baris {idx + 1}"
            )

        json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if not json_match:
            save_checkpoint()
            raise ValueError(
                f"Respons Gemini tidak berisi objek JSON pada baris {idx + 1}"
            )
        try:
            label_dict = json.loads(json_match.group())
        except json.JSONDecodeError as exc:
            save_checkpoint()
            raise ValueError(
                f"Respons Gemini berisi JSON tidak valid pada baris {idx + 1}"
            ) from exc

        if not isinstance(label_dict, dict) or set(label_dict) != set(expected_aspects):
            save_checkpoint()
            raise ValueError(
                f"Struktur label Gemini tidak sesuai pada baris {idx + 1}"
            )

        mixed_aspects = []
        for aspect in expected_aspects:
            value = label_dict[aspect]
            if isinstance(value, str) and value.strip().casefold() == "campuran":
                label_dict[aspect] = "Netral"
                mixed_aspects.append(aspect)
        if mixed_aspects:
            print(
                f"[LABELING] Campuran dipetakan ke Netral pada baris {idx + 1}: "
                f"{', '.join(mixed_aspects)}"
            )

        invalid_labels = {
            aspect: label
            for aspect, label in label_dict.items()
            if not isinstance(label, str) or label not in allowed_labels
        }
        if invalid_labels:
            save_checkpoint()
            raise ValueError(
                f"Label Gemini tidak valid pada baris {idx + 1}: {invalid_labels}"
            )

        labels_df.loc[idx, expected_aspects] = [
            label_dict[aspect] for aspect in expected_aspects
        ]
        completed.loc[idx] = True
        completed_count += 1
        newly_labeled += 1

        if newly_labeled >= checkpoint_step:
            save_checkpoint()
            print(
                f"[LABELING] Progress: {completed_count}/{len(df)} baris terselesaikan."
            )
            newly_labeled = 0
            time.sleep(0.5)

    save_checkpoint()
    df_v4 = pd.concat([df, labels_df], axis=1)
    df_v4.to_csv(output_path, index=False)
    checkpoint_path.unlink()
    print(f"[LABELING] Pelabelan selesai. Diberkaskan ke: {output_path}")
    return df_v4


def create_audit_sample(
    input_v4_path: str,
    sample_output_path: str,
    ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Mengambil sampel acak 10-15% dari data hasil pelabelan otomatis untuk audit.
    """
    df = pd.read_csv(input_v4_path)
    sample_df = df.sample(frac=ratio, random_state=seed).reset_index(drop=True)
    sample_df.to_csv(sample_output_path, index=False)
    print(f"[LABELING] Sampel audit ({ratio * 100}%) diekspor ke: {sample_output_path}")
    return sample_df


def calculate_kappa_score(y_manual: list, y_llm: list) -> float:
    """
    Menghitung skor Cohen's Kappa antara anotasi manual dan label Gemini.
    """
    kappa = cohen_kappa_score(y_manual, y_llm)
    print(f"[LABELING] Cohen's Kappa Score: {kappa:.4f}")
    if kappa >= 0.81:
        print("Kategori Inter-Rater Agreement: Almost Perfect Agreement")
    elif kappa >= 0.61:
        print("Kategori Inter-Rater Agreement: Substantial Agreement (Memadai)")
    else:
        print("WARNING: Cohen's Kappa < 0.61. Disarankan merevisi prompt Gemini API!")
    return kappa
