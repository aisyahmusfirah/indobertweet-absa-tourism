import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Dict, Tuple


def split_reviews(
    input_v4_path: str,
    train_path: str,
    val_path: str,
    test_path: str,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Melakukan pembagian data pada tingkat ulasan (Review-Level Split)
    dengan rasio 80:10:10.
    """
    df = pd.read_csv(input_v4_path)
    if len(df) < 6:
        raise ValueError(
            "Minimal 6 ulasan diperlukan agar train, validation, dan "
            "test split "
            "masing-masing berisi data."
        )

    # Split pertama: 80% Latih, 20% Temporer (Validasi + Uji)
    train_df, temp_df = train_test_split(
        df, test_size=0.20, random_state=random_state
    )
    # Split kedua: Membagi 20% Temporer menjadi 10% Validasi dan 10% Uji
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=random_state
    )

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(
        f"[DATASET PREP] Review Split selesai. "
        f"Train: {len(train_df)}, Val: {len(val_df)}, "
        f"Test: {len(test_df)}"
    )
    print(
        "[DATASET PREP] Hasil split disimpan ke: "
        f"{train_path}, {val_path}, {test_path}"
    )
    return train_df, val_df, test_df


def format_sentence_pairs(
    df: pd.DataFrame,
    output_v5_path: str,
    aspect_cols: list = None,
    label_map: Dict[str, int] = None,
) -> pd.DataFrame:
    """
    Mengubah format data dari wide (kolom aspek terpisah) menjadi long/melted
    berbentuk Pasangan Sekuens (Sentence-Pair) ABSA.
    Tahap Data Versioning: v4 -> v5
    """
    if aspect_cols is None:
        aspect_cols = ["Atraksi", "Amenitas", "Aksesibilitas", "Harga"]
    if label_map is None:
        label_map = {"Negatif": 0, "Netral": 1, "Positif": 2}

    required_columns = {"comment_normalized", *aspect_cols}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            "Kolom dataset tidak ditemukan: "
            + ", ".join(sorted(missing_columns))
        )

    allowed_labels = set(label_map) | {"Tidak Disebutkan"}
    for column in aspect_cols:
        invalid_labels = df.loc[~df[column].isin(allowed_labels), column]
        if not invalid_labels.empty:
            invalid_values = sorted(
                invalid_labels.astype(str).unique().tolist()
            )
            raise ValueError(
                f"Label tidak dikenal pada kolom '{column}': {invalid_values}"
            )

    # Mengubah tabel lebar menjadi format pasangan (Aspek, Sentimen)
    melted_df = pd.melt(
        df,
        id_vars=["comment_normalized"],
        value_vars=aspect_cols,
        var_name="aspect",
        value_name="sentiment",
    )

    # Filter aspek yang tidak dibahas pada ulasan tersebut ("Tidak Disebutkan")
    filtered_df = melted_df[
        melted_df["sentiment"].isin(label_map.keys())
    ].reset_index(drop=True)

    # Map label teks ke numerik (0, 1, 2)
    filtered_df["label"] = filtered_df["sentiment"].map(label_map)

    # Simpan hanya kolom penting
    v5_df = filtered_df[["aspect", "comment_normalized", "label"]]
    v5_df.to_csv(output_v5_path, index=False)

    print(
        "[DATASET PREP] Sentence-Pair Formatting selesai "
        f"({len(v5_df)} pasangan). Diberkaskan ke: {output_v5_path}"
    )
    return v5_df
