import re

import emoji
import pandas as pd


def load_raw_data(input_path: str) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    print(f"[data_v0] Jumlah ulasan mentah: {len(df)}")
    return df


def preprocess_indobertweet(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = re.sub(r"<.*?>|&\w+;", " ", text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " HTTPURL ", text)
    text = re.sub(r"@\w+", " @USER ", text)
    text = emoji.demojize(text)
    return re.sub(r"\s+", " ", text).strip()


def clean_reviews(df: pd.DataFrame, output_path: str) -> pd.DataFrame:
    required_columns = {"comment", "place_name"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            "Kolom wajib tidak ditemukan: "
            + ", ".join(sorted(missing_columns))
        )

    author_column = next(
        (
            column
            for column in ("username", "reviewer_name")
            if column in df.columns
        ),
        None,
    )
    if author_column is None:
        raise ValueError(
            "Kolom 'username' atau 'reviewer_name' wajib tersedia"
        )

    df_clean = df.dropna(subset=["comment"]).copy()
    df_clean["comment"] = df_clean["comment"].astype(str).str.strip()
    df_clean = df_clean[df_clean["comment"] != ""]
    df_clean = df_clean.drop_duplicates(
        subset=["place_name", author_column, "comment"]
    ).reset_index(drop=True)

    df_clean["clean_comment"] = df_clean["comment"].apply(
        preprocess_indobertweet
    )
    df_clean = df_clean[df_clean["clean_comment"] != ""].reset_index(drop=True)

    # Keep the existing downstream ABSA column name while exposing
    # clean_comment.
    df_clean["comment_normalized"] = df_clean["clean_comment"]
    df_clean.to_csv(output_path, index=False)
    print(
        f"[data_v3] Jumlah ulasan bersih tersimpan: {len(df_clean)} "
        f"-> {output_path}"
    )
    return df_clean
