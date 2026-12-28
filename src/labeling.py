import hashlib
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types
from sklearn.metrics import cohen_kappa_score


def label_with_gemini(
    input_path: str,
    api_key: str | None = None,
    output_path: str | None = None,
    model_name: str = "gemini-3.5-flash-lite",
    checkpoint_step: int = 15,
    batch_size: int = 15,
    max_retries: int = 5,
    request_delay: float = 4.0,
) -> pd.DataFrame:
    """
    Label reviews for four aspects in batches using the Google Gemini API
    with checkpoint resume and exponential backoff retry.
    """
    if checkpoint_step <= 0:
        raise ValueError("checkpoint_step harus lebih besar dari 0")
    if batch_size <= 0:
        raise ValueError("batch_size harus lebih besar dari 0")
    if max_retries <= 0:
        raise ValueError("max_retries harus lebih besar dari 0")
    if request_delay < 0:
        raise ValueError("request_delay tidak boleh kurang dari 0")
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

    prompt_instruction = """
    Bertindaklah sebagai anotator sentimen untuk ulasan pariwisata bahari.
    Nilai setiap ulasan hanya berdasarkan teks ulasan yang diberikan; jangan
    memakai pengetahuan luar atau menyimpulkan aspek yang tidak disebutkan.

Aspek yang dinilai:
- "Atraksi": daya tarik, pemandangan, keunikan, atau aktivitas wisata.
- "Amenitas": fasilitas dan layanan pendukung di lokasi wisata.
- "Aksesibilitas": perjalanan menuju lokasi, transportasi, jalan, jarak,
  petunjuk arah, atau kemudahan mencapai lokasi.
- "Harga": biaya, tarif, harga barang/jasa, atau penilaian terhadap
  keterjangkauan dan nilai harga.

Untuk setiap aspek, pilih tepat satu kategori:
- "Positif": aspek disebut dan dinilai secara jelas menguntungkan.
- "Negatif": aspek disebut dan dinilai secara jelas tidak menguntungkan.
- "Netral": aspek disebut, tetapi hanya dijelaskan secara faktual tanpa
  penilaian positif atau negatif; penilaiannya tidak jelas; atau terdapat
  penilaian positif dan negatif terhadap aspek yang sama.
- "Tidak Disebutkan": tidak ada informasi tentang aspek tersebut dalam ulasan.

Aturan wajib:
1. Nilai keempat aspek secara terpisah. Sentimen terhadap satu aspek tidak
   boleh memengaruhi label aspek lain.
2. Jangan gunakan "Netral" hanya karena suatu aspek tidak disebutkan; gunakan
   "Tidak Disebutkan".
3. Jika ulasan hanya berisi pujian atau kritik umum tanpa menjelaskan aspek
   yang dimaksud, jangan menetapkan sentimen itu ke aspek tertentu.
4. Gunakan hanya empat kategori di atas.
5. Kembalikan HANYA array JSON valid dengan tepat satu objek untuk setiap item
   input. Pertahankan nilai "id" persis seperti pada input dan sertakan semua
   kunci aspek:
[
  {
    "id": 0,
    "Atraksi": "<nilai>",
    "Amenitas": "<nilai>",
    "Aksesibilitas": "<nilai>",
    "Harga": "<nilai>"
  }
]

Contoh:
Ulasan: "Pemandangannya indah, tetapi jalan menuju lokasi rusak."
Label: Atraksi="Positif", Amenitas="Tidak Disebutkan",
Aksesibilitas="Negatif", Harga="Tidak Disebutkan".

Ulasan: "Toilet tersedia dan tiket masuk Rp10.000."
Label: Atraksi="Tidak Disebutkan", Amenitas="Netral",
Aksesibilitas="Tidak Disebutkan", Harga="Netral".

Daftar ulasan (JSON):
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
                "Checkpoint tidak cocok dengan input saat ini: "
                f"{checkpoint_path}"
            )
        labels_df.loc[:, expected_aspects] = checkpoint_df[
            expected_aspects
        ].to_numpy()
        for aspect in expected_aspects:
            labels_df[aspect] = labels_df[aspect].map(
                lambda value: (
                    "Netral"
                    if isinstance(value, str)
                    and value.strip().casefold() == "campuran"
                    else value
                )
            )
        print(f"[LABELING] Melanjutkan dari checkpoint: {checkpoint_path}")

    completed = labels_df[expected_aspects].isin(allowed_labels).all(axis=1)
    completed_count = int(completed.sum())
    newly_labeled = 0
    remaining_indices = df.index[~completed].tolist()

    print(
        f"[LABELING] Memulai pelabelan otomatis {len(df)} baris "
        "via Gemini API..."
    )
    if completed_count:
        print(
            f"[LABELING] {completed_count} baris sudah tersedia "
            "dari checkpoint."
        )
    print(
        f"[LABELING] Sisa {len(remaining_indices)} baris akan diproses "
        "dalam batch "
        f"(ukuran batch = {batch_size})."
    )

    for start in range(0, len(remaining_indices), batch_size):
        batch_indices = remaining_indices[slice(start, start + batch_size)]
        batch_payload = [
            {
                "id": batch_pos,
                "text": (
                    ""
                    if pd.isna(df.loc[row_idx, "comment_normalized"])
                    else str(df.loc[row_idx, "comment_normalized"])
                ),
            }
            for batch_pos, row_idx in enumerate(batch_indices)
        ]
        prompt = prompt_instruction + json.dumps(
            batch_payload, ensure_ascii=False
        )

        parsed_batch: dict[int, dict[str, str]] | None = None
        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                response_text = response.text
                if (
                    not isinstance(response_text, str)
                    or not response_text.strip()
                ):
                    raise ValueError("Gemini mengembalikan respons kosong")

                try:
                    raw_items = json.loads(response_text)
                except json.JSONDecodeError:
                    json_match = re.search(r"\[.*\]", response_text, re.DOTALL)
                    if not json_match:
                        raise ValueError(
                            "Respons Gemini tidak berisi array JSON"
                        )
                    raw_items = json.loads(json_match.group())

                if not isinstance(raw_items, list) or len(raw_items) != len(
                    batch_indices
                ):
                    item_count = (
                        len(raw_items)
                        if isinstance(raw_items, list)
                        else "bukan list"
                    )
                    raise ValueError(
                        f"Jumlah item JSON ({item_count}) tidak sesuai "
                        f"ukuran batch ({len(batch_indices)})"
                    )

                validated_items: dict[int, dict[str, str]] = {}
                for item in raw_items:
                    if not isinstance(item, dict) or "id" not in item:
                        raise ValueError(
                            "Objek dalam respons batch tidak memiliki "
                            "kunci 'id'"
                        )
                    item_id = int(item["id"])
                    if item_id in validated_items or not (
                        0 <= item_id < len(batch_indices)
                    ):
                        raise ValueError(
                            f"ID batch tidak valid atau duplikat: {item_id}"
                        )

                    row_labels: dict[str, str] = {}
                    for aspect in expected_aspects:
                        if aspect not in item:
                            raise ValueError(
                                f"Aspek '{aspect}' hilang pada id={item_id}"
                            )
                        val = item[aspect]
                        if (
                            isinstance(val, str)
                            and val.strip().casefold() == "campuran"
                        ):
                            val = "Netral"
                        if (
                            not isinstance(val, str)
                            or val not in allowed_labels
                        ):
                            raise ValueError(
                                f"Label tidak valid pada id={item_id}, "
                                f"aspek={aspect}: {val}"
                            )
                        row_labels[aspect] = val
                    validated_items[item_id] = row_labels

                parsed_batch = validated_items
                break

            except Exception as exc:
                err_msg = str(exc)
                if attempt == max_retries:
                    save_checkpoint()
                    first_row = batch_indices[0] + 1
                    last_row = batch_indices[-1] + 1
                    raise RuntimeError(
                        f"Gagal melabeli batch baris {first_row}-{last_row} "
                        f"setelah {max_retries} percobaan: {err_msg}"
                    ) from exc

                is_rate_limit = any(
                    token in err_msg.upper()
                    for token in ("429", "RESOURCE_EXHAUSTED", "RATE", "QUOTA")
                )
                wait_seconds = (
                    min(15 * (2 ** (attempt - 1)), 120)
                    if is_rate_limit
                    else min(3 * (2 ** (attempt - 1)), 30)
                )
                print(
                    f"[LABELING] Percobaan {attempt}/{max_retries} gagal "
                    f"(baris {batch_indices[0] + 1}-"
                    f"{batch_indices[-1] + 1}): {err_msg}. "
                    f"Menunggu {wait_seconds} detik sebelum retry..."
                )
                time.sleep(wait_seconds)

        assert parsed_batch is not None
        for batch_pos, row_idx in enumerate(batch_indices):
            row_labels = parsed_batch[batch_pos]
            labels_df.loc[row_idx, expected_aspects] = [
                row_labels[aspect] for aspect in expected_aspects
            ]
            completed.loc[row_idx] = True

        batch_len = len(batch_indices)
        completed_count += batch_len
        newly_labeled += batch_len

        if newly_labeled >= checkpoint_step:
            save_checkpoint()
            print(
                f"[LABELING] Progress: {completed_count}/{len(df)} "
                "baris terselesaikan."
            )
            newly_labeled = 0

        if start + batch_size < len(remaining_indices):
            time.sleep(request_delay)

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
    Mengambil sampel acak 10-15% dari data hasil pelabelan otomatis.
    """
    if not 0 <= ratio <= 1:
        raise ValueError("ratio harus berada di antara 0 dan 1")
    df = pd.read_csv(input_v4_path)
    sample_df = df.sample(frac=ratio, random_state=seed).reset_index(drop=True)
    sample_df.to_csv(sample_output_path, index=False)
    print(
        f"[LABELING] Sampel audit ({ratio * 100}%) diekspor ke: "
        f"{sample_output_path}"
    )
    return sample_df


def calculate_kappa_score(y_manual: list, y_llm: list) -> float:
    """
    Menghitung skor Cohen's Kappa antara anotasi manual dan label Gemini.
    """
    if len(y_manual) != len(y_llm):
        raise ValueError("Jumlah anotasi manual dan label Gemini harus sama")
    if not y_manual:
        raise ValueError("Daftar anotasi tidak boleh kosong")

    kappa = cohen_kappa_score(y_manual, y_llm)
    print(f"[LABELING] Cohen's Kappa Score: {kappa:.4f}")
    if kappa >= 0.81:
        print("Kategori Inter-Rater Agreement: Almost Perfect Agreement")
    elif kappa >= 0.61:
        print(
            "Kategori Inter-Rater Agreement: "
            "Substantial Agreement (Memadai)"
        )
    else:
        print(
            "WARNING: Cohen's Kappa < 0.61. "
            "Disarankan merevisi prompt Gemini API!"
        )
    return kappa
