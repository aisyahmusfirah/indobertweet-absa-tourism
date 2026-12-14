import hashlib
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

# ================= KONFIGURASI =================
INPUT_PATH = "data/processed/data_v3_normalized.csv"
OUTPUT_PATH = "data/labeled/data_v4_labeled.csv"
MODEL_NAME = "openai/gpt-oss-120b"
BATCH_SIZE = 10
REQUEST_DELAY = 3.5
MAX_RETRIES = 5
TIMEOUT_SECONDS = 45
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
# ===============================================


def load_env_file(env_path: str = ".env") -> None:
    """Membaca file .env lokal dengan/tanpa BOM UTF-8."""
    path = Path(env_path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        clean_key = key.strip()
        clean_val = value.strip().strip('"').strip("'")
        if clean_key:
            os.environ.setdefault(clean_key, clean_val)


def run_groq_labeling() -> None:
    load_env_file()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY tidak ditemukan. Pastikan sudah ditulis di file "
            ".env dan di-save (Ctrl+S)."
        )
    if not api_key.startswith("gsk_"):
        raise RuntimeError(
            "Format GROQ_API_KEY tidak valid. Key Groq harus berawalan 'gsk_'."
        )

    df = pd.read_csv(INPUT_PATH)
    input_hash = hashlib.sha256(Path(INPUT_PATH).read_bytes()).hexdigest()
    checkpoint_path = Path(f"{OUTPUT_PATH}.checkpoint.csv")
    tmp_checkpoint_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix + ".tmp"
    )

    allowed_labels = {"Positif", "Netral", "Negatif", "Tidak Disebutkan"}
    expected_aspects = ["Atraksi", "Amenitas", "Aksesibilitas", "Harga"]
    labels_df = pd.DataFrame(
        index=df.index, columns=expected_aspects, dtype=object
    )

    def save_checkpoint() -> None:
        cp_df = labels_df.copy()
        cp_df.insert(0, "_input_sha256", input_hash)
        cp_df.to_csv(tmp_checkpoint_path, index=False)
        tmp_checkpoint_path.replace(checkpoint_path)

    if checkpoint_path.exists():
        cp_df = pd.read_csv(checkpoint_path)
        required_cols = {"_input_sha256", *expected_aspects}
        if (
            len(cp_df) != len(df)
            or not required_cols.issubset(cp_df.columns)
            or not cp_df["_input_sha256"].eq(input_hash).all()
        ):
            raise ValueError(f"Checkpoint tidak cocok dengan {INPUT_PATH}")

        labels_df.loc[:, expected_aspects] = cp_df[expected_aspects].to_numpy()
        for aspect in expected_aspects:
            labels_df[aspect] = labels_df[aspect].map(
                lambda v: (
                    "Netral"
                    if isinstance(v, str)
                    and v.strip().casefold() == "campuran"
                    else v
                )
            )
        print(
            f"[GROQ-LABELING] Melanjutkan dari checkpoint: {checkpoint_path}",
            flush=True,
        )

    completed = labels_df[expected_aspects].isin(allowed_labels).all(axis=1)
    completed_count = int(completed.sum())
    remaining_indices = df.index[~completed].tolist()

    print(
        f"[GROQ-LABELING] Total data: {len(df)} | "
        f"Sudah terlabel: {completed_count} | "
        f"Sisa: {len(remaining_indices)}",
        flush=True,
    )
    if not remaining_indices:
        print("[GROQ-LABELING] Semua baris sudah terlabel!", flush=True)
        df_v4 = pd.concat([df, labels_df], axis=1)
        df_v4.to_csv(OUTPUT_PATH, index=False)
        if checkpoint_path.exists():
            checkpoint_path.unlink()
        print(
            f"[GROQ-LABELING] Dataset tersimpan di: {OUTPUT_PATH}", flush=True
        )
        return

    system_prompt = (
        "Kamu adalah pakar analisis sentimen pariwisata bahari. "
        "Analisis setiap ulasan pada daftar input JSON berdasarkan 4 aspek: "
        '"Atraksi", "Amenitas", "Aksesibilitas", dan "Harga". '
        'Kategori nilai sentimen yang diizinkan HANYA: "Positif", "Netral", '
        '"Negatif", atau "Tidak Disebutkan". '
        'Jika sentimen suatu aspek campuran, gunakan "Netral". '
        "Kembalikan keluaran HANYA dalam format objek JSON valid dengan "
        'kunci "results" berisi array objek yang memiliki "id" persis sama '
        "dengan input:\n"
        '{"results": [{"id": 0, "Atraksi": "...", '
        '"Amenitas": "...", "Aksesibilitas": "...", "Harga": "..."}]}'
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for start in range(0, len(remaining_indices), BATCH_SIZE):
        batch_indices = remaining_indices[slice(start, start + BATCH_SIZE)]
        batch_payload = [
            {
                "id": pos,
                "text": (
                    ""
                    if pd.isna(df.loc[idx, "comment_normalized"])
                    else str(df.loc[idx, "comment_normalized"])
                ),
            }
            for pos, idx in enumerate(batch_indices)
        ]

        request_body = {
            "model": MODEL_NAME,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        "Daftar ulasan (JSON):\n"
                        f"{json.dumps(batch_payload, ensure_ascii=False)}"
                    ),
                },
            ],
        }

        parsed_batch = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = requests.post(
                    GROQ_API_URL,
                    headers=headers,
                    json=request_body,
                    timeout=TIMEOUT_SECONDS,
                )
                if resp.status_code == 401:
                    raise PermissionError(
                        "401 Unauthorized: GROQ_API_KEY ditolak server Groq. "
                        f"Detail: {resp.text[:500]} "
                        "Buat ulang API Key baru di console.groq.com lalu "
                        "update file .env."
                    )
                if resp.status_code == 429:
                    try:
                        retry_after = max(
                            0.0, float(resp.headers.get("retry-after", ""))
                        )
                    except ValueError:
                        retry_after = min(10 * (2 ** (attempt - 1)), 90)
                    if attempt == MAX_RETRIES:
                        raise RuntimeError(
                            f"429 Rate Limit setelah {MAX_RETRIES} percobaan: "
                            f"{resp.text[:500]}"
                        )
                    print(
                        f"[GROQ-LABELING] Rate limit (baris "
                        f"{batch_indices[0] + 1}-{batch_indices[-1] + 1}); "
                        f"menunggu {retry_after:g}s sesuai Retry-After...",
                        flush=True,
                    )
                    time.sleep(retry_after)
                    continue
                resp.raise_for_status()

                content = resp.json()["choices"][0]["message"]["content"]
                try:
                    raw_obj = json.loads(content)
                except json.JSONDecodeError:
                    match = re.search(r"\{.*\}", content, re.DOTALL)
                    if not match:
                        raise ValueError("Respons tidak berisi JSON valid")
                    raw_obj = json.loads(match.group())

                raw_items = (
                    raw_obj.get("results")
                    if isinstance(raw_obj, dict)
                    else raw_obj
                )
                if not isinstance(raw_items, list) or len(raw_items) != len(
                    batch_indices
                ):
                    item_count = (
                        len(raw_items)
                        if isinstance(raw_items, list)
                        else "invalid"
                    )
                    raise ValueError(
                        f"Jumlah item ({item_count}) tidak sama dengan "
                        f"ukuran batch ({len(batch_indices)})"
                    )

                validated = {}
                for item in raw_items:
                    if not isinstance(item, dict):
                        raise ValueError("Item respons bukan objek JSON")
                    item_id = item.get("id")
                    if type(item_id) is not int:
                        raise ValueError(f"ID item harus integer: {item_id!r}")
                    if item_id in validated or not (
                        0 <= item_id < len(batch_indices)
                    ):
                        raise ValueError(f"ID tidak valid/duplikat: {item_id}")

                    row_labels = {}
                    for aspect in expected_aspects:
                        val = item.get(aspect)
                        if not isinstance(val, str):
                            raise ValueError(
                                f"Label pada id={item_id}, {aspect} "
                                "harus berupa teks"
                            )
                        val = val.strip()
                        if val.casefold() == "campuran":
                            val = "Netral"
                        if val not in allowed_labels:
                            raise ValueError(
                                f"Label tidak valid pada id={item_id}, "
                                f"{aspect}={val}"
                            )
                        row_labels[aspect] = val
                    validated[item_id] = row_labels

                parsed_batch = validated
                break

            except PermissionError:
                save_checkpoint()
                raise
            except Exception as exc:
                if (
                    isinstance(exc, requests.HTTPError)
                    and exc.response is not None
                ):
                    status_code = exc.response.status_code
                    if 400 <= status_code < 500:
                        save_checkpoint()
                        raise RuntimeError(
                            f"Groq menolak request (HTTP {status_code}). "
                            f"Detail server: {exc.response.text[:500]}"
                        ) from exc
                if attempt == MAX_RETRIES:
                    save_checkpoint()
                    raise RuntimeError(
                        f"Gagal pada baris {batch_indices[0] + 1}-"
                        f"{batch_indices[-1] + 1} setelah {MAX_RETRIES} "
                        f"percobaan. Checkpoint aman di {completed_count} "
                        f"baris.\nDetail: {exc}"
                    ) from exc

                wait_sec = min(10 * (2 ** (attempt - 1)), 90)
                print(
                    f"[GROQ-LABELING] Retry {attempt}/{MAX_RETRIES} "
                    f"(baris {batch_indices[0] + 1}-"
                    f"{batch_indices[-1] + 1}): {exc} -> tunggu "
                    f"{wait_sec}s...",
                    flush=True,
                )
                time.sleep(wait_sec)

        for pos, idx in enumerate(batch_indices):
            labels_df.loc[idx, expected_aspects] = [
                parsed_batch[pos][asp] for asp in expected_aspects
            ]
            completed.loc[idx] = True

        completed_count += len(batch_indices)
        save_checkpoint()
        print(
            f"[GROQ-LABELING] Progress: {completed_count}/{len(df)} "
            "baris tersimpan.",
            flush=True,
        )

        if start + BATCH_SIZE < len(remaining_indices):
            time.sleep(REQUEST_DELAY)

    save_checkpoint()
    df_v4 = pd.concat([df, labels_df], axis=1)
    df_v4.to_csv(OUTPUT_PATH, index=False)
    checkpoint_path.unlink()
    print(
        "[GROQ-LABELING] Selesai 100%! Dataset tersimpan di: "
        f"{OUTPUT_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    run_groq_labeling()
