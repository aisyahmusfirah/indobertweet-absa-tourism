# Fine-Tuning IndoBERTweet untuk Analisis Sentimen Berbasis Aspek Ulasan Google Maps Pariwisata Bahari Provinsi Lampung

Repositori ini berisi pipeline penelitian Tugas Akhir **Aisyah Musfirah** (Program Studi Sains Data, Institut Teknologi Sumatera) tentang *Aspect-Based Sentiment Analysis* (ABSA) pada ulasan Google Maps destinasi wisata bahari di Provinsi Lampung.

Model utama yang diuji adalah **IndoBERTweet** (`indolem/indobertweet-base-uncased`) dan model pembandingnya adalah **IndoBERT** (`indobenchmark/indobert-base-p1`). Keduanya di-*fine-tuning* dengan formulasi masukan pasangan sekuens:

```text
[CLS] Aspek [SEP] Teks Ulasan [SEP]
```

Aspek yang dianalisis adalah **Atraksi, Amenitas, Aksesibilitas, dan Harga**. Setiap aspek yang disebutkan dalam ulasan diklasifikasikan ke dalam sentimen **Positif, Netral, atau Negatif**. Aspek yang tidak disebutkan diberi kategori **Tidak Disebutkan** dan tidak dijadikan instance pelatihan/pengujian.

Dataset berlabel final berisi **6.588 ulasan dari 47 destinasi**. Pelabelan dilakukan dengan bantuan Google Gemini API dan divalidasi terhadap pelabelan manual pada sampel audit 15% (988 ulasan, seed 123) dengan **Cohen's kappa = 0,80** (*substantial agreement*).

---

## Alur Penelitian

```text
data/data-raw.csv
        |
        |  1. preprocess
        v
data/processed/data_v3_normalized.csv
        |
        |  2. label (Gemini API)
        v
data/labeled/data_v4_labeled.csv
        |
        |  3. sample_kappa -> pelabelan manual -> check_kappa
        v
data/labeled/audit_sample_15pct_done.csv
        |
        |  4. prepare (split 80/10/10 + pasangan sekuens)
        v
data/pairs/data_v5/{train,val,test}_pairs.csv
        |
        |  5. train (IndoBERTweet dan IndoBERT)
        v
models/<nama-model>/best_model/
        |
        |  6. evaluate
        v
results/ (prediksi, data salah klasifikasi, confusion matrix)
```

Pra-pemrosesan yang digunakan bersifat minimal mengikuti karakteristik IndoBERTweet: penghapusan data duplikat/kosong, pembersihan HTML, *case folding*, penggantian URL menjadi `HTTPURL`, penggantian *mention* menjadi `@USER`, pengubahan emoji menjadi teks, dan perapian spasi. Penelitian ini **tidak** menggunakan normalisasi slang, *stemming*, dan penghapusan *stopword*.

---

## Struktur Folder

```text
.
|-- main.py                  # Pintu masuk semua tahap pipeline
|-- requirements-local.txt   # Dependensi Python
|-- catatan.md               # Catatan hasil pemeriksaan kappa
|-- data/
|   |-- data-raw.csv
|   |-- processed/
|   |   `-- data_v3_normalized.csv
|   |-- labeled/
|   |   |-- data_v4_labeled.csv
|   |   |-- audit_sample_15pct.csv
|   |   `-- audit_sample_15pct_done.csv
|   `-- pairs/data_v5/       # Dibuat oleh tahap prepare
|-- src/
|   |-- preprocessing.py
|   |-- labeling.py
|   |-- dataset_prep.py
|   |-- model_trainer.py
|   |-- evaluation.py
|   `-- utils.py
|-- models/                  # Hasil training (tidak masuk Git)
`-- results/                 # Hasil evaluasi (tidak masuk Git)
```

---

## Prasyarat

- Python 3.10 atau lebih baru
- Git
- Koneksi internet untuk mengunduh model dari Hugging Face
- API key Google Gemini **hanya** jika menjalankan tahap pelabelan dari awal
- GPU sangat disarankan untuk training. Training dapat dijalankan di Google Colab dengan GPU T4; training CPU di laptop akan jauh lebih lambat.

Semua perintah di bawah dijalankan dari **folder root repositori**, yaitu folder yang berisi `main.py`.

---

## Persiapan di Windows (PowerShell / VS Code)

### 1. Clone repositori dan masuk ke foldernya

```powershell
git clone https://github.com/aisyahmusfirah/indobertweet-absa-tourism.git
cd indobertweet-absa-tourism
```

Jika repositori sudah ada di komputer, cukup masuk ke foldernya, misalnya:

```powershell
cd D:\dimsum-mentai
```

### 2. Buat dan aktifkan virtual environment

```powershell
python --version
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Setelah aktif, awal prompt terminal akan menampilkan `(venv)`.

Jika PowerShell menolak menjalankan skrip aktivasi, jalankan perintah berikut satu kali, lalu ulangi aktivasi:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 3. Install dependensi

Install PyTorch versi CPU terlebih dahulu agar tidak mengunduh paket CUDA yang besar untuk training lokal:

```powershell
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-local.txt
```

### 4. Periksa instalasi

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
python main.py --help
```

Jika perintah pertama menampilkan versi PyTorch dan perintah kedua menampilkan pilihan `--step`, environment sudah siap.

### 5. Siapkan API key Gemini (hanya untuk pelabelan dari awal)

Buat file bernama `.env` di folder root repositori dengan isi:

```text
GEMINI_API_KEY=isi_api_key_di_sini
```

File `.env` sudah masuk `.gitignore`. **Jangan pernah meng-commit atau membagikan API key.**

---

## Persiapan di Google Colab (Disarankan untuk Training)

Di Colab, PyTorch umumnya sudah terinstall dan GPU dapat diaktifkan melalui menu **Runtime > Change runtime type > T4 GPU**.

```python
!git clone https://github.com/aisyahmusfirah/indobertweet-absa-tourism.git
%cd indobertweet-absa-tourism
!pip install -q transformers datasets emoji google-genai python-dotenv seaborn
```

Periksa GPU:

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
```

Setelah itu, perintah pipeline dijalankan dengan awalan `!`, contohnya:

```python
!python main.py --step prepare
!python main.py --step train --model indolem/indobertweet-base-uncased --epochs 5
!python main.py --step evaluate --model indolem/indobertweet-base-uncased --epochs 5
```

Jika repositori bersifat privat, clone dari Colab memerlukan autentikasi GitHub atau file proyek perlu diunggah melalui Google Drive.

---

## Menjalankan Pipeline dari Awal sampai Akhir

### Tahap 1 — Pra-pemrosesan

Input: `data/data-raw.csv`  
Output: `data/processed/data_v3_normalized.csv`

```powershell
python main.py --step preprocess
```

### Tahap 2 — Pelabelan dengan Gemini API

Input: `data/processed/data_v3_normalized.csv`  
Output: `data/labeled/data_v4_labeled.csv`

Pastikan `.env` sudah berisi `GEMINI_API_KEY`, kemudian jalankan:

```powershell
python main.py --step label
```

Model pelabelan yang digunakan di kode adalah `gemini-3.5-flash-lite`, temperatur 0, dengan ukuran batch 15 ulasan. Proses pelabelan mendukung checkpoint sehingga dapat dilanjutkan apabila terputus.

> **Peringatan:** jangan menjalankan tahap ini ulang apabila dataset berlabel final sudah terkunci, karena hasilnya dapat menimpa label yang sudah divalidasi.

### Tahap 3 — Sampel Audit dan Cohen's Kappa

Buat sampel audit 15% dengan seed 123:

```powershell
python main.py --step sample_kappa
```

Perintah tersebut membuat `data/labeled/audit_sample_15pct.csv` berisi 988 ulasan.

Selanjutnya, labeli sampel tersebut **secara manual dan blind** (tanpa melihat label Gemini), lalu simpan hasilnya sebagai:

```text
data/labeled/audit_sample_15pct_done.csv
```

File hasil audit harus memiliki kolom label Gemini:

```text
Atraksi, Amenitas, Aksesibilitas, Harga
```

dan kolom label manual:

```text
Atraksi_manual, Amenitas_manual, Aksesibilitas_manual, Harga_manual
```

Hitung Cohen's kappa:

```powershell
python main.py --step check_kappa
```

Hasil audit final penelitian ini adalah **Cohen's kappa = 0,80**.

### Tahap 4 — Pembagian Data dan Pembentukan Pasangan Sekuens

```powershell
python main.py --step prepare
```

Tahap ini membagi 6.588 ulasan pada tingkat ulasan (*review-level split*) dengan rasio **80% train, 10% validation, dan 10% test** menggunakan seed 42. Pembagian dilakukan sebelum pembentukan pasangan aspek agar ulasan yang sama tidak masuk ke split yang berbeda.

Output:

```text
data/pairs/data_v5/train_wide.csv
data/pairs/data_v5/val_wide.csv
data/pairs/data_v5/test_wide.csv
data/pairs/data_v5/train_pairs.csv
data/pairs/data_v5/val_pairs.csv
data/pairs/data_v5/test_pairs.csv
```

File `*_pairs.csv` berisi kolom `aspect`, `comment_normalized`, dan `label`. Hanya aspek yang disebutkan yang dipertahankan, sehingga total instance dari seluruh data adalah 9.890 pasangan aspek–sentimen.

### Tahap 5 — Training

Pengaturan training yang sama untuk kedua model:

- maksimum panjang token: 128
- batch size: 8
- learning rate: `3e-5`
- weight decay: 0,01
- seed: 42
- checkpoint terbaik dipilih berdasarkan F1-macro validasi
- early stopping patience: 2 epoch
- pilihan epoch: 3 atau 5

Training IndoBERTweet:

```powershell
python main.py --step train --model indolem/indobertweet-base-uncased --epochs 5
```

Training IndoBERT sebagai baseline:

```powershell
python main.py --step train --model indobenchmark/indobert-base-p1 --epochs 5
```

Model terbaik dan riwayat pelatihan tersimpan di:

```text
models/indobertweet-base-uncased/best_model/
models/indobertweet-base-uncased/training_history.csv
models/indobert-base-p1/best_model/
models/indobert-base-p1/training_history.csv
```

File `training_history.csv` berisi loss pelatihan serta accuracy, F1-macro, precision, recall, dan loss validasi pada setiap epoch.

Untuk membandingkan epoch 3 dan 5, ganti `--epochs 5` menjadi `--epochs 3`. Karena folder output kedua epoch sama, **evaluasi dan ganti nama folder model serta file hasil epoch pertama sebelum menjalankan epoch berikutnya**, agar hasilnya tidak tertimpa. Contoh di PowerShell setelah selesai epoch 3:

```powershell
Rename-Item models\indobertweet-base-uncased indobertweet-base-uncased-epoch3
Rename-Item results\data_v6_predictions_indobertweet-base-uncased.csv data_v6_predictions_indobertweet-base-uncased-epoch3.csv
Rename-Item results\data_v6_misclassified_indobertweet-base-uncased.csv data_v6_misclassified_indobertweet-base-uncased-epoch3.csv
Rename-Item results\confusion_matrix_indobertweet-base-uncased.png confusion_matrix_indobertweet-base-uncased-epoch3.png
```

Lakukan hal yang sama untuk IndoBERT dengan mengganti nama modelnya.

### Tahap 6 — Evaluasi

Evaluasi IndoBERTweet:

```powershell
python main.py --step evaluate --model indolem/indobertweet-base-uncased --epochs 5
```

Evaluasi IndoBERT:

```powershell
python main.py --step evaluate --model indobenchmark/indobert-base-p1 --epochs 5
```

Metrik yang dicetak adalah accuracy, F1-macro, precision macro, recall macro, dan test loss. Nilai `--epochs` pada perintah evaluasi harus sama dengan jumlah epoch saat training agar tercatat benar di `metrics.csv`. Setiap evaluasi menambahkan satu baris ke `results/metrics.csv` dengan kolom `model`, `epochs`, `accuracy`, `f1_macro`, `precision_macro`, `recall_macro`, dan `test_loss`, sehingga hasil kedua model dan kedua pilihan epoch dapat dibandingkan dalam satu file.

File output tersimpan di folder `results/`:

```text
results/metrics.csv
results/data_v6_predictions_<nama-model>.csv
results/data_v6_misclassified_<nama-model>.csv
results/confusion_matrix_<nama-model>.png
```

---

## Jalan Pintas Jika Dataset Berlabel Sudah Ada

Apabila `data/labeled/data_v4_labeled.csv` dan hasil audit manual sudah tersedia, tahap pra-pemrosesan, pelabelan, dan pembuatan sampel tidak perlu diulang. Urutan yang dijalankan cukup:

```powershell
python main.py --step check_kappa
python main.py --step prepare
python main.py --step train --model indolem/indobertweet-base-uncased --epochs 5
python main.py --step evaluate --model indolem/indobertweet-base-uncased --epochs 5
python main.py --step train --model indobenchmark/indobert-base-p1 --epochs 5
python main.py --step evaluate --model indobenchmark/indobert-base-p1 --epochs 5
```

---

## Tentang Perintah `--step all`

Kode menyediakan perintah:

```powershell
python main.py --step all --model indolem/indobertweet-base-uncased --epochs 5
```

Perintah tersebut menjalankan **preprocess, label, prepare, train, dan evaluate** untuk satu model. Perintah ini **tidak disarankan** untuk reproduksi hasil final karena:

1. tahap `label` akan memanggil Gemini API lagi dan dapat menimpa dataset berlabel yang sudah divalidasi;
2. tahap `sample_kappa` dan `check_kappa` tidak termasuk di dalamnya;
3. hanya satu model yang dilatih, sedangkan penelitian ini membandingkan dua model.

Gunakan perintah per tahap seperti pada panduan di atas.

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'torch'`

PyTorch belum terinstall di environment yang aktif. Pastikan prompt menampilkan `(venv)`, lalu jalankan:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-local.txt
```

### `ModuleNotFoundError: No module named 'dotenv'`

Dependensi belum terinstall di environment yang aktif:

```powershell
pip install -r requirements-local.txt
```

### `GEMINI_API_KEY` tidak ditemukan

Periksa file `.env` di folder root repositori dan pastikan isinya:

```text
GEMINI_API_KEY=isi_api_key_di_sini
```

### File audit tidak ditemukan saat `check_kappa`

Pastikan hasil pelabelan manual sudah disimpan dengan nama dan lokasi persis berikut:

```text
data/labeled/audit_sample_15pct_done.csv
```

### Training sangat lambat

Periksa apakah GPU terbaca:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

Jika hasilnya `False`, training berjalan di CPU. Gunakan Google Colab dengan GPU T4 untuk training kedua model.

---

## Catatan Reproduksibilitas

- Seed pembagian data dan training: **42**
- Seed sampel audit kappa: **123**
- Rasio split: **80/10/10** pada tingkat ulasan
- Model utama: `indolem/indobertweet-base-uncased`
- Model baseline: `indobenchmark/indobert-base-p1`
- Model pelabelan: `gemini-3.5-flash-lite`, temperatur 0, batch 15
- Label numerik: Negatif = 0, Netral = 1, Positif = 2
- Folder `models/` dan `results/` tidak dimasukkan ke Git karena ukurannya besar dan merupakan hasil menjalankan pipeline.