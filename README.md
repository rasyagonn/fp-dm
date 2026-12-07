# Jigsaw Toxic Comment Classification

## Gambaran proyek

Deteksi komentar toksik membantu menandai komentar yang perlu ditinjau moderator. Proyek ini memakai komentar Wikipedia dari Jigsaw untuk memprediksi `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, dan `identity_hate`. Satu komentar bisa memiliki beberapa label positif atau semua label bernilai `0`. Karena itu, proyek ini menggunakan klasifikasi multi-label. Tujuan akhirnya adalah membandingkan pendekatan machine learning klasik dengan DistilBERT.

## Dataset dan preprocessing

- **Pemeriksaan kualitas.** Dataset berlabel awal berisi 159.571 komentar. Master memeriksa missing values, komentar kosong, ID ganda, dan nilai label di luar `0` dan `1`. Keempat pemeriksaan itu tidak menemukan masalah.
- **Duplikat.** Master memakai huruf kecil dan normalisasi whitespace sebagai kunci pengecekan duplikat. Dari 235 kelompok duplikat ternormalisasi, 41 kelompok memiliki konflik label. Kurasi mengeluarkan 84 baris dari kelompok berkonflik dan 215 salinan berlabel identik. Tersisa **159.272 komentar**.
- **Cleaning.** Master mendekode entitas HTML dan merapikan whitespace untuk membuat `clean_text`, sambil menyimpan teks asli dan kapitalisasi. Pemeriksaan setelah cleaning menemukan 0 duplikat tambahan.
- **Split bersama.** Iterative multi-label stratification dengan seed 42 menghasilkan **127.417 train**, **15.927 validation**, dan **15.928 test**. Master memeriksa ID, teks ternormalisasi, dan ketersediaan keenam label pada setiap split.
- **Shared TF-IDF.** Word TF-IDF memakai unigram dan bigram. Character TF-IDF memakai n-gram 3–5 karakter. Vocabulary dan IDF dipelajari dari train. Validation dan test ditransformasi memakai vectorizer yang sama. Setiap skenario membaca artefak sesuai urutan baris CSV master.

## Desain eksperimen

E0 adalah baseline bersama. E1–E4 adalah empat eksperimen klasik yang dikembangkan masing-masing anggota. E5 direncanakan sebagai tahap deep learning terpisah.

| Skenario | Fitur dan model | Pertanyaan atau fokus pengembangan |
| --- | --- | --- |
| [E0 — Baseline](notebooks/E0_baseline.ipynb) | Word TF-IDF + Logistic Regression | Ukur acuan awal. Uji preprocessing pendahuluan tersimpan di bagian 6. |
| [E1 — Naive Bayes](notebooks/E1_naive_bayes.ipynb) | Word TF-IDF + Multinomial Naive Bayes | Bandingkan classifier probabilistik sederhana dengan E0. Selanjutnya, pelajari pengaruh `alpha` dan kesalahan pada label langka. |
| [E2 — Weighted Logistic Regression](notebooks/E2_weighted_lr.ipynb) | Word TF-IDF + Logistic Regression berbobot | Bandingkan precision dan recall tiap label saat `class_weight="balanced"` dipakai. |
| [E3 — Character TF-IDF](notebooks/E3_character_tfidf.ipynb) | Character TF-IDF + Logistic Regression | Periksa apakah n-gram karakter membantu mengenali variasi ejaan. Catat juga waktu training. |
| [E4 — Linear SVM](notebooks/E4_linear_svm.ipynb) | Word TF-IDF + LinearSVC | Bandingkan F1, Average Precision, dan waktu training dengan E0. Gunakan decision score untuk AP. |
| E5 — DistilBERT | Tokenizer dan representasi kontekstual | Mulai dengan audit panjang token, lalu gunakan split yang sama untuk klasifikasi enam label. Statusnya masih rencana. |

## Struktur proyek

```text
.
├── README.md
├── AGENTS.md
├── .gitignore
├── 01_jigsaw_eda_simple.ipynb        # Referensi EDA awal dari ZIP Kaggle
├── data/                           # Lokal
│   ├── jigsaw_train_raw.csv        # Data berlabel Kaggle
│   └── processed/                  # Hasil master preprocessing
│       ├── jigsaw_train_split.csv
│       ├── jigsaw_validation_split.csv
│       └── jigsaw_test_split.csv
├── artifacts/                      # Lokal, dua vectorizer dan enam matriks sparse
└── notebooks/
    ├── 00_master_preprocessing.ipynb
    ├── 01_jigsaw_eda.ipynb
    ├── 01_shared_tfidf.ipynb
    ├── E0_baseline.ipynb
    ├── E1_naive_bayes.ipynb
    ├── E2_weighted_lr.ipynb
    ├── E3_character_tfidf.ipynb
    └── E4_linear_svm.ipynb
```

## Cara menjalankan

Gunakan `notebooks/` sebagai working directory kernel. Jika CSV master dan artefak TF-IDF dari tim sudah tersedia, langsung jalankan notebook skenario kamu. Gunakan output E0 yang tersimpan sebagai pembanding awal. Jika CSV yang kamu punya masih memakai nama lama, cukup ubah namanya sesuai tabel ini.

| Nama lama | Nama sekarang |
| --- | --- |
| `data/train.csv` | `data/jigsaw_train_raw.csv` |
| `data/processed/train.csv` | `data/processed/jigsaw_train_split.csv` |
| `data/processed/val.csv` | `data/processed/jigsaw_validation_split.csv` |
| `data/processed/test.csv` | `data/processed/jigsaw_test_split.csv` |

Untuk menyiapkan proyek dari awal, ekstrak `train.csv` dari `train.csv.zip` Kaggle dan simpan sebagai `data/jigsaw_train_raw.csv`. Ketiga file `*_split.csv` dibuat dari data berlabel tersebut. File `test.csv` dari Kaggle adalah data kompetisi yang terpisah. `.gitignore` mengecualikan `data/` dan `artifacts/`. [Dataset Jigsaw di Kaggle](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data)

Pasang dependensi pada environment kernel yang dipakai.

```bash
python -m pip install ipykernel pandas numpy scipy scikit-learn joblib matplotlib seaborn iterative-stratification==0.1.9
```

Jalankan notebook dalam urutan berikut.

1. [Master preprocessing](notebooks/00_master_preprocessing.ipynb) untuk menyiapkan tiga CSV bersama.
2. [Shared TF-IDF](notebooks/01_shared_tfidf.ipynb) untuk menyiapkan matriks dan vectorizer.
3. [E0 baseline](notebooks/E0_baseline.ipynb), bagian 1–5. Bagian 6 opsional dan memakai `snowballstemmer==3.2.1` untuk percobaan stemming.
4. E1–E4 sesuai pembagian anggota. Pakai CSV dan matriks bersama untuk membandingkan hasil.

## Metrik evaluasi

| Metrik | Cara membaca |
| --- | --- |
| **Macro-F1**, metrik utama | Hitung F1 per label, lalu rata-ratakan. Setiap label punya bobot sama. |
| Micro-F1 | Gabungkan semua keputusan label, lalu hitung F1. |
| Precision per label | Dari komentar yang ditandai positif, berapa yang benar-benar positif. |
| Recall per label | Dari semua komentar yang benar-benar positif, berapa yang ditemukan. |
| F1 per label | Gabungkan precision dan recall untuk satu label. |
| Average Precision (AP) per label | Ringkas kurva precision–recall berdasarkan urutan skor model. |

Gunakan validation untuk membandingkan skenario dan memilih konfigurasi. Gunakan test untuk evaluasi final setelah model, preprocessing, dan threshold ditetapkan. Laporkan juga waktu training.

## Progres saat ini

Master preprocessing dan shared TF-IDF sudah menghasilkan artefak bersama. Output baseline E0–E4 berikut tersimpan di notebook dan berasal dari validation.

| Skenario | Micro-F1 | Macro-F1 |
| --- | ---: | ---: |
| E0 — Logistic Regression | 0,6625 | 0,4757 |
| E1 — Multinomial Naive Bayes | 0,4725 | 0,2473 |
| E2 — Weighted Logistic Regression | 0,6837 | **0,5753** |
| E3 — Character TF-IDF | 0,6893 | 0,4910 |
| E4 — Linear SVM | **0,7169** | 0,5497 |
