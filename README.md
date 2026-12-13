# ToxiGuard · S8

ToxiGuard menjalankan moderasi komentar multilabel dengan tiga model dari S7. DistilBERT S5.3-A menjadi pilihan awal sesuai keputusan validation. LinearSVC memakai bundle C6 terkalibrasi. Hybrid Ensemble E7 memakai C6 dan checkpoint S5.3-C dengan bobot 50:50.

Analyzer menjalankan inferensi ketika tombol **Analyze Comment** ditekan. Halaman **Model Performance** membaca agregat evaluasi yang tersimpan dan **About** menjelaskan label, metode, serta batas penggunaan.

## Menjalankan aplikasi

Gunakan Python 3.13. Jalankan dari folder aplikasi. Untuk Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Untuk Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Buka http://localhost:8501. Instalasi memakai wheel PyTorch CPU. Aplikasi memuat C6 sesuai kebutuhan dan menyimpan maksimal satu checkpoint DistilBERT dalam cache bersama. Pemilihan checkpoint dan inferensi dikunci dalam satu operasi agar request antar-session tidak saling mengganti model. Hasil, waktu inferensi, dan pilihan pengguna disimpan per session.

## Persiapan Streamlit Community Cloud

Gunakan isi folder lokal `deployment_s8/` sebagai root repository untuk deployment. Folder tersebut memuat `app.py`, dependensi, konfigurasi dashboard, model inference, manifest S7, dan CSV agregat. Dari folder itu, aktifkan Git LFS sebelum memasukkan file model ke Git:

```bash
git init
git lfs install --local
git add .
git lfs ls-files
```

Periksa bahwa dua `model.safetensors` tercatat di Git LFS. Folder deployment memuat satu bundle C6, checkpoint S5.3-A, dan checkpoint S5.3-C. Setelah repository disetujui dan dipublikasikan, masukkan koordinat repository dan `app.py` pada Streamlit Community Cloud. Pilih Python 3.13 di **Advanced settings**. [Pengaturan deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Struktur file dan Git LFS](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization)

Hash model diperiksa saat model pertama kali dimuat. Jika Git LFS menghasilkan pointer tanpa model di checkout lokal, jalankan `git lfs pull` dari repository yang menyimpan file LFS tersebut. [Organisasi file Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization)

## Hasil verifikasi lokal

Lima tes otomatis lulus dengan `python -m unittest discover -s tests -v` dari root proyek. Tes menjalankan ketiga model dengan komentar netral, insult, obscene, threat, identity hate, dan kombinasi label. Tes juga memeriksa input kosong, HTML, Unicode, batas karakter dan token, referensi checkpoint setelah pergantian, dua request serentak, hash artefak, serta kesamaan skor dan prediksi dengan `scenarios/predict_comment.py`. Chrome menampilkan ketiga halaman, empat grafik, tabel benchmark, dan formula ensemble. Analyzer juga diuji pada lebar layar 390 px. Paket terpisah menjalankan ketiga model dengan artefaknya sendiri.

Pengukuran browser lokal menggunakan Windows, Intel Core i5-11400H, Python 3.13.3, Streamlit 1.68.0, dan dua thread CPU untuk inferensi. RAM RSS proses server tercatat **38 MiB** setelah startup, sekitar **202 MiB** pada Analyzer sebelum model dimuat, dan memuncak di **589 MiB** selama uji. Setelah pergantian DistilBERT → E7 → DistilBERT → E7, RSS pada saat hasil tampil sekitar **565 MiB**. Tes referensi model mengonfirmasi pelepasan checkpoint sebelumnya.

| Mode | Waktu memuat pada permintaan pertama | Inferensi dengan cache hangat |
| --- | ---: | ---: |
| DistilBERT S5.3-A | 5.270 ms | 39,4 ms |
| LinearSVC C6, setelah DistilBERT | 1.072 ms | 3,0 ms |
| Hybrid Ensemble E7, dengan C6 sudah di cache | 455 ms | 35,9 ms |

Klik pertama untuk DistilBERT memerlukan sekitar 6,50 detik hingga enam skor tampil di browser. Saat berpindah antara checkpoint S5.3-A dan S5.3-C, waktu memuat ulang berkisar 448–965 ms. Angka tersebut merupakan sampel dari pengujian lokal. Halaman Model Performance menampilkan benchmark S6 pada 160 komentar secara terpisah.

Resolusi dependensi untuk wheel Linux x86-64 Python 3.13, termasuk PyTorch CPU, lulus pemeriksaan `pip --dry-run`. Paket lokal berisi 25 file dengan ukuran sekitar 553 MB. Verifikasi startup, batas RAM, dan pengambilan objek Git LFS di Streamlit Community Cloud menunggu persetujuan publikasi.

---

# Jigsaw Toxic Comment Classification — Strategi Eksperimen V2

Proyek Data Mining ini membandingkan model klasik dan DistilBERT untuk menandai komentar Wikipedia berbahasa Inggris yang perlu ditinjau. Target Jigsaw berurutan dari `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, hingga `identity_hate`. Satu komentar dapat memiliki nol, satu, atau beberapa label positif. [Dataset Kaggle](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data)

## Tujuan

1. Memastikan dataset bersih, konsisten, dan dipisahkan tanpa kebocoran.
2. Membandingkan baseline **Logistic Regression, Multinomial Naive Bayes, Linear SVM, dan DistilBERT** dalam satu tabel evaluasi.
3. Mengembangkan teknik class imbalance, representasi teks, DistilBERT, dan decision threshold secara **paralel**.
4. Mengintegrasikan tiga komponen relevan pada model utama, melakukan ablation study, lalu final test.

## Data bersama

Master memeriksa data kosong, ID dan teks duplikat, serta validitas keenam target. Output sebelumnya mencatat **159.571** komentar awal dan **159.272** setelah kurasi. Kurasi mengeluarkan 84 baris dari kelompok berkonflik dan 215 salinan berlabel identik. Master menghasilkan `clean_text` dengan decoding entitas HTML dan normalisasi whitespace, termasuk strip. Teks asli dan label tetap tersimpan.

Iterative multi-label stratification dengan seed 42 menyiapkan tiga file bersama di `data/processed/`.

| Split         | Nama CSV                      |                               Baris |
| ------------- | ----------------------------- | ----------------------------------: |
| Train         | `jigsaw_train_split.csv`      |                             127.417 |
| Validation    | `jigsaw_validation_split.csv` |                              15.927 |
| Test internal | `jigsaw_test_split.csv`       | 15.928 dari output master tersimpan |

Word TF-IDF memakai unigram dan bigram, lowercase oleh vectorizer, `min_df=3`, `max_features=100000`, `sublinear_tf=True`, serta normalisasi L2. Vocabulary dan IDF dipelajari dari train. LR, NB, dan SVM memakai matriks yang sama. S3 juga memakai Character TF-IDF bersama, sedangkan S5 menggunakan tokenizer DistilBERT pada split yang sama.

## Skenario

| Skenario                                        | Fokus                                                                                  | Peran                                                                                                                                             |
| ----------------------------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| [S1](scenarios/S1_model_benchmarking.ipynb)     | Benchmark LR, Multinomial NB, Linear SVM, Decision Tree, Random Forest, dan DistilBERT | Lima model klasik dan baseline B4 DistilBERT sudah dievaluasi.                                                                                    |
| [S2](scenarios/S2_class_imbalance.ipynb)        | Imbalance                                                                              | Siap memilih satu varian per run, yaitu kontrol, balanced weighting, custom weighting, atau label-aware oversampling train.                       |
| [S3](scenarios/S3_text_representation.ipynb)    | Representasi teks                                                                      | Siap memilih Word, Character, Hybrid, atau Weighted Hybrid TF-IDF. Classifier kontrolnya Logistic Regression tanpa bobot.                         |
| [S4](scenarios/S4_threshold_optimization.ipynb) | Optimasi threshold                                                                     | S4.0 memverifikasi ambang default LR dan LinearSVC. S4.1–S4.3 menyiapkan global, per label, dan batas minimum precision/recall.                   |
| [S5](scenarios/S5_deep_learning.ipynb)          | Deep Learning Enhancement                                                              | S5.0 selesai dan masuk baris B4 di S1. S5.1–S5.5 menyiapkan variasi panjang input, learning rate, weight decay, frozen encoder, dan weighted BCE. |

**S2–S5 bisa dikembangkan paralel** dengan kontrol yang sama. S2 dan S3 memakai kontrol Logistic Regression, S4 mulai dari `val_scores_lr.csv` dan dapat memakai skor SVM sesuai metadata. S5 menjalankan DistilBERT secara terpisah. Setiap eksperimen S5 mengubah satu faktor dari S5.0. B4 di S1 hanya memakai S5.0.

## Evaluasi bersama

Metrik utama **Macro-F1**, dengan Micro-F1, precision, recall, F1, Average Precision per label, dan macro-AP sebagai pelengkap. Pada baseline, ambang model probabilistik adalah `>= 0.5` dan batas decision score LinearSVC adalah `>= 0`. AP dihitung dari skor kontinu. F1 setelah tuning ambang pada validation yang sama bisa terlalu optimistis. Catat konfigurasi, waktu fit/inference, serta set dan urutan ID pada setiap hasil skor yang diekspor.

Gunakan validation untuk eksperimen dan pemilihan. Setelah baseline terkumpul, pilih kandidat, integrasikan tiga komponen yang kompatibel, lalu lakukan ablation terhadap model penuh dengan melepas satu komponen per percobaan. Jika model utama berbeda, hasil S2/S3 pada Logistic Regression tetap berstatus studi komponen pendahuluan. Bekukan keputusan sebelum evaluasi final pada test.

## Cara menjalankan

1. Gunakan `notebooks/` sebagai working directory untuk EDA dan preprocessing, serta `scenarios/` untuk notebook skenario. Jika master split dan artefak dari tim sudah tersedia, langsung buka notebook skenario kamu.
2. Untuk memulai dari awal, ekstrak `train.csv` Kaggle sebagai `data/jigsaw_train_raw.csv`. Jalankan [master preprocessing](notebooks/00_master_preprocessing.ipynb), lalu [shared TF-IDF](notebooks/01_shared_tfidf.ipynb). Dataset dan artefak berada di penyimpanan lokal.
3. Jalankan [S1](scenarios/S1_model_benchmarking.ipynb) dengan `pandas`, `numpy`, `scipy`, `scikit-learn`, dan `joblib` di kernel. Sel grafik memakai `matplotlib` dan `seaborn`. S1 menggunakan artefak Word TF-IDF bersama dan menyimpan hasil di `outputs/baseline/`.
4. Untuk S2 atau S3, pilih satu `variant` sebelum menjalankan notebook. Untuk S4, pilih `model_id` dari tabel S1. Notebook membaca skor validation dan menulis metrik serta ambang per label ke `outputs/s4/<model_id>/`.
5. Untuk S5, gunakan kernel PyTorch CUDA, Transformers, checkpoint DistilBERT, serta `val_scores_lr.csv` untuk verifikasi ID. Jalankan `run_id = "S5.0"`. S1 membaca `metrics.csv`, `per_label_metrics.csv`, dan `val_scores_distilbert.csv` dari `outputs/s5/` untuk mengisi B4 setelah baseline selesai. Varian S5 disimpan di subfolder terpisah.

## Struktur inti

```text
notebooks/
  01_jigsaw_eda.ipynb
  00_master_preprocessing.ipynb
  01_shared_tfidf.ipynb
scenarios/
  S1_model_benchmarking.ipynb
  S2_class_imbalance.ipynb
  S3_text_representation.ipynb
  S4_threshold_optimization.ipynb
  S5_deep_learning.ipynb
outputs/baseline/
  metrics.csv
  per_label_metrics.csv
  val_scores_distilbert.csv
  val_scores_lr.csv
  val_scores_nb.csv
  val_scores_svm.csv
  val_scores_tree.csv
  val_scores_rf.csv
```

Lampiran S1–S3 menyimpan catatan eksperimen terdahulu. Hasil uji awal Decision Tree ada di `outputs/tree_trial/`. [Riwayat notebook E0–E4 di Git](https://github.com/rasyagonn/fp-dm/tree/dfd18675c5edd1de70034f5588cb989813e9c674/notebooks)

## Hasil S1 pada validation

| Baseline                |   Macro-F1 | Micro-F1 | Macro-AP |
| ----------------------- | ---------: | -------: | -------: |
| Logistic Regression     |     0,4757 |   0,6625 |   0,6127 |
| Multinomial Naive Bayes |     0,2473 |   0,4725 |   0,4240 |
| LinearSVC               | **0,5497** |   0,7169 |   0,6164 |
| DistilBERT              |     0,5286 |   0,7822 |   0,6684 |
| Decision Tree           |     0,4748 |   0,6069 |   0,4063 |
| Random Forest           |     0,0012 |   0,0017 |   0,4932 |

Decision Tree dan Random Forest memakai Word TF-IDF yang sama, kedalaman maksimal 12, dan minimal 5 contoh per leaf. Random Forest memakai 30 pohon per label dan `max_features="sqrt"`. Pada threshold 0,5, Random Forest menghasilkan 3 prediksi label positif dari 95.562 keputusan label di validation.

## Referensi utama

_An Integrated Transformer Architecture for Automated Detection of Toxic Language and Sentiment in Online Comments_ (IEEE, 2026, DOI `10.1109/IC-ICNS68863.2026.11537651`). Proyek ini berfokus pada bagian toxicity. Kesetaraan split dan protokol perlu diperiksa sebelum membandingkan skor dengan paper.
