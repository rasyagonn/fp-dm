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

| Split | Nama CSV | Baris |
|---|---|---:|
| Train | `jigsaw_train_split.csv` | 127.417 |
| Validation | `jigsaw_validation_split.csv` | 15.927 |
| Test internal | `jigsaw_test_split.csv` | 15.928 dari output master tersimpan |

Word TF-IDF memakai unigram dan bigram, lowercase oleh vectorizer, `min_df=3`, `max_features=100000`, `sublinear_tf=True`, serta normalisasi L2. Vocabulary dan IDF dipelajari dari train. LR, NB, dan SVM memakai matriks yang sama. S3 juga memakai Character TF-IDF bersama, sedangkan S4 menggunakan tokenizer DistilBERT pada split yang sama.

## Skenario
| Skenario | Fokus | Peran |
|---|---|---|
| [S1](scenarios/S1_model_benchmarking.ipynb) | Benchmark LR, Multinomial NB, Linear SVM, Decision Tree, Random Forest, dan DistilBERT | Lima model klasik sudah diuji. DistilBERT menunggu S4. |
| [S2](scenarios/S2_class_imbalance.ipynb) | Imbalance | Siap memilih satu varian per run, yaitu kontrol, balanced weighting, custom weighting, atau label-aware oversampling train. |
| [S3](scenarios/S3_text_representation.ipynb) | Representasi teks | Siap memilih Word, Character, Hybrid, atau Weighted Hybrid TF-IDF. Classifier kontrolnya Logistic Regression tanpa bobot. |
| [S4](scenarios/S4_deep_learning.ipynb) | Deep learning | Kode baseline DistilBERT dan audit token sudah disiapkan. Baseline belum dijalankan. |
| S5 | Optimasi threshold | Mulai dari skor validation. Rencana mencakup default, global, per label, serta batas precision/recall. Notebook S5 akan ditempatkan di `scenarios/` saat tersedia. |

**S2–S5 bisa dikembangkan paralel** dengan kontrol yang sama. S2 dan S3 memakai kontrol Logistic Regression, S4 mengerjakan DistilBERT secara terpisah, dan S5 bisa mulai dari `val_scores_lr.csv` dengan mengubah keputusan tanpa training ulang. Protokol S5 membedakan probabilitas LR/NB/DistilBERT dari decision score SVM.

## Evaluasi bersama

Metrik utama **Macro-F1**, dengan Micro-F1, precision, recall, F1, Average Precision per label, dan macro-AP sebagai pelengkap. Pada baseline, ambang model probabilistik adalah `>= 0.5` dan batas decision score LinearSVC adalah `>= 0`. AP dihitung dari skor kontinu. Catat konfigurasi, waktu fit/inference, serta set dan urutan ID pada setiap hasil skor yang diekspor.

Gunakan validation untuk eksperimen dan pemilihan. Setelah baseline terkumpul, pilih kandidat, integrasikan tiga komponen yang kompatibel, lalu lakukan ablation terhadap model penuh dengan melepas satu komponen per percobaan. Jika model utama berbeda, hasil S2/S3 pada Logistic Regression tetap berstatus studi komponen pendahuluan. Bekukan keputusan sebelum evaluasi final pada test.

## Cara menjalankan

1. Gunakan `notebooks/` sebagai working directory untuk EDA dan preprocessing, serta `scenarios/` untuk notebook skenario. Jika master split dan artefak dari tim sudah tersedia, langsung buka notebook skenario kamu.
2. Untuk memulai dari awal, ekstrak `train.csv` Kaggle sebagai `data/jigsaw_train_raw.csv`. Jalankan [master preprocessing](notebooks/00_master_preprocessing.ipynb), lalu [shared TF-IDF](notebooks/01_shared_tfidf.ipynb). Dataset dan artefak berada di penyimpanan lokal.
3. Jalankan [S1](scenarios/S1_model_benchmarking.ipynb) dengan `pandas`, `numpy`, `scipy`, `scikit-learn`, dan `joblib` di kernel. S1 menggunakan artefak Word TF-IDF yang tersedia. Hasilnya ada di `outputs/baseline/`.
4. Untuk S2 atau S3, pilih satu `variant` sebelum menjalankan notebook. Untuk S4, siapkan PyTorch, Transformers, dan checkpoint DistilBERT. Serahkan tiga CSV dari `outputs/s4/` kepada tim S1 setelah hasil baseline tersedia dan ID validation cocok.

## Struktur inti

```text
notebooks/
  01_jigsaw_eda.ipynb
  00_master_preprocessing.ipynb
  01_shared_tfidf.ipynb
  E1_naive_bayes.ipynb            # Catatan historis
scenarios/
  S1_model_benchmarking.ipynb
  S2_class_imbalance.ipynb
  S3_text_representation.ipynb
  S4_deep_learning.ipynb
outputs/baseline/
  metrics.csv
  per_label_metrics.csv
  val_scores_lr.csv
  val_scores_nb.csv
  val_scores_svm.csv
  val_scores_tree.csv
  val_scores_rf.csv
```

Kode dan hasil E0 serta E4 lama ada di lampiran S1. Hasil balanced weighting E2 dan Character TF-IDF E3 tersimpan di lampiran notebook masing-masing. [Eksperimen awal Naive Bayes](notebooks/E1_naive_bayes.ipynb)

## Hasil S1 pada validation

| Baseline | Macro-F1 | Micro-F1 | Macro-AP |
|---|---:|---:|---:|
| Logistic Regression | 0,4757 | 0,6625 | 0,6127 |
| Multinomial Naive Bayes | 0,2473 | 0,4725 | 0,4240 |
| LinearSVC | **0,5497** | **0,7169** | **0,6164** |
| DistilBERT | Pending | — | — |
| Decision Tree | 0,4748 | 0,6069 | 0,4063 |
| Random Forest | 0,0012 | 0,0017 | 0,4932 |

Decision Tree dan Random Forest memakai Word TF-IDF yang sama, kedalaman maksimal 12, dan minimal 5 contoh per leaf. Random Forest memakai 30 pohon per label dan `max_features="sqrt"`. Pada threshold 0,5, Random Forest menghasilkan 3 prediksi label positif dari 95.562 keputusan label di validation.

## Referensi utama

*An Integrated Transformer Architecture for Automated Detection of Toxic Language and Sentiment in Online Comments* (IEEE, 2026, DOI `10.1109/IC-ICNS68863.2026.11537651`). Proyek ini berfokus pada bagian toxicity. Kesetaraan split dan protokol perlu diperiksa sebelum membandingkan skor dengan paper.
