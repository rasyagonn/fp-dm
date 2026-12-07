# AGENTS.md — Jigsaw Toxic Comment Classification (Strategi V2)

## 1. Peran dan prinsip
Kamu adalah coding agent untuk proyek akhir Data Mining mahasiswa, bukan platform MLOps. Kerjakan perubahan sekecil mungkin, hasil harus mudah diperiksa di Jupyter Notebook. Jangan menyetujui klaim yang tidak didukung output eksperimen. Utamakan correctness, reproducibility, interpretability, dan simplicity.

**WAJIB sebelum coding:** baca notebook yang sudah ada, README (jika ada), dan cek struktur/path aktual. Pertahankan kode, data, dan output historis; jangan menimpa eksperimen lama tanpa backup. Laporkan asumsi, kendala, serta perubahan yang benar-benar dijalankan.

## 2. Masalah penelitian dan data
- Task: supervised **multi-label binary classification** pada komentar berbahasa Inggris, bukan multiclass atau sentiment analysis.
- Label berurutan: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`.
- Sumber: dataset berlabel Jigsaw Toxic Comment Classification Challenge (`train.csv`, 159.571 baris awal menurut audit). Jangan gunakan Kaggle `test_labels.csv` berisi -1 sebagai label training.
- Paper referensi: *An Integrated Transformer Architecture for Automated Detection of Toxic Language and Sentiment in Online Comments* (IEEE 2026; DOI 10.1109/IC-ICNS68863.2026.11537651). Paper menguji BERT untuk toxicity dan RoBERTa untuk sentiment. Proyek kita **hanya toxicity**. Skor paper adalah klaim literatur, bukan skor eksperimen lokal yang langsung dapat dibandingkan tanpa kecocokan protokol.
- Master preprocessing lama menggunakan kurasi duplikat/konflik label, minimal cleaning, dan iterative multi-label stratification ~80/10/10. Output sebelumnya melaporkan 159.272 baris hasil kurasi. Angka tersebut adalah hasil historis; verifikasi dari output aktual sebelum menuliskannya sebagai hasil baru.

## 3. Keputusan desain eksperimen yang telah disepakati
Ada **lima skenario penelitian**, plus integrasi dan ablation akhir.

| ID | Tujuan | Eksperimen awal yang boleh dikerjakan tanpa menunggu skenario lain |
|---|---|---|
| S1 | **Unified baseline benchmarking** ML + DL | OvR Logistic Regression, MultinomialNB, LinearSVC pada shared Word TF-IDF; baseline DistilBERT disediakan S4 |
| S2 | **Class imbalance handling** | Logistic Regression + Word TF-IDF tanpa weighting vs balanced weighting vs bobot moderat; sampling hanya jika terencana dan hanya train |
| S3 | **Text representation** | Logistic Regression tanpa class weighting; Word TF-IDF vs Character TF-IDF vs Hybrid TF-IDF |
| S4 | **Deep Learning** | `distilbert-base-uncased`: baseline, token-length audit, variasi max_length, learning rate, fine-tuning/regularisasi secara terbatas |
| S5 | **Threshold/decision optimization** | Mulai dari skor validation Logistic Regression; default vs global vs per-label threshold; nantinya terapkan protokol yang sama pada model lain |

**DistilBERT adalah jalur pengembangan S4 tersendiri**, tetapi baseline DistilBERT harus masuk tabel S1 sehingga perbandingan semua algoritma ML dan DL tetap terpusat. Jangan melatih DistilBERT duplikat di S1 dan S4.

## 4. Tahapan penelitian
1. Master EDA dan preprocessing bersama.
2. S1 benchmark awal; S2/S3/S4/S5 boleh berjalan **paralel** memakai kontrol yang telah dibekukan.
3. Satukan prediksi validation dan evaluasi semua baseline dengan protokol identik; pilih kandidat model utama.
4. Integrasi komponen yang menjanjikan dan **kompatibel** dengan model utama; jika model utama berubah, nyatakan alasan dan bedakan baseline vs pengembangan.
5. Ablation study terhadap **tiga komponen** pada full model (full vs tiga one-at-a-time removals); retrain untuk perubahan training/fitur, tak perlu retrain untuk threshold.
6. Bekukan seluruh keputusan, evaluasi test satu kali, analisis error, lalu bandingkan paper dengan keterbatasan kesetaraan eksperimen dijelaskan.

Hasil S2/S3 pada Logistic Regression adalah **studi komponen pendahuluan** jika model pemenang akhirnya bukan Logistic Regression; jangan mengklaim ini ablation dari model pemenang. S4 DistilBERT tambahan juga tidak otomatis menjadi novelty bila bukan pemenang benchmark.

## 5. Data preparation dan anti-leakage
- Gunakan `data/processed/jigsaw_train_split.csv`, `jigsaw_validation_split.csv`, dan `jigsaw_test_split.csv` dari master. **Jangan split ulang** pada setiap notebook.
- Pertahankan `id`, `comment_text`, `clean_text`, dan enam label; urutan label dan ID harus cocok di semua prediksi.
- Minimal cleaning: HTML entity decoding, whitespace normalization, strip. Jangan menghapus negasi, stopwords, tanda baca, melakukan stemming/lemmatization, atau lowercase permanen tanpa eksperimen yang jelas.
- Audit duplikat ternormalisasi dan konflik label dalam master. Jangan silently repair label.
- **Fit** TF-IDF hanya pada train. Validation/test hanya di-`transform`. Untuk semua baseline ML (LR/NB/SVM) gunakan **Word TF-IDF yang identik**; Character/Hybrid khusus S3.
- DistilBERT menggunakan tokenizer pretrained dan `attention_mask`, bukan TF-IDF. Sama **data split/targets/cleaning dasar**, berbeda representasi yang memang dibutuhkan arsitektur.
- Imbalance weights dihitung dari train saja; resampling hanya train. Jangan mencampur test dalam pemilihan model, threshold, fitur, preprocessing, atau hyperparameter.
- Cegah duplicate leakage dan periksa sebaran label (khususnya threat). Jika ada kebijakan yang mengubah baris master, semua eksperimen perlu regenerasi secara konsisten dan dicatat.

## 6. Konfigurasi awal S1 (bukan hyperparameter optimal)
- Shared Word `TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=3, max_features=100000, sublinear_tf=True)`; default L2 norm; vocabulary fit train.
- B1: `OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=1000, solver='liblinear', class_weight=None, random_state=42))`.
- B2: `OneVsRestClassifier(MultinomialNB(alpha=1.0))`.
- B3: `OneVsRestClassifier(LinearSVC(C=1.0, class_weight=None, random_state=42))`.
- B4: DistilBERT baseline dari S4; 6 output logits, BCE-with-logits, tanpa weighted loss pada kontrol awal, detail training dan checkpoint didokumentasikan sebelum running.
- Baseline benchmark **tidak** menggunakan balanced weight, hybrid, threshold tuning, dan search otomatis. Komponen tersebut menjadi eksperimen pengembangan terpisah.
- S1 **memuat dan memvalidasi artefak bersama yang sudah tersedia**. Jika belum lengkap, siapkan lewat notebook shared TF-IDF dari master yang sama sebelum menjalankan S1.

## 7. Protokol evaluasi wajib
- Metrik utama **Macro-F1** (rata-rata F1 keenam label), pendukung Micro-F1, precision/recall/F1 per label, Average Precision (AP) per label serta macro-AP, waktu fit dan inference (dengan catatan hardware bila tersedia).
- Gunakan default threshold di S1: LR/NB probabilitas >=0.5, LinearSVC decision score >=0. Jangan mengartikan LinearSVC score sebagai probabilitas.
- AP dihitung dari **skor kontinu**, bukan prediksi biner, dan tidak berubah akibat threshold.
- Untuk eksperimen threshold S5, hitung threshold menggunakan validation atau calibration/OOF train dengan prosedur yang sudah disepakati; bedakan hasil hasil pemilihan vs estimasi final. Evaluasi test hanya setelah freeze.
- Semua eksperimen menghasilkan CSV skor validation **dengan ID** dan enam kolom skor berurutan, serta `score_type` di metadata; pemeriksaan exact set dan order ID wajib. Gunakan format file yang stabil dan sederhana.
- Jangan membandingkan default-threshold satu model dengan optimized-threshold model lain lalu menyebutnya perbandingan algoritma murni. Catat kontrol dan perlakuan, perubahan tunggal, hipotesis dan hasil.
- Hindari cherry-picking, banyak percobaan tanpa batas, dan overfitting validation. Rencanakan beberapa konfigurasi sebelum eksperimen, catat seluruh hasil, termasuk yang menurun.

## 8. Model selection, integrasi, ablation
- Pilih baseline S1 menggunakan Macro-F1 validation dengan metrik per label dan biaya komputasi sebagai konteks. Jika ada perbedaan karena default threshold, jelaskan dan sajikan evaluasi threshold-tuned sebagai analisis lanjutan yang terpisah.
- Tiga komponen ablation ditetapkan **setelah** integrasi, dan harus ada dalam full model yang sama. Bukan tiga algoritma yang tidak kompatibel.
- Ablation minimal: full model, without-A, without-B, without-C; setiap pengurangan kembali ke nilai baseline komponen yang ditetapkan. Bandingkan Macro-F1, Micro-F1, AP, biaya dan per-label; threshold sendiri tidak memerlukan retrain.
- Tidak perlu klaim 'novel method' tanpa kontribusi yang benar-benar dibuktikan.

## 9. Gaya coding/notebook
- Jupyter Notebook linear, bagian Markdown singkat (tujuan, metode, hasil, interpretasi). Pakai pandas, numpy, scipy, scikit-learn, joblib; untuk S4 baru torch/transformers.
- **JANGAN** membuat custom class, generator proyek, pipeline auto-eksperimen, helper rumit, YAML config, registry, banyak file `.py`, CLI, dynamic path discovery, dashboard, atau abstraksi berlebih.
- Path sederhana, konsisten dengan struktur proyek aktual; jangan hardcode path komputer pribadi. Tampilkan input/output file secara jelas.
- Pertahankan sparse TF-IDF; jangan `.toarray()` seluruh dataset. Jangan load CSV test pada training/tuning.
- Set seed saat relevan, catat dependency library, pastikan cell berjalan dari atas ke bawah, output hanya dari eksekusi nyata; kesalahan resource atau dependency dijelaskan jujur.
- Jangan membuat grafik tanpa tujuan atau menambahkan model baru tanpa permintaan.

## 10. Struktur proyek target (sesuaikan dengan file aktual)
```
project/
  AGENTS.md
  README.md
  data/processed/jigsaw_train_split.csv, jigsaw_validation_split.csv, jigsaw_test_split.csv
  artifacts/word_tfidf.joblib, X_train_word.npz, X_val_word.npz
  notebooks/
    00_master_preprocessing.ipynb
    01_shared_tfidf.ipynb       # jika sudah ada
  scenarios/                   # working directory untuk notebook skenario
    S1_model_benchmarking.ipynb
    S2_class_imbalance.ipynb
    S3_text_representation.ipynb
    S4_deep_learning.ipynb
  outputs/baseline/               # metrics.csv, per_label_metrics.csv, val_scores_*.csv
```
Gunakan notebook lama untuk refactor dan simpan kode serta output historisnya. S5 baru menggunakan notebook evaluasi lama jika ada yang cocok dan ditempatkan di `scenarios/` saat tersedia. Jangan membuat placeholder kosong atau skor fiktif.

## 11. Batas scope saat ini
**Jalankan S1 baseline Machine Learning.** Refactor notebook lama untuk menyiapkan S2, S3, dan awal S4. Pertahankan LinearSVC sebagai bagian S1 dan tandai DistilBERT pending sampai baseline S4 tersedia. Saat refactor ini, training S2–S4, optimasi threshold, integrasi, ablation, dan evaluasi test ditunda.

## 12. Checklist selesai S1
- [x] CSV master train dan val tersedia. Jumlah, ID, dan label terverifikasi.
- [x] Shared Word TF-IDF cocok dengan train/val. Vocabulary dan IDF berasal dari train.
- [x] Tiga model ML dilatih dengan kontrol yang sama.
- [x] Macro-F1, Micro-F1, AP, dan tabel per label dihitung pada threshold default.
- [x] ID dan skor enam label diekspor untuk ketiga model.
- [x] Ringkasan benchmark disimpan. DistilBERT berstatus *pending* hingga hasil S4 tersedia.
- [x] S1 memakai train dan validation, dengan konfigurasi awal tanpa tuning, weighting, atau resampling.
- [x] README sesuai kondisi aktual. Kode dan output historis dipertahankan.
