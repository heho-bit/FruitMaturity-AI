# 🍌 FruitMaturity AI

## 1. Deskripsi Proyek
FruitMaturity AI merupakan aplikasi berbasis Machine Learning yang digunakan untuk memprediksi tingkat kematangan buah pisang berdasarkan data sensor tabular.

Aplikasi ini dikembangkan menggunakan Python dan Streamlit sehingga pengguna dapat melakukan prediksi kematangan serta melihat hasil evaluasi model secara interaktif.

## 2. Tujuan Proyek
- Mengembangkan sistem prediksi tingkat kematangan buah pisang.
- Menerapkan algoritma Machine Learning untuk klasifikasi.
- Membandingkan performa beberapa model.
- Menampilkan hasil prediksi dan evaluasi melalui aplikasi web.

## 3. Dataset
Dataset yang digunakan berasal dari University of Bath Research Data Archive.

Sumber dataset:
https://researchdata.bath.ac.uk/1459/

Dataset terdiri dari data training dan testing dengan fitur sensor, seperti suhu, tekanan, kelembapan, dan sensor gas serta spektral.

Jumlah data:
- Data training: 18.819 baris.
- Data testing: 8.066 baris.
- Jumlah fitur: 27 fitur sensor (tidak termasuk kolom ID).

## 4. Kategori Kematangan
Sistem mengklasifikasikan kematangan pisang menjadi lima kelas:

1. Unripe (Belum Matang)
2. Ripe (Matang)
3. Beyond Ripe (Lewat Matang)
4. Over-ripe (Terlalu Matang)
5. Gone Off (Sudah Rusak)

## 5. Algoritma Machine Learning
Model yang digunakan untuk perbandingan:
- Random Forest
- Decision Tree
- K-Nearest Neighbors (KNN)

Model terbaik disimpan dalam format `.pkl` untuk digunakan pada aplikasi Streamlit.

## 6. Evaluasi Model
Evaluasi dilakukan menggunakan metrik:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 7. Teknologi
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## 8. Struktur Proyek
```text
FruitMaturity-AI/
├── assets/
├── data_tabular/
├── models/
├── notebooks/
├── app.py
├── train_model.py
├── test_model.py
├── audit_data_leakage.py
├── cek_dataset.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 9. Cara Menjalankan Aplikasi

Instal library yang diperlukan:

```bash
pip install -r requirements.txt
```

Jalankan aplikasi:

```bash
python -m streamlit run app.py
```

## 10. Pengembang
**FruitMaturity AI Project**

