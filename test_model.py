
import os
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. LOKASI FILE
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "best_model.pkl"
)

X_TEST_PATH = os.path.join(
    BASE_DIR, "data_tabular", "ds_34_x_test.csv"
)

Y_TEST_PATH = os.path.join(
    BASE_DIR, "data_tabular", "ds_34_y_test.csv"
)

# =====================================
# 2. MEMUAT MODEL
# =====================================

print("=" * 55)
print("PENGUJIAN MODEL FRUITMATURITY AI")
print("=" * 55)

model = joblib.load(MODEL_PATH)

print("\nModel berhasil dimuat!")

# =====================================
# 3. MEMUAT DATA TESTING
# =====================================

X_test = pd.read_csv(X_TEST_PATH)
y_test = pd.read_csv(Y_TEST_PATH)

# Menghapus kolom ID jika tersedia
X_test = X_test.drop(
    columns=["Unnamed: 0"],
    errors="ignore"
)

y_test = y_test.drop(
    columns=["Unnamed: 0"],
    errors="ignore"
)

# Mengambil kolom target
if y_test.shape[1] == 1:
    y_test = y_test.iloc[:, 0]
else:
    raise ValueError(
        "Kolom target tidak sesuai. Periksa file y_test."
    )

# =====================================
# 4. PREDIKSI
# =====================================

y_pred = model.predict(X_test)

# =====================================
# 5. EVALUASI
# =====================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

print("\nHASIL EVALUASI MODEL")
print("-" * 55)

print(f"Jumlah data testing : {len(X_test)}")
print(f"Accuracy            : {accuracy:.6f}")
print(f"Precision           : {precision:.6f}")
print(f"Recall              : {recall:.6f}")
print(f"F1-Score            : {f1:.6f}")

# =====================================
# 6. CLASSIFICATION REPORT
# =====================================

print("\nCLASSIFICATION REPORT")
print("-" * 55)

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# =====================================
# 7. CONFUSION MATRIX
# =====================================

print("\nCONFUSION MATRIX")
print("-" * 55)

print(confusion_matrix(y_test, y_pred))

# =====================================
# 8. MENYIMPAN HASIL PREDIKSI
# =====================================

hasil = pd.DataFrame({
    "Kelas_Aktual": y_test.values,
    "Kelas_Prediksi": y_pred
})

hasil["Status"] = (
    hasil["Kelas_Aktual"] == hasil["Kelas_Prediksi"]
).map({
    True: "Benar",
    False: "Salah"
})

OUTPUT_PATH = os.path.join(
    BASE_DIR, "models", "hasil_testing.csv"
)

hasil.to_csv(OUTPUT_PATH, index=False)

print("\nFile hasil pengujian berhasil disimpan:")
print(OUTPUT_PATH)

print("\n" + "=" * 55)
print("PENGUJIAN SELESAI")
print("=" * 55)
