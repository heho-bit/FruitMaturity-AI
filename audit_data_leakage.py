
import os
import pandas as pd
import numpy as np

from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

# ==========================================
# 1. LOKASI DATASET
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data_tabular")

X_TRAIN_PATH = os.path.join(DATA_DIR, "ds_34_x_train.csv")
Y_TRAIN_PATH = os.path.join(DATA_DIR, "ds_34_y_train.csv")

X_TEST_PATH = os.path.join(DATA_DIR, "ds_34_x_test.csv")
Y_TEST_PATH = os.path.join(DATA_DIR, "ds_34_y_test.csv")

print("=" * 60)
print("AUDIT DATA LEAKAGE - FRUITMATURITY AI")
print("=" * 60)

# ==========================================
# 2. MEMUAT DATA
# ==========================================

X_train = pd.read_csv(X_TRAIN_PATH)
y_train = pd.read_csv(Y_TRAIN_PATH)

X_test = pd.read_csv(X_TEST_PATH)
y_test = pd.read_csv(Y_TEST_PATH)

# Menghapus kolom ID
X_train = X_train.drop(columns=["Unnamed: 0"], errors="ignore")
X_test = X_test.drop(columns=["Unnamed: 0"], errors="ignore")

y_train = y_train.drop(columns=["Unnamed: 0"], errors="ignore")
y_test = y_test.drop(columns=["Unnamed: 0"], errors="ignore")

if y_train.shape[1] != 1 or y_test.shape[1] != 1:
    raise ValueError("Format kolom target tidak sesuai.")

y_train = y_train.iloc[:, 0]
y_test = y_test.iloc[:, 0]

print("\n1. INFORMASI DATASET")
print("-" * 60)

print("Data training :", X_train.shape)
print("Data testing  :", X_test.shape)
print("Jumlah fitur  :", X_train.shape[1])

# ==========================================
# 3. PEMERIKSAAN FITUR
# ==========================================

print("\n2. PEMERIKSAAN FITUR")
print("-" * 60)

print("Kolom train dan test sama:",
      list(X_train.columns) == list(X_test.columns))

print("Jumlah fitur train:", X_train.shape[1])
print("Jumlah fitur test :", X_test.shape[1])

print("Missing train:", X_train.isnull().sum().sum())
print("Missing test :", X_test.isnull().sum().sum())

# ==========================================
# 4. PEMERIKSAAN DUPLIKASI
# ==========================================

print("\n3. PEMERIKSAAN DUPLIKASI")
print("-" * 60)

print("Duplikat train:", X_train.duplicated().sum())
print("Duplikat test :", X_test.duplicated().sum())

gabungan = pd.concat(
    [X_train, X_test],
    ignore_index=True
)

duplikat_silang = X_train.merge(
    X_test,
    how="inner"
)

print("Baris fitur identik antara train dan test:",
      len(duplikat_silang))

# ==========================================
# 5. PEMERIKSAAN TARGET
# ==========================================

print("\n4. DISTRIBUSI TARGET")
print("-" * 60)

print("Distribusi train:")
print(y_train.value_counts().sort_index())

print("\nDistribusi test:")
print(y_test.value_counts().sort_index())

print("\nKorelasi target tidak dihitung langsung karena "
      "target bukan bagian dari fitur.")

# ==========================================
# 6. MUTUAL INFORMATION
# ==========================================

print("\n5. MUTUAL INFORMATION FITUR")
print("-" * 60)

mi = mutual_info_classif(
    X_train,
    y_train,
    random_state=42
)

hasil_mi = pd.DataFrame({
    "Fitur": X_train.columns,
    "Mutual_Information": mi
}).sort_values(
    by="Mutual_Information",
    ascending=False
)

print(hasil_mi.to_string(index=False))

# ==========================================
# 7. RANDOM FOREST CROSS VALIDATION
# ==========================================

print("\n6. CROSS VALIDATION")
print("-" * 60)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

print("Accuracy setiap fold:", scores)
print("Rata-rata accuracy:", scores.mean())
print("Standar deviasi:", scores.std())

# ==========================================
# 8. SIMPAN HASIL AUDIT
# ==========================================

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "models",
    "hasil_audit_mutual_information.csv"
)

hasil_mi.to_csv(OUTPUT_PATH, index=False)

print("\nHasil Mutual Information disimpan di:")
print(OUTPUT_PATH)

print("\n" + "=" * 60)
print("AUDIT SELESAI")
print("=" * 60)
