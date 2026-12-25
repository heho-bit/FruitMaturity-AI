
import os
import pandas as pd

# ==========================================
# 1. MENENTUKAN LOKASI DATASET
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data_tabular")

# ==========================================
# 2. MEMBACA DATASET
# ==========================================

print("=" * 55)
print("PEMERIKSAAN DATASET FRUITMATURITY AI")
print("=" * 55)

X_train = pd.read_csv(
    os.path.join(DATA_DIR, "ds_34_x_train.csv")
)

y_train = pd.read_csv(
    os.path.join(DATA_DIR, "ds_34_y_train.csv")
)

X_test = pd.read_csv(
    os.path.join(DATA_DIR, "ds_34_x_test.csv")
)

y_test = pd.read_csv(
    os.path.join(DATA_DIR, "ds_34_y_test.csv")
)

print("\n1. UKURAN DATASET")
print("X Train:", X_train.shape)
print("Y Train:", y_train.shape)
print("X Test :", X_test.shape)
print("Y Test :", y_test.shape)

# ==========================================
# 3. PEMERIKSAAN KOLOM
# ==========================================

print("\n2. PEMERIKSAAN KOLOM")

print("Kolom X Train:")
print(X_train.columns.tolist())

print("\nKolom Y Train:")
print(y_train.columns.tolist())

print("\nKolom X Test:")
print(X_test.columns.tolist())

print("\nKolom Y Test:")
print(y_test.columns.tolist())

# ==========================================
# 4. PEMERIKSAAN MISSING VALUES
# ==========================================

print("\n3. MISSING VALUES")

print("Missing X Train:", X_train.isnull().sum().sum())
print("Missing Y Train:", y_train.isnull().sum().sum())
print("Missing X Test :", X_test.isnull().sum().sum())
print("Missing Y Test :", y_test.isnull().sum().sum())

# ==========================================
# 5. PEMERIKSAAN DUPLIKASI
# ==========================================

print("\n4. DUPLIKASI DATA")

print("Duplikat X Train:", X_train.duplicated().sum())
print("Duplikat X Test :", X_test.duplicated().sum())

# ==========================================
# 6. PEMERIKSAAN JUMLAH BARIS
# ==========================================

print("\n5. KESESUAIAN JUMLAH DATA")

print("X Train dan Y Train cocok:",
      len(X_train) == len(y_train))

print("X Test dan Y Test cocok:",
      len(X_test) == len(y_test))

# ==========================================
# 7. PEMERIKSAAN KECOCOKAN ID
# ==========================================

print("\n6. PEMERIKSAAN KECOCOKAN ID")

id_col = "Unnamed: 0"

id_ditemukan = all(
    id_col in df.columns
    for df in [X_train, y_train, X_test, y_test]
)

if id_ditemukan:

    id_train_cocok = X_train[id_col].reset_index(
        drop=True
    ).equals(
        y_train[id_col].reset_index(drop=True)
    )

    id_test_cocok = X_test[id_col].reset_index(
        drop=True
    ).equals(
        y_test[id_col].reset_index(drop=True)
    )

    print("ID Train cocok:", id_train_cocok)
    print("ID Test cocok :", id_test_cocok)

    # Memeriksa ID yang sama antara train dan test
    id_train_test_sama = set(
        X_train[id_col]
    ).intersection(
        set(X_test[id_col])
    )

    print(
        "ID Train dan Test tumpang tindih:",
        len(id_train_test_sama)
    )

else:
    print("Kolom ID tidak ditemukan pada seluruh dataset.")
    print("Pemeriksaan kecocokan ID tidak dapat dilakukan.")

# ==========================================
# 8. PEMERIKSAAN KOLOM FITUR
# ==========================================

print("\n7. KESESUAIAN KOLOM FITUR")

fitur_train = [
    col for col in X_train.columns
    if col != id_col
]

fitur_test = [
    col for col in X_test.columns
    if col != id_col
]

print(
    "Kolom fitur Train dan Test sama:",
    fitur_train == fitur_test
)

print("Jumlah fitur:", len(fitur_train))

# ==========================================
# 9. DISTRIBUSI TARGET
# ==========================================

print("\n8. DISTRIBUSI KELAS")

target_col = "0" if "0" in y_train.columns else y_train.columns[-1]

print("\nDistribusi kelas Train:")
print(y_train[target_col].value_counts().sort_index())

print("\nDistribusi kelas Test:")
print(y_test[target_col].value_counts().sort_index())

# ==========================================
# 10. CONTOH DATA
# ==========================================

print("\n9. CONTOH DATA FITUR")
print(X_train.head())

print("\n10. CONTOH DATA LABEL")
print(y_train.head())

# ==========================================
# 11. KESIMPULAN PEMERIKSAAN
# ==========================================

print("\n" + "=" * 55)
print("KESIMPULAN PEMERIKSAAN DATASET")
print("=" * 55)

semua_baris_cocok = (
    len(X_train) == len(y_train)
    and len(X_test) == len(y_test)
)

kolom_cocok = fitur_train == fitur_test

data_bersih = (
    X_train.isnull().sum().sum() == 0
    and X_test.isnull().sum().sum() == 0
    and y_train.isnull().sum().sum() == 0
    and y_test.isnull().sum().sum() == 0
)

print("Jumlah baris cocok:", semua_baris_cocok)
print("Kolom fitur cocok :", kolom_cocok)
print("Tidak ada missing values:", data_bersih)

if id_ditemukan:
    print("ID Train cocok:", id_train_cocok)
    print("ID Test cocok :", id_test_cocok)
    print("Tidak ada ID tumpang tindih:",
          len(id_train_test_sama) == 0)

print("\nPEMERIKSAAN SELESAI!")
