
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_tabular")

X_train = pd.read_csv(os.path.join(DATA_DIR, "ds_34_x_train.csv"))
X_test = pd.read_csv(os.path.join(DATA_DIR, "ds_34_x_test.csv"))

# Hapus kolom ID
X_train = X_train.drop(columns=["Unnamed: 0"], errors="ignore")
X_test = X_test.drop(columns=["Unnamed: 0"], errors="ignore")

# Periksa jumlah baris identik
train_tuples = set(map(tuple, X_train.to_numpy()))
test_tuples = set(map(tuple, X_test.to_numpy()))

overlap = train_tuples.intersection(test_tuples)

print("=" * 55)
print("PEMERIKSAAN DATA LEAKAGE")
print("=" * 55)

print("Jumlah data train:", len(X_train))
print("Jumlah data test :", len(X_test))
print("Jumlah baris identik train-test:", len(overlap))

if len(overlap) == 0:
    print("HASIL: Tidak ditemukan baris fitur identik.")
else:
    print("PERHATIAN: Ditemukan baris fitur identik.")

print("=" * 55)
