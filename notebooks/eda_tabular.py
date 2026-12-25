
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==================================================
# 1. MEMBACA DATASET
# ==================================================

BASE_PATH = "data_tabular"
OUTPUT_PATH = "notebooks/hasil_eda"

os.makedirs(OUTPUT_PATH, exist_ok=True)

X_train = pd.read_csv(
    f"{BASE_PATH}/ds_34_x_train.csv"
)
X_test = pd.read_csv(
    f"{BASE_PATH}/ds_34_x_test.csv"
)
y_train = pd.read_csv(
    f"{BASE_PATH}/ds_34_y_train.csv"
)
y_test = pd.read_csv(
    f"{BASE_PATH}/ds_34_y_test.csv"
)

# Mengambil target
target_train = y_train["0"]
target_test = y_test["0"]

print("=" * 60)
print("1. INFORMASI DATASET")
print("=" * 60)

print("X Train:", X_train.shape)
print("X Test :", X_test.shape)
print("Y Train:", y_train.shape)
print("Y Test :", y_test.shape)

# ==================================================
# 2. PEMERIKSAAN KESESUAIAN ID
# ==================================================

print("\n" + "=" * 60)
print("2. PEMERIKSAAN ID DATA")
print("=" * 60)

if "Unnamed: 0" in X_train.columns and \
   "Unnamed: 0" in y_train.columns:

    train_id_match = np.array_equal(
        X_train["Unnamed: 0"].to_numpy(),
        y_train["Unnamed: 0"].to_numpy()
    )

    print("ID Train cocok:", train_id_match)
else:
    train_id_match = False
    print("Kolom ID Train tidak ditemukan di kedua file.")

if "Unnamed: 0" in X_test.columns and \
   "Unnamed: 0" in y_test.columns:

    test_id_match = np.array_equal(
        X_test["Unnamed: 0"].to_numpy(),
        y_test["Unnamed: 0"].to_numpy()
    )

    print("ID Test cocok:", test_id_match)
else:
    test_id_match = False
    print("Kolom ID Test tidak ditemukan di kedua file.")

if not train_id_match or not test_id_match:
    raise ValueError(
        "ID X dan Y tidak cocok. Periksa kesesuaian data terlebih dahulu."
    )

# ==================================================
# 3. MENGHAPUS KOLOM ID
# ==================================================

# ID hanya dihapus setelah kesesuaian X dan Y terverifikasi.
X_train = X_train.drop(columns=["Unnamed: 0"])
X_test = X_test.drop(columns=["Unnamed: 0"])

print("\nJumlah fitur sensor:", X_train.shape[1])
print("Kolom fitur:")
print(X_train.columns.tolist())

# ==================================================
# 4. STATISTIK DESKRIPTIF
# ==================================================

print("\n" + "=" * 60)
print("3. STATISTIK DESKRIPTIF")
print("=" * 60)

print(X_train.describe().T)

X_train.describe().T.to_csv(
    f"{OUTPUT_PATH}/statistik_deskriptif.csv"
)

# ==================================================
# 5. PEMERIKSAAN TIPE DATA
# ==================================================

print("\n" + "=" * 60)
print("4. TIPE DATA")
print("=" * 60)

print(X_train.dtypes)

# ==================================================
# 6. DISTRIBUSI TARGET
# ==================================================

print("\n" + "=" * 60)
print("5. DISTRIBUSI TARGET")
print("=" * 60)

print(target_train.value_counts().sort_index())

plt.figure(figsize=(8, 5))
sns.countplot(
    x=target_train,
    color="steelblue"
)
plt.title("Distribusi Kelas Data Train")
plt.xlabel("Kelas")
plt.ylabel("Jumlah Data")
plt.tight_layout()
plt.savefig(
    f"{OUTPUT_PATH}/distribusi_kelas.png",
    dpi=300
)
plt.show()

# ==================================================
# 7. DISTRIBUSI FITUR
# ==================================================

print("\n" + "=" * 60)
print("6. DISTRIBUSI FITUR")
print("=" * 60)

X_train.hist(
    figsize=(18, 16),
    bins=30,
    edgecolor="black"
)

plt.suptitle(
    "Distribusi Seluruh Fitur Sensor",
    fontsize=16
)
plt.tight_layout()
plt.savefig(
    f"{OUTPUT_PATH}/distribusi_fitur.png",
    dpi=300
)
plt.show()

# ==================================================
# 8. KORELASI ANTARFITUR
# ==================================================

print("\n" + "=" * 60)
print("7. KORELASI ANTARFITUR")
print("=" * 60)

correlation = X_train.corr()

plt.figure(figsize=(18, 14))
sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    annot=False
)

plt.title("Correlation Heatmap Fitur Sensor")
plt.tight_layout()
plt.savefig(
    f"{OUTPUT_PATH}/correlation_heatmap.png",
    dpi=300
)
plt.show()

# ==================================================
# 9. KORELASI FITUR DENGAN TARGET
# ==================================================

print("\n" + "=" * 60)
print("8. RATA-RATA FITUR BERDASARKAN KELAS")
print("=" * 60)

data_train = X_train.copy()
data_train["Target"] = target_train.to_numpy()

mean_by_class = data_train.groupby(
    "Target"
).mean()

print(mean_by_class)

mean_by_class.to_csv(
    f"{OUTPUT_PATH}/rata_rata_fitur_per_kelas.csv"
)

# ==================================================
# 10. KESIMPULAN AWAL
# ==================================================

print("\n" + "=" * 60)
print("RINGKASAN EDA")
print("=" * 60)

print("Jumlah data train :", len(X_train))
print("Jumlah data test  :", len(X_test))
print("Jumlah fitur      :", X_train.shape[1])
print("Jumlah kelas      :", target_train.nunique())
print("Missing values    :", X_train.isnull().sum().sum())
print("ID Train cocok    :", train_id_match)
print("ID Test cocok     :", test_id_match)

print("\nEDA selesai!")
print("Hasil visualisasi tersimpan di:", OUTPUT_PATH)
