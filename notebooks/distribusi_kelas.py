import pandas as pd

# Membaca dataset label
y_train = pd.read_csv(
    "data_tabular/ds_34_y_train.csv"
)

y_test = pd.read_csv(
    "data_tabular/ds_34_y_test.csv"
)

# Mengambil kolom target
train_target = y_train["0"]
test_target = y_test["0"]

print("=" * 50)
print("DISTRIBUSI KELAS DATA TRAIN")
print("=" * 50)

print(train_target.value_counts().sort_index())

print("\nPersentase kelas train:")
print(
    train_target.value_counts(
        normalize=True
    ).sort_index() * 100
)

print("\n" + "=" * 50)
print("DISTRIBUSI KELAS DATA TEST")
print("=" * 50)

print(test_target.value_counts().sort_index())

print("\nPersentase kelas test:")
print(
    test_target.value_counts(
        normalize=True
    ).sort_index() * 100
)

print("\nJumlah kelas:", train_target.nunique())
print("Nama kelas:", sorted(train_target.unique()))