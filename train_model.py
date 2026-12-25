
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. PERSIAPAN FOLDER
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_tabular")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# =====================================
# 2. MEMBACA DATASET
# =====================================

print("Membaca dataset...")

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

# =====================================
# 3. MENGHAPUS KOLOM ID
# =====================================

for df in [X_train, X_test]:
    if "Unnamed: 0" in df.columns:
        df.drop(columns=["Unnamed: 0"], inplace=True)

# Mengambil kolom target
target_col = "0" if "0" in y_train.columns else y_train.columns[-1]

y_train = y_train[target_col]
y_test = y_test[target_col]

# =====================================
# 4. VALIDASI DATA
# =====================================

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Kolom train dan test tidak sama!")

if len(X_train) != len(y_train):
    raise ValueError("Jumlah data X_train dan y_train tidak cocok!")

if len(X_test) != len(y_test):
    raise ValueError("Jumlah data X_test dan y_test tidak cocok!")

if X_train.isnull().any().any() or X_test.isnull().any().any():
    raise ValueError("Terdapat missing values pada fitur!")

print("Data berhasil dibaca dan divalidasi.")
print("Jumlah fitur:", X_train.shape[1])

# =====================================
# 5. MEMBUAT MODEL
# =====================================

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ])
}

# =====================================
# 6. TRAINING DAN EVALUASI
# =====================================

results = []
trained_models = {}

for name, model in models.items():

    print(f"\nMelatih model: {name}")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, average="weighted", zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    trained_models[name] = model

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(
        os.path.join(MODEL_DIR, f"confusion_matrix_{filename}.png")
    )
    plt.close()

# =====================================
# 7. PERBANDINGAN MODEL
# =====================================

results_df = pd.DataFrame(results)

print("\n===== HASIL PERBANDINGAN MODEL =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(MODEL_DIR, "hasil_evaluasi.csv"),
    index=False
)

# =====================================
# 8. MEMILIH MODEL TERBAIK
# =====================================

best_index = results_df["F1-Score"].idxmax()
best_model_name = results_df.loc[best_index, "Model"]
best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "best_model.pkl")
)

# Simpan nama fitur dan kelas untuk aplikasi
metadata = {
    "feature_names": list(X_train.columns),
    "classes": list(best_model.classes_),
    "model_name": best_model_name
}

joblib.dump(
    metadata,
    os.path.join(MODEL_DIR, "metadata.pkl")
)

print("\n=================================")
print("MODEL TERBAIK:", best_model_name)
print("F1-SCORE:", results_df.loc[best_index, "F1-Score"])
print("Model berhasil disimpan!")
print("=================================")
