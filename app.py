
import os
import glob
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="FruitMaturity AI",
    page_icon="🍌",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
EVALUATION_PATH = os.path.join(BASE_DIR, "models", "hasil_evaluasi.csv")
TESTING_PATH = os.path.join(BASE_DIR, "models", "hasil_testing.csv")
TRAIN_PATH = os.path.join(BASE_DIR, "data_tabular", "ds_34_x_train.csv")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ==========================================
# 2. LABEL KELAS
# ==========================================

NAMA_KELAS = {
    1: "Belum Matang (Unripe)",
    2: "Matang (Ripe)",
    3: "Lewat Matang (Beyond Ripe)",
    4: "Terlalu Matang (Over-ripe)",
    5: "Sudah Rusak (Gone Off)"
}

# ==========================================
# 3. MEMUAT MODEL DAN DATA
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    train_data = pd.read_csv(TRAIN_PATH)
    evaluation_data = pd.read_csv(EVALUATION_PATH)

    if os.path.exists(TESTING_PATH):
        testing_data = pd.read_csv(TESTING_PATH)
    else:
        testing_data = pd.DataFrame()

    return train_data, evaluation_data, testing_data


try:
    model = load_model()

    train_data, evaluation_data, testing_data = load_data()

except Exception as e:
    st.error(f"Gagal memuat file: {e}")
    st.stop()

# ==========================================
# 4. FITUR SENSOR
# ==========================================

feature_names = [
    col for col in train_data.columns
    if col != "Unnamed: 0"
]

# Median sebagai nilai awal input
nilai_awal = train_data[feature_names].median()

# ==========================================
# 5. FUNGSI FOTO
# ==========================================

def cari_foto(kelas):
    folder_foto = os.path.join(
        ASSETS_DIR,
        f"kelas_{kelas}"
    )

    if not os.path.exists(folder_foto):
        return []

    daftar_foto = []

    for ekstensi in [
        "*.png", "*.PNG",
        "*.jpg", "*.JPG",
        "*.jpeg", "*.JPEG"
    ]:
        daftar_foto.extend(
            glob.glob(
                os.path.join(folder_foto, ekstensi)
            )
        )

    return sorted(daftar_foto)


def tampilkan_foto(kelas, caption=None):
    daftar_foto = cari_foto(kelas)

    if daftar_foto:
        st.image(
            daftar_foto[0],
            caption=caption or f"Kelas {kelas}",
            use_container_width=True
        )
    else:
        st.warning(
            f"Foto kelas {kelas} belum ditemukan. "
            f"Periksa folder assets/kelas_{kelas}."
        )


def nama_kelas(kelas):
    return NAMA_KELAS.get(
        int(kelas),
        f"Kelas {kelas}"
    )


# ==========================================
# 6. SIDEBAR
# ==========================================

st.sidebar.title("🍌 FruitMaturity AI")
st.sidebar.caption("Sistem Prediksi Kematangan Pisang")

menu = st.sidebar.radio(
    "Menu Navigasi",
    [
        "Dashboard",
        "Prediksi Kematangan",
        "Evaluasi Model",
        "Tentang Aplikasi"
    ]
)

st.sidebar.divider()
st.sidebar.caption("FruitMaturity AI | Machine Learning")

# ==========================================
# 7. DASHBOARD
# ==========================================

if menu == "Dashboard":

    st.title("🍌 FruitMaturity AI")

    st.subheader(
        "Sistem Prediksi Tingkat Kematangan Pisang"
    )

    st.write(
        """
        Aplikasi ini menggunakan 27 fitur sensor tabular
        untuk memprediksi tingkat kematangan pisang
        menggunakan algoritma Machine Learning.
        """
    )

    st.divider()

    st.subheader("Ilustrasi Kelas Kematangan")

    kolom = st.columns(5)

    for kelas in range(1, 6):

        with kolom[kelas - 1]:

            st.markdown(f"**Kelas {kelas}**")
            st.caption(nama_kelas(kelas))

            tampilkan_foto(kelas)

    st.divider()

    st.subheader("Informasi Dataset")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Data Training",
            f"{len(train_data):,}"
        )

    with col2:
        st.metric(
            "Fitur Sensor",
            len(feature_names)
        )

    with col3:
        st.metric(
            "Jumlah Kelas",
            "5"
        )

    st.info(
        "Model menggunakan data sensor tabular. "
        "Foto hanya berfungsi sebagai ilustrasi kelas."
    )


# ==========================================
# 8. PREDIKSI KEMATANGAN
# ==========================================

elif menu == "Prediksi Kematangan":

    st.title("🔍 Prediksi Kematangan Pisang")

    st.write(
        "Masukkan nilai pengukuran dari 27 fitur sensor."
    )

    st.info(
        "Nilai awal diambil dari median data training. "
        "Ganti nilainya dengan hasil pengukuran sensor "
        "yang sebenarnya sebelum melakukan prediksi."
    )

    input_data = {}

    with st.form("form_prediksi"):

        st.subheader("Input Data Sensor")

        kolom = st.columns(3)

        for i, fitur in enumerate(feature_names):

            with kolom[i % 3]:

                nilai = st.number_input(
                    fitur,
                    value=float(nilai_awal[fitur]),
                    format="%.6f",
                    key=f"input_{fitur}"
                )

                input_data[fitur] = nilai

        tombol_prediksi = st.form_submit_button(
            "🔍 Prediksi Kematangan",
            use_container_width=True
        )

    if tombol_prediksi:

        data_input = pd.DataFrame(
            [input_data],
            columns=feature_names
        )

        try:

            hasil = int(model.predict(data_input)[0])

            st.divider()
            st.subheader("Hasil Prediksi")

            st.success(
                f"Prediksi: Kelas {hasil} - {nama_kelas(hasil)}"
            )

            col1, col2 = st.columns([1, 1])

            with col1:
                tampilkan_foto(
                    hasil,
                    caption=nama_kelas(hasil)
                )

            with col2:

                if hasattr(model, "predict_proba"):

                    probabilitas = model.predict_proba(
                        data_input
                    )[0]

                    kelas_model = model.classes_

                    df_prob = pd.DataFrame({
                        "Kelas": [
                            f"Kelas {int(k)}"
                            for k in kelas_model
                        ],
                        "Nama Kelas": [
                            nama_kelas(k)
                            for k in kelas_model
                        ],
                        "Probabilitas (%)": [
                            round(float(p) * 100, 2)
                            for p in probabilitas
                        ]
                    })

                    key_tertinggi = probabilitas.argmax()

                    st.metric(
                        "Probabilitas kelas terpilih",
                        f"{probabilitas[key_tertinggi] * 100:.2f}%"
                    )

                    st.caption(
                        "Probabilitas model, bukan jaminan "
                        "bahwa prediksi selalu benar."
                    )

                    st.subheader("Probabilitas Semua Kelas")

                    grafik = df_prob.set_index("Kelas")[
                        "Probabilitas (%)"
                    ]

                    st.bar_chart(grafik)

                    st.dataframe(
                        df_prob,
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.warning(
                        "Model tidak menyediakan predict_proba."
                    )

        except Exception as e:

            st.error(f"Prediksi gagal: {e}")


# ==========================================
# 9. EVALUASI MODEL
# ==========================================

elif menu == "Evaluasi Model":

    st.title("📊 Evaluasi Model Machine Learning")

    st.write(
        "Perbandingan performa algoritma yang telah dilatih."
    )

    st.subheader("Perbandingan Model")

    st.dataframe(
        evaluation_data,
        use_container_width=True,
        hide_index=True
    )

    kolom_model = next(
        (
            col for col in evaluation_data.columns
            if col.lower() == "model"
        ),
        None
    )

    kolom_numerik = evaluation_data.select_dtypes(
        include="number"
    ).columns.tolist()

    if kolom_model and kolom_numerik:

        st.subheader("Grafik Perbandingan Evaluasi")

        grafik = evaluation_data.set_index(kolom_model)

        st.bar_chart(
            grafik[kolom_numerik]
        )

    st.divider()

    st.subheader("Hasil Pengujian Data Testing")

    if not testing_data.empty:

        st.dataframe(
            testing_data,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "File hasil_testing.csv belum ditemukan."
        )

    st.divider()

    st.subheader("Confusion Matrix")

    daftar_gambar = []

    for ekstensi in ["*.png", "*.jpg", "*.jpeg"]:

        daftar_gambar.extend(
            glob.glob(
                os.path.join(MODELS_DIR, ekstensi)
            )
        )

    gambar_confusion = [
        file for file in daftar_gambar
        if "confusion" in os.path.basename(file).lower()
        or "matrix" in os.path.basename(file).lower()
    ]

    if gambar_confusion:

        for gambar in gambar_confusion:

            st.image(
                gambar,
                caption=os.path.basename(gambar),
                use_container_width=True
            )

    else:

        st.info(
            "Gambar confusion matrix belum ditemukan "
            "di folder models."
        )


# ==========================================
# 10. TENTANG APLIKASI
# ==========================================

elif menu == "Tentang Aplikasi":

    st.title("ℹ️ Tentang FruitMaturity AI")

    st.write(
        """
        **FruitMaturity AI** merupakan aplikasi berbasis
        Machine Learning untuk memprediksi tingkat
        kematangan pisang berdasarkan data sensor tabular.

        ### Teknologi

        - Python
        - Streamlit
        - Pandas
        - Scikit-learn
        - Matplotlib
        - Random Forest
        - Decision Tree
        - K-Nearest Neighbors (KNN)

        ### Dataset

        Dataset memiliki 27 fitur sensor dan lima kelas
        target kematangan pisang.

        ### Keterangan

        Foto yang ditampilkan hanya ilustrasi kelas.
        Foto tidak digunakan sebagai input pelatihan
        maupun prediksi model.
        """
    )
