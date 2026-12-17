
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import math

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Angka Harapan Hidup",
    page_icon="🌍",
    layout="centered"
)

# Konstanta aplikasi
MODEL_PATH = Path(__file__).parent / "model_life_expectancy_pipeline.pkl"

FITUR = [
    "Adult Mortality",
    "BMI",
    "Schooling",
    "Income composition of resources",
    "HIV/AIDS"
]

# Rentang data latih
RENTANG_LATIH = {
    "Adult Mortality": (1.0, 717.0),
    "BMI": (1.0, 77.6),
    "Schooling": (0.0, 20.7),
    "Income composition of resources": (0.0, 0.948),
    "HIV/AIDS": (0.1, 50.6)
}


# Caching model
@st.cache_resource
def muat_model(path):
    return joblib.load(path)


# Fungsi membaca input yang tersimpan pada URL
def ambil_input(nama, default, minimum, maksimum):
    try:
        nilai = float(st.query_params.get(nama, default))

        if math.isfinite(nilai) and minimum <= nilai <= maksimum:
            return nilai

        return float(default)

    except (ValueError, TypeError):
        return float(default)


# Error handling pemuatan model
try:
    model = muat_model(MODEL_PATH)

except FileNotFoundError:
    st.error(
        "File model_life_expectancy_pipeline.pkl "
        "tidak ditemukan. Pastikan file model berada "
        "satu folder dengan aplikasi."
    )
    st.stop()

except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()


# Tampilan utama
st.title("🌍 Prediksi Angka Harapan Hidup")

st.write(
    "Aplikasi prediksi angka harapan hidup "
    "menggunakan algoritma regresi linear berganda."
)

st.subheader("Masukkan Data")


# Inisialisasi input dari URL
konfigurasi_input = {
    "adult": (150.0, 0.0, 1000.0),
    "bmi": (25.0, 0.0, 100.0),
    "schooling": (12.0, 0.0, 30.0),
    "income": (0.70, 0.0, 1.0),
    "hiv": (0.10, 0.0, 100.0)
}

for nama, (default, minimum, maksimum) in konfigurasi_input.items():
    key = f"input_{nama}"

    if key not in st.session_state:
        st.session_state[key] = ambil_input(
            nama, default, minimum, maksimum
        )


# Input 1
adult_mortality = st.number_input(
    "Adult Mortality",
    min_value=0.0,
    max_value=1000.0,
    step=1.0,
    key="input_adult",
    help="Tingkat mortalitas dewasa."
)

# Input 2
bmi = st.number_input(
    "BMI",
    min_value=0.0,
    max_value=100.0,
    step=0.1,
    key="input_bmi",
    help="Indikator BMI pada dataset."
)

# Input 3
schooling = st.number_input(
    "Schooling (Tahun)",
    min_value=0.0,
    max_value=30.0,
    step=0.1,
    key="input_schooling",
    help="Rata-rata lama pendidikan."
)

# Input 4
income = st.number_input(
    "Income Composition of Resources",
    min_value=0.0,
    max_value=1.0,
    step=0.01,
    format="%.3f",
    key="input_income",
    help="Indeks komposisi pendapatan."
)

# Input 5
hiv = st.number_input(
    "HIV/AIDS",
    min_value=0.0,
    max_value=100.0,
    step=0.1,
    key="input_hiv",
    help="Indikator mortalitas terkait HIV/AIDS."
)


# Tombol prediksi
tombol_prediksi = st.button(
    "Prediksi Angka Harapan Hidup"
)


# Menyimpan input dan status prediksi pada URL
if tombol_prediksi:
    st.query_params.update({
        "adult": str(adult_mortality),
        "bmi": str(bmi),
        "schooling": str(schooling),
        "income": str(income),
        "hiv": str(hiv),
        "prediksi": "1"
    })


# Memeriksa apakah input masih sama dengan prediksi terakhir
input_tersimpan = (
    adult_mortality == ambil_input("adult", 150, 0, 1000)
    and bmi == ambil_input("bmi", 25, 0, 100)
    and schooling == ambil_input("schooling", 12, 0, 30)
    and income == ambil_input("income", 0.70, 0, 1)
    and hiv == ambil_input("hiv", 0.10, 0, 100)
)


# Prediksi tetap tampil setelah halaman direfresh
if tombol_prediksi or (
    st.query_params.get("prediksi") == "1"
    and input_tersimpan
):

    nilai = {
        "Adult Mortality": adult_mortality,
        "BMI": bmi,
        "Schooling": schooling,
        "Income composition of resources": income,
        "HIV/AIDS": hiv
    }

    # Validasi input
    if all(v == 0 for v in nilai.values()):
        st.error(
            "Seluruh input bernilai 0. "
            "Masukkan data yang valid."
        )

    elif bmi <= 0:
        st.error("Nilai BMI harus lebih besar dari 0.")

    else:
        # Validasi rentang data latih
        luar = [
            f for f, (bawah, atas) in RENTANG_LATIH.items()
            if not bawah <= nilai[f] <= atas
        ]

        if luar:
            st.warning(
                "Atribut " + ", ".join(luar) +
                " berada di luar rentang data latih. "
                "Hasil prediksi mungkin kurang akurat."
            )

        # Error handling prediksi
        try:
            data = pd.DataFrame(
                [nilai],
                columns=FITUR
            )

            hasil = float(model.predict(data)[0])

            if not math.isfinite(hasil):
                raise ValueError("Hasil prediksi tidak valid.")

        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")

        else:
            # Menampilkan hasil
            st.subheader("Hasil Prediksi")

            st.metric(
                "Prediksi Angka Harapan Hidup",
                f"{hasil:.2f} Tahun"
            )

            if hasil < 0 or hasil > 120:
                st.warning(
                    "Hasil berada di luar rentang yang wajar. "
                    "Periksa kembali input yang digunakan."
                )
            else:
                st.success(
                    "Prediksi berhasil dilakukan."
                )

            # Visualisasi hasil
            st.subheader("Visualisasi Hasil Prediksi")

            grafik = pd.DataFrame(
                {
                    "Usia (Tahun)": [
                        hasil,
                        70.0
                    ]
                },
                index=[
                    "Hasil Prediksi",
                    "Referensi Ilustratif"
                ]
            )

            st.bar_chart(grafik)

            st.caption(
                "Nilai 70 tahun hanya digunakan sebagai "
                "referensi ilustratif pada grafik."
            )


# Informasi model
st.divider()

st.subheader("Informasi Model")

st.write("**Algoritma:** Multiple Linear Regression")
st.write("**Dataset:** Life Expectancy Data.csv")
st.write("**Jumlah fitur:** 5 atribut")
st.write("**Jumlah data awal:** 2938 baris")
st.write("**Data latih:** 2342 baris")
st.write("**Data uji:** 586 baris")

st.write(
    "**Preprocessing:** SimpleImputer (median) "
    "dan StandardScaler."
)

# Metrik evaluasi
st.subheader("Evaluasi Model")

col1, col2 = st.columns(2)

with col1:
    st.metric("MAE", "3.2151")
    st.metric("MSE", "19.1690")

with col2:
    st.metric("RMSE", "4.3782")
    st.metric("R²", "0.7784")

st.caption(
    "Hasil merupakan estimasi model berdasarkan "
    "pola data historis, bukan prediksi usia hidup individu."
)
