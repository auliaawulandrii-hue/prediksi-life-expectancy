# Prediksi Angka Harapan Hidup

## Identitas
Nama: Aulia Wulandari
NIM: 60900124062
Kelas: C

## Deskripsi
Aplikasi prediksi angka harapan hidup menggunakan
Multiple Linear Regression dan Streamlit untuk
memenuhi Tugas Praktikum 10 Data Mining.

## Dataset
Life Expectancy Data.csv
Jumlah data: 2938 baris dan 22 atribut.

## Fitur Input
1. Adult Mortality
2. BMI
3. Schooling
4. Income composition of resources
5. HIV/AIDS

## Model
Multiple Linear Regression dengan pipeline
SimpleImputer dan StandardScaler.

## Fitur Aplikasi
- Lima input numerik
- Caching model
- Validasi input
- Error handling
- Visualisasi prediksi
- Informasi evaluasi model

## Cara Menjalankan

Instal dependensi:
pip install -r requirements.txt

Jalankan aplikasi:
python -m streamlit run life_expectancy_app.py

## Keterangan
Aplikasi ini dibuat untuk keperluan pembelajaran
dan bukan alat prediksi klinis usia hidup individu.