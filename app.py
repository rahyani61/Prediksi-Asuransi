import json

import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman (harus menjadi perintah Streamlit pertama)
st.set_page_config(
    page_title="Prediksi Biaya Asuransi",
    page_icon="🏥",
    layout="centered",
)

# ---------------- Konstanta ----------------
MODEL_PATH = "model_insurance_pipeline.pkl"
INFO_PATH = "info_model.json"
FITUR = ["age", "bmi", "children", "gender", "smoker", "region"]

# Rentang data latih (sesuai hasil di Colab)
RENTANG_LATIH = {
    "age": (18, 64),
    "bmi": (15.96, 53.13),
    "children": (0, 5),
}


# ---------------- Fungsi ----------------
@st.cache_resource
def muat_model(path):
    """Memuat model sekali saja dan menyimpannya di cache."""
    return joblib.load(path)


@st.cache_data
def muat_info(path):
    """Memuat informasi model (metrik, dll.) dari file JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def kategori_bmi(bmi):
    """Kategori BMI umum (WHO)."""
    if bmi < 18.5:
        return "Kurus"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Kelebihan berat badan"
    return "Obesitas"


# ---------------- Muat model (dengan penanganan error) ----------------
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

try:
    info = muat_info(INFO_PATH)
except Exception:
    info = None

# ---------------- Tampilan utama ----------------
st.title("🏥 Prediksi Biaya Asuransi Kesehatan")
st.write(
    "Masukkan data peserta asuransi untuk memperkirakan "
    "biaya medis tahunan (dalam USD)."
)

col1, col2 = st.columns(2)
with col1:
    umur = st.number_input("Umur (tahun)", min_value=18, max_value=100, value=30, step=1)
    bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=25.0, step=0.1)
    anak = st.number_input("Jumlah anak ditanggung", min_value=0, max_value=10, value=0, step=1)
with col2:
    jk = st.radio("Jenis kelamin", ["female", "male"], horizontal=True)
    perokok = st.radio("Perokok?", ["no", "yes"], horizontal=True)
    wilayah = st.selectbox("Wilayah", ["southwest", "southeast", "northwest", "northeast"])

if st.button("Prediksi Biaya"):
    nilai = {
        "age": umur, "bmi": bmi, "children": anak,
        "gender": jk, "smoker": perokok, "region": wilayah,
    }

    # Validasi input: peringatan jika di luar rentang data latih
    luar = [
        f for f, (bawah, atas) in RENTANG_LATIH.items()
        if not bawah <= nilai[f] <= atas
    ]
    if luar:
        st.warning(
            "Nilai " + ", ".join(luar) + " berada di luar rentang data latih "
            "(age: 18-64; bmi: 15,96-53,13; children: 0-5). "
            "Prediksi kurang reliable."
        )

    # Inferensi
    try:
        data = pd.DataFrame([nilai], columns=FITUR)
        hasil = float(model.predict(data)[0])
    except Exception as e:
        st.error(f"Prediksi gagal dilakukan: {e}")
    else:
        hasil = max(hasil, 0.0)  # biaya tidak boleh negatif
        st.subheader("Hasil Prediksi")
        st.metric("Perkiraan biaya medis per tahun", f"$ {hasil:,.2f}")
        st.success(f"Kategori BMI: {kategori_bmi(bmi)}")

        # Visualisasi: prediksi vs rata-rata biaya di data latih
        if info:
            pembanding = info["rata_charges_smoker"]
            grafik = pd.DataFrame(
                {"Biaya (USD)": [hasil, pembanding["Bukan perokok"], pembanding["Perokok"]]},
                index=["Prediksi Anda", "Rata-rata bukan perokok", "Rata-rata perokok"],
            )
            st.bar_chart(grafik)

# ---------------- Informasi model ----------------
with st.expander("Informasi model"):
    if info:
        st.write(f"**Algoritma:** {info['algoritma']}")
        st.write(f"**Dataset:** {info['dataset']} ({info['jumlah_data']} data)")
        st.write("**Metrik evaluasi (data uji):**")
        m = info["metrik"]
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"{m['MAE']:,.0f}")
        c2.metric("RMSE", f"{m['RMSE']:,.0f}")
        c3.metric("R²", f"{m['R2']:.3f}")
    else:
        st.info("File info_model.json tidak ditemukan, informasi model tidak ditampilkan.")

st.caption(
    "Hasil merupakan estimasi model berdasarkan pola pada data latih, "
    "bukan jaminan biaya sebenarnya."
)
