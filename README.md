Prediksi Biaya Asuransi Kesehatan

Aplikasi web (Streamlit) untuk memprediksi biaya medis tahunan peserta asuransi berdasarkan umur, BMI, jumlah anak, jenis kelamin, status perokok, dan wilayah. Dibuat untuk Praktikum 10 Data Mining (Model Deployment).

Dataset

insurance.csv (1.338 data). Target: charges (biaya medis). Fitur: age, bmi, children (numerik) dan gender, smoker, region (kategorikal).

Model
Algoritma: Regresi Linear Berganda
Preprocessing: StandardScaler (numerik) dan OneHotEncoder (kategorikal)
Disimpan sebagai satu pipeline dengan joblib (model_insurance_pipeline.pkl)
Metrik pada data uji (20%, random_state=42): MAE = 4181.19, RMSE =  5796.28, R2 =0.7836
Versi library: scikit-learn 1.6.1, pandas 2.2.3, joblib 1.6.0
Struktur
app.py : aplikasi Streamlit
model_insurance_pipeline.pkl : model pipeline
info_model.json : informasi model (metrik, rentang data)
requirements.txt : dependensi
Cara menjalankan
pip install -r requirements.txt
streamlit run app.py
Aplikasi online

https://rahyani61-prediksi-asuransi-app-zxukl1.streamlit.app/
