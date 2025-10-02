import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# Konfigurasi halaman Streamlit
st.set_page_config(page_title="Deteksi Gangguan Listrik", page_icon="🚨", layout="wide")

# Custom CSS untuk membuat slider berwarna kuning
st.markdown("""
    <style>
    div[data-baseweb="slider"] div[role="slider"] { background-color: #FFD700 !important; }
    div[data-baseweb="slider"] div[role="slider"]:hover { background-color: #FFC107 !important; }
    div[data-baseweb="slider"] div[role="slider"]:active { background-color: #FFB300 !important; }
    div[data-baseweb="slider"] div[data-testid="stThumbValue"] { color: #FFD700 !important; }
    </style>
    """, unsafe_allow_html=True)

# Fungsi untuk memuat aset (model, scaler, explainer) agar tidak di-load ulang
@st.cache_resource
def load_resources():
    """Memuat model machine learning, scaler, dan SHAP explainer."""
    model = joblib.load('fault_classifier_model.joblib')
    scaler = joblib.load('fault_scaler.joblib')
    explainer = shap.TreeExplainer(model)
    return model, scaler, explainer

# Memuat model saat aplikasi dimulai
model, scaler, explainer = load_resources()

# Mendefinisikan nama fitur sesuai urutan yang diharapkan model
feature_names = ['Ia', 'Ib', 'Ic', 'Va', 'Vb', 'Vc']

# --- Tampilan Utama Aplikasi ---
st.title('🚨 Aplikasi Deteksi Gangguan Jaringan Listrik')
st.write("""
Aplikasi ini menggunakan model *Machine Learning* untuk mendeteksi adanya gangguan (*fault*) pada jaringan listrik berdasarkan data pengukuran Voltase dan Arus.
""")
st.markdown("---")

# Pilihan metode input antara manual atau upload file
input_method = st.radio(
    "**Pilih Metode Input Data**",
    ('Input Manual dengan Slider', 'Upload File CSV'),
    horizontal=True
)
st.markdown("---")


# --- Logika untuk Input Manual via Slider ---
if input_method == 'Input Manual dengan Slider':
    st.header('Masukkan Parameter Pengukuran Listrik')
    col1, col2 = st.columns(2)

    # Kolom untuk input data Arus
    with col1:
        st.subheader("Pengukuran Arus (Ampere)")
        Ia = st.slider('Arus Fasa A (Ia)', -200.0, 200.0, -170.47, key='ia')
        Ib = st.slider('Arus Fasa B (Ib)', -200.0, 200.0, 9.22, key='ib')
        Ic = st.slider('Arus Fasa C (Ic)', -200.0, 200.0, 161.25, key='ic')

    # Kolom untuk input data Voltase
    with col2:
        st.subheader("Pengukuran Voltase (pu)")
        st.caption("`pu` (per-unit) adalah normalisasi nilai voltase.")
        Va = st.slider('Voltase Fasa A (Va)', -1.0, 1.0, 0.05, key='va')
        Vb = st.slider('Voltase Fasa B (Vb)', -1.0, 1.0, -0.66, key='vb')
        Vc = st.slider('Voltase Fasa C (Vc)', -1.0, 1.0, 0.61, key='vc')

    # Membuat DataFrame dari input slider
    input_df = pd.DataFrame([[Ia, Ib, Ic, Va, Vb, Vc]], columns=feature_names)
    st.subheader('Parameter Input:')
    st.write(input_df)

    # Tombol untuk memicu analisis
    if st.button('Analisis Kondisi Jaringan', type="primary"):
        # Scaling data sebelum prediksi
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)
        
        st.markdown("---")
        st.header('Hasil Analisis:')
        st.subheader("Status Jaringan")

        # Menampilkan hasil prediksi
        if prediction[0] == 0:
            st.success('**Kondisi Jaringan: NORMAL** ✅')
            st.metric("Tingkat Keyakinan", f"{prediction_proba[0][0]:.2%}")
        else:
            st.error('**Kondisi Jaringan: GANGGUAN TERDETEKSI!** 🚨')
            st.metric("Tingkat Keyakinan", f"{prediction_proba[0][1]:.2%}")

        # Menampilkan analisis SHAP dalam expander
        st.subheader("Detail Faktor Penentu")
        with st.expander("Lihat Analisis SHAP"):
            shap_values = explainer.shap_values(input_scaled)
            predicted_class_index = prediction[0]
            st.write(f"**Analisis Faktor untuk Prediksi: {'Gangguan' if predicted_class_index == 1 else 'Normal'}**")

            # Membuat plot SHAP waterfall
            shap_explanation = shap.Explanation(
                values=shap_values[predicted_class_index][0],
                base_values=explainer.expected_value[predicted_class_index],
                data=input_df.values[0],
                feature_names=feature_names
            )
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.plots.waterfall(shap_explanation, show=False)
            st.pyplot(fig)
            plt.close()

            # Info cara membaca grafik SHAP
            st.info("""
            **Cara Membaca Grafik:**
            - **Nilai dasar (E[f(x)])** adalah prediksi rata-rata dari model.
            - Panah **merah** (↑) mendorong prediksi ke arah **Gangguan**.
            - Panah **biru** (↓) mendorong prediksi ke arah **Normal**.
            - Panjang panah menunjukkan besarnya pengaruh fitur tersebut.
            """)

# --- Logika untuk Input via Upload CSV ---
elif input_method == 'Upload File CSV':
    st.header('Upload File Pengukuran')
    uploaded_file = st.file_uploader("Pilih file CSV", type="csv")

    if uploaded_file is not None:
        upload_df = pd.read_csv(uploaded_file)
        st.subheader("Data yang Di-upload:")
        st.write(upload_df)

        # Validasi kolom pada file CSV
        if set(feature_names).issubset(upload_df.columns):
            input_to_predict = upload_df[feature_names]
            input_scaled = scaler.transform(input_to_predict)
            predictions = model.predict(input_scaled)
            prediction_proba = model.predict_proba(input_scaled)

            # Menambahkan hasil prediksi ke DataFrame
            upload_df['Prediksi Kondisi'] = ['Gangguan' if p == 1 else 'Normal' for p in predictions]
            upload_df['Tingkat Keyakinan'] = [f"{p[1]:.2%}" if pred == 1 else f"{p[0]:.2%}" for p, pred in zip(prediction_proba, predictions)]
            
            st.markdown("---")
            st.header("Hasil Analisis Batch:")
            st.write(upload_df)

            # Fungsi untuk mengkonversi DataFrame ke CSV untuk di-download
            @st.cache_data
            def convert_df_to_csv(df):
                return df.to_csv(index=False).encode('utf-8')

            # Tombol download
            csv_output = convert_df_to_csv(upload_df)
            st.download_button(
                label="Unduh Hasil Analisis sebagai CSV",
                data=csv_output,
                file_name='hasil_analisis_gangguan.csv',
                mime='text/csv',
            )
        else:
            st.error(f"File CSV harus mengandung semua kolom berikut: {', '.join(feature_names)}")