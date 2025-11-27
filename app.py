import streamlit as st
import pandas as pd
import joblib

# --- 1. Konfigurasi Halaman ---
st.set_page_config(
    page_title="Prediksi Tingkat Stres Mahasiswa (Random Forest)",
    page_icon="🌲",
    layout="wide"
)

# --- 2. Load Model Random Forest ---
@st.cache_resource
def load_model():
    try:
        model = joblib.load('student_stress_model(RF).pkl')
        return model
    except FileNotFoundError:
        return None

model = load_model()

# --- 3. Header ---
st.title("🔍Sistem Pakar: Prediksi Tingkat Stres Mahasiswa Menggunakan Metode Machine Learning (Random Forest)")
st.markdown("""
<div style='background-color: #e8f5e9; padding: 15px; border-radius: 10px; margin-bottom: 20px;'>
Aplikasi ini menggunakan algoritma <b>Random Forest</b> yang terbukti stabil dengan akurasi <b>~90%</b>.
Silakan isi data di bawah ini sesuai dengan kondisi Anda saat ini.
</div>
""", unsafe_allow_html=True)

# --- 4. Form Input (Dengan Label Keterangan) ---
with st.form("stress_form"):
    st.subheader("📝 Input Data Mahasiswa")
    col_kiri, col_kanan = st.columns(2)

    with col_kiri:
        # A. Faktor Psikologis
        with st.expander("🧠 1. Faktor Psikologis", expanded=True):
            st.info("Skala Kecemasan & Depresi: 0 (Tidak Ada) - Tinggi (Maksimal)")
            anxiety_level = st.slider('Tingkat Kecemasan (anxiety_level)', 0, 21, 10, help="0: Tenang, 21: Sangat Cemas")
            self_esteem = st.slider('Harga Diri (self_esteem)', 0, 30, 15, help="0: Sangat Rendah, 30: Sangat Tinggi")
            depression = st.slider('Tingkat Depresi (depression)', 0, 27, 10, help="0: Tidak Depresi, 27: Depresi Berat")
            mental_health_history = st.radio('Riwayat Masalah Mental (mental_health_history)', [0, 1], format_func=lambda x: "0 (pernah)" if x==1 else "1 (Tidak)")

        # B. Faktor Fisiologis (Fisik)
        with st.expander("🏥 2. Faktor Fisiologis"):
            st.info("Skala Frekuensi: 0 (Tidak Pernah) - 5 (Sangat Sering)")
            
            headache = st.slider('Sakit Kepala (headache)', 0, 5, 2)
            breathing_problem = st.slider('Masalah Pernapasan (breathing_problem)', 0, 5, 1)
            
            st.info("Skala Kualitas Tidur: 0 (Buruk) - 5 (Nyenyak)")
            sleep_quality = st.slider('Kualitas Tidur (sleep_quality)', 0, 5, 3)
            
            st.info("Skala Tekanan Darah: 1 (Rendah), 2 (Normal), 3 (Tinggi)")
            blood_pressure = st.selectbox('Tekanan Darah (blood_pressure)', [1, 2, 3], format_func=lambda x: {1: "1 - Rendah", 2: "2 - Normal", 3: "3 - Tinggi"}[x])
        
        # C. Faktor Lingkungan
        with st.expander("🌆 3. Faktor Lingkungan"):
            st.info("Skala Kualitas: 0 (Sangat Buruk) - 5 (Sangat Baik)")
            
            living_conditions = st.slider('Kondisi Tempat Tinggal (living_conditions)', 0, 5, 3)
            safety = st.slider('Rasa Aman (safety)', 0, 5, 3)
            basic_needs = st.slider('Pemenuhan Kebutuhan Dasar (basic_needs)', 0, 5, 3)
            
            st.info("Skala Kebisingan: 0 (Hening) - 5 (Berisik)")
            noise_level = st.slider('Tingkat Kebisingan (noise_level)', 0, 5, 2)

    with col_kanan:
        # D. Faktor Akademik
        with st.expander("🎓 4. Faktor Akademik", expanded=True):
            st.info("Skala Penilaian: 0 (Sangat Buruk/Rendah) - 5 (Sangat Baik/Tinggi)")
            
            academic_performance = st.slider('Performa Akademik (academic_performance)', 0, 5, 3)
            teacher_student_relationship = st.slider('Hubungan Dosen-Mahasiswa (teacher_student_relationship)', 0, 5, 3)
            
            st.info("Skala Beban & Kecemasan: 0 (Ringan/Santai) - 5 (Berat/Cemas)")
            study_load = st.slider('Beban Studi (study_load)', 0, 5, 3)
            future_career_concerns = st.slider('Kecemasan Karir Masa Depan (future_career_concerns)', 0, 5, 2)

        # E. Faktor Sosial
        with st.expander("🤝 5. Faktor Sosial"):
            st.info("Skala Intensitas: 0 (Tidak Ada) - 5 (Sangat Tinggi)")
            peer_pressure = st.slider('Tekanan Teman Sebaya (peer_pressure)', 0, 5, 2)
            extracurricular_activities = st.slider('Aktivitas Ekstrakurikuler (extracurricular_activities)', 0, 5, 3)
            bullying = st.slider('Pengalaman Bullying (bullying)', 0, 5, 1)
            
            st.info("Skala Dukungan Sosial: 0 (Tidak Ada) - 3 (Sangat Kuat)")
            social_support = st.slider('Dukungan Sosial (social_support)', 0, 3, 2)

    submit_button = st.form_submit_button("🚀 Analisis Tingkat Stres", type="primary", use_container_width=True)

# --- 5. Logika Prediksi ---
if submit_button:
    # Kumpulkan Data (Variabel slider berisi angka 0-5, jadi aman langsung masuk model)
    input_data = {
        'anxiety_level': anxiety_level, 'self_esteem': self_esteem,
        'mental_health_history': mental_health_history, 'depression': depression,
        'headache': headache, 'blood_pressure': blood_pressure,
        'sleep_quality': sleep_quality, 'breathing_problem': breathing_problem,
        'noise_level': noise_level, 'living_conditions': living_conditions,
        'safety': safety, 'basic_needs': basic_needs,
        'academic_performance': academic_performance, 'study_load': study_load,
        'teacher_student_relationship': teacher_student_relationship,
        'future_career_concerns': future_career_concerns,
        'social_support': social_support, 'peer_pressure': peer_pressure,
        'extracurricular_activities': extracurricular_activities, 'bullying': bullying
    }
    
    input_df = pd.DataFrame(input_data, index=[0])

    st.divider()
    st.subheader("🔍 Hasil Analisis (Random Forest)")

    if model is not None:
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)

        res_col1, res_col2 = st.columns([1, 1.5])

        with res_col1:
            if prediction == 0:
                st.success(f"### Status: RENDAH (Low)")
                st.write("✅ **Analisis:** Mekanisme koping baik. Kondisi mental & fisik stabil.")
            elif prediction == 1:
                st.warning(f"### Status: SEDANG (Moderate)")
                st.write("⚠️ **Analisis:** Terdeteksi tekanan psikologis. Disarankan manajemen waktu & istirahat.")
            else:
                st.error(f"### Status: TINGGI (High)")
                st.write("🚨 **Analisis:** Beban stres signifikan. Segera cari dukungan profesional.")

        with res_col2:
            st.write("**Probabilitas Keyakinan Model:**")
            probs_df = pd.DataFrame(proba, columns=['Rendah', 'Sedang', 'Tinggi'])
            st.bar_chart(probs_df.T, height=200)
    else:
        st.error("⚠️ File 'student_stress_model.pkl' tidak ditemukan.")