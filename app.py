"""
=========================================================
  🎮 Analisis Sentimen IGRS — Streamlit Deployment App
  Jalankan: streamlit run app.py
=========================================================
"""

import streamlit as st
import joblib
import re
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from io import BytesIO
import nltk
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# --- Download NLTK resources ---
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


# ==========================================================
# LOAD MODEL DAN NLP TOOLS
# ==========================================================

@st.cache_resource(show_spinner="🔄 Memuat model...")
def load_model():
    """Load model dan vectorizer dari file joblib."""
    model_path = "models/naive_bayes_igrs.joblib"
    tfidf_path = "models/tfidf_vectorizer.joblib"
    if not os.path.exists(model_path):
        st.error("❌ Model tidak ditemukan. Jalankan notebook terlebih dahulu!")
        st.stop()
    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)
    return model, tfidf


@st.cache_resource(show_spinner="🔄 Memuat NLP tools...")
def load_nlp():
    """Inisialisasi Sastrawi stemmer dan stopword remover."""
    stemmer   = StemmerFactory().create_stemmer()
    stopwords = set(StopWordRemoverFactory().get_stop_words())
    # Tambah stopword kustom
    custom_sw = {
        'ya', 'yg', 'yang', 'ga', 'gak', 'deh', 'sih', 'nih', 'loh',
        'lah', 'dong', 'aja', 'kalo', 'tuh', 'kan', 'jg', 'banget',
        'bgt', 'juga', 'udah', 'sudah', 'bisa', 'ada', 'dgn', 'sama',
        'lagi', 'mau', 'kalau', 'itu', 'ini', 'yah', 'wah'
    }
    stopwords.update(custom_sw)
    return stemmer, stopwords


# ==========================================================
# FUNGSI PREPROCESSING
# ==========================================================

def preprocess_text(text: str, stemmer, stopwords: set) -> str:
    """Pipeline preprocessing lengkap untuk teks input."""
    # Cleaning
    text = re.sub(r"http\S+|www\.\S+", "", str(text))
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Case folding
    text = text.lower()
    # Tokenizing
    tokens = word_tokenize(text)
    # Stopword removal
    tokens = [t for t in tokens if t not in stopwords and len(t) > 2]
    # Stemming
    tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)


# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================

st.set_page_config(
    page_title="Analisis Sentimen IGRS",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

  .hero-title {
    font-size: 2.4rem; font-weight: 800;
    background: linear-gradient(135deg, #1a1a2e, #e63946);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; margin-bottom: 0.2rem;
  }
  .hero-sub {
    text-align: center; color: #666; font-size: 0.95rem; margin-bottom: 2rem;
  }
  .badge {
    display: inline-block; padding: 3px 10px; border-radius: 12px;
    font-size: 0.78rem; font-weight: 600; margin: 2px;
  }
  .badge-red   { background: #fde8e8; color: #c0392b; }
  .badge-green { background: #e8f8f0; color: #1e8449; }
  .badge-blue  { background: #e8f0fe; color: #1a56db; }

  .result-card {
    padding: 1.2rem 1.5rem; border-radius: 12px;
    margin: 1rem 0; font-size: 1.1rem; font-weight: 600;
  }
  .pos-card { background: #eafaf1; border-left: 6px solid #27ae60; color: #1e8449; }
  .neg-card { background: #fdf2f2; border-left: 6px solid #e74c3c; color: #c0392b; }
  .net-card { background: #eaf3fb; border-left: 6px solid #3498db; color: #1a56db; }

  .step-box {
    background: #f8f9fa; border-radius: 10px;
    padding: 0.8rem 1rem; margin: 0.4rem 0;
    border-left: 4px solid #457b9d; font-size: 0.9rem;
  }
  .metric-label { font-size: 0.85rem; color: #555; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:
    st.markdown("## 🎮 IGRS Sentiment")
    st.markdown("---")
    st.markdown("### 📌 Tentang Proyek")
    st.markdown("""
    Analisis sentimen opini publik terhadap **kasus kebocoran data IGRS** menggunakan:
    - 🤖 **Multinomial Naïve Bayes**
    - 📝 **TF-IDF Vectorization**
    - 🌿 **NLP Bahasa Indonesia (Sastrawi)**
    """)
    st.markdown("---")
    st.markdown("### ⚙️ Pipeline NLP")
    steps = [
        "Data Cleaning",
        "Case Folding",
        "Tokenizing",
        "Stopword Removal",
        "Stemming (Sastrawi)",
        "TF-IDF Vectorization",
        "Naive Bayes Classifier"
    ]
    for i, step in enumerate(steps, 1):
        st.markdown(f'<div class="step-box">✅ {i}. {step}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🏷️ Label Sentimen")
    st.markdown('<span class="badge badge-red">😡 NEGATIF</span>', unsafe_allow_html=True)
    st.markdown('<span class="badge badge-green">😊 POSITIF</span>', unsafe_allow_html=True)
    st.markdown('<span class="badge badge-blue">😐 NETRAL</span>', unsafe_allow_html=True)


# ==========================================================
# HEADER
# ==========================================================

st.markdown('<div class="hero-title">🎮 Analisis Sentimen Kasus IGRS</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Indonesian Game Rating System · Kebocoran Data · Naive Bayes + NLP</div>',
    unsafe_allow_html=True
)

# Load resources
model, tfidf   = load_model()
stemmer, stops = load_nlp()

tab1, tab2 = st.tabs(["🔍 Analisis Teks", "📦 Analisis Batch"])

# ==========================================================
# TAB 1: ANALISIS TEKS TUNGGAL
# ==========================================================
with tab1:
    st.markdown("### ✍️ Masukkan Komentar atau Opini")

    col_input, col_example = st.columns([3, 1])

    with col_example:
        st.markdown("**Contoh komentar:**")
        examples = {
            "😡 Negatif": "Kebocoran data IGRS ini sangat mengkhawatirkan! Pemerintah gagal melindungi privasi kita!",
            "😊 Positif": "Pemerintah merespons cepat kasus IGRS. Semoga keamanan data semakin terjaga dengan baik.",
            "😐 Netral":  "Investigasi kasus IGRS masih berlangsung. Tunggu hasil resminya dulu sebelum berkomentar.",
        }
        for label, contoh in examples.items():
            if st.button(label, key=f"btn_{label}", use_container_width=True):
                st.session_state["input_text"] = contoh

    with col_input:
        default_text = st.session_state.get("input_text", "")
        input_text = st.text_area(
            "Ketik atau tempel komentar di sini:",
            value=default_text,
            height=160,
            placeholder="Contoh: Kebocoran data IGRS ini sangat meresahkan masyarakat Indonesia..."
        )

        col_btn1, col_btn2 = st.columns([1, 1])
        with col_btn1:
            analisis_btn = st.button("🔍 Analisis Sentimen", type="primary", use_container_width=True)
        with col_btn2:
            clear_btn = st.button("🗑️ Bersihkan", use_container_width=True)
            if clear_btn:
                st.session_state["input_text"] = ""
                st.rerun()

    if analisis_btn and input_text.strip():
        with st.spinner("⚙️ Memproses teks..."):
            processed = preprocess_text(input_text, stemmer, stops)
            vector    = tfidf.transform([processed])
            pred      = model.predict(vector)[0]
            proba     = model.predict_proba(vector)[0]
            prob_dict = dict(zip(model.classes_, proba))

        # --- Hasil Prediksi ---
        st.markdown("---")
        st.markdown("### 🎯 Hasil Analisis")

        emoji_map = {"positif": "😊", "negatif": "😡", "netral": "😐"}
        class_map = {"positif": "pos-card", "negatif": "neg-card", "netral": "net-card"}
        label_map = {"positif": "POSITIF", "negatif": "NEGATIF", "netral": "NETRAL"}

        st.markdown(
            f'<div class="result-card {class_map[pred]}">'
            f'{emoji_map[pred]} Sentimen: <strong>{label_map[pred]}</strong> '
            f'(Keyakinan: {max(proba):.1%})</div>',
            unsafe_allow_html=True
        )

        # Probabilitas per kelas
        col_p1, col_p2, col_p3 = st.columns(3)
        kelas_sorted = sorted(prob_dict.items(), key=lambda x: -x[1])
        cols = [col_p1, col_p2, col_p3]
        emoji_warna = {"positif": "🟢", "negatif": "🔴", "netral": "🔵"}

        for col, (kls, prob) in zip(cols, kelas_sorted):
            with col:
                st.metric(
                    label=f"{emoji_warna[kls]} {kls.upper()}",
                    value=f"{prob:.1%}",
                    delta=f"{'✓ Terpilih' if kls == pred else ''}"
                )
                st.progress(float(prob))

        # --- Detail Preprocessing ---
        with st.expander("🔬 Detail Preprocessing Teks"):
            col_d1, col_d2 = st.columns(2)
            with col_d1:
                st.markdown("**Input Asli:**")
                st.info(input_text)
            with col_d2:
                st.markdown("**Setelah Preprocessing:**")
                st.success(processed if processed else "(teks kosong setelah preprocessing)")

            tokens_tampil = processed.split()
            st.markdown(f"**Jumlah Token Akhir:** `{len(tokens_tampil)}`")
            st.markdown(f"**Token:** `{tokens_tampil}`")

    elif analisis_btn and not input_text.strip():
        st.warning("⚠️ Masukkan teks komentar terlebih dahulu!")


# ==========================================================
# TAB 2: ANALISIS BATCH
# ==========================================================
with tab2:
    st.markdown("### 📦 Analisis Beberapa Komentar Sekaligus")
    st.markdown("Masukkan satu komentar per baris:")

    batch_input = st.text_area(
        "Daftar Komentar (satu per baris):",
        height=200,
        placeholder="Kebocoran data IGRS sangat mengecewakan!\nPemerintah sudah merespons dengan baik.\nSedang menunggu hasil investigasi resmi..."
    )

    if st.button("📊 Analisis Semua", type="primary"):
        baris = [b.strip() for b in batch_input.split("\n") if b.strip()]
        if not baris:
            st.warning("⚠️ Masukkan minimal satu komentar!")
        else:
            with st.spinner("⚙️ Menganalisis semua komentar..."):
                hasil = []
                for teks in baris:
                    proc   = preprocess_text(teks, stemmer, stops)
                    vec    = tfidf.transform([proc])
                    pred   = model.predict(vec)[0]
                    proba  = model.predict_proba(vec)[0]
                    konfid = max(proba)
                    hasil.append({
                        "Komentar"   : teks[:80] + ("..." if len(teks) > 80 else ""),
                        "Sentimen"   : pred.upper(),
                        "Keyakinan"  : f"{konfid:.1%}",
                        "Emoji"      : {"positif": "😊", "negatif": "😡", "netral": "😐"}.get(pred, "❓")
                    })

            df_hasil = pd.DataFrame(hasil)
            st.markdown("### 📋 Hasil Analisis Batch")

            # Tampilkan dengan warna
            def color_sentimen(val):
                if val == "POSITIF":  return "background-color: #eafaf1; color: #1e8449"
                elif val == "NEGATIF": return "background-color: #fdf2f2; color: #c0392b"
                return "background-color: #eaf3fb; color: #1a56db"

            styled_df = df_hasil.style.applymap(color_sentimen, subset=["Sentimen"])
            st.dataframe(styled_df, use_container_width=True, hide_index=True)

            # Distribusi hasil batch
            dist = df_hasil["Sentimen"].value_counts()
            col_c1, col_c2, col_c3 = st.columns(3)
            for col, (label, jml) in zip([col_c1, col_c2, col_c3], dist.items()):
                emoji = {"POSITIF": "😊", "NEGATIF": "😡", "NETRAL": "😐"}.get(label, "❓")
                col.metric(f"{emoji} {label}", f"{jml} komentar", f"{jml/len(df_hasil):.0%}")

            # Download hasil
            csv_bytes = df_hasil.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                "⬇️ Download Hasil CSV",
                data=csv_bytes,
                file_name="hasil_sentimen_igrs.csv",
                mime="text/csv"
            )


# ==========================================================
# FOOTER
# ==========================================================
st.markdown("---")
st.markdown(
    "<center><small>🎓 Proyek Data Mining · Analisis Sentimen Kasus IGRS · "
    "Multinomial Naïve Bayes + TF-IDF · NLP Bahasa Indonesia</small></center>",
    unsafe_allow_html=True
)
