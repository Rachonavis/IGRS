# 🎮 Analisis Sentimen Kasus Kebocoran Data IGRS

> *Analisis Sentimen dan Opini Publik terhadap Kasus Kebocoran Data Indonesian Game Rating System (IGRS) Menggunakan Metode Naïve Bayes Berbasis Natural Language Processing*

---

## 📁 Struktur Proyek

```
igrs_sentiment/
├── IGRS_Sentiment_Analysis.ipynb   ← Notebook utama (semua langkah)
├── app.py                          ← Streamlit deployment app
├── requirements.txt                ← Dependensi Python
├── data/
│   └── igrs_raw_dataset.csv        ← Dataset komentar (dibuat saat run notebook)
├── models/
│   ├── naive_bayes_igrs.joblib     ← Model terlatih
│   └── tfidf_vectorizer.joblib     ← TF-IDF vectorizer
└── outputs/
    ├── eda_visualisasi.png
    ├── distribusi_sentimen.png
    ├── tfidf_fitur.png
    ├── evaluasi_model.png
    └── wordcloud_sentimen.png
```

---

## 🚀 Cara Menjalankan

### 1. Install Dependensi
```bash
pip install -r requirements.txt
```

### 2. Jalankan Notebook (Google Colab / Jupyter)
```bash
jupyter notebook IGRS_Sentiment_Analysis.ipynb
```
**Di Google Colab:** Upload file `.ipynb` lalu pilih `Runtime > Run All`

### 3. Jalankan Streamlit App
```bash
# Pastikan sudah menjalankan notebook terlebih dahulu
streamlit run app.py
```

### 4. Deploy di Google Colab (dengan ngrok)
```python
!pip install streamlit pyngrok
!streamlit run app.py &
from pyngrok import ngrok
public_url = ngrok.connect(8501)
print(f"URL: {public_url}")
```

---

## 📊 Pipeline Analisis

| # | Langkah | Keterangan |
|---|---------|------------|
| 1 | Import Library | Pandas, NLTK, Sastrawi, Scikit-learn |
| 2 | Crawling Data | Simulasi dataset komentar IGRS |
| 3 | Load CSV | Muat dataset dari file CSV |
| 4 | EDA | Distribusi, panjang teks, statistik |
| 5 | Data Cleaning | Hapus URL, mention, simbol |
| 6 | Case Folding | Semua huruf → lowercase |
| 7 | Tokenizing | Kalimat → list token |
| 8 | Stopword Removal | Hapus kata tidak bermakna |
| 9 | Stemming | Kata → bentuk dasar (Sastrawi) |
| 10 | Pelabelan | Otomatis: positif/negatif/netral |
| 11 | TF-IDF | Teks → vektor numerik |
| 12 | Train-Test Split | 80% train, 20% test |
| 13 | Modelling | Multinomial Naïve Bayes |
| 14 | Evaluasi | Accuracy, Precision, Recall, F1 |
| 15 | Visualisasi | Word cloud, confusion matrix |
| 16 | Prediksi Baru | Input komentar baru |
| 17 | Simpan Model | Joblib + Pickle |
| 18 | Deployment | Streamlit web app |

---

## 🤖 Metode & Teknologi

- **Klasifikasi**: Multinomial Naïve Bayes
- **Feature Extraction**: TF-IDF (unigram + bigram, max 500 fitur)
- **Stemming**: PySastrawi (Bahasa Indonesia)
- **Stopword**: Sastrawi + kamus kustom
- **Deployment**: Streamlit

---

## 📏 Evaluasi Model

Jalankan notebook untuk mendapatkan hasil evaluasi aktual. Metrik yang dihitung:
- **Accuracy** — Persentase prediksi benar
- **Precision** — Ketepatan prediksi per kelas (weighted)
- **Recall** — Cakupan deteksi per kelas (weighted)
- **F1-Score** — Harmonic mean precision & recall
- **Confusion Matrix** — Heatmap kesalahan prediksi

---

## 📦 Dependensi Utama

| Library | Versi | Fungsi |
|---------|-------|--------|
| pandas | ≥1.5 | Manipulasi data |
| scikit-learn | ≥1.2 | ML & evaluasi |
| PySastrawi | ≥1.2 | Stemming Indonesia |
| nltk | ≥3.8 | Tokenisasi |
| wordcloud | ≥1.9 | Visualisasi kata |
| streamlit | ≥1.25 | Web app deployment |

---

## 📌 Catatan

- Dataset dibuat secara simulasi untuk keperluan demonstrasi. Untuk penggunaan nyata, gunakan data dari Twitter/X, Reddit, atau YouTube via API resmi.
- Model perlu dilatih ulang (jalankan notebook) sebelum menjalankan `app.py`.
- Akurasi model bergantung pada kualitas dan kuantitas dataset serta keseimbangan kelas.

---

*Proyek Data Mining · Analisis Sentimen IGRS · Naive Bayes + NLP Bahasa Indonesia*
