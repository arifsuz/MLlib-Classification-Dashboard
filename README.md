# MLlib Classification Dashboard

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PySpark](https://img.shields.io/badge/PySpark-3.1+-orange.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0+-yellow.svg)
![Tkinter](https://img.shields.io/badge/UI-Tkinter-lightgrey.svg)

**MLlib Classification Dashboard** adalah aplikasi desktop interaktif yang dibangun menggunakan Python (Tkinter) untuk melakukan klasifikasi *Machine Learning* secara cepat dan visual. Aplikasi ini mengintegrasikan kekuatan pemrosesan *big data* dari **Apache Spark (PySpark MLlib)** dan kemudahan penggunaan **Scikit-learn**, dibungkus dalam *User Interface* (UI) yang modern dan intuitif.

Proyek ini dimodifikasi dan dikembangkan oleh **Kelompok 13** (Muhamad Nur Arif, Muhammad Nurul Arsy, Rehan Saputra) dengan lisensi basis dari Sulis Sandiwarno (2026).

---

## ✨ Fitur Utama

- **Arsitektur Hibrida Multi-Algoritma**: Mendukung 3 algoritma klasifikasi populer:
  - 🌳 **Decision Tree** (via PySpark MLlib)
  - 🔗 **K-Nearest Neighbors / KNN** (via Scikit-learn)
  - 📐 **Naive Bayes** (via PySpark MLlib)
- **Parameter Dinamis**: Input parameter (seperti *K-neighbors*, *max depth*, tipe model Naive Bayes) berubah otomatis menyesuaikan algoritma yang dipilih.
- **Visualisasi Komprehensif**: Menyediakan *Visual Gallery* interaktif menggunakan Matplotlib:
  - *Feature Scatter Map*
  - *Class Distribution* (Pie Chart)
  - *Confusion Matrix*
  - Ekstraksi Aturan Model (*Tree Rules* / *Prior Probabilities*)
- **Prediksi Data Baru (Inference)**: Form dinamis untuk menguji data baru terhadap model yang telah dilatih secara *real-time*.
- **Desain UI/UX Berjenjang**: Antarmuka dibagi menjadi 3 tahapan alur kerja yang mudah dipahami (Persiapan Data ➡️ Pemodelan ➡️ Hasil).

---

## 🛠️ Prasyarat & Instalasi

Pastikan Anda memiliki [Miniconda](https://docs.conda.io/en/latest/miniconda.html) atau [Anaconda](https://www.anaconda.com/) terinstal di sistem Anda.

1. **Clone/Unduh Repository ini** ke direktori lokal Anda (misal: `D:\bigData\P10`).
2. **Buat Environment Baru** dan instal dependensi yang dibutuhkan:
   ```bash
   conda create -n spark311 python=3.11 -y
   conda activate spark311
   pip install pyspark pandas numpy matplotlib scikit-learn openpyxl
   ```
3. *(Opsional)* Jika Anda menggunakan Windows, pastikan **Hadoop Winutils** telah terkonfigurasi dengan benar agar PySpark dapat berjalan tanpa *warning*.

---

## 🚀 Panduan Penggunaan (*User Flow*)

Jalankan aplikasi dengan perintah:
```bash
python Classification-MLlib-FIX-V2.py
```

Setelah aplikasi terbuka, ikuti 3 tahapan utama di panel sebelah kiri (*Control Panel*):

### Tahap 1: Persiapan Data
1. Klik **📂 Upload Dataset CSV/XLSX** untuk memasukkan data Anda. 
   *(Catatan: Pastikan dataset Anda memiliki kolom target seperti `risiko_akademik` serta fitur numerik seperti `ipk`, `kehadiran`, dll).*
2. Klik **🔎 Audit Dataset** (Opsional) untuk melihat pengecekan *missing values* dan statistik dasar data.

### Tahap 2: Pemodelan
1. Pilih algoritma pada *dropdown* **🧠 Pilih Algoritma** (Decision Tree, KNN, atau Naive Bayes).
2. Sesuaikan **⚙ Parameter** (contoh: *Test Size*, *K*, *Smoothing*).
3. Klik tombol hijau **🚀 Latih Model Klasifikasi**. Hasil akurasi dan *F1-Score* akan muncul di layar.

### Tahap 3: Hasil & Prediksi
1. Klik **📊 Buka Visual Dashboard** untuk melihat visualisasi matriks kebingungan (*Confusion Matrix*), sebaran data, dan detail model.
2. Klik **🧪 Prediksi Data Baru** untuk memasukkan variabel secara manual dan melihat prediksi kelas dari model yang baru saja Anda buat.

---

## 🏗️ Struktur Kode Utama

Aplikasi ini bersifat *monolithic* untuk kemudahan *deployment* lokal, di mana seluruh logika berada dalam `Classification-MLlib-FIX-V2.py`:

*   `class App`: Konstruktor utama yang menangani *state* (Spark Session, model, dataset pandas).
*   `build_ui()` & `build_control()`: Merender *layout* Tkinter, termasuk panel *scrollable* berjenjang.
*   `train_model()`: Berfungsi sebagai *router* yang mendistribusikan instruksi pelatihan ke `_train_decision_tree()`, `_train_knn()`, atau `_train_naive_bayes()`.
*   `show_visual()`: Menangani *pop-up* galeri visualisasi Matplotlib.
*   `predict_popup()`: Menangani form *inference* dan rutinisasi data ke *pipeline* Scikit-learn maupun PySpark.

---

## 👥 Tim Pengembang (Modifikasi)
**Kelompok 13**
*   Muhamad Nur Arif
*   Muhammad Nurul Arsy
*   Rehan Saputra

---
*Dokumentasi ini di-generate secara otomatis untuk keperluan presentasi dan referensi teknis.*
