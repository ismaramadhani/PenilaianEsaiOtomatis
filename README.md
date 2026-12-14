# Sistem Penilaian Esai Otomatis Bahasa Indonesia (AES)

Aplikasi web berbasis **Streamlit** untuk penilaian jawaban esai Bahasa Indonesia menggunakan arsitektur **Dual-Branch Feature Fusion** (*Frozen* `MarcoAland/Indonesian-bge-m3` + *Fine-Tuned* `indobenchmark/indobert-base-p1`) dibandingkan dengan **IndoBERT Tunggal (Baseline)**.

## Fitur Utama
1. **Tab 1 — Input Manual (Penilaian Per Soal):** Memasukkan pertanyaan esai, kunci jawaban, dan jawaban siswa untuk memperoleh skor prediksi mesin (skala 0–100) serta kategori mutu secara instan.
2. **Tab 2 — Input Excel/CSV (Evaluasi Data Testing):** Mengunggah data uji berisi skor guru untuk menampilkan metrik evaluasi menyeluruh (**RMSE**, **MAE**, **QWK**, **Gwet's AC2-l**, dan **Agreement Test** ±3/±5/±7/±10 poin) beserta tabel perbandingan skor yang dapat diunduh.

## Cara Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

> **Catatan Bobot Model (`.pt`):** File bobot model (`best_model_fusion.pt` dan `best_model_indobert.pt`) tidak disertakan langsung di repositori GitHub karena ukurannya >100 MB. Saat aplikasi pertama kali dijalankan, `utils/model_loader.py` akan **mengunduh bobot model secara otomatis** dari Hugging Face (`ismrdhnn/Penilaian_Esai_Otomatis`).
