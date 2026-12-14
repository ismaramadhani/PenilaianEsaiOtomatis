"""
utils/data_processor.py
Modul pemrosesan file Excel/CSV untuk pengujian data testing, generator template Excel,
ekspor laporan hasil evaluasi, serta perhitungan metrik evaluasi (RMSE, MAE, QWK,
Gwet's Linear Weighted AC2 / AC2-l, dan Agreement Test ±3, ±5, ±7, ±10 poin)
yang identik 100% dengan kode pelatihan di notebook.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import cohen_kappa_score, confusion_matrix, mean_absolute_error, mean_squared_error

# Gunakan pustaka irrCAC jika tersedia (identik dengan notebook), disertai fallback matematis eksak
try:
    from irrCAC.raw import CAC as _IRRCAC_CLASS
except Exception:
    _IRRCAC_CLASS = None

# ==============================================================================
# CONTOH SOAL DEMO UNTUK TAB 1 (INPUT MANUAL — TANPA SKOR GURU)
# ==============================================================================
SAMPLE_ESSAYS: Dict[str, Dict[str, str]] = {
    "contoh_1": {
        "label": "Contoh 1: Jawaban Sangat Sesuai",
        "pertanyaan": (
            "Apa yang dimaksud dengan poster? Jelaskan pengertian poster, lalu sebutkan "
            "di mana saja poster biasanya dipasang dan apa tujuannya."
        ),
        "kunci_jawaban": (
            "Poster adalah media publikasi yang berisi perpaduan gambar dan tulisan untuk "
            "menyampaikan informasi, ajakan, atau imbauan kepada masyarakat. Poster biasanya "
            "dipasang di tempat yang mudah dilihat banyak orang, seperti sekolah, jalan raya, "
            "pusat perbelanjaan, dan tempat umum lainnya. Tujuan poster adalah memberikan "
            "informasi, mengajak masyarakat melakukan sesuatu, serta meningkatkan kesadaran "
            "terhadap suatu hal."
        ),
        "jawaban_siswa": (
            "Poster adalah media publikasi yang berisi gambar dan tulisan singkat untuk "
            "menyampaikan informasi atau pesan kepada masyarakat. Poster biasanya dipasang di "
            "tempat umum, seperti sekolah, jalan raya, halte, dan pusat perbelanjaan agar "
            "mudah dibaca. Tujuan poster adalah memberikan informasi, mengajak masyarakat "
            "melakukan sesuatu, serta menyampaikan imbauan positif seperti menjaga kebersihan."
        ),
    },
    "contoh_2": {
        "label": "Contoh 2: Jawaban Sebagian Sesuai",
        "pertanyaan": (
            "Mengapa kalimat pada poster dibuat singkat dan mudah dipahami? Jelaskan alasanmu "
            "dan berikan contoh kalimat poster yang singkat tetapi jelas."
        ),
        "kunci_jawaban": (
            "Kalimat pada poster dibuat singkat dan mudah dipahami agar pembaca dapat menangkap "
            "informasi dengan cepat. Poster biasanya ditempatkan di tempat umum sehingga orang "
            "yang melihatnya belum tentu memiliki banyak waktu untuk membaca. Kalimat yang "
            "terlalu panjang dapat membuat pembaca kesulitan memahami pesan. Contoh kalimat "
            "poster yang singkat tetapi jelas adalah \"Buanglah Sampah pada Tempatnya!\"."
        ),
        "jawaban_siswa": (
            "Kalimat pada poster dibuat singkat dan mudah dipahami supaya orang yang sedang "
            "lewat di tempat umum bisa cepat menangkap pesannya walau hanya membaca sekilas."
        ),
    },
    "contoh_3": {
        "label": "Contoh 3: Jawaban Kurang Tepat",
        "pertanyaan": (
            "Ceritakan sebuah kejadian di sekolahmu (misalnya lomba atau kerja bakti) dalam "
            "bentuk berita singkat. Tuliskan siapa yang terlibat, apa yang terjadi, kapan, "
            "dan di mana kejadian itu berlangsung."
        ),
        "kunci_jawaban": (
            "Pada hari Jumat, 13 November 2026, siswa kelas XI mengadakan kegiatan kerja bakti "
            "di lingkungan sekolah. Kegiatan tersebut diikuti oleh para siswa dan guru untuk "
            "membersihkan halaman, ruang kelas, dan taman agar lingkungan sekolah tetap bersih, "
            "sehat, dan nyaman."
        ),
        "jawaban_siswa": (
            "Bermain bola bersama teman-teman saat jam istirahat di lapangan belakang."
        ),
    },
}

COLUMN_ALIASES: Dict[str, List[str]] = {
    "pertanyaan": ["pertanyaan", "soal", "teks_soal", "question", "butir_soal"],
    "kunci_jawaban": ["kunci_jawaban", "kunci jawaban", "kunci", "jawaban_acuan", "reference_answer"],
    "jawaban_siswa": ["jawaban_siswa", "jawaban siswa", "jawaban", "student_answer", "esai_siswa"],
    "skor_guru": [
        "skor_guru",
        "skor guru",
        "skor_total",
        "skor total",
        "skor_aktual",
        "skor aktual",
        "skor_aktual_guru",
        "nilai_guru",
        "skor",
    ],
}


# ==============================================================================
# PARSER FILE EXCEL/CSV & PEMETAAN KOLOM
# ==============================================================================
def auto_map_columns(df: pd.DataFrame) -> Tuple[Dict[str, Optional[str]], List[str]]:
    """Mencocokkan kolom wajib (`pertanyaan`, `kunci_jawaban`, `jawaban_siswa`, `skor_guru`)."""
    norm_cols = {
        "_".join(str(c).strip().lower().replace("-", " ").replace("_", " ").split()): str(c)
        for c in df.columns
    }

    mapped: Dict[str, Optional[str]] = {
        "pertanyaan": None,
        "kunci_jawaban": None,
        "jawaban_siswa": None,
        "skor_guru": None,
    }
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            key = "_".join(alias.strip().lower().replace("-", " ").replace("_", " ").split())
            if key in norm_cols:
                mapped[canonical] = norm_cols[key]
                break

    missing = [col for col in ("pertanyaan", "kunci_jawaban", "jawaban_siswa", "skor_guru") if mapped[col] is None]
    return mapped, missing


@st.cache_data(show_spinner=False)
def parse_uploaded_table(file_bytes: bytes, filename: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Membaca file Excel (.xlsx / .xls) atau CSV (.csv) menjadi DataFrame."""
    if not file_bytes:
        return None, f"File `{filename}` kosong (0 byte)."

    ext = Path(filename).suffix.lower()
    try:
        if ext in (".xlsx", ".xls"):
            df = pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
        elif ext == ".csv":
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1")
        else:
            return None, f"Format file `{ext}` tidak didukung. Unggah file `.xlsx`, `.xls`, atau `.csv`."
    except Exception as exc:
        return None, f"Gagal membaca file `{filename}`: {exc}"

    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        return None, f"File `{filename}` tidak memiliki baris data."
    return df, None


@st.cache_data(show_spinner=False)
def build_template_excel_bytes() -> bytes:
    """Membuat file Template Excel (.xlsx) untuk pengujian data testing di Tab 2."""
    template_rows = [
        {
            "pertanyaan": SAMPLE_ESSAYS["contoh_1"]["pertanyaan"],
            "kunci_jawaban": SAMPLE_ESSAYS["contoh_1"]["kunci_jawaban"],
            "jawaban_siswa": SAMPLE_ESSAYS["contoh_1"]["jawaban_siswa"],
            "skor_guru": 100,
        },
        {
            "pertanyaan": SAMPLE_ESSAYS["contoh_2"]["pertanyaan"],
            "kunci_jawaban": SAMPLE_ESSAYS["contoh_2"]["kunci_jawaban"],
            "jawaban_siswa": SAMPLE_ESSAYS["contoh_2"]["jawaban_siswa"],
            "skor_guru": 70,
        },
        {
            "pertanyaan": SAMPLE_ESSAYS["contoh_3"]["pertanyaan"],
            "kunci_jawaban": SAMPLE_ESSAYS["contoh_3"]["kunci_jawaban"],
            "jawaban_siswa": SAMPLE_ESSAYS["contoh_3"]["jawaban_siswa"],
            "skor_guru": 40,
        },
    ]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(template_rows).to_excel(writer, sheet_name="Data_Testing", index=False)
    return buf.getvalue()


# ==============================================================================
# RUMUS METRIK EVALUASI (100% IDENTIK DENGAN NOTEBOOK PELATIHAN)
# ==============================================================================
def to_valid_int_score(scores_0_10: np.ndarray, min_score: int = 0, max_score: int = 10) -> np.ndarray:
    """Pembulatan ke bilangan bulat terdekat pada rentang [0, 10] untuk QWK dan Gwet's AC2-l."""
    return np.clip(np.rint(scores_0_10), min_score, max_score).astype(int)


def compute_gwets_ac2_linear(y_true_0_10: np.ndarray, y_pred_0_10: np.ndarray) -> float:
    """
    Menghitung Gwet's Linear Weighted Agreement Coefficient (AC2-l) pada label 0..10.
    Menggunakan irrCAC.raw.CAC(weights='linear') sebagaimana notebook, dengan rumus analitik
    identik apabila paket irrCAC belum terpasang di lingkungan lokal.
    """
    labels = list(range(0, 11))
    yti = to_valid_int_score(y_true_0_10, 0, 10)
    ypi = to_valid_int_score(y_pred_0_10, 0, 10)
    if len(yti) == 0:
        return 0.0

    if _IRRCAC_CLASS is not None:
        cm = confusion_matrix(yti, ypi, labels=labels)
        cac_df = pd.DataFrame(cm, index=labels, columns=labels)
        return float(_IRRCAC_CLASS(cac_df, weights="linear").gwet()["est"]["coefficient_value"])

    cats = np.arange(0, 11, dtype=int)
    q = len(cats)
    w_mat = 1.0 - (np.abs(cats[:, None] - cats[None, :]) / 10.0)
    pa = float(np.mean(w_mat[yti, ypi]))
    c1 = np.bincount(yti, minlength=q)
    c2 = np.bincount(ypi, minlength=q)
    pi = (c1 + c2) / (2.0 * len(yti))
    pe = (float(np.sum(w_mat)) / (q * (q - 1))) * float(np.sum(pi * (1.0 - pi)))
    return 1.0 if abs(1.0 - pe) < 1e-12 else float((pa - pe) / (1.0 - pe))


def normalize_teacher_scores(raw_scores: pd.Series) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Mendeteksi skala skor_guru pada file pengguna secara otomatis:
    - Jika seluruh nilai berada pada rentang [0, 10] (seperti kolom Skor_Total dataset asli),
      maka skor_10 = raw dan skor_100 = raw * 10.
    - Jika nilai berada pada rentang [0, 100], maka skor_100 = raw dan skor_10 = raw / 10.
    Mengembalikan (y_true_10, y_true_100, info_skala).
    """
    vals = pd.to_numeric(raw_scores, errors="coerce").to_numpy(dtype=np.float64)
    valid_vals = vals[~np.isnan(vals)]
    if len(valid_vals) > 0 and float(np.max(valid_vals)) <= 10.0:
        y_10 = np.clip(vals, 0.0, 10.0)
        y_100 = np.clip(y_10 * 10.0, 0.0, 100.0)
        return y_10, y_100, "Skala 0–10 (dikonversi ke 0–100 untuk tampilan skor)"
    y_100 = np.clip(vals, 0.0, 100.0)
    y_10 = np.clip(y_100 / 10.0, 0.0, 10.0)
    return y_10, y_100, "Skala 0–100"


def evaluate_testing_predictions(
    y_true_10: np.ndarray,
    y_pred_10: np.ndarray,
    scale_factor: float = 10.0,
) -> Dict[str, float]:
    """
    Menghitung seluruh metrik evaluasi identik 100% dengan fungsi evaluasi di notebook:
    - RMSE & MAE dihitung pada skala rubrik [0, 10] (disertai ekuivalen skala 0–100).
    - QWK & Gwet's AC2-l dihitung pada skor bulat [0..10] dengan seluruh label kategori 0..10.
    - Agreement Test (±3, ±5, ±7, ±10 poin) dihitung pada penyetaraan skala 0–100 (skor * 10).
    """
    mask = ~np.isnan(y_true_10) & ~np.isnan(y_pred_10)
    yt = np.clip(np.asarray(y_true_10[mask], dtype=np.float64), 0.0, 10.0)
    yp = np.clip(np.asarray(y_pred_10[mask], dtype=np.float64), 0.0, 10.0)

    if len(yt) == 0:
        return {
            "n_valid": 0,
            "rmse": 0.0,
            "mae": 0.0,
            "rmse_100": 0.0,
            "mae_100": 0.0,
            "qwk": 0.0,
            "ac2_l": 0.0,
            "agreement_3": 0.0,
            "agreement_5": 0.0,
            "agreement_7": 0.0,
            "agreement_10": 0.0,
        }

    rmse_10 = float(np.sqrt(mean_squared_error(yt, yp)))
    mae_10 = float(mean_absolute_error(yt, yp))

    yti = to_valid_int_score(yt, 0, 10)
    ypi = to_valid_int_score(yp, 0, 10)

    try:
        qwk = float(cohen_kappa_score(yti, ypi, labels=list(range(0, 11)), weights="quadratic"))
        if np.isnan(qwk):
            qwk = 1.0 if np.array_equal(yti, ypi) else 0.0
    except Exception:
        qwk = 0.0

    ac2_l = compute_gwets_ac2_linear(yt, yp)
    diff_100 = np.abs(yt * scale_factor - yp * scale_factor)

    return {
        "n_valid": int(len(yt)),
        "rmse": rmse_10,
        "mae": mae_10,
        "rmse_100": rmse_10 * scale_factor,
        "mae_100": mae_10 * scale_factor,
        "qwk": qwk,
        "ac2_l": ac2_l,
        "agreement_3": float(np.mean(diff_100 <= 3.0 + 1e-9) * 100.0),
        "agreement_5": float(np.mean(diff_100 <= 5.0 + 1e-9) * 100.0),
        "agreement_7": float(np.mean(diff_100 <= 7.0 + 1e-9) * 100.0),
        "agreement_10": float(np.mean(diff_100 <= 10.0 + 1e-9) * 100.0),
    }


def build_evaluation_excel_bytes(
    results_df: pd.DataFrame,
    metrics: Dict[str, float],
    model_name: str,
) -> bytes:
    """Mengekspor Tabel Perbandingan Skor Mesin vs Skor Guru beserta Ringkasan Metrik ke file .xlsx."""
    summary_df = pd.DataFrame(
        [
            {"Metrik Evaluasi": "Model Aktif", "Nilai": model_name},
            {"Metrik Evaluasi": "Jumlah Data Testing Valid", "Nilai": int(metrics.get("n_valid", 0))},
            {"Metrik Evaluasi": "RMSE (Skala 0-10)", "Nilai": round(metrics.get("rmse", 0.0), 4)},
            {"Metrik Evaluasi": "MAE (Skala 0-10)", "Nilai": round(metrics.get("mae", 0.0), 4)},
            {"Metrik Evaluasi": "Quadratic Weighted Kappa (QWK)", "Nilai": round(metrics.get("qwk", 0.0), 4)},
            {"Metrik Evaluasi": "Gwet's Linear Weighted AC2 (AC2-l)", "Nilai": round(metrics.get("ac2_l", 0.0), 4)},
            {"Metrik Evaluasi": "Agreement Test ±3 Poin (%)", "Nilai": round(metrics.get("agreement_3", 0.0), 2)},
            {"Metrik Evaluasi": "Agreement Test ±5 Poin (%)", "Nilai": round(metrics.get("agreement_5", 0.0), 2)},
            {"Metrik Evaluasi": "Agreement Test ±7 Poin (%)", "Nilai": round(metrics.get("agreement_7", 0.0), 2)},
            {"Metrik Evaluasi": "Agreement Test ±10 Poin (%)", "Nilai": round(metrics.get("agreement_10", 0.0), 2)},
        ]
    )
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        results_df.to_excel(writer, sheet_name="Perbandingan_Skor", index=False)
        summary_df.to_excel(writer, sheet_name="Ringkasan_Metrik", index=False)
    return buf.getvalue()
