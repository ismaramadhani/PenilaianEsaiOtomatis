"""
app.py
Aplikasi Streamlit — Sistem Penilaian Esai Otomatis (Automated Essay Scoring) Bahasa Indonesia
Arsitektur Utama : Dual-Branch Feature Fusion (Frozen BGE-M3 1024d + Fine-Tuned IndoBERT 768d)
Model Pembanding : IndoBERT Tunggal (Baseline 768d)

Alur Ringkas: Input Pengguna -> Proses Inferensi -> Langsung Hasil Akhir
- Sidebar Minimalis : Identitas singkat aplikasi & Pilihan Model Aktif
- Tab 1             : Input Manual (Penilaian Per Soal — tanpa input skor guru)
- Tab 2             : Input Excel (Pengujian Data Testing & Evaluasi Metrik Lengkap)
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

_APP_ROOT = str(Path(__file__).resolve().parent)
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)

import numpy as np
import pandas as pd
import streamlit as st

from utils.data_processor import (
    SAMPLE_ESSAYS,
    auto_map_columns,
    build_evaluation_excel_bytes,
    build_template_excel_bytes,
    evaluate_testing_predictions,
    normalize_teacher_scores,
    parse_uploaded_table,
)
from utils.model_loader import (
    MODEL_OPTIONS,
    discover_artifacts,
    predict_batch_essays,
    predict_single_essay,
    sanitize_text_value,
    validate_required_weights,
)

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA ANTARMUKA BERSIH
# ==============================================================================
st.set_page_config(
    page_title="Sistem Penilaian Esai Otomatis Bahasa Indonesia",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        div.block-container,
        [data-testid="stMainBlockContainer"] {
            padding-top: 3.6rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1160px !important;
        }
        .app-header {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.7rem;
            border-radius: 14px;
            margin-bottom: 1.15rem;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.12);
        }
        .app-header h1 {
            font-size: 1.45rem !important;
            font-weight: 800 !important;
            margin: 0 0 0.3rem 0 !important;
            color: #FFFFFF !important;
        }
        .app-header p {
            font-size: 0.92rem;
            color: #DBEAFE;
            margin: 0;
        }
        .score-card {
            background: #FFFFFF;
            border: 1.5px solid #CBD5E1;
            border-radius: 16px;
            padding: 1.6rem 1.8rem;
            margin-top: 1rem;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
        }
        .score-label {
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .score-value {
            font-size: 3.1rem;
            font-weight: 850;
            color: #0F172A;
            line-height: 1.1;
            margin-bottom: 0.45rem;
        }
        .score-sub {
            font-size: 0.9rem;
            color: #475569;
            margin-top: 0.45rem;
        }
        .quality-badge {
            display: inline-block;
            padding: 0.32rem 0.9rem;
            border-radius: 999px;
            font-size: 0.88rem;
            font-weight: 700;
        }
        .bar-track {
            width: 100%;
            height: 11px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
            margin: 0.95rem 0 0.65rem 0;
        }
        .metric-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #2563EB;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .metric-box-agree {
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-top: 4px solid #0D9488;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
        .m-title {
            font-size: 0.76rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
        }
        .m-val {
            font-size: 1.55rem;
            font-weight: 850;
            color: #0F172A;
            margin: 0.2rem 0 0.1rem 0;
        }
        .m-sub {
            font-size: 0.76rem;
            color: #475569;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    defaults = {
        "manual_pertanyaan": "",
        "manual_kunci": "",
        "manual_jawaban": "",
        "manual_result": None,
        "batch_result": None,
        "last_active_model": MODEL_OPTIONS[0],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def load_sample_into_form(sample_key: str) -> None:
    if sample_key in SAMPLE_ESSAYS:
        item = SAMPLE_ESSAYS[sample_key]
        st.session_state["manual_pertanyaan"] = item["pertanyaan"]
        st.session_state["manual_kunci"] = item["kunci_jawaban"]
        st.session_state["manual_jawaban"] = item["jawaban_siswa"]
    else:
        st.session_state["manual_pertanyaan"] = ""
        st.session_state["manual_kunci"] = ""
        st.session_state["manual_jawaban"] = ""
    st.session_state["manual_result"] = None


# ==============================================================================
# SIDEBAR MINIMALIS (HANYA IDENTITAS SINGKAT & PILIHAN MODEL AKTIF)
# ==============================================================================
def render_sidebar(artifacts: dict) -> str:
    with st.sidebar:
        st.markdown("### 🎓 Penilaian Esai Otomatis")
        st.caption("Sistem koreksi jawaban esai Bahasa Indonesia berbasis Deep Learning.")
        st.divider()

        selected_model = st.radio(
            "Pilihan Model Aktif",
            options=MODEL_OPTIONS,
            index=0,
        )

        # Bersihkan hasil lama apabila pengguna mengganti model aktif di sidebar
        if st.session_state["last_active_model"] != selected_model:
            st.session_state["last_active_model"] = selected_model
            st.session_state["manual_result"] = None
            st.session_state["batch_result"] = None

        weight_err = validate_required_weights(artifacts, selected_model)
        if weight_err:
            st.error(weight_err)
        else:
            st.caption(f"Perangkat komputasi: **{artifacts['device_label']}**")

    return selected_model


# ==============================================================================
# TAB 1: INPUT MANUAL (PENILAIAN PER SOAL — TANPA INPUT SKOR GURU)
# ==============================================================================
def render_manual_tab(artifacts: dict, selected_model: str) -> None:
    st.markdown("#### Penilaian Jawaban Esai Per Soal")
    st.caption("Masukkan pertanyaan esai, kunci jawaban, dan jawaban siswa, atau muat contoh soal untuk simulasi cepat.")

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 0.8])
    with c1:
        st.button(
            "📄 Muat Contoh Soal 1",
            use_container_width=True,
            on_click=load_sample_into_form,
            args=("contoh_1",),
        )
    with c2:
        st.button(
            "📄 Muat Contoh Soal 2",
            use_container_width=True,
            on_click=load_sample_into_form,
            args=("contoh_2",),
        )
    with c3:
        st.button(
            "📄 Muat Contoh Soal 3",
            use_container_width=True,
            on_click=load_sample_into_form,
            args=("contoh_3",),
        )
    with c4:
        st.button(
            "🗑️ Kosongkan",
            use_container_width=True,
            on_click=load_sample_into_form,
            args=("reset",),
        )

    pertanyaan = st.text_area(
        "Pertanyaan Esai",
        key="manual_pertanyaan",
        height=95,
        placeholder="Tuliskan teks soal atau pertanyaan esai di sini...",
    )
    kunci_jawaban = st.text_area(
        "Kunci Jawaban",
        key="manual_kunci",
        height=125,
        placeholder="Tuliskan kunci jawaban acuan di sini...",
    )
    jawaban_siswa = st.text_area(
        "Jawaban Siswa",
        key="manual_jawaban",
        height=135,
        placeholder="Tuliskan jawaban esai siswa yang akan dinilai...",
    )

    if st.button("🚀 Nilai Jawaban", type="primary", use_container_width=True):
        if not sanitize_text_value(pertanyaan) or not sanitize_text_value(kunci_jawaban) or not sanitize_text_value(jawaban_siswa):
            st.warning("Mohon lengkapi **Pertanyaan Esai**, **Kunci Jawaban**, dan **Jawaban Siswa** terlebih dahulu.")
        else:
            try:
                with st.spinner("Sedang menilai jawaban esai..."):
                    res = predict_single_essay(
                        artifacts=artifacts,
                        model_choice=selected_model,
                        pertanyaan=pertanyaan,
                        kunci_jawaban=kunci_jawaban,
                        jawaban_siswa=jawaban_siswa,
                    )
                st.session_state["manual_result"] = res
            except Exception as exc:
                st.error(f"Terjadi kendala saat menjalankan penilaian: {exc}")

    res = st.session_state.get("manual_result")
    if res is not None:
        score_100 = float(res["score_100"])
        score_10 = float(res["score_10"])
        bar_w = max(0.0, min(100.0, score_100))

        st.markdown(
            f"""
            <div class="score-card">
                <div class="score-label">Skor Prediksi Mesin ({html.escape(res['model_name'])})</div>
                <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.75rem;">
                    <div class="score-value">{score_100:.2f} <span style="font-size:1.3rem; font-weight:600; color:#64748B;">/ 100</span></div>
                    <span class="quality-badge" style="background:{res['bg_hex']}; color:{res['fg_hex']};">
                        Kategori: {html.escape(res['kategori'])}
                    </span>
                </div>
                <div class="bar-track">
                    <div style="width:{bar_w:.1f}%; height:100%; background:{res['fg_hex']}; border-radius:999px;"></div>
                </div>
                <div class="score-sub">
                    {html.escape(res['deskripsi'])} &nbsp;•&nbsp; Setara skala rubrik 0–10: <b>{score_10:.2f} / 10</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# TAB 2: INPUT EXCEL (PENGUJIAN DATA TESTING & EVALUASI)
# ==============================================================================
def render_excel_tab(artifacts: dict, selected_model: str) -> None:
    head_col, tpl_col = st.columns([2.2, 1.0])
    with head_col:
        st.markdown("#### Pengujian Data Testing & Evaluasi Model")
        st.caption(
            "Unggah file Excel (`.xlsx` / `.xls`) atau CSV berisi kolom: "
            "`pertanyaan`, `kunci_jawaban`, `jawaban_siswa`, dan `skor_guru`."
        )
    with tpl_col:
        st.write("")
        st.download_button(
            label="📥 Download Template Excel",
            data=build_template_excel_bytes(),
            file_name="Template_Data_Testing_AES.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    uploaded = st.file_uploader(
        "Unggah File Data Testing (.xlsx / .xls / .csv)",
        type=["xlsx", "xls", "csv"],
    )

    if uploaded is None:
        return

    df_raw, parse_err = parse_uploaded_table(uploaded.getvalue(), uploaded.name)
    if parse_err or df_raw is None:
        st.error(parse_err or "Gagal membaca file.")
        return

    col_map, missing_cols = auto_map_columns(df_raw)
    if missing_cols:
        st.error(
            f"Kolom wajib berikut belum ditemukan pada file `{uploaded.name}`: "
            f"**{', '.join(missing_cols)}**. Gunakan tombol **Download Template Excel** sebagai acuan format kolom."
        )
        return

    st.info(f"File **`{uploaded.name}`** berhasil dimuat (**{len(df_raw)} baris** data siap diuji).")

    if st.button("⚙️ Proses & Evaluasi Data Testing", type="primary", use_container_width=True):
        q_col = col_map["pertanyaan"]
        k_col = col_map["kunci_jawaban"]
        a_col = col_map["jawaban_siswa"]
        s_col = col_map["skor_guru"]

        work_df = df_raw.copy()
        work_df["_skor_num"] = pd.to_numeric(work_df[s_col], errors="coerce")
        valid_df = work_df.dropna(subset=[q_col, k_col, a_col, "_skor_num"]).reset_index(drop=True)

        if valid_df.empty:
            st.error("Tidak terdapat baris data valid yang memiliki teks lengkap beserta `skor_guru` numerik.")
            return

        try:
            prog = st.progress(0.0, text="Menyiapkan model dan memulai prediksi data testing...")
            preds_10, preds_100 = predict_batch_essays(
                artifacts=artifacts,
                model_choice=selected_model,
                questions=valid_df[q_col].tolist(),
                answer_keys=valid_df[k_col].tolist(),
                student_answers=valid_df[a_col].tolist(),
                progress_bar=prog,
            )
            prog.empty()

            y_true_10, y_true_100, scale_info = normalize_teacher_scores(valid_df["_skor_num"])
            cfg = artifacts["fusion_config"] if selected_model == MODEL_OPTIONS[0] else artifacts["indobert_config"]
            scale_factor = float(cfg.get("agreement_scale_factor", 10.0))

            metrics = evaluate_testing_predictions(
                y_true_10=y_true_10,
                y_pred_10=preds_10,
                scale_factor=scale_factor,
            )

            comparison_df = pd.DataFrame(
                {
                    "Pertanyaan": valid_df[q_col].astype(str).str.strip(),
                    "Jawaban Siswa": valid_df[a_col].astype(str).str.strip(),
                    "Skor Guru": np.round(y_true_100, 2),
                    "Skor Mesin": np.round(preds_100, 2),
                    "Selisih Error": np.round(np.abs(y_true_100 - preds_100), 2),
                }
            )

            st.session_state["batch_result"] = {
                "filename": uploaded.name,
                "model_name": selected_model,
                "scale_info": scale_info,
                "metrics": metrics,
                "table": comparison_df,
            }
        except Exception as exc:
            st.error(f"Terjadi kendala saat mengevaluasi data testing: {exc}")

    batch_res = st.session_state.get("batch_result")
    if batch_res is not None and batch_res.get("filename") == uploaded.name:
        m = batch_res["metrics"]
        comp_df: pd.DataFrame = batch_res["table"]

        st.divider()
        # 1. RINGKASAN METRIK EVALUASI KESELURUHAN
        st.markdown("#### 1. Ringkasan Metrik Evaluasi Keseluruhan")
        st.caption(
            f"Model: **{batch_res['model_name']}** &nbsp;|&nbsp; "
            f"Jumlah Data Valid: **{m['n_valid']} esai** &nbsp;|&nbsp; "
            f"Deteksi Skor Guru: **{batch_res['scale_info']}**"
        )

        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        primary_cards = [
            (r1c1, "RMSE", f"{m['rmse']:.4f}", f"Skala 0–10 (≈ {m['rmse_100']:.2f} skala 0–100)"),
            (r1c2, "MAE", f"{m['mae']:.4f}", f"Skala 0–10 (≈ {m['mae_100']:.2f} skala 0–100)"),
            (r1c3, "Quadratic Weighted Kappa (QWK)", f"{m['qwk']:.4f}", "Kesepakatan kuadratik [-1, 1]"),
            (r1c4, "Gwet's Linear Weighted AC2 (AC2-l)", f"{m['ac2_l']:.4f}", "Kesepakatan tahan distribusi miring"),
        ]
        for col_ui, title, val, sub in primary_cards:
            col_ui.markdown(
                f"""
                <div class="metric-box">
                    <div class="m-title">{title}</div>
                    <div class="m-val">{val}</div>
                    <div class="m-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        agree_cards = [
            (r2c1, "Agreement Test (±3 Poin)", f"{m['agreement_3']:.2f}%", "Selisih |Guru − Mesin| ≤ 3"),
            (r2c2, "Agreement Test (±5 Poin)", f"{m['agreement_5']:.2f}%", "Selisih |Guru − Mesin| ≤ 5"),
            (r2c3, "Agreement Test (±7 Poin)", f"{m['agreement_7']:.2f}%", "Selisih |Guru − Mesin| ≤ 7"),
            (r2c4, "Agreement Test (±10 Poin)", f"{m['agreement_10']:.2f}%", "Selisih |Guru − Mesin| ≤ 10"),
        ]
        for col_ui, title, val, sub in agree_cards:
            col_ui.markdown(
                f"""
                <div class="metric-box-agree">
                    <div class="m-title">{title}</div>
                    <div class="m-val">{val}</div>
                    <div class="m-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 2. TABEL PERBANDINGAN SKOR MESIN VS SKOR GURU
        st.markdown("#### 2. Tabel Perbandingan Skor Mesin vs Skor Guru")
        st.dataframe(
            comp_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Skor Guru": st.column_config.NumberColumn("Skor Guru (0–100)", format="%.2f"),
                "Skor Mesin": st.column_config.NumberColumn("Skor Mesin (0–100)", format="%.2f"),
                "Selisih Error": st.column_config.NumberColumn("Selisih Error", format="%.2f"),
            },
        )

        dl1, dl2 = st.columns(2)
        excel_bytes = build_evaluation_excel_bytes(comp_df, m, batch_res["model_name"])
        csv_bytes = comp_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        stem = Path(batch_res["filename"]).stem

        with dl1:
            st.download_button(
                label="📥 Download Hasil Evaluasi (.xlsx)",
                data=excel_bytes,
                file_name=f"Hasil_Evaluasi_{stem}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label="📥 Download Hasil Evaluasi (.csv)",
                data=csv_bytes,
                file_name=f"Hasil_Evaluasi_{stem}.csv",
                mime="text/csv",
                use_container_width=True,
            )


# ==============================================================================
# TITIK MASUK UTAMA APLIKASI
# ==============================================================================
def main() -> None:
    inject_css()
    init_session_state()
    artifacts = discover_artifacts()
    selected_model = render_sidebar(artifacts)

    st.markdown(
        f"""
        <div class="app-header">
            <h1>Sistem Penilaian Esai Otomatis Bahasa Indonesia</h1>
            <p>Model Aktif: <b>{html.escape(selected_model)}</b></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_manual, tab_excel = st.tabs(
        [
            "📝 Tab 1: Input Manual (Penilaian Per Soal)",
            "📊 Tab 2: Input Excel (Pengujian Data Testing & Evaluasi)",
        ]
    )

    with tab_manual:
        render_manual_tab(artifacts, selected_model)

    with tab_excel:
        render_excel_tab(artifacts, selected_model)


if __name__ == "__main__":
    main()
