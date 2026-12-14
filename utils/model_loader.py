"""
utils/model_loader.py
Modul pemuatan artefak model PyTorch (Dual-Branch Feature Fusion BGE-M3 + IndoBERT
dan Baseline IndoBERT Tunggal), WordPiece Tokenizer, serta fungsi inferensi cepat
menggunakan @st.cache_resource untuk perangkat CPU maupun GPU.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import AutoConfig, AutoModel, AutoTokenizer

# Optimasi jumlah thread saat berjalan pada CPU
if not torch.cuda.is_available():
    _cpu_cores = os.cpu_count() or 4
    torch.set_num_threads(max(2, min(8, _cpu_cores)))

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"

MODEL_FUSION = "Dual-Branch Feature Fusion (BGE-M3 + IndoBERT)"
MODEL_INDOBERT = "IndoBERT Tunggal (Baseline)"
MODEL_OPTIONS: List[str] = [MODEL_FUSION, MODEL_INDOBERT]

# Sumber unduhan otomatis bobot model (.pt) apabila repo dijalankan dari GitHub tanpa file .pt lokal
HF_WEIGHTS_REPO_ID = "ismrdhnn/Penilaian_Esai_Otomatis"
HF_WEIGHTS_REPO_TYPE = "space"
HF_WEIGHTS_FILES: Dict[str, str] = {
    MODEL_FUSION: "models/fusion/best_model_fusion.pt",
    MODEL_INDOBERT: "models/indobert/best_model_indobert.pt",
}

DEFAULT_FUSION_CONFIG: Dict[str, Any] = {
    "model_architecture": "Dual-Branch Feature Fusion (Frozen BGE-M3 + Fine-Tuned IndoBERT)",
    "pytorch_class_name": "BGEIndoBERTRegressor",
    "indobert_name": "indobenchmark/indobert-base-p1",
    "bgem3_name": "MarcoAland/Indonesian-bge-m3",
    "max_length": 512,
    "bge_dim": 1024,
    "indobert_dim": 768,
    "fusion_dim": 1792,
    "dropout": 0.2,
    "bge_normalize": True,
    "normalize_cls_l2": True,
    "min_score": 0.0,
    "max_score": 10.0,
    "agreement_scale_factor": 10,
    "agreement_tolerances": [3, 5, 7, 10],
    "indobert_input_template": "pertanyaan: {pertanyaan} [SEP] kunci jawaban: {kunci_jawaban} [SEP] jawaban: {jawaban}",
    "bgem3_input_template": "kunci jawaban: {kunci_jawaban} [SEP] jawaban: {jawaban}",
    "weights_filename": "best_model_fusion.pt",
    "tokenizer_dirname": "../tokenizer",
}

DEFAULT_INDOBERT_CONFIG: Dict[str, Any] = {
    "model_architecture": "Single-Branch Baseline (Fine-Tuned IndoBERT Saja)",
    "pytorch_class_name": "IndoBERTRegressor",
    "indobert_name": "indobenchmark/indobert-base-p1",
    "bgem3_name": None,
    "max_length": 512,
    "bge_dim": 0,
    "indobert_dim": 768,
    "fusion_dim": 768,
    "dropout": 0.2,
    "bge_normalize": False,
    "normalize_cls_l2": False,
    "min_score": 0.0,
    "max_score": 10.0,
    "agreement_scale_factor": 10,
    "agreement_tolerances": [3, 5, 7, 10],
    "indobert_input_template": "pertanyaan: {pertanyaan} [SEP] kunci jawaban: {kunci_jawaban} [SEP] jawaban: {jawaban}",
    "weights_filename": "best_model_indobert.pt",
    "tokenizer_dirname": "../tokenizer",
}


def sanitize_text_value(val: Any) -> str:
    """Membersihkan input teks dan mencegah nilai NaN/None berubah menjadi string 'nan'."""
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()


# ==============================================================================
# ARSITEKTUR MODEL PYTORCH (IDENTIK DENGAN KODE PELATIHAN DI NOTEBOOK)
# ==============================================================================
class BGEIndoBERTRegressor(nn.Module):
    """Dual-Branch Feature Fusion: L2Norm(Frozen BGE-M3 1024d) + L2Norm(IndoBERT [CLS] 768d) -> 1792d -> Skor."""

    def __init__(
        self,
        indobert_name: str,
        bge_dim: int = 1024,
        dropout: float = 0.2,
        normalize_cls: bool = True,
        bge_normalize: bool = True,
        local_config_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        if local_config_dir and os.path.isfile(os.path.join(local_config_dir, "config.json")):
            cfg = AutoConfig.from_pretrained(local_config_dir)
            self.indobert = AutoModel.from_config(cfg)
        else:
            self.indobert = AutoModel.from_pretrained(indobert_name)

        hidden_size = int(self.indobert.config.hidden_size)
        self.normalize_cls = normalize_cls
        self.bge_normalize = bge_normalize
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(bge_dim + hidden_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        bge_emb: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.indobert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_raw = outputs.last_hidden_state[:, 0, :]
        cls_emb = F.normalize(cls_raw, p=2, dim=1) if self.normalize_cls else cls_raw
        bge_normed = F.normalize(bge_emb, p=2, dim=1) if self.bge_normalize else bge_emb
        fused = torch.cat([bge_normed.to(cls_emb.dtype), cls_emb], dim=1)
        return self.regressor(self.dropout(fused)).squeeze(-1)


class IndoBERTRegressor(nn.Module):
    """Baseline Model Tunggal: Fine-Tuned IndoBERT [CLS] (768d) -> Skor."""

    def __init__(
        self,
        indobert_name: str,
        dropout: float = 0.2,
        normalize_cls: bool = False,
        local_config_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        if local_config_dir and os.path.isfile(os.path.join(local_config_dir, "config.json")):
            cfg = AutoConfig.from_pretrained(local_config_dir)
            self.indobert = AutoModel.from_config(cfg)
        else:
            self.indobert = AutoModel.from_pretrained(indobert_name)

        hidden_size = int(self.indobert.config.hidden_size)
        self.normalize_cls = normalize_cls
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(hidden_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.indobert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_raw = outputs.last_hidden_state[:, 0, :]
        cls_emb = F.normalize(cls_raw, p=2, dim=1) if self.normalize_cls else cls_raw
        return self.regressor(self.dropout(cls_emb)).squeeze(-1)


def classify_score_quality(score_100: float) -> Tuple[str, str, str, str]:
    """Mengembalikan (Kategori Mutu, Warna Latar Badge, Warna Teks/Aksen, Deskripsi Singkat)."""
    if score_100 >= 85.0:
        return (
            "Sangat Baik",
            "#DCFCE7",
            "#15803D",
            "Jawaban sangat sesuai, lengkap, dan selaras dengan kunci jawaban.",
        )
    if score_100 >= 70.0:
        return (
            "Baik",
            "#DBEAFE",
            "#1D4ED8",
            "Jawaban sudah mencakup sebagian besar poin utama pada kunci jawaban.",
        )
    if score_100 >= 55.0:
        return (
            "Cukup",
            "#FEF3C7",
            "#B45309",
            "Jawaban baru memuat sebagian konsep dasar dan perlu dilengkapi.",
        )
    return (
        "Perlu Perbaikan",
        "#FEE2E2",
        "#B91C1C",
        "Jawaban masih kurang tepat atau belum menjawab pokok pertanyaan.",
    )


# ==============================================================================
# PENEMUAN ARTEFAK & CACHING MODEL (@st.cache_resource)
# ==============================================================================
def _read_json_file(path: Optional[Path]) -> Dict[str, Any]:
    if not path or not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def discover_artifacts() -> Dict[str, Any]:
    """Memindai lokasi model_config.json, bobot .pt, dan folder tokenizer."""

    def first_file(candidates: List[Path]) -> Optional[str]:
        for p in candidates:
            if p.is_file():
                return str(p.resolve())
        return None

    def first_dir(candidates: List[Path]) -> Optional[str]:
        for p in candidates:
            if p.is_dir():
                return str(p.resolve())
        return None

    fusion_cfg = {**DEFAULT_FUSION_CONFIG, **_read_json_file(MODELS_DIR / "fusion" / "model_config.json")}
    indo_cfg = {**DEFAULT_INDOBERT_CONFIG, **_read_json_file(MODELS_DIR / "indobert" / "model_config.json")}

    fusion_weights = first_file(
        [
            MODELS_DIR / "fusion" / str(fusion_cfg.get("weights_filename", "best_model_fusion.pt")),
            MODELS_DIR / "fusion" / "best_model_fusion.pt",
            MODELS_DIR / "fusion" / "best_model.pt",
        ]
    )
    indobert_weights = first_file(
        [
            MODELS_DIR / "indobert" / str(indo_cfg.get("weights_filename", "best_model_indobert.pt")),
            MODELS_DIR / "indobert" / "best_model_indobert.pt",
            MODELS_DIR / "indobert" / "best_model.pt",
        ]
    )
    tokenizer_dir = first_dir(
        [
            (MODELS_DIR / "fusion" / str(fusion_cfg.get("tokenizer_dirname", "../tokenizer"))).resolve(),
            MODELS_DIR / "tokenizer",
            MODELS_DIR / "fusion" / "tokenizer",
            MODELS_DIR / "indobert" / "tokenizer",
        ]
    )

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device_label = f"GPU ({torch.cuda.get_device_name(0)})" if device_str == "cuda" else "CPU"

    return {
        "fusion_weights": fusion_weights,
        "indobert_weights": indobert_weights,
        "tokenizer_dir": tokenizer_dir,
        "fusion_config": fusion_cfg,
        "indobert_config": indo_cfg,
        "device_str": device_str,
        "device_label": device_label,
    }


def _download_weights_from_hf(model_choice: str) -> Optional[str]:
    """Mengunduh otomatis file bobot .pt dari Hugging Face apabila belum tersedia secara lokal."""
    rel_path = HF_WEIGHTS_FILES.get(model_choice)
    if not rel_path:
        return None
    target_path = (PROJECT_ROOT / rel_path).resolve()
    if target_path.is_file() and target_path.stat().st_size > 1_000_000:
        return str(target_path)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=HF_WEIGHTS_REPO_ID,
            repo_type=HF_WEIGHTS_REPO_TYPE,
            filename=rel_path,
            local_dir=str(PROJECT_ROOT),
        )
        if os.path.isfile(downloaded):
            return str(Path(downloaded).resolve())
    except Exception:
        # Fallback langsung melalui URL resolve Hugging Face
        import urllib.request

        url = f"https://huggingface.co/spaces/{HF_WEIGHTS_REPO_ID}/resolve/main/{rel_path}"
        urllib.request.urlretrieve(url, str(target_path))
        if target_path.is_file():
            return str(target_path)
    return None


def validate_required_weights(
    artifacts: Dict[str, Any],
    model_choice: str,
    auto_download: bool = False,
) -> Optional[str]:
    """Memastikan file bobot (.pt) untuk model yang dipilih tersedia (atau unduh otomatis dari HF)."""
    key = "fusion_weights" if model_choice == MODEL_FUSION else "indobert_weights"
    if artifacts.get(key):
        return None

    # Saat pemeriksaan ringan di sidebar, izinkan lanjut karena bobot tersedia untuk diunduh otomatis
    if not auto_download and model_choice in HF_WEIGHTS_FILES:
        return None

    if auto_download and model_choice in HF_WEIGHTS_FILES:
        try:
            downloaded_path = _download_weights_from_hf(model_choice)
            if downloaded_path:
                artifacts[key] = downloaded_path
                return None
        except Exception as exc:
            return (
                f"Gagal mengunduh otomatis bobot model `{HF_WEIGHTS_FILES[model_choice]}` "
                f"dari Hugging Face ({HF_WEIGHTS_REPO_ID}): {exc}"
            )

    if model_choice == MODEL_FUSION:
        return "File bobot `models/fusion/best_model_fusion.pt` tidak ditemukan."
    if model_choice == MODEL_INDOBERT:
        return "File bobot `models/indobert/best_model_indobert.pt` tidak ditemukan."
    return None


@st.cache_resource(show_spinner=False)
def load_shared_tokenizer(tokenizer_dir: Optional[str], hub_fallback: str = "indobenchmark/indobert-base-p1"):
    """Memuat tokenizer WordPiece IndoBERT satu kali ke memori."""
    if tokenizer_dir and os.path.isdir(tokenizer_dir):
        return AutoTokenizer.from_pretrained(tokenizer_dir)
    return AutoTokenizer.from_pretrained(hub_fallback)


@st.cache_resource(show_spinner=False)
def load_bgem3_extractor(bgem3_name: str, max_length: int, device_str: str) -> SentenceTransformer:
    """Memuat ekstraktor fitur semantik BGE-M3 (frozen, 1024d) satu kali ke memori."""
    encoder = SentenceTransformer(bgem3_name, device=device_str)
    encoder.max_seq_length = int(max_length)
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False
    return encoder


@st.cache_resource(show_spinner=False)
def load_fusion_model(
    weights_path: str,
    tokenizer_dir: Optional[str],
    indobert_name: str,
    bge_dim: int,
    dropout: float,
    normalize_cls: bool,
    bge_normalize: bool,
    device_str: str,
    weights_mtime: int = 0,
) -> BGEIndoBERTRegressor:
    """Memuat model Dual-Branch Feature Fusion ke CPU/GPU satu kali saja."""
    device = torch.device(device_str)
    model = BGEIndoBERTRegressor(
        indobert_name=indobert_name,
        bge_dim=bge_dim,
        dropout=dropout,
        normalize_cls=normalize_cls,
        bge_normalize=bge_normalize,
        local_config_dir=tokenizer_dir,
    )
    try:
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(weights_path, map_location=device)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


@st.cache_resource(show_spinner=False)
def load_indobert_model(
    weights_path: str,
    tokenizer_dir: Optional[str],
    indobert_name: str,
    dropout: float,
    normalize_cls: bool,
    device_str: str,
    weights_mtime: int = 0,
) -> IndoBERTRegressor:
    """Memuat model Baseline IndoBERT Tunggal ke CPU/GPU satu kali saja."""
    device = torch.device(device_str)
    model = IndoBERTRegressor(
        indobert_name=indobert_name,
        dropout=dropout,
        normalize_cls=normalize_cls,
        local_config_dir=tokenizer_dir,
    )
    try:
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(weights_path, map_location=device)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


# ==============================================================================
# FUNGSI DENORMALISASI & INFERENSI (SINGLE & BATCH)
# ==============================================================================
def _denormalize_scores(pred_norm: float, cfg: Dict[str, Any]) -> Tuple[float, float]:
    """
    Mengembalikan (skor_skala_10, skor_skala_100) persis sesuai rumus denormalisasi di notebook:
        skor_10  = clip(pred_norm * (max_score - min_score) + min_score, min_score, max_score)
        skor_100 = clip(skor_10 * agreement_scale_factor, 0.0, 100.0)
    """
    min_s = float(cfg.get("min_score", 0.0))
    max_s = float(cfg.get("max_score", 10.0))
    scale_factor = float(cfg.get("agreement_scale_factor", 10.0))
    score_10 = float(np.clip(pred_norm * (max_s - min_s) + min_s, min_s, max_s))
    score_100 = float(np.clip(score_10 * scale_factor, 0.0, 100.0))
    return score_10, score_100


@torch.no_grad()
def predict_single_essay(
    artifacts: Dict[str, Any],
    model_choice: str,
    pertanyaan: str,
    kunci_jawaban: str,
    jawaban_siswa: str,
) -> Dict[str, Any]:
    """Menilai satu jawaban esai siswa menggunakan model aktif yang dipilih."""
    err = validate_required_weights(artifacts, model_choice, auto_download=True)
    if err:
        raise FileNotFoundError(err)

    device_str = artifacts["device_str"]
    device = torch.device(device_str)
    tok_dir = artifacts["tokenizer_dir"]

    p_clean = sanitize_text_value(pertanyaan)
    k_clean = sanitize_text_value(kunci_jawaban)
    j_clean = sanitize_text_value(jawaban_siswa)

    cfg = artifacts["fusion_config"] if model_choice == MODEL_FUSION else artifacts["indobert_config"]
    tokenizer = load_shared_tokenizer(tok_dir, cfg["indobert_name"])
    max_len = int(cfg.get("max_length", 512))

    indo_text = cfg["indobert_input_template"].format(
        pertanyaan=p_clean,
        kunci_jawaban=k_clean,
        jawaban=j_clean,
    )
    encoded = tokenizer(
        indo_text,
        truncation=True,
        max_length=max_len,
        padding=False,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    token_type_ids = encoded.get("token_type_ids")
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(device)

    if model_choice == MODEL_FUSION:
        w_path = artifacts["fusion_weights"]
        bge_encoder = load_bgem3_extractor(cfg["bgem3_name"], max_len, device_str)
        model = load_fusion_model(
            weights_path=w_path,
            tokenizer_dir=tok_dir,
            indobert_name=cfg["indobert_name"],
            bge_dim=int(cfg.get("bge_dim", 1024)),
            dropout=float(cfg.get("dropout", 0.2)),
            normalize_cls=bool(cfg.get("normalize_cls_l2", True)),
            bge_normalize=bool(cfg.get("bge_normalize", True)),
            device_str=device_str,
            weights_mtime=int(os.path.getmtime(w_path)) if w_path and os.path.isfile(w_path) else 0,
        )
        model.eval()
        bge_encoder.eval()

        bge_text = cfg["bgem3_input_template"].format(kunci_jawaban=k_clean, jawaban=j_clean)
        bge_norm_flag = bool(cfg.get("bge_normalize", True))
        bge_vec = bge_encoder.encode(
            [bge_text],
            batch_size=1,
            convert_to_tensor=True,
            normalize_embeddings=bge_norm_flag,
            show_progress_bar=False,
        ).float()
        if bge_norm_flag:
            bge_vec = F.normalize(bge_vec, p=2, dim=1)
        bge_vec = bge_vec.to(device)

        pred_tensor = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            bge_emb=bge_vec,
            token_type_ids=token_type_ids,
        )
    else:
        w_path = artifacts["indobert_weights"]
        model = load_indobert_model(
            weights_path=w_path,
            tokenizer_dir=tok_dir,
            indobert_name=cfg["indobert_name"],
            dropout=float(cfg.get("dropout", 0.2)),
            normalize_cls=bool(cfg.get("normalize_cls_l2", False)),
            device_str=device_str,
            weights_mtime=int(os.path.getmtime(w_path)) if w_path and os.path.isfile(w_path) else 0,
        )
        model.eval()
        pred_tensor = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

    pred_norm = float(pred_tensor.float().squeeze().cpu().item())
    score_10, score_100 = _denormalize_scores(pred_norm, cfg)
    kategori, bg_hex, fg_hex, deskripsi = classify_score_quality(score_100)

    return {
        "model_name": model_choice,
        "score_100": score_100,
        "score_10": score_10,
        "kategori": kategori,
        "bg_hex": bg_hex,
        "fg_hex": fg_hex,
        "deskripsi": deskripsi,
    }


@torch.no_grad()
def predict_batch_essays(
    artifacts: Dict[str, Any],
    model_choice: str,
    questions: List[str],
    answer_keys: List[str],
    student_answers: List[str],
    batch_size: int = 16,
    progress_bar: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Menjalankan inferensi batch untuk daftar jawaban esai siswa.
    Mengembalikan array presisi penuh (pred_scores_10, pred_scores_100) agar perhitungan
    metrik evaluasi identik 100% dengan kode pelatihan di notebook.
    """
    err = validate_required_weights(artifacts, model_choice, auto_download=True)
    if err:
        raise FileNotFoundError(err)

    device_str = artifacts["device_str"]
    device = torch.device(device_str)
    tok_dir = artifacts["tokenizer_dir"]
    cfg = artifacts["fusion_config"] if model_choice == MODEL_FUSION else artifacts["indobert_config"]
    tokenizer = load_shared_tokenizer(tok_dir, cfg["indobert_name"])
    max_len = int(cfg.get("max_length", 512))

    if device_str == "cpu":
        batch_size = min(batch_size, 8)

    bge_encoder = None
    if model_choice == MODEL_FUSION:
        w_path = artifacts["fusion_weights"]
        bge_encoder = load_bgem3_extractor(cfg["bgem3_name"], max_len, device_str)
        model = load_fusion_model(
            weights_path=w_path,
            tokenizer_dir=tok_dir,
            indobert_name=cfg["indobert_name"],
            bge_dim=int(cfg.get("bge_dim", 1024)),
            dropout=float(cfg.get("dropout", 0.2)),
            normalize_cls=bool(cfg.get("normalize_cls_l2", True)),
            bge_normalize=bool(cfg.get("bge_normalize", True)),
            device_str=device_str,
            weights_mtime=int(os.path.getmtime(w_path)) if w_path and os.path.isfile(w_path) else 0,
        )
        bge_encoder.eval()
    else:
        w_path = artifacts["indobert_weights"]
        model = load_indobert_model(
            weights_path=w_path,
            tokenizer_dir=tok_dir,
            indobert_name=cfg["indobert_name"],
            dropout=float(cfg.get("dropout", 0.2)),
            normalize_cls=bool(cfg.get("normalize_cls_l2", False)),
            device_str=device_str,
            weights_mtime=int(os.path.getmtime(w_path)) if w_path and os.path.isfile(w_path) else 0,
        )
    model.eval()

    q_clean = [sanitize_text_value(v) for v in questions]
    k_clean = [sanitize_text_value(v) for v in answer_keys]
    a_clean = [sanitize_text_value(v) for v in student_answers]

    indo_tpl = cfg["indobert_input_template"]
    bge_tpl = cfg.get("bgem3_input_template", "kunci jawaban: {kunci_jawaban} [SEP] jawaban: {jawaban}")

    all_indo_texts = [
        indo_tpl.format(pertanyaan=q, kunci_jawaban=k, jawaban=a)
        for q, k, a in zip(q_clean, k_clean, a_clean)
    ]
    all_bge_texts = [
        bge_tpl.format(kunci_jawaban=k, jawaban=a)
        for k, a in zip(k_clean, a_clean)
    ]

    n_rows = len(a_clean)
    preds_10 = np.zeros(n_rows, dtype=np.float64)
    preds_100 = np.zeros(n_rows, dtype=np.float64)

    # Urutkan indeks valid berdasarkan panjang teks untuk efisiensi dynamic padding per batch
    valid_indices = [i for i in range(n_rows) if a_clean[i] != ""]
    sorted_valid = sorted(valid_indices, key=lambda idx: len(all_indo_texts[idx]))
    n_valid = len(sorted_valid)

    for start in range(0, n_valid, batch_size):
        end = min(start + batch_size, n_valid)
        chunk_idx = sorted_valid[start:end]
        batch_indo = [all_indo_texts[i] for i in chunk_idx]

        encoded = tokenizer(
            batch_indo,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        if model_choice == MODEL_FUSION and bge_encoder is not None:
            batch_bge = [all_bge_texts[i] for i in chunk_idx]
            bge_norm_flag = bool(cfg.get("bge_normalize", True))
            bge_emb = bge_encoder.encode(
                batch_bge,
                batch_size=len(batch_bge),
                convert_to_tensor=True,
                normalize_embeddings=bge_norm_flag,
                show_progress_bar=False,
            ).float()
            if bge_norm_flag:
                bge_emb = F.normalize(bge_emb, p=2, dim=1)
            bge_emb = bge_emb.to(device)

            batch_preds = np.atleast_1d(
                model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    bge_emb=bge_emb,
                    token_type_ids=token_type_ids,
                )
                .float()
                .cpu()
                .numpy()
            )
        else:
            batch_preds = np.atleast_1d(
                model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
                .float()
                .cpu()
                .numpy()
            )

        for orig_i, p_norm in zip(chunk_idx, batch_preds):
            s10, s100 = _denormalize_scores(float(p_norm), cfg)
            preds_10[orig_i] = s10
            preds_100[orig_i] = s100

        if progress_bar is not None and n_valid > 0:
            progress_bar.progress(end / n_valid, text=f"Memproses jawaban esai: {end} / {n_valid} baris...")

    if progress_bar is not None and n_valid == 0:
        progress_bar.progress(1.0, text="Selesai.")

    return preds_10, preds_100
