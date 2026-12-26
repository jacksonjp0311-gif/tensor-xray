"""Offline pure-CPU tests for PEFT thin-QR SVD, protected-subspace leak audit, and HF header scoping."""

from __future__ import annotations

import json
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

from tensor_xray.codecs import E4M3FN_CODEBOOK, decode_fp8_e4m3_ue8m0
from tensor_xray.net import build_request_headers
from tensor_xray.peft_xray import exact_factored_svd_metrics, xray_peft_lora_local
from tensor_xray.subspace_xray import (
    audit_weight_delta_subspaces,
    decode_gpt2_byte_bpe_token,
    discover_tokenizer_subspaces,
    orthonormal_subspace_basis,
)


def _encode_gpt2_byte_bpe(text: str) -> str:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    return "".join(b2u[b] for b in text.encode("utf-8"))


def _quantize_fp8_nearest_ref(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimal pure-NumPy block-[32x32] FP8 E4M3FN + UE8M0 quantizer for offline test fixtures."""
    rows, cols = w.shape
    rb, cb = rows // 32, cols // 32
    blocks = w.reshape(rb, 32, cb, 32).transpose(0, 2, 1, 3)
    amax = np.max(np.abs(blocks), axis=(2, 3))
    exp = np.ceil(np.log2(np.maximum(amax, 1e-12) / 448.0)).astype(np.int32) + 127
    scales = np.clip(exp, 0, 254).astype(np.uint8)
    sv = np.exp2(scales.astype(np.float32) - 127.0)
    sv_full = np.repeat(np.repeat(sv, 32, axis=0), 32, axis=1)
    scaled = w / sv_full
    finite_mask = np.isfinite(E4M3FN_CODEBOOK)
    valid_codes = np.flatnonzero(finite_mask).astype(np.uint8)
    valid_vals = E4M3FN_CODEBOOK[valid_codes]
    idx = np.argmin(np.abs(scaled[..., None] - valid_vals[None, None, :]), axis=-1)
    codes = valid_codes[idx]
    return codes, scales


def test_exact_factored_qr_svd_matches_dense_to_machine_precision() -> None:
    rng = np.random.default_rng(11)
    m, n, r = 128, 96, 8
    B = rng.standard_normal((m, r)).astype(np.float64)
    A = rng.standard_normal((r, n)).astype(np.float64)
    scale = 2.0

    fast = exact_factored_svd_metrics(B, A, scale=scale)
    dense = scale * (B @ A)
    sv_dense = np.linalg.svd(dense, compute_uv=False)[:r]

    # Unrounded QR-core equivalence holds to machine precision (< 1e-12)
    _, r_b = np.linalg.qr(B, mode="reduced")
    _, r_a = np.linalg.qr(A.T, mode="reduced")
    sv_qr = np.linalg.svd(scale * (r_b @ r_a.T), compute_uv=False)
    assert np.allclose(sv_qr, sv_dense, atol=1e-11, rtol=1e-11)

    # Rounded JSON summary metrics match dense SVD to 6 decimal places
    assert abs(fast["spectral_norm"] - float(sv_dense[0])) < 1e-5
    assert abs(fast["frobenius_norm"] - float(np.linalg.norm(dense, "fro"))) < 1e-5
    assert abs(fast["top1_energy_share"] - float((sv_dense[0] ** 2) / np.sum(sv_dense**2))) < 1e-5


def test_xray_peft_lora_local_dir() -> None:
    rng = np.random.default_rng(21)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "adapter_config.json").write_text(
            json.dumps({"r": 4, "lora_alpha": 8, "base_model_name_or_path": "demo/base", "target_modules": ["o_proj"]}),
            encoding="utf-8",
        )
        A = rng.standard_normal((4, 64)).astype("<f4")
        B = rng.standard_normal((64, 4)).astype("<f4")
        raw_a, raw_b = A.tobytes(), B.tobytes()
        hdr = {
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": {
                "dtype": "F32",
                "shape": [4, 64],
                "data_offsets": [0, len(raw_a)],
            },
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": {
                "dtype": "F32",
                "shape": [64, 4],
                "data_offsets": [len(raw_a), len(raw_a) + len(raw_b)],
            },
        }
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + raw_a + raw_b)

        res = xray_peft_lora_local(d, max_pairs_to_xray=4)
        assert res["schema_version"] == "tensor_xray.peft_mri.v1"
        assert res["r"] == 4
        assert res["effective_scale"] == 2.0
        assert res["total_lora_pairs_in_adapter"] == 1
        assert res["pairs_xrayed"] == 1
        assert res["layer_mri"][0]["layer"] == 0
        assert res["summary"]["mean_effective_shannon_rank"] > 1.5


def test_gpt2_byte_bpe_and_subspace_discovery() -> None:
    cjk_bpe = _encode_gpt2_byte_bpe("人工智能")
    cyr_bpe = _encode_gpt2_byte_bpe("Привет")
    eng_bpe = _encode_gpt2_byte_bpe(" hello")
    assert decode_gpt2_byte_bpe_token(cjk_bpe) == "人工智能"
    assert decode_gpt2_byte_bpe_token(cyr_bpe) == "Привет"
    assert decode_gpt2_byte_bpe_token(eng_bpe) == " hello"

    fake_tok = {
        "model": {
            "vocab": {
                cjk_bpe: 10,
                cyr_bpe: 11,
                _encode_gpt2_byte_bpe("network"): 12,
            }
        },
        "added_tokens": [
            {"id": 100, "content": "<think>"},
            {"id": 101, "content": "</think>"},
            {"id": 102, "content": "<dsml:"},
            {"id": 103, "content": "<|deepseek_image|>"},
        ],
    }
    sub = discover_tokenizer_subspaces(fake_tok, max_per_lang=10)
    assert sub["cjk_ids"] == [10]
    assert sub["cyrillic_ids"] == [11]
    assert sub["english_ctrl_ids"] == [12]
    assert set(sub["control_mm_dsml_ids"]) == {100, 101, 102, 103}


def test_blind_surgery_recovery_and_fp8_quant_reinjection_attribution() -> None:
    rng = np.random.default_rng(42)
    m, n, k = 128, 128, 8
    w_raw = rng.normal(0.0, 0.08, size=(m, n)).astype(np.float32)
    c_base, s_base = _quantize_fp8_nearest_ref(w_raw)
    w_base = decode_fp8_e4m3_ue8m0(c_base, s_base)

    q_prot = orthonormal_subspace_basis(rng.normal(size=(k, m)).astype(np.float32), max_rank=k)
    q_ctrl = orthonormal_subspace_basis(rng.normal(size=(k, m)).astype(np.float32), max_rank=k)

    d_v1 = rng.normal(size=(m,)).astype(np.float64)
    d_v1 /= np.linalg.norm(d_v1)
    u2 = d_v1 - q_prot.astype(np.float64) @ (q_prot.astype(np.float64).T @ d_v1)
    orth_n = rng.normal(size=(m,)).astype(np.float64)
    orth_n -= q_prot.astype(np.float64) @ (q_prot.astype(np.float64).T @ orth_n)
    orth_n -= np.dot(orth_n, u2) / np.dot(u2, u2) * u2
    orth_n /= np.linalg.norm(orth_n)
    u2 /= np.linalg.norm(u2)
    u_v2 = np.cos(np.radians(25.0)) * u2 + np.sin(np.radians(25.0)) * orth_n
    u_v2 /= np.linalg.norm(u_v2)

    alpha_true = 4.0
    w_ideal = (w_base.astype(np.float64) - alpha_true * np.outer(u_v2, u_v2 @ w_base.astype(np.float64))).astype(np.float32)
    c_tgt, s_tgt = _quantize_fp8_nearest_ref(w_ideal)
    w_fp8 = decode_fp8_e4m3_ue8m0(c_tgt, s_tgt)

    rep, u1_rec = audit_weight_delta_subspaces(
        w_base,
        w_fp8,
        {"prot": q_prot, "ctrl": q_ctrl},
        prev_direction=d_v1.astype(np.float32),
    )
    assert rep["svd"]["top1_energy_frac"] > 0.80
    assert abs(rep["blind_surgery_operator"]["alpha_eff_est"] - alpha_true) < 0.35
    assert 15.0 < rep["vs_prev_direction"]["rotation_angle_deg"] < 38.0
    assert rep["subspace_leaks"]["prot"]["quant_noise_share_of_leak_pct"] > 70.0
    assert rep["subspace_leaks"]["prot"]["u1_proj_norm"] < 0.08
    assert np.isclose(np.linalg.norm(u1_rec), 1.0, atol=1e-4)


def test_hf_token_scoped_strictly_to_https_huggingface_hosts() -> None:
    prev = os.environ.get("HF_TOKEN")
    try:
        os.environ["HF_TOKEN"] = "hf_test_secret_token"
        h_hf = build_request_headers("https://huggingface.co/org/repo/resolve/main/a.gguf")
        h_cdn = build_request_headers("https://cdn-lfs-us-1.huggingface.co/blob/123")
        h_http = build_request_headers("http://huggingface.co/org/repo/a.gguf")
        h_other = build_request_headers("https://example.com/model.gguf")
        assert h_hf.get("Authorization") == "Bearer hf_test_secret_token"
        assert h_cdn.get("Authorization") == "Bearer hf_test_secret_token"
        assert "Authorization" not in h_http
        assert "Authorization" not in h_other
    finally:
        if prev is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = prev
