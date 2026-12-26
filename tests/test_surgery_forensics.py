"""Unit tests for static surgery operator reverse-engineering, merge fingerprinting, and MoE routing."""

from __future__ import annotations

import numpy as np

from tensor_xray.safetensors_xray import (
    audit_moe_router_rows,
    decompose_surgery_operator,
    estimate_portable_residual_patch_footprint,
    fingerprint_merge_and_sparsity,
)


def _setup_fixture() -> tuple[np.random.Generator, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(202645)
    w_base = rng.standard_normal((128, 96)).astype(np.float32)
    q, _ = np.linalg.qr(rng.standard_normal((128, 4)))
    return rng, w_base, q.astype(np.float64)


def test_exact_orthogonal_projection_alpha_1() -> None:
    _, w_base, u4 = _setup_fixture()
    w_t = (w_base.astype(np.float64) - u4 @ (u4.T @ w_base.astype(np.float64))).astype(np.float32)
    res = decompose_surgery_operator(w_base, w_t, n_dirs=6)
    assert res["operator_class"] == "EXACT_ORTHOGONAL_PROJECTION"
    for d in res["per_direction"][:4]:
        assert abs(d["alpha_hat"] - 1.0) < 1e-3
        assert d["r2_projection"] > 0.999
        assert d["surviving_norm_ratio"] < 1e-3


def test_blended_projection_alpha_0575() -> None:
    _, w_base, u4 = _setup_fixture()
    w_t = (w_base.astype(np.float64) - 0.575 * u4 @ (u4.T @ w_base.astype(np.float64))).astype(np.float32)
    res = decompose_surgery_operator(w_base, w_t, n_dirs=6)
    assert res["operator_class"] == "PARTIAL_OR_BLENDED_ORTHOGONAL_PROJECTION"
    for d in res["per_direction"][:4]:
        assert abs(d["alpha_hat"] - 0.575) < 1e-3
        assert d["r2_projection"] > 0.999
        assert abs(d["surviving_norm_ratio"] - 0.425) < 1e-3


def test_householder_reflection_alpha_2() -> None:
    _, w_base, u4 = _setup_fixture()
    w_t = (w_base.astype(np.float64) - 2.0 * u4 @ (u4.T @ w_base.astype(np.float64))).astype(np.float32)
    res = decompose_surgery_operator(w_base, w_t, n_dirs=6)
    assert res["operator_class"] == "HOUSEHOLDER_REFLECTION_OR_OVERPROJECTION"
    for d in res["per_direction"][:4]:
        assert abs(d["alpha_hat"] - 2.0) < 1e-3
        assert d["r2_projection"] > 0.999
        assert abs(d["surviving_norm_ratio"] - 1.0) < 1e-3


def test_additive_lora_separated_from_projection() -> None:
    rng, w_base, _ = _setup_fixture()
    b = rng.standard_normal((128, 4)).astype(np.float32) * 0.2
    a = rng.standard_normal((4, 96)).astype(np.float32) * 0.2
    w_t = w_base + b @ a
    res = decompose_surgery_operator(w_base, w_t, n_dirs=6)
    assert res["operator_class"] == "ADDITIVE_LORA_OR_SFT_UPDATE"
    assert res["top8_median_r2_projection"] < 0.25


def test_merge_and_sparsity_fingerprinter() -> None:
    rng, w_base, _ = _setup_fixture()
    mask = rng.random(w_base.shape) > 0.60
    w_sparse = w_base + (mask * 0.05).astype(np.float32)
    fp_s = fingerprint_merge_and_sparsity(w_base, w_sparse)
    assert fp_s["merge_or_edit_style"] == "SPARSE_PRUNED_OR_TIES_DARE"
    assert fp_s["exact_zero_diff_frac"] > 0.50

    q_rot, _ = np.linalg.qr(rng.standard_normal((96, 96)))
    w_rot = (w_base.astype(np.float64) @ q_rot).astype(np.float32)
    fp_r = fingerprint_merge_and_sparsity(w_base, w_rot)
    assert fp_r["merge_or_edit_style"] == "NORM_CONSERVING_SLERP_OR_ROTATION"
    assert fp_r["norm_conserved_frac_1e4"] > 0.95


def test_moe_router_and_portable_patch_estimator() -> None:
    rng, _, _ = _setup_fixture()
    gate_b = rng.standard_normal((64, 128)).astype(np.float32)
    gate_t = gate_b.copy()
    gate_t[17] *= 0.5
    gate_t[42] += 0.25
    res_eq = audit_moe_router_rows(gate_b, gate_b)
    assert res_eq["all_bit_identical"]
    res_diff = audit_moe_router_rows(gate_b, gate_t, top_k=4)
    assert res_diff["changed_experts"] == 2
    assert {x["expert_id"] for x in res_diff["top_shifted_experts"][:2]} == {17, 42}

    fp = estimate_portable_residual_patch_footprint(
        hidden_size=7168,
        per_layer_ranks=[8] * 12 + [20] * 81,
        n_lexotomy_tokens=24,
        changed_shard_bytes=int(1453.23 * (1024**3)),
    )
    assert fp["total_projection_directions"] == 8 * 12 + 20 * 81
    assert fp["patch_mib"] < 55.0
    assert fp["compression_ratio_vs_shards"] > 25000.0


def test_rank1_abliteration_with_bf16_rounding_noise_still_classifies_as_projection() -> None:
    """Real BF16 checkpoints have tiny rounding dust in dirs 2..12; rank-1 projection must still be detected."""
    rng = np.random.default_rng(777)
    w_base = rng.standard_normal((128, 96)).astype(np.float32)
    u = rng.standard_normal((128,)).astype(np.float64)
    u /= np.linalg.norm(u)
    w_exact = (w_base.astype(np.float64) - 1.0 * np.outer(u, u @ w_base.astype(np.float64))).astype(np.float32)
    # Simulate BF16 round-trip quantization noise across all entries (~1e-3 relative)
    w_bf16 = ((w_exact.view(np.uint32) >> 16) << 16).view(np.float32)
    res = decompose_surgery_operator(w_base, w_bf16, n_dirs=12)
    assert res["operator_class"] == "EXACT_ORTHOGONAL_PROJECTION"
    assert res["active_signal_dirs"] == 1
    assert res["signal_r2_projection"] > 0.99
    assert abs(res["signal_alpha"] - 1.0) < 0.02

